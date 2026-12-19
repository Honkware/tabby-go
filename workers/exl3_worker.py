#!/usr/bin/env python3
"""Minimal ExLlamaV3 UDS worker process. Intended for execution by tabby-go."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import functools
import importlib.metadata
import inspect
import io
import json
import math
import os
import queue
import shutil
import socket
import struct
import sys
import threading
import time
import traceback
import zlib
from pathlib import Path
from typing import Any

MAX_FRAME_BYTES = 32 * 1024 * 1024
BINARY_DELTA_TAG = 0x01
_LOGGED_DROPPED_KWARGS: set[tuple[str, tuple[str, ...]]] = set()
_DROPPED_LOG_LOCK = threading.Lock()


def read_exact(sock: socket.socket, n: int) -> bytes | None:
    chunks = bytearray()
    while len(chunks) < n:
        part = sock.recv(n - len(chunks))
        if not part:
            return None if not chunks else None
        chunks.extend(part)
    return bytes(chunks)


def recv_frame(sock: socket.socket) -> dict[str, Any] | None:
    header = read_exact(sock, 4)
    if header is None:
        return None
    (size,) = struct.unpack(">I", header)
    if size > MAX_FRAME_BYTES:
        raise ValueError(f"incoming frame {size} exceeds {MAX_FRAME_BYTES}")
    payload = read_exact(sock, size)
    if payload is None:
        return None
    return json.loads(payload.decode("utf-8"))


def encode_frame(obj: dict[str, Any]) -> bytes:
    raw = json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(raw) > MAX_FRAME_BYTES:
        raise ValueError(f"outgoing frame {len(raw)} exceeds {MAX_FRAME_BYTES}")
    return struct.pack(">I", len(raw)) + raw


def encode_delta_batch(items: list[tuple[str, int, str]]) -> bytes:
    parts: list[bytes | bytearray] = [bytearray(7)]
    payload_len = 3  # 1-byte BINARY_DELTA_TAG + 2-byte count
    for req_id, token_id, text in items:
        id_b = req_id.encode("utf-8")
        txt_b = text.encode("utf-8")
        clamped_tid = token_id if -2147483648 <= token_id <= 2147483647 else -1
        hdr = struct.pack(">HiI", len(id_b), clamped_tid, len(txt_b))
        parts.append(hdr)
        parts.append(id_b)
        parts.append(txt_b)
        payload_len += len(hdr) + len(id_b) + len(txt_b)
    if payload_len > MAX_FRAME_BYTES:
        raise ValueError(f"outgoing binary frame {payload_len} exceeds {MAX_FRAME_BYTES}")
    struct.pack_into(">IBH", parts[0], 0, payload_len, BINARY_DELTA_TAG, len(items))
    return b"".join(parts)


@functools.lru_cache(maxsize=64)
def _callable_params(fn: Any) -> frozenset[str] | None:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return None
    return frozenset(params.keys())


def filter_kwargs(fn: Any, kwargs: dict[str, Any], label: str) -> dict[str, Any]:
    """Drop unknown kwargs via cached signature params so upstream exllamav3 drift does not TypeError."""
    try:
        allowed = _callable_params(fn)
    except TypeError:
        return kwargs
    if allowed is None:
        return kwargs
    filtered: dict[str, Any] = {}
    dropped: list[str] = []
    for k, v in kwargs.items():
        if k in allowed:
            filtered[k] = v
        else:
            dropped.append(k)
    if dropped:
        key = (label, tuple(sorted(dropped)))
        with _DROPPED_LOG_LOCK:
            should_log = key not in _LOGGED_DROPPED_KWARGS
            if should_log:
                _LOGGED_DROPPED_KWARGS.add(key)
        if should_log:
            print(f"[tabby-go worker] {label}: ignored unsupported kwargs {list(key[1])}", file=sys.stderr, flush=True)
    return filtered


def pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "missing"


def driver_version() -> str:
    smi = Path("/proc/driver/nvidia/version")
    if smi.is_file():
        return smi.read_text(errors="replace").splitlines()[0].strip()
    return os.environ.get("NVIDIA_DRIVER_VERSION", "unknown")


def maintain_kernel_cache_hygiene(clean_forced: bool) -> None:
    stamp_dir = Path.home() / ".cache" / "tabby-rs"
    stamp_file = stamp_dir / "kernel_stamp.json"
    current = {
        "driver": driver_version(),
        "exllamav3": pkg_version("exllamav3"),
        "triton": pkg_version("triton"),
    }
    prev = None
    if stamp_file.is_file():
        try:
            prev = json.loads(stamp_file.read_text())
        except (OSError, ValueError):
            prev = None
    if clean_forced or prev != current:
        for cache_path in (
            Path.home() / ".cache" / "exllamav3",
            Path.home() / ".cache" / "torch_extensions",
            Path.home() / ".cache" / "torch-extensions",
        ):
            if cache_path.exists():
                shutil.rmtree(cache_path, ignore_errors=True)
        stamp_dir.mkdir(parents=True, exist_ok=True)
        stamp_file.write_text(json.dumps(current))


def detect_model_metadata(model_dir: Path) -> tuple[float, int, bool, bool]:
    bpw, head_bits, has_mtp, has_dspark = 0.0, 0, False, False
    qcfg_path = model_dir / "quantization_config.json"
    if qcfg_path.is_file():
        try:
            qcfg = json.loads(qcfg_path.read_text())
            bpw = float(qcfg.get("bits", qcfg.get("bpw", 0.0)))
            head_bits = int(qcfg.get("head_bits", 0))
        except (OSError, ValueError) as exc:
            print(f"[tabby-go worker] skipping {qcfg_path.name}: {exc}", file=sys.stderr, flush=True)
    idx_path = model_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        try:
            wmap = json.loads(idx_path.read_text()).get("weight_map", {})
            has_mtp = any(".mtp." in k or k.startswith("mtp.") for k in wmap)
            has_dspark = any("dspark" in k.lower() for k in wmap)
        except (OSError, ValueError) as exc:
            print(f"[tabby-go worker] skipping {idx_path.name}: {exc}", file=sys.stderr, flush=True)
    return bpw, head_bits, has_mtp, has_dspark


def decode_image(raw: str) -> Any:
    from PIL import Image

    if raw.startswith("data:") and "," in raw:
        raw = raw.split(",", 1)[1]
    blob = base64.b64decode(raw, validate=False)
    return Image.open(io.BytesIO(blob)).convert("RGB")


class Exl3WorkerRuntime:
    def __init__(
        self,
        out_q: queue.Queue[dict[str, Any] | None],
        ready_jobs_q: queue.Queue[dict[str, Any]],
        wake_ev: threading.Event,
        clean_cache: bool,
    ) -> None:
        self.out_q = out_q
        self.ready_jobs_q = ready_jobs_q
        self.wake_ev = wake_ev
        self.clean_cache = clean_cache
        self.model = None
        self.draft_model = None
        self.cache = None
        self.tokenizer = None
        self.generator = None
        self.active_lora = None
        self.plan: dict[str, Any] = {}
        self.jobs: dict[str, dict[str, Any]] = {}
        self.pending_prep: set[str] = set()
        self.prep_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=4,
            thread_name_prefix="exl3-prep",
        )
        self._enqueue_seq = 0
        self.max_chunk_size = 2048
        self.spec_mode = "none"
        self.qsa_stats = {"lookups": 0, "misses": 0, "fills_failed": 0}
        self.mtp_totals = {"accepted": 0, "drafted": 0}
        self.has_vision = False
        self.id_to_piece: list[str] = []
        self.eos_token_ids: list[int] = []
        self._filter_cache_lock = threading.Lock()
        self._filter_prototypes: dict[tuple[str, str], Any] = {}
        self._filter_clone_supported: bool | None = None
        self._cached_ll_tokenizer: Any = None

    def close(self) -> None:
        self.prep_executor.shutdown(wait=False, cancel_futures=True)

    def emit(self, ev: dict[str, Any]) -> None:
        self.out_q.put(ev)

    def vram_mib(self) -> list[int]:
        try:
            import torch

            if not torch.cuda.is_available():
                return []
            return [int(torch.cuda.memory_allocated(i) // (1024 * 1024)) for i in range(torch.cuda.device_count())]
        except (ImportError, RuntimeError) as exc:
            print(f"[tabby-go worker] vram query unavailable: {exc}", file=sys.stderr, flush=True)
            return []

    def handle_load(self, cmd: dict[str, Any]) -> None:
        t0 = time.monotonic()
        model_dir = Path(cmd["model_dir"])
        plan = cmd.get("plan", {})
        self.plan = plan

        # Default CUDA device numbering to PCI bus order to match nvidia-smi and llama.cpp.
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

        # TP + draft/DFlash requires disabling cudaMallocAsync before CUDA initialization.
        spec = plan.get("speculative", {})
        spec_mode = spec.get("mode", "none")
        if plan.get("tensor_parallel") and spec_mode in ("draft", "dspark", "mtp"):
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "backend:native")

        # Pin visible CUDA devices before importing torch/exllamav3 so DP replicas do not pile onto GPU 0.
        devices = plan.get("devices") or []
        pinned_single_device = False
        if devices and not plan.get("tensor_parallel") and not plan.get("gpu_split"):
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(int(d)) for d in devices)
            pinned_single_device = len(devices) == 1

        maintain_kernel_cache_hygiene(self.clean_cache)

        import exllamav3
        from exllamav3 import Cache, Config, Generator, Model, Tokenizer

        config = Config.from_directory(str(model_dir))
        self.model = Model.from_config(config)

        qsa_cfg = plan.get("qsa", {})
        if qsa_cfg.get("enabled") and qsa_cfg.get("hot_tokens"):
            os.environ["EXL3_QSA_HOT_TOKENS"] = str(int(qsa_cfg["hot_tokens"]))

        cache_cfg = plan.get("cache", {})
        k_bits = int(cache_cfg.get("k_bits", 16))
        v_bits = int(cache_cfg.get("v_bits", 16))
        raw_max_seq = int(cache_cfg.get("max_seq_len", 32768))
        max_num_tokens = max(256, ((raw_max_seq + 255) // 256) * 256)
        cache_kwargs: dict[str, Any] = dict(plan.get("extra_cache", {}))
        cache_kwargs.update(
            {
                "max_num_tokens": max_num_tokens,
                "max_batch_size": int(cache_cfg.get("max_batch_size", 16)),
            }
        )
        if cache_cfg.get("max_history") is not None:
            cache_kwargs["max_history"] = int(cache_cfg["max_history"])
        if qsa_cfg.get("enabled"):
            cache_kwargs["sysmem"] = True

        if k_bits < 16 or v_bits < 16:
            layer_type = getattr(exllamav3, "CacheLayer_quant", None)
            if layer_type is not None:
                cache_kwargs["layer_type"] = layer_type
                cache_kwargs["k_bits"] = k_bits
                cache_kwargs["v_bits"] = v_bits

        # In exllamav3 >= 1.x, Cache attaches to Model before Model.load allocates cache tensors.
        self.cache = Cache(self.model, **filter_kwargs(Cache, cache_kwargs, "Cache"))

        load_kwargs: dict[str, Any] = {"progressbar": False}
        load_kwargs.update(plan.get("extra_load", {}))
        if plan.get("tensor_parallel"):
            load_kwargs["tensor_p"] = True
        elif plan.get("gpu_split"):
            load_kwargs["use_per_device"] = plan["gpu_split"]
        if plan.get("cpu_moe_bytes"):
            load_kwargs["cpu_moe_bytes"] = plan["cpu_moe_bytes"]
        load_sig_target = getattr(self.model, "load_gen", self.model.load)
        self.model.load(**filter_kwargs(load_sig_target, load_kwargs, "Model.load"))

        bpw, head_bits, has_mtp, has_dspark = detect_model_metadata(model_dir)
        self.has_vision = hasattr(self.model, "get_image_embeddings") or hasattr(config, "vision_config")

        self.draft_model = None
        self.spec_mode = "none"
        draft_load_kwargs: dict[str, Any] = {"progressbar": False}
        if spec.get("gpu_split"):
            draft_load_kwargs["use_per_device"] = spec["gpu_split"]
        if spec_mode == "mtp" and has_mtp:
            self.draft_model = Model.from_config(config, component="mtp")
            draft_target = getattr(self.draft_model, "load_gen", self.draft_model.load)
            self.draft_model.load(**filter_kwargs(draft_target, draft_load_kwargs, "DraftModel.load"))
            self.spec_mode = "mtp"
        elif spec_mode == "dspark" and has_dspark:
            self.draft_model = Model.from_config(config, component="dspark")
            draft_target = getattr(self.draft_model, "load_gen", self.draft_model.load)
            self.draft_model.load(**filter_kwargs(draft_target, draft_load_kwargs, "DraftModel.load"))
            self.spec_mode = "dspark"
        elif spec_mode == "draft" and spec.get("dir"):
            dcfg = Config.from_directory(str(spec["dir"]))
            self.draft_model = Model.from_config(dcfg)
            draft_target = getattr(self.draft_model, "load_gen", self.draft_model.load)
            self.draft_model.load(**filter_kwargs(draft_target, draft_load_kwargs, "DraftModel.load"))
            self.spec_mode = "draft"
        elif spec_mode == "ngram":
            self.spec_mode = "ngram"

        try:
            self.tokenizer = Tokenizer.from_config(config)
        except AttributeError:
            self.tokenizer = Tokenizer(config)

        self.id_to_piece = []
        if hasattr(self.tokenizer, "get_id_to_piece_list"):
            try:
                self.id_to_piece = list(self.tokenizer.get_id_to_piece_list())
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                print(f"[tabby-go worker] id_to_piece lookup unavailable: {exc}", file=sys.stderr, flush=True)

        eos_ids: list[int] = []
        tok_eos = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(tok_eos, int):
            eos_ids.append(tok_eos)
        cfg_eos = getattr(config, "eos_token_id", None)
        if isinstance(cfg_eos, int) and cfg_eos not in eos_ids:
            eos_ids.append(cfg_eos)
        elif isinstance(cfg_eos, (list, tuple)):
            for tid in cfg_eos:
                if isinstance(tid, int) and tid not in eos_ids:
                    eos_ids.append(tid)
        self.eos_token_ids = eos_ids

        self.max_chunk_size = int(plan.get("max_chunk_size", 2048))
        gen_kwargs: dict[str, Any] = dict(plan.get("extra_generator", {}))
        gen_kwargs.update(
            {
                "model": self.model,
                "cache": self.cache,
                "tokenizer": self.tokenizer,
                "max_batch_size": max(16, int(cache_cfg.get("max_batch_size", 16))),
                "max_chunk_size": self.max_chunk_size,
                "prefill_cooldown": max(0, int(plan.get("prefill_cooldown", 0))),
            }
        )
        raw_shared = int(plan.get("shared_chunk_size") or 0)
        if raw_shared > 0:
            max_chunk = max(256, self.max_chunk_size)
            aligned_shared = max(256, min(max_chunk, ((raw_shared + 255) // 256) * 256))
            gen_kwargs["shared_chunk_size"] = aligned_shared
        if self.draft_model is not None:
            gen_kwargs["draft_model"] = self.draft_model
        if self.spec_mode == "ngram":
            gen_kwargs["ngram_match_min"] = 3

        self.generator = Generator(**filter_kwargs(Generator, gen_kwargs, "Generator"))
        with self._filter_cache_lock:
            self._filter_prototypes.clear()
            self._filter_clone_supported = None
            self._cached_ll_tokenizer = None

        if plan.get("lora"):
            self._apply_lora(plan["lora"]["path"], float(plan["lora"].get("scaling", 1.0)))

        if plan.get("warmup"):
            self._run_warmup()
        else:
            # Initialize lazy tokenizer tables once on the main thread before prep workers run.
            self.tokenizer.encode("hi", add_bos=True, encode_special_tokens=True)

        vocab_size = int(
            getattr(
                self.tokenizer,
                "actual_vocab_size",
                getattr(self.tokenizer, "raw_vocab_size", getattr(self.tokenizer, "vocab_size", 0)),
            )
        )
        self.emit(
            {
                "ev": "ready",
                "model_id": model_dir.name,
                "vocab_size": vocab_size,
                "max_seq": max_num_tokens,
                "bpw": bpw,
                "head_bits": head_bits,
                "speculative_mode": self.spec_mode,
                "load_s": round(time.monotonic() - t0, 3),
                "vram_mib": self.vram_mib(),
            }
        )

    def _run_warmup(self) -> None:
        from exllamav3 import Job

        input_ids = self.tokenizer.encode("hi", add_bos=True)
        job = Job(**filter_kwargs(Job, {"input_ids": input_ids, "max_new_tokens": 1}, "Job.warmup"))
        self.generator.enqueue(job)
        while self.generator.num_remaining_jobs() > 0:
            self.generator.iterate()

    def _apply_lora(self, path: str, scaling: float) -> None:
        from exllamav3 import Lora

        lora = Lora.from_directory(self.model, path, scaling=scaling)
        self.model.set_loras([lora])
        self.active_lora = path

    def _build_guidance_filter(self, json_schema: Any, grammar: str | None) -> Any:
        from exllamav3.generator.filter import LLGuidanceFilter

        if json_schema is not None:
            cache_key = ("json_schema", json.dumps(json_schema, sort_keys=True, separators=(",", ":")))
            spec_kwargs: dict[str, Any] = {"json_schema": json_schema}
        else:
            cache_key = ("grammar", str(grammar))
            spec_kwargs = {"gbnf_grammar": grammar}

        with self._filter_cache_lock:
            if self._filter_clone_supported is not False:
                proto = self._filter_prototypes.get(cache_key)
                if proto is not None:
                    try:
                        cloned = proto.clone()
                    except (AttributeError, NotImplementedError, RuntimeError, TypeError):
                        self._filter_clone_supported = False
                    else:
                        if cloned is not None and cloned is not proto:
                            return cloned
                        self._filter_clone_supported = False
            cached_ll_tok = self._cached_ll_tokenizer

        ctor_kwargs = dict(spec_kwargs)
        allowed = _callable_params(LLGuidanceFilter)
        if cached_ll_tok is not None and allowed is not None and "ll_tokenizer" in allowed:
            ctor_kwargs["ll_tokenizer"] = cached_ll_tok
        instance = LLGuidanceFilter(self.tokenizer, **filter_kwargs(LLGuidanceFilter, ctor_kwargs, "LLGuidanceFilter"))

        with self._filter_cache_lock:
            if self._cached_ll_tokenizer is None:
                ll_tok = getattr(instance, "ll_tokenizer", None)
                if ll_tok is not None:
                    self._cached_ll_tokenizer = ll_tok
            if self._filter_clone_supported is not False and callable(getattr(instance, "clone", None)):
                try:
                    cloned = instance.clone()
                except (AttributeError, NotImplementedError, RuntimeError, TypeError):
                    self._filter_clone_supported = False
                    return instance
                if cloned is not None and cloned is not instance:
                    self._filter_clone_supported = True
                    if len(self._filter_prototypes) >= 64:
                        self._filter_prototypes.pop(next(iter(self._filter_prototypes)))
                    self._filter_prototypes[cache_key] = instance
                    return cloned
                self._filter_clone_supported = False
        return instance

    def _prepare_job(self, cmd: dict[str, Any]) -> None:
        req_id = cmd["id"]
        try:
            from exllamav3 import ComboSampler, Job

            images = cmd.get("images") or []
            pil_images = [decode_image(img) for img in images] if images else []

            samp_raw = dict(cmd.get("sampling") or {})
            extra = samp_raw.pop("extra", None) or {}
            samp_kwargs: dict[str, Any] = {
                "temperature": float(samp_raw.get("temperature", 0.7)),
                "top_p": float(samp_raw.get("top_p", 0.95)),
                "top_k": int(samp_raw.get("top_k", 0)),
                "min_p": float(samp_raw.get("min_p", 0.0)),
                "rep_p": float(samp_raw.get("rep_pen", 1.0)),
                "rep_decay_range": int(samp_raw.get("rep_pen_decay", 0)),
                "freq_p": float(samp_raw.get("freq_pen", 0.0)),
                "pres_p": float(samp_raw.get("pres_pen", 0.0)),
                "dry_multiplier": float(samp_raw.get("dry_multiplier", 0.0)),
                "dry_base": float(samp_raw.get("dry_base", 1.75)),
                "dry_allowed_length": int(samp_raw.get("dry_allowed_length", 2)),
                "dry_range": int(samp_raw.get("dry_range", 0)),
                "temp_last": bool(samp_raw.get("temperature_last", False)),
            }
            rep_range = int(samp_raw.get("rep_pen_range", 0))
            if rep_range > 0:
                samp_kwargs["rep_sustain_range"] = rep_range
            samp_kwargs.update(extra)
            sampler = ComboSampler(**filter_kwargs(ComboSampler, samp_kwargs, "ComboSampler"))

            filters = []
            if cmd.get("json_schema") or cmd.get("grammar"):
                filters.append(self._build_guidance_filter(cmd.get("json_schema"), cmd.get("grammar")))

            add_bos = bool(samp_raw.get("add_bos_token", True))
            input_ids = self.tokenizer.encode(cmd["prompt"], add_bos=add_bos, encode_special_tokens=True)
            prompt_tokens = int(input_ids.shape[-1])
            max_seq = int(self.plan.get("cache", {}).get("max_seq_len", 32768))
            if prompt_tokens > max_seq:
                self.ready_jobs_q.put(
                    {
                        "id": req_id,
                        "error": {
                            "ev": "error",
                            "id": req_id,
                            "code": "context_length_exceeded",
                            "message": f"prompt ({prompt_tokens} tokens) exceeds max_seq_len ({max_seq})",
                        },
                    }
                )
                return

            stop_conditions: list[Any] = list(cmd.get("stop") or [])
            if not samp_raw.get("ban_eos_token"):
                stop_conditions.extend(self.eos_token_ids)

            want_logprobs = bool(cmd.get("logprobs"))
            top_lp_n = max(1, int(cmd.get("top_logprobs") or 0)) if want_logprobs else 0
            job_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "max_new_tokens": int(cmd.get("max_tokens") or 1024),
                "sampler": sampler,
                "stop_conditions": stop_conditions or None,
                "filters": filters or None,
                "embeddings": None,
                "seed": samp_raw.get("seed"),
                "identifier": req_id,
                "return_probs": want_logprobs,
                "return_top_tokens": top_lp_n,
            }
            max_tok = int(cmd.get("max_tokens") or 1024)
            prompt_str = cmd.get("prompt") or ""
            p_hash = zlib.crc32(prompt_str[:256].encode("utf-8", "ignore"))
            if pil_images:
                self.ready_jobs_q.put(
                    {
                        "id": req_id,
                        "seq": int(cmd.get("_seq", 0)),
                        "max_tokens": max_tok,
                        "prefix_hash": p_hash,
                        "pil_images": pil_images,
                        "job_kwargs": job_kwargs,
                        "prompt_tokens": prompt_tokens,
                    }
                )
            else:
                job = Job(**filter_kwargs(Job, job_kwargs, "Job"))
                self.ready_jobs_q.put(
                    {
                        "id": req_id,
                        "seq": int(cmd.get("_seq", 0)),
                        "max_tokens": max_tok,
                        "prefix_hash": p_hash,
                        "job": job,
                        "prompt_tokens": prompt_tokens,
                    }
                )
        except Exception as exc:
            self.ready_jobs_q.put(
                {
                    "id": req_id,
                    "error": {
                        "ev": "error",
                        "id": req_id,
                        "code": "worker_error",
                        "message": f"{exc}\n{traceback.format_exc()}",
                    },
                }
            )
        finally:
            self.wake_ev.set()

    def handle_enqueue(self, cmd: dict[str, Any]) -> None:
        req_id = cmd["id"]
        if self.generator is None:
            self.emit({"ev": "error", "id": req_id, "code": "model_not_loaded", "message": "worker has no loaded generator"})
            return
        if cmd.get("images") and not self.has_vision:
            self.emit({"ev": "error", "id": req_id, "code": "vision_unsupported", "message": "loaded model has no vision projector"})
            return
        self.pending_prep.add(req_id)
        self._enqueue_seq += 1
        cmd["_seq"] = self._enqueue_seq
        self.prep_executor.submit(self._prepare_job, cmd)

    def drain_ready_jobs(self) -> None:
        drained: list[dict[str, Any]] = []
        while True:
            try:
                drained.append(self.ready_jobs_q.get_nowait())
            except queue.Empty:
                break
        if len(drained) > 1:
            drained.sort(
                key=lambda it: (
                    -1 if "error" in it else (0 if it.get("max_tokens", 1024) <= 64 else 1),
                    it.get("prefix_hash", 0),
                    it.get("seq", 0),
                )
            )
        for item in drained:
            req_id = item["id"]
            if req_id not in self.pending_prep:
                continue
            self.pending_prep.remove(req_id)
            if "error" in item:
                self.emit(item["error"])
                continue
            try:
                job = item.get("job")
                if job is None:
                    from exllamav3 import Job

                    job_kwargs = item["job_kwargs"]
                    job_kwargs["embeddings"] = self.model.get_image_embeddings(item["pil_images"])
                    job = Job(**filter_kwargs(Job, job_kwargs, "Job"))
                self.generator.enqueue(job)
                self.jobs[req_id] = {
                    "job": job,
                    "prompt_tokens": item["prompt_tokens"],
                    "completion_tokens": 0,
                }
            except Exception as exc:
                self.emit(
                    {
                        "ev": "error",
                        "id": req_id,
                        "code": "worker_error",
                        "message": f"{exc}\n{traceback.format_exc()}",
                    }
                )

    def _token_text(self, tid: int) -> str:
        if 0 <= tid < len(self.id_to_piece):
            return self.id_to_piece[tid]
        import torch

        decoded = self.tokenizer.decode(torch.tensor([tid], dtype=torch.long), decode_special_tokens=True)
        return decoded[0] if isinstance(decoded, list) else str(decoded)

    @staticmethod
    def _normalize_finish_reason(raw: Any) -> str:
        val = str(raw or "stop")
        if val in ("max_new_tokens", "length"):
            return "length"
        if val in ("stop_token", "stop_string", "eos_token", "stop"):
            return "stop"
        return val

    def step_generator(self) -> None:
        if self.generator is None or self.generator.num_remaining_jobs() == 0:
            return
        results = self.generator.iterate()
        fast_deltas: list[tuple[str, int, str]] = []
        batch: list[dict[str, Any]] = []
        for r in results:
            req_id = r.get("identifier")
            if req_id not in self.jobs:
                continue
            state = self.jobs[req_id]
            stage = r.get("stage")
            if stage == "prefill":
                total = int(r.get("max_progress", state["prompt_tokens"]))
                if total > self.max_chunk_size:
                    batch.append(
                        {
                            "ev": "prefill",
                            "id": req_id,
                            "done": int(r.get("curr_progress", 0)),
                            "total": total,
                        }
                    )
            elif stage == "streaming":
                text = r.get("text", "")
                tids = r.get("token_ids")
                token_id = 0
                if tids is not None and hasattr(tids, "numel") and tids.numel() > 0:
                    flat_ids = tids.reshape(-1)
                    token_id = int(flat_ids[-1].item())
                    state["completion_tokens"] += int(flat_ids.numel())
                elif text:
                    token_id = int(r.get("token_id", 0))
                    state["completion_tokens"] += 1

                if text:
                    lp_val: float | None = None
                    tprobs = r.get("token_probs")
                    if tprobs is not None and hasattr(tprobs, "numel") and tprobs.numel() > 0:
                        prob = float(tprobs.reshape(-1)[-1].item())
                        lp_val = math.log(max(prob, 1e-30))
                    elif r.get("logprob") is not None:
                        lp_val = float(r["logprob"])

                    top_lp: list[tuple[str, int, float]] = []
                    tk_ids = r.get("top_k_tokens")
                    tk_probs = r.get("top_k_probs")
                    if tk_ids is not None and tk_probs is not None and hasattr(tk_ids, "numel") and tk_ids.numel() > 0:
                        id_row = tk_ids.reshape(-1, tk_ids.shape[-1])[-1].tolist()
                        prob_row = tk_probs.reshape(-1, tk_probs.shape[-1])[-1].tolist()
                        for cand_id, cand_prob in zip(id_row, prob_row):
                            cid = int(cand_id)
                            top_lp.append((self._token_text(cid), cid, math.log(max(float(cand_prob), 1e-30))))
                    elif r.get("top_logprobs"):
                        top_lp = [(str(tok), int(tid), float(lp)) for tok, tid, lp in r["top_logprobs"]]

                    if lp_val is None and not top_lp:
                        fast_deltas.append((req_id, token_id, text))
                    else:
                        batch.append(
                            {
                                "ev": "delta",
                                "id": req_id,
                                "text": text,
                                "token_id": token_id,
                                "logprob": lp_val,
                                "top_logprobs": top_lp,
                            }
                        )
                if r.get("eos"):
                    acc = int(r.get("draft_accepted", 0))
                    tot = int(r.get("draft_total", 0))
                    self.mtp_totals["accepted"] += acc
                    self.mtp_totals["drafted"] += tot
                    final_comp = int(r.get("new_tokens", state["completion_tokens"]))
                    batch.append(
                        {
                            "ev": "done",
                            "id": req_id,
                            "finish_reason": self._normalize_finish_reason(r.get("eos_reason")),
                            "prompt_tokens": int(r.get("prompt_tokens", state["prompt_tokens"])),
                            "completion_tokens": final_comp,
                            "cached_tokens": int(r.get("cached_tokens", 0)),
                            "mtp_accepted": acc,
                            "mtp_drafted": tot,
                        }
                    )
                    del self.jobs[req_id]
        # Emit token deltas before terminal JSON events so FIFO socket order is preserved.
        while fast_deltas:
            chunk = fast_deltas[:65535]
            del fast_deltas[:65535]
            self.out_q.put(encode_delta_batch(chunk))
        if len(batch) == 1:
            self.emit(batch[0])
        elif batch:
            self.emit({"ev": "batch", "items": batch})

    def handle_command(self, cmd: dict[str, Any]) -> bool:
        op = cmd.get("op")
        if op == "shutdown":
            return False
        if op == "load":
            self.handle_load(cmd)
        elif op == "enqueue":
            self.handle_enqueue(cmd)
        elif op == "cancel":
            req_id = cmd["id"]
            self.pending_prep.discard(req_id)
            st = self.jobs.pop(req_id, None)
            if st is not None and self.generator is not None:
                self.generator.cancel(st["job"])
        elif op == "load_lora":
            self._apply_lora(cmd["path"], float(cmd.get("scaling", 1.0)))
            self.emit({"ev": "lora_status", "id": cmd["id"], "active_lora": self.active_lora})
        elif op == "unload_lora":
            if self.model is not None:
                self.model.set_loras([])
            self.active_lora = None
            self.emit({"ev": "lora_status", "id": cmd["id"], "active_lora": None})
        elif op == "tokenize":
            ids = self.tokenizer.encode(cmd["text"], add_bos=bool(cmd.get("add_bos", False)))
            self.emit({"ev": "tokens", "id": cmd["id"], "tokens": [int(x) for x in ids.flatten().tolist()]})
        elif op == "detokenize":
            import torch

            tensor = torch.tensor(cmd["tokens"], dtype=torch.long)
            text = self.tokenizer.decode(tensor)
            if isinstance(text, list):
                text = "".join(str(x) for x in text)
            self.emit({"ev": "detokenized", "id": cmd["id"], "text": str(text)})
        elif op == "stats":
            cache_cfg = self.plan.get("cache", {})
            cache_used = 0
            cache_max = int(cache_cfg.get("max_seq_len", 32768))
            if self.generator is not None and hasattr(self.generator, "get_cache_stats"):
                try:
                    cstats = self.generator.get_cache_stats()
                    cache_used = int(cstats.get("used_tokens", 0))
                    cache_max = int(cstats.get("max_tokens", cache_max))
                except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                    print(f"[tabby-go worker] cache stats unavailable: {exc}", file=sys.stderr, flush=True)
            self.emit(
                {
                    "ev": "stats",
                    "id": cmd["id"],
                    "active_jobs": len(self.jobs) + len(self.pending_prep),
                    "vram_mib": self.vram_mib(),
                    "kv_bits": [int(cache_cfg.get("k_bits", 16)), int(cache_cfg.get("v_bits", 16))],
                    "cpu_moe_bytes": int(self.plan.get("cpu_moe_bytes") or 0),
                    "qsa_lookups": self.qsa_stats["lookups"],
                    "qsa_misses": self.qsa_stats["misses"],
                    "qsa_fills_failed": self.qsa_stats["fills_failed"],
                    "mtp_accepted": self.mtp_totals["accepted"],
                    "mtp_drafted": self.mtp_totals["drafted"],
                    "cache_tokens_used": cache_used,
                    "cache_tokens_max": cache_max,
                }
            )
        return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    parser.add_argument("--clean-kernel-cache", action="store_true")
    args = parser.parse_args()

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(args.socket)

    cmd_q: queue.Queue[dict[str, Any] | None] = queue.Queue()
    out_q: queue.Queue[dict[str, Any] | bytes | None] = queue.Queue()
    ready_jobs_q: queue.Queue[dict[str, Any]] = queue.Queue()
    wake_ev = threading.Event()

    def reader() -> None:
        try:
            while True:
                msg = recv_frame(sock)
                if msg is None:
                    cmd_q.put(None)
                    wake_ev.set()
                    break
                cmd_q.put(msg)
                wake_ev.set()
        except Exception as exc:
            out_q.put({"ev": "error", "id": None, "code": "ipc_read", "message": str(exc)})
            cmd_q.put(None)
            wake_ev.set()

    def writer() -> None:
        try:
            while True:
                ev = out_q.get()
                if ev is None:
                    break
                buf = bytearray(ev if isinstance(ev, (bytes, bytearray)) else encode_frame(ev))
                done = False
                while True:
                    try:
                        nxt = out_q.get_nowait()
                    except queue.Empty:
                        break
                    if nxt is None:
                        done = True
                        break
                    buf.extend(nxt if isinstance(nxt, (bytes, bytearray)) else encode_frame(nxt))
                sock.sendall(buf)
                if done:
                    break
        except OSError as exc:
            print(f"[tabby-go worker] writer socket closed: {exc}", file=sys.stderr, flush=True)

    threading.Thread(target=reader, daemon=True).start()
    writer_thread = threading.Thread(target=writer, daemon=True)
    writer_thread.start()

    runtime = Exl3WorkerRuntime(out_q, ready_jobs_q, wake_ev, args.clean_kernel_cache)
    running = True
    while running:
        if not runtime.jobs and cmd_q.empty() and ready_jobs_q.empty():
            wake_ev.clear()
            if cmd_q.empty() and ready_jobs_q.empty():
                wake_ev.wait(timeout=0.05)

        batch_cmds: list[dict[str, Any] | None] = []
        while True:
            try:
                batch_cmds.append(cmd_q.get_nowait())
            except queue.Empty:
                break
        for cmd in batch_cmds:
            if cmd is None:
                running = False
                break
            try:
                running = runtime.handle_command(cmd)
            except Exception as exc:
                runtime.emit({"ev": "error", "id": cmd.get("id"), "code": "worker_error", "message": f"{exc}\n{traceback.format_exc()}"})
            if not running:
                break
        if not running:
            break

        runtime.drain_ready_jobs()
        if not runtime.jobs:
            continue
        try:
            runtime.step_generator()
        except Exception as exc:
            runtime.emit({"ev": "error", "id": None, "code": "iterate_error", "message": f"{exc}\n{traceback.format_exc()}"})

    runtime.close()
    out_q.put(None)
    writer_thread.join(timeout=1.0)
    sock.close()


if __name__ == "__main__":
    main()
