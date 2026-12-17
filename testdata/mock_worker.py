#!/usr/bin/env python3
"""Deterministic UDS mock worker matching workers/exl3_worker.py wire framing."""

from __future__ import annotations

import argparse
import json
import socket
import struct
import threading
import time
from pathlib import Path
from typing import Any


def read_exact(sock: socket.socket, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def recv_frame(sock: socket.socket) -> dict[str, Any] | None:
    hdr = read_exact(sock, 4)
    if hdr is None:
        return None
    (size,) = struct.unpack(">I", hdr)
    body = read_exact(sock, size)
    if body is None:
        return None
    return json.loads(body.decode("utf-8"))


def send_frame(sock: socket.socket, obj: dict[str, Any]) -> None:
    raw = json.dumps(obj).encode("utf-8")
    sock.sendall(struct.pack(">I", len(raw)) + raw)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    parser.add_argument("--clean-kernel-cache", action="store_true")
    args = parser.parse_args()

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(args.socket)
    send_lock = threading.Lock()
    cancelled: set[str] = set()
    cancel_lock = threading.Lock()
    active_lora: dict[str, Any] | None = None
    last_prompt = ""

    def emit(obj: dict[str, Any]) -> None:
        with send_lock:
            send_frame(sock, obj)

    def run_job(cmd: dict[str, Any]) -> None:
        nonlocal last_prompt
        req_id = cmd["id"]
        prompt = cmd["prompt"]
        last_prompt = prompt

        if "MODE:SLEEP" in prompt:
            for step in range(40):
                with cancel_lock:
                    if req_id in cancelled:
                        cancelled.discard(req_id)
                        return
                time.sleep(0.02)
                if step == 0:
                    emit({"ev": "delta", "id": req_id, "text": "waiting", "token_id": 10})
            emit(
                {
                    "ev": "done",
                    "id": req_id,
                    "finish_reason": "stop",
                    "prompt_tokens": 12,
                    "completion_tokens": 1,
                    "cached_tokens": 4,
                }
            )
            return

        if "MODE:LOOP_OUTPUT" in prompt:
            # Repeat an 8-token cycle 6 times.
            for rep in range(48):
                with cancel_lock:
                    if req_id in cancelled:
                        return
                tid = 100 + (rep % 8)
                emit({"ev": "delta", "id": req_id, "text": f"t{tid} ", "token_id": tid})
                time.sleep(0.001)
            emit({"ev": "done", "id": req_id, "finish_reason": "stop", "prompt_tokens": 8, "completion_tokens": 48})
            return

        if "MODE:TOOL" in prompt:
            tokens = ["<think>", "plan", "</think>", "<tool_call>", '{"name":"ping","arguments":{"x":1}}', "</tool_call>"]
        elif "MODE:QWEN4_TOOL" in prompt:
            tokens = ["<tool_call>", "<function=ping>", "<parameter=x>\nhello\n</parameter>", "</function>", "</tool_call>"]
        else:
            tokens = ["<think>", "ok", "</think>", "hello", " world"]

        if cmd.get("logprobs"):
            emit(
                {
                    "ev": "delta",
                    "id": req_id,
                    "text": tokens[0],
                    "token_id": 42,
                    "logprob": -0.1,
                    "top_logprobs": [[tokens[0], 42, -0.1], ["alt", 43, -1.2]],
                }
            )
            tokens = tokens[1:]

        # Test worker batch unpacking on multi-token responses.
        if len(tokens) > 1:
            batch = [{"ev": "delta", "id": req_id, "text": tok, "token_id": 50 + idx} for idx, tok in enumerate(tokens)]
            emit({"ev": "batch", "items": batch})
        elif len(tokens) == 1:
            emit({"ev": "delta", "id": req_id, "text": tokens[0], "token_id": 50})

        emit(
            {
                "ev": "done",
                "id": req_id,
                "finish_reason": "stop",
                "prompt_tokens": max(4, len(prompt) // 4),
                "completion_tokens": len(tokens) + (1 if cmd.get("logprobs") else 0),
                "cached_tokens": 8,
            }
        )

    while True:
        cmd = recv_frame(sock)
        if cmd is None or cmd.get("op") == "shutdown":
            break
        op = cmd.get("op")
        if op == "load":
            model_dir = Path(cmd["model_dir"])
            max_seq = int(cmd.get("plan", {}).get("cache", {}).get("max_seq_len", 32768))
            emit(
                {
                    "ev": "ready",
                    "model_id": model_dir.name,
                    "vocab_size": 151936,
                    "max_seq": max_seq,
                    "bpw": 4.0,
                    "head_bits": 6,
                    "speculative_mode": cmd.get("plan", {}).get("speculative", {}).get("mode", "none"),
                    "load_s": 0.05,
                    "vram_mib": 1024.0,
                }
            )
        elif op == "enqueue":
            threading.Thread(target=run_job, args=(cmd,), daemon=True).start()
        elif op == "cancel":
            with cancel_lock:
                cancelled.add(cmd["id"])
        elif op == "tokenize":
            txt = cmd.get("text", "")
            emit({"ev": "tokens", "id": cmd["id"], "tokens": [ord(c) for c in txt]})
        elif op == "detokenize":
            toks = cmd.get("tokens", [])
            emit({"ev": "detokenized", "id": cmd["id"], "text": "".join(chr(int(t)) for t in toks)})
        elif op == "load_lora":
            p = cmd["path"]
            active_lora = {"name": Path(p).name, "path": p, "scaling": float(cmd.get("scaling", 1.0))}
            emit({"ev": "lora_status", "id": cmd["id"], "active_lora": active_lora})
        elif op == "unload_lora":
            active_lora = None
            emit({"ev": "lora_status", "id": cmd["id"], "active_lora": None})
        elif op == "stats":
            emit(
                {
                    "ev": "stats",
                    "id": cmd["id"],
                    "active_jobs": 0,
                    "vram_mib": 1024.0,
                    "kv_bits": [16, 16],
                    "cache_tokens_used": len(last_prompt) // 4,
                    "cache_tokens_max": 32768,
                }
            )

    sock.close()


if __name__ == "__main__":
    main()
