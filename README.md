<div align="center">

<h1>tabby-go</h1>

<p>Drop-in TabbyAPI HTTP server for ExLlamaV3 in Go.</p>

<p>
  <a href="go.mod"><img src="https://img.shields.io/badge/go-1.23+-00ADD8.svg" alt="Go 1.23+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License"></a>
</p>

<p>
  <a href="#about">About</a> |
  <a href="#getting-started">Getting Started</a> |
  <a href="#tests">Tests</a> |
  <a href="#credits">Credits</a>
</p>

</div>

## About

tabby-go is a drop-in Go replacement for [TabbyAPI](https://github.com/theroyallab/tabbyAPI) that runs [ExLlamaV3](https://github.com/turboderp-org/exllamav3) directly through a thin embedded Python worker, moving HTTP handling, SSE streaming, chat template rendering, and admission scheduling out of Python so the worker stays dedicated to GPU batch execution.

- Cuts high-concurrency TTFT and scheduling overhead by offloading HTTP/SSE framing, [hfjinja](https://github.com/Honkware/hfjinja) prompt rendering, 7-family incremental tool/thinking parsing, and `O(W)` loop detection into Go, streaming token deltas over buffered Unix sockets with compact binary frames.
- Eliminates idle decode stalls under load via zero-cooldown prefill admission (`prefill_cooldown: 0` with configurable `shared_chunk_size`), FIFO wait queues with a bounded-aging fast lane for short requests, KV headroom tracking, immediate client-disconnect cancellation, and `--replicas` prefix-sticky data parallelism.
- Compatible with TabbyAPI `config.yml` and `api_tokens.yml` files, serving OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`), Anthropic (`/v1/messages`), TabbyAPI admin/model/LoRA/token routes, and Prometheus `/metrics`.

## Getting Started

Download a prebuilt static binary from [Releases](https://github.com/Honkware/tabby-go/releases/latest) (no Go required). On Linux x86_64:

```sh
curl -fsSL https://github.com/Honkware/tabby-go/releases/latest/download/tabby-go-linux-amd64 -o tabby-go && chmod +x tabby-go
```

Or install from source with [Go 1.23+](https://go.dev/dl/):

```sh
go install github.com/Honkware/tabby-go/cmd/tabby-go@latest
```

```sh
git clone https://github.com/Honkware/tabby-go
cd tabby-go
go build -o tabby-go ./cmd/tabby-go
```

Launch from your existing TabbyAPI directory (auto-discovers `./venv` or `$VIRTUAL_ENV`, or pass `--python`):

```sh
./tabby-go --model /path/to/model-exl3 --max-seq-len 32768 --max-batch-size 64
```

Or pass an existing YAML config ([config.example.yml](config.example.yml)):

```sh
cp config.example.yml config.yml
./tabby-go --config config.yml
```

## Tests

```sh
go vet ./...
go test -count=1 -race ./...
```

## Credits

- [TabbyAPI](https://github.com/theroyallab/tabbyAPI) for the original ExLlama server API, config format, and workflow design.
- [ExLlamaV3](https://github.com/turboderp-org/exllamav3) for the underlying quantization format and CUDA inference engine.
- [MiniJinja](https://github.com/mitsuhiko/minijinja) for the Jinja engine powering [hfjinja](https://github.com/Honkware/hfjinja) chat template rendering.

## License

MIT.
