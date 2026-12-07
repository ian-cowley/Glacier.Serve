![Glacier.Serve Banner](assets/glacier_serve_banner.jpg)

# Glacier.Serve

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![.NET 10](https://img.shields.io/badge/.NET-10.0-purple.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![NuGet](https://img.shields.io/nuget/v/Glacier.Serve.svg)](https://www.nuget.org/packages/Glacier.Serve/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-66fcf1.svg)](https://glaciersoftware.dev/)

`Glacier.Serve` is a Native AOT HTTP server and continuous-batching LLM inference engine for .NET 10. It combines a `System.IO.Pipelines` SIMD HTTP/1.1 parser and radix router with paged KV-cache management so multiple concurrent prompts share GPU or CPU memory without large static allocations.

It is built for .NET developers embedding OpenAI-compatible (`/v1/*`) and Ollama-compatible (`/api/*`) model serving, or streaming columnar DataFrames and tensors over HTTP without Kestrel or Python sidecars.

## Install

```powershell
dotnet add package Glacier.Serve
```

## Quick Start

```csharp
using Glacier.Serve.Inference.Batching;
using Glacier.Serve.Inference.Http;
using Glacier.Serve.Server;

using var engine = new ContinuousBatchEngine("models/Qwen2.5-7B-Instruct-Q4_K_M.gguf", totalKvBlocks: 1024);

using var app = GlacierServeApp.CreateBuilder()
    .UsePort(5055)
    .Build();

app.MapInference(engine, defaultModelName: "qwen2.5-7b-instruct");
await app.StartAsync();
```

Query the running server with standard OpenAI or Ollama clients:

```powershell
curl http://127.0.0.1:5055/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\":\"qwen2.5-7b-instruct\",\"messages\":[{\"role\":\"user\",\"content\":\"Explain PagedAttention:\"}],\"max_tokens\":64,\"stream\":true}"
```

## What You Can Do

- **Serve OpenAI & Ollama APIs (`MapInference`):** Expose `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/api/chat`, `/api/generate`, `/api/tags`, `/health`, and `/metrics` with SSE and NDJSON streaming, dialect-aware OpenAI tool calling (`QwenXml`, `Gemma4`, `GenericJson` via `OpenAiToolCallHelper.DetectDialect`), and automatic `<think>` / Gemma-4 `<|think|>` thinking-mode detection.
- **Run continuous batching with paged KV caches (`ContinuousBatchEngine`):** Admits and evicts sequences at every decode tick, interleaves chunked prompt prefill (`PrefillChunkSize = 128`), supports `Fp32`, `Fp16`, `Fp8`, `Q8_0`, and `Q4_0` KV cache precision, prefix block sharing with copy-on-write, LoRA adapters, and speculative decoding.
- **Harden HTTP ingress (`GlacierServeBuilder`):** Configure TLS 1.3 (`UseTls`, optional `allowLegacyTls12`) with negotiated cipher telemetry, pre-body constant-time Bearer token auth (`UseBearerAuth`), header-count & smuggling guards, connection admission caps (`WithMaxConcurrentConnections` returning `503`), Slowloris header timeouts (`WithHeaderTimeout` returning `408`), default `500` error redaction (`UseDetailedErrors`), and max body sizes.
- **Stream DataFrames & tensors:** Write `Glacier.Polaris` `DataFrame` payloads as Arrow IPC or JSON, and stream binary/JSON `Glacier.Tensor` weights over chunked `PipeWriter` responses.
- **Add sleep consolidation & sandboxed peer bounce:** Wire `AutonomousSleepDaemon` / `SleepMemoryService` (`/api/sleep/status`, `/api/sleep/trigger`) and `PeerBounceService` (`MapPeerBounce`) for background distillation and compiler-verified retries.

## Platform & Compatibility

`Glacier.Serve` targets `.NET 10` (`net10.0`) with source-generated serialization (`ServeJsonContext`). Inference execution uses CUDA FP16 via `CudaPagedTransformerRunner` when a supported NVIDIA GPU is present and falls back automatically to SIMD `PagedTransformerRunner` on CPU.

## Benchmarks

Measured on this workstation (`.NET 10.0.15` Release x64, `AMD Ryzen AI 9 HX 370`, median of 5 runs):

| Operation | Baseline | Optimized | Measured Throughput | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `HttpSimdParser.TryParseRequestLine` | 18.4 ns/op | 15.1 ns/op | 66.11 M req/s | SIMD line scan + unaligned version check |
| `HttpSimdParser.TryParseHeader` | 37.3 ns/op | 11.9 ns/op | 83.92 M headers/s | Overlapping Vector256 CTL validation + OWS trim |
| `RadixTreeRouter.TryMatch` | 201.9 ns/op | 143.5 ns/op | 6.97 M matches/s | Parameterized route, `StaticFirstBytes` index |
| `PagedAttentionKernel.ComputeAttention` | 239.45 us/step | 116.94 us/step | 8,551 steps/s | 1,024-token GQA 32Q/8KV, paired AVX-512 K/V reuse |
| `OpenAiToolCallHelper.ExtractToolCallsAndReasoning` | — | 3.827 / 4.912 us/op | 261k / 204k ops/s | `Gemma4` (`<\|channel>thought`) / `QwenXml` (`<think>`) |
| `GlacierServeApp.IsBearerAuthorized` | — | 367.6 ns/op | 2.72 M checks/s | `0.0 B/op` pre-body SHA-256 + `FixedTimeEquals` |

See [docs/benchmarks.md](docs/benchmarks.md) for reproduction commands and the optional REC-1 GGUF reasoning-loop harness.

## Documentation

- [User Manual](docs/manual.md) — Server builder API, OpenAI/Ollama/metrics endpoints, continuous batching, sleep consolidation, Peer Bounce, and DataFrame/tensor streaming
- [Architecture](docs/architecture.md) — Socket pipeline, radix router, paged KV block tables, continuous batching loop, and AOT JSON serialization
- [Benchmarks](docs/benchmarks.md) — Microbenchmark commands and optional REC-1 GGUF suite
- [PagedAttention & YaRN RoPE](docs/explanation/paged_yarn_rope_serving.md) — 1M-context virtual block addressing and YaRN phase invariance
- [OpenAI Wire Reference](docs/reference/chat_formatting_and_stop_tokens.md) — Endpoint schemas, stop-token suppression, and SSE chunk format
- [Changelog](CHANGELOG.md) — Release history (`v1.1.1` – `v1.9.5`)

## License & Credits

Licensed under the [MIT License](LICENSE).

Developed by Ian Cowley, Antigravity (Google DeepMind) and Claude.
