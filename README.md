![Glacier.Serve Banner](assets/banner.jpg)

# Glacier.Serve

[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![NuGet](https://img.shields.io/nuget/v/Glacier.Serve.svg)](https://www.nuget.org/packages/Glacier.Serve/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)

`Glacier.Serve` is a Native AOT HTTP server and multi-protocol inference engine for .NET 10+. It pairs a SIMD HTTP/1.1 parser and radix router with continuous LLM batching. It also provides dynamic tensor micro-batching and KServe v2 / TensorFlow Serving v1 endpoints without Kestrel or Python sidecars.

## Install

```powershell
dotnet add package Glacier.Serve
```

## Quick Start

### Serve Generic Models (TF Serving v1, KServe v2 REST/Binary & gRPC)

```csharp
using Glacier.Serve.Inference.Http;
using Glacier.Serve.Models;
using Glacier.Serve.Server;

await using var registry = new ModelRegistry();
var meta = new ModelMetadata(
    "linear",
    "1",
    "glacier",
    [new ModelTensorSpec("x", ModelDataType.FP32, [-1, 2])],
    [new ModelTensorSpec("y", ModelDataType.FP32, [-1, 1])]);

await registry.LoadVersionAsync("linear", "1", new DelegateModelPredictor(meta, (inputs, _) =>
{
    var x = inputs[0].AsFloatSpan();
    return ValueTask.FromResult<IReadOnlyList<ModelTensor>>([
        ModelTensor.FromFloats("y", [1, 1], [x[0] + x[1]])
    ]);
}), new ModelWarmupOptions(Iterations: 3));

using var app = GlacierServeApp.CreateBuilder().UsePort(5055).Build();
app.MapModelServingEndpoints(registry);
await app.StartAsync();
```

### Serve GGUF LLMs (OpenAI & Ollama)

```csharp
using Glacier.Serve.Inference.Batching;
using Glacier.Serve.Inference.Http;
using Glacier.Serve.Server;

using var engine = new ContinuousBatchEngine("models/Qwen2.5-7B-Instruct-Q4_K_M.gguf", totalKvBlocks: 1024);
using var app = GlacierServeApp.CreateBuilder().UsePort(5055).Build();
app.MapInference(engine, defaultModelName: "qwen2.5-7b-instruct");
await app.StartAsync();
```

## What You Can Do

- **Host multi-version models (`ModelRegistry`):** Load `IModelPredictor` versions, run `ModelWarmupRunner` checks before `Ready`, hot-swap via `PromoteVersion`, drain in-flight requests in `UnloadVersionAsync`, and split traffic with `TrafficSplitPolicy` canary and async shadow mirroring.
- **Micro-batch fixed and ragged tensors (`DynamicMicroBatcher`):** Group concurrent requests up to `MaxBatchSize` or `MaxBatchDelayMs`, zero-pad ragged dimensions with `{name}_lengths` `INT32` metadata, and unbatch results back to each caller.
- **Expose TensorFlow Serving v1 & KServe v2:** Serve `/v1/models/*` (`instances` and `inputs`), `/v2/health/*`, `/v2/models/*` (JSON and `Inference-Header-Content-Length` binary extension), and native `application/grpc` Protobuf frames via `KServeGrpcCodec`.
- **Run continuous LLM batching (`ContinuousBatchEngine`):** Expose OpenAI (`/v1/*`) and Ollama (`/api/*`) APIs with paged KV memory (`Fp32` to `Q4_0`), prefix sharing, LoRA adapters, speculative decoding, and dialect-aware tool calling.
- **Harden HTTP ingress (`GlacierServeBuilder`):** Configure TLS 1.3 (`UseTls`), pre-body Bearer authentication (`UseBearerAuth`), connection caps (`WithMaxConcurrentConnections`), header timeouts (`WithHeaderTimeout`), and DataFrame/tensor streaming.

## Platform & Compatibility

`Glacier.Serve` targets `.NET 10` (`net10.0`) with `IsAotCompatible=true`, `EnableTrimAnalyzer=true`, and source-generated JSON (`ServeJsonContext` and `ModelServeJsonContext`). GPU execution uses CUDA via `CudaPagedTransformerRunner` when present and falls back to CPU SIMD (`PagedTransformerRunner`).

## Benchmarks

Measured on physical hardware (`.NET 10.0.15` Release x64, `AMD Ryzen AI 9 HX 370`):

| Operation | Latency / Mean | Throughput / Alloc | Notes |
| :--- | ---: | ---: | :--- |
| `TrafficSplitPolicy.SelectRoute` | `6.72 ns/op` | `148.7 M/s` (`0 B`) | Exact basis-point canary routing |
| `KServeGrpcCodec` Decode Framed `[8x16 FP32]` | `473.4 ns/op` | `2.11 M/s` (`2,832 B`) | Pure C# AOT Protobuf wire parser |
| `KServeGrpcCodec` Round-Trip `[8x16 FP32]` | `1.22 us/op` | `822k/s` (`6,784 B`) | Encode, frame, deframe, decode |
| `ModelTensorJsonCodec` Parse+Write `[8x16 FP32]` | `10.62 us/op` | `94.2k/s` (`1,424 B`) | `JsonDocument` + `Utf8JsonWriter` |
| `DynamicMicroBatcher` Fixed `[8x16]` | `10.30 us/batch` | `97.1k batches/s` | 8 concurrent callers, batched & unbatched |
| `DynamicMicroBatcher` Ragged `[8x4..25]` | `8.28 us/batch` | `120.7k batches/s` | Zero-padding + `_lengths` + unbatching |
| `HttpSimdParser.TryParseRequestLine` | `15.1 ns/op` | `66.11 M req/s` | SIMD line scan (`2M` iters) |
| `HttpSimdParser.TryParseHeader` | `11.9 ns/op` | `83.92 M headers/s` | `Vector256` CTL check + OWS trim |
| `RadixTreeRouter.TryMatch` | `143.5 ns/op` | `6.97 M matches/s` | Parameterized route, `StaticFirstBytes` |
| `PagedAttentionKernel.ComputeAttention` | `116.94 us/step` | `8,551 steps/s` | 1,024-ctx GQA 32Q/8KV, AVX-512 |

See [docs/benchmarks.md](docs/benchmarks.md) for reproduction commands and full tables.

## Documentation

- [User Manual](docs/manual.md) — Server builder, `ModelRegistry`, `DynamicMicroBatcher`, TF Serving v1, KServe v2 REST/gRPC, and LLM endpoints
- [Architecture](docs/architecture.md) — Ingress pipeline, model lifecycle, micro-batching, protocol codecs, and paged KV caches
- [Benchmarks](docs/benchmarks.md) — BenchmarkDotNet suites and measured workstation telemetry
- [PagedAttention & YaRN RoPE](docs/explanation/paged_yarn_rope_serving.md) — Virtual block addressing and YaRN phase invariance
- [OpenAI Wire Reference](docs/reference/chat_formatting_and_stop_tokens.md) — Endpoint schemas, stop tokens, and SSE chunks
- [Changelog](CHANGELOG.md) — Release history (`v1.1.1` – `v1.10.0`)

## License & Credits

Licensed under the [MIT License](LICENSE).

Developed by Ian Cowley, Antigravity (Google DeepMind) and Claude.
