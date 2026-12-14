# Glacier.Serve Benchmarks

Measurements come from physical hardware in `Release` x64 configuration (`.NET 10.0.15`).

## Test Workstation

- **CPU:** AMD Ryzen AI 9 HX 370 (12 cores / 24 logical threads, Zen 5 AVX-512)
- **Discrete GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, `sm_89`)
- **Integrated GPU:** AMD Radeon 890M Graphics
- **Memory & OS:** 31 GB RAM, Windows 11 (`10.0.26300.9974`)
- **Runtime:** `.NET 10.0.15` (Release x64, `X64 RyuJIT x86-64-v4`)

## Commands

```powershell
# Default SIMD parser, radix router, and 1024-token PagedAttention benchmark
dotnet run --project benchmarks/Glacier.Serve.Benchmarks/Glacier.Serve.Benchmarks.csproj -c Release

# Model serving BenchmarkDotNet suite (DynamicMicroBatcher, KServe gRPC, JSON codec, TrafficSplitPolicy)
dotnet run --project benchmarks/Glacier.Serve.Benchmarks/Glacier.Serve.Benchmarks.csproj -c Release -- --job short --filter *ModelServingBenchmarks*

# Optional end-to-end GGUF reasoning-loop harness (requires a local .gguf model)
dotnet run --project benchmarks/Glacier.Serve.Benchmarks/Glacier.Serve.Benchmarks.csproj -c Release -- --rec1 --model path/to/model.gguf
```

> [!NOTE]
> In offline environments without NuGet vulnerability feed access, set `$env:NuGetAudit = 'false'` before invoking BenchmarkDotNet so child restore runs skip remote audit lookups.

## Model Serving, Micro-Batching & gRPC Framing (`BenchmarkDotNet v0.15.8`, `ShortRun`)

| Method | Mean | StdDev | Gen0 | Allocated | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `TrafficSplitPolicy.SelectRoute` | `6.724 ns` | `0.569 ns` | `—` | `0 B` | Atomic stride canary routing |
| `KServeGrpcCodec Decode Framed [8x16 FP32]` | `473.423 ns` | `2.965 ns` | `0.0496` | `2,832 B` | 5-byte gRPC deframe + Protobuf decode |
| `KServeGrpcCodec Encode+Frame+Deframe+Decode [8x16 FP32]` | `1,216.539 ns` | `92.049 ns` | `0.1183` | `6,784 B` | Full wire round-trip, zero `Grpc.AspNetCore` |
| `ModelTensorJsonCodec Parse+Write [8x16 FP32]` | `10,617.925 ns` | `905.986 ns` | `0.0153` | `1,424 B` | `JsonDocument` parse + pooled `Utf8JsonWriter` |
| `DynamicMicroBatcher Ragged [8x4..25]` | `8,284.867 ns` | `367.295 ns` | `0.1221` | `7,060 B` | 8 concurrent variable-length callers + `_lengths` |
| `DynamicMicroBatcher Fixed [8x16]` | `10,302.372 ns` | `886.120 ns` | `0.0916` | `5,862 B` | 8 concurrent fixed callers + unbatching |

## Measured HTTP Core & PagedAttention Microbenchmarks

| Benchmark | Baseline | Optimized (Median) | Speedup | Scope |
| :--- | ---: | ---: | ---: | :--- |
| `HttpSimdParser.TryParseRequestLine` | 18.4 ns/op (54.27 M req/s) | 15.1 ns/op (66.11 M req/s) | 1.22x | 2,000,000 iterations |
| `HttpSimdParser.TryParseHeader` | 37.3 ns/op (26.82 M headers/s) | 11.9 ns/op (83.92 M headers/s) | 3.13x | 2,000,000 iterations |
| `RadixTreeRouter.TryMatch` (`/api/v1/workspaces/{wsId}/documents/{docId}`) | 201.9 ns/op (4.95 M matches/s) | 143.5 ns/op (6.97 M matches/s) | 1.41x | 2,000,000 iterations |
| `PagedAttentionKernel.ComputeAttention` (1,024 ctx, 32Q/8KV heads, dim 128) | 239.45 us/step (4,176 steps/s) | 116.94 us/step (8,551 steps/s) | 2.05x | 1,000 iterations |

## Dialect Tool-Call Parsing & Pre-Body Ingress Security (Release)

Measured in `Release` (`net10.0`, warmup + `GC.GetAllocatedBytesForCurrentThread()`):

| Operation | Workload | Latency | Throughput | Allocations |
| :--- | :--- | ---: | ---: | ---: |
| `OpenAiToolCallHelper.ExtractToolCallsAndReasoning` | `QwenXml` + `<think>` block (`50,000` iters) | `4.912 us/op` | `203,570 ops/s` | `5,448 B/op` |
| `OpenAiToolCallHelper.ExtractToolCallsAndReasoning` | `Gemma4` + `<\|channel>thought` (`50,000` iters) | `3.827 us/op` | `261,307 ops/s` | `4,920 B/op` |
| `OpenAiToolCallHelper.FormatAssistantToolCalls` | `Gemma4` tool call serialization (`50,000` iters) | `1.329 us/op` | `752,363 ops/s` | `1,208 B/op` |
| `GlacierServeApp.IsBearerAuthorized` | `SHA-256` + `CryptographicOperations.FixedTimeEquals` (`1,000,000` iters) | `367.6 ns/op` | `2,720,669 checks/s` | `0.0 B/op` |
| `GlacierServeApp` Loopback Pre-Body `401` | `POST` claiming `Content-Length: 1048576` rejected before body read (`200` conns) | `0.554 ms/conn` | `1,806 conns/s` | — |
| `GlacierServeApp` Loopback `TE+CL` Smuggling `400` | `Transfer-Encoding: chunked` + `Content-Length` rejected (`200` conns) | `0.503 ms/conn` | `1,986 conns/s` | — |

## OpenAI Multimodal Media Endpoints (Live Loopback, Release x64)

Measured end-to-end over `127.0.0.1` via `GlacierServeApp` + `OpenAiMediaEndpointsTests` (`Release`, `.NET 10`, Ryzen AI 9 HX 370 + RTX 4060 CUDA + Radeon 890M HIP):

| Endpoint | Model / Payload | Measured Latency | Throughput / Quality |
| :--- | :--- | ---: | :--- |
| `POST /v1/audio/speech` | Local `kitten-nano.safetensors` (`7.88s` 24 kHz WAV + raw PCM) | `856 ms` | **`9.19x` Real-Time** (`RTF = 0.109`, `378,044 B` WAV / `378,000 B` PCM) |
| `POST /v1/embeddings` | Local `embeddinggemma-2-Q8_0.gguf` (`768d` text) | `173 ms` | Unit L2-normalized (`||v||_2 = 1.000`) |
| `POST /v1/embeddings` | Local `embeddinggemma-2-Q8_0.gguf` + `mmproj` (`256d` mixed Text + 2x PNG + 24 kHz WAV batch) | End-to-end HTTP batch | `Cos(text_red, red_png) = 0.7395 > Cos(text_red, blue_png) = 0.6766` |
| `GET /v1/media/capabilities` | `MediaStageOrchestrator.PlanForHardware()` | Live silicon probe | `DualGpuDisaggregated` (DiT=`Cuda` RTX 4060, VAE=`Hip` Radeon 890M) |
| `LocalMediaToolSuite -> Serve` | All 4 `Glacier.Agent` tools (`speak_text`, `transcribe_audio`, `generate_image`, `embed_media`) | Full loopback round-trip | 4/4 tools verified over `SocketsHttpHandler` loopback proxy bypass |

## Optimization Notes

- **`HttpSimdParser`:** Uses `span.IndexOf`, `span.IndexOfAny`, overlapping `Vector256`/`Vector128` CTL/OWS range checks, and unaligned integer comparisons for HTTP versions and verbs.
- **`RadixTreeRouter`:** Uses contiguous `StaticFirstBytes` lookup arrays per `RadixNode`, `[SkipLocalsInit]`, and iterative static-only tree descent.
- **`KServeGrpcCodec`:** Encodes and decodes 5-byte big-endian gRPC frames and Protobuf wire tags directly over `ReadOnlySpan<byte>` and `ArrayBufferWriter<byte>` with zero reflection.
- **PagedAttention (`PagedAttentionKernel`, `PagedBlockPool`, `BlockTable`):** Validates host access once, hoists block base pointers out of inner loops, uses bit-shift block indexing, and pairs GQA query heads in `ComputePairAvx512Dim128`.
