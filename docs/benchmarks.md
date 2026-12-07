# Glacier.Serve Benchmarks

Measurements collected on physical hardware in `Release` x64 configuration (`.NET 10.0.15`), reporting the median of 5 quiet runs.

## Test Workstation

- **CPU:** AMD Ryzen AI 9 HX 370 (12 cores / 24 logical threads, Zen 5 AVX-512)
- **Discrete GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, `sm_89`)
- **Integrated GPU:** AMD Radeon 890M Graphics
- **Memory & OS:** 31 GB RAM, Windows 11 (`10.0.26300.0`)
- **Runtime:** `.NET 10.0.15` (Release x64)

## Commands

```powershell
# Default SIMD parser, radix router, and 1024-token PagedAttention benchmark
dotnet run --project benchmarks/Glacier.Serve.Benchmarks/Glacier.Serve.Benchmarks.csproj -c Release

# Full BenchmarkDotNet microbenchmark run
dotnet run --project benchmarks/Glacier.Serve.Benchmarks/Glacier.Serve.Benchmarks.csproj -c Release -- --bdn --filter "*"

# Optional end-to-end GGUF reasoning-loop harness (requires a local .gguf model)
dotnet run --project benchmarks/Glacier.Serve.Benchmarks/Glacier.Serve.Benchmarks.csproj -c Release -- --rec1 --model path/to/model.gguf
```

## Measured Microbenchmarks

| Benchmark | Baseline | Optimized (Median / Current) | Speedup | Scope |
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
| `OpenAiToolCallHelper.ExtractToolCallsAndReasoning` | `Gemma4` + `<|channel>thought` (`50,000` iters) | `3.827 us/op` | `261,307 ops/s` | `4,920 B/op` |
| `OpenAiToolCallHelper.FormatAssistantToolCalls` | `Gemma4` tool call serialization (`50,000` iters) | `1.329 us/op` | `752,363 ops/s` | `1,208 B/op` |
| `GlacierServeApp.IsBearerAuthorized` | `SHA-256` + `CryptographicOperations.FixedTimeEquals` (`1,000,000` iters) | `367.6 ns/op` | `2,720,669 checks/s` | `0.0 B/op` |
| `GlacierServeApp` Loopback Pre-Body `401` | `POST` claiming `Content-Length: 1048576` rejected before body read (`200` conns) | `0.554 ms/conn` | `1,806 conns/s` | — |
| `GlacierServeApp` Loopback `TE+CL` Smuggling `400` | `Transfer-Encoding: chunked` + `Content-Length` rejected (`200` conns) | `0.503 ms/conn` | `1,986 conns/s` | — |

## Optimization Notes

- **`HttpSimdParser`:** Replaced multi-tier byte-search cascades and byte-by-byte header/path validation loops with `span.IndexOf` / `span.IndexOfAny`, overlapping `Vector256`/`Vector128` CTL/OWS range checks, and unaligned integer comparisons for HTTP versions and verbs (`ParseMethod`).
- **`RadixTreeRouter`:** Added a contiguous `StaticFirstBytes` lookup array per `RadixNode` to avoid pointer-chasing `Prefix[0]` across child arrays, applied `[SkipLocalsInit]` to `TryMatch` / `MatchNode`, and flattened static-only tree descent into an iterative loop.
- **PagedAttention (`PagedAttentionKernel`, `PagedBlockPool`, `BlockTable`):** Added single-entry validation (`EnsureHostAccess`), hoisted block base pointers out of inner token loops, switched power-of-two block indexing in `BlockTable` to shifts/masks, and paired GQA query heads sharing a KV head (`ComputePairAvx512Dim128`) so each 128-dim Key and Value vector loads once per pair across 16 ZMM accumulators.
