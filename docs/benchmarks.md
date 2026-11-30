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

| Benchmark | Baseline | Optimized (Median) | Speedup | Scope |
| :--- | ---: | ---: | ---: | :--- |
| `HttpSimdParser.TryParseRequestLine` | 18.4 ns/op (54.27 M req/s) | 15.0 ns/op (66.48 M req/s) | 1.23x | 2,000,000 iterations |
| `HttpSimdParser.TryParseHeader` | 37.3 ns/op (26.82 M headers/s) | 9.6 ns/op (103.97 M headers/s) | 3.89x | 2,000,000 iterations |
| `RadixTreeRouter.TryMatch` (`/api/v1/workspaces/{wsId}/documents/{docId}`) | 201.9 ns/op (4.95 M matches/s) | 70.3 ns/op (14.21 M matches/s) | 2.87x | 2,000,000 iterations |
| `PagedAttentionKernel.ComputeAttention` (1,024 ctx, 32Q/8KV heads, dim 128) | 239.45 us/step (4,176 steps/s) | 110.62 us/step (9,040 steps/s) | 2.16x | 1,000 iterations |

## Optimization Notes

- **`HttpSimdParser`:** Replaced multi-tier byte-search cascades and byte-by-byte header/path validation loops with `span.IndexOf` / `span.IndexOfAny`, overlapping `Vector256`/`Vector128` CTL/OWS range checks, and unaligned integer comparisons for HTTP versions and verbs (`ParseMethod`).
- **`RadixTreeRouter`:** Added a contiguous `StaticFirstBytes` lookup array per `RadixNode` to avoid pointer-chasing `Prefix[0]` across child arrays, applied `[SkipLocalsInit]` to `TryMatch` / `MatchNode`, and flattened static-only tree descent into an iterative loop.
- **PagedAttention (`PagedAttentionKernel`, `PagedBlockPool`, `BlockTable`):** Added single-entry validation (`EnsureHostAccess`), hoisted block base pointers out of inner token loops, switched power-of-two block indexing in `BlockTable` to shifts/masks, and paired GQA query heads sharing a KV head (`ComputePairAvx512Dim128`) so each 128-dim Key and Value vector loads once per pair across 16 ZMM accumulators.
