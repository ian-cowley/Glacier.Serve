# Glacier.Serve Benchmarks

All measurements below were collected on the reference workstation in `Release` x64 configuration during this audit.

## Test Workstation

- **CPU:** AMD Ryzen AI 9 HX 370 (12 cores / 24 logical threads, AVX-512)
- **Discrete GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, `sm_89`)
- **Integrated GPU:** AMD Radeon 890M Graphics
- **Memory & OS:** 31 GB RAM, Windows 11 (`10.0.26300.0`)
- **Runtime:** `.NET 10.0.15` (`.NET SDK 11.0.100`, Release x64)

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

| Benchmark | Measured Latency | Throughput | Scope |
| :--- | ---: | ---: | :--- |
| `HttpSimdParser.TryParseRequestLine` | 17.8 ns/op | 56.33 M req/s | 2,000,000 iterations |
| `HttpSimdParser.TryParseHeader` | 38.4 ns/op | 26.01 M headers/s | 2,000,000 iterations |
| `RadixTreeRouter.TryMatch` (`/api/v1/workspaces/{wsId}/documents/{docId}`) | 183.5 ns/op | 5.45 M matches/s | 2,000,000 iterations |
| `PagedAttentionKernel.ComputeAttention` (1,024 ctx, 32Q/8KV heads, dim 128) | 231.78 us/step | 4,315 steps/s | 1,000 iterations |
