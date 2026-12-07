# Glacier.Serve Architecture

`Glacier.Serve` pairs a zero-allocation socket HTTP core (`GlacierServeApp`, `HttpSimdParser`, `RadixTreeRouter`) with an iteration-level LLM scheduler (`ContinuousBatchEngine`) backed by paged virtual KV memory (`PagedBlockPool`, `BlockTable`, `PagedAttentionKernel`).

## 1. Request & Inference Pipeline

```mermaid
flowchart TD
    Req["Raw Socket Stream"] --> Parser["HttpSimdParser\nVector256 / Span Request-Line & Header Scan"]
    Parser --> Router["RadixTreeRouter\nParameterized UTF-8 Route Match"]
    Router --> Handlers["Endpoints & Custom Routes\n(/v1/*, /api/*, /health, /metrics, /api/sleep/*, /api/bounce/*)"]
    Handlers --> Engine["ContinuousBatchEngine\nPrefill Chunk + Decode Scheduler"]

    subgraph Execution ["Iteration Tick"]
        Engine --> Table["BlockTable & PagedBlockPool\n16-Token Pages + Prefix Hash LRU + COW"]
        Table --> Runner["IPagedModelRunner\nCudaPagedTransformerRunner (FP16) or PagedTransformerRunner (CPU SIMD)"]
        Runner --> Attn["PagedAttentionKernel + YaRN RoPE + Sampler"]
    end

    Attn --> Channel["System.Threading.Channels&lt;string&gt;"]
    Channel --> Resp["HttpResponse Chunked SSE / NDJSON Writer"]
```

## 2. Core Subsystems

### HTTP Core (`GlacierServeApp`, `HttpSimdParser`, `RadixTreeRouter`)
- **`HttpSimdParser`** scans HTTP/1.1 request lines and headers in `ReadOnlySequence<byte>` / `Span<byte>` buffers from `System.IO.Pipelines`, using `stackalloc` and `ArrayPool<byte>` scratch slices cleanly.
- **`RadixTreeRouter`** matches static and parameterized paths (`/api/sales/{region}`) in $O(k)$ path-length time without regex evaluation.
- **`GlacierServeBuilder` Security Controls:** Terminates TLS 1.3 by default via `SslStream` (`allowLegacyTls12 = false`, `AllowRenegotiation = false`), enforces `MaxHeaderCount = 128` (`431`), rejects duplicate `Host`/`Authorization`/`x-api-key`/`Content-Length` or combined `Transfer-Encoding` + `Content-Length` smuggling headers (`400`), runs pre-body SHA-256 + `CryptographicOperations.FixedTimeEquals` Bearer verification (`401`) before reading any request body, enforces max concurrent connection limits (`503`) and header timeouts (`408`), and redacts `500` exception payloads unless `UseDetailedErrors(true)` is set.
- **`ServeJsonContext`** provides source-generated `System.Text.Json` serialization across every HTTP request and response DTO for Native AOT deployment.

### Paged KV Cache (`PagedBlockPool`, `BlockTable`, `PagedAttentionKernel`)
- **`PagedBlockPool`** allocates an unmanaged arena partitioned into 16-token blocks (`DefaultBlockSize = 16`) aligned to 64 bytes (`CacheLineAlignment = 64`), supporting `Fp32`, `Fp16`, `Fp8`, `Q8_0`, and `Q4_0` precision. Free blocks sit in an $O(1)$ stack (`TryAllocateBlock`) alongside a token-hashed LRU prefix cache (`CachedPrefixBlocksCount`) and copy-on-write block forking (`TryForkBlock`) when shared prefixes diverge.
- **`BlockTable`** maps logical token index $t$ to `(physicalBlockId, offsetInBlock)` (`t / BlockSize`, `t % BlockSize`).
- **`CudaPagedTransformerRunner` & `PagedTransformerRunner`** execute transformer projections and YaRN RoPE rotations before storing keys/values into physical blocks. For detailed math on non-contiguous YaRN phase preservation, see [explanation/paged_yarn_rope_serving.md](explanation/paged_yarn_rope_serving.md).

### Continuous Iteration Batching (`ContinuousBatchEngine`)
Each scheduler tick admits queued requests up to `MaxBatchSize`, steps chunked prompt prefill (`DefaultPrefillChunkSize = 128`) interleaved with single-token decode across active sequences, applies reasoning loop detection and token budgets in `Sampler`, optionally runs speculative prompt-lookup / MTP draft decoding when `ActiveBatchSize <= speculativeBatchThreshold`, and recycles `BlockTable` pages immediately on stop tokens, length limits, or client cancellation. When formatting OpenAI chat requests, `ContinuousBatchEngine` resolves `OpenAiToolCallHelper.DetectDialect(_tokenizer)` (`QwenXml`, `Gemma4`, `GenericJson`), groups consecutive `tool` turns into `tool_user`, disables system/tool sanitization when tools are present (`sanitizeSystemAndTools: !hasTools`), and auto-detects `<think>` or Gemma-4 `<|think|>` tokens.

### Sleep Consolidation & Peer Bounce
- **`AutonomousSleepDaemon` & `SleepMemoryService`:** Monitor idle gaps via `RecordActivity()`, queue dream candidates, run offline parameter expansion + GKD updates in `Glacier.Tune`, and index episodic context with `MemExEngine` and optional NPU semantic embeddings.
- **`PeerBounceService` & `SandboxedProcessBounceVerifier`:** Route requests to a primary OpenAI endpoint, inspect fenced code blocks (`C#`, `HLSL`, `HTML/JS`, `Python`, `tool_call`, `FINAL_ANSWER`), run sandboxed verification (`Glacier.Agent.Sandbox` / `LocalProcessBounceVerifier`), and retry or escalate to an optional critic endpoint.
