# Glacier.Serve Architecture

`Glacier.Serve` pairs a zero-allocation socket HTTP core (`GlacierServeApp`, `HttpSimdParser`, `RadixTreeRouter`) with three serving subsystems: `ModelRegistry` with `DynamicMicroBatcher` for generic tensor models, `ContinuousBatchEngine` with paged KV memory (`PagedBlockPool`, `BlockTable`, `PagedAttentionKernel`) for LLMs, and `OpenAiMediaService` with `OpenAiMediaEndpoints` for multimodal speech, image, video, and embedding pipelines.

## 1. Request & Inference Pipeline

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {
  'background': '#0f1014',
  'primaryColor': '#181a20',
  'primaryTextColor': '#e5e7eb',
  'primaryBorderColor': '#06b6d4',
  'lineColor': '#8b93a3',
  'secondaryColor': '#131419',
  'tertiaryColor': '#1e2028',
  'fontFamily': 'Inter, Segoe UI, sans-serif'
}}}%%
flowchart TD
    Req["Raw Socket Stream"] --> Parser["HttpSimdParser\nVector256 / Span Request-Line & Header Scan"]
    Parser --> Router["RadixTreeRouter\nUTF-8 Prefix, Param & Suffix Match"]

    Router --> ModelApi["TF Serving v1 / KServe v2 REST & gRPC\n(/v1/models/*, /v2/*, GRPCInferenceService)"]
    Router --> LlmApi["OpenAI & Ollama Endpoints\n(/v1/chat/completions, /api/chat, /health)"]
    Router --> MediaApi["OpenAI Multimodal Endpoints\n(/v1/audio/*, /v1/images/*, /v1/videos/*, /v1/embeddings)"]

    ModelApi --> Registry["ModelRegistry\nHot-Swap, Warmup & TrafficSplitPolicy"]
    Registry --> Batcher["DynamicMicroBatcher\nFixed + Ragged Zero-Padding & Unbatching"]
    Batcher --> Predictor["IModelPredictor\n(FP32..BYTES Tensors)"]

    LlmApi --> Engine["ContinuousBatchEngine\nPrefill Chunk + Decode Scheduler"]
    Engine --> Table["BlockTable & PagedBlockPool\n16-Token Pages + Prefix Hash LRU"]
    Table --> Runner["IPagedModelRunner\nCUDA FP16 or CPU SIMD"]

    MediaApi --> MediaSvc["OpenAiMediaService\nPer-Modality Locks & Format Codecs"]
    MediaSvc --> MediaEng["Glacier.Media & EmbeddingGemma2\nTTS, STT, FLUX/Wan, Multimodal Embed"]

    style Req fill:#131419,stroke:#8b93a3,stroke-width:1.5px,color:#e5e7eb
    style Parser fill:#181a20,stroke:#06b6d4,stroke-width:1.5px,color:#e5e7eb
    style Router fill:#181a20,stroke:#06b6d4,stroke-width:1.5px,color:#e5e7eb
    style ModelApi fill:#181a20,stroke:#06b6d4,stroke-width:1.5px,color:#e5e7eb
    style LlmApi fill:#181a20,stroke:#06b6d4,stroke-width:1.5px,color:#e5e7eb
    style MediaApi fill:#181a20,stroke:#06b6d4,stroke-width:1.5px,color:#e5e7eb
    style Registry fill:#1e2028,stroke:#22d3ee,stroke-width:1.5px,color:#e5e7eb
    style Batcher fill:#1e2028,stroke:#22d3ee,stroke-width:1.5px,color:#e5e7eb
    style Predictor fill:#131419,stroke:#0891b2,stroke-width:1.5px,color:#e5e7eb
    style Engine fill:#1e2028,stroke:#22d3ee,stroke-width:1.5px,color:#e5e7eb
    style Table fill:#1e2028,stroke:#22d3ee,stroke-width:1.5px,color:#e5e7eb
    style Runner fill:#131419,stroke:#0891b2,stroke-width:1.5px,color:#e5e7eb
    style MediaSvc fill:#1e2028,stroke:#22d3ee,stroke-width:1.5px,color:#e5e7eb
    style MediaEng fill:#131419,stroke:#0891b2,stroke-width:1.5px,color:#e5e7eb
```

## 2. Core Subsystems

### HTTP Core (`GlacierServeApp`, `HttpSimdParser`, `RadixTreeRouter`)
- **`HttpSimdParser`** scans HTTP/1.1 request lines and headers in `ReadOnlySequence<byte>` buffers using `stackalloc` and `ArrayPool<byte>` scratch slices.
- **`RadixTreeRouter`** matches static, parametric (`/v2/models/{name}/infer`), and suffix-action (`/v1/models/{name}:predict`) UTF-8 paths without regex evaluation.
- **`GlacierServeBuilder` Security Controls:** `GlacierServeApp` negotiates TLS 1.3 via `SslStream`, enforces `MaxHeaderCount = 128` (`431`), and rejects `TE+CL` smuggling headers (`400`). It runs SHA-256 + `CryptographicOperations.FixedTimeEquals` Bearer checks (`401`) before reading any body, caps concurrent connections (`503`), and drops slow headers (`408`).
- **`ServeJsonContext` & `ModelServeJsonContext`** compile source-generated `System.Text.Json` metadata for zero-reflection Native AOT serialization.

### Generic Model Registry & Lifecycle (`ModelRegistry`, `ModelWarmupRunner`, `TrafficSplitPolicy`)
- **`ModelTensor`** stores `FP32`, `FP64`, `INT32`, `INT64`, `INT8`, `UINT8`, `BOOL`, and `BYTES` payloads in little-endian buffers with KServe raw byte packing.
- **`ModelWarmupRunner`** transitions new versions from `Loading` through `WarmingUp` to `Ready` (or `Failed`), synthesizing inputs for `-1` dynamic dimensions when needed.
- **`ModelRegistry`** tracks active in-flight leases per version with `Interlocked` counters. `PromoteVersion` swaps traffic atomically while `UnloadVersionAsync` drains active requests before calling `Dispose`.
- **`TrafficSplitPolicy`** routes exact canary basis-point slices (`SelectRoute`) and dispatches background shadow passes without blocking primary responses, recording latency and max output divergence.

### Dynamic Micro-Batching (`DynamicMicroBatcher`)
- **`DynamicMicroBatcher`** collects concurrent requests from a bounded `Channel<PendingRequest>` up to `MaxBatchSize` or `MaxBatchDelayMs` and partitions incompatible input signatures cleanly.
- For ragged shapes, the batcher pads shorter slices with zeros, injects an `INT32` `{input}_lengths` tensor, dispatches the batch, and unbatches outputs back to each caller's `TaskCompletionSource`.

### Protocol Handlers (`TensorFlowServingEndpoints`, `KServeEndpoints`, `KServeGrpcCodec`)
- **`TensorFlowServingEndpoints`** handles `GET /v1/models/{name}`, `GET .../metadata`, and `POST ...:predict` for both `instances` and `inputs` schemas via `ModelTensorJsonCodec`.
- **`KServeEndpoints`** serves `/v2/health/live`, `/v2/health/ready`, `/v2/models/{name}`, `/v2/models/{name}/ready`, and `/v2/models/{name}[/versions/{version}]/infer` for JSON and `Inference-Header-Content-Length` binary payloads.
- **`KServeGrpcCodec` & `KServeGrpcEndpoints`** parse and write 5-byte `application/grpc` Protobuf frames for `ServerLive`, `ServerReady`, `ModelReady`, and `ModelInfer` without `Grpc.AspNetCore` or reflection.

### Paged KV Cache & Continuous Batching (`ContinuousBatchEngine`)
- **`PagedBlockPool` & `BlockTable`** partition unmanaged KV arenas into 16-token blocks (`DefaultBlockSize = 16`, `Fp32` through `Q4_0`) with hash-indexed prefix reuse and copy-on-write forking.
- **`ContinuousBatchEngine`** interleaves chunked prefill (`DefaultPrefillChunkSize = 128`) with single-token decode, tool-call dialect formatting (`QwenXml`, `Gemma4`, `GenericJson`), and speculative draft steps. See [explanation/paged_yarn_rope_serving.md](explanation/paged_yarn_rope_serving.md) for YaRN RoPE math.

### Sleep Consolidation & Peer Bounce
- **`AutonomousSleepDaemon` & `SleepMemoryService`** monitor idle periods, queue dream candidates, and run offline GKD parameter updates via `Glacier.Tune` and `MemExEngine`.
- **`PeerBounceService`** routes OpenAI chat requests through compiler and sandbox checks (`SandboxedProcessBounceVerifier`) and retries or escalates failures to a critic endpoint.

### Multimodal Media Serving (`OpenAiMediaService` & `OpenAiMediaEndpoints`)
- **Acyclic Boundary:** `Glacier.Serve` references `Glacier.Media`, which depends only on `Glacier.Inference`. Every media request and response DTO is source-generated in `ServeJsonContext` with zero reflection.
- **Per-Modality Concurrency Isolation:** `OpenAiMediaService` maintains independent `SemaphoreSlim` gates for TTS, STT, image generation, video generation, and embeddings so speech synthesis and multimodal embeddings execute in parallel without racing GPU/scratch state inside any single engine.
- **Binary-Safe Ingestion & Hardware Capabilities:** `OpenAiMediaEndpoints` parses `multipart/form-data` directly over `ReadOnlyMemory<byte>` spans without string-corrupting binary uploads, resamples incoming WAV/PCM to 16 kHz mono via `MediaRagInterop`, and exposes live `MediaStageOrchestrator` CUDA/HIP/CPU topology and VRAM headroom on `GET /v1/media/capabilities`. Unloaded modalities fail fast with HTTP `503 Service Unavailable`.
