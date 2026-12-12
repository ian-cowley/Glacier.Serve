# Changelog

All notable changes to `Glacier.Serve` appear below.

## v1.10.0 (2026-12-12)

- **Generic Model Registry & Lifecycle (`Glacier.Serve.Models`):**
  - Added `IModelPredictor`, `DelegateModelPredictor`, and `ModelTensor` supporting `FP32`, `FP64`, `INT32`, `INT64`, `INT8`, `UINT8`, `BOOL`, and `BYTES` with KServe little-endian binary packing.
  - Added `ModelRegistry` with multi-model hosting, `ModelWarmupRunner` (`Loading -> WarmingUp -> Ready` with dynamic `-1` dimension synthesis), and zero-downtime `LoadVersionAsync`, `PromoteVersion`, and ref-counted `UnloadVersionAsync`.
  - Added `TrafficSplitPolicy` for exact basis-point canary percentage routing and async shadow mirroring with latency and output-divergence metrics.
- **Dynamic Micro-Batching (`DynamicMicroBatcher`):**
  - Batches concurrent fixed-shape and ragged-shape tensor requests (`MaxBatchSize`, `MaxBatchDelayMs`) with automatic zero-padding, `{name}_lengths` `INT32` metadata injection, and unbatching back to each caller's `TaskCompletionSource`.
- **TensorFlow Serving v1 & KServe v2 Protocol Endpoints (`Glacier.Serve.Inference.Http`):**
  - Added `TensorFlowServingEndpoints` (`GET /v1/models/{name}`, `GET /v1/models/{name}/versions/{version}/metadata`, `POST /v1/models/{name}:predict`, `POST /v1/models/{name}/versions/{version}:predict`) supporting both `instances` and `inputs` schemas with `RadixTreeRouter` suffix parameter matching.
  - Added `KServeEndpoints` (`GET /v2/health/live`, `GET /v2/health/ready`, `GET /v2/models/{name}`, `GET /v2/models/{name}/ready`, `POST /v2/models/{name}/infer`, `POST /v2/models/{name}/versions/{version}/infer`) supporting JSON and `Inference-Header-Content-Length` binary tensor payloads.
  - Added pure C# Native AOT `KServeGrpcCodec` and `KServeGrpcEndpoints` for `inference.GRPCInferenceService` (`ServerLive`, `ServerReady`, `ModelReady`, `ModelInfer`) over `application/grpc` with `InferTensorContents` and `raw_input_contents` / `raw_output_contents`.
  - Added source-generated `ModelServeJsonContext` and `ModelTensorJsonCodec`.

## v1.9.9 (2026-12-10)

- **Dependency Alignment:** Aligned `Glacier.Agent` (`1.9.0`, adding SSE `StrixTeamClient.DispatchStreamAsync`, soft `prefer_member` routing, and uniform `SharedContextProvider` injection).

## v1.9.8 (2026-12-09)

- Aligned `Glacier.Inference` (`1.13.1`), `Glacier.Rag` (`1.5.1`), `Glacier.MemEx` (`1.6.1`), and `Glacier.Tune` (`1.8.1`) dependencies.

## v1.9.6

- Aligned `Glacier.Tensor` (`1.3.0`) and `Glacier.Tune` (`1.7.4`) dependencies.

## v1.9.5

- Aligned `Glacier.Agent` `1.7.1`, `Glacier.Inference` `1.12.0`, `Glacier.MemEx` `1.3.1`, `Glacier.Rag` `1.4.6`, and `Glacier.Tune` `1.7.3` dependencies.

## v1.9.4

- **Dependency Alignment:** Updated `Glacier.Agent` (`1.7.0`), `Glacier.Tensor` (`1.2.0`), and `Glacier.Tune` (`1.7.2`).

## v1.9.3

- **Dependency Alignment:** Updated `Glacier.Agent` (`1.6.0`), `Glacier.Inference` (`1.11.0`), `Glacier.MemEx` (`1.3.0`), `Glacier.Polaris` (`1.2.7`), `Glacier.Rag` (`1.4.5`), `Glacier.Tensor` (`1.1.4`), and `Glacier.Tune` (`1.7.1`).

## v1.9.2

- **Ingress & Transport Security Hardening (`GlacierServeApp` / `GlacierServeBuilder` / `HttpContext`):**
  - Enforced `IsBearerAuthorized` immediately after header parsing and before reading `Content-Length` or chunked request bodies.
  - Enforced `MaxHeaderCount = 128` (`431`) and rejected duplicate `Authorization`, `x-api-key`, `Content-Length`, and `TE+CL` smuggling combinations (`400`).
  - Defaulted `.UseTls(X509Certificate2)` to TLS 1.3 only (`allowLegacyTls12 = false`) with `AllowRenegotiation = false` and exposed `HttpContext.TlsProtocol` / `HttpContext.TlsCipherSuite`.
  - Redacted raw exception messages from `500` error responses by default with opt-in `.UseDetailedErrors(bool)`.

## v1.9.1

- **Dialect-Aware Native Tool Calling & Reasoning (`ContinuousBatchEngine`):** Wired `OpenAiToolCallHelper.DetectDialect(_tokenizer)` (`QwenXml` / `Gemma4` / `GenericJson`), contiguous multi-turn `tool` -> `tool_user` grouping via `FormatToolResponseGroup`, `FormatAssistantToolCalls`, `<|think|>` token detection for Gemma-4 thinking mode, and `sanitizeSystemAndTools: !hasTools` preservation.

## v1.9.0

- **Transport & Security Hardening (`GlacierServeBuilder` / `GlacierServeApp`):** Added `.UseTls(X509Certificate2)` with `SslStream` TLS termination and private-key validation, `.UseBearerAuth(token, exemptPaths...)` with constant-time `FixedTimeEquals`, `.WithMaxConcurrentConnections(max)` returning `503 Service Unavailable` with socket drain, and `.WithHeaderTimeout(timeout)` closing slow clients with `408 Request Timeout`.
- **HTTP/1.1 Chunked SSE Streaming:** Added `WriteChunkAsync`, `CompleteChunkedAsync`, and `WriteSseEventAsync` on `HttpResponse` with backpressure checks and the `Glacier.Serve/1.9.0` server header.

## v1.4.0

- **Autonomous Sleep Daemon (`AutonomousSleepDaemon` & `SleepMemoryService`):** Added request-quiescence monitoring and offline wake/sleep consolidation using pre-allocated MoE expansion banks, dream filtering, and GKD updates.
- Aligned dependency versions with `Glacier.Inference` `v1.10.1` and `Glacier.Tune` `v1.7.0`.

## v1.2.0

- **VRAM-Resident CUDA PagedAttention (`CudaPagedTransformerRunner`):** Added FP16 GPU block-pool execution alongside CPU SIMD `PagedTransformerRunner` fallback.
- **Chunked Batched Prefill:** Interleaves `PrefillChunkSize = 128` prompt chunks with active decode steps.
- **OpenAI & Ollama Wire Coverage:** Added `POST /v1/completions`, `snake_case` OpenAI options, terminal SSE `finish_reason` chunks, Ollama options and `stream: false`, stop-sequence holdback truncation, and stateful UTF-8 incremental token decoding.
- **UTF-8 Radix Router & Arrow IPC:** Added parameterized radix routing with query-string isolation and lossless `DataFrame` Arrow IPC streaming.

## v1.1.2

- Replaced per-connection ingress buffers in `GlacierServeApp.ProcessConnectionAsync` with `stackalloc byte[512]` and `ArrayPool<byte>.Shared` fallback.
- Added accept-loop backoff diagnostics and ambient `GlacierDiagnostics` / `IGlacierLogger`.

## v1.1.1

- Added unified continuous batching dispatch, Native AOT `ServeJsonContext` DTO serialization, and `ReadOnlySequence` request body parsing.
