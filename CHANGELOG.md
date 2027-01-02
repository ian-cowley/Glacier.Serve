# Changelog

All notable changes to `Glacier.Serve` appear below.

## v1.19.6 (2027-01-02)

- Added optional AOT-serialized video DTO fields `preset`, `shift`, `motion_frames`, and `light_vae_path` on `OpenAiVideoGenerationRequest` in `ServeJsonContext.cs` (`PR #106`). `preset` documents the verified `fast` (`steps=4, shift=5.0, motion=5`) and `hero` (`steps=5, shift=7.0, motion=5`) InfiniteTalk/Wan presets; `light_vae_path` forwards an optional `WanLightVaeDecoder` `.safetensors` path.
- **Verification:** `Glacier.Serve.Tests` (`OpenAiMedia|MediaService|Video`, Release): `11/11` passed (`0` warnings); `security_check.py`: `131` files / `0` secrets.

## v1.19.5 (2027-01-01)

- Aligned `Glacier.Media 1.14.0` (`PR #102`): zero-wired-leak M6 `ImgEncMs` cache (`11.80 s -> 0.311 s`, `38.0x`), runtime `.safetensors` LoRA hot-swap across CPU/CUDA/HIP/Metal 4, multi-chunk long-clip generation + raised-cosine stereo crossfade, and P0 half-GEMM/cross-attention overflow fixes.

## v1.19.4 (2026-12-31)

- Aligned `Glacier.Inference 1.19.7` and `Glacier.Media 1.13.0` (`PR #100`): SM80+ TC & RDNA3.5 WMMA FA2, HIP coalesced `Q4_K`, fused `Q8_1` DiT activations, Metal 4 MPP `matmul2d` (Beast RTX 3060 `25.96 s` / HD `28.58 s`; Apple M6 cold T2V `35.76 s` / warm I2V `41.04 s`).

## v1.19.3 (2026-12-30)

- Aligned `Glacier.Media 1.12.0` (`PR #98`): native HD `1024x640` LTX-2 (`2x` spatial latent upscaler + temporal VAE tiling `58.37 dB` PSNR), opt-in Dual-Stream FBCache & SageAttention2++, Apple M6 real-weight 19B T2V `99.99 s` / I2V `87.39 s`.

## v1.19.2 (2026-12-30)

- Aligned `Glacier.Inference 1.19.6` and `Glacier.Media 1.11.0` (`PR #96`): Tensor Core/WMMA Implicit-GEMM Conv3D, 5-arch HIP COV5, Metal 4 NoCopy UMA, and `3.64x` LTX-2 E2E speedup (`141.6 -> 38.91 s` on RTX 3060).

## v1.19.1 (2026-12-30)

- Aligned `Glacier.Inference 1.19.5` and `Glacier.Media 1.10.0` (`PR #94`): fused `rmsnorm_rope_split_headband_f32`, 2-slot CUDA Graphs, triple-overlap DMA, 100% GPU-resident VAE/Gemma 3, and Metal 4 async batch + FP16 `simdgroup_matrix` GEMM.

## v1.19.0 (2026-12-30)

- Wired LTX-2 Image-to-Video (`first_frame_b64`) and First/Last-Frame (`last_frame_b64` + `strength`) conditioning into `/v1/videos/generations`; aligned `Glacier.Inference 1.19.4` and `Glacier.Media 1.9.0` (`PR #92`).

## v1.18.0 (2026-12-30)

- Aligned `Glacier.Inference 1.19.3` (tiled FlashAttention kernels) and `Glacier.Media 1.8.0` (zero-Python real-weight LTX-2 `Q4_K` DiT, `Q8_0` VAE, `.gemma3q4k` cache) (`PR #90`).

## v1.17.0 (2026-12-30)

- Wired native `.NET 10` LTX-2 joint audio+video pipeline (`Ltx2GenerationPipeline`) and pure-C# MP4/WAV output into `/v1/videos/generations` and `/v1/media/capabilities`; aligned `Glacier.Media 1.5.0` (`PR #88`).

## v1.16.0 (2026-12-30)

- **Pillar 25 + Pillar 26 Serving (`PR #84`, `PR #86`):** Wired strict zero-overhead speculative-safe grammar decoding (`response_format` `json_schema` strict, strict tools, forced `tool_choice`, FlashCUA RIL CFG, `ToolCallContractValidator`) and hot-swappable LRU `LoraAdapterBank` per-request `adapter_id` routing with `(base_model_sha, repo_commit_sha)` binding; aligned `Glacier.Inference 1.19.0`.

## v1.15.3 (2026-12-28)

- **Cross-PC Async `Saguaro`/`DISCO`/`JuDi` & `TQ3` KV Disaggregation Serving Wiring (`ClusterModelRouter`, `DistributedSpeculativeServingCoordinator`, `/api/router/status`, `/api/router/explain`):** Wired `Glacier.Cluster 1.6.0` (`SaguaroFanoutCoordinator`, `DiscoSpecFrame`, `JuDiDivergenceGate`, `Tq3KvDisaggregationTransport`, `Tq3DisaggregationRouterPolicy`) directly into `Glacier.Serve`'s multi-node serving pipeline with `SaguaroServingCoordinator`, `SaguaroDiscoTargetServer`, `Tq3DisaggregationCoordinator`, and `Tq3KvPeerReceiverServer`; added break-even `TQ3` prefill routing, live `TCP_NODELAY` `128 B` DISCO speculative loops (`0 B` steady hot-loop GC alloc, `0` non-exact tokens inside `<tool_call>`/JSON/code fences), and full AOT-serializable telemetry on `GET /api/router/status` and `POST /api/router/explain`.

## v1.15.2 (2026-12-27)

- **NVIDIA CUDA Propagation Wave (`CudaPagedTransformerRunner`, `ContinuousBatchEngine`, `/health`, `/metrics`):** Added per-slot `UploadBlockTable` dirty-tracking cache (with fork-generation invalidation) eliminating 15/16 redundant H2D block-table copies during single-token decode; wired `modesTopP` (MoDES Top-P expert skipping), `moeSpecBudget` (opt-in MoE-Spec verify-only budgeting via `VerifyPagedBatch`), and `mtpShortlistRows` (FR-Spec frequency-ranked draft vocabulary shortlists) across `CudaPagedTransformerRunner` and `ContinuousBatchEngine`; exposed `paged_decode_graph_launches`, `modes_top_p`, `moe_spec_budget`, and `mtp_shortlist_rows` on `/health` and `/metrics`; aligned `Glacier.Inference 1.18.3` (Paged Decode CUDA Graphs for dense & zero-sync full-GPU MoE + zero-barrier warp-register `TQ3` decode).

## v1.15.1 (2026-12-26)

- **CUDA `P-EAGLE` / `EAGLE-3` Sidecar VRAM Budgeting & Live Hidden-State Capture:** Added `extraReservedVramBytes` to `CudaPagedTransformerRunner.TryCreate` so `ContinuousBatchEngine` deducts the EAGLE-3 sidecar footprint before sizing `CudaExpertSlabCache` (preserving `512 MiB` Windows WDDM headroom) and shares a single `GpuContext` with `Eagle3DraftProvider`; wired GPU hidden-state capture across `ForwardToken`, `ForwardPrefillChunk`, `VerifyDraftChunk`, and `ForwardBatch` plus `(_mtpConfigured || _eagle3Configured)` gates in `ContinuousBatchEngine`; exposed `IsEagle3Enabled`, `eagle3_rounds` (`/health`), and `glacier_eagle3_rounds_total` (`/metrics`); aligned `Glacier.Inference 1.18.2`.

## v1.15.0 (2026-12-26)

- **Phase A3 + B1-CUDA Serving Wiring:** Wired CLaSp in-context layer-skip self-speculation (`enableClasp`, `ForwardCaptureLayerTrajectory`, `ForwardLayerSkipDraft`), `SageAttention2++` prefill (`PrefillAttentionPrecision.Sage2`), `P-EAGLE`/`EAGLE-3` GGUF sidecar drafting (`eagle3SidecarPath`), `FlatQuant` + `STRIXE2` `2.25 bpw` cold-expert `HTQ2` VRAM slabs (`strixe2ColdDir`), and `Quest` + `MFlashKV` RAM-tiered KV (`KvTierMode.RamQuest`) into `CudaPagedTransformerRunner`, `ContinuousBatchEngine`, `/health`, and `/metrics`; aligned `Glacier.Inference 1.18.0`.

## v1.14.6 (2026-12-26)

- Aligned `Glacier.Inference` (`1.17.7`, `PR #68`), bringing Milestone I3 kernels (`SageAttention2++` SmoothK INT8 `dp4a` prefill, GPU `P-EAGLE`/`EAGLE-3` draft head, `FlatQuant` Kronecker + frozen `STRIXE2` SoA HTQ2 cold-expert GEMV, and `Quest` + `MFlashKV` 2-layer async lookahead).

## v1.14.5 (2026-12-26)

- **True 3-bit TurboQuant KV & LeanAttention Stream-K (`PR #66`):** Enabled `KvCachePrecision.TurboQuant3` (`--kv-precision tq3`, `4.57x–5.22x` VRAM reduction vs FP16) and LeanAttention Stream-K split-sequence decode on `CudaPagedTransformerRunner` via `Glacier.Inference 1.17.6`.

## v1.14.4 (2026-12-26)

- **Fate Cross-Layer MoE Prefetch Telemetry (`PR #64`):** Surfaced `expert_slab_hit_percent`, `fate_prefetches_issued`, `fate_prefetch_hits`, and `fate_recall_percent` on `/health` and `/metrics` via `ContinuousBatchEngine.ExpertSlabCacheStats`; aligned `Glacier.Inference 1.17.5`.

## v1.14.3 (2026-12-26)

- **CUDA `ExpertSlabCache` Telemetry & Sticky Device-Lost Guard (`PR #62`):** Exposed `BackendName` + `GetExpertSlabCacheStats` on `CudaPagedTransformerRunner`, added atomic sticky GPU device-lost latch (`IPagedModelRunner.IsDeviceLost` / `GpuDeviceLostException`) with fail-fast HTTP `503 Service Unavailable` and structured SSE error payloads across `ContinuousBatchEngine` and `OpenAiEndpoints`, and aligned `Glacier.Inference 1.17.3`.

## v1.14.2 (2026-12-26)

- **KV-First Allocation & Compact SWA Pool Budgeting (`PR #60`):** Allocated CUDA PagedAttention KV pools before `Qwen2GpuModel` Tiered MoE upload and sized compact SWA ring pools strictly to `ContinuousBatchEngine` `maxConcurrentSequences` (fitting 24/24 `gpt-oss-20b-MXFP4` layers in 12 GB VRAM); aligned `Glacier.Inference 1.17.2` (SM80+ Tensor Core FlashAttention-2 Paged Prefill).

## v1.14.1 (2026-12-26)

- **Compact SWA-128 KV Pool & Harmony/DeepSeek Reasoning (`PR #58`):** Added compact SWA ring-buffer KV pool allocation in `CudaPagedTransformerRunner`, trimmed redundant VRAM safety headroom, added `IPagedModelRunner.SupportsPrefixCaching` guard for compact SWA runners, and aligned `Glacier.Inference 1.17.1` (OpenAI Harmony `reasoning_content`, DeepSeek implicit `</think>` extraction, fused MXFP4 CUDA kernels).

## v1.14.0 (2026-12-26)

- **CUDA PagedAttention for Tiered MoE, YaRN & `gpt-oss` MXFP4 (`PR #56`):** Enabled native NVIDIA CUDA PagedAttention serving for `Qwen3-MoE`, OpenAI `gpt-oss` MXFP4, YaRN RoPE models, attention sinks, alternating sliding window, and `attn_output.bias` via `Glacier.Inference 1.17.0`; added `CudaPagedTransformerRunner.LastFallbackReason` diagnostics and VRAM-budgeted GPU/CPU MoE placement.

## v1.13.4 (2026-12-26)

- **Exact Quantized VRAM Estimation & Auto KV Step-Down (`PR #54`):** Fixed `CudaPagedTransformerRunner.EstimateModelVramBytes` to sum exact quantized GGUF tensor bytes + `Qwen2GpuModel` scratch (eliminating ~1.8x VRAM overestimate on 8B `Q4_K_M` models), added automatic `Auto` KV `Fp16 -> Q8_0` step-down on tight VRAM, and enabled native `Q5_K` batched prefill GEMM.

## v1.13.3 (2026-12-26)

- **Bounce `escalateOnFail` Mode (`PR #52`):** Added optional `escalateOnFail` mode to `PeerBounceService` (up to 1 local verify+repair pass on the escalated critic response, zero cost when primary passes, plus `escalate_on_fail`, `escalations_triggered`, and `escalations_succeeded` counters on `BounceStatusResponse`).

## v1.13.2 (2026-12-26)

- **Peer Bounce Classification & Verifier Hardening (`PR #50`):** Fixed `PeerBounceService.ClassifyRequest` precedence (`FINAL_ANSWER`, `UnifiedDiff`, `Regex`, SQL/raw-JSON before Python/C#/HLSL), tightened `ExtractCodeBlock` fallback to untagged blocks only, added `UnifiedDiff`/`Regex` verifiers, forwarded `reasoning_effort`/`chat_template_kwargs`/`reasoning_content`/`timings` across normal and Bypass paths, promoted valid `<tool_call>` from `reasoning_content`, prevented empty-assistant repair stubs, and added generic compiler/protocol repair hints.

## v1.13.1 (2026-12-25)

- **Verify-First (Lazy-Critic) Bounce Mode (`PR #48`):** Added `verifyFirst` mode and telemetry to `PeerBounceService`, strict plain-text `FINAL_ANSWER` markdown hygiene rejection, and expanded generic `bpy`/CSS/JS classification in `ClassifyRequest`.

## v1.13.0 (2026-12-25)

- **Upgraded Bounce Runtime & Compiler Verifiers (`PR #46`):** Upgraded `SandboxedProcessBounceVerifier` and `PeerBounceService` with generic HTML/CSS/JS structure/CSS/inline-handler/DOM-ID checks, sandboxed Python runtime/doctest/prompt-example verification, C# security hygiene, optional direct DXC fallback, and critic-with-code repair loop (`45s` default critic timeout).
- **Strict JSON-Schema & Tool-Call Validation (`PR #44`):** Added zero-reflection `JsonSchemaValidator` (`type`, `required`, `properties`, `additionalProperties`, `enum`, `const`, length/numeric/item bounds, `anyOf`/`oneOf`/`allOf`, fenced JSON extraction) and `ToolCallContractValidator` for OpenAI/Anthropic tools and `response_format`, wired into non-streaming `/v1/chat/completions` (`X-Glacier-Tool-Valid`, `X-Glacier-Schema-Valid`).
- **OOM-Safe VRAM & Concurrency Admission Queue (`PR #44`):** Added `InferenceAdmissionController` with KV-cache VRAM reservation, concurrency limits, bounded FIFO queueing with timeouts (`429`), and explicit oversized-request failover signaling (`503` / Anthropic `529` with `FailoverTargetEndpoint`).
- **Anthropic Messages API Parity (`PR #44`):** Added `MapAnthropicEndpoints` exposing `POST /v1/messages` (non-streaming, `tool_use`/`tool_result` conversion, `thinking` budgets, `X-Glacier-Tool-Valid`, exact streaming SSE event sequence) and `POST /v1/messages/count_tokens`.

## v1.12.2 (2026-12-24)

- **Qwen3-TTS Speech Endpoint Fields (`PR #40`):** Forwarded `instructions`, `locale`, `reference_audio_b64`, and `reference_text` on `POST /v1/audio/speech`; aligned `Glacier.Inference 1.16.2` and `Glacier.Media 1.4.0`.
- **Test Stability (`PR #42`):** Eliminated enqueue timing race in speculative batch threshold tests via snapshot gating.

## v1.12.1 (2026-12-22)

- Aligned `Glacier.Inference` (`1.16.0` -> `1.16.1`, Gemma 4 ABI v3 multimodal bridge & architecture docs) and `Glacier.Rag` (`1.6.0` -> `1.6.1`) dependencies.
- Included Gemma 4 channel thought token support in continuous batching (`ContinuousBatchEngine` / `SequenceState`, PR `#36`).

## v1.12.0 (2026-12-21)

- Aligned package dependencies across the Apple Silicon M6 / ARM64 NEON release wave: `Glacier.Agent` (`1.11.0` -> `1.12.0`), `Glacier.Formats` (`2.0.0` -> `2.1.0`), `Glacier.Inference` (`1.15.0` -> `1.16.0`), `Glacier.Media` (`1.2.0` -> `1.3.0`), `Glacier.MemEx` (`1.6.1` -> `1.6.3`), `Glacier.Polaris` (`1.2.7` -> `1.2.11`), `Glacier.Tensor` (`2.0.0` -> `2.1.0`), and `Glacier.Tune` (`1.9.0` -> `1.10.0`).

## v1.11.1 (2026-12-15)

- Aligned `Glacier.Formats` (`2.0.0`) and `Glacier.Tensor` (`2.0.0`) package dependencies.

## v1.11.0 (2026-12-14)

- **Native AOT OpenAI Multimodal Endpoints (`OpenAiMediaService` & `OpenAiMediaEndpoints`):**
  - Added `MapOpenAiMediaEndpoints(this GlacierServeApp app, OpenAiMediaService service)` with zero-reflection `ServeJsonContext` source-generated DTOs and per-modality serialization locks.
  - `POST /v1/audio/speech`: Synthesizes 24 kHz 16-bit WAV or raw 16-bit PCM via any `ISpeechSynthesizer` (`KittenTtsEngine` measured at `9.19x` real-time / `RTF = 0.109` on local `kitten-nano.safetensors`, `KokoroTtsEngine`, or `ProceduralFormantTtsEngine`).
  - `POST /v1/audio/transcriptions`: Pure-C# binary-safe `multipart/form-data` parser plus raw WAV/PCM ingestion with automatic 16 kHz mono resampling via `MediaRagInterop`, returning `json`, `verbose_json`, `text`, `srt`, or `vtt` from any `ISpeechRecognizer`.
  - `POST /v1/images/generations`: Supports `DiffusionGgufPipeline` or pluggable providers with `size`, `n`, `steps`, `cfg_scale`, `solver`, `guidance_mode`, and `b64_json`, raw `image/png`, or lossless `image/qoi` responses.
  - `POST /v1/videos/generations`: Supports `VideoGenerationPipeline` (T2V, I2V via `first_frame_b64`, FLF2V via `first_frame_b64` + `last_frame_b64`) or pluggable generators exporting `gif`, `apng`, `avi` (MJPEG), or `y4m`.
  - `POST /v1/embeddings`: Encodes text, `data:image/*;base64,...` / `data:audio/*;base64,...` URIs, multimodal objects, and mixed batch arrays via `EmbeddingGemma2Model` with Matryoshka dimensionality (`768 | 512 | 256 | 128`).
  - `GET /v1/media/capabilities`: Reports `MediaStageOrchestrator` silicon topology (`DualGpuDisaggregated`, `SingleGpuWddmManaged`, `CpuOnly`), VRAM headroom, and loaded engine inventory.
- **Dependency & CI Alignment:** Added conditional `Glacier.Media` (`1.2.0`) reference, aligned `Glacier.Inference` (`1.15.0`), `Glacier.Rag` (`1.6.0`), and `Glacier.Agent` (`1.11.0`), and enabled `pull_request` build/test validation in `.github/workflows/publish-nuget.yml`.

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
