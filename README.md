![Glacier.Serve Banner](assets/banner.jpg)

# Glacier.Serve

[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![NuGet](https://img.shields.io/nuget/v/Glacier.Serve.svg)](https://www.nuget.org/packages/Glacier.Serve/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)
[![Glacier Ecosystem](https://img.shields.io/badge/Glacier-Ecosystem-06b6d4.svg)](https://github.com/ian-cowley/Glacier.Ecosystem)

`Glacier.Serve` embeds an HTTP/1.1 inference server directly inside your `.NET 10` process, letting you serve GGUF language models, multimodal media engines (TTS, STT, FLUX images, Wan video, and multimodal embeddings), and custom tensor predictors without Kestrel overhead or Python sidecars. You register models or point at local weights and expose OpenAI, Ollama, TensorFlow Serving v1, and KServe v2 REST/gRPC endpoints from one compiled binary.

Under the hood, `HttpSimdParser` scans request lines and headers with `Vector256` intrinsics into a UTF-8 `RadixTreeRouter`, routing traffic to either `ModelRegistry` with `DynamicMicroBatcher` or `ContinuousBatchEngine` backed by 16-token paged KV blocks (`PagedBlockPool`). Everything compiles under `<IsAotCompatible>true</IsAotCompatible>` and `<EnableTrimAnalyzer>true</EnableTrimAnalyzer>` with source-generated JSON (`ServeJsonContext`, `ModelServeJsonContext`).

![Glacier.Serve Overview](assets/overview.jpg)

## Quick Start

```powershell
dotnet add package Glacier.Serve
```

Serve a model over TF Serving v1 and KServe v2 REST/gRPC, or mount a local GGUF model for OpenAI and Ollama clients:

```csharp
using Glacier.Serve.Inference.Http;
using Glacier.Serve.Models;
using Glacier.Serve.Server;

await using var registry = new ModelRegistry();
var meta = new ModelMetadata(
    "linear", "1", "glacier",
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

```csharp
using Glacier.Serve.Inference.Batching;
using Glacier.Serve.Inference.Http;
using Glacier.Serve.Server;

using var engine = new ContinuousBatchEngine("models/Qwen2.5-7B-Instruct-Q4_K_M.gguf", totalKvBlocks: 1024);
using var app = GlacierServeApp.CreateBuilder().UsePort(5055).Build();
app.MapInference(engine, defaultModelName: "qwen2.5-7b-instruct");
await app.StartAsync();
```

Mount OpenAI-compatible multimodal media routes (speech synthesis, transcription, image/video generation, multimodal embeddings, and hardware capability probing) alongside or independently of an LLM:

```csharp
using Glacier.Inference.Embedding;
using Glacier.Media.Audio.Kitten;
using Glacier.Serve.Inference.Http;
using Glacier.Serve.Server;

using var embed = EmbeddingGemma2Model.Load("models/embeddinggemma-2-Q8_0.gguf");
embed.AttachMultimodalProjector("models/mmproj-embeddinggemma-2-Q8_0.gguf");

using var media = new OpenAiMediaService(new OpenAiMediaServiceOptions
{
    SpeechSynthesizer = KittenTtsEngine.CreateDefault(),
    EmbeddingModel = embed,
    OwnsEmbeddingModel = false
});

using var app = GlacierServeApp.CreateBuilder().UsePort(5055).Build();
app.MapOpenAiMediaEndpoints(media);
await app.StartAsync();
```

## Capabilities & Highlights

- **Multi-Version Model Registry (`ModelRegistry`):** Warm up versions before marking `Ready`, hot-swap via `PromoteVersion`, drain in-flight requests cleanly, and split canary or shadow traffic with `TrafficSplitPolicy` (`6.72 ns/op`, `0 B` alloc).
- **Fixed & Ragged Micro-Batching (`DynamicMicroBatcher`):** Batch concurrent callers up to `MaxBatchSize` or `MaxBatchDelayMs`, zero-pad variable sequences with `{name}_lengths`, and unbatch results in `8.28 us/batch`.
- **Standard Serving Protocols:** Expose `/v1/models/*` (TF Serving v1), `/v2/models/*` (KServe v2 JSON and binary extension), native `application/grpc` (`KServeGrpcCodec`, `473.4 ns` decode), OpenAI `/v1/*`, Anthropic Messages (`POST /v1/messages`, `POST /v1/messages/count_tokens` via `MapAnthropicEndpoints`), and Ollama `/api/*`.
- **Strict Validation & OOM-Safe Admission (`JsonSchemaValidator`, `ToolCallContractValidator`, `InferenceAdmissionController`):** Validate tool-call arguments and `response_format` (`json_object` / `json_schema` with fenced JSON extraction) under zero-reflection Native AOT, emitting `X-Glacier-Tool-Valid` / `X-Glacier-Schema-Valid` headers; guard VRAM budgets with FIFO queueing and explicit `503`/`529` failover signaling.
- **Native AOT Multimodal Media Endpoints (`OpenAiMediaEndpoints`):** Serve `POST /v1/audio/speech` (`Qwen3-TTS-12Hz-1.7B` voice design & zero-shot cloning via `instructions`, `locale`, `reference_audio_b64`, and `reference_text`, plus `kitten-nano` at `9.19x` RT and `kokoro-82m`), `POST /v1/audio/transcriptions` (multipart or raw WAV/PCM to `json`/`verbose_json`/`text`/`srt`/`vtt`), `POST /v1/images/generations` (`b64_json`/`png`/`qoi`), `POST /v1/videos/generations` (`gif`/`apng`/`avi`/`y4m` + I2V/FLF2V; `v1.19.6` adds optional `preset`, `shift`, `motion_frames`, and `light_vae_path` DTO fields), multimodal `POST /v1/embeddings` (`embeddinggemma-2` + `mmproj`, Matryoshka `768|512|256|128`), and `GET /v1/media/capabilities`.
- **Hardened Ingress & Streaming:** Enforce TLS 1.3 (`UseTls`), pre-body Bearer checks (`UseBearerAuth`, `367.6 ns`, `0 B`), connection limits, slow-header timeouts, Polaris DataFrame/tensor streaming, and optional `SleepMemoryService` / `PeerBounceService`.

## Go Deeper

- [Getting Started Tutorial](docs/tutorials/01_getting_started.md) — First model server and sample demo in 5 minutes
- [User Manual](docs/manual.md) — Server builder, `ModelRegistry`, `DynamicMicroBatcher`, TF Serving v1, KServe v2, and LLM endpoints
- [Architecture](docs/architecture.md) — Ingress pipeline, micro-batching, protocol codecs, and paged KV memory
- [Benchmarks](docs/benchmarks.md) — BenchmarkDotNet suites and Ryzen AI 9 HX 370 measurements
- [PagedAttention & YaRN RoPE](docs/explanation/paged_yarn_rope_serving.md) · [OpenAI Wire Reference](docs/reference/chat_formatting_and_stop_tokens.md)
- [Sample Demo](samples/Glacier.Serve.Demo/Program.cs) · [Changelog](CHANGELOG.md)

## Part of the Glacier Ecosystem

`Glacier.Serve` sits at the serving boundary of the **[Glacier Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem)**, turning local inference engines, memory proxies, and analytics tables into production endpoints:

- [Glacier.Inference](https://github.com/ian-cowley/Glacier.Inference) — PagedAttention GGUF, MoE, and `EmbeddingGemma2Model` runtime powering `ContinuousBatchEngine` and `/v1/embeddings`
- [Glacier.Media](https://github.com/ian-cowley/Glacier.Media) — Dual-GPU CUDA/HIP diffusion, KittenTTS, local Whisper STT, codecs, and `MediaStageOrchestrator` backing `OpenAiMediaEndpoints`
- [Glacier.Cli](https://github.com/ian-cowley/Glacier.Cli) — Global `glacier serve` and `glacier bounce` CLI wrapper
- [Glacier.MemEx](https://github.com/ian-cowley/Glacier.MemEx) — Episodic memory & sleep consolidation endpoints (`/v1/sleep/*`)
- [Glacier.Polaris](https://github.com/ian-cowley/Glacier.Polaris) — Arrow columnar DataFrames streamed via `WriteArrowIpcAsync`

## Credits & Support

Created by **Ian Cowley** — **[Glacier Software](https://glaciersoftware.dev/)** · Developed with Antigravity (Google DeepMind) and Claude · [MIT License](LICENSE)

- **Website & Docs:** [glaciersoftware.dev](https://glaciersoftware.dev/)
- **All Repositories:** [github.com/ian-cowley](https://github.com/ian-cowley)
- **GitHub Sponsors:** [github.com/sponsors/ian-cowley](https://github.com/sponsors/ian-cowley)
- **Buy Me a Coffee:** [buymeacoffee.com/glaciersoftware](https://buymeacoffee.com/glaciersoftware)
