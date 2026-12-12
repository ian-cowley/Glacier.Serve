# Glacier.Serve User Manual

## 1. HTTP Server Configuration (`GlacierServeBuilder` & `GlacierServeApp`)

Create and harden an embedded HTTP/1.1 server with `GlacierServeApp.CreateBuilder()`:

```csharp
using System.Security.Cryptography.X509Certificates;
using Glacier.Serve.Server;

using var cert = X509Certificate2.CreateFromPemFile("server.crt", "server.key");

using var app = GlacierServeApp.CreateBuilder()
    .UseHost("0.0.0.0")
    .UsePort(8443)
    .UseTls(cert)
    .UseBearerAuth("secret-token", "/health")
    .UseMaxRequestBodySize(10 * 1024 * 1024)
    .WithMaxConcurrentConnections(256)
    .WithHeaderTimeout(TimeSpan.FromSeconds(5))
    .MapGet("/ping", async ctx => await ctx.Response.WriteUtf8Async("pong"))
    .Build();

await app.StartAsync();
```

### Builder & Route Options
- **Bind Address & Port:** Call `.UseHost("127.0.0.1" | "0.0.0.0" | "*")` and `.UsePort(port)`.
- **TLS Termination:** Call `.UseTls(X509Certificate2, bool allowLegacyTls12 = false)` to bind a private-key certificate and enforce TLS 1.3 by default (`AllowRenegotiation = false`).
- **Pre-Body Bearer Auth & Header Guards:** Call `.UseBearerAuth(bearerToken, params string[] exemptPaths)` to verify `Authorization: Bearer ...` or `x-api-key` headers before reading request bodies.
- **Overload & Slowloris Controls:** Call `.WithMaxConcurrentConnections(max)` for `503` load shedding, `.WithHeaderTimeout(timeout)` for `408` timeouts, and `.UseDetailedErrors(bool)` to toggle `500` error details.
- **Custom Routing:** Register routes via `MapGet`, `MapPost`, `MapPut`, and `MapDelete` (including `{param}` segments and `{param}:action` suffixes).

---

## 2. Generic Model Registry, Hot-Swapping & Traffic Splitting

Host multiple `IModelPredictor` versions in `ModelRegistry`, warm them up before serving, and route canary or shadow traffic:

```csharp
using Glacier.Serve.Models;

await using var registry = new ModelRegistry();

var metaV1 = new ModelMetadata(
    "scorer",
    "1",
    "glacier",
    [new ModelTensorSpec("x", ModelDataType.FP32, [-1, 4])],
    [new ModelTensorSpec("y", ModelDataType.FP32, [-1, 1])]);

await registry.LoadVersionAsync("scorer", "1", predictorV1, new ModelWarmupOptions(Iterations: 3), autoPromote: true);
await registry.LoadVersionAsync("scorer", "2", predictorV2, new ModelWarmupOptions(Iterations: 3), autoPromote: false);

// Route 10% canary traffic to v2 and mirror 100% of primary requests asynchronously to v2 for divergence checks
registry.SetTrafficSplitPolicy("scorer", new TrafficSplitPolicy(
    primaryVersion: "1",
    canaryVersion: "2",
    canaryPercentage: 10.0,
    shadowVersion: "2",
    shadowPercentage: 100.0,
    divergenceTolerance: 1e-4));

// Zero-downtime cutover to v2, then drain and dispose v1
registry.PromoteVersion("scorer", "2");
await registry.UnloadVersionAsync("scorer", "1", drainTimeout: TimeSpan.FromSeconds(5));
```

Inspect `registry.GetTrafficMetrics("scorer")` to read `PrimaryCount`, `CanaryCount`, `ShadowCount`, average latencies, and `MaxObservedOutputDivergence`.

---

## 3. Dynamic Micro-Batching (`DynamicMicroBatcher`)

Batch concurrent fixed-shape or ragged-shape tensor inference calls across callers:

```csharp
using Glacier.Serve.Inference.Batching;
using Glacier.Serve.Models;

await using var batcher = new DynamicMicroBatcher(
    registry,
    "scorer",
    options: new DynamicMicroBatcherOptions(MaxBatchSize: 32, MaxBatchDelayMs: 5));

IReadOnlyList<ModelTensor> result = await batcher.SubmitAsync([
    ModelTensor.FromFloats("x", [1, 4], [1f, 2f, 3f, 4f])
]);
```

If callers submit variable sequence lengths (for example `[1, 3]` and `[1, 7]`), `DynamicMicroBatcher` pads shorter samples with zeros and attaches an `INT32` `{inputName}_lengths` tensor. If the predictor outputs `{outputName}_lengths`, the unbatcher trims each caller's result back to its exact length.

---

## 4. TensorFlow Serving v1, KServe v2 REST & KServe v2 gRPC

Map all three standard model-serving protocols onto any `GlacierServeApp`:

```csharp
using Glacier.Serve.Inference.Http;

app.MapModelServingEndpoints(registry);
// Or map individually:
// app.MapTensorFlowServingEndpoints(registry);
// app.MapKServeEndpoints(registry);
// app.MapKServeGrpcEndpoints(registry);
```

- **TensorFlow Serving v1 REST:**
  - `GET /v1/models/{name}` — returns `model_version_status` (`AVAILABLE`, `LOADING`, `UNLOADING`, `END`).
  - `GET /v1/models/{name}/versions/{version}/metadata` — returns `signature_def` input and output specs.
  - `POST /v1/models/{name}:predict` and `POST /v1/models/{name}/versions/{version}:predict` — accepts `instances` or `inputs`.
- **KServe v2 REST & Binary Extension:**
  - `GET /v2/health/live` and `GET /v2/health/ready` — server liveness and readiness probes.
  - `GET /v2/models/{name}` and `GET /v2/models/{name}/ready` — model metadata and readiness.
  - `POST /v2/models/{name}/infer` and `POST /v2/models/{name}/versions/{version}/infer` — accepts JSON payloads or `Inference-Header-Content-Length` binary bodies (`binary_data_size` / `binary_data_output`).
- **KServe v2 gRPC (`application/grpc`):**
  - `POST /inference.GRPCInferenceService/ServerLive`
  - `POST /inference.GRPCInferenceService/ServerReady`
  - `POST /inference.GRPCInferenceService/ModelReady`
  - `POST /inference.GRPCInferenceService/ModelInfer` — supports `InferTensorContents` and `raw_input_contents` / `raw_output_contents`.

---

## 5. Continuous LLM Batching (`ContinuousBatchEngine`)

Load a `.gguf` model with paged KV cache memory and attach OpenAI, Ollama, and health/metrics routes:

```csharp
using Glacier.Inference.Memory;
using Glacier.Serve.Inference.Batching;
using Glacier.Serve.Inference.Http;

using var engine = new ContinuousBatchEngine(
    modelPath: "models/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
    totalKvBlocks: 1024,
    maxBatchSize: 32,
    maxSeqLen: 4096,
    useGpu: true,
    kvCachePrecision: KvCachePrecision.Auto,
    enableSpeculativeDecoding: true);

app.MapInference(engine, defaultModelName: "qwen2.5-7b-instruct");
```

`MapInference` registers:
- **OpenAI routes (`OpenAiEndpoints`):** `POST /v1/chat/completions`, `POST /v1/completions`, `GET /v1/models` (see [reference/chat_formatting_and_stop_tokens.md](reference/chat_formatting_and_stop_tokens.md)).
- **Ollama routes (`OllamaEndpoints`):** `POST /api/chat`, `POST /api/generate`, `GET /api/tags`.
- **Health & Metrics (`MetricsEndpoint`):** `GET /health`, `GET /metrics`, `GET /v1/sleep/status`, and `POST /v1/sleep/trigger`.

---

## 6. Episodic Sleep Consolidation & Peer Bounce

Attach wake/sleep consolidation to `ContinuousBatchEngine` and map HTTP triggers:

```csharp
using Glacier.Serve.Daemons;
using Glacier.Serve.Inference.Http;

using var sleepMemory = new SleepMemoryService(new SleepMemoryOptions
{
    TokenBudget = 400,
    IdleThreshold = TimeSpan.FromSeconds(5),
    PollingInterval = TimeSpan.FromMilliseconds(200),
    MinDreamsToTriggerSleep = 1,
    EnableNpuEmbeddings = true
});

engine.AttachSleepMemory(sleepMemory);
app.MapInference(engine, "qwen2.5-7b-instruct", sleepMemory);
```

For compiler-verified retries, wire `PeerBounceService` with `app.MapPeerBounce(bounce, new PeerBounceEndpointOptions(ModelAlias: "Glacier-Bounce"))` to expose `/api/bounce/status` and `/api/bounce/chat/completions`.

---

## 7. Streaming DataFrames, Tensors, & Diagnostics

```csharp
await ctx.Response.WriteArrowIpcAsync(dataFrame);
await ctx.Response.WriteDataFrameJsonAsync(dataFrame);
await ctx.Response.WriteBinaryTensorAsync(tensor);
await ctx.Response.WriteJsonTensorAsync(tensor);
```

Attach structured logging through `GlacierDiagnostics.SetLogger(new ConsoleGlacierLogger(LogLevel.Information))` or `DelegateGlacierLogger`.
