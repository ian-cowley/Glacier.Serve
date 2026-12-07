# Glacier.Serve User Manual

## 1. HTTP Server Configuration (`GlacierServeBuilder` & `GlacierServeApp`)

Create and harden an embedded HTTP/1.1 server using `GlacierServeApp.CreateBuilder()`:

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
- **Bind Address & Port:** `.UseHost("127.0.0.1" | "0.0.0.0" | "*")`, `.UsePort(port)`.
- **TLS Termination:** `.UseTls(X509Certificate2, bool allowLegacyTls12 = false)` validates that the certificate holds a private key, defaults to TLS 1.3 only (`AllowRenegotiation = false`), and records negotiated `HttpContext.TlsProtocol` / `HttpContext.TlsCipherSuite`.
- **Pre-Body Bearer Authentication & Header Guards:** `.UseBearerAuth(bearerToken, params string[] exemptPaths)` hashes incoming `Authorization: Bearer ...` or `x-api-key` headers with SHA-256 and compares via `CryptographicOperations.FixedTimeEquals` immediately after header parsing (returning `401 Unauthorized` before reading `Content-Length` or chunked request bodies). `GlacierServeApp` also rejects > 128 headers (`431`) and duplicate `Host`/`Authorization`/`x-api-key`/`Content-Length` or combined `Transfer-Encoding` + `Content-Length` smuggling attempts (`400 Bad Request`).
- **Overload, Error Redaction & Slowloris Controls:** `.WithMaxConcurrentConnections(max)` sheds excess load with `503 Service Unavailable`; `.WithHeaderTimeout(timeout)` closes stalled connections with `408 Request Timeout`; `.UseDetailedErrors(bool)` controls whether unhandled `500` responses include exception messages (redacted by default).
- **Custom Routing:** Register routes on either the builder or built `GlacierServeApp` via `MapGet`, `MapPost`, `MapPut`, and `MapDelete` (supports route parameters such as `/api/items/{id}`).

---

## 2. Continuous Batching & Model Serving (`ContinuousBatchEngine`)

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
- **OpenAI routes (`OpenAiEndpoints`):** `POST /v1/chat/completions`, `POST /v1/completions`, `GET /v1/models` (see [reference/chat_formatting_and_stop_tokens.md](reference/chat_formatting_and_stop_tokens.md)). `ContinuousBatchEngine` detects the model's tool dialect (`OpenAiToolCallHelper.DetectDialect`: `QwenXml`, `Gemma4`, or `GenericJson`), groups contiguous `tool` messages into `tool_user` turns via `FormatToolResponseGroup`, formats assistant `ToolCalls` via `FormatAssistantToolCalls`, and enables thinking mode when `<think>` or Gemma-4 `<|think|>` tokens exist in the tokenizer (unless overridden on the request).
- **Ollama routes (`OllamaEndpoints`):** `POST /api/chat`, `POST /api/generate`, `GET /api/tags`.
- **Health & Metrics (`MetricsEndpoint`):** `GET /health` (includes GPU/NPU hardware status via `MetricsEndpointOptions`), `GET /metrics` (JSON or Prometheus text), `GET /v1/sleep/status`, and `POST /v1/sleep/trigger`.

For direct in-process inference without HTTP, call `await engine.EnqueueAsync(new InferenceRequest { ... })` and iterate the returned `IAsyncEnumerable<string>` token stream.

---

## 3. Episodic Sleep Consolidation (`SleepMemoryService` & `AutonomousSleepDaemon`)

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
app.MapInference(engine, "qwen2.5-7b-instruct", sleepMemory); // also maps /api/sleep/status & /api/sleep/trigger
```

Call `sleepMemory.Daemon.Start()` to enable automatic idle consolidation, or trigger consolidation on demand via `POST /api/sleep/trigger` (`SleepMemoryEndpoints.MapSleepMemory`).

---

## 4. Peer Bounce Verification (`PeerBounceService` & `MapPeerBounce`)

Route generations through compiler/syntax checks (`C#`, `HLSL`, `HTML/JS`, `Python`, `tool_call`, `FINAL_ANSWER`) with sandboxed execution (`SandboxedProcessBounceVerifier`) and optional secondary critic escalation:

```csharp
using Glacier.Serve.Inference.Bounce;
using Glacier.Serve.Inference.Http;

var verifier = new LocalProcessBounceVerifier(); // or new SandboxedProcessBounceVerifier(...)
var bounce = new PeerBounceService(
    new HttpClient(),
    verifier,
    primaryEndpoint: "http://127.0.0.1:5055/v1",
    criticEndpoint: "http://127.0.0.1:5056/v1",
    compilerBounceEnabled: true,
    maxRepairs: 2);

app.MapPeerBounce(bounce, new PeerBounceEndpointOptions(ModelAlias: "Glacier-Bounce"));
```

`MapPeerBounce` exposes `GET /api/bounce/status`, `POST /api/bounce/chat/completions`, and optional `/health`, `/v1/models`, and `/v1/chat/completions` routes.

---

## 5. Streaming DataFrames, Tensors, & Diagnostics

```csharp
// Apache Arrow IPC stream (application/vnd.apache.arrow.stream)
await ctx.Response.WriteArrowIpcAsync(dataFrame);

// Compact JSON table payload
await ctx.Response.WriteDataFrameJsonAsync(dataFrame);

// Binary float tensor (rank + shape header + raw 64 KB chunks) or JSON DTO
await ctx.Response.WriteBinaryTensorAsync(tensor);
await ctx.Response.WriteJsonTensorAsync(tensor);
```

Attach structured logging through `GlacierDiagnostics.SetLogger(new ConsoleGlacierLogger(LogLevel.Information))` or `DelegateGlacierLogger`. Default logging uses `NullGlacierLogger.Instance`.
