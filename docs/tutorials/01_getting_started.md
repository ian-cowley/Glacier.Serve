# Tutorial 01: Getting Started with Glacier.Serve

Build and start an embedded `.NET 10` HTTP/1.1 inference server that exposes a model over TensorFlow Serving v1, KServe v2 REST, and KServe v2 gRPC without Kestrel or external sidecars.

## What You Build

You register a two-input linear predictor in `ModelRegistry`, warm it up, bind `GlacierServeApp` on port `5055`, and send a test prediction request.

## Step 1: Create the Project

1. Open a terminal and create a new console project.
2. Add the `Glacier.Serve` NuGet package (or reference `Glacier.Serve/src/Glacier.Serve/Glacier.Serve.csproj` inside a monorepo checkout).

```powershell
dotnet new console -n ServeQuickstart
cd ServeQuickstart
dotnet add package Glacier.Serve
```

## Step 2: Register a Model and Start the Server

Replace `Program.cs` with a `ModelRegistry` predictor and start `GlacierServeApp`:

```csharp
using System.Net.Http.Json;
using Glacier.Serve.Inference.Http;
using Glacier.Serve.Models;
using Glacier.Serve.Server;

await using var registry = new ModelRegistry();

var meta = new ModelMetadata(
    name: "adder",
    version: "1",
    platform: "glacier",
    inputs: [new ModelTensorSpec("x", ModelDataType.FP32, [-1, 2])],
    outputs: [new ModelTensorSpec("y", ModelDataType.FP32, [-1, 1])]);

await registry.LoadVersionAsync(
    "adder",
    "1",
    new DelegateModelPredictor(meta, (inputs, _) =>
    {
        ReadOnlySpan<float> x = inputs[0].AsFloatSpan();
        return ValueTask.FromResult<IReadOnlyList<ModelTensor>>([
            ModelTensor.FromFloats("y", [1, 1], [x[0] + x[1]])
        ]);
    }),
    new ModelWarmupOptions(Iterations: 3));

using var app = GlacierServeApp.CreateBuilder()
    .UseHost("127.0.0.1")
    .UsePort(5055)
    .Build();

app.MapModelServingEndpoints(registry);
await app.StartAsync();

using var client = new HttpClient { BaseAddress = new Uri("http://127.0.0.1:5055") };
var response = await client.PostAsJsonAsync("/v1/models/adder:predict", new { instances = new[] { new[] { 2.5f, 3.5f } } });
Console.WriteLine(await response.Content.ReadAsStringAsync());
```

## Step 3: Run and Explore the Sample

```powershell
dotnet run -c Release
```

The `/v1/models/adder:predict` endpoint returns `{"predictions": [[6]]}`. You can also run the full sample suite (including `PagedBlockPool`, Polaris DataFrame streaming, and optional GGUF continuous batching):

```powershell
dotnet run --project samples/Glacier.Serve.Demo/Glacier.Serve.Demo.csproj -c Release
```

## Next Steps

- Read the [User Manual](../manual.md) for TLS 1.3, Bearer auth, canary traffic splitting, `DynamicMicroBatcher`, and `ContinuousBatchEngine`.
- Review [Architecture](../architecture.md) for `HttpSimdParser`, `RadixTreeRouter`, and paged KV cache internals.
- Read [OpenAI Wire Reference](../reference/chat_formatting_and_stop_tokens.md) for SSE streaming contracts.
