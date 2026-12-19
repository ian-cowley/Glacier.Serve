namespace Glacier.Serve.Tests;

using System;
using System.Collections.Generic;
using System.Net;
using System.Net.Http;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;
using Glacier.Serve.Inference.Http;
using Glacier.Serve.Models;
using Glacier.Serve.Serialization;
using Glacier.Serve.Server;
using Xunit;

public sealed class Wave1bSecurityHardeningTests
{
    private static int GetAvailablePort()
    {
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        int port = ((IPEndPoint)listener.LocalEndpoint).Port;
        listener.Stop();
        return port;
    }

    private static HttpClient CreateDirectHttpClient(int port) =>
        new(new SocketsHttpHandler { UseProxy = false })
        {
            BaseAddress = new Uri($"http://127.0.0.1:{port}")
        };

    [Fact]
    public void ModelTensor_FromRawBytes_BytesShapeBomb_ThrowsBeforeAllocating()
    {
        byte[] tinyPayload = [1, 2, 3, 4];
        Assert.Throws<ArgumentException>(() =>
            ModelTensor.FromRawBytes("bomb", ModelDataType.BYTES, [1_000_000_000], tinyPayload));
    }

    [Fact]
    public void ModelTensorJsonCodec_ParseKServeTensor_ShapeBombAndMismatch_ThrowsBeforeAllocating()
    {
        using JsonDocument emptyArrDoc = JsonDocument.Parse("[]");
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            ModelTensorJsonCodec.ParseKServeTensor("bomb", ModelDataType.FP64, [500_000_000], emptyArrDoc.RootElement));

        using JsonDocument shortArrDoc = JsonDocument.Parse("[1, 2]");
        Assert.Throws<ArgumentException>(() =>
            ModelTensorJsonCodec.ParseKServeTensor("mismatch", ModelDataType.FP32, [4], shortArrDoc.RootElement));
    }

    [Fact]
    public async Task OpenAiMediaService_GenerateVideo_RejectsOversizedDimsAndNonFiniteParams()
    {
        using var service = new OpenAiMediaService(new OpenAiMediaServiceOptions
        {
            CustomVideoGenerator = (_, _) => throw new InvalidOperationException("should not run")
        });

        await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() =>
            service.GenerateVideoAsync(new OpenAiVideoGenerationRequest { Prompt = "x", Width = 4096, Height = 256 }));
        await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() =>
            service.GenerateVideoAsync(new OpenAiVideoGenerationRequest { Prompt = "x", Width = 256, Height = 256, NumFrames = 512 }));
        await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() =>
            service.GenerateVideoAsync(new OpenAiVideoGenerationRequest { Prompt = "x", CfgScale = float.PositiveInfinity }));
        await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() =>
            service.GenerateVideoAsync(new OpenAiVideoGenerationRequest { Prompt = "x", Strength = float.NaN }));
    }

    [Fact]
    public async Task OpenAiMediaService_GenerateImages_RejectsNonFiniteCfgScale()
    {
        using var service = new OpenAiMediaService(new OpenAiMediaServiceOptions
        {
            CustomImageGenerator = (_, _) => throw new InvalidOperationException("should not run")
        });

        await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() =>
            service.GenerateImagesAsync(new OpenAiImageGenerationRequest { Prompt = "x", CfgScale = float.PositiveInfinity }));
        await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() =>
            service.GenerateImagesAsync(new OpenAiImageGenerationRequest { Prompt = "x", CfgScale = float.NaN }));
    }

    [Fact]
    public async Task OpenAiMediaEndpoints_Unhandled500_RedactsExceptionMessageWhenDetailedErrorsDisabled()
    {
        const string secretDetail = "SECRET_INTERNAL_PATH_C:\\private\\weights";
        using var service = new OpenAiMediaService(new OpenAiMediaServiceOptions
        {
            CustomImageGenerator = (_, _) => throw new InvalidOperationException(secretDetail)
        });

        int port = GetAvailablePort();
        using var app = GlacierServeApp.CreateBuilder()
            .UseHost("127.0.0.1")
            .UsePort(port)
            .Build();
        app.MapOpenAiMediaEndpoints(service);
        await app.StartAsync();

        using var client = CreateDirectHttpClient(port);
        using var resp = await client.PostAsync(
            "/v1/images/generations",
            new StringContent("""{"prompt":"test"}""", Encoding.UTF8, "application/json"));
        string body = await resp.Content.ReadAsStringAsync();

        Assert.Equal(HttpStatusCode.InternalServerError, resp.StatusCode);
        Assert.DoesNotContain(secretDetail, body, StringComparison.Ordinal);
        Assert.Contains("An internal server error occurred.", body, StringComparison.Ordinal);
    }

    [Fact]
    public async Task KServeEndpoints_BinaryOffsetOverflow_Returns400Not500()
    {
        var registry = new ModelRegistry();
        var meta = new ModelMetadata(
            "m",
            "1",
            "test",
            [new ModelTensorSpec("x", ModelDataType.UINT8, [1])],
            [new ModelTensorSpec("y", ModelDataType.UINT8, [1])]);
        await registry.LoadVersionAsync("m", "1", new DelegateModelPredictor(meta, (inputs, _) =>
            ValueTask.FromResult<IReadOnlyList<ModelTensor>>(inputs)), autoPromote: true);

        int port = GetAvailablePort();
        using var app = GlacierServeApp.CreateBuilder()
            .UseHost("127.0.0.1")
            .UsePort(port)
            .Build();
        app.MapKServeEndpoints(registry);
        await app.StartAsync();

        string json = """{"inputs":[{"name":"x","datatype":"UINT8","shape":[1],"parameters":{"binary_data_size":1}},{"name":"x","datatype":"UINT8","shape":[1],"parameters":{"binary_data_size":2147483647}}]}""";
        byte[] jsonBytes = Encoding.UTF8.GetBytes(json);
        byte[] payload = new byte[jsonBytes.Length + 1];
        jsonBytes.CopyTo(payload, 0);
        payload[^1] = 7;

        using var client = CreateDirectHttpClient(port);
        using var req = new HttpRequestMessage(HttpMethod.Post, "/v2/models/m/infer")
        {
            Content = new ByteArrayContent(payload)
        };
        req.Content.Headers.TryAddWithoutValidation("Inference-Header-Content-Length", jsonBytes.Length.ToString());
        using var resp = await client.SendAsync(req);

        Assert.Equal(HttpStatusCode.BadRequest, resp.StatusCode);
    }

    [Fact]
    public async Task KServeGrpcEndpoints_UnhandledError_RedactsExceptionMessageWhenDetailedErrorsDisabled()
    {
        const string secretDetail = "SECRET_GRPC_DETAIL_12345";
        var registry = new ModelRegistry();
        var meta = new ModelMetadata(
            "boom",
            "1",
            "test",
            [new ModelTensorSpec("x", ModelDataType.FP32, [1])],
            [new ModelTensorSpec("y", ModelDataType.FP32, [1])]);
        await registry.LoadVersionAsync("boom", "1", new DelegateModelPredictor(meta, (_, _) =>
            throw new IOException(secretDetail)), autoPromote: true);

        int port = GetAvailablePort();
        using var app = GlacierServeApp.CreateBuilder()
            .UseHost("127.0.0.1")
            .UsePort(port)
            .Build();
        app.MapKServeGrpcEndpoints(registry);
        await app.StartAsync();

        var inferReq = new KServeGrpcInferRequest("boom", "1", "id-1", [ModelTensor.FromFloats("x", [1], [1.0f])], []);
        byte[] proto = KServeGrpcCodec.EncodeModelInferRequest(inferReq);
        byte[] frame = KServeGrpcCodec.FrameMessage(proto);

        using var client = CreateDirectHttpClient(port);
        using var req = new HttpRequestMessage(HttpMethod.Post, "/inference.GRPCInferenceService/ModelInfer")
        {
            Content = new ByteArrayContent(frame)
        };
        req.Content.Headers.TryAddWithoutValidation("Content-Type", "application/grpc");
        using var resp = await client.SendAsync(req);

        Assert.True(resp.Headers.TryGetValues("grpc-message", out var msgs));
        string grpcMessage = string.Join(" ", msgs);
        Assert.DoesNotContain(secretDetail, grpcMessage, StringComparison.Ordinal);
    }

    [Fact]
    public async Task GlacierServeApp_SingleReadOversizedHeaders_Returns431()
    {
        int port = GetAvailablePort();
        using var app = GlacierServeApp.CreateBuilder()
            .UseHost("127.0.0.1")
            .UsePort(port)
            .Build();
        app.MapGet("/ok", async ctx => await ctx.Response.WriteUtf8Async("ok", ctx.RequestAborted));
        await app.StartAsync();

        using var tcp = new TcpClient();
        await tcp.ConnectAsync(IPAddress.Loopback, port);
        using var stream = tcp.GetStream();

        string hugeHeader = new string('a', 17000);
        byte[] raw = Encoding.ASCII.GetBytes($"GET /ok HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Big: {hugeHeader}\r\n\r\n");
        await stream.WriteAsync(raw);
        await stream.FlushAsync();

        byte[] buf = new byte[1024];
        int n = await stream.ReadAsync(buf);
        string respText = Encoding.ASCII.GetString(buf, 0, n);
        Assert.StartsWith("HTTP/1.1 431", respText, StringComparison.Ordinal);
    }
}
