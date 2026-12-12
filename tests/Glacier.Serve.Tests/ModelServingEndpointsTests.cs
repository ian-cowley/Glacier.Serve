namespace Glacier.Serve.Tests;

using System;
using System.Buffers;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;
using Glacier.Serve.Inference.Http;
using Glacier.Serve.Models;
using Glacier.Serve.Server;
using Xunit;

public class ModelServingEndpointsTests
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

    private static async Task<ModelRegistry> CreateSampleRegistryAsync()
    {
        var registry = new ModelRegistry();

        var v1Meta = new ModelMetadata(
            "linear",
            "1",
            "glacier-test",
            [new ModelTensorSpec("x", ModelDataType.FP32, [-1, 2])],
            [new ModelTensorSpec("y", ModelDataType.FP32, [-1, 1])]);

        var v2Meta = v1Meta with { Version = "2" };

        // v1: y = x0 + x1
        await registry.LoadVersionAsync("linear", "1", new DelegateModelPredictor(v1Meta, (inputs, _) =>
        {
            ModelTensor x = inputs[0];
            int batch = x.Shape[0];
            ReadOnlySpan<float> src = x.AsFloatSpan();
            var dst = new float[batch];
            for (int i = 0; i < batch; i++)
                dst[i] = src[i * 2] + src[i * 2 + 1];
            return ValueTask.FromResult<IReadOnlyList<ModelTensor>>([ModelTensor.FromFloats("y", [batch, 1], dst)]);
        }), autoPromote: true);

        // v2: y = (x0 + x1) * 10
        await registry.LoadVersionAsync("linear", "2", new DelegateModelPredictor(v2Meta, (inputs, _) =>
        {
            ModelTensor x = inputs[0];
            int batch = x.Shape[0];
            ReadOnlySpan<float> src = x.AsFloatSpan();
            var dst = new float[batch];
            for (int i = 0; i < batch; i++)
                dst[i] = (src[i * 2] + src[i * 2 + 1]) * 10.0f;
            return ValueTask.FromResult<IReadOnlyList<ModelTensor>>([ModelTensor.FromFloats("y", [batch, 1], dst)]);
        }), autoPromote: false);

        // Multi-dtype echo model
        var echoMeta = new ModelMetadata(
            "echo",
            "1",
            "glacier-test",
            [
                new ModelTensorSpec("f32", ModelDataType.FP32, [-1]),
                new ModelTensorSpec("i64", ModelDataType.INT64, [-1]),
                new ModelTensorSpec("flag", ModelDataType.BOOL, [-1]),
                new ModelTensorSpec("txt", ModelDataType.BYTES, [-1])
            ],
            [
                new ModelTensorSpec("f32", ModelDataType.FP32, [-1]),
                new ModelTensorSpec("i64", ModelDataType.INT64, [-1]),
                new ModelTensorSpec("flag", ModelDataType.BOOL, [-1]),
                new ModelTensorSpec("txt", ModelDataType.BYTES, [-1])
            ]);

        await registry.LoadVersionAsync("echo", "1", new DelegateModelPredictor(echoMeta, (inputs, _) =>
            ValueTask.FromResult(inputs)), autoPromote: true);

        return registry;
    }

    [Fact]
    public async Task TensorFlowServingV1_StatusMetadataAndPredictSchemas_WorkEndToEnd()
    {
        await using var registry = await CreateSampleRegistryAsync();
        int port = GetAvailablePort();
        using var app = GlacierServeApp.CreateBuilder().UsePort(port).Build();
        app.MapModelServingEndpoints(registry);
        await app.StartAsync();

        using var client = CreateDirectHttpClient(port);

        // 1. GET /v1/models/{name}
        var statusResp = await client.GetAsync("/v1/models/linear");
        Assert.Equal(HttpStatusCode.OK, statusResp.StatusCode);
        using var statusDoc = JsonDocument.Parse(await statusResp.Content.ReadAsStringAsync());
        var versions = statusDoc.RootElement.GetProperty("model_version_status");
        Assert.Equal(2, versions.GetArrayLength());
        Assert.Equal("AVAILABLE", versions[0].GetProperty("state").GetString());

        // 2. GET /v1/models/{name}/versions/{version}/metadata
        var metaResp = await client.GetAsync("/v1/models/linear/versions/2/metadata");
        Assert.Equal(HttpStatusCode.OK, metaResp.StatusCode);
        using var metaDoc = JsonDocument.Parse(await metaResp.Content.ReadAsStringAsync());
        Assert.Equal("2", metaDoc.RootElement.GetProperty("model_spec").GetProperty("version").GetString());
        Assert.Equal(
            "DT_FLOAT",
            metaDoc.RootElement
                .GetProperty("metadata")
                .GetProperty("signature_def")
                .GetProperty("signature_def")
                .GetProperty("serving_default")
                .GetProperty("inputs")
                .GetProperty("x")
                .GetProperty("dtype")
                .GetString());

        // 3. POST /v1/models/{name}:predict with 'instances' (active v1)
        const string instancesJson = """{"instances":[[1.5, 2.5],[10.0, 5.0]]}""";
        var pred1 = await client.PostAsync(
            "/v1/models/linear:predict",
            new StringContent(instancesJson, Encoding.UTF8, "application/json"));
        Assert.Equal(HttpStatusCode.OK, pred1.StatusCode);
        using var pred1Doc = JsonDocument.Parse(await pred1.Content.ReadAsStringAsync());
        var preds = pred1Doc.RootElement.GetProperty("predictions");
        Assert.Equal(2, preds.GetArrayLength());
        Assert.Equal(4.0f, preds[0][0].GetSingle());
        Assert.Equal(15.0f, preds[1][0].GetSingle());

        // 4. POST /v1/models/{name}/versions/{version}:predict with named 'inputs' (pinned v2)
        const string inputsJson = """{"inputs":{"x":[[1.5, 2.5],[10.0, 5.0]]}}""";
        var pred2 = await client.PostAsync(
            "/v1/models/linear/versions/2:predict",
            new StringContent(inputsJson, Encoding.UTF8, "application/json"));
        Assert.Equal(HttpStatusCode.OK, pred2.StatusCode);
        using var pred2Doc = JsonDocument.Parse(await pred2.Content.ReadAsStringAsync());
        var outputs = pred2Doc.RootElement.GetProperty("outputs").GetProperty("y");
        Assert.Equal(40.0f, outputs[0][0].GetSingle());
        Assert.Equal(150.0f, outputs[1][0].GetSingle());

        // 5. POST /v1/models/{name}:predict with row-wise object 'instances' on multi-input/output echo
        const string namedRowInstances = """
        {
          "instances": [
            { "f32": 1.0, "i64": 10, "flag": true, "txt": "row0" },
            { "f32": 2.0, "i64": 20, "flag": false, "txt": "row1" }
          ]
        }
        """;
        var predEcho = await client.PostAsync(
            "/v1/models/echo:predict",
            new StringContent(namedRowInstances, Encoding.UTF8, "application/json"));
        Assert.Equal(HttpStatusCode.OK, predEcho.StatusCode);
        using var echoDoc = JsonDocument.Parse(await predEcho.Content.ReadAsStringAsync());
        var echoPreds = echoDoc.RootElement.GetProperty("predictions");
        Assert.Equal(2, echoPreds.GetArrayLength());
        Assert.Equal("row0", echoPreds[0].GetProperty("txt").GetString());
        Assert.Equal(20L, echoPreds[1].GetProperty("i64").GetInt64());
        Assert.False(echoPreds[1].GetProperty("flag").GetBoolean());
    }

    [Fact]
    public async Task KServeV2_HealthMetadataJsonAndBinaryExtension_WorkEndToEnd()
    {
        await using var registry = await CreateSampleRegistryAsync();
        int port = GetAvailablePort();
        using var app = GlacierServeApp.CreateBuilder().UsePort(port).Build();
        app.MapModelServingEndpoints(registry);
        await app.StartAsync();

        using var client = CreateDirectHttpClient(port);

        // 1. Health & readiness
        var liveResp = await client.GetAsync("/v2/health/live");
        Assert.Equal(HttpStatusCode.OK, liveResp.StatusCode);
        Assert.Contains("true", await liveResp.Content.ReadAsStringAsync());

        var readyResp = await client.GetAsync("/v2/health/ready");
        Assert.Equal(HttpStatusCode.OK, readyResp.StatusCode);
        Assert.Contains("true", await readyResp.Content.ReadAsStringAsync());

        var modelReadyResp = await client.GetAsync("/v2/models/linear/ready");
        Assert.Equal(HttpStatusCode.OK, modelReadyResp.StatusCode);

        var modelMetaResp = await client.GetAsync("/v2/models/linear");
        Assert.Equal(HttpStatusCode.OK, modelMetaResp.StatusCode);
        using var metaDoc = JsonDocument.Parse(await modelMetaResp.Content.ReadAsStringAsync());
        Assert.Equal("linear", metaDoc.RootElement.GetProperty("name").GetString());
        Assert.Equal("FP32", metaDoc.RootElement.GetProperty("inputs")[0].GetProperty("datatype").GetString());

        // 2. Standard KServe v2 JSON infer on echo (multi-dtype including BYTES & BOOL & INT64)
        const string jsonInfer = """
        {
          "id": "req-json-1",
          "inputs": [
            { "name": "f32", "shape": [2], "datatype": "FP32", "data": [1.25, -2.5] },
            { "name": "i64", "shape": [2], "datatype": "INT64", "data": [9000000001, -42] },
            { "name": "flag", "shape": [2], "datatype": "BOOL", "data": [true, false] },
            { "name": "txt", "shape": [2], "datatype": "BYTES", "data": ["alpha", "omega"] }
          ],
          "outputs": [
            { "name": "txt" },
            { "name": "i64" }
          ]
        }
        """;
        var inferJsonResp = await client.PostAsync(
            "/v2/models/echo/infer",
            new StringContent(jsonInfer, Encoding.UTF8, "application/json"));
        Assert.Equal(HttpStatusCode.OK, inferJsonResp.StatusCode);
        using var inferDoc = JsonDocument.Parse(await inferJsonResp.Content.ReadAsStringAsync());
        Assert.Equal("req-json-1", inferDoc.RootElement.GetProperty("id").GetString());
        var outArr = inferDoc.RootElement.GetProperty("outputs");
        Assert.Equal(2, outArr.GetArrayLength());
        Assert.Equal("txt", outArr[0].GetProperty("name").GetString());
        Assert.Equal("omega", outArr[0].GetProperty("data")[1].GetString());
        Assert.Equal(9000000001L, outArr[1].GetProperty("data")[0].GetInt64());

        // 3. KServe v2 Binary Tensor Data Extension on /v2/models/linear/versions/2/infer
        var rawInput = ModelTensor.FromFloats("x", [2, 2], [2.0f, 3.0f, 4.0f, 5.0f]);
        byte[] rawInputBytes = rawInput.ToKServeRawBytes();

        string binHeaderJson = $$"""
        {
          "id": "req-bin-2",
          "parameters": { "binary_data_output": true },
          "inputs": [
            {
              "name": "x",
              "shape": [2, 2],
              "datatype": "FP32",
              "parameters": { "binary_data_size": {{rawInputBytes.Length}} }
            }
          ]
        }
        """;
        byte[] binHeaderBytes = Encoding.UTF8.GetBytes(binHeaderJson);
        byte[] combinedBody = new byte[binHeaderBytes.Length + rawInputBytes.Length];
        binHeaderBytes.CopyTo(combinedBody, 0);
        rawInputBytes.CopyTo(combinedBody, binHeaderBytes.Length);

        using var binReq = new HttpRequestMessage(HttpMethod.Post, "/v2/models/linear/versions/2/infer")
        {
            Content = new ByteArrayContent(combinedBody)
        };
        binReq.Content.Headers.ContentType = new MediaTypeHeaderValue("application/octet-stream");
        binReq.Content.Headers.Add(KServeEndpoints.BinaryHeaderLengthHeader, binHeaderBytes.Length.ToString());

        var binResp = await client.SendAsync(binReq);
        Assert.Equal(HttpStatusCode.OK, binResp.StatusCode);
        Assert.True(binResp.Headers.TryGetValues(KServeEndpoints.BinaryHeaderLengthHeader, out var hdrVals) ||
                    binResp.Content.Headers.TryGetValues(KServeEndpoints.BinaryHeaderLengthHeader, out hdrVals));
        int respHeaderLen = int.Parse(hdrVals!.First());
        byte[] respBytes = await binResp.Content.ReadAsByteArrayAsync();

        using var binRespDoc = JsonDocument.Parse(respBytes.AsMemory(0, respHeaderLen));
        Assert.Equal("2", binRespDoc.RootElement.GetProperty("model_version").GetString());
        int outBinSize = binRespDoc.RootElement.GetProperty("outputs")[0]
            .GetProperty("parameters").GetProperty("binary_data_size").GetInt32();
        Assert.Equal(8, outBinSize);

        var outTensor = ModelTensor.FromRawBytes("y", ModelDataType.FP32, [2, 1], respBytes.AsSpan(respHeaderLen, outBinSize));
        Assert.Equal([50.0f, 90.0f], outTensor.AsFloatSpan().ToArray());
    }

    [Fact]
    public void KServeGrpcCodec_AllTypesAndRawContents_RoundTripFidelity()
    {
        var inputs = new ModelTensor[]
        {
            ModelTensor.FromFloats("f32", [1, 2], [-1.5f, 2.5f]),
            ModelTensor.FromDoubles("f64", [2], [1e-12, -99.5]),
            ModelTensor.FromInt32("i32", [3], [-1, 0, 42]),
            ModelTensor.FromInt64("i64", [2], [-10000000000L, 10000000000L]),
            ModelTensor.FromInt8("i8", [2], [(sbyte)-12, (sbyte)120]),
            ModelTensor.FromUInt8("u8", [2], [0, 250]),
            ModelTensor.FromBools("b", [2], [true, false]),
            ModelTensor.FromStrings("s", [2], ["glacier", "serve"])
        };

        var req = new KServeGrpcInferRequest(
            "multi_model",
            "3",
            "grpc-id-99",
            inputs,
            ["f32", "s"],
            new Dictionary<string, KServeGrpcParameter>
            {
                ["binary_data_output"] = new(BoolValue: true),
                ["timeout_ms"] = new(Int64Value: 500),
                ["trace"] = new(StringValue: "trace-abc")
            });

        // 1. Standard InferTensorContents round-trip
        byte[] proto = KServeGrpcCodec.EncodeModelInferRequest(req, useRawContents: false);
        byte[] framed = KServeGrpcCodec.FrameMessage(proto);
        Assert.True(KServeGrpcCodec.TryDeframeMessage(framed, out bool compressed, out ReadOnlySpan<byte> deframed, out int consumed));
        Assert.False(compressed);
        Assert.Equal(framed.Length, consumed);

        KServeGrpcInferRequest decoded = KServeGrpcCodec.DecodeModelInferRequest(deframed);
        Assert.Equal("multi_model", decoded.ModelName);
        Assert.Equal("3", decoded.ModelVersion);
        Assert.Equal("grpc-id-99", decoded.Id);
        Assert.Equal(["f32", "s"], decoded.RequestedOutputNames);
        Assert.True(decoded.Parameters!["binary_data_output"].BoolValue);
        Assert.Equal(500L, decoded.Parameters["timeout_ms"].Int64Value);
        Assert.Equal("trace-abc", decoded.Parameters["trace"].StringValue);

        Assert.Equal([-1.5f, 2.5f], decoded.Inputs[0].AsFloatSpan().ToArray());
        Assert.Equal([1e-12, -99.5], decoded.Inputs[1].AsDoubleSpan().ToArray());
        Assert.Equal([-1, 0, 42], decoded.Inputs[2].AsInt32Span().ToArray());
        Assert.Equal([-10000000000L, 10000000000L], decoded.Inputs[3].AsInt64Span().ToArray());
        Assert.Equal([(sbyte)-12, (sbyte)120], decoded.Inputs[4].AsInt8Span().ToArray());
        Assert.Equal([0, 250], decoded.Inputs[5].AsUInt8Span().ToArray());
        Assert.Equal([true, false], decoded.Inputs[6].ToBoolArray());
        Assert.Equal(["glacier", "serve"], decoded.Inputs[7].ToStringArray());

        // 2. Raw input/output contents mode round-trip
        byte[] rawProto = KServeGrpcCodec.EncodeModelInferRequest(req, useRawContents: true);
        KServeGrpcInferRequest rawDecoded = KServeGrpcCodec.DecodeModelInferRequest(rawProto);
        Assert.Equal([-1, 0, 42], rawDecoded.Inputs[2].AsInt32Span().ToArray());
        Assert.Equal(["glacier", "serve"], rawDecoded.Inputs[7].ToStringArray());
    }

    [Fact]
    public async Task KServeGrpcEndpoints_OverHttpGrpcFraming_ExecuteAllRpcMethods()
    {
        await using var registry = await CreateSampleRegistryAsync();
        int port = GetAvailablePort();
        using var app = GlacierServeApp.CreateBuilder().UsePort(port).Build();
        app.MapModelServingEndpoints(registry);
        await app.StartAsync();

        using var client = CreateDirectHttpClient(port);

        async Task<(byte[] Payload, string? GrpcStatus)> CallGrpcAsync(string path, byte[] protoPayload, bool compressed = false)
        {
            byte[] framed = KServeGrpcCodec.FrameMessage(protoPayload, compressed);
            using var req = new HttpRequestMessage(HttpMethod.Post, path)
            {
                Content = new ByteArrayContent(framed)
            };
            req.Content.Headers.ContentType = new MediaTypeHeaderValue(KServeGrpcCodec.GrpcContentType);

            using var resp = await client.SendAsync(req);
            Assert.Equal(HttpStatusCode.OK, resp.StatusCode);
            string? status = resp.Headers.TryGetValues("grpc-status", out var vals) ? vals.FirstOrDefault() : null;
            byte[] respBytes = await resp.Content.ReadAsByteArrayAsync();
            if (respBytes.Length == 0)
                return ([], status);

            Assert.True(KServeGrpcCodec.TryDeframeMessage(respBytes, out _, out var outProto, out int consumed));
            Assert.Equal(respBytes.Length, consumed);
            return (outProto.ToArray(), status);
        }

        // 1. ServerLive & ServerReady
        var (liveProto, liveStatus) = await CallGrpcAsync("/inference.GRPCInferenceService/ServerLive", []);
        Assert.Equal("0", liveStatus);
        Assert.True(KServeGrpcCodec.DecodeServerLiveResponse(liveProto));

        var (readyProto, readyStatus) = await CallGrpcAsync("/inference.GRPCInferenceService/ServerReady", []);
        Assert.Equal("0", readyStatus);
        Assert.True(KServeGrpcCodec.DecodeServerReadyResponse(readyProto));

        // 2. ModelReady
        var (mrProto, mrStatus) = await CallGrpcAsync(
            "/inference.GRPCInferenceService/ModelReady",
            KServeGrpcCodec.EncodeModelReadyRequest("linear", "2"));
        Assert.Equal("0", mrStatus);
        Assert.True(KServeGrpcCodec.DecodeModelReadyResponse(mrProto));

        // 3. ModelInfer
        var inferReq = new KServeGrpcInferRequest(
            "linear",
            "2",
            "grpc-call-1",
            [ModelTensor.FromFloats("x", [2, 2], [1.0f, 2.0f, 3.0f, 4.0f])],
            ["y"]);

        var (inferRespProto, inferStatus) = await CallGrpcAsync(
            "/inference.GRPCInferenceService/ModelInfer",
            KServeGrpcCodec.EncodeModelInferRequest(inferReq));
        Assert.Equal("0", inferStatus);

        var inferResp = KServeGrpcCodec.DecodeModelInferResponse(inferRespProto);
        Assert.Equal("linear", inferResp.ModelName);
        Assert.Equal("2", inferResp.ModelVersion);
        Assert.Equal("grpc-call-1", inferResp.Id);
        Assert.Single(inferResp.Outputs);
        Assert.Equal([30.0f, 70.0f], inferResp.Outputs[0].AsFloatSpan().ToArray());

        // 4. Error handling: unknown model -> NOT_FOUND (5), compressed -> UNIMPLEMENTED (12)
        var missingReq = inferReq with { ModelName = "does_not_exist" };
        var (_, notFoundStatus) = await CallGrpcAsync(
            "/inference.GRPCInferenceService/ModelInfer",
            KServeGrpcCodec.EncodeModelInferRequest(missingReq));
        Assert.Equal("5", notFoundStatus);

        var (_, unimplStatus) = await CallGrpcAsync(
            "/inference.GRPCInferenceService/ModelInfer",
            KServeGrpcCodec.EncodeModelInferRequest(inferReq),
            compressed: true);
        Assert.Equal("12", unimplStatus);

        // 5. ModelInfer with raw_output_contents requested via parameter
        var rawOutReq = new KServeGrpcInferRequest(
            "echo",
            "1",
            "grpc-raw-1",
            [
                ModelTensor.FromFloats("f32", [1], [9.5f]),
                ModelTensor.FromInt64("i64", [1], [1234567890123L]),
                ModelTensor.FromBools("flag", [1], [true]),
                ModelTensor.FromStrings("txt", [1], ["raw-bytes"])
            ],
            [],
            new Dictionary<string, KServeGrpcParameter> { ["binary_data_output"] = new(BoolValue: true) });

        var (rawOutProto, rawOutStatus) = await CallGrpcAsync(
            "/inference.GRPCInferenceService/ModelInfer",
            KServeGrpcCodec.EncodeModelInferRequest(rawOutReq, useRawContents: true));
        Assert.Equal("0", rawOutStatus);
        var rawOutResp = KServeGrpcCodec.DecodeModelInferResponse(rawOutProto);
        Assert.Equal(9.5f, rawOutResp.Outputs[0].AsFloatSpan()[0]);
        Assert.Equal(1234567890123L, rawOutResp.Outputs[1].AsInt64Span()[0]);
        Assert.Equal(["raw-bytes"], rawOutResp.Outputs[3].ToStringArray());
    }
}
