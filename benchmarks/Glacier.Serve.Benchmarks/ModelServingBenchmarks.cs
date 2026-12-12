namespace Glacier.Serve.Benchmarks;

using System;
using System.Buffers;
using System.Collections.Generic;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;
using BenchmarkDotNet.Attributes;
using Glacier.Serve.Inference.Batching;
using Glacier.Serve.Inference.Http;
using Glacier.Serve.Models;
using Glacier.Serve.Serialization;

[MemoryDiagnoser]
public class ModelServingBenchmarks
{
    private DynamicMicroBatcher _fixedBatcher = null!;
    private DynamicMicroBatcher _raggedBatcher = null!;
    private ModelTensor[] _fixedSample = null!;
    private ModelTensor[][] _raggedSamples = null!;
    private Task<IReadOnlyList<ModelTensor>>[] _tasks = null!;

    private KServeGrpcInferRequest _grpcRequest = null!;
    private byte[] _grpcFramedBytes = null!;

    private byte[] _kserveJsonPayload = null!;
    private ModelTensor _jsonOutTensor = null!;
    private ArrayBufferWriter<byte> _jsonWriterBuffer = null!;

    private TrafficSplitPolicy _trafficPolicy = null!;

    [GlobalSetup]
    public void Setup()
    {
        _fixedBatcher = new DynamicMicroBatcher(
            (inputs, _) => ValueTask.FromResult(inputs),
            new DynamicMicroBatcherOptions(MaxBatchSize: 8, MaxBatchDelayMs: 5));

        _raggedBatcher = new DynamicMicroBatcher(
            (inputs, _) => ValueTask.FromResult<IReadOnlyList<ModelTensor>>([inputs[0]]),
            new DynamicMicroBatcherOptions(MaxBatchSize: 8, MaxBatchDelayMs: 5));

        float[] fixedFloats = new float[16];
        for (int i = 0; i < fixedFloats.Length; i++) fixedFloats[i] = i * 0.5f;
        _fixedSample = [ModelTensor.FromFloats("x", [1, 16], fixedFloats)];

        _raggedSamples = new ModelTensor[8][];
        for (int i = 0; i < 8; i++)
        {
            int len = 4 + (i * 3);
            float[] arr = new float[len];
            for (int j = 0; j < len; j++) arr[j] = j * 0.25f;
            _raggedSamples[i] = [ModelTensor.FromFloats("tokens", [1, len], arr)];
        }
        _tasks = new Task<IReadOnlyList<ModelTensor>>[8];

        float[] batchData = new float[8 * 16];
        for (int i = 0; i < batchData.Length; i++) batchData[i] = i * 0.1f;
        _jsonOutTensor = ModelTensor.FromFloats("x", [8, 16], batchData);

        _grpcRequest = new KServeGrpcInferRequest(
            "resnet",
            "1",
            "bench-1",
            [_jsonOutTensor],
            ["y"]);
        byte[] proto = KServeGrpcCodec.EncodeModelInferRequest(_grpcRequest);
        _grpcFramedBytes = KServeGrpcCodec.FrameMessage(proto);

        var sb = new StringBuilder();
        sb.Append('[');
        for (int i = 0; i < batchData.Length; i++)
        {
            if (i > 0) sb.Append(',');
            sb.Append(batchData[i].ToString(System.Globalization.CultureInfo.InvariantCulture));
        }
        sb.Append(']');
        _kserveJsonPayload = Encoding.UTF8.GetBytes(sb.ToString());
        _jsonWriterBuffer = new ArrayBufferWriter<byte>(4096);

        _trafficPolicy = new TrafficSplitPolicy(
            primaryVersion: "1",
            canaryVersion: "2",
            canaryPercentage: 15.0,
            shadowVersion: "3",
            shadowPercentage: 100.0);
    }

    [GlobalCleanup]
    public async Task Cleanup()
    {
        await _fixedBatcher.DisposeAsync();
        await _raggedBatcher.DisposeAsync();
    }

    [Benchmark(Description = "DynamicMicroBatcher Fixed [8x16]")]
    public async Task<int> DynamicMicroBatcher_FixedBatch8()
    {
        for (int i = 0; i < 8; i++)
            _tasks[i] = _fixedBatcher.SubmitAsync(_fixedSample);

        var results = await Task.WhenAll(_tasks);
        return results.Length;
    }

    [Benchmark(Description = "DynamicMicroBatcher Ragged [8x4..25]")]
    public async Task<int> DynamicMicroBatcher_RaggedBatch8()
    {
        for (int i = 0; i < 8; i++)
            _tasks[i] = _raggedBatcher.SubmitAsync(_raggedSamples[i]);

        var results = await Task.WhenAll(_tasks);
        return results.Length;
    }

    [Benchmark(Description = "KServeGrpcCodec Encode+Frame+Deframe+Decode [8x16 FP32]")]
    public int KServeGrpcCodec_RoundTrip()
    {
        byte[] proto = KServeGrpcCodec.EncodeModelInferRequest(_grpcRequest);
        byte[] framed = KServeGrpcCodec.FrameMessage(proto);
        KServeGrpcCodec.TryDeframeMessage(framed, out _, out var payload, out _);
        var decoded = KServeGrpcCodec.DecodeModelInferRequest(payload);
        return decoded.Inputs.Count;
    }

    [Benchmark(Description = "KServeGrpcCodec Decode Framed [8x16 FP32]")]
    public int KServeGrpcCodec_DecodeFramed()
    {
        KServeGrpcCodec.TryDeframeMessage(_grpcFramedBytes, out _, out var payload, out _);
        var decoded = KServeGrpcCodec.DecodeModelInferRequest(payload);
        return decoded.Inputs.Count;
    }

    [Benchmark(Description = "ModelTensorJsonCodec Parse+Write [8x16 FP32]")]
    public int ModelTensorJsonCodec_ParseAndWrite()
    {
        using var doc = JsonDocument.Parse(_kserveJsonPayload);
        ModelTensor parsed = ModelTensorJsonCodec.ParseKServeTensor("x", ModelDataType.FP32, [8, 16], doc.RootElement);
        _jsonWriterBuffer.Clear();
        using (var writer = new Utf8JsonWriter(_jsonWriterBuffer))
        {
            ModelTensorJsonCodec.WriteFlatArray(writer, parsed);
        }
        return _jsonWriterBuffer.WrittenCount;
    }

    [Benchmark(Description = "TrafficSplitPolicy.SelectRoute")]
    public string TrafficSplitPolicy_SelectRoute()
    {
        var (target, _, _) = _trafficPolicy.SelectRoute();
        return target;
    }
}
