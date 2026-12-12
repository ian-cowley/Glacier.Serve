namespace Glacier.Serve.Tests;

using System;
using System.Collections.Generic;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Serve.Models;
using Xunit;

public class ModelRegistryAndLifecycleTests
{
    private sealed class DisposableTrackingPredictor : IModelPredictor, IDisposable
    {
        private readonly ModelMetadata _metadata;
        private readonly Func<IReadOnlyList<ModelTensor>, CancellationToken, ValueTask<IReadOnlyList<ModelTensor>>> _fn;
        public int DisposeCount { get; private set; }

        public DisposableTrackingPredictor(
            ModelMetadata metadata,
            Func<IReadOnlyList<ModelTensor>, CancellationToken, ValueTask<IReadOnlyList<ModelTensor>>> fn)
        {
            _metadata = metadata;
            _fn = fn;
        }

        public ModelMetadata GetMetadata() => _metadata;

        public ValueTask<IReadOnlyList<ModelTensor>> PredictAsync(IReadOnlyList<ModelTensor> inputs, CancellationToken cancellationToken = default)
            => _fn(inputs, cancellationToken);

        public void Dispose() => DisposeCount++;
    }

    [Fact]
    public void ModelTensor_AllEightDataTypes_RoundTripAndBinaryExtension()
    {
        var fp32 = ModelTensor.FromFloats("fp32", [2, 2], [1.5f, -2.25f, 3.0f, 0.5f]);
        Assert.Equal([1.5f, -2.25f, 3.0f, 0.5f], fp32.AsFloatSpan().ToArray());
        var fp32Raw = ModelTensor.FromRawBytes("fp32", ModelDataType.FP32, [2, 2], fp32.ToKServeRawBytes());
        Assert.Equal([1.5f, -2.25f, 3.0f, 0.5f], fp32Raw.AsFloatSpan().ToArray());

        var fp64 = ModelTensor.FromDoubles("fp64", [2], [3.14159265358979, -42.5]);
        Assert.Equal([3.14159265358979, -42.5], fp64.AsDoubleSpan().ToArray());
        var fp64Raw = ModelTensor.FromRawBytes("fp64", ModelDataType.FP64, [2], fp64.ToKServeRawBytes());
        Assert.Equal([3.14159265358979, -42.5], fp64Raw.AsDoubleSpan().ToArray());

        var int32 = ModelTensor.FromInt32("int32", [3], [-10, 0, 1024]);
        Assert.Equal([-10, 0, 1024], int32.AsInt32Span().ToArray());
        var int32Raw = ModelTensor.FromRawBytes("int32", ModelDataType.INT32, [3], int32.ToKServeRawBytes());
        Assert.Equal([-10, 0, 1024], int32Raw.AsInt32Span().ToArray());

        var int64 = ModelTensor.FromInt64("int64", [2], [-9_000_000_000L, 9_000_000_000L]);
        Assert.Equal([-9_000_000_000L, 9_000_000_000L], int64.AsInt64Span().ToArray());
        var int64Raw = ModelTensor.FromRawBytes("int64", ModelDataType.INT64, [2], int64.ToKServeRawBytes());
        Assert.Equal([-9_000_000_000L, 9_000_000_000L], int64Raw.AsInt64Span().ToArray());

        var int8 = ModelTensor.FromInt8("int8", [3], [(sbyte)-128, (sbyte)0, (sbyte)127]);
        Assert.Equal([(sbyte)-128, (sbyte)0, (sbyte)127], int8.AsInt8Span().ToArray());

        var uint8 = ModelTensor.FromUInt8("uint8", [3], [0, 128, 255]);
        Assert.Equal([0, 128, 255], uint8.AsUInt8Span().ToArray());

        var b = ModelTensor.FromBools("bool", [3], [true, false, true]);
        Assert.Equal([true, false, true], b.ToBoolArray());
        var bRaw = ModelTensor.FromRawBytes("bool", ModelDataType.BOOL, [3], b.ToKServeRawBytes());
        Assert.Equal([true, false, true], bRaw.ToBoolArray());

        var bytesTensor = ModelTensor.FromStrings("bytes", [2], ["hello", "glacier-serve"]);
        Assert.Equal(["hello", "glacier-serve"], bytesTensor.ToStringArray());
        byte[] kservePacked = bytesTensor.ToKServeRawBytes();
        var bytesRaw = ModelTensor.FromRawBytes("bytes", ModelDataType.BYTES, [2], kservePacked);
        Assert.Equal(["hello", "glacier-serve"], bytesRaw.ToStringArray());
    }

    [Fact]
    public async Task ModelWarmupRunner_SynthesizesInputsAndTransitionsReady_AndFailsCleanlyOnError()
    {
        await using var registry = new ModelRegistry();
        int observedCalls = 0;

        var meta = new ModelMetadata(
            "warmup_model",
            "1",
            "glacier",
            [new ModelTensorSpec("x", ModelDataType.FP32, [-1, 4]), new ModelTensorSpec("t", ModelDataType.BYTES, [-1])],
            [new ModelTensorSpec("y", ModelDataType.FP32, [-1, 2])]);

        var predictor = new DelegateModelPredictor(meta, (inputs, _) =>
        {
            observedCalls++;
            Assert.Equal([1, 4], inputs[0].Shape);
            Assert.Equal([1], inputs[1].Shape);
            return ValueTask.FromResult<IReadOnlyList<ModelTensor>>([
                ModelTensor.FromFloats("y", [1, 2], [1.0f, 2.0f])
            ]);
        });

        var status = await registry.LoadVersionAsync(
            "warmup_model",
            "1",
            predictor,
            new ModelWarmupOptions(Iterations: 4, DynamicDimensionFallback: 1));

        Assert.Equal(ModelVersionState.Ready, status.State);
        Assert.NotNull(status.WarmupResult);
        Assert.True(status.WarmupResult!.Succeeded);
        Assert.Equal(4, status.WarmupResult.IterationsCompleted);
        Assert.Equal(4, observedCalls);
        Assert.True(registry.IsModelReady("warmup_model", "1"));

        var badPredictor = new DelegateModelPredictor(
            meta with { Version = "2" },
            (_, _) => throw new InvalidOperationException("CUDA OOM during warmup"));

        await Assert.ThrowsAsync<InvalidOperationException>(() =>
            registry.LoadVersionAsync("warmup_model", "2", badPredictor, new ModelWarmupOptions(Iterations: 2), autoPromote: false));

        Assert.False(registry.IsModelReady("warmup_model", "2"));
        Assert.True(registry.TryGetModelStatus("warmup_model", out var modelStatus));
        Assert.Equal(ModelVersionState.Failed, modelStatus!.Versions[1].State);
    }

    [Fact]
    public async Task ModelRegistry_ZeroDowntimeHotSwap_DrainsInFlightBeforeDisposingOldVersion()
    {
        await using var registry = new ModelRegistry();
        var v1Started = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var v1Release = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

        var meta1 = new ModelMetadata("swap_model", "1", "glacier", [new ModelTensorSpec("x", ModelDataType.FP32, [1, 1])], [new ModelTensorSpec("y", ModelDataType.FP32, [1, 1])]);
        var meta2 = meta1 with { Version = "2" };

        var pred1 = new DisposableTrackingPredictor(meta1, async (inputs, _) =>
        {
            v1Started.TrySetResult();
            await v1Release.Task;
            return [ModelTensor.FromFloats("y", [1, 1], [inputs[0].AsFloatSpan()[0] + 10.0f])];
        });

        var pred2 = new DisposableTrackingPredictor(meta2, (inputs, _) =>
            ValueTask.FromResult<IReadOnlyList<ModelTensor>>([
                ModelTensor.FromFloats("y", [1, 1], [inputs[0].AsFloatSpan()[0] + 20.0f])
            ]));

        await registry.LoadVersionAsync("swap_model", "1", pred1, autoPromote: true);
        await registry.LoadVersionAsync("swap_model", "2", pred2, autoPromote: false);

        // Start in-flight v1 call
        Task<ModelInferenceResult> inFlightV1 = registry.InferAsync("swap_model", null, [ModelTensor.FromFloats("x", [1, 1], [5.0f])]);
        await v1Started.Task;

        // Hot-swap to v2 while v1 is still executing
        registry.PromoteVersion("swap_model", "2");

        // New requests immediately hit v2 with zero blocking
        ModelInferenceResult v2Res = await registry.InferAsync("swap_model", null, [ModelTensor.FromFloats("x", [1, 1], [5.0f])]);
        Assert.Equal("2", v2Res.ModelVersion);
        Assert.Equal(25.0f, v2Res.Outputs[0].AsFloatSpan()[0]);

        // Start unloading v1: must NOT dispose while v1 in-flight request is active
        Task unloadTask = registry.UnloadVersionAsync("swap_model", "1");
        await Task.Delay(30);
        Assert.False(unloadTask.IsCompleted);
        Assert.Equal(0, pred1.DisposeCount);

        // Complete v1 request -> v1 finishes cleanly, then unloads & disposes
        v1Release.SetResult();
        ModelInferenceResult v1Res = await inFlightV1;
        await unloadTask;

        Assert.Equal("1", v1Res.ModelVersion);
        Assert.Equal(15.0f, v1Res.Outputs[0].AsFloatSpan()[0]);
        Assert.Equal(1, pred1.DisposeCount);
        Assert.False(registry.IsModelReady("swap_model", "1"));
        Assert.True(registry.IsModelReady("swap_model", "2"));
    }

    [Fact]
    public async Task ModelRegistry_TrafficSplitPolicy_CanaryPercentageAndAsyncShadowDivergenceMetrics()
    {
        await using var registry = new ModelRegistry();
        var shadowGate = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

        var meta = new ModelMetadata("canary_model", "1", "glacier", [new ModelTensorSpec("x", ModelDataType.FP32, [1, 1])], [new ModelTensorSpec("y", ModelDataType.FP32, [1, 1])]);

        var v1 = new DelegateModelPredictor(meta, (inputs, _) =>
            ValueTask.FromResult<IReadOnlyList<ModelTensor>>([ModelTensor.FromFloats("y", [1, 1], [inputs[0].AsFloatSpan()[0]])]));

        var v2Canary = new DelegateModelPredictor(meta with { Version = "2" }, (inputs, _) =>
            ValueTask.FromResult<IReadOnlyList<ModelTensor>>([ModelTensor.FromFloats("y", [1, 1], [inputs[0].AsFloatSpan()[0] * 2.0f])]));

        var v3Shadow = new DelegateModelPredictor(meta with { Version = "3" }, async (inputs, _) =>
        {
            await shadowGate.Task;
            // Deliberately diverge by 0.25 from primary
            return [ModelTensor.FromFloats("y", [1, 1], [inputs[0].AsFloatSpan()[0] + 0.25f])];
        });

        await registry.LoadVersionAsync("canary_model", "1", v1, autoPromote: true);
        await registry.LoadVersionAsync("canary_model", "2", v2Canary, autoPromote: false);
        await registry.LoadVersionAsync("canary_model", "3", v3Shadow, autoPromote: false);

        registry.SetTrafficSplitPolicy("canary_model", new TrafficSplitPolicy(
            primaryVersion: "1",
            canaryVersion: "2",
            canaryPercentage: 25.0,
            shadowVersion: "3",
            shadowPercentage: 100.0,
            divergenceTolerance: 0.1));

        int primaryHits = 0;
        int canaryHits = 0;
        var input = new[] { ModelTensor.FromFloats("x", [1, 1], [4.0f]) };

        // Primary must return immediately even though shadowGate is still blocked!
        for (int i = 0; i < 100; i++)
        {
            var res = await registry.InferAsync("canary_model", null, input);
            if (res.IsCanary) canaryHits++;
            else primaryHits++;
        }

        Assert.Equal(75, primaryHits);
        Assert.Equal(25, canaryHits);

        // Now release shadow tasks and wait deterministically
        shadowGate.SetResult();
        await registry.WaitForPendingShadowsAsync("canary_model");

        var metrics = registry.GetTrafficMetrics("canary_model")!;
        Assert.Equal(75, metrics.PrimaryCount);
        Assert.Equal(25, metrics.CanaryCount);
        Assert.Equal(75, metrics.ShadowCount);
        Assert.Equal(75, metrics.ShadowSuccessCount);
        Assert.Equal(0, metrics.ShadowFailureCount);
        Assert.Equal(0.25, metrics.LastOutputMaxAbsDivergence, precision: 5);
        Assert.Equal(0.25, metrics.MaxObservedOutputDivergence, precision: 5);
        Assert.Equal(75, metrics.DivergenceExceedCount);
    }

    [Fact]
    public async Task ModelRegistry_MultiModelIsolation_AndShadowFailureDoesNotAffectPrimary()
    {
        await using var registry = new ModelRegistry();

        var m1Meta = new ModelMetadata("model_a", "1", "glacier", [new ModelTensorSpec("x", ModelDataType.INT32, [1])], [new ModelTensorSpec("y", ModelDataType.INT32, [1])]);
        var m2Meta = new ModelMetadata("model_b", "1", "glacier", [new ModelTensorSpec("x", ModelDataType.INT32, [1])], [new ModelTensorSpec("y", ModelDataType.INT32, [1])]);

        await registry.LoadVersionAsync("model_a", "1", new DelegateModelPredictor(m1Meta, (inputs, _) =>
            ValueTask.FromResult<IReadOnlyList<ModelTensor>>([ModelTensor.FromInt32("y", [1], [inputs[0].AsInt32Span()[0] + 1])])));
        await registry.LoadVersionAsync("model_a", "2", new DelegateModelPredictor(m1Meta with { Version = "2" }, (_, _) =>
            throw new InvalidOperationException("shadow boom")), autoPromote: false);

        await registry.LoadVersionAsync("model_b", "1", new DelegateModelPredictor(m2Meta, (inputs, _) =>
            ValueTask.FromResult<IReadOnlyList<ModelTensor>>([ModelTensor.FromInt32("y", [1], [inputs[0].AsInt32Span()[0] * 3])])));

        registry.SetTrafficSplitPolicy("model_a", new TrafficSplitPolicy("1", shadowVersion: "2", shadowPercentage: 100.0));

        var resA = await registry.InferAsync("model_a", null, [ModelTensor.FromInt32("x", [1], [7])]);
        Assert.Equal(8, resA.Outputs[0].AsInt32Span()[0]);

        await registry.WaitForPendingShadowsAsync("model_a");
        var metrics = registry.GetTrafficMetrics("model_a")!;
        Assert.Equal(1, metrics.ShadowCount);
        Assert.Equal(0, metrics.ShadowSuccessCount);
        Assert.Equal(1, metrics.ShadowFailureCount);

        await registry.UnloadVersionAsync("model_a", "1");
        Assert.True(registry.IsModelReady("model_b", "1"));
        var resB = await registry.InferAsync("model_b", null, [ModelTensor.FromInt32("x", [1], [7])]);
        Assert.Equal(21, resB.Outputs[0].AsInt32Span()[0]);
        Assert.Equal(["model_a", "model_b"], registry.ListModels());
    }
}
