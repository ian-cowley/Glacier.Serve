namespace Glacier.Serve.Tests;

using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Serve.Inference.Batching;
using Glacier.Serve.Models;
using Xunit;

public class DynamicMicroBatcherTests
{
    [Fact]
    public async Task DynamicMicroBatcher_BatchesConcurrentFixedRequests_AndUnbatchesToCallers()
    {
        var batchSizes = new List<int>();
        var gate = new SemaphoreSlim(0, 10);

        await using var batcher = new DynamicMicroBatcher(
            (inputs, _) =>
            {
                ModelTensor x = inputs[0];
                int bs = x.Shape[0];
                lock (batchSizes) batchSizes.Add(bs);

                var src = x.AsFloatSpan();
                var dst = new float[src.Length];
                for (int i = 0; i < src.Length; i++)
                    dst[i] = src[i] * 10.0f;

                return ValueTask.FromResult<IReadOnlyList<ModelTensor>>([
                    ModelTensor.FromFloats("y", x.Shape, dst)
                ]);
            },
            new DynamicMicroBatcherOptions(MaxBatchSize: 4, MaxBatchDelayMs: 50));

        // Launch 8 concurrent fixed-shape [1, 2] requests
        var tasks = new Task<IReadOnlyList<ModelTensor>>[8];
        for (int i = 0; i < 8; i++)
        {
            float v = i + 1;
            tasks[i] = batcher.SubmitAsync([ModelTensor.FromFloats("x", [1, 2], [v, v + 0.5f])]);
        }

        var results = await Task.WhenAll(tasks);

        for (int i = 0; i < 8; i++)
        {
            float v = i + 1;
            Assert.Single(results[i]);
            Assert.Equal([1, 2], results[i][0].Shape);
            Assert.Equal([v * 10.0f, (v + 0.5f) * 10.0f], results[i][0].AsFloatSpan().ToArray());
        }

        var metrics = batcher.GetMetrics();
        Assert.Equal(8, metrics.TotalRequests);
        Assert.Equal(0, metrics.RaggedBatches);
        Assert.True(metrics.TotalBatches >= 2);
    }

    [Fact]
    public async Task DynamicMicroBatcher_RaggedInputs_ZeroPadsAddsLengthMetadataAndUnpads()
    {
        int[]? observedPaddedShape = null;
        int[]? observedLengths = null;
        float[]? observedPaddedFloats = null;

        await using var batcher = new DynamicMicroBatcher(
            async (inputs, _) =>
            {
                // Yield briefly so concurrent callers queue into one ragged batch
                await Task.Delay(5);
                ModelTensor tokens = inputs[0];
                ModelTensor lengths = inputs[1];

                Assert.Equal("tokens_lengths", lengths.Name);
                Assert.Equal(ModelDataType.INT32, lengths.DataType);

                observedPaddedShape = tokens.Shape;
                observedLengths = lengths.AsInt32Span().ToArray();
                observedPaddedFloats = tokens.AsFloatSpan().ToArray();

                // Echo padded values * 2 and return output + output_lengths for unpadding
                var outData = new float[observedPaddedFloats.Length];
                for (int i = 0; i < outData.Length; i++)
                    outData[i] = observedPaddedFloats[i] * 2.0f;

                return [
                    ModelTensor.FromFloats("logits", tokens.Shape, outData),
                    ModelTensor.FromInt32("logits_lengths", lengths.Shape, observedLengths)
                ];
            },
            new DynamicMicroBatcherOptions(MaxBatchSize: 3, MaxBatchDelayMs: 100));

        // Submit 3 ragged requests [1, 2], [1, 4], [1, 1]
        var t0 = batcher.SubmitAsync([ModelTensor.FromFloats("tokens", [1, 2], [1.0f, 2.0f])]);
        var t1 = batcher.SubmitAsync([ModelTensor.FromFloats("tokens", [1, 4], [3.0f, 4.0f, 5.0f, 6.0f])]);
        var t2 = batcher.SubmitAsync([ModelTensor.FromFloats("tokens", [1, 1], [7.0f])]);

        var results = await Task.WhenAll(t0, t1, t2);

        Assert.Equal([3, 4], observedPaddedShape!);
        Assert.Equal([2, 4, 1], observedLengths!);
        // Zero-padded layout: row0=[1,2,0,0], row1=[3,4,5,6], row2=[7,0,0,0]
        Assert.Equal([1f, 2f, 0f, 0f, 3f, 4f, 5f, 6f, 7f, 0f, 0f, 0f], observedPaddedFloats!);

        // Unbatched & unpadded back to each caller's exact original sequence length
        Assert.Equal([1, 2], results[0][0].Shape);
        Assert.Equal([2.0f, 4.0f], results[0][0].AsFloatSpan().ToArray());

        Assert.Equal([1, 4], results[1][0].Shape);
        Assert.Equal([6.0f, 8.0f, 10.0f, 12.0f], results[1][0].AsFloatSpan().ToArray());

        Assert.Equal([1, 1], results[2][0].Shape);
        Assert.Equal([14.0f], results[2][0].AsFloatSpan().ToArray());

        Assert.Equal(1, batcher.GetMetrics().RaggedBatches);
    }

    [Fact]
    public async Task DynamicMicroBatcher_Ragged2DUnbatchedBytesAndNumeric_PadsMultiDimAndUnbatches()
    {
        int[]? observedLenShape = null;
        int[]? observedLenData = null;

        await using var batcher = new DynamicMicroBatcher(
            (inputs, _) =>
            {
                ModelTensor grid = inputs[0];
                ModelTensor lengths = inputs[1];
                observedLenShape = lengths.Shape;
                observedLenData = lengths.AsInt32Span().ToArray();

                // Sum each sample's elements across [H, W] -> output [batchSize, 1]
                int batchSize = grid.Shape[0];
                int h = grid.Shape[1];
                int w = grid.Shape[2];
                var data = grid.AsInt32Span();
                var sums = new int[batchSize];
                for (int b = 0; b < batchSize; b++)
                {
                    int s = 0;
                    for (int idx = 0; idx < h * w; idx++)
                        s += data[b * h * w + idx];
                    sums[b] = s;
                }

                return ValueTask.FromResult<IReadOnlyList<ModelTensor>>([
                    ModelTensor.FromInt32("sum", [batchSize, 1], sums)
                ]);
            },
            new DynamicMicroBatcherOptions(MaxBatchSize: 2, MaxBatchDelayMs: 50));

        // Two 2D unbatched tensors with differing height AND width: [2, 2] and [3, 4]
        var t0 = batcher.SubmitAsync([ModelTensor.FromInt32("grid", [2, 2], [1, 2, 3, 4])]); // sum = 10
        var t1 = batcher.SubmitAsync([ModelTensor.FromInt32("grid", [3, 4], [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3])]); // sum = 24

        var results = await Task.WhenAll(t0, t1);

        Assert.Equal([2, 2], observedLenShape!);
        Assert.Equal([2, 2, 3, 4], observedLenData!);

        Assert.Equal([1], results[0][0].Shape);
        Assert.Equal([10], results[0][0].AsInt32Span().ToArray());

        Assert.Equal([1], results[1][0].Shape);
        Assert.Equal([24], results[1][0].AsInt32Span().ToArray());
    }

    [Fact]
    public async Task DynamicMicroBatcher_DelayTimerFlushesPartialBatch_AndPropagatesCancellation()
    {
        await using var batcher = new DynamicMicroBatcher(
            (inputs, _) => ValueTask.FromResult<IReadOnlyList<ModelTensor>>(inputs),
            new DynamicMicroBatcherOptions(MaxBatchSize: 16, MaxBatchDelayMs: 10));

        using var cts = new CancellationTokenSource();
        cts.Cancel();

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            batcher.SubmitAsync([ModelTensor.FromFloats("x", [1, 1], [1.0f])], cts.Token));

        // Partial batch of 1 must flush promptly via MaxBatchDelayMs=10 even though MaxBatchSize=16
        var res = await batcher.SubmitAsync([ModelTensor.FromStrings("s", [1, 2], ["a", "b"])]);
        Assert.Equal(["a", "b"], res[0].ToStringArray());
    }

    [Fact]
    public async Task DynamicMicroBatcher_WithModelRegistryAndRaggedBytes_WorksAndIsolatesFailures()
    {
        await using var registry = new ModelRegistry();
        var meta = new ModelMetadata(
            "ragged_bytes",
            "1",
            "glacier",
            [new ModelTensorSpec("tokens", ModelDataType.BYTES, [-1, -1])],
            [new ModelTensorSpec("counts", ModelDataType.INT32, [-1, 1])]);

        await registry.LoadVersionAsync("ragged_bytes", "1", new DelegateModelPredictor(meta, (inputs, _) =>
        {
            ModelTensor tokens = inputs[0];
            ModelTensor lengths = inputs[1];
            Assert.Equal("tokens_lengths", lengths.Name);
            int[] lens = lengths.AsInt32Span().ToArray();
            return ValueTask.FromResult<IReadOnlyList<ModelTensor>>([
                ModelTensor.FromInt32("counts", [tokens.Shape[0], 1], lens)
            ]);
        }));

        await using var batcher = new DynamicMicroBatcher(
            registry,
            "ragged_bytes",
            options: new DynamicMicroBatcherOptions(MaxBatchSize: 4, MaxBatchDelayMs: 50));

        var b0 = batcher.SubmitAsync([ModelTensor.FromStrings("tokens", [1, 2], ["hi", "there"])]);
        var b1 = batcher.SubmitAsync([ModelTensor.FromStrings("tokens", [1, 3], ["one", "two", "three"])]);

        var results = await Task.WhenAll(b0, b1);
        Assert.Equal([2], results[0][0].AsInt32Span().ToArray());
        Assert.Equal([3], results[1][0].AsInt32Span().ToArray());

        // Predictor exception propagates cleanly to caller
        await using var failingBatcher = new DynamicMicroBatcher(
            (_, _) => ValueTask.FromException<IReadOnlyList<ModelTensor>>(new InvalidOperationException("batch failed")),
            new DynamicMicroBatcherOptions(MaxBatchSize: 2, MaxBatchDelayMs: 10));

        await Assert.ThrowsAsync<InvalidOperationException>(() =>
            failingBatcher.SubmitAsync([ModelTensor.FromFloats("x", [1, 1], [1.0f])]));
    }
}
