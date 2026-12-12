namespace Glacier.Serve.Models;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Threading;
using System.Threading.Tasks;

/// <summary>
/// Configuration for <see cref="ModelWarmupRunner"/> passes before transitioning a version to READY.
/// </summary>
public sealed record ModelWarmupOptions(
    int Iterations = 3,
    IReadOnlyList<IReadOnlyList<ModelTensor>>? SampleInputs = null,
    int DynamicDimensionFallback = 1,
    TimeSpan? Timeout = null);

/// <summary>
/// Result summary produced by <see cref="ModelWarmupRunner"/>.
/// </summary>
public sealed record ModelWarmupResult(
    bool Succeeded,
    int IterationsCompleted,
    double TotalElapsedMs,
    double MeanLatencyMs,
    string? ErrorMessage = null);

/// <summary>
/// Executes deterministic warmup inference passes on a newly loaded <see cref="IModelPredictor"/>
/// before transitioning the model version to <see cref="ModelVersionState.Ready"/>.
/// </summary>
public sealed class ModelWarmupRunner
{
    public async Task<ModelWarmupResult> RunAsync(
        IModelPredictor predictor,
        ModelWarmupOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(predictor);
        options ??= new ModelWarmupOptions();

        if (options.Iterations <= 0)
            return new ModelWarmupResult(true, 0, 0.0, 0.0);

        IReadOnlyList<IReadOnlyList<ModelTensor>> batches = options.SampleInputs is { Count: > 0 }
            ? options.SampleInputs
            : [SynthesizeInputs(predictor.GetMetadata(), options.DynamicDimensionFallback)];

        using var timeoutCts = options.Timeout.HasValue
            ? CancellationTokenSource.CreateLinkedTokenSource(cancellationToken)
            : null;
        if (timeoutCts != null)
            timeoutCts.CancelAfter(options.Timeout!.Value);
        CancellationToken effectiveCt = timeoutCts?.Token ?? cancellationToken;

        long startTick = Stopwatch.GetTimestamp();
        int completed = 0;

        try
        {
            for (int i = 0; i < options.Iterations; i++)
            {
                effectiveCt.ThrowIfCancellationRequested();
                IReadOnlyList<ModelTensor> inputBatch = batches[i % batches.Count];
                _ = await predictor.PredictAsync(inputBatch, effectiveCt).ConfigureAwait(false);
                completed++;
            }

            double elapsedMs = Stopwatch.GetElapsedTime(startTick).TotalMilliseconds;
            double meanMs = completed > 0 ? elapsedMs / completed : 0.0;
            return new ModelWarmupResult(true, completed, elapsedMs, meanMs);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception ex)
        {
            double elapsedMs = Stopwatch.GetElapsedTime(startTick).TotalMilliseconds;
            double meanMs = completed > 0 ? elapsedMs / completed : 0.0;
            return new ModelWarmupResult(false, completed, elapsedMs, meanMs, ex.Message);
        }
    }

    public static IReadOnlyList<ModelTensor> SynthesizeInputs(ModelMetadata metadata, int dynamicDimFallback = 1)
    {
        ArgumentNullException.ThrowIfNull(metadata);
        if (dynamicDimFallback <= 0)
            throw new ArgumentOutOfRangeException(nameof(dynamicDimFallback), "Dynamic dimension fallback must be positive.");

        var inputs = new ModelTensor[metadata.Inputs.Count];
        for (int i = 0; i < metadata.Inputs.Count; i++)
        {
            ModelTensorSpec spec = metadata.Inputs[i];
            int[] concreteShape = new int[spec.Shape.Length];
            for (int d = 0; d < spec.Shape.Length; d++)
                concreteShape[d] = spec.Shape[d] > 0 ? spec.Shape[d] : dynamicDimFallback;

            inputs[i] = ModelTensor.CreateZeros(spec.Name, spec.DataType, concreteShape);
        }

        return inputs;
    }
}
