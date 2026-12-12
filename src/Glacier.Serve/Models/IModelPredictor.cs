namespace Glacier.Serve.Models;

using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;

/// <summary>
/// Tensor specification used in model metadata and warmup input synthesis.
/// Negative dimension sizes (e.g. -1) denote dynamic axes.
/// </summary>
public sealed record ModelTensorSpec(
    string Name,
    ModelDataType DataType,
    int[] Shape);

/// <summary>
/// Metadata describing a hosted model version's signature and tensor contracts.
/// </summary>
public sealed record ModelMetadata(
    string Name,
    string Version,
    string Platform,
    IReadOnlyList<ModelTensorSpec> Inputs,
    IReadOnlyList<ModelTensorSpec> Outputs,
    IReadOnlyDictionary<string, string>? Parameters = null);

/// <summary>
/// Generic predictor contract hosted by <see cref="ModelRegistry"/>.
/// Implementations may optionally implement <see cref="IDisposable"/> or <see cref="IAsyncDisposable"/>
/// for automatic resource release during <see cref="ModelRegistry.UnloadVersionAsync"/>.
/// </summary>
public interface IModelPredictor
{
    ModelMetadata GetMetadata();

    ValueTask<IReadOnlyList<ModelTensor>> PredictAsync(
        IReadOnlyList<ModelTensor> inputs,
        CancellationToken cancellationToken = default);
}

/// <summary>
/// Lightweight delegate-backed <see cref="IModelPredictor"/> implementation.
/// </summary>
public sealed class DelegateModelPredictor : IModelPredictor
{
    private readonly ModelMetadata _metadata;
    private readonly Func<IReadOnlyList<ModelTensor>, CancellationToken, ValueTask<IReadOnlyList<ModelTensor>>> _handler;

    public DelegateModelPredictor(
        ModelMetadata metadata,
        Func<IReadOnlyList<ModelTensor>, CancellationToken, ValueTask<IReadOnlyList<ModelTensor>>> handler)
    {
        _metadata = metadata ?? throw new ArgumentNullException(nameof(metadata));
        _handler = handler ?? throw new ArgumentNullException(nameof(handler));
    }

    public ModelMetadata GetMetadata() => _metadata;

    public ValueTask<IReadOnlyList<ModelTensor>> PredictAsync(
        IReadOnlyList<ModelTensor> inputs,
        CancellationToken cancellationToken = default)
        => _handler(inputs, cancellationToken);
}
