namespace Glacier.Serve.Inference.Batching;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Threading;
using System.Threading.Channels;
using System.Threading.Tasks;
using Glacier.Serve.Models;

/// <summary>
/// Configuration for <see cref="DynamicMicroBatcher"/>.
/// </summary>
public sealed record DynamicMicroBatcherOptions(
    int MaxBatchSize = 32,
    int MaxBatchDelayMs = 10,
    int MaxQueueSize = 4096,
    string LengthMetadataSuffix = "_lengths",
    bool UnpadOutputsUsingLengthMetadata = true);

/// <summary>
/// Snapshot of micro-batching statistics.
/// </summary>
public sealed record DynamicMicroBatcherMetrics(
    long TotalRequests,
    long TotalBatches,
    long RaggedBatches,
    int LastBatchSize,
    double AverageBatchSize);

/// <summary>
/// Dynamically batches concurrent fixed-shape and ragged-shape tensor inference requests
/// up to <see cref="DynamicMicroBatcherOptions.MaxBatchSize"/> or <see cref="DynamicMicroBatcherOptions.MaxBatchDelayMs"/>,
/// automatically zero-padding ragged inputs and attaching INT32 length metadata before dispatching
/// and unbatching outputs back to each caller's <see cref="TaskCompletionSource{TResult}"/>.
/// </summary>
public sealed class DynamicMicroBatcher : IAsyncDisposable
{
    private sealed class PendingRequest
    {
        public required IReadOnlyList<ModelTensor> Inputs { get; init; }
        public required TaskCompletionSource<IReadOnlyList<ModelTensor>> Tcs { get; init; }
        public required CancellationToken CancellationToken { get; init; }
        public CancellationTokenRegistration CancelRegistration;
    }

    private readonly Func<IReadOnlyList<ModelTensor>, CancellationToken, ValueTask<IReadOnlyList<ModelTensor>>> _batchExecutor;
    private readonly DynamicMicroBatcherOptions _options;
    private readonly Channel<PendingRequest> _channel;
    private readonly CancellationTokenSource _shutdownCts = new();
    private readonly Task _workerTask;

    private long _totalRequests;
    private long _totalBatches;
    private long _raggedBatches;
    private int _lastBatchSize;
    private int _disposed;

    public DynamicMicroBatcher(IModelPredictor predictor, DynamicMicroBatcherOptions? options = null)
        : this(
            (predictor ?? throw new ArgumentNullException(nameof(predictor))).PredictAsync,
            options)
    {
    }

    public DynamicMicroBatcher(
        ModelRegistry registry,
        string modelName,
        string? version = null,
        DynamicMicroBatcherOptions? options = null)
        : this(
            async (inputs, ct) =>
            {
                var res = await (registry ?? throw new ArgumentNullException(nameof(registry)))
                    .InferAsync(modelName, version, inputs, ct)
                    .ConfigureAwait(false);
                return res.Outputs;
            },
            options)
    {
        ArgumentException.ThrowIfNullOrEmpty(modelName);
    }

    public DynamicMicroBatcher(
        Func<IReadOnlyList<ModelTensor>, CancellationToken, ValueTask<IReadOnlyList<ModelTensor>>> batchExecutor,
        DynamicMicroBatcherOptions? options = null)
    {
        _batchExecutor = batchExecutor ?? throw new ArgumentNullException(nameof(batchExecutor));
        _options = options ?? new DynamicMicroBatcherOptions();

        if (_options.MaxBatchSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "MaxBatchSize must be positive.");
        if (_options.MaxBatchDelayMs < 0)
            throw new ArgumentOutOfRangeException(nameof(options), "MaxBatchDelayMs must be non-negative.");
        if (_options.MaxQueueSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "MaxQueueSize must be positive.");

        _channel = Channel.CreateBounded<PendingRequest>(new BoundedChannelOptions(_options.MaxQueueSize)
        {
            SingleReader = true,
            SingleWriter = false,
            FullMode = BoundedChannelFullMode.Wait
        });

        _workerTask = Task.Run(() => RunBatchLoopAsync(_shutdownCts.Token));
    }

    public Task<IReadOnlyList<ModelTensor>> SubmitAsync(
        IReadOnlyList<ModelTensor> inputs,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentNullException.ThrowIfNull(inputs);
        if (inputs.Count == 0)
            throw new ArgumentException("Inference request must contain at least one input tensor.", nameof(inputs));

        cancellationToken.ThrowIfCancellationRequested();

        var tcs = new TaskCompletionSource<IReadOnlyList<ModelTensor>>(TaskCreationOptions.RunContinuationsAsynchronously);
        var item = new PendingRequest
        {
            Inputs = inputs,
            Tcs = tcs,
            CancellationToken = cancellationToken
        };

        if (cancellationToken.CanBeCanceled)
        {
            item.CancelRegistration = cancellationToken.Register(static state =>
            {
                var req = (PendingRequest)state!;
                req.Tcs.TrySetCanceled(req.CancellationToken);
            }, item);
        }

        if (!_channel.Writer.TryWrite(item))
        {
            return EnqueueSlowAsync(item, cancellationToken);
        }

        return item.Tcs.Task;
    }

    private async Task<IReadOnlyList<ModelTensor>> EnqueueSlowAsync(PendingRequest item, CancellationToken ct)
    {
        try
        {
            await _channel.Writer.WriteAsync(item, ct).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            item.Tcs.TrySetCanceled(ct);
            item.CancelRegistration.Dispose();
        }
        catch (ChannelClosedException)
        {
            item.Tcs.TrySetException(new ObjectDisposedException(nameof(DynamicMicroBatcher)));
            item.CancelRegistration.Dispose();
        }
        return await item.Tcs.Task.ConfigureAwait(false);
    }

    public DynamicMicroBatcherMetrics GetMetrics()
    {
        long reqs = Volatile.Read(ref _totalRequests);
        long batches = Volatile.Read(ref _totalBatches);
        long ragged = Volatile.Read(ref _raggedBatches);
        int last = Volatile.Read(ref _lastBatchSize);
        return new DynamicMicroBatcherMetrics(
            reqs,
            batches,
            ragged,
            last,
            batches > 0 ? (double)reqs / batches : 0.0);
    }

    private async Task RunBatchLoopAsync(CancellationToken ct)
    {
        var batch = new List<PendingRequest>(_options.MaxBatchSize);

        try
        {
            while (await _channel.Reader.WaitToReadAsync(ct).ConfigureAwait(false))
            {
                batch.Clear();

                if (!_channel.Reader.TryRead(out PendingRequest? first))
                    continue;

                if (!first.CancellationToken.IsCancellationRequested && !first.Tcs.Task.IsCompleted)
                    batch.Add(first);
                else
                    first.CancelRegistration.Dispose();

                if (_options.MaxBatchSize > 1 && _options.MaxBatchDelayMs > 0)
                {
                    long deadlineTick = Stopwatch.GetTimestamp() + (long)(_options.MaxBatchDelayMs * (Stopwatch.Frequency / 1000.0));
                    while (batch.Count < _options.MaxBatchSize)
                    {
                        while (batch.Count < _options.MaxBatchSize && _channel.Reader.TryRead(out PendingRequest? next))
                        {
                            if (!next.CancellationToken.IsCancellationRequested && !next.Tcs.Task.IsCompleted)
                                batch.Add(next);
                            else
                                next.CancelRegistration.Dispose();
                        }

                        if (batch.Count >= _options.MaxBatchSize)
                            break;

                        long remainingTicks = deadlineTick - Stopwatch.GetTimestamp();
                        if (remainingTicks <= 0)
                            break;

                        int remainingMs = Math.Max(1, (int)(remainingTicks * 1000L / Stopwatch.Frequency));
                        using var delayCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                        delayCts.CancelAfter(remainingMs);
                        try
                        {
                            if (!await _channel.Reader.WaitToReadAsync(delayCts.Token).ConfigureAwait(false))
                                break;
                        }
                        catch (OperationCanceledException) when (!ct.IsCancellationRequested)
                        {
                            break;
                        }
                    }
                }
                else
                {
                    while (batch.Count < _options.MaxBatchSize && _channel.Reader.TryRead(out PendingRequest? next))
                    {
                        if (!next.CancellationToken.IsCancellationRequested && !next.Tcs.Task.IsCompleted)
                            batch.Add(next);
                        else
                            next.CancelRegistration.Dispose();
                    }
                }

                if (batch.Count == 0)
                    continue;

                await ProcessCollectedBatchAsync(batch, ct).ConfigureAwait(false);
            }
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            // Normal shutdown
        }
        finally
        {
            while (_channel.Reader.TryRead(out PendingRequest? leftover))
            {
                leftover.Tcs.TrySetCanceled(ct);
                leftover.CancelRegistration.Dispose();
            }
        }
    }

    private async Task ProcessCollectedBatchAsync(List<PendingRequest> batch, CancellationToken ct)
    {
        // Partition into compatible input-signature groups so one malformed request never breaks valid peers.
        var groups = PartitionCompatibleGroups(batch);
        foreach (var group in groups)
        {
            await ExecuteGroupAsync(group, ct).ConfigureAwait(false);
        }
    }

    private static List<List<PendingRequest>> PartitionCompatibleGroups(List<PendingRequest> batch)
    {
        var groups = new List<List<PendingRequest>>(1);
        for (int i = 0; i < batch.Count; i++)
        {
            PendingRequest req = batch[i];
            List<PendingRequest>? matched = null;
            for (int g = 0; g < groups.Count; g++)
            {
                if (IsSignatureCompatible(groups[g][0].Inputs, req.Inputs))
                {
                    matched = groups[g];
                    break;
                }
            }

            if (matched != null)
            {
                matched.Add(req);
            }
            else
            {
                groups.Add([req]);
            }
        }
        return groups;
    }

    private static bool IsSignatureCompatible(IReadOnlyList<ModelTensor> a, IReadOnlyList<ModelTensor> b)
    {
        if (a.Count != b.Count) return false;
        for (int i = 0; i < a.Count; i++)
        {
            if (!string.Equals(a[i].Name, b[i].Name, StringComparison.Ordinal)) return false;
            if (a[i].DataType != b[i].DataType) return false;
            if (a[i].Rank != b[i].Rank) return false;
        }
        return true;
    }

    private async Task ExecuteGroupAsync(List<PendingRequest> group, CancellationToken ct)
    {
        try
        {
            var (batchedInputs, batchAxisPrepended, isRagged) = BuildBatchedInputs(group, _options.LengthMetadataSuffix);

            Interlocked.Add(ref _totalRequests, group.Count);
            Interlocked.Increment(ref _totalBatches);
            if (isRagged)
                Interlocked.Increment(ref _raggedBatches);
            Volatile.Write(ref _lastBatchSize, group.Count);

            IReadOnlyList<ModelTensor> batchedOutputs = await _batchExecutor(batchedInputs, ct).ConfigureAwait(false);

            List<ModelTensor>[] perItemOutputs = UnbatchOutputs(
                batchedOutputs,
                group.Count,
                batchAxisPrepended,
                _options.LengthMetadataSuffix,
                _options.UnpadOutputsUsingLengthMetadata);

            for (int i = 0; i < group.Count; i++)
            {
                group[i].Tcs.TrySetResult(perItemOutputs[i]);
                group[i].CancelRegistration.Dispose();
            }
        }
        catch (Exception ex)
        {
            for (int i = 0; i < group.Count; i++)
            {
                if (ex is OperationCanceledException && group[i].CancellationToken.IsCancellationRequested)
                    group[i].Tcs.TrySetCanceled(group[i].CancellationToken);
                else
                    group[i].Tcs.TrySetException(ex);
                group[i].CancelRegistration.Dispose();
            }
        }
    }

    private static (IReadOnlyList<ModelTensor> BatchedInputs, bool BatchAxisPrepended, bool IsRagged) BuildBatchedInputs(
        IReadOnlyList<PendingRequest> group,
        string lengthSuffix)
    {
        int batchSize = group.Count;
        int inputCount = group[0].Inputs.Count;
        var batched = new List<ModelTensor>(inputCount * 2);

        // Determine whether inputs already carry a singleton leading batch dimension [1, ...]
        bool allHaveSingletonLeadingDim = true;
        for (int i = 0; i < batchSize && allHaveSingletonLeadingDim; i++)
        {
            for (int t = 0; t < inputCount; t++)
            {
                var shape = group[i].Inputs[t].ShapeSpan;
                if (shape.Length < 2 || shape[0] != 1)
                {
                    allHaveSingletonLeadingDim = false;
                    break;
                }
            }
        }

        bool batchAxisPrepended = !allHaveSingletonLeadingDim;
        bool anyRagged = false;

        for (int t = 0; t < inputCount; t++)
        {
            ModelTensor first = group[0].Inputs[t];
            int sampleRank = first.Rank;
            int sampleStartDim = batchAxisPrepended ? 0 : 1;
            int tailRank = sampleRank - sampleStartDim;

            int[] maxTailDims = new int[tailRank];
            bool[] dimVaries = new bool[tailRank];

            for (int d = 0; d < tailRank; d++)
            {
                int firstDim = first.ShapeSpan[sampleStartDim + d];
                int maxDim = firstDim;
                for (int i = 1; i < batchSize; i++)
                {
                    int curDim = group[i].Inputs[t].ShapeSpan[sampleStartDim + d];
                    if (curDim != firstDim)
                        dimVaries[d] = true;
                    if (curDim > maxDim)
                        maxDim = curDim;
                }
                maxTailDims[d] = maxDim;
            }

            int varyingDimsCount = 0;
            int firstVaryingTailIdx = 0;
            for (int d = 0; d < tailRank; d++)
            {
                if (dimVaries[d])
                {
                    if (varyingDimsCount == 0)
                        firstVaryingTailIdx = d;
                    varyingDimsCount++;
                }
            }

            bool tensorRagged = varyingDimsCount > 0;
            if (tensorRagged)
                anyRagged = true;

            int[] batchedShape = new int[1 + tailRank];
            batchedShape[0] = batchSize;
            for (int d = 0; d < tailRank; d++)
                batchedShape[1 + d] = maxTailDims[d];

            ModelTensor paddedTensor = CreateAndCopyBatchedTensor(
                first.Name,
                first.DataType,
                batchedShape,
                group,
                t,
                sampleStartDim,
                tensorRagged);
            batched.Add(paddedTensor);

            if (tensorRagged)
            {
                string lenName = string.Concat(first.Name, lengthSuffix);
                if (varyingDimsCount == 1)
                {
                    int[] lengths = new int[batchSize];
                    int targetAxis = sampleStartDim + firstVaryingTailIdx;
                    for (int i = 0; i < batchSize; i++)
                        lengths[i] = group[i].Inputs[t].ShapeSpan[targetAxis];
                    batched.Add(ModelTensor.FromInt32(lenName, [batchSize], lengths));
                }
                else
                {
                    int[] lengths = new int[batchSize * tailRank];
                    for (int i = 0; i < batchSize; i++)
                    {
                        ReadOnlySpan<int> s = group[i].Inputs[t].ShapeSpan;
                        for (int d = 0; d < tailRank; d++)
                            lengths[i * tailRank + d] = s[sampleStartDim + d];
                    }
                    batched.Add(ModelTensor.FromInt32(lenName, [batchSize, tailRank], lengths));
                }
            }
        }

        return (batched, batchAxisPrepended, anyRagged);
    }

    private static ModelTensor CreateAndCopyBatchedTensor(
        string name,
        ModelDataType dataType,
        int[] batchedShape,
        IReadOnlyList<PendingRequest> group,
        int tensorIndex,
        int sampleStartDim,
        bool isRagged)
    {
        int batchSize = group.Count;
        long totalElements = ModelTensor.ComputeElementCount(batchedShape);
        long sliceElements = batchSize > 0 ? totalElements / batchSize : 0;

        if (dataType == ModelDataType.BYTES)
        {
            var dstItems = new ReadOnlyMemory<byte>[totalElements];
            for (long i = 0; i < totalElements; i++)
                dstItems[i] = ReadOnlyMemory<byte>.Empty;

            for (int i = 0; i < batchSize; i++)
            {
                ModelTensor src = group[i].Inputs[tensorIndex];
                long dstBase = i * sliceElements;
                if (!isRagged)
                {
                    var srcItems = src.BytesElements;
                    for (int j = 0; j < srcItems.Count; j++)
                        dstItems[dstBase + j] = srcItems[j];
                }
                else
                {
                    CopyRaggedElements(
                        src.ShapeSpan[sampleStartDim..],
                        batchedShape.AsSpan(1),
                        src.BytesElements,
                        dstItems,
                        dstBase);
                }
            }

            return ModelTensor.FromBytes(name, batchedShape, dstItems);
        }

        int elemSize = dataType.GetElementByteSize();
        byte[] dstBytes = new byte[checked(totalElements * elemSize)];

        for (int i = 0; i < batchSize; i++)
        {
            ModelTensor src = group[i].Inputs[tensorIndex];
            ReadOnlySpan<byte> srcBytes = src.RawData.Span;
            long dstElementOffset = i * sliceElements;

            if (!isRagged)
            {
                srcBytes.CopyTo(dstBytes.AsSpan(checked((int)(dstElementOffset * elemSize))));
            }
            else
            {
                CopyRaggedRawBytes(
                    src.ShapeSpan[sampleStartDim..],
                    batchedShape.AsSpan(1),
                    srcBytes,
                    dstBytes,
                    dstElementOffset,
                    elemSize);
            }
        }

        return ModelTensor.FromRawBytes(name, dataType, batchedShape, dstBytes);
    }

    private static void CopyRaggedRawBytes(
        ReadOnlySpan<int> srcDims,
        ReadOnlySpan<int> dstDims,
        ReadOnlySpan<byte> srcBytes,
        byte[] dstBytes,
        long dstBaseElement,
        int elemSize)
    {
        if (srcDims.Length == 0)
        {
            srcBytes.CopyTo(dstBytes.AsSpan(checked((int)(dstBaseElement * elemSize))));
            return;
        }

        if (srcDims.Length == 1)
        {
            int copyBytes = srcDims[0] * elemSize;
            srcBytes[..copyBytes].CopyTo(dstBytes.AsSpan(checked((int)(dstBaseElement * elemSize))));
            return;
        }

        long srcInnerStride = 1;
        long dstInnerStride = 1;
        for (int d = 1; d < srcDims.Length; d++)
        {
            srcInnerStride *= srcDims[d];
            dstInnerStride *= dstDims[d];
        }

        int srcOuter = srcDims[0];
        for (int i = 0; i < srcOuter; i++)
        {
            CopyRaggedRawBytes(
                srcDims[1..],
                dstDims[1..],
                srcBytes.Slice(checked((int)(i * srcInnerStride * elemSize)), checked((int)(srcInnerStride * elemSize))),
                dstBytes,
                dstBaseElement + i * dstInnerStride,
                elemSize);
        }
    }

    private static void CopyRaggedElements(
        ReadOnlySpan<int> srcDims,
        ReadOnlySpan<int> dstDims,
        IReadOnlyList<ReadOnlyMemory<byte>> srcItems,
        ReadOnlyMemory<byte>[] dstItems,
        long dstBaseElement)
    {
        CopyRaggedElementsRecursive(srcDims, dstDims, srcItems, 0, dstItems, dstBaseElement);
    }

    private static void CopyRaggedElementsRecursive(
        ReadOnlySpan<int> srcDims,
        ReadOnlySpan<int> dstDims,
        IReadOnlyList<ReadOnlyMemory<byte>> srcItems,
        int srcBaseElement,
        ReadOnlyMemory<byte>[] dstItems,
        long dstBaseElement)
    {
        if (srcDims.Length == 0)
        {
            dstItems[dstBaseElement] = srcItems[srcBaseElement];
            return;
        }

        if (srcDims.Length == 1)
        {
            for (int i = 0; i < srcDims[0]; i++)
                dstItems[dstBaseElement + i] = srcItems[srcBaseElement + i];
            return;
        }

        int srcInnerStride = 1;
        long dstInnerStride = 1;
        for (int d = 1; d < srcDims.Length; d++)
        {
            srcInnerStride *= srcDims[d];
            dstInnerStride *= dstDims[d];
        }

        int srcOuter = srcDims[0];
        for (int i = 0; i < srcOuter; i++)
        {
            CopyRaggedElementsRecursive(
                srcDims[1..],
                dstDims[1..],
                srcItems,
                srcBaseElement + i * srcInnerStride,
                dstItems,
                dstBaseElement + i * dstInnerStride);
        }
    }

    internal static List<ModelTensor>[] UnbatchOutputs(
        IReadOnlyList<ModelTensor> batchedOutputs,
        int batchSize,
        bool batchAxisPrepended,
        string lengthSuffix,
        bool unpadUsingLengthMetadata)
    {
        var result = new List<ModelTensor>[batchSize];
        for (int i = 0; i < batchSize; i++)
            result[i] = new List<ModelTensor>(batchedOutputs.Count);

        Dictionary<string, int[]>? outputLengthHints = null;
        if (unpadUsingLengthMetadata && !string.IsNullOrEmpty(lengthSuffix))
        {
            for (int t = 0; t < batchedOutputs.Count; t++)
            {
                ModelTensor candidate = batchedOutputs[t];
                if (candidate.DataType == ModelDataType.INT32 &&
                    candidate.Name.EndsWith(lengthSuffix, StringComparison.Ordinal) &&
                    candidate.Rank == 1 &&
                    candidate.ShapeSpan[0] == batchSize)
                {
                    outputLengthHints ??= new Dictionary<string, int[]>(StringComparer.Ordinal);
                    string targetName = candidate.Name[..^lengthSuffix.Length];
                    outputLengthHints[targetName] = candidate.AsInt32Span().ToArray();
                }
            }
        }

        for (int t = 0; t < batchedOutputs.Count; t++)
        {
            ModelTensor output = batchedOutputs[t];
            if (output.Rank == 0 || output.ShapeSpan[0] != batchSize)
                throw new InvalidOperationException($"Batched output tensor '{output.Name}' leading dimension ({(output.Rank > 0 ? output.ShapeSpan[0] : 0)}) does not match batch size {batchSize}.");

            int[]? unpadLengths = null;
            outputLengthHints?.TryGetValue(output.Name, out unpadLengths);

            ReadOnlySpan<int> tailShape = output.ShapeSpan[1..];
            long sliceElements = tailShape.IsEmpty ? 1 : ModelTensor.ComputeElementCount(tailShape);

            int[] fullSliceShape;
            if (batchAxisPrepended)
            {
                fullSliceShape = tailShape.IsEmpty ? [1] : tailShape.ToArray();
            }
            else
            {
                fullSliceShape = new int[1 + tailShape.Length];
                fullSliceShape[0] = 1;
                tailShape.CopyTo(fullSliceShape.AsSpan(1));
            }

            if (output.DataType == ModelDataType.BYTES)
            {
                var srcItems = output.BytesElements;
                for (int i = 0; i < batchSize; i++)
                {
                    int sliceStart = checked((int)(i * sliceElements));
                    int itemCount = (int)sliceElements;
                    int[] itemShape = fullSliceShape;

                    if (unpadLengths != null && TryComputeUnpaddedShape(fullSliceShape, batchAxisPrepended, unpadLengths[i], out int[]? trimmedShape, out long trimmedElements))
                    {
                        itemShape = trimmedShape!;
                        itemCount = (int)trimmedElements;
                    }

                    var itemBytes = new ReadOnlyMemory<byte>[itemCount];
                    for (int j = 0; j < itemCount; j++)
                        itemBytes[j] = srcItems[sliceStart + j];

                    result[i].Add(ModelTensor.FromBytes(output.Name, itemShape, itemBytes));
                }
            }
            else
            {
                int elemSize = output.DataType.GetElementByteSize();
                ReadOnlySpan<byte> raw = output.RawData.Span;
                for (int i = 0; i < batchSize; i++)
                {
                    int byteStart = checked((int)(i * sliceElements * elemSize));
                    int elemCount = (int)sliceElements;
                    int[] itemShape = fullSliceShape;

                    if (unpadLengths != null && TryComputeUnpaddedShape(fullSliceShape, batchAxisPrepended, unpadLengths[i], out int[]? trimmedShape, out long trimmedElements))
                    {
                        itemShape = trimmedShape!;
                        elemCount = (int)trimmedElements;
                    }

                    ReadOnlySpan<byte> sliceRaw = raw.Slice(byteStart, elemCount * elemSize);
                    result[i].Add(ModelTensor.FromRawBytes(output.Name, output.DataType, itemShape, sliceRaw));
                }
            }
        }

        return result;
    }

    private static bool TryComputeUnpaddedShape(
        int[] sliceShape,
        bool batchAxisPrepended,
        int validLen,
        out int[]? trimmedShape,
        out long trimmedElements)
    {
        int seqAxis = batchAxisPrepended ? 0 : 1;
        if (seqAxis >= sliceShape.Length || validLen < 0 || validLen > sliceShape[seqAxis])
        {
            trimmedShape = null;
            trimmedElements = 0;
            return false;
        }

        trimmedShape = (int[])sliceShape.Clone();
        trimmedShape[seqAxis] = validLen;
        trimmedElements = ModelTensor.ComputeElementCount(trimmedShape);
        return true;
    }

    public async ValueTask DisposeAsync()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;

        _channel.Writer.TryComplete();
        _shutdownCts.Cancel();
        try
        {
            await _workerTask.ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            // Expected on shutdown
        }
        _shutdownCts.Dispose();
    }
}
