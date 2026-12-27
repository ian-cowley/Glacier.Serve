using System;
using System.Buffers;
using System.Collections.Generic;
using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;
using Glacier.Inference.Diagnostics;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Quant;

namespace Glacier.Serve.Inference.PagedAttention;

/// <summary>
/// VRAM-resident NVIDIA CUDA PagedAttention runner backed by <see cref="Qwen2GpuModel"/>.
/// Allocates quantized (<see cref="KvCachePrecision.Fp16"/>, <see cref="KvCachePrecision.Q8_0"/>, or
/// <see cref="KvCachePrecision.Q4_0"/>) physical Key/Value pools (<c>dKPool</c>, <c>dVPool</c>) and a reusable
/// device block-table buffer (<c>dBlockTable</c>) directly in GPU memory, eliminating
/// host-side contiguous KV duplication and executing prefill/decode via custom PTX kernels.
/// </summary>
public sealed unsafe class CudaPagedTransformerRunner : IPagedModelRunner, IHiddenStateSource, IPagedHiddenStateContext
{
    private const ulong SafetyVramHeadroomBytes = 32UL * 1024 * 1024;

    private readonly GpuContext _gpu;
    private readonly Qwen2GpuModel _gpuModel;
    private readonly ModelWeights _weights;
    private readonly int _vocabSize;
    private readonly int _maxSeqLen;
    private readonly int _maxBatchSize;
    private readonly int _blockSize;
    private readonly int _maxBlocksPerSeq;
    private readonly bool _supportsNativeBatchGemm;
    private readonly KvCachePrecision _requestedKvPrecision;
    private readonly KvCachePrecision _kvPrecision;
    private readonly long _deviceKvPoolBytes;
    private readonly long _blockByteStrideK;
    private readonly long _blockByteStrideV;
    private readonly bool _useCompactSwa;
    private readonly int _swaMaxSlots;
    private readonly Dictionary<BlockTable, int>? _swaSlotMap;
    private readonly BlockTable?[]? _swaSlotOwners;
    private int _swaNextSlot;

    private IntPtr _dKPool;
    private IntPtr _dVPool;
    private IntPtr _dBlockTable;
    private IntPtr _dSwaKPool;
    private IntPtr _dSwaVPool;
    private IntPtr _dSwaBlockTable;
    private readonly int _totalBlocks;
    private readonly BlockTable?[] _lastUploadedBlockTables;
    private readonly int[] _lastUploadedBlockCounts;
    private readonly int[] _lastUploadedBlockHashes;
    private readonly long[] _lastUploadedForkGens;
    private long _blockForkGeneration;
    private readonly object _loraFallbackLock = new();
    private PagedTransformerRunner? _cpuLoraRunner;
    private PagedBlockPool? _hostLoraPool;
    private PagedBlockPool? _attachedEnginePool;
    private bool _historyEnabled;
    private float[]? _pendingHiddenHistory;
    private IReadOnlyList<float[]?>? _pendingBatchHistories;
    private float[]? _lastGpuHidden;
    private float[]? _defaultGpuHiddenHistory;
    private int _deviceLost;
    private volatile string? _deviceLostReason;
    private bool _disposed;

    public bool IsGpuAccelerated => true;
    internal GpuContext GpuContext => _gpu;
    public string BackendName { get; }
    public int HiddenDim => _weights.EmbeddingLength;
    public int VocabSize => _vocabSize;
    public int MaxSeqLen => _maxSeqLen;
    public int MaxBatchSize => _maxBatchSize;
    public bool SupportsNativeBatchGemm => _supportsNativeBatchGemm;
    public KvCachePrecision KvPrecision => _kvPrecision;
    public PrefillAttentionPrecision PrefillPrecision => _gpuModel.PrefillPrecision;
    public long DeviceKvPoolBytes => _deviceKvPoolBytes;
    public bool SupportsPrefixCaching => !_useCompactSwa;
    public bool SupportsClaspSelfSpeculation => !_disposed && !IsDeviceLost && _weights.BlockCount >= 2;
    public bool IsFlatQuantEnabled => _gpuModel.IsFlatQuantEnabled;
    public int LayerCount => _weights.BlockCount;
    public bool UsesCompactSwaKv => _useCompactSwa;
    public bool UsesExpertSlabCache => _gpuModel.UsesExpertSlabCache;
    public ExpertSlabCacheStats GetExpertSlabCacheStats() => _gpuModel.GetExpertSlabCacheStats();
    public float ModesTopP => _gpuModel.ModesTopP;
    public int MoeSpecBudget => _gpuModel.MoeSpecBudget;
    public long PagedDecodeGraphLaunches => _gpuModel.PagedDecodeGraphLaunches;
    public bool IsDeviceLost => System.Threading.Volatile.Read(ref _deviceLost) != 0;
    public string? DeviceLostReason => _deviceLostReason;

    private void ThrowIfDeviceLost()
    {
        if (System.Threading.Volatile.Read(ref _deviceLost) != 0)
        {
            throw new GpuDeviceLostException(_deviceLostReason ?? $"CUDA device lost on '{BackendName}'.");
        }
    }

    internal void LatchDeviceLost(string reason, Exception? cause = null)
    {
        string normalized = string.IsNullOrWhiteSpace(reason)
            ? $"CUDA device lost on '{BackendName}'."
            : reason;
        _deviceLostReason ??= normalized;
        if (System.Threading.Interlocked.Exchange(ref _deviceLost, 1) == 0)
        {
            GlacierDiagnostics.LogError($"[CudaPagedTransformerRunner] Sticky GPU device-lost latch tripped: {normalized}", cause);
        }
    }

    private static bool IsFatalCudaDeviceException(Exception ex)
    {
        if (ex is GpuDeviceLostException) return true;
        if (ex is ArgumentException or ObjectDisposedException or NotSupportedException) return false;
        string msg = ex.Message ?? string.Empty;
        return msg.Contains("CUDA", StringComparison.OrdinalIgnoreCase)
            || msg.Contains("cuLaunch", StringComparison.OrdinalIgnoreCase)
            || msg.Contains("cuMemcpy", StringComparison.OrdinalIgnoreCase)
            || msg.Contains("cuStream", StringComparison.OrdinalIgnoreCase)
            || msg.Contains("cuCtx", StringComparison.OrdinalIgnoreCase)
            || msg.Contains("device", StringComparison.OrdinalIgnoreCase);
    }

    public bool SupportsHiddenStateCapture => !_disposed && !IsDeviceLost;

    bool IPagedHiddenStateContext.SupportsHiddenStateCapture(LoraAdapterWeights? lora) => !_disposed && !IsDeviceLost;

    void IPagedHiddenStateContext.BindHiddenStateHistory(float[]? history)
    {
        lock (_loraFallbackLock)
        {
            _pendingHiddenHistory = history;
            _cpuLoraRunner?.BindHiddenStateHistory(history);
        }
    }

    void IPagedHiddenStateContext.BindBatchHiddenStateHistories(IReadOnlyList<float[]?>? histories)
    {
        lock (_loraFallbackLock)
        {
            _pendingBatchHistories = histories;
            _cpuLoraRunner?.BindBatchHiddenStateHistories(histories);
        }
    }

    public ReadOnlySpan<float> GetLastHiddenState()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        lock (_loraFallbackLock)
        {
            if (_lastGpuHidden != null)
                return _lastGpuHidden;
            return _cpuLoraRunner != null ? _cpuLoraRunner.GetLastHiddenState() : ReadOnlySpan<float>.Empty;
        }
    }

    public void CopyTokenEmbedding(int tokenId, Span<float> destination)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int dim = _weights.EmbeddingLength;
        if (destination.Length < dim)
            throw new ArgumentException($"Destination span too small ({destination.Length} < {dim}).", nameof(destination));
        if (_weights.EmbdWeight == null)
            throw new InvalidOperationException("Model has no token_embd.weight pointer.");
        fixed (float* pDst = destination)
        {
            QuantKernels.ExtractEmbedding(_weights.EmbdType, _weights.EmbdWeight, tokenId, pDst, dim);
        }
    }

    public void EnablePositionHistory()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        lock (_loraFallbackLock)
        {
            _historyEnabled = true;
            _cpuLoraRunner?.EnablePositionHistory();
        }
    }

    public bool TryGetHiddenStateAt(int position, Span<float> destination)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int dim = _weights.EmbeddingLength;
        if ((uint)position >= (uint)_maxSeqLen || destination.Length < dim)
            return false;

        lock (_loraFallbackLock)
        {
            float[]? hist = _pendingHiddenHistory ?? _defaultGpuHiddenHistory;
            int offset = position * dim;
            if (_historyEnabled && hist != null && offset + dim <= hist.Length)
            {
                hist.AsSpan(offset, dim).CopyTo(destination);
                return true;
            }
            return _cpuLoraRunner != null && _cpuLoraRunner.TryGetHiddenStateAt(position, destination);
        }
    }

    private void CaptureGpuHiddenStateAt(int pos, float[]? explicitHistory = null)
    {
        float[]? target = explicitHistory ?? _pendingHiddenHistory;
        if (!_historyEnabled && target == null)
            return;

        int dim = _weights.EmbeddingLength;
        _lastGpuHidden ??= new float[dim];
        _gpuModel.CopyLastHiddenState(_lastGpuHidden);

        if (target == null && _historyEnabled)
            target = _defaultGpuHiddenHistory ??= new float[checked(_maxSeqLen * dim)];

        if (target != null && (uint)pos < (uint)_maxSeqLen)
        {
            int offset = pos * dim;
            if (offset + dim <= target.Length)
                _lastGpuHidden.AsSpan().CopyTo(target.AsSpan(offset, dim));
        }
    }

    private CudaPagedTransformerRunner(
        GpuContext gpu,
        Qwen2GpuModel gpuModel,
        ModelWeights weights,
        IntPtr dKPool,
        IntPtr dVPool,
        IntPtr dBlockTable,
        IntPtr dSwaKPool,
        IntPtr dSwaVPool,
        IntPtr dSwaBlockTable,
        int swaMaxSlots,
        int totalBlocks,
        int blockSize,
        int maxSeqLen,
        int maxBatchSize,
        int maxBlocksPerSeq,
        bool supportsNativeBatchGemm,
        KvCachePrecision requestedKvPrecision,
        KvCachePrecision kvPrecision,
        long deviceKvPoolBytes,
        long blockByteStrideK,
        long blockByteStrideV)
    {
        _gpu = gpu;
        _gpuModel = gpuModel;
        _weights = weights;
        _dKPool = dKPool;
        _dVPool = dVPool;
        _dBlockTable = dBlockTable;
        _dSwaKPool = dSwaKPool;
        _dSwaVPool = dSwaVPool;
        _dSwaBlockTable = dSwaBlockTable;
        _useCompactSwa = dSwaKPool != IntPtr.Zero && dSwaVPool != IntPtr.Zero && dSwaBlockTable != IntPtr.Zero;
        _swaMaxSlots = Math.Max(1, swaMaxSlots);
        if (_useCompactSwa && _swaMaxSlots > 1)
        {
            _swaSlotMap = new Dictionary<BlockTable, int>(_swaMaxSlots);
            _swaSlotOwners = new BlockTable?[_swaMaxSlots];
        }
        _totalBlocks = totalBlocks;
        _blockSize = blockSize;
        _maxSeqLen = maxSeqLen;
        _maxBatchSize = maxBatchSize;
        _maxBlocksPerSeq = maxBlocksPerSeq;
        _lastUploadedBlockTables = new BlockTable?[Math.Max(1, maxBatchSize)];
        _lastUploadedBlockCounts = new int[Math.Max(1, maxBatchSize)];
        _lastUploadedBlockHashes = new int[Math.Max(1, maxBatchSize)];
        _lastUploadedForkGens = new long[Math.Max(1, maxBatchSize)];
        _vocabSize = weights.VocabSize;
        _supportsNativeBatchGemm = supportsNativeBatchGemm;
        _requestedKvPrecision = requestedKvPrecision;
        _kvPrecision = kvPrecision;
        _deviceKvPoolBytes = deviceKvPoolBytes;
        _blockByteStrideK = blockByteStrideK;
        _blockByteStrideV = blockByteStrideV;
        string swaTag = _useCompactSwa ? $", SWA-{weights.SlidingWindow}" : string.Empty;
        BackendName = weights.IsMoe
            ? (gpuModel.UsesExpertSlabCache
                ? $"CUDA ({gpu.DeviceName}) [ExpertSlabCache {gpuModel.ExpertSlabCacheTotalSlabs} slabs{swaTag}]"
                : $"CUDA ({gpu.DeviceName}) [{(gpuModel.CpuMoeLayerCount > 0 ? "Tiered MoE" : "MoE")} {gpuModel.GpuMoeLayerCount}/{weights.BlockCount} GPU{swaTag}]")
            : (_useCompactSwa ? $"CUDA ({gpu.DeviceName}) [SWA-{weights.SlidingWindow}]" : $"CUDA ({gpu.DeviceName})");
    }

    /// <summary>
    /// Diagnostic reason from the most recent failed <c>TryCreate</c> attempt on this process,
    /// or <c>null</c> when the last attempt succeeded.
    /// </summary>
    public static string? LastFallbackReason { get; private set; }

    /// <summary>
    /// Attempts to initialize a VRAM-resident CUDA PagedAttention runner using <see cref="KvCachePrecision.Auto"/> (<see cref="KvCachePrecision.Fp16"/>).
    /// </summary>
    public static bool TryCreate(
        ModelWeights weights,
        int totalBlocks,
        int blockSize,
        int maxSeqLen,
        int maxBatchSize,
        [NotNullWhen(true)] out CudaPagedTransformerRunner? runner) =>
        TryCreate(weights, totalBlocks, blockSize, maxSeqLen, maxBatchSize, KvCachePrecision.Auto, out runner);

    /// <summary>
    /// Attempts to initialize a VRAM-resident CUDA PagedAttention runner for the requested <paramref name="kvPrecision"/>
    /// (<see cref="KvCachePrecision.Auto"/> -> <see cref="KvCachePrecision.Fp16"/>, <see cref="KvCachePrecision.Q8_0"/>, or <see cref="KvCachePrecision.Q4_0"/>).
    /// Returns false cleanly for unsupported precisions (<see cref="KvCachePrecision.Fp32"/>, <see cref="KvCachePrecision.Fp8"/>) or OOM so callers fall back to CPU.
    /// </summary>
    public static bool TryCreate(
        ModelWeights weights,
        int totalBlocks,
        int blockSize,
        int maxSeqLen,
        int maxBatchSize,
        KvCachePrecision kvPrecision,
        [NotNullWhen(true)] out CudaPagedTransformerRunner? runner) =>
        TryCreate(weights, totalBlocks, blockSize, maxSeqLen, maxBatchSize, kvPrecision, maxConcurrentSequences: 0, out runner);

    /// <summary>
    /// Attempts to initialize a VRAM-resident CUDA PagedAttention runner with an explicit
    /// <paramref name="maxConcurrentSequences"/> cap so compact SWA ring pools size strictly to active concurrency
    /// instead of prefill chunk width.
    /// </summary>
    public static bool TryCreate(
        ModelWeights weights,
        int totalBlocks,
        int blockSize,
        int maxSeqLen,
        int maxBatchSize,
        KvCachePrecision kvPrecision,
        int maxConcurrentSequences,
        [NotNullWhen(true)] out CudaPagedTransformerRunner? runner) =>
        TryCreate(
            weights,
            totalBlocks,
            blockSize,
            maxSeqLen,
            maxBatchSize,
            kvPrecision,
            maxConcurrentSequences,
            PrefillAttentionPrecision.Auto,
            strixe2ColdDir: null,
            out runner);

    /// <summary>
    /// Attempts to initialize a VRAM-resident CUDA PagedAttention runner with explicit
    /// <paramref name="prefillPrecision"/> (e.g. <see cref="PrefillAttentionPrecision.Sage2"/>) and optional
    /// <paramref name="strixe2ColdDir"/> for frozen <c>#304</c> <c>STRIXE2</c> cold-expert <c>HTQ2</c> VRAM slabs.
    /// </summary>
    public static bool TryCreate(
        ModelWeights weights,
        int totalBlocks,
        int blockSize,
        int maxSeqLen,
        int maxBatchSize,
        KvCachePrecision kvPrecision,
        int maxConcurrentSequences,
        PrefillAttentionPrecision prefillPrecision,
        string? strixe2ColdDir,
        [NotNullWhen(true)] out CudaPagedTransformerRunner? runner) =>
        TryCreate(
            weights,
            totalBlocks,
            blockSize,
            maxSeqLen,
            maxBatchSize,
            kvPrecision,
            maxConcurrentSequences,
            prefillPrecision,
            strixe2ColdDir,
            extraReservedVramBytes: 0UL,
            out runner);

    public static bool TryCreate(
        ModelWeights weights,
        int totalBlocks,
        int blockSize,
        int maxSeqLen,
        int maxBatchSize,
        KvCachePrecision kvPrecision,
        int maxConcurrentSequences,
        PrefillAttentionPrecision prefillPrecision,
        string? strixe2ColdDir,
        ulong extraReservedVramBytes,
        [NotNullWhen(true)] out CudaPagedTransformerRunner? runner,
        float modesTopP = 0f,
        int moeSpecBudget = 0)
    {
        runner = null;
        LastFallbackReason = null;
        if (weights == null || totalBlocks <= 0 || blockSize <= 0 || maxSeqLen <= 0)
        {
            LastFallbackReason = "Invalid runner parameters (weights/blocks/maxSeqLen).";
            return false;
        }

        KvCachePrecision resolvedPrecision = kvPrecision == KvCachePrecision.Auto ? KvCachePrecision.Fp16 : kvPrecision;
        if (resolvedPrecision is not (KvCachePrecision.Fp16 or KvCachePrecision.Q8_0 or KvCachePrecision.Q4_0 or KvCachePrecision.TurboQuant3))
        {
            LastFallbackReason = $"KV cache precision '{resolvedPrecision}' requires CPU PagedTransformerRunner (CUDA supports Fp16, Q8_0, Q4_0, TurboQuant3).";
            GlacierDiagnostics.LogInformation(
                $"[CudaPagedTransformerRunner] {LastFallbackReason}");
            return false;
        }
        if (resolvedPrecision == KvCachePrecision.TurboQuant3 && !Qwen2GpuModel.IsTurboQuant3HeadDimSupported(weights.HeadDim))
        {
            LastFallbackReason = $"KV cache precision 'TurboQuant3' requires head_dim in {{64, 128, 256, 512}} (model head_dim={weights.HeadDim}).";
            GlacierDiagnostics.LogInformation(
                $"[CudaPagedTransformerRunner] {LastFallbackReason}");
            return false;
        }

        if (!GpuContext.IsSupported)
        {
            LastFallbackReason = "No supported NVIDIA CUDA GPU detected.";
            return false;
        }

        if (!IsModelSupportedOnGpu(weights, out bool supportsNativeBatchGemm, out string? unsupportedReason))
        {
            LastFallbackReason = unsupportedReason ?? "Model features unsupported on CUDA.";
            GlacierDiagnostics.LogInformation(
                $"[CudaPagedTransformerRunner] Falling back to CPU PagedTransformerRunner: {LastFallbackReason}");
            return false;
        }

        GpuContext? gpu = null;
        Qwen2GpuModel? gpuModel = null;
        IntPtr dKPool = IntPtr.Zero;
        IntPtr dVPool = IntPtr.Zero;
        IntPtr dBlockTable = IntPtr.Zero;
        IntPtr dSwaKPool = IntPtr.Zero;
        IntPtr dSwaVPool = IntPtr.Zero;
        IntPtr dSwaBlockTable = IntPtr.Zero;

        try
        {
            gpu = new GpuContext(0);
            CuDriver.CtxSetCurrent(gpu.Handle);

            int layers = weights.BlockCount;
            int fullLayers = Qwen2GpuModel.CountFullAttentionLayers(weights);
            int swaLayers = Qwen2GpuModel.CountSwaLayers(weights);
            bool useCompactSwa = swaLayers > 0 && fullLayers > 0;
            int pooledLayers = useCompactSwa ? fullLayers : layers;

            int headsKv = weights.HeadCountKv;
            int headDim = weights.HeadDim;
            int vHeadDim = weights.ValueDim > 0 ? weights.ValueDim : headDim;
            int maxBlocksPerSeq = (maxSeqLen + blockSize - 1) / blockSize;

            int effectiveMaxBatch = Math.Max(maxBatchSize, Qwen2GpuModel.GetEffectiveBatchSize(weights));
            int swaMaxSlots = Math.Max(1, maxConcurrentSequences > 0 ? maxConcurrentSequences : maxBatchSize);
            int swaBlocksPerSeq = useCompactSwa
                ? Math.Min(Math.Max(1, maxBlocksPerSeq), Qwen2GpuModel.GetSwaRingBlocksPerSequence(weights, blockSize))
                : 0;
            int totalSwaBlocks = useCompactSwa ? checked(swaMaxSlots * swaBlocksPerSeq) : 0;
            // Only activate compact SWA pool when it strictly reduces SWA KV block footprint
            if (useCompactSwa && totalSwaBlocks >= totalBlocks)
            {
                useCompactSwa = false;
                pooledLayers = layers;
                swaMaxSlots = 0;
                swaBlocksPerSeq = 0;
                totalSwaBlocks = 0;
            }

            ulong estimatedModelBytes = EstimateModelVramBytes(weights);
            var (poolBytesK, poolBytesV) = Qwen2GpuModel.GetPagedPoolByteSizes(
                totalBlocks, pooledLayers, headsKv, headDim, vHeadDim, blockSize, resolvedPrecision);
            var (swaPoolBytesK, swaPoolBytesV) = useCompactSwa
                ? Qwen2GpuModel.GetPagedPoolByteSizes(totalSwaBlocks, swaLayers, headsKv, headDim, vHeadDim, blockSize, resolvedPrecision)
                : ((nuint)0, (nuint)0);
            nuint blockTableBytes = checked((nuint)((long)effectiveMaxBatch * Math.Max(1, maxBlocksPerSeq) * sizeof(int)));
            nuint swaBlockTableBytes = useCompactSwa
                ? checked((nuint)((long)swaMaxSlots * Math.Max(1, maxBlocksPerSeq) * sizeof(int)))
                : (nuint)0;
            ulong totalReserveHeadroom = SafetyVramHeadroomBytes + extraReservedVramBytes;
            ulong kvAndReserveBytes = (ulong)poolBytesK + (ulong)poolBytesV
                + (ulong)swaPoolBytesK + (ulong)swaPoolBytesV
                + (ulong)blockTableBytes + (ulong)swaBlockTableBytes
                + totalReserveHeadroom;
            ulong requiredBytes = estimatedModelBytes + kvAndReserveBytes;

            var (freeBytes, _) = gpu.GetMemoryInfo();
            if (freeBytes < requiredBytes && kvPrecision == KvCachePrecision.Auto && resolvedPrecision == KvCachePrecision.Fp16)
            {
                var (q8PoolK, q8PoolV) = Qwen2GpuModel.GetPagedPoolByteSizes(
                    totalBlocks, pooledLayers, headsKv, headDim, vHeadDim, blockSize, KvCachePrecision.Q8_0);
                var (q8SwaK, q8SwaV) = useCompactSwa
                    ? Qwen2GpuModel.GetPagedPoolByteSizes(totalSwaBlocks, swaLayers, headsKv, headDim, vHeadDim, blockSize, KvCachePrecision.Q8_0)
                    : ((nuint)0, (nuint)0);
                ulong q8KvAndReserve = (ulong)q8PoolK + (ulong)q8PoolV + (ulong)q8SwaK + (ulong)q8SwaV
                    + (ulong)blockTableBytes + (ulong)swaBlockTableBytes + totalReserveHeadroom;
                ulong q8RequiredBytes = estimatedModelBytes + q8KvAndReserve;
                if (freeBytes >= q8RequiredBytes)
                {
                    GlacierDiagnostics.LogInformation(
                        $"[CudaPagedTransformerRunner] Auto KV precision stepping down Fp16 -> Q8_0 to fit free VRAM ({freeBytes / (1024 * 1024)} MB free; Fp16 needed {requiredBytes / (1024 * 1024)} MB, Q8_0 needs {q8RequiredBytes / (1024 * 1024)} MB).");
                    resolvedPrecision = KvCachePrecision.Q8_0;
                    poolBytesK = q8PoolK;
                    poolBytesV = q8PoolV;
                    swaPoolBytesK = q8SwaK;
                    swaPoolBytesV = q8SwaV;
                    kvAndReserveBytes = q8KvAndReserve;
                    requiredBytes = q8RequiredBytes;
                }
            }

            if (freeBytes < requiredBytes)
            {
                LastFallbackReason =
                    $"Insufficient free VRAM ({freeBytes / (1024 * 1024)} MB free < {requiredBytes / (1024 * 1024)} MB required; model+scratch={estimatedModelBytes / (1024 * 1024)} MB, kv={((ulong)poolBytesK + (ulong)poolBytesV + (ulong)swaPoolBytesK + (ulong)swaPoolBytesV) / (1024 * 1024)} MB [{resolvedPrecision}]).";
                GlacierDiagnostics.LogWarning(
                    $"[CudaPagedTransformerRunner] {LastFallbackReason} Falling back to CPU.");
                gpu.Dispose();
                return false;
            }

            dKPool = gpu.AllocateDevice(poolBytesK);
            dVPool = gpu.AllocateDevice(poolBytesV);
            dBlockTable = gpu.AllocateDevice(blockTableBytes);

            CuDriver.Check(CuDriver.MemsetD8(dKPool, 0, poolBytesK), "MemsetD8(dKPool)");
            CuDriver.Check(CuDriver.MemsetD8(dVPool, 0, poolBytesV), "MemsetD8(dVPool)");
            CuDriver.Check(CuDriver.MemsetD8(dBlockTable, 0, blockTableBytes), "MemsetD8(dBlockTable)");

            if (useCompactSwa)
            {
                dSwaKPool = gpu.AllocateDevice(swaPoolBytesK);
                dSwaVPool = gpu.AllocateDevice(swaPoolBytesV);
                dSwaBlockTable = gpu.AllocateDevice(swaBlockTableBytes);
                CuDriver.Check(CuDriver.MemsetD8(dSwaKPool, 0, swaPoolBytesK), "MemsetD8(dSwaKPool)");
                CuDriver.Check(CuDriver.MemsetD8(dSwaVPool, 0, swaPoolBytesV), "MemsetD8(dSwaVPool)");

                int stride = Math.Max(1, maxBlocksPerSeq);
                int[] swaHostTable = new int[swaMaxSlots * stride];
                for (int slot = 0; slot < swaMaxSlots; slot++)
                {
                    int basePhys = slot * swaBlocksPerSeq;
                    int rowOff = slot * stride;
                    for (int lb = 0; lb < stride; lb++)
                    {
                        swaHostTable[rowOff + lb] = basePhys + (lb % swaBlocksPerSeq);
                    }
                }
                fixed (int* pSwaBt = swaHostTable)
                {
                    gpu.CopyToDevice(dSwaBlockTable, (IntPtr)pSwaBt, swaBlockTableBytes);
                }

                GlacierDiagnostics.LogInformation(
                    $"[CudaPagedTransformerRunner] Compact SWA-{weights.SlidingWindow} KV active: {fullLayers} full layers ({((ulong)poolBytesK + (ulong)poolBytesV) / (1024 * 1024)} MB) + {swaLayers} SWA ring layers ({((ulong)swaPoolBytesK + (ulong)swaPoolBytesV) / (1024 * 1024)} MB, {swaMaxSlots} slot(s) x {swaBlocksPerSeq} blocks).");
            }
            gpu.Synchronize();

            // Allocate KV pools BEFORE Qwen2GpuModel so UploadTieredMoeExperts sees exact remaining free VRAM
            // with KV already locked in device memory (holding back SafetyVramHeadroomBytes + any sidecar VRAM budget).
            gpuModel = new Qwen2GpuModel(
                gpu,
                weights,
                maxSeqLen: maxSeqLen,
                kvPrecision: resolvedPrecision,
                allocateContiguousKvCache: false,
                reservedVramBytes: totalReserveHeadroom);
            gpuModel.PrefillPrecision = prefillPrecision;
            gpuModel.ModesTopP = modesTopP;
            gpuModel.MoeSpecBudget = moeSpecBudget;
            if (!string.IsNullOrWhiteSpace(strixe2ColdDir))
            {
                int strixeLayers = gpuModel.AttachStrixe2ColdDirectory(strixe2ColdDir);
                if (strixeLayers > 0)
                {
                    GlacierDiagnostics.LogInformation($"[CudaPagedTransformerRunner] Attached {strixeLayers} STRIXE2 cold-expert HTQ2 layer(s) from '{strixe2ColdDir}'.");
                }
            }

            long totalPoolBytes = checked((long)poolBytesK + (long)poolBytesV + (long)swaPoolBytesK + (long)swaPoolBytesV);
            long blockStrideK = checked((long)poolBytesK / totalBlocks);
            long blockStrideV = checked((long)poolBytesV / totalBlocks);

            runner = new CudaPagedTransformerRunner(
                gpu,
                gpuModel,
                weights,
                dKPool,
                dVPool,
                dBlockTable,
                dSwaKPool,
                dSwaVPool,
                dSwaBlockTable,
                swaMaxSlots,
                totalBlocks,
                blockSize,
                maxSeqLen,
                effectiveMaxBatch,
                maxBlocksPerSeq,
                supportsNativeBatchGemm,
                kvPrecision,
                resolvedPrecision,
                totalPoolBytes,
                blockStrideK,
                blockStrideV);

            return true;
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogWarning(
                $"[CudaPagedTransformerRunner] CUDA initialization failed ({ex.Message}); falling back to CPU PagedTransformerRunner.",
                ex);

            try
            {
                if (gpu != null)
                {
                    if (dSwaBlockTable != IntPtr.Zero) gpu.FreeDevice(dSwaBlockTable);
                    if (dSwaVPool != IntPtr.Zero) gpu.FreeDevice(dSwaVPool);
                    if (dSwaKPool != IntPtr.Zero) gpu.FreeDevice(dSwaKPool);
                    if (dBlockTable != IntPtr.Zero) gpu.FreeDevice(dBlockTable);
                    if (dVPool != IntPtr.Zero) gpu.FreeDevice(dVPool);
                    if (dKPool != IntPtr.Zero) gpu.FreeDevice(dKPool);
                }
                gpuModel?.Dispose();
                gpu?.Dispose();
            }
            catch (Exception cleanupEx)
            {
                GlacierDiagnostics.LogDebug($"[CudaPagedTransformerRunner] Secondary cleanup during fallback failed: {cleanupEx.Message}");
            }

            runner = null;
            return false;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public bool ForwardToken(
        int token,
        int pos,
        BlockTable blockTable,
        PagedBlockPool pool,
        Span<float> logits,
        bool computeLogits = true) =>
        ForwardToken(token, pos, blockTable, pool, logits, computeLogits, lora: null);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public bool ForwardToken(
        int token,
        int pos,
        BlockTable blockTable,
        PagedBlockPool pool,
        Span<float> logits,
        bool computeLogits,
        LoraAdapterWeights? lora)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ThrowIfDeviceLost();
        if (pos < 0 || pos >= _maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(pos), pos, $"Token position {pos} exceeds valid sequence range [0, {_maxSeqLen - 1}].");

        ValidatePoolPrecision(pool);

        if (lora != null)
        {
            PagedBlockPool targetPool = EnsureLoraFallbackPool(pool);
            return _cpuLoraRunner!.ForwardToken(token, pos, blockTable, targetPool, logits, computeLogits, lora);
        }

        try
        {
            EnsureEnginePoolForkMirror(pool);
            CuDriver.CtxSetCurrent(_gpu.Handle);

            if (pos == blockTable.TokenCount)
            {
                if (!blockTable.AppendToken(out _, out _))
                    return false;
            }
            else if (pos > blockTable.TokenCount)
            {
                throw new ArgumentOutOfRangeException(nameof(pos), pos, $"Cannot evaluate non-contiguous position {pos} when BlockTable has {blockTable.TokenCount} tokens.");
            }

            UploadBlockTable(blockTable);
            IntPtr swaBt = GetSwaBlockTablePtr(blockTable);
            _gpuModel.ForwardPagedToken(
                token,
                pos,
                _dKPool,
                _dVPool,
                _dBlockTable,
                _blockSize,
                _kvPrecision,
                computeLogits ? logits : Span<float>.Empty,
                computeLogits && !logits.IsEmpty,
                _dSwaKPool,
                _dSwaVPool,
                swaBt);
            CaptureGpuHiddenStateAt(pos);

            return true;
        }
        catch (Exception ex) when (IsFatalCudaDeviceException(ex))
        {
            LatchDeviceLost($"CUDA execution fault in ForwardToken: {ex.Message}", ex);
            throw new GpuDeviceLostException(_deviceLostReason!, ex);
        }
    }

    public bool ForwardCaptureLayerTrajectory(
        int token,
        int pos,
        BlockTable blockTable,
        PagedBlockPool pool,
        Span<float> flatTrajectoryOut,
        Span<float> logitsOut)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ThrowIfDeviceLost();
        if (pos < 0 || pos >= _maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(pos), pos, $"Token position {pos} exceeds valid sequence range [0, {_maxSeqLen - 1}].");
        ValidatePoolPrecision(pool);

        try
        {
            EnsureEnginePoolForkMirror(pool);
            CuDriver.CtxSetCurrent(_gpu.Handle);

            if (pos == blockTable.TokenCount)
            {
                if (!blockTable.AppendToken(out _, out _))
                    return false;
            }
            else if (pos > blockTable.TokenCount)
            {
                throw new ArgumentOutOfRangeException(nameof(pos), pos, $"Cannot evaluate non-contiguous position {pos} when BlockTable has {blockTable.TokenCount} tokens.");
            }

            UploadBlockTable(blockTable);
            IntPtr swaBt = GetSwaBlockTablePtr(blockTable);
            _gpuModel.ForwardCaptureLayerTrajectoryPaged(
                token,
                pos,
                _dKPool,
                _dVPool,
                _dBlockTable,
                _blockSize,
                _kvPrecision,
                flatTrajectoryOut,
                logitsOut,
                _dSwaKPool,
                _dSwaVPool,
                swaBt);
            return true;
        }
        catch (Exception ex) when (IsFatalCudaDeviceException(ex))
        {
            LatchDeviceLost($"CUDA execution fault in ForwardCaptureLayerTrajectory: {ex.Message}", ex);
            throw new GpuDeviceLostException(_deviceLostReason!, ex);
        }
    }

    public bool ForwardLayerSkipDraft(
        int token,
        int pos,
        BlockTable blockTable,
        PagedBlockPool pool,
        ReadOnlySpan<bool> activeLayerMask,
        Span<float> logitsOut)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ThrowIfDeviceLost();
        if (pos < 0 || pos >= _maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(pos), pos, $"Token position {pos} exceeds valid sequence range [0, {_maxSeqLen - 1}].");
        ValidatePoolPrecision(pool);

        try
        {
            EnsureEnginePoolForkMirror(pool);
            CuDriver.CtxSetCurrent(_gpu.Handle);

            if (pos == blockTable.TokenCount)
            {
                if (!blockTable.AppendToken(out _, out _))
                    return false;
            }
            else if (pos > blockTable.TokenCount)
            {
                throw new ArgumentOutOfRangeException(nameof(pos), pos, $"Cannot evaluate non-contiguous position {pos} when BlockTable has {blockTable.TokenCount} tokens.");
            }

            UploadBlockTable(blockTable);
            IntPtr swaBt = GetSwaBlockTablePtr(blockTable);
            _gpuModel.ForwardLayerSkipPaged(
                token,
                pos,
                _dKPool,
                _dVPool,
                _dBlockTable,
                _blockSize,
                _kvPrecision,
                activeLayerMask,
                logitsOut,
                _dSwaKPool,
                _dSwaVPool,
                swaBt);
            return true;
        }
        catch (Exception ex) when (IsFatalCudaDeviceException(ex))
        {
            LatchDeviceLost($"CUDA execution fault in ForwardLayerSkipDraft: {ex.Message}", ex);
            throw new GpuDeviceLostException(_deviceLostReason!, ex);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public bool ForwardPrefillChunk(
        ReadOnlySpan<int> tokens,
        int startPos,
        BlockTable blockTable,
        PagedBlockPool pool,
        Span<float> logits,
        bool computeLogits = true) =>
        ForwardPrefillChunk(tokens, startPos, blockTable, pool, logits, computeLogits, lora: null);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public bool ForwardPrefillChunk(
        ReadOnlySpan<int> tokens,
        int startPos,
        BlockTable blockTable,
        PagedBlockPool pool,
        Span<float> logits,
        bool computeLogits,
        LoraAdapterWeights? lora)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ThrowIfDeviceLost();
        if (tokens.IsEmpty) return true;
        if (startPos < 0 || startPos + tokens.Length > _maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(startPos), startPos, $"Prefill chunk [{startPos}, {startPos + tokens.Length}) exceeds maxSeqLen {_maxSeqLen}.");

        ValidatePoolPrecision(pool);

        if (lora != null)
        {
            PagedBlockPool targetPool = EnsureLoraFallbackPool(pool);
            return _cpuLoraRunner!.ForwardPrefillChunk(tokens, startPos, blockTable, targetPool, logits, computeLogits, lora);
        }

        try
        {
            EnsureEnginePoolForkMirror(pool);
            CuDriver.CtxSetCurrent(_gpu.Handle);

            // Reserve physical block slots in BlockTable for the entire chunk so free-block accounting stays exact
            for (int t = 0; t < tokens.Length; t++)
            {
                int pos = startPos + t;
                if (pos == blockTable.TokenCount)
                {
                    if (!blockTable.AppendToken(out _, out _))
                        return false;
                }
                else if (pos > blockTable.TokenCount)
                {
                    throw new ArgumentOutOfRangeException(nameof(startPos), pos, $"Cannot evaluate non-contiguous position {pos} when BlockTable has {blockTable.TokenCount} tokens.");
                }
            }

            UploadBlockTable(blockTable);
            IntPtr swaBt = GetSwaBlockTablePtr(blockTable);

            if (tokens.Length == 1)
            {
                _gpuModel.ForwardPagedToken(
                    tokens[0],
                    startPos,
                    _dKPool,
                    _dVPool,
                    _dBlockTable,
                    _blockSize,
                    _kvPrecision,
                    computeLogits ? logits : Span<float>.Empty,
                    computeLogits && !logits.IsEmpty,
                    _dSwaKPool,
                    _dSwaVPool,
                    swaBt);
                CaptureGpuHiddenStateAt(startPos);
                return true;
            }

            if (_supportsNativeBatchGemm)
            {
                Span<float> hiddenOut = Span<float>.Empty;
                float[]? targetHist = _pendingHiddenHistory;
                if (targetHist == null && _historyEnabled)
                    targetHist = _defaultGpuHiddenHistory ??= new float[checked(_maxSeqLen * _weights.EmbeddingLength)];
                if (targetHist != null)
                {
                    int dim = _weights.EmbeddingLength;
                    int off = startPos * dim;
                    int needed = tokens.Length * dim;
                    if (off + needed <= targetHist.Length)
                        hiddenOut = targetHist.AsSpan(off, needed);
                }

                _gpuModel.ForwardPagedBatch(
                    tokens,
                    startPos,
                    _dKPool,
                    _dVPool,
                    _dBlockTable,
                    _blockSize,
                    _kvPrecision,
                    computeLogits ? logits : Span<float>.Empty,
                    computeLogits && !logits.IsEmpty,
                    _dSwaKPool,
                    _dSwaVPool,
                    swaBt,
                    hiddenOut);

                if (!hiddenOut.IsEmpty)
                {
                    int dim = _weights.EmbeddingLength;
                    _lastGpuHidden ??= new float[dim];
                    hiddenOut.Slice((tokens.Length - 1) * dim, dim).CopyTo(_lastGpuHidden);
                }
            }
            else
            {
                for (int t = 0; t < tokens.Length; t++)
                {
                    bool isLast = (t == tokens.Length - 1) && computeLogits && !logits.IsEmpty;
                    _gpuModel.ForwardPagedToken(
                        tokens[t],
                        startPos + t,
                        _dKPool,
                        _dVPool,
                        _dBlockTable,
                        _blockSize,
                        _kvPrecision,
                        isLast ? logits : Span<float>.Empty,
                        isLast,
                        _dSwaKPool,
                        _dSwaVPool,
                        swaBt);
                    CaptureGpuHiddenStateAt(startPos + t);
                }
            }

            return true;
        }
        catch (Exception ex) when (IsFatalCudaDeviceException(ex))
        {
            LatchDeviceLost($"CUDA execution fault in ForwardPrefillChunk: {ex.Message}", ex);
            throw new GpuDeviceLostException(_deviceLostReason!, ex);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public bool VerifyDraftChunk(
        ReadOnlySpan<int> tokens,
        int startPos,
        BlockTable blockTable,
        PagedBlockPool pool,
        Span<float> logitsOut) =>
        VerifyDraftChunk(tokens, startPos, blockTable, pool, logitsOut, lora: null);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public bool VerifyDraftChunk(
        ReadOnlySpan<int> tokens,
        int startPos,
        BlockTable blockTable,
        PagedBlockPool pool,
        Span<float> logitsOut,
        LoraAdapterWeights? lora)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ThrowIfDeviceLost();
        if (tokens.IsEmpty) return true;
        if (startPos < 0 || startPos + tokens.Length > _maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(startPos), startPos, $"Draft verify chunk [{startPos}, {startPos + tokens.Length}) exceeds maxSeqLen {_maxSeqLen}.");
        if (logitsOut.Length < tokens.Length * _vocabSize)
            throw new ArgumentException($"logitsOut too small ({logitsOut.Length} < {tokens.Length * _vocabSize}).", nameof(logitsOut));

        ValidatePoolPrecision(pool);

        if (lora != null)
        {
            PagedBlockPool targetPool = EnsureLoraFallbackPool(pool);
            return _cpuLoraRunner!.VerifyDraftChunk(tokens, startPos, blockTable, targetPool, logitsOut, lora);
        }

        try
        {
            EnsureEnginePoolForkMirror(pool);
            CuDriver.CtxSetCurrent(_gpu.Handle);

            int initialTokens = blockTable.TokenCount;
            for (int t = 0; t < tokens.Length; t++)
            {
                int pos = startPos + t;
                if (pos == blockTable.TokenCount)
                {
                    if (!blockTable.AppendToken(out _, out _))
                    {
                        blockTable.TruncateTo(initialTokens);
                        return false;
                    }
                }
                else if (pos > blockTable.TokenCount)
                {
                    blockTable.TruncateTo(initialTokens);
                    throw new ArgumentOutOfRangeException(nameof(startPos), pos, $"Cannot verify non-contiguous position {pos} when BlockTable has {blockTable.TokenCount} tokens.");
                }
            }

            UploadBlockTable(blockTable);
            IntPtr swaBt = GetSwaBlockTablePtr(blockTable);
            if (_gpuModel.MoeSpecBudget > 0 && _weights.IsMoe && tokens.Length > 1 && _supportsNativeBatchGemm)
            {
                Span<float> hiddenOut = Span<float>.Empty;
                float[]? targetHist = _pendingHiddenHistory;
                if (targetHist == null && _historyEnabled)
                    targetHist = _defaultGpuHiddenHistory ??= new float[checked(_maxSeqLen * _weights.EmbeddingLength)];
                if (targetHist != null)
                {
                    int dim = _weights.EmbeddingLength;
                    int off = startPos * dim;
                    int needed = tokens.Length * dim;
                    if (off + needed <= targetHist.Length)
                        hiddenOut = targetHist.AsSpan(off, needed);
                }

                _gpuModel.VerifyPagedBatch(
                    tokens,
                    startPos,
                    _dKPool,
                    _dVPool,
                    _dBlockTable,
                    _blockSize,
                    _kvPrecision,
                    logitsOut,
                    _dSwaKPool,
                    _dSwaVPool,
                    swaBt,
                    hiddenOut);

                if (!hiddenOut.IsEmpty)
                {
                    int dim = _weights.EmbeddingLength;
                    _lastGpuHidden ??= new float[dim];
                    hiddenOut.Slice((tokens.Length - 1) * dim, dim).CopyTo(_lastGpuHidden);
                }
            }
            else
            {
                for (int t = 0; t < tokens.Length; t++)
                {
                    _gpuModel.ForwardPagedToken(
                        tokens[t],
                        startPos + t,
                        _dKPool,
                        _dVPool,
                        _dBlockTable,
                        _blockSize,
                        _kvPrecision,
                        logitsOut.Slice(t * _vocabSize, _vocabSize),
                        computeLogits: true,
                        _dSwaKPool,
                        _dSwaVPool,
                        swaBt);
                    CaptureGpuHiddenStateAt(startPos + t);
                }
            }

            return true;
        }
        catch (Exception ex) when (IsFatalCudaDeviceException(ex))
        {
            LatchDeviceLost($"CUDA execution fault in VerifyDraftChunk: {ex.Message}", ex);
            throw new GpuDeviceLostException(_deviceLostReason!, ex);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public bool ForwardBatch(
        ReadOnlySpan<int> tokens,
        ReadOnlySpan<int> positions,
        IReadOnlyList<BlockTable> blockTables,
        PagedBlockPool pool,
        Span<float> logitsBatch,
        Span<bool> successFlags,
        bool computeLogits = true) =>
        ForwardBatch(tokens, positions, blockTables, pool, logitsBatch, successFlags, computeLogits, loras: null);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public bool ForwardBatch(
        ReadOnlySpan<int> tokens,
        ReadOnlySpan<int> positions,
        IReadOnlyList<BlockTable> blockTables,
        PagedBlockPool pool,
        Span<float> logitsBatch,
        Span<bool> successFlags,
        bool computeLogits,
        IReadOnlyList<LoraAdapterWeights?>? loras)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int batchSize = tokens.Length;
        if (batchSize == 0) return true;
        if (batchSize > _maxBatchSize)
            throw new ArgumentOutOfRangeException(nameof(tokens), $"Batch size {batchSize} exceeds maximum runner capacity {_maxBatchSize}.");
        if (loras != null && loras.Count < batchSize)
            throw new ArgumentException($"LoRA adapter list length ({loras.Count}) must be at least batch size ({batchSize}).", nameof(loras));

        ValidatePoolPrecision(pool);

        for (int b = 0; b < batchSize; b++)
        {
            if (positions[b] < 0 || positions[b] >= _maxSeqLen)
                throw new ArgumentOutOfRangeException(nameof(positions), positions[b], $"Sequence {b} position {positions[b]} exceeds valid range [0, {_maxSeqLen - 1}].");
        }

        int loraCount = 0;
        if (loras != null)
        {
            for (int b = 0; b < batchSize; b++)
            {
                if (loras[b] != null) loraCount++;
            }
        }

        if (loraCount < batchSize)
        {
            EnsureEnginePoolForkMirror(pool);
            CuDriver.CtxSetCurrent(_gpu.Handle);
            for (int b = 0; b < batchSize; b++)
            {
                if (loras != null && loras[b] != null)
                    continue;

                int pos = positions[b];
                var blockTable = blockTables[b];
                if (pos == blockTable.TokenCount)
                {
                    if (!blockTable.AppendToken(out _, out _))
                    {
                        successFlags[b] = false;
                        continue;
                    }
                }

                successFlags[b] = true;
                UploadBlockTable(blockTable, b);

                Span<float> seqLogits = (computeLogits && !logitsBatch.IsEmpty)
                    ? logitsBatch.Slice(b * _vocabSize, _vocabSize)
                    : Span<float>.Empty;

                IntPtr seqBlockTable = _dBlockTable + (b * _maxBlocksPerSeq * sizeof(int));
                IntPtr swaBt = GetSwaBlockTablePtr(blockTable);

                _gpuModel.ForwardPagedToken(
                    tokens[b],
                    pos,
                    _dKPool,
                    _dVPool,
                    seqBlockTable,
                    _blockSize,
                    _kvPrecision,
                    seqLogits,
                    computeLogits && !seqLogits.IsEmpty,
                    _dSwaKPool,
                    _dSwaVPool,
                    swaBt);
                float[]? seqHist = (_pendingBatchHistories != null && b < _pendingBatchHistories.Count)
                    ? _pendingBatchHistories[b]
                    : null;
                CaptureGpuHiddenStateAt(pos, seqHist);
            }
        }

        if (loraCount > 0)
        {
            PagedBlockPool targetPool = EnsureLoraFallbackPool(pool);
            if (loraCount == batchSize)
            {
                return _cpuLoraRunner!.ForwardBatch(tokens, positions, blockTables, targetPool, logitsBatch, successFlags, computeLogits, loras);
            }

            int[] subTokens = new int[loraCount];
            int[] subPositions = new int[loraCount];
            var subBlockTables = new BlockTable[loraCount];
            var subLoras = new LoraAdapterWeights?[loraCount];
            float[]?[]? subHistories = _pendingBatchHistories != null ? new float[]?[loraCount] : null;
            bool[] subSuccess = new bool[loraCount];
            int[] origIndices = new int[loraCount];
            int k = 0;
            for (int b = 0; b < batchSize; b++)
            {
                if (loras![b] != null)
                {
                    subTokens[k] = tokens[b];
                    subPositions[k] = positions[b];
                    subBlockTables[k] = blockTables[b];
                    subLoras[k] = loras[b];
                    if (subHistories != null && b < _pendingBatchHistories!.Count)
                        subHistories[k] = _pendingBatchHistories[b];
                    origIndices[k] = b;
                    k++;
                }
            }

            bool emitLogits = computeLogits && !logitsBatch.IsEmpty;
            float[]? rentedLogits = emitLogits ? ArrayPool<float>.Shared.Rent(loraCount * _vocabSize) : null;
            try
            {
                Span<float> subLogits = rentedLogits != null
                    ? rentedLogits.AsSpan(0, loraCount * _vocabSize)
                    : Span<float>.Empty;

                if (subHistories != null)
                    _cpuLoraRunner!.BindBatchHiddenStateHistories(subHistories);

                _cpuLoraRunner!.ForwardBatch(subTokens, subPositions, subBlockTables, targetPool, subLogits, subSuccess, computeLogits, subLoras);

                for (int i = 0; i < loraCount; i++)
                {
                    int origIdx = origIndices[i];
                    successFlags[origIdx] = subSuccess[i];
                    if (emitLogits && subSuccess[i])
                    {
                        subLogits.Slice(i * _vocabSize, _vocabSize).CopyTo(logitsBatch.Slice(origIdx * _vocabSize, _vocabSize));
                    }
                }
            }
            finally
            {
                if (subHistories != null)
                    _cpuLoraRunner!.BindBatchHiddenStateHistories(_pendingBatchHistories);
                if (rentedLogits != null)
                    ArrayPool<float>.Shared.Return(rentedLogits);
            }
        }

        return true;
    }

    private void ValidatePoolPrecision(PagedBlockPool pool)
    {
        ArgumentNullException.ThrowIfNull(pool);
        if (pool.HasHostBuffers)
        {
            if (pool.HasExplicitPrecision && pool.Precision != _kvPrecision)
            {
                throw new ArgumentException(
                    $"Host PagedBlockPool precision '{pool.Precision}' does not match CudaPagedTransformerRunner precision '{_kvPrecision}'.",
                    nameof(pool));
            }
        }
        else if (pool.Precision != KvCachePrecision.Auto && pool.Precision != _kvPrecision)
        {
            throw new ArgumentException(
                $"PagedBlockPool precision '{pool.Precision}' does not match CudaPagedTransformerRunner precision '{_kvPrecision}'.",
                nameof(pool));
        }
    }

    private void EnsureEnginePoolForkMirror(PagedBlockPool enginePool)
    {
        if (enginePool.HasHostBuffers || ReferenceEquals(_attachedEnginePool, enginePool))
            return;

        lock (_loraFallbackLock)
        {
            if (_disposed || ReferenceEquals(_attachedEnginePool, enginePool))
                return;

            _attachedEnginePool = enginePool;
            enginePool.OnBlockForked = HandleEngineBlockForked;
        }
    }

    private void HandleEngineBlockForked(int srcBlockId, int dstBlockId, int validTokens)
    {
        if (validTokens <= 0)
            return;

        lock (_loraFallbackLock)
        {
            if (_disposed)
                return;

            CuDriver.CtxSetCurrent(_gpu.Handle);
            CuDriver.Check(
                CuDriver.MemcpyDtoD(
                    _dKPool + (nint)((long)dstBlockId * _blockByteStrideK),
                    _dKPool + (nint)((long)srcBlockId * _blockByteStrideK),
                    (nuint)_blockByteStrideK),
                "MemcpyDtoD(dKPool)");
            CuDriver.Check(
                CuDriver.MemcpyDtoD(
                    _dVPool + (nint)((long)dstBlockId * _blockByteStrideV),
                    _dVPool + (nint)((long)srcBlockId * _blockByteStrideV),
                    (nuint)_blockByteStrideV),
                "MemcpyDtoD(dVPool)");

            _hostLoraPool?.CopyBlockData(srcBlockId, dstBlockId, validTokens);
            System.Threading.Interlocked.Increment(ref _blockForkGeneration);
        }
    }

    private PagedBlockPool EnsureLoraFallbackPool(PagedBlockPool enginePool)
    {
        lock (_loraFallbackLock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_cpuLoraRunner == null)
            {
                _cpuLoraRunner = new PagedTransformerRunner(_weights, _maxSeqLen, _maxBatchSize);
                if (_historyEnabled)
                    _cpuLoraRunner.EnablePositionHistory();
                if (_pendingHiddenHistory != null)
                    _cpuLoraRunner.BindHiddenStateHistory(_pendingHiddenHistory);
                if (_pendingBatchHistories != null)
                    _cpuLoraRunner.BindBatchHiddenStateHistories(_pendingBatchHistories);
            }

            if (enginePool.HasHostBuffers)
                return enginePool;

            if (!ReferenceEquals(_attachedEnginePool, enginePool))
            {
                _attachedEnginePool = enginePool;
                enginePool.OnBlockForked = HandleEngineBlockForked;
            }

            int desiredBlocks = Math.Max(_totalBlocks, enginePool.TotalBlocks);
            if (_hostLoraPool == null || _hostLoraPool.TotalBlocks < desiredBlocks)
            {
                _hostLoraPool?.Dispose();
                int vHeadDim = _weights.ValueDim > 0 ? _weights.ValueDim : _weights.HeadDim;
                KvCachePrecision hostLoraPrecision = _requestedKvPrecision == KvCachePrecision.Auto
                    ? KvCachePrecision.Auto
                    : _kvPrecision;
                _hostLoraPool = new PagedBlockPool(
                    desiredBlocks,
                    _weights.BlockCount,
                    _weights.HeadCountKv,
                    _weights.HeadDim,
                    blockSize: _blockSize,
                    vHeadDim: vHeadDim,
                    allocateHostBuffers: true,
                    kvPrecision: hostLoraPrecision);
            }
            return _hostLoraPool;
        }
    }

    private IntPtr GetSwaBlockTablePtr(BlockTable blockTable)
    {
        if (!_useCompactSwa)
            return IntPtr.Zero;
        if (_swaMaxSlots <= 1 || _swaSlotMap == null || _swaSlotOwners == null)
            return _dSwaBlockTable;

        lock (_loraFallbackLock)
        {
            if (_swaSlotMap.TryGetValue(blockTable, out int existingSlot))
                return _dSwaBlockTable + (nint)((long)existingSlot * Math.Max(1, _maxBlocksPerSeq) * sizeof(int));

            int slot = -1;
            for (int i = 0; i < _swaMaxSlots; i++)
            {
                var owner = _swaSlotOwners[i];
                if (owner == null || owner.TokenCount == 0)
                {
                    slot = i;
                    break;
                }
            }
            if (slot < 0)
            {
                slot = _swaNextSlot;
                _swaNextSlot = (_swaNextSlot + 1) % _swaMaxSlots;
            }
            var prevOwner = _swaSlotOwners[slot];
            if (prevOwner != null)
                _swaSlotMap.Remove(prevOwner);
            _swaSlotOwners[slot] = blockTable;
            _swaSlotMap[blockTable] = slot;
            return _dSwaBlockTable + (nint)((long)slot * Math.Max(1, _maxBlocksPerSeq) * sizeof(int));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void UploadBlockTable(BlockTable blockTable, int batchIndex = 0)
    {
        ReadOnlySpan<int> hostBlocks = blockTable.AsSpan();
        int len = hostBlocks.Length;
        if (len == 0) return;
        if (len > _maxBlocksPerSeq)
            throw new ArgumentOutOfRangeException(nameof(blockTable), len, $"Sequence block count {len} exceeds maxBlocksPerSeq {_maxBlocksPerSeq}.");

        long forkGen = System.Threading.Volatile.Read(ref _blockForkGeneration);
        int hash = 17;
        for (int i = 0; i < len; i++)
            hash = unchecked(hash * 31 + hostBlocks[i]);

        if ((uint)batchIndex < (uint)_lastUploadedBlockTables.Length
            && ReferenceEquals(_lastUploadedBlockTables[batchIndex], blockTable)
            && _lastUploadedBlockCounts[batchIndex] == len
            && _lastUploadedBlockHashes[batchIndex] == hash
            && _lastUploadedForkGens[batchIndex] == forkGen)
        {
            return;
        }

        IntPtr targetDevicePtr = _dBlockTable + (batchIndex * _maxBlocksPerSeq * sizeof(int));
        fixed (int* pBlocks = hostBlocks)
        {
            _gpu.CopyToDevice(targetDevicePtr, (IntPtr)pBlocks, (nuint)(len * sizeof(int)));
        }

        if ((uint)batchIndex < (uint)_lastUploadedBlockTables.Length)
        {
            _lastUploadedBlockTables[batchIndex] = blockTable;
            _lastUploadedBlockCounts[batchIndex] = len;
            _lastUploadedBlockHashes[batchIndex] = hash;
            _lastUploadedForkGens[batchIndex] = forkGen;
        }
    }

    private static bool IsModelSupportedOnGpu(ModelWeights weights, out bool supportsNativeBatchGemm, out string? reason)
    {
        supportsNativeBatchGemm = true;
        reason = null;

        if (weights.IsMla || weights.IsHybridSsm)
        {
            reason = "MLA and Hybrid SSM architectures are not supported by the Qwen2 CUDA PagedAttention kernel.";
            return false;
        }

        if (weights.ArchitectureFamily is not (
            UniversalArchitecture.Qwen or
            UniversalArchitecture.Llama or
            UniversalArchitecture.Mistral or
            UniversalArchitecture.Generic))
        {
            reason = $"Architecture '{weights.ArchitectureFamily}' uses specialized layer features requiring CPU runner.";
            return false;
        }

        if (weights.ValueDim > 0 && weights.ValueDim != weights.HeadDim)
        {
            reason = $"Asymmetric vHeadDim ({weights.ValueDim}) != headDim ({weights.HeadDim}) is not supported by Qwen2GpuModel.";
            return false;
        }

        if (weights.HeadDim <= 0 || (weights.HeadDim & 1) != 0 || weights.HeadDim > 256)
        {
            reason = $"Unsupported headDim {weights.HeadDim} for CUDA PagedAttention kernel.";
            return false;
        }

        if (weights.RopeDimensionCount != weights.HeadDim)
        {
            reason = $"Partial RoPE (ropeDim={weights.RopeDimensionCount} != headDim={weights.HeadDim}) requires CPU PagedTransformerRunner.";
            return false;
        }

        if (!IsSupportedGemvType(weights.OutType))
        {
            reason = $"LM head quantization type '{weights.OutType}' is not supported by CUDA GEMV.";
            return false;
        }

        for (int l = 0; l < weights.BlockCount; l++)
        {
            var lw = weights.Layers[l];
            if (lw.HasFusedQkv || lw.HasFusedGateUp)
            {
                reason = $"Layer {l} uses fused QKV or GateUp projections unsupported on CUDA.";
                return false;
            }

            if (!IsSupportedGemvType(lw.QType) ||
                !IsSupportedGemvType(lw.KType) ||
                !IsSupportedGemvType(lw.VType) ||
                !IsSupportedGemvType(lw.AttnOutType))
            {
                reason = $"Layer {l} uses attention quantization types unsupported by CUDA GEMV.";
                return false;
            }

            if (!IsSupportedBatchGemmType(lw.QType) ||
                !IsSupportedBatchGemmType(lw.KType) ||
                !IsSupportedBatchGemmType(lw.VType) ||
                !IsSupportedBatchGemmType(lw.AttnOutType))
            {
                supportsNativeBatchGemm = false;
            }

            if (lw.IsMoe)
            {
                if (lw.FfnGateExpsWeight == null || lw.FfnUpExpsWeight == null || lw.FfnDownExpsWeight == null || lw.FfnGateInpWeight == null)
                {
                    reason = $"Layer {l} MoE uses fused gate_up experts or missing router unsupported on CUDA.";
                    return false;
                }

                if (!IsSupportedGemvType(lw.FfnGateExpsType) ||
                    !IsSupportedGemvType(lw.FfnUpExpsType) ||
                    !IsSupportedGemvType(lw.FfnDownExpsType))
                {
                    reason = $"Layer {l} MoE uses expert quantization types unsupported by CUDA GEMV.";
                    return false;
                }

                if (!IsSupportedBatchGemmType(lw.FfnGateExpsType) ||
                    !IsSupportedBatchGemmType(lw.FfnUpExpsType) ||
                    !IsSupportedBatchGemmType(lw.FfnDownExpsType))
                {
                    supportsNativeBatchGemm = false;
                }

                if (lw.FfnGateShexpWeight != null &&
                    (!IsSupportedGemvType(lw.FfnGateShexpType) || !IsSupportedGemvType(lw.FfnUpShexpType) || !IsSupportedGemvType(lw.FfnDownShexpType)))
                {
                    reason = $"Layer {l} shared expert uses quantization types unsupported by CUDA GEMV.";
                    return false;
                }
            }
            else
            {
                if (!IsSupportedGemvType(lw.FfnGateType) ||
                    !IsSupportedGemvType(lw.FfnUpType) ||
                    !IsSupportedGemvType(lw.FfnDownType))
                {
                    reason = $"Layer {l} uses FFN quantization types unsupported by CUDA GEMV.";
                    return false;
                }

                if (!IsSupportedBatchGemmType(lw.FfnDownType))
                {
                    supportsNativeBatchGemm = false;
                }
            }
        }

        return true;
    }

    private static bool IsSupportedGemvType(GgufType type) => type is
        GgufType.Q4_K or
        GgufType.Q5_K or
        GgufType.Q3_K or
        GgufType.Q6_K or
        GgufType.Q8_0 or
        GgufType.MXFP4 or
        GgufType.F32;

    private static bool IsSupportedBatchGemmType(GgufType type) => type is
        GgufType.Q4_K or
        GgufType.Q5_K or
        GgufType.Q6_K or
        GgufType.Q8_0 or
        GgufType.MXFP4;

    internal static ulong EstimateModelVramBytes(ModelWeights weights) =>
        Qwen2GpuModel.EstimateNonExpertVramBytes(weights);

    public void Dispose()
    {
        lock (_loraFallbackLock)
        {
            if (_disposed)
            {
                GC.SuppressFinalize(this);
                return;
            }

            _disposed = true;
            if (_attachedEnginePool != null)
            {
                _attachedEnginePool.OnBlockForked = null;
                _attachedEnginePool = null;
            }
            _cpuLoraRunner?.Dispose();
            _cpuLoraRunner = null;
            _hostLoraPool?.Dispose();
            _hostLoraPool = null;
        }

        try
        {
            CuDriver.CtxSetCurrent(_gpu.Handle);
            if (_dSwaBlockTable != IntPtr.Zero)
            {
                _gpu.FreeDevice(_dSwaBlockTable);
                _dSwaBlockTable = IntPtr.Zero;
            }
            if (_dSwaVPool != IntPtr.Zero)
            {
                _gpu.FreeDevice(_dSwaVPool);
                _dSwaVPool = IntPtr.Zero;
            }
            if (_dSwaKPool != IntPtr.Zero)
            {
                _gpu.FreeDevice(_dSwaKPool);
                _dSwaKPool = IntPtr.Zero;
            }
            if (_dBlockTable != IntPtr.Zero)
            {
                _gpu.FreeDevice(_dBlockTable);
                _dBlockTable = IntPtr.Zero;
            }
            if (_dVPool != IntPtr.Zero)
            {
                _gpu.FreeDevice(_dVPool);
                _dVPool = IntPtr.Zero;
            }
            if (_dKPool != IntPtr.Zero)
            {
                _gpu.FreeDevice(_dKPool);
                _dKPool = IntPtr.Zero;
            }
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogDebug($"[CudaPagedTransformerRunner] CUDA context teardown skipped: {ex.Message}");
        }

        _gpuModel.Dispose();
        _gpu.Dispose();
        GC.SuppressFinalize(this);
    }
}
