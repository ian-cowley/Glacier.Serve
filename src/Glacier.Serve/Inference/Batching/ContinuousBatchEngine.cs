using System;
using System.Buffers;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.IO.Hashing;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Threading.Channels;
using System.Threading.Tasks;
using Glacier.Inference.Engine;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Grammar;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Inference.Sampling;
using Glacier.Inference.Tokenizer;
using Glacier.Serve.Daemons;
using Glacier.Serve.Diagnostics;
using Glacier.Serve.Inference.PagedAttention;
using Glacier.Serve.Inference.Validation;
using Glacier.Tune.Sleep;

namespace Glacier.Serve.Inference.Batching;

public sealed class InferenceOverloadedException : InvalidOperationException
{
    public int StatusCode { get; }
    public int RetryAfterSeconds { get; }

    public InferenceOverloadedException(string message, int statusCode = 429, int retryAfterSeconds = 1)
        : base(message)
    {
        StatusCode = statusCode;
        RetryAfterSeconds = retryAfterSeconds;
    }
}

/// <summary>
/// Continuous Iteration-Level Batching Engine with PagedAttention.
/// Dynamically admits pending requests, interleaves non-blocking chunked batched prefill
/// with multi-sequence decode ticks, and immediately recycles KV pages on completion or client abort.
/// </summary>
public sealed class ContinuousBatchEngine : IDisposable
{
    public const int DefaultPrefillChunkSize = 128;

    private readonly GgufFile _gguf;
    private readonly ModelWeights _weights;
    private readonly BpeTokenizer _tokenizer;
    private readonly PagedBlockPool _pool;
    private readonly IPagedModelRunner _runner;
    private readonly Sampler _sampler;
    private readonly int _maxBatchSize;
    private readonly int _maxSeqLen;
    private readonly int _prefillChunkSize;
    private readonly int _maxWaitingQueueSize;
    private readonly int _maxHiddenHistoryPoolSize;
    private readonly int _defaultReasoningLoopMinPeriod;
    private readonly int _defaultMaxReasoningTokens;
    private readonly bool _enableSpeculativeDecoding;
    private readonly int _maxDraftTokens;
    private readonly int _speculativeBatchThreshold;
    private readonly string? _mtpSidecarPath;
    private readonly bool _mtpConfigured;
    private readonly string? _eagle3SidecarPath;
    private readonly bool _eagle3Configured;
    private readonly bool _enableClasp;
    private readonly double _claspKeepLayerRatio;
    private readonly KvTierMode _kvTierMode;
    private readonly float _modesTopP;
    private readonly int _moeSpecBudget;
    private readonly int _mtpShortlistRows;
    private readonly DraftVocabularySubset? _mtpShortlistSubset;
    private readonly RamTieredQsaKvPool? _questKvPool;
    private readonly PromptLookupDraftProvider _promptLookupProvider;
    private readonly CostGatedDraftPolicy _draftPolicy;
    private readonly ConcurrentStack<MtpDraftProvider> _mtpPool = new();
    private readonly ConcurrentStack<Eagle3DraftProvider> _eagle3Pool = new();
    private readonly ConcurrentStack<float[]> _hiddenHistoryPool = new();

    private sealed record LoadedLoraEntry(LoraAdapterWeights Weights, ulong InstanceId, string SourcePath);
    private volatile LoraAdapterBank _loraBank = new(LoraAdapterBank.DefaultCapacity);
    private readonly ConcurrentDictionary<string, string> _loraSourcePaths = new(StringComparer.Ordinal);
    private long _loraInstanceEpoch;

    private readonly Channel<SequenceState> _waitingQueue;

    private readonly List<SequenceState> _prefillingBatch = new(64);
    private readonly List<SequenceState> _activeBatch = new(64);
    private readonly CancellationTokenSource _cts = new();
    private readonly Task _loopTask;
    private readonly Stopwatch _uptime = Stopwatch.StartNew();

    private int _waitingCount;
    private int _activeSequenceCount;
    private long _totalTokensGenerated;
    private long _totalRequestsServed;
    private long _speculativeSteps;
    private long _speculativeDraftTokensProposed;
    private long _speculativeDraftTokensAccepted;
    private long _speculativePromptLookupRounds;
    private long _speculativeMtpRounds;
    private long _speculativeClaspRounds;
    private long _speculativeEagle3Rounds;
    private long _claspSolveCount;
    private long _speculativeSerialFallbackRounds;
    private double _lastIterationMs;
    private volatile Exception? _faultException;
    private AutonomousSleepDaemon? _sleepDaemon;
    private SleepMemoryService? _sleepMemory;
    private ISleepExpansionRouter? _expansionRouter;
    private float _expansionResidualScale = 1.0f;
    private int _sleepVectorDimension = 64;
    private int _disposed;

    public AutonomousSleepDaemon? SleepDaemon => _sleepDaemon;
    public SleepMemoryService? SleepMemory => _sleepMemory;
    public ISleepExpansionRouter? ExpansionRouter => _expansionRouter;
    public int SleepVectorDimension => _sleepVectorDimension;

    public void AttachSleepMemory(
        SleepMemoryService sleepMemory,
        bool attachDaemonAndExpansion = true,
        float expansionResidualScale = 1.0f)
    {
        ArgumentNullException.ThrowIfNull(sleepMemory);
        _sleepMemory = sleepMemory;
        if (attachDaemonAndExpansion)
        {
            AttachSleepDaemon(sleepMemory.Daemon, vectorDimension: 64, sleepMemory.ExpansionBank, expansionResidualScale);
        }
    }

    public void AttachSleepDaemon(
        AutonomousSleepDaemon daemon,
        int vectorDimension = 64,
        ISleepExpansionRouter? expansionRouter = null,
        float expansionResidualScale = 1.0f)
    {
        ArgumentNullException.ThrowIfNull(daemon);
        if (vectorDimension <= 0) throw new ArgumentOutOfRangeException(nameof(vectorDimension));
        _sleepDaemon = daemon;
        _sleepVectorDimension = vectorDimension;
        if (expansionRouter != null)
        {
            _expansionRouter = expansionRouter;
            _expansionResidualScale = expansionResidualScale;
        }
    }

    public void AttachSleepExpansionRouter(ISleepExpansionRouter router, float residualScale = 1.0f)
    {
        ArgumentNullException.ThrowIfNull(router);
        _expansionRouter = router;
        _expansionResidualScale = residualScale;
    }

    public string ModelArchitecture => _gguf.Architecture;
    public int Layers => _weights.BlockCount;
    public int VocabSize => _weights.VocabSize;
    public int MaxBatchSize => _maxBatchSize;
    public int MaxSeqLen => _maxSeqLen;
    public int PrefillChunkSize => _prefillChunkSize;
    public int MaxWaitingQueueSize => _maxWaitingQueueSize;
    public bool IsGpuAccelerated => _runner.IsGpuAccelerated;
    public string ActiveBackend => _runner.BackendName;
    public ExpertSlabCacheStats? ExpertSlabCacheStats =>
        _runner is CudaPagedTransformerRunner cuda && cuda.UsesExpertSlabCache
            ? cuda.GetExpertSlabCacheStats()
            : null;
    public KvCachePrecision KvPrecision => _pool.Precision;
    public PrefillAttentionPrecision PrefillPrecision => _runner.PrefillPrecision;
    public KvTierMode KvTierMode => _kvTierMode;
    public QuestKvStats? QuestKvStats => _questKvPool?.GetQuestStats();
    public bool IsClaspEnabled => _enableClasp && _runner.SupportsClaspSelfSpeculation;
    public bool IsEagle3Enabled => _eagle3Configured;
    public float ModesTopP => _runner is CudaPagedTransformerRunner cuda ? cuda.ModesTopP : _modesTopP;
    public int MoeSpecBudget => _runner is CudaPagedTransformerRunner cuda ? cuda.MoeSpecBudget : _moeSpecBudget;
    public int MtpShortlistRows => _mtpShortlistRows;
    public long PagedDecodeGraphLaunches => _runner is CudaPagedTransformerRunner cuda ? cuda.PagedDecodeGraphLaunches : 0L;
    public int ActiveBatchSize => Volatile.Read(ref _activeSequenceCount);
    public int WaitingQueueLength => Volatile.Read(ref _waitingCount);
    public PagedBlockPool BlockPool => _pool;
    internal int HiddenHistoryPoolCount => _hiddenHistoryPool.Count;
    public BpeTokenizer Tokenizer => _tokenizer;
    public long TotalTokensGenerated => Interlocked.Read(ref _totalTokensGenerated);
    public long TotalRequestsServed => Interlocked.Read(ref _totalRequestsServed);
    public bool IsSpeculativeDecodingActive => _enableSpeculativeDecoding && _maxDraftTokens > 0 && ActiveBatchSize <= _speculativeBatchThreshold;
    public long SpeculativeSteps => Interlocked.Read(ref _speculativeSteps);
    public long SpeculativeDraftTokensProposed => Interlocked.Read(ref _speculativeDraftTokensProposed);
    public long SpeculativeDraftTokensAccepted => Interlocked.Read(ref _speculativeDraftTokensAccepted);
    public long SpeculativePromptLookupRounds => Interlocked.Read(ref _speculativePromptLookupRounds);
    public long SpeculativeMtpRounds => Interlocked.Read(ref _speculativeMtpRounds);
    public long SpeculativeClaspRounds => Interlocked.Read(ref _speculativeClaspRounds);
    public long SpeculativeEagle3Rounds => Interlocked.Read(ref _speculativeEagle3Rounds);
    public long ClaspSolveCount => Interlocked.Read(ref _claspSolveCount);
    public long SpeculativeSerialFallbackRounds => Interlocked.Read(ref _speculativeSerialFallbackRounds);
    public CostGatedDraftPolicy DraftPolicy => _draftPolicy;
    public double LastIterationMs => Volatile.Read(ref _lastIterationMs);
    public double ThroughputTokensPerSec => TotalTokensGenerated / Math.Max(0.001, _uptime.Elapsed.TotalSeconds);

    public ContinuousBatchEngine(
        string modelPath,
        int totalKvBlocks = 1024,
        int maxBatchSize = 32,
        int maxSeqLen = 4096,
        int? seed = null,
        int defaultReasoningLoopMinPeriod = 1,
        bool useGpu = true,
        int prefillChunkSize = DefaultPrefillChunkSize,
        int defaultMaxReasoningTokens = 0,
        KvCachePrecision kvCachePrecision = KvCachePrecision.Auto,
        bool enableSpeculativeDecoding = true,
        int maxDraftTokens = 4,
        int speculativeBatchThreshold = 4,
        string? mtpSidecarPath = null)
        : this(
            modelPath,
            totalKvBlocks,
            maxBatchSize,
            maxSeqLen,
            seed,
            defaultReasoningLoopMinPeriod,
            useGpu,
            prefillChunkSize,
            defaultMaxReasoningTokens,
            kvCachePrecision,
            enableSpeculativeDecoding,
            maxDraftTokens,
            speculativeBatchThreshold,
            mtpSidecarPath,
            maxWaitingQueueSize: 0)
    {
    }

    public ContinuousBatchEngine(
        string modelPath,
        int totalKvBlocks,
        int maxBatchSize,
        int maxSeqLen,
        int? seed,
        int defaultReasoningLoopMinPeriod,
        bool useGpu,
        int prefillChunkSize,
        int defaultMaxReasoningTokens,
        KvCachePrecision kvCachePrecision,
        bool enableSpeculativeDecoding,
        int maxDraftTokens,
        int speculativeBatchThreshold,
        string? mtpSidecarPath,
        int maxWaitingQueueSize)
        : this(
            modelPath,
            totalKvBlocks,
            maxBatchSize,
            maxSeqLen,
            seed,
            defaultReasoningLoopMinPeriod,
            useGpu,
            prefillChunkSize,
            defaultMaxReasoningTokens,
            kvCachePrecision,
            enableSpeculativeDecoding,
            maxDraftTokens,
            speculativeBatchThreshold,
            mtpSidecarPath,
            maxWaitingQueueSize,
            runnerOverride: null,
            enableClasp: false,
            claspKeepLayerRatio: 0.5,
            prefillPrecision: PrefillAttentionPrecision.Auto,
            kvTierMode: KvTierMode.VramOnly,
            eagle3SidecarPath: null,
            strixe2ColdDir: null)
    {
    }

    public ContinuousBatchEngine(
        string modelPath,
        int totalKvBlocks,
        int maxBatchSize,
        int maxSeqLen,
        int? seed,
        int defaultReasoningLoopMinPeriod,
        bool useGpu,
        int prefillChunkSize,
        int defaultMaxReasoningTokens,
        KvCachePrecision kvCachePrecision,
        bool enableSpeculativeDecoding,
        int maxDraftTokens,
        int speculativeBatchThreshold,
        string? mtpSidecarPath,
        int maxWaitingQueueSize,
        bool enableClasp,
        double claspKeepLayerRatio = 0.5,
        PrefillAttentionPrecision prefillPrecision = PrefillAttentionPrecision.Auto,
        KvTierMode kvTierMode = KvTierMode.VramOnly,
        string? eagle3SidecarPath = null,
        string? strixe2ColdDir = null,
        float modesTopP = 0f,
        int moeSpecBudget = 0,
        int mtpShortlistRows = 0)
        : this(
            modelPath,
            totalKvBlocks,
            maxBatchSize,
            maxSeqLen,
            seed,
            defaultReasoningLoopMinPeriod,
            useGpu,
            prefillChunkSize,
            defaultMaxReasoningTokens,
            kvCachePrecision,
            enableSpeculativeDecoding,
            maxDraftTokens,
            speculativeBatchThreshold,
            mtpSidecarPath,
            maxWaitingQueueSize,
            runnerOverride: null,
            enableClasp: enableClasp,
            claspKeepLayerRatio: claspKeepLayerRatio,
            prefillPrecision: prefillPrecision,
            kvTierMode: kvTierMode,
            eagle3SidecarPath: eagle3SidecarPath,
            strixe2ColdDir: strixe2ColdDir,
            modesTopP: modesTopP,
            moeSpecBudget: moeSpecBudget,
            mtpShortlistRows: mtpShortlistRows)
    {
    }

    internal ContinuousBatchEngine(
        string modelPath,
        int totalKvBlocks,
        int maxBatchSize,
        int maxSeqLen,
        int? seed,
        int defaultReasoningLoopMinPeriod,
        bool useGpu,
        int prefillChunkSize,
        int defaultMaxReasoningTokens,
        KvCachePrecision kvCachePrecision,
        bool enableSpeculativeDecoding,
        int maxDraftTokens,
        int speculativeBatchThreshold,
        string? mtpSidecarPath,
        int maxWaitingQueueSize,
        IPagedModelRunner? runnerOverride,
        bool enableClasp = false,
        double claspKeepLayerRatio = 0.5,
        PrefillAttentionPrecision prefillPrecision = PrefillAttentionPrecision.Auto,
        KvTierMode kvTierMode = KvTierMode.VramOnly,
        string? eagle3SidecarPath = null,
        string? strixe2ColdDir = null,
        float modesTopP = 0f,
        int moeSpecBudget = 0,
        int mtpShortlistRows = 0)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelPath);
        ArgumentOutOfRangeException.ThrowIfLessThan(totalKvBlocks, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(maxBatchSize, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(maxSeqLen, 2);
        ArgumentOutOfRangeException.ThrowIfLessThan(prefillChunkSize, 1);
        ArgumentOutOfRangeException.ThrowIfNegative(maxDraftTokens);
        ArgumentOutOfRangeException.ThrowIfLessThan(speculativeBatchThreshold, 1);
        ArgumentOutOfRangeException.ThrowIfNegative(maxWaitingQueueSize);

        _gguf = GgufFile.Open(modelPath);
        try
        {
            _weights = new ModelWeights(_gguf);
            _tokenizer = new BpeTokenizer(_gguf);
            _sampler = new Sampler(seed);
            _maxBatchSize = maxBatchSize;
            _maxSeqLen = maxSeqLen;
            _prefillChunkSize = prefillChunkSize;
            _maxWaitingQueueSize = maxWaitingQueueSize > 0 ? maxWaitingQueueSize : Math.Max(64, maxBatchSize * 8);
            _maxHiddenHistoryPoolSize = Math.Max(4, maxBatchSize * 2);
            _waitingQueue = Channel.CreateBounded<SequenceState>(new BoundedChannelOptions(_maxWaitingQueueSize)
            {
                SingleReader = true,
                SingleWriter = false,
                FullMode = BoundedChannelFullMode.Wait
            });
            _defaultReasoningLoopMinPeriod = defaultReasoningLoopMinPeriod;
            _defaultMaxReasoningTokens = defaultMaxReasoningTokens;
            _enableSpeculativeDecoding = enableSpeculativeDecoding || enableClasp;
            _maxDraftTokens = maxDraftTokens;
            _speculativeBatchThreshold = speculativeBatchThreshold;
            _mtpSidecarPath = string.IsNullOrWhiteSpace(mtpSidecarPath) ? null : mtpSidecarPath;
            _eagle3SidecarPath = string.IsNullOrWhiteSpace(eagle3SidecarPath) ? null : eagle3SidecarPath;
            _enableClasp = enableClasp;
            _claspKeepLayerRatio = Math.Clamp(claspKeepLayerRatio, 0.1, 1.0);
            _kvTierMode = kvTierMode;
            _modesTopP = (float.IsFinite(modesTopP) && modesTopP > 0f && modesTopP < 1f) ? modesTopP : 0f;
            _moeSpecBudget = moeSpecBudget > 0 ? moeSpecBudget : 0;
            _mtpShortlistRows = mtpShortlistRows > 0 ? mtpShortlistRows : 0;
            if (_mtpShortlistRows > 0)
            {
                _mtpShortlistSubset = DraftVocabularySubset.CreateForShortlist(_weights.VocabSize, _mtpShortlistRows, _tokenizer);
            }
            _promptLookupProvider = new PromptLookupDraftProvider(minMatchLength: 2, maxMatchLength: 4);
            _draftPolicy = new CostGatedDraftPolicy();

            if (_mtpSidecarPath != null && !File.Exists(_mtpSidecarPath))
            {
                throw new FileNotFoundException($"MTP sidecar GGUF not found: '{_mtpSidecarPath}'.", _mtpSidecarPath);
            }
            if (_eagle3SidecarPath != null && !File.Exists(_eagle3SidecarPath))
            {
                throw new FileNotFoundException($"EAGLE-3 sidecar GGUF not found: '{_eagle3SidecarPath}'.", _eagle3SidecarPath);
            }

            ulong eagle3ReservedVramBytes = 0UL;
            if (_eagle3SidecarPath != null)
            {
                long sidecarFileBytes = new FileInfo(_eagle3SidecarPath).Length;
                // Reserve sidecar tensor footprint + 64 MiB scratch BEFORE sizing CudaExpertSlabCache so
                // uploading CudaEagle3DraftHead never erodes Windows WDDM 512 MiB slab headroom.
                eagle3ReservedVramBytes = (ulong)Math.Max(0L, sidecarFileBytes) + 64UL * 1024 * 1024;
            }

            int runnerBatchCapacity = Math.Max(_maxBatchSize, _prefillChunkSize);
            if (runnerOverride != null)
            {
                _runner = runnerOverride;
                _pool = new PagedBlockPool(
                    totalKvBlocks,
                    _weights.BlockCount,
                    _weights.HeadCountKv,
                    _weights.HeadDim,
                    blockSize: PagedBlockPool.DefaultBlockSize,
                    vHeadDim: _weights.ValueDim,
                    allocateHostBuffers: false,
                    kvPrecision: runnerOverride.KvPrecision);
            }
            else if (useGpu && CudaPagedTransformerRunner.TryCreate(
                _weights,
                totalKvBlocks,
                PagedBlockPool.DefaultBlockSize,
                _maxSeqLen,
                runnerBatchCapacity,
                kvCachePrecision,
                maxConcurrentSequences: _maxBatchSize,
                prefillPrecision: prefillPrecision,
                strixe2ColdDir: strixe2ColdDir,
                extraReservedVramBytes: eagle3ReservedVramBytes,
                out var cudaRunner,
                modesTopP: _modesTopP,
                moeSpecBudget: _moeSpecBudget))
            {
                _runner = cudaRunner;
                _pool = new PagedBlockPool(
                    totalKvBlocks,
                    _weights.BlockCount,
                    _weights.HeadCountKv,
                    _weights.HeadDim,
                    blockSize: PagedBlockPool.DefaultBlockSize,
                    vHeadDim: _weights.ValueDim,
                    allocateHostBuffers: false,
                    kvPrecision: cudaRunner.KvPrecision);
            }
            else
            {
                _runner = new PagedTransformerRunner(_weights, _maxSeqLen, runnerBatchCapacity);
                _pool = new PagedBlockPool(
                    totalKvBlocks,
                    _weights.BlockCount,
                    _weights.HeadCountKv,
                    _weights.HeadDim,
                    blockSize: PagedBlockPool.DefaultBlockSize,
                    vHeadDim: _weights.ValueDim,
                    allocateHostBuffers: true,
                    kvPrecision: kvCachePrecision);
            }

            bool hasMtpSource = _weights.EmbeddedMtpBlockIndex >= 0 || _mtpSidecarPath != null;
            if (_enableSpeculativeDecoding && _maxDraftTokens > 0 && hasMtpSource && _runner is IHiddenStateSource trunkSource)
            {
                trunkSource.EnablePositionHistory();
                if (_runner is PagedTransformerRunner)
                {
                    MtpDraftProvider? initialMtp = CreateMtpProvider(trunkSource);
                    if (initialMtp != null)
                    {
                        _mtpPool.Push(initialMtp);
                        _mtpConfigured = true;
                    }
                }
                else
                {
                    _mtpConfigured = true;
                }
            }

            if (_kvTierMode == KvTierMode.RamQuest)
            {
                _questKvPool = RamTieredQsaKvPool.TryCreateForModel(
                    _weights.BlockCount,
                    _weights.HeadCountKv,
                    _weights.HeadDim,
                    _maxSeqLen,
                    residentVramTokens: Math.Min(_maxSeqLen, 4096),
                    precision: _pool.Precision);
            }

            if (_enableSpeculativeDecoding && _maxDraftTokens > 0 && _eagle3SidecarPath != null && _runner is IHiddenStateSource eagleTrunk)
            {
                eagleTrunk.EnablePositionHistory();
                var sharedGpu = (_runner as CudaPagedTransformerRunner)?.GpuContext;
                var initialEagle = Eagle3DraftProvider.LoadFromSidecar(
                    eagleTrunk,
                    _weights,
                    _eagle3SidecarPath,
                    preferGpu: sharedGpu != null || _runner.IsGpuAccelerated,
                    gpu: sharedGpu);
                _eagle3Pool.Push(initialEagle);
                _eagle3Configured = true;
            }

            _loopTask = Task.Run(RunIterationLoopAsync);
        }
        catch
        {
            while (_mtpPool.TryPop(out var mtp))
                mtp.Dispose();
            while (_eagle3Pool.TryPop(out var e3))
                e3.Dispose();
            _questKvPool?.Dispose();
            _promptLookupProvider?.Dispose();
            _runner?.Dispose();
            _pool?.Dispose();
            _cts.Dispose();
            _gguf.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Configures the bounded LRU <see cref="LoraAdapterBank"/> capacity, base model SHA-256 binding,
    /// and optional total byte budget. Re-binding to a new base model SHA clears incompatible entries.
    /// </summary>
    public void ConfigureLoraAdapterBank(int capacity, string baseModelSha256 = "", long maxTotalBytes = 0)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        _loraBank = new LoraAdapterBank(capacity, baseModelSha256, maxTotalBytes);
        _loraSourcePaths.Clear();
    }

    /// <summary>
    /// Returns telemetry for the bounded LRU <see cref="LoraAdapterBank"/> (swap latency, hits, evictions, stale invalidations).
    /// </summary>
    public LoraAdapterBankStats GetLoraAdapterBankStats() => _loraBank.GetStats();

    /// <summary>
    /// Hot-loads or atomically replaces a <c>0x41524F4C</c> LoRA adapter without reloading the base model.
    /// </summary>
    public void LoadLoraAdapter(string name, string path)
        => LoadLoraAdapter(name, path, baseModelSha256: "", repoCommitSha: "");

    /// <summary>
    /// Hot-loads or atomically replaces a <c>0x41524F4C</c> LoRA adapter bound strictly to
    /// <c>(baseModelSha256, repoCommitSha)</c> inside the bounded LRU <see cref="LoraAdapterBank"/>.
    /// </summary>
    public void LoadLoraAdapter(string name, string path, string baseModelSha256, string repoCommitSha)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        string trimmedName = name.Trim();
        if (trimmedName.Contains(':', StringComparison.Ordinal))
            throw new ArgumentException("LoRA adapter name cannot contain ':'.", nameof(name));

        string resolvedPath = Directory.Exists(path)
            ? Path.Combine(path, "adapter_model.bin")
            : path;

        var weights = LoraAdapterWeights.Load(resolvedPath);
        ValidateLoraDimensions(weights);

        _ = Interlocked.Increment(ref _loraInstanceEpoch);
        _loraBank.Register(trimmedName, weights, baseModelSha256, repoCommitSha, "disk", out _);
        _loraSourcePaths[trimmedName] = resolvedPath;
    }

    /// <summary>
    /// Invalidates a cached adapter if its bound <c>repo_commit_sha</c> differs from <paramref name="currentRepoCommitSha"/>.
    /// </summary>
    public bool InvalidateStaleLoraAdapter(string name, string currentRepoCommitSha)
    {
        bool removed = _loraBank.InvalidateIfCommitChanged(name, currentRepoCommitSha);
        if (removed) _loraSourcePaths.TryRemove(name.Trim(), out _);
        return removed;
    }

    /// <summary>
    /// Unloads a previously registered LoRA adapter. Any in-flight sequences keep their captured adapter weights until completion.
    /// </summary>
    public bool UnloadLoraAdapter(string name)
    {
        if (string.IsNullOrWhiteSpace(name))
            return false;

        string trimmed = name.Trim();
        _loraSourcePaths.TryRemove(trimmed, out _);
        return _loraBank.Evict(trimmed);
    }

    /// <summary>
    /// Returns a deterministic snapshot of currently loaded LoRA adapter names.
    /// </summary>
    public IReadOnlyList<string> GetLoadedLoraAdapters()
    {
        return _loraBank.GetLoadedAdapterIds();
    }

    private void ValidateLoraDimensions(LoraAdapterWeights weights)
    {
        if (weights.LayerCount > _weights.BlockCount)
        {
            throw new InvalidDataException(
                $"LoRA adapter layer count ({weights.LayerCount}) exceeds model layer count ({_weights.BlockCount}).");
        }

        int dim = _weights.EmbeddingLength;
        int ffnDim = _weights.FeedForwardLength;
        int qDim = _weights.HeadCount * _weights.HeadDim;
        int kvDim = _weights.HeadCountKv * _weights.HeadDim;
        int vHeadDim = _weights.ValueDim > 0 ? _weights.ValueDim : _weights.HeadDim;
        int vDim = _weights.HeadCountKv * vHeadDim;
        int outDim = _weights.HeadCount * vHeadDim;

        int layersToCheck = Math.Min(weights.LayerCount, _weights.BlockCount);
        for (int l = 0; l < layersToCheck; l++)
        {
            var lp = weights.GetProjections(l);
            ValidateLoraSlot(lp.Q, l, LoraProjection.Q, dim, qDim);
            ValidateLoraSlot(lp.K, l, LoraProjection.K, dim, kvDim);
            ValidateLoraSlot(lp.V, l, LoraProjection.V, dim, vDim);
            ValidateLoraSlot(lp.AttnOut, l, LoraProjection.AttnOut, outDim, dim);
            ValidateLoraSlot(lp.Gate, l, LoraProjection.Gate, dim, ffnDim);
            ValidateLoraSlot(lp.Up, l, LoraProjection.Up, dim, ffnDim);
            ValidateLoraSlot(lp.Down, l, LoraProjection.Down, ffnDim, dim);
        }
    }

    private static void ValidateLoraSlot(
        (float[]? A, float[]? B, int inDim, int outDim) slot,
        int layer,
        LoraProjection proj,
        int expectedIn,
        int expectedOut)
    {
        if (slot.A == null && slot.B == null)
            return;

        if ((slot.inDim > 0 && slot.inDim != expectedIn) ||
            (slot.outDim > 0 && slot.outDim != expectedOut))
        {
            throw new InvalidDataException(
                $"LoRA projection {proj} at layer {layer} dimension mismatch: expected [{expectedIn}, {expectedOut}], got [{slot.inDim}, {slot.outDim}].");
        }
    }

    private (string? Name, LoadedLoraEntry? Entry) ResolveLoraAdapter(InferenceRequest request, string? defaultModelName)
    {
        string? explicitLora = null;
        if (request.Lora != null)
        {
            if (string.IsNullOrWhiteSpace(request.Lora))
                throw new ArgumentException("LoRA adapter name cannot be empty or whitespace.", nameof(request));
            explicitLora = request.Lora.Trim();
        }

        string? explicitAdapterId = null;
        if (request.AdapterId != null)
        {
            if (string.IsNullOrWhiteSpace(request.AdapterId) || request.AdapterId.Contains(':', StringComparison.Ordinal))
                throw new ArgumentException("Field 'adapter_id' must be non-empty and cannot contain ':'.", nameof(request));
            explicitAdapterId = request.AdapterId.Trim();
        }

        string? modelLora = null;
        string rawModel = request.Model?.Trim() ?? string.Empty;
        if (!string.IsNullOrEmpty(rawModel))
        {
            bool isExactDefaultModel = defaultModelName != null &&
                string.Equals(rawModel, defaultModelName, StringComparison.OrdinalIgnoreCase);

            if (!isExactDefaultModel)
            {
                int colonIdx = rawModel.LastIndexOf(':');
                if (colonIdx >= 0)
                {
                    string basePart = rawModel[..colonIdx].Trim();
                    string adapterPart = rawModel[(colonIdx + 1)..].Trim();
                    if (string.IsNullOrEmpty(basePart) || string.IsNullOrEmpty(adapterPart))
                    {
                        throw new ArgumentException($"Invalid model:adapter specifier '{rawModel}'.", nameof(request));
                    }
                    modelLora = adapterPart;
                }
            }
        }

        if (modelLora != null && explicitLora != null &&
            !string.Equals(modelLora, explicitLora, StringComparison.Ordinal))
        {
            throw new ArgumentException(
                $"Conflicting LoRA adapter selection between model '{rawModel}' ('{modelLora}') and lora '{explicitLora}'.",
                nameof(request));
        }

        string? selectedName = modelLora ?? explicitLora;
        if (selectedName != null && explicitAdapterId != null &&
            !string.Equals(selectedName, explicitAdapterId, StringComparison.Ordinal))
        {
            throw new ArgumentException(
                $"Conflicting adapter selection between '{selectedName}' and adapter_id '{explicitAdapterId}'.",
                nameof(request));
        }

        selectedName ??= explicitAdapterId;
        if (selectedName == null)
            return (null, null);

        ReadOnlySpan<char> expectedCommit = request.RepoCommitSha is { } rawCommit
            ? rawCommit.AsSpan().Trim()
            : default;
        if (!_loraBank.TryGet(selectedName.AsSpan(), out var weights, out ulong instanceId, out bool wasStale, expectedCommit))
        {
            if (wasStale)
            {
                _loraSourcePaths.TryRemove(selectedName, out _);
                throw new KeyNotFoundException($"Stale LoRA adapter '{selectedName}' was invalidated due to repo_commit_sha mismatch.");
            }
            throw new KeyNotFoundException($"Unknown LoRA adapter '{selectedName}'.");
        }

        _loraBank.TryActivate(selectedName.AsSpan(), out _);
        string srcPath = _loraSourcePaths.GetValueOrDefault(selectedName, string.Empty);
        return (selectedName, new LoadedLoraEntry(weights!, instanceId, srcPath));
    }

    private static ulong ComputeAdapterSeedHash(ulong instanceId, string adapterName)
    {
        ulong hash = XxHash3.HashToUInt64(MemoryMarshal.AsBytes(adapterName.AsSpan()), (long)instanceId);
        return hash == 0UL ? (instanceId | 1UL) : hash;
    }

    /// <summary>
    /// Enqueues a new inference request into the continuous batch queue.
    /// Throws <see cref="ArgumentOutOfRangeException"/> if the prompt is empty or meets/exceeds <see cref="MaxSeqLen"/>.
    /// </summary>
    public Task<(SequenceState State, IAsyncEnumerable<string> TokenStream)> EnqueueAsync(InferenceRequest request, CancellationToken ct = default) =>
        EnqueueAsync(request, defaultModelName: null, ct);

    public bool IsDeviceLost => _runner.IsDeviceLost || _faultException is GpuDeviceLostException;
    public string? DeviceLostReason => _runner.DeviceLostReason ?? (_faultException as GpuDeviceLostException)?.Message;

    /// <summary>
    /// Enqueues a new inference request into the continuous batch queue using an optional <paramref name="defaultModelName"/>
    /// to disambiguate base model names that contain colons (e.g. <c>qwen2.5:7b</c>).
    /// </summary>
    public async Task<(SequenceState State, IAsyncEnumerable<string> TokenStream)> EnqueueAsync(
        InferenceRequest request,
        string? defaultModelName,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ct.ThrowIfCancellationRequested();
        if (IsDeviceLost)
        {
            throw new GpuDeviceLostException(
                DeviceLostReason ?? "GPU accelerator entered a sticky device-lost state; service unavailable.",
                _faultException);
        }
        if (_faultException is Exception loopFault)
        {
            throw new InvalidOperationException("ContinuousBatchEngine background loop faulted and cannot accept new requests.", loopFault);
        }

        var (loraName, loraEntry) = ResolveLoraAdapter(request, defaultModelName);

        float temp = request.EffectiveTemperature;
        float topP = request.EffectiveTopP;
        float repPenalty = request.EffectiveRepetitionPenalty;

        if (temp < 0f || !float.IsFinite(temp) || temp > 10f)
            throw new ArgumentOutOfRangeException(nameof(request), temp, "Temperature must be finite and in [0.0, 10.0].");
        if (topP < 0f || topP > 1f || !float.IsFinite(topP))
            throw new ArgumentOutOfRangeException(nameof(request), topP, "TopP must be finite and in [0.0, 1.0].");
        if (repPenalty <= 0f || !float.IsFinite(repPenalty) || repPenalty > 100f)
            throw new ArgumentOutOfRangeException(nameof(request), repPenalty, "RepetitionPenalty must be finite and in (0.0, 100.0].");

        if (!TryParseReasoningEffort(request.EffectiveReasoningEffort, out ServeReasoningEffortMode effortMode))
        {
            throw new ArgumentException(
                $"Unsupported reasoning_effort '{request.EffectiveReasoningEffort}'. Valid values: off, low, medium, high, draft.",
                nameof(request));
        }

        // Fail fast on unsupported JSON Schema keywords / depth > 16 before allocating KV pages
        RequestGrammarResolver.ValidateRequestConstraints(request);

        bool? effectiveEnableThinking = ResolveEffectiveEnableThinking(request.EffectiveEnableThinking, effortMode);

        int configuredBudget = (!request.HasExplicitReasoningBudget && effortMode == ServeReasoningEffortMode.Draft && effectiveEnableThinking != false)
            ? ReasoningBudgetPolicy.AutoBudgetSentinel
            : request.GetEffectiveReasoningBudget(_defaultMaxReasoningTokens);
        if (configuredBudget < ReasoningBudgetPolicy.AutoBudgetSentinel)
        {
            throw new ArgumentOutOfRangeException(
                nameof(request),
                configuredBudget,
                $"Reasoning budget ({configuredBudget}) must be >= {ReasoningBudgetPolicy.AutoBudgetSentinel}.");
        }

        string? rawUserQueryForSleep = null;
        string promptText;
        var sleepMemory = _sleepMemory;
        if (sleepMemory != null)
        {
            if (request.Messages != null && request.Messages.Count > 0)
            {
                for (int i = request.Messages.Count - 1; i >= 0; i--)
                {
                    if (string.Equals(request.Messages[i].Role, "user", StringComparison.OrdinalIgnoreCase))
                    {
                        rawUserQueryForSleep = request.Messages[i].Content;
                        break;
                    }
                }
                var consolidated = await sleepMemory.ConsolidateMessagesAsync(request.Messages, ct).ConfigureAwait(false);
                promptText = FormatMessages(consolidated, effectiveEnableThinking, effortMode);
            }
            else
            {
                rawUserQueryForSleep = request.Prompt;
                promptText = await sleepMemory.ConsolidatePromptAsync(request.Prompt ?? string.Empty, ct).ConfigureAwait(false);
            }
        }
        else
        {
            promptText = FormatPrompt(request, effectiveEnableThinking, effortMode);
        }

        int[] promptTokens = _tokenizer.Encode(promptText);

        if (promptTokens.Length == 0 || promptTokens.Length >= _maxSeqLen)
        {
            throw new ArgumentOutOfRangeException(
                nameof(request),
                promptTokens.Length,
                $"Encoded prompt token count ({promptTokens.Length}) must be between 1 and maxSeqLen - 1 ({_maxSeqLen - 1}).");
        }

        int requestedMaxTokens = request.EffectiveMaxTokens > 0 ? request.EffectiveMaxTokens : 256;
        int effectiveMaxNewTokens = Math.Min(requestedMaxTokens, _maxSeqLen - promptTokens.Length);

        if (_pool.FreeBlocksCount == 0 && ActiveBatchSize > 0)
        {
            throw new InferenceOverloadedException(
                "KV cache block pool is temporarily exhausted. Please retry shortly.",
                statusCode: 503,
                retryAfterSeconds: 1);
        }

        string reqId = $"req-{Guid.NewGuid():N}";
        var blockTable = new BlockTable(_pool);
        bool captureHiddenStates = (_mtpConfigured || _eagle3Configured) && RunnerSupportsHiddenStateForSequence(loraEntry?.Weights);
        SequenceState? state = null;
        float[]? rentedHidden = null;

        try
        {
            AttachMatchedPrefixBlocks(
                blockTable,
                promptTokens,
                loraEntry,
                loraName,
                captureHiddenStates,
                out int matchedBlocks,
                out ulong runningHash);

            int blockSize = _pool.BlockSize;
            rentedHidden = captureHiddenStates ? RentHiddenStateHistory() : null;

            state = new SequenceState(
                requestId: reqId,
                promptTokens: promptTokens,
                blockTable: blockTable,
                maxNewTokens: effectiveMaxNewTokens,
                temperature: temp,
                topP: topP,
                stopSequences: NormalizeStopSequences(request.EffectiveStop),
                repetitionPenalty: repPenalty,
                topK: request.EffectiveTopK,
                seed: request.EffectiveSeed,
                cancellationToken: ct)
            {
                PrefilledTokens = matchedBlocks * blockSize,
                CurrentPos = matchedBlocks * blockSize,
                BoundPrefixBlocks = matchedBlocks,
                LastPrefixHash = runningHash,
                LoraAdapterName = loraName,
                LoraAdapter = loraEntry?.Weights,
                LoraAdapterInstanceId = loraEntry?.InstanceId ?? 0UL,
                RawUserQueryForSleep = rawUserQueryForSleep,
                HiddenStateHistory = rentedHidden
            };
            rentedHidden = null;

            if (_tokenizer.TryGetTokenId("<think>", out int thinkId))
                state.SamplingOptions.ThinkTokenId = thinkId;
            if (_tokenizer.TryGetTokenId("</think>", out int endThinkId))
                state.SamplingOptions.EndThinkTokenId = endThinkId;

            int resolvedBudget = (!request.HasExplicitReasoningBudget && effectiveEnableThinking == false)
                ? 0
                : ReasoningBudgetPolicy.ResolveBudget(configuredBudget, effectiveMaxNewTokens);
            state.SamplingOptions.MaxReasoningTokens = resolvedBudget;

            if (request.EnableReasoningLoopGuard.HasValue)
                state.SamplingOptions.EnableReasoningLoopGuard = request.EnableReasoningLoopGuard.Value;
            if (request.ReasoningLoopMinPeriod.HasValue)
                state.SamplingOptions.ReasoningLoopMinPeriod = request.ReasoningLoopMinPeriod.Value;
            else if (_defaultReasoningLoopMinPeriod != 1)
                state.SamplingOptions.ReasoningLoopMinPeriod = _defaultReasoningLoopMinPeriod;

            bool isGemmaChannel = !(state.SamplingOptions.ThinkTokenId >= 0 && state.SamplingOptions.EndThinkTokenId >= 0) && _tokenizer.HasGemma4Turns;
            state.InitializeReasoningTracker(
                state.SamplingOptions.ThinkTokenId,
                state.SamplingOptions.EndThinkTokenId,
                resolvedBudget,
                promptTokens,
                promptText,
                isGemmaChannel);

            IGrammarConstraint? compiledGrammar = RequestGrammarResolver.TryCompileForRequest(
                request,
                _tokenizer,
                promptStartsInThink: state.IsInReasoningBlock,
                isGemmaChannel: isGemmaChannel,
                thinkStartTokenId: state.SamplingOptions.ThinkTokenId,
                thinkEndTokenId: state.SamplingOptions.EndThinkTokenId);
            if (compiledGrammar != null)
            {
                state.GrammarConstraint = compiledGrammar;
                state.GrammarState = compiledGrammar.InitialState;
            }

            Interlocked.Increment(ref _waitingCount);
            _sleepDaemon?.RecordActivity();
            if (!_waitingQueue.Writer.TryWrite(state))
            {
                Interlocked.Decrement(ref _waitingCount);
                throw new InferenceOverloadedException(
                    $"Inference waiting queue capacity ({_maxWaitingQueueSize}) reached. Please retry shortly.",
                    statusCode: 429,
                    retryAfterSeconds: 1);
            }
        }
        catch
        {
            if (state != null)
            {
                CancelAndRecycleSequence(state);
            }
            else
            {
                if (rentedHidden != null && _hiddenHistoryPool.Count < _maxHiddenHistoryPoolSize)
                    _hiddenHistoryPool.Push(rentedHidden);
                blockTable.ReleaseAll();
            }
            throw;
        }

        return (state, ReadTokensAsync(state, ct));
    }

    private void AttachMatchedPrefixBlocks(
        BlockTable blockTable,
        int[] promptTokens,
        LoadedLoraEntry? loraEntry,
        string? loraName,
        bool captureHiddenStates,
        out int matchedBlocks,
        out ulong runningHash)
    {
        int blockSize = _pool.BlockSize;
        int fullBlocks = promptTokens.Length / blockSize;
        matchedBlocks = 0;
        runningHash = loraEntry != null ? ComputeAdapterSeedHash(loraEntry.InstanceId, loraName!) : 0UL;

        if (captureHiddenStates || fullBlocks <= 0 || !_runner.SupportsPrefixCaching)
            return;

        Span<int> matchedBlockIds = stackalloc int[Math.Min(fullBlocks, 128)];
        List<int>? dynamicMatched = null;
        int pendingBlockId = -1;
        try
        {
            for (int b = 0; b < fullBlocks; b++)
            {
                ReadOnlySpan<int> blockTokens = promptTokens.AsSpan(b * blockSize, blockSize);
                ulong blockHash = PagedBlockPool.ComputePrefixHash(runningHash, blockTokens);
                if (blockHash == 0UL) blockHash = 1UL;
                if (_pool.TryFindPrefixBlock(blockHash, blockTokens, out int pBlockId))
                {
                    pendingBlockId = pBlockId;
                    runningHash = blockHash;
                    if (matchedBlocks < matchedBlockIds.Length)
                    {
                        matchedBlockIds[matchedBlocks] = pBlockId;
                    }
                    else
                    {
                        if (dynamicMatched == null)
                        {
                            var list = new List<int>(fullBlocks);
                            foreach (int id in matchedBlockIds)
                                list.Add(id);
                            dynamicMatched = list;
                        }
                        dynamicMatched.Add(pBlockId);
                    }
                    pendingBlockId = -1;
                    matchedBlocks++;
                }
                else
                {
                    break;
                }
            }

            if (matchedBlocks > 0)
            {
                if (dynamicMatched != null)
                {
                    blockTable.AttachPrefixBlocks(CollectionsMarshal.AsSpan(dynamicMatched), matchedBlocks * blockSize);
                }
                else
                {
                    blockTable.AttachPrefixBlocks(matchedBlockIds.Slice(0, matchedBlocks), matchedBlocks * blockSize);
                }
            }
        }
        catch
        {
            int attached = blockTable.BlockCount;
            if (matchedBlocks > attached)
            {
                if (dynamicMatched != null)
                {
                    _pool.FreeBlocks(CollectionsMarshal.AsSpan(dynamicMatched).Slice(attached));
                }
                else
                {
                    _pool.FreeBlocks(matchedBlockIds.Slice(attached, matchedBlocks - attached));
                }
            }
            if (pendingBlockId >= 0)
            {
                _pool.FreeBlock(pendingBlockId);
            }
            throw;
        }
    }

    private static async IAsyncEnumerable<string> ReadTokensAsync(SequenceState state, [EnumeratorCancellation] CancellationToken ct)
    {
        while (await state.TokenChannel.Reader.WaitToReadAsync(ct))
        {
            while (state.TokenChannel.Reader.TryRead(out var tokenText))
            {
                yield return tokenText;
            }
        }
    }

    private async Task RunIterationLoopAsync()
    {
        var swStep = new Stopwatch();
        var prefillLogits = new float[_weights.VocabSize];

        int[] batchTokens = new int[_maxBatchSize];
        int[] batchPositions = new int[_maxBatchSize];
        bool[] successFlags = new bool[_maxBatchSize];
        var blockTables = new BlockTable[_maxBatchSize];
        var batchLoras = new LoraAdapterWeights?[_maxBatchSize];

        try
        {
            while (!_cts.IsCancellationRequested)
            {
                // When completely idle, await channel notification instead of sleeping 15ms on Windows timers
                if (_prefillingBatch.Count == 0 && _activeBatch.Count == 0 && !_waitingQueue.Reader.TryPeek(out _))
                {
                    Volatile.Write(ref _activeSequenceCount, 0);
                    if (!await _waitingQueue.Reader.WaitToReadAsync(_cts.Token))
                        break;
                }

                swStep.Restart();

                // 1. Dynamic Admission: admit waiting requests up to MaxBatchSize
                while ((_prefillingBatch.Count + _activeBatch.Count) < _maxBatchSize &&
                       _waitingQueue.Reader.TryRead(out var incoming))
                {
                    Interlocked.Decrement(ref _waitingCount);
                    if (incoming.CancellationToken.IsCancellationRequested)
                    {
                        CancelAndRecycleSequence(incoming);
                        continue;
                    }
                    _prefillingBatch.Add(incoming);
                }

                // 2. Sweep aborted sequences immediately so KV blocks are recycled without waiting for generation end
                SweepCancelledSequences(_prefillingBatch);
                SweepCancelledSequences(_activeBatch);
                Volatile.Write(ref _activeSequenceCount, _prefillingBatch.Count + _activeBatch.Count);

                // 3. Decode Step across all active decoding sequences FIRST so ongoing streams never stall behind prefill
                if (_activeBatch.Count > 0)
                {
                    _sleepDaemon?.RecordActivity();
                    ExecuteDecodeStep(batchTokens, batchPositions, successFlags, blockTables, batchLoras);
                }

                // 4. Non-Blocking Chunked Batched Prefill Step (at most _prefillChunkSize tokens per tick)
                if (_prefillingBatch.Count > 0)
                {
                    _sleepDaemon?.RecordActivity();
                    ExecutePrefillChunkStep(prefillLogits);
                }

                Volatile.Write(ref _activeSequenceCount, _prefillingBatch.Count + _activeBatch.Count);

                swStep.Stop();
                Volatile.Write(ref _lastIterationMs, swStep.Elapsed.TotalMilliseconds);

                // Yield scheduler slice cooperatively so waiting producers/consumers get prompt continuation dispatch
                await Task.Yield();
            }
        }
        catch (OperationCanceledException) when (_cts.IsCancellationRequested)
        {
            // Normal engine shutdown
        }
        catch (Exception ex)
        {
            Exception fatalEx = (ex is GpuDeviceLostException)
                ? ex
                : (_runner.IsDeviceLost
                    ? new GpuDeviceLostException(_runner.DeviceLostReason ?? ex.Message, ex)
                    : ex);
            _faultException = fatalEx;
            _waitingQueue.Writer.TryComplete(fatalEx);
            GlacierDiagnostics.LogError("[ContinuousBatchEngine] Unhandled error in continuous batching loop.", fatalEx);
        }
        finally
        {
            Exception? terminalFault = _faultException is GpuDeviceLostException ? _faultException : null;

            // Drain and release any remaining sequences on shutdown (propagating GPU device-lost faults to callers)
            foreach (var seq in _prefillingBatch) CancelAndRecycleSequence(seq, terminalFault);
            _prefillingBatch.Clear();

            foreach (var seq in _activeBatch) CancelAndRecycleSequence(seq, terminalFault);
            _activeBatch.Clear();

            while (_waitingQueue.Reader.TryRead(out var waiting))
            {
                Interlocked.Decrement(ref _waitingCount);
                CancelAndRecycleSequence(waiting, terminalFault);
            }
            Volatile.Write(ref _activeSequenceCount, 0);
        }
    }

    private void ExecuteDecodeStep(
        int[] batchTokens,
        int[] batchPositions,
        bool[] successFlags,
        BlockTable[] blockTables,
        LoraAdapterWeights?[] batchLoras)
    {
        // Guard against any sequence already at _maxSeqLen before invoking runner
        for (int i = _activeBatch.Count - 1; i >= 0; i--)
        {
            var seq = _activeBatch[i];
            if (seq.CurrentPos >= _maxSeqLen)
            {
                FlushDecoderAndPendingText(seq);
                seq.IsFinished = true;
                seq.FinishReason = "length";
                CompleteAndRecycleSequence(seq);
                _activeBatch.RemoveAt(i);
            }
        }

        int totalActiveCount = _prefillingBatch.Count + _activeBatch.Count;
        Volatile.Write(ref _activeSequenceCount, totalActiveCount);

        int count = _activeBatch.Count;
        if (count == 0) return;

        bool allowSpeculation = _enableSpeculativeDecoding &&
                                _maxDraftTokens > 0 &&
                                totalActiveCount <= _speculativeBatchThreshold;

        if (!allowSpeculation)
        {
            ExecuteSerialForwardBatch(_activeBatch, batchTokens, batchPositions, successFlags, blockTables, batchLoras);
        }
        else
        {
            ExecuteSpeculativeOrSerialBatch(batchTokens, batchPositions, successFlags, blockTables, batchLoras);
        }

        // Dynamic eviction of finished or newly-cancelled sequences
        for (int i = _activeBatch.Count - 1; i >= 0; i--)
        {
            var seq = _activeBatch[i];
            if (seq.CancellationToken.IsCancellationRequested)
            {
                CancelAndRecycleSequence(seq);
                _activeBatch.RemoveAt(i);
            }
            else if (seq.IsFinished)
            {
                CompleteAndRecycleSequence(seq);
                _activeBatch.RemoveAt(i);
            }
        }
    }

    private void ExecuteSerialForwardBatch(
        List<SequenceState> sequences,
        int[] batchTokens,
        int[] batchPositions,
        bool[] successFlags,
        BlockTable[] blockTables,
        LoraAdapterWeights?[] batchLoras)
    {
        int count = sequences.Count;
        if (count == 0) return;

        float[]?[]? batchHistories = (_mtpConfigured || _eagle3Configured) ? new float[]?[count] : null;
        for (int i = 0; i < count; i++)
        {
            var seq = sequences[i];
            batchTokens[i] = seq.LastToken;
            batchPositions[i] = seq.CurrentPos;
            blockTables[i] = seq.BlockTable;
            batchLoras[i] = seq.LoraAdapter;
            if (batchHistories != null)
                batchHistories[i] = seq.HiddenStateHistory;
        }

        var hiddenCtx = _runner as IPagedHiddenStateContext;
        hiddenCtx?.BindBatchHiddenStateHistories(batchHistories);

        int totalVocab = _weights.VocabSize;
        float[] batchLogits = ArrayPool<float>.Shared.Rent(count * totalVocab);
        try
        {
            _runner.ForwardBatch(
                batchTokens.AsSpan(0, count),
                batchPositions.AsSpan(0, count),
                blockTables,
                _pool,
                batchLogits.AsSpan(0, count * totalVocab),
                successFlags.AsSpan(0, count),
                computeLogits: true,
                batchLoras);

            for (int i = 0; i < count; i++)
            {
                var seq = sequences[i];
                if (seq.CancellationToken.IsCancellationRequested)
                {
                    continue;
                }

                if (!successFlags[i])
                {
                    FlushDecoderAndPendingText(seq);
                    seq.IsFinished = true;
                    seq.FinishReason = "pool_oom";
                    continue;
                }

                // Position evaluated was seq.CurrentPos; advance position for subsequent decode step
                seq.CurrentPos++;

                var seqLogits = batchLogits.AsSpan(i * totalVocab, totalVocab);
                ProcessSampledToken(seq, seqLogits, isFirstToken: false);
            }
        }
        finally
        {
            hiddenCtx?.BindBatchHiddenStateHistories(null);
            ArrayPool<float>.Shared.Return(batchLogits);
        }
    }

    private void ExecuteSpeculativeOrSerialBatch(
        int[] batchTokens,
        int[] batchPositions,
        bool[] successFlags,
        BlockTable[] blockTables,
        LoraAdapterWeights?[] batchLoras)
    {
        var serialBatch = new List<SequenceState>(_activeBatch.Count);
        var hiddenCtx = _runner as IPagedHiddenStateContext;
        int totalVocab = _weights.VocabSize;
        int maxVerifyLen = _maxDraftTokens + 1;

        int[] draftScratch = new int[_maxDraftTokens];
        int[] verifyTokens = new int[maxVerifyLen];
        var tokenHistoryScratch = new List<int>(256);

        float[] verifyLogits = ArrayPool<float>.Shared.Rent(maxVerifyLen * totalVocab);
        float[]? targetProbsArr = null;
        float[]? residualProbsArr = null;
        float[]? draftProbsArr = null;

        try
        {
            for (int idx = 0; idx < _activeBatch.Count; idx++)
            {
                var seq = _activeBatch[idx];
                if (seq.CancellationToken.IsCancellationRequested)
                    continue;

                int remainingBudget = seq.MaxNewTokens - seq.GeneratedTokens.Count;
                int maxPosBudget = _maxSeqLen - 1 - seq.CurrentPos;
                int maxDraftForSeq = Math.Min(_maxDraftTokens, Math.Min(remainingBudget - 1, maxPosBudget));

                if (seq.HasPendingForcedTokens || maxDraftForSeq <= 0)
                {
                    serialBatch.Add(seq);
                    continue;
                }

                tokenHistoryScratch.Clear();
                tokenHistoryScratch.AddRange(seq.PromptTokens);
                tokenHistoryScratch.AddRange(seq.GeneratedTokens);
                ReadOnlySpan<int> allTokens = CollectionsMarshal.AsSpan(tokenHistoryScratch);

                int lookupCandidateCount = _promptLookupProvider.DraftWithMatchLength(
                    allTokens,
                    maxDraftForSeq,
                    draftScratch,
                    out int matchLen);

                bool hasMtp = false;
                if (_mtpConfigured &&
                    allTokens.Length >= 2 &&
                    seq.HiddenStateHistory != null &&
                    RunnerSupportsHiddenStateForSequence(seq.LoraAdapter))
                {
                    seq.MtpDrafter ??= RentOrCreateMtpProvider();
                    hasMtp = seq.MtpDrafter != null;
                }

                DraftDecision decision = _draftPolicy.SelectRoute(maxDraftForSeq, hasMtp, lookupCandidateCount, matchLen);
                bool useClaspFallback = false;
                bool useEagle3Fallback = false;
                if (decision.Route == DraftRoute.Serial || decision.DraftCount <= 0)
                {
                    if (_eagle3Configured && allTokens.Length >= 2 && seq.HiddenStateHistory != null && RunnerSupportsHiddenStateForSequence(seq.LoraAdapter))
                    {
                        seq.Eagle3Drafter ??= RentOrCreateEagle3Provider();
                        useEagle3Fallback = seq.Eagle3Drafter != null;
                    }
                    else if (_enableClasp && _runner.SupportsClaspSelfSpeculation && seq.LoraAdapter == null)
                    {
                        useClaspFallback = true;
                    }

                    if (!useClaspFallback && !useEagle3Fallback)
                    {
                        Interlocked.Increment(ref _speculativeSerialFallbackRounds);
                        serialBatch.Add(seq);
                        continue;
                    }
                }

                bool isGreedy = seq.SamplingOptions.Temperature <= Sampler.GreedyTemperatureThreshold ||
                                seq.SamplingOptions.TopK == 1;

                int draftedCount;
                if (!useClaspFallback && !useEagle3Fallback && decision.Route == DraftRoute.PromptLookup)
                {
                    draftedCount = Math.Min(decision.DraftCount, lookupCandidateCount);
                    if (!isGreedy && draftedCount > 0)
                    {
                        draftProbsArr ??= ArrayPool<float>.Shared.Rent(_maxDraftTokens * totalVocab);
                        Span<float> draftProbsSpan = draftProbsArr.AsSpan(0, draftedCount * totalVocab);
                        draftProbsSpan.Clear();
                        for (int d = 0; d < draftedCount; d++)
                        {
                            int tok = draftScratch[d];
                            if ((uint)tok < (uint)totalVocab)
                                draftProbsSpan[d * totalVocab + tok] = 1.0f;
                        }
                    }
                }
                else if (!useClaspFallback && !useEagle3Fallback && decision.Route == DraftRoute.Mtp && seq.MtpDrafter != null)
                {
                    hiddenCtx?.BindHiddenStateHistory(seq.HiddenStateHistory);
                    if (isGreedy)
                    {
                        draftedCount = seq.MtpDrafter.Draft(allTokens, decision.DraftCount, draftScratch);
                    }
                    else
                    {
                        draftProbsArr ??= ArrayPool<float>.Shared.Rent(_maxDraftTokens * totalVocab);
                        Sampler draftSampler = seq.SequenceSampler ?? _sampler;
                        draftedCount = seq.MtpDrafter.DraftWithProbabilities(
                            allTokens,
                            CollectionsMarshal.AsSpan(seq.GeneratedTokens),
                            decision.DraftCount,
                            seq.SamplingOptions,
                            draftSampler,
                            totalVocab,
                            draftScratch,
                            draftProbsArr.AsSpan(0, decision.DraftCount * totalVocab));
                    }
                }
                else if (useEagle3Fallback && seq.Eagle3Drafter != null)
                {
                    hiddenCtx?.BindHiddenStateHistory(seq.HiddenStateHistory);
                    if (isGreedy)
                    {
                        draftedCount = seq.Eagle3Drafter.Draft(allTokens, maxDraftForSeq, draftScratch);
                    }
                    else
                    {
                        draftProbsArr ??= ArrayPool<float>.Shared.Rent(_maxDraftTokens * totalVocab);
                        Sampler draftSampler = seq.SequenceSampler ?? _sampler;
                        draftedCount = seq.Eagle3Drafter.DraftWithProbabilities(
                            allTokens,
                            CollectionsMarshal.AsSpan(seq.GeneratedTokens),
                            maxDraftForSeq,
                            seq.SamplingOptions,
                            draftSampler,
                            totalVocab,
                            draftScratch,
                            draftProbsArr.AsSpan(0, maxDraftForSeq * totalVocab));
                    }
                }
                else if (useClaspFallback)
                {
                    draftedCount = DraftWithClaspSelfSpeculation(
                        seq,
                        maxDraftForSeq,
                        isGreedy,
                        draftScratch,
                        ref draftProbsArr,
                        totalVocab);
                }
                else
                {
                    Interlocked.Increment(ref _speculativeSerialFallbackRounds);
                    serialBatch.Add(seq);
                    continue;
                }

                if (draftedCount > 0 && seq.GrammarConstraint != null && seq.GrammarState.IsValid)
                {
                    // Speculative-safe draft-time grammar pruning: invalid branches never enter target verification
                    GrammarStateHandle gCur = seq.GrammarState;
                    int legalDrafts = 0;
                    for (int d = 0; d < draftedCount; d++)
                    {
                        if (!seq.GrammarConstraint.TryAdvance(gCur, draftScratch[d], out GrammarStateHandle gNext))
                            break;
                        gCur = gNext;
                        legalDrafts++;
                    }
                    draftedCount = legalDrafts;
                }

                if (draftedCount <= 0)
                {
                    Interlocked.Increment(ref _speculativeSerialFallbackRounds);
                    serialBatch.Add(seq);
                    continue;
                }

                verifyTokens[0] = seq.LastToken;
                draftScratch.AsSpan(0, draftedCount).CopyTo(verifyTokens.AsSpan(1, draftedCount));

                int startPos = seq.CurrentPos;
                int verifyLen = draftedCount + 1;
                long roundStartTs = Stopwatch.GetTimestamp();

                Interlocked.Increment(ref _speculativeSteps);
                Interlocked.Add(ref _speculativeDraftTokensProposed, draftedCount);
                if (useClaspFallback)
                    Interlocked.Increment(ref _speculativeClaspRounds);
                else if (useEagle3Fallback)
                    Interlocked.Increment(ref _speculativeEagle3Rounds);
                else if (decision.Route == DraftRoute.Mtp)
                    Interlocked.Increment(ref _speculativeMtpRounds);
                else
                    Interlocked.Increment(ref _speculativePromptLookupRounds);

                hiddenCtx?.BindHiddenStateHistory(seq.HiddenStateHistory);
                bool verified = _runner.VerifyDraftChunk(
                    verifyTokens.AsSpan(0, verifyLen),
                    startPos,
                    seq.BlockTable,
                    _pool,
                    verifyLogits.AsSpan(0, verifyLen * totalVocab),
                    seq.LoraAdapter);
                hiddenCtx?.BindHiddenStateHistory(null);

                if (!verified)
                {
                    FlushDecoderAndPendingText(seq);
                    seq.IsFinished = true;
                    seq.FinishReason = "pool_oom";
                    continue;
                }

                if (!isGreedy)
                {
                    targetProbsArr ??= ArrayPool<float>.Shared.Rent(totalVocab);
                    residualProbsArr ??= ArrayPool<float>.Shared.Rent(totalVocab);
                }

                Sampler activeSampler = seq.SequenceSampler ?? _sampler;
                int acceptedInStep = 0;
                bool stopped = false;

                for (int i = 0; i < draftedCount; i++)
                {
                    int candidate = draftScratch[i];
                    Span<float> posLogits = verifyLogits.AsSpan(i * totalVocab, totalVocab);

                    if (isGreedy)
                    {
                        int targetPred = SampleWithSequencePolicy(
                            seq,
                            posLogits,
                            activeSampler,
                            isGreedy: true,
                            targetProbs: Span<float>.Empty,
                            out bool periodicTriggered);

                        if (candidate == targetPred)
                        {
                            acceptedInStep++;
                            seq.CurrentPos = startPos + i + 1;
                            CommitDecodedToken(seq, candidate, isFirstToken: false, periodicTriggered, out bool shouldForceCloseThink);
                            if (seq.IsFinished || shouldForceCloseThink)
                            {
                                seq.BlockTable.TruncateTo(startPos + i + 1);
                                stopped = true;
                                break;
                            }
                        }
                        else
                        {
                            seq.BlockTable.TruncateTo(startPos + i + 1);
                            seq.CurrentPos = startPos + i + 1;
                            CommitDecodedToken(seq, targetPred, isFirstToken: false, periodicTriggered, out _);
                            stopped = true;
                            break;
                        }
                    }
                    else
                    {
                        Span<float> targetProbs = targetProbsArr.AsSpan(0, totalVocab);
                        SampleWithSequencePolicy(
                            seq,
                            posLogits,
                            activeSampler,
                            isGreedy: false,
                            targetProbs,
                            out bool periodicTriggered);

                        ReadOnlySpan<float> qRow = draftProbsArr!.AsSpan(i * totalVocab, totalVocab);
                        float pCandidate = (uint)candidate < (uint)totalVocab ? targetProbs[candidate] : 0f;
                        float qCandidate = (uint)candidate < (uint)totalVocab ? qRow[candidate] : 0f;

                        bool accept = qCandidate > 0f &&
                                      (pCandidate >= qCandidate || activeSampler.Rng.NextDouble() < (pCandidate / qCandidate));

                        if (accept)
                        {
                            acceptedInStep++;
                            seq.CurrentPos = startPos + i + 1;
                            CommitDecodedToken(seq, candidate, isFirstToken: false, periodicTriggered, out bool shouldForceCloseThink);
                            if (seq.IsFinished || shouldForceCloseThink)
                            {
                                seq.BlockTable.TruncateTo(startPos + i + 1);
                                stopped = true;
                                break;
                            }
                        }
                        else
                        {
                            int correctionToken = SampleResidualDistribution(
                                targetProbs,
                                qRow,
                                residualProbsArr.AsSpan(0, totalVocab),
                                activeSampler.Rng);
                            seq.BlockTable.TruncateTo(startPos + i + 1);
                            seq.CurrentPos = startPos + i + 1;
                            CommitDecodedToken(seq, correctionToken, isFirstToken: false, periodicTriggered, out _);
                            stopped = true;
                            break;
                        }
                    }
                }

                if (!stopped && acceptedInStep == draftedCount)
                {
                    Span<float> bonusLogits = verifyLogits.AsSpan(draftedCount * totalVocab, totalVocab);
                    int bonusToken;
                    bool bonusPeriodic;
                    if (isGreedy)
                    {
                        bonusToken = SampleWithSequencePolicy(
                            seq,
                            bonusLogits,
                            activeSampler,
                            isGreedy: true,
                            targetProbs: Span<float>.Empty,
                            out bonusPeriodic);
                    }
                    else
                    {
                        Span<float> targetProbs = targetProbsArr.AsSpan(0, totalVocab);
                        SampleWithSequencePolicy(
                            seq,
                            bonusLogits,
                            activeSampler,
                            isGreedy: false,
                            targetProbs,
                            out bonusPeriodic);
                        bonusToken = Sampler.SampleFromDistribution(targetProbs, activeSampler.Rng);
                    }

                    seq.CurrentPos = startPos + draftedCount + 1;
                    CommitDecodedToken(seq, bonusToken, isFirstToken: false, bonusPeriodic, out _);
                }

                double roundElapsedMs = Stopwatch.GetElapsedTime(roundStartTs).TotalMilliseconds;
                Interlocked.Add(ref _speculativeDraftTokensAccepted, acceptedInStep);
                _draftPolicy.RecordOutcome(decision.Route, matchLen, draftedCount, acceptedInStep, roundElapsedMs);
            }

            if (serialBatch.Count > 0)
            {
                ExecuteSerialForwardBatch(serialBatch, batchTokens, batchPositions, successFlags, blockTables, batchLoras);
            }
        }
        finally
        {
            hiddenCtx?.BindHiddenStateHistory(null);
            ArrayPool<float>.Shared.Return(verifyLogits);
            if (targetProbsArr != null) ArrayPool<float>.Shared.Return(targetProbsArr);
            if (residualProbsArr != null) ArrayPool<float>.Shared.Return(residualProbsArr);
            if (draftProbsArr != null) ArrayPool<float>.Shared.Return(draftProbsArr);
        }
    }

    private int SampleWithSequencePolicy(
        SequenceState seq,
        Span<float> seqLogits,
        Sampler activeSampler,
        bool isGreedy,
        Span<float> targetProbs,
        out bool periodicTriggeredPreSample)
    {
        bool isReasoningActive = seq.IsInReasoningBlock;
        ReadOnlySpan<int> recentTokens = CollectionsMarshal.AsSpan(seq.GeneratedTokens);
        ReadOnlySpan<int> penaltyWindow = recentTokens;

        bool origEnableLoopGuard = seq.SamplingOptions.EnableReasoningLoopGuard;
        float origRepetitionPenalty = seq.SamplingOptions.RepetitionPenalty;
        periodicTriggeredPreSample = false;

        if (origEnableLoopGuard && isReasoningActive && !recentTokens.IsEmpty)
        {
            int loopPeriod = Sampler.DetectPeriodicReasoningLoop(
                recentTokens,
                minPeriod: seq.SamplingOptions.ReasoningLoopMinPeriod);
            if (loopPeriod > 0)
            {
                periodicTriggeredPreSample = true;
                seq.PeriodicLoopTriggers++;
                seq.LoopRecoveryTriggers++;
                seq.SamplingOptions.RepetitionPenalty = Math.Max(origRepetitionPenalty, seq.SamplingOptions.LoopRecoveryRepetitionPenalty);
                int windowLen = Math.Min(recentTokens.Length, loopPeriod * 3);
                penaltyWindow = recentTokens.Slice(recentTokens.Length - windowLen, windowLen);
            }
        }

        seq.SamplingOptions.EnableReasoningLoopGuard = false;
        ApplySleepExpansionResidual(seqLogits);
        ReadOnlySpan<uint> grammarMask = (seq.GrammarConstraint != null && seq.GrammarState.IsValid)
            ? seq.GrammarConstraint.GetPrecomputedMaskSpan(seq.GrammarState)
            : ReadOnlySpan<uint>.Empty;
        try
        {
            if (isGreedy)
            {
                return activeSampler.Sample(seqLogits, seq.SamplingOptions, penaltyWindow, grammarMask);
            }

            Sampler.ComputeFilteredDistribution(seqLogits, seq.SamplingOptions, penaltyWindow, targetProbs, grammarMask);
            return 0;
        }
        finally
        {
            seq.SamplingOptions.EnableReasoningLoopGuard = origEnableLoopGuard;
            seq.SamplingOptions.RepetitionPenalty = origRepetitionPenalty;
        }
    }

    private static int SampleResidualDistribution(
        ReadOnlySpan<float> p,
        ReadOnlySpan<float> q,
        Span<float> residualScratch,
        Random rng)
    {
        int n = p.Length;
        float sumResidual = 0f;
        for (int v = 0; v < n; v++)
        {
            float diff = p[v] - q[v];
            if (diff > 0f)
            {
                residualScratch[v] = diff;
                sumResidual += diff;
            }
            else
            {
                residualScratch[v] = 0f;
            }
        }

        if (!(sumResidual > 1e-12f) || !float.IsFinite(sumResidual))
        {
            return Sampler.SampleFromDistribution(p, rng);
        }

        float r = (float)rng.NextDouble() * sumResidual;
        float acc = 0f;
        int lastPositive = 0;
        for (int v = 0; v < n; v++)
        {
            float w = residualScratch[v];
            if (w <= 0f) continue;
            lastPositive = v;
            acc += w;
            if (r <= acc)
            {
                return v;
            }
        }
        return lastPositive;
    }

    private void ExecutePrefillChunkStep(float[] logitsBuffer)
    {
        SweepCancelledSequences(_prefillingBatch);
        int prefillCount = _prefillingBatch.Count;
        if (prefillCount == 0)
            return;

        int blockSize = _pool.BlockSize;
        int remainingTickBudget = Math.Max(_prefillChunkSize, prefillCount);
        int idx = 0;

        while (idx < _prefillingBatch.Count && remainingTickBudget > 0)
        {
            var seq = _prefillingBatch[idx];
            if (seq.CancellationToken.IsCancellationRequested)
            {
                CancelAndRecycleSequence(seq);
                _prefillingBatch.RemoveAt(idx);
                continue;
            }

            int promptLen = seq.PromptTokens.Length;
            int startPos = seq.PrefilledTokens;

            if (startPos >= promptLen)
            {
                // Fully cached prefix: evaluate final token to obtain logits for first token sampling
                var hiddenCtx = _runner as IPagedHiddenStateContext;
                hiddenCtx?.BindHiddenStateHistory(seq.HiddenStateHistory);
                bool tokenOk = _runner.ForwardToken(
                    seq.PromptTokens[promptLen - 1],
                    promptLen - 1,
                    seq.BlockTable,
                    _pool,
                    logitsBuffer.AsSpan(),
                    computeLogits: true,
                    seq.LoraAdapter);
                hiddenCtx?.BindHiddenStateHistory(null);

                remainingTickBudget = Math.Max(0, remainingTickBudget - 1);

                if (!tokenOk)
                {
                    seq.IsFinished = true;
                    seq.FinishReason = "pool_oom";
                    CompleteAndRecycleSequence(seq);
                    _prefillingBatch.RemoveAt(idx);
                    continue;
                }

                _prefillingBatch.RemoveAt(idx);
                seq.IsPrefillDone = true;

                if (seq.CancellationToken.IsCancellationRequested)
                {
                    CancelAndRecycleSequence(seq);
                    continue;
                }

                ProcessSampledToken(seq, logitsBuffer.AsSpan(), isFirstToken: true);
                if (seq.IsFinished)
                {
                    CompleteAndRecycleSequence(seq);
                }
                else
                {
                    _activeBatch.Add(seq);
                }
                continue;
            }

            int remainingSeqs = _prefillingBatch.Count - idx;
            int fairShare = Math.Max(1, remainingTickBudget / remainingSeqs);
            int seqBudget = Math.Min(fairShare, _prefillChunkSize);
            int chunkLen = Math.Min(promptLen - startPos, seqBudget);
            bool isFinalChunk = (startPos + chunkLen == promptLen);

            var chunkHiddenCtx = _runner as IPagedHiddenStateContext;
            chunkHiddenCtx?.BindHiddenStateHistory(seq.HiddenStateHistory);
            bool ok = _runner.ForwardPrefillChunk(
                seq.PromptTokens.AsSpan(startPos, chunkLen),
                startPos,
                seq.BlockTable,
                _pool,
                isFinalChunk ? logitsBuffer.AsSpan() : Span<float>.Empty,
                computeLogits: isFinalChunk,
                seq.LoraAdapter);
            chunkHiddenCtx?.BindHiddenStateHistory(null);

            remainingTickBudget = Math.Max(0, remainingTickBudget - chunkLen);

            if (!ok)
            {
                seq.IsFinished = true;
                seq.FinishReason = "pool_oom";
                CompleteAndRecycleSequence(seq);
                _prefillingBatch.RemoveAt(idx);
                continue;
            }

            seq.PrefilledTokens += chunkLen;
            seq.CurrentPos = seq.PrefilledTokens;

            // Bind any newly completed full blocks into the token-verified prefix hash cache
            int completedBlocks = seq.PrefilledTokens / blockSize;
            while (seq.BoundPrefixBlocks < completedBlocks)
            {
                int blockIdx = seq.BoundPrefixBlocks;
                ReadOnlySpan<int> blockTokens = seq.PromptTokens.AsSpan(blockIdx * blockSize, blockSize);
                seq.LastPrefixHash = PagedBlockPool.ComputePrefixHash(seq.LastPrefixHash, blockTokens);
                if (seq.LastPrefixHash == 0UL) seq.LastPrefixHash = 1UL;
                int physicalId = seq.BlockTable.GetBlockId(blockIdx);
                _pool.BindPrefixBlock(seq.LastPrefixHash, physicalId, blockTokens);
                seq.BoundPrefixBlocks++;
            }

            if (!isFinalChunk)
            {
                // Advance to next sequence in _prefillingBatch so all queued prefills progress concurrently
                idx++;
                continue;
            }

            _prefillingBatch.RemoveAt(idx);
            seq.IsPrefillDone = true;

            if (seq.CancellationToken.IsCancellationRequested)
            {
                CancelAndRecycleSequence(seq);
                continue;
            }

            // Sample first generated token from the completed prefill logits (CurrentPos stays promptLen for first decode step)
            ProcessSampledToken(seq, logitsBuffer.AsSpan(), isFirstToken: true);

            if (seq.IsFinished)
            {
                CompleteAndRecycleSequence(seq);
            }
            else
            {
                _activeBatch.Add(seq);
            }
        }
    }

    private void ProcessSampledToken(SequenceState seq, Span<float> seqLogits, bool isFirstToken)
    {
        // 0. If forced closing tokens (\n</think>\n\n) are queued, emit next queued token without sampling
        if (seq.TryPopForcedToken(out int forcedToken))
        {
            seq.LastToken = forcedToken;
            seq.GeneratedTokens.Add(forcedToken);
            if (seq.GrammarConstraint != null && seq.GrammarState.IsValid &&
                seq.GrammarConstraint.TryAdvance(seq.GrammarState, forcedToken, out GrammarStateHandle afterForced))
            {
                seq.GrammarState = afterForced;
            }
            Interlocked.Increment(ref _totalTokensGenerated);
            DecodeTokenBytesIntoBuilder(seq, forcedToken);

            if (EmitOrStopOnSequences(seq))
                return;

            if (seq.GeneratedTokens.Count >= seq.MaxNewTokens || (!isFirstToken && seq.CurrentPos >= _maxSeqLen))
            {
                FlushDecoderAndPendingText(seq);
                seq.IsFinished = true;
                seq.FinishReason = "length";
            }
            return;
        }

        // 1. Sample next token using per-sequence reasoning loop guard & sleep residual
        Sampler activeSampler = seq.SequenceSampler ?? _sampler;
        int nextToken = SampleWithSequencePolicy(
            seq,
            seqLogits,
            activeSampler,
            isGreedy: true,
            targetProbs: Span<float>.Empty,
            out bool periodicTriggeredPreSample);

        if (isFirstToken)
        {
            seq.FirstTokenTime = DateTimeOffset.UtcNow;
        }

        CommitDecodedToken(seq, nextToken, isFirstToken, periodicTriggeredPreSample, out _);
    }

    private void CommitDecodedToken(
        SequenceState seq,
        int nextToken,
        bool isFirstToken,
        bool periodicTriggeredPreSample,
        out bool shouldForceCloseThink)
    {
        shouldForceCloseThink = false;

        // 2. EOS non-leakage check BEFORE appending to GeneratedTokens or emitting text
        if (IsEosToken(nextToken))
        {
            FlushDecoderAndPendingText(seq);
            seq.IsFinished = true;
            seq.FinishReason = "stop";
            return;
        }

        // 3. Record valid non-EOS token
        seq.LastToken = nextToken;
        seq.GeneratedTokens.Add(nextToken);
        if (seq.GrammarConstraint != null && seq.GrammarState.IsValid &&
            seq.GrammarConstraint.TryAdvance(seq.GrammarState, nextToken, out GrammarStateHandle afterTok))
        {
            seq.GrammarState = afterTok;
        }
        Interlocked.Increment(ref _totalTokensGenerated);

        // 4. Incremental stateful UTF-8 decoding (prevents U+FFFD on split multi-byte BPE tokens)
        DecodeTokenBytesIntoBuilder(seq, nextToken);

        // 5. Update single-token or multi-token <think> / Gemma4 <|channel>thought reasoning tracker and detect forced close
        bool useSingleTokenThinkDelimiters = seq.SamplingOptions.ThinkTokenId >= 0 && seq.SamplingOptions.EndThinkTokenId >= 0;
        bool isGemmaChannel = !useSingleTokenThinkDelimiters && _tokenizer.HasGemma4Turns;
        if (seq.SamplingOptions.MaxReasoningTokens > 0)
        {
            shouldForceCloseThink = seq.ObserveReasoningTokenAndShouldForceClose(nextToken, useSingleTokenThinkDelimiters);
            if (shouldForceCloseThink)
            {
                seq.BudgetClampTriggers++;
            }
            else if (seq.SamplingOptions.EnableReasoningLoopGuard &&
                     seq.IsInReasoningBlock &&
                     !seq.ForcedThinkClose &&
                     seq.CurrentReasoningTokens >= 24 &&
                     Sampler.DetectPeriodicReasoningLoop(
                         CollectionsMarshal.AsSpan(seq.GeneratedTokens),
                         minPeriod: Math.Max(2, seq.SamplingOptions.ReasoningLoopMinPeriod),
                         maxPeriod: 64,
                         minRepeats: 4) > 0)
            {
                seq.MarkForcedThinkClose();
                if (!periodicTriggeredPreSample)
                {
                    seq.PeriodicLoopTriggers++;
                    seq.LoopRecoveryTriggers++;
                }
                shouldForceCloseThink = true;
            }
        }
        else
        {
            seq.ObserveUnbudgetedReasoningToken(
                nextToken,
                seq.SamplingOptions.ThinkTokenId,
                seq.SamplingOptions.EndThinkTokenId,
                useSingleTokenThinkDelimiters,
                isGemmaChannel);
        }

        // 6. StopSequences holdback & truncation enforcement
        if (EmitOrStopOnSequences(seq))
        {
            return;
        }

        // 7. MaxNewTokens / MaxSeqLen length cap check
        if (seq.GeneratedTokens.Count >= seq.MaxNewTokens || (!isFirstToken && seq.CurrentPos >= _maxSeqLen))
        {
            FlushDecoderAndPendingText(seq);
            seq.IsFinished = true;
            seq.FinishReason = "length";
            return;
        }

        // 8. Queue forced \n</think>\n\n (or Gemma4 \n<channel|>) tokens if reasoning budget or loop guard triggered
        if (shouldForceCloseThink)
        {
            int[] closeTokens = ReasoningBudgetPolicy.BuildEndThinkTokens(_tokenizer, seq.SamplingOptions.EndThinkTokenId, isGemmaChannel);
            if (closeTokens.Length > 0)
            {
                seq.EnqueueForcedTokens(closeTokens);
            }
        }
    }

    private void DecodeTokenBytesIntoBuilder(SequenceState seq, int tokenId)
    {
        byte[] rawBytes = _tokenizer.GetTokenBytes(tokenId);
        if (rawBytes.Length == 0) return;

        int maxChars = Encoding.UTF8.GetMaxCharCount(rawBytes.Length) + 4;
        char[]? rented = null;
        Span<char> charSpan = maxChars <= 128
            ? stackalloc char[maxChars]
            : (rented = ArrayPool<char>.Shared.Rent(maxChars)).AsSpan(0, maxChars);
        try
        {
            int written = seq.Utf8Decoder.GetChars(rawBytes, charSpan, flush: false);
            if (written > 0)
            {
                seq.GeneratedTextBuilder.Append(charSpan[..written]);
            }
        }
        finally
        {
            if (rented != null)
                ArrayPool<char>.Shared.Return(rented);
        }
    }

    private static bool EmitOrStopOnSequences(SequenceState seq)
    {
        int totalLen = seq.GeneratedTextBuilder.Length;
        int unemittedLen = totalLen - seq.EmittedTextLength;
        if (unemittedLen <= 0)
            return false;

        if (seq.StopSequences == null || seq.StopSequences.Length == 0)
        {
            string chunk = seq.GeneratedTextBuilder.ToString(seq.EmittedTextLength, unemittedLen);
            seq.EmittedTextLength = totalLen;
            seq.TokenChannel.Writer.TryWrite(chunk);
            return false;
        }

        string pending = seq.GeneratedTextBuilder.ToString(seq.EmittedTextLength, unemittedLen);
        int earliestMatch = -1;
        for (int i = 0; i < seq.StopSequences.Length; i++)
        {
            string stop = seq.StopSequences[i];
            if (string.IsNullOrEmpty(stop)) continue;
            int idx = pending.IndexOf(stop, StringComparison.Ordinal);
            if (idx >= 0 && (earliestMatch < 0 || idx < earliestMatch))
            {
                earliestMatch = idx;
            }
        }

        if (earliestMatch >= 0)
        {
            // Truncate generated text right before the matched stop sequence
            seq.GeneratedTextBuilder.Length = seq.EmittedTextLength + earliestMatch;
            if (earliestMatch > 0)
            {
                seq.TokenChannel.Writer.TryWrite(pending[..earliestMatch]);
                seq.EmittedTextLength += earliestMatch;
            }
            seq.IsFinished = true;
            seq.FinishReason = "stop";
            return true;
        }

        // Hold back any suffix that is a partial prefix of a configured stop sequence
        int maxHoldback = 0;
        for (int i = 0; i < seq.StopSequences.Length; i++)
        {
            string stop = seq.StopSequences[i];
            if (string.IsNullOrEmpty(stop) || stop.Length <= 1) continue;

            int maxPrefix = Math.Min(pending.Length, stop.Length - 1);
            for (int prefixLen = maxPrefix; prefixLen >= 1; prefixLen--)
            {
                if (pending.AsSpan(pending.Length - prefixLen, prefixLen).SequenceEqual(stop.AsSpan(0, prefixLen)))
                {
                    if (prefixLen > maxHoldback)
                        maxHoldback = prefixLen;
                    break;
                }
            }
        }

        int safeCount = pending.Length - maxHoldback;
        if (safeCount > 0)
        {
            seq.TokenChannel.Writer.TryWrite(pending[..safeCount]);
            seq.EmittedTextLength += safeCount;
        }

        return false;
    }

    private static void FlushDecoderAndPendingText(SequenceState seq)
    {
        Span<char> flushBuf = stackalloc char[8];
        int flushed = seq.Utf8Decoder.GetChars(ReadOnlySpan<byte>.Empty, flushBuf, flush: true);
        if (flushed > 0)
        {
            seq.GeneratedTextBuilder.Append(flushBuf[..flushed]);
        }

        int remaining = seq.GeneratedTextBuilder.Length - seq.EmittedTextLength;
        if (remaining > 0)
        {
            string tail = seq.GeneratedTextBuilder.ToString(seq.EmittedTextLength, remaining);
            seq.EmittedTextLength = seq.GeneratedTextBuilder.Length;
            seq.TokenChannel.Writer.TryWrite(tail);
        }
    }

    private void SweepCancelledSequences(List<SequenceState> batch)
    {
        for (int i = batch.Count - 1; i >= 0; i--)
        {
            var seq = batch[i];
            if (seq.CancellationToken.IsCancellationRequested)
            {
                batch.RemoveAt(i);
                Volatile.Write(ref _activeSequenceCount, _prefillingBatch.Count + _activeBatch.Count);
                CancelAndRecycleSequence(seq);
            }
        }
    }

    private void CancelAndRecycleSequence(SequenceState seq, Exception? fault = null)
    {
        seq.IsFinished = true;
        if (fault != null)
        {
            seq.FinishReason = "error";
        }
        else if (string.IsNullOrEmpty(seq.FinishReason))
        {
            seq.FinishReason = "cancelled";
        }
        RecycleSequenceResources(seq);
        try
        {
            seq.BlockTable.ReleaseAll();
        }
        catch (ObjectDisposedException ex)
        {
            GlacierDiagnostics.LogDebug($"[ContinuousBatchEngine] BlockTable release on disposed pool during cancel: {ex.Message}");
        }
        if (fault != null)
        {
            seq.TokenChannel.Writer.TryComplete(fault);
            seq.Completion.TrySetException(fault);
        }
        else
        {
            seq.TokenChannel.Writer.TryComplete();
            if (seq.CancellationToken.IsCancellationRequested)
                seq.Completion.TrySetCanceled(seq.CancellationToken);
            else
                seq.Completion.TrySetCanceled();
        }
    }

    private bool RunnerSupportsHiddenStateForSequence(LoraAdapterWeights? lora) =>
        _runner is IPagedHiddenStateContext ctx && ctx.SupportsHiddenStateCapture(lora);

    private float[] RentHiddenStateHistory()
    {
        if (_hiddenHistoryPool.TryPop(out var buffer))
            return buffer;
        return new float[checked(_maxSeqLen * _weights.EmbeddingLength)];
    }

    private MtpDraftProvider? RentOrCreateMtpProvider()
    {
        if (_mtpPool.TryPop(out var cached))
            return cached;

        if (_runner is not IHiddenStateSource trunk)
            return null;

        return CreateMtpProvider(trunk);
    }

    private MtpDraftProvider? CreateMtpProvider(IHiddenStateSource trunk)
    {
        if (_mtpSidecarPath != null)
        {
            return MtpDraftProvider.LoadFromSidecar(trunk, _weights, _maxSeqLen, _mtpSidecarPath, _mtpShortlistSubset);
        }

        if (_weights.EmbeddedMtpBlockIndex >= 0)
        {
            return MtpDraftProvider.TryCreateFromModel(trunk, _weights, _maxSeqLen, _mtpShortlistSubset);
        }

        return null;
    }

    private Eagle3DraftProvider? RentOrCreateEagle3Provider()
    {
        if (_eagle3Pool.TryPop(out var cached))
            return cached;

        if (_eagle3SidecarPath == null || _runner is not IHiddenStateSource trunk)
            return null;

        var sharedGpu = (_runner as CudaPagedTransformerRunner)?.GpuContext;
        return Eagle3DraftProvider.LoadFromSidecar(
            trunk,
            _weights,
            _eagle3SidecarPath,
            preferGpu: sharedGpu != null || _runner.IsGpuAccelerated,
            gpu: sharedGpu);
    }

    private int DraftWithClaspSelfSpeculation(
        SequenceState seq,
        int maxDraftTokens,
        bool isGreedy,
        int[] draftOut,
        ref float[]? draftProbsArr,
        int totalVocab)
    {
        int layerCount = _runner.LayerCount;
        int hiddenDim = _runner.HiddenDim;
        if (layerCount < 2 || hiddenDim <= 0 || maxDraftTokens <= 0)
            return 0;

        int initialTokens = seq.BlockTable.TokenCount;
        int basePos = seq.CurrentPos;
        int count = Math.Min(maxDraftTokens, _maxSeqLen - basePos - 1);
        if (count <= 0)
            return 0;

        float[] logitsBuf = ArrayPool<float>.Shared.Rent(totalVocab);
        float[]? trajBuf = null;
        try
        {
            Span<float> logitsSpan = logitsBuf.AsSpan(0, totalVocab);
            bool needSolve = seq.ClaspActiveLayerMask == null || seq.ClaspRoundsSinceRefresh >= 16;

            if (needSolve)
            {
                int trajLen = checked((layerCount + 1) * hiddenDim);
                trajBuf = ArrayPool<float>.Shared.Rent(trajLen);
                if (!_runner.ForwardCaptureLayerTrajectory(seq.LastToken, basePos, seq.BlockTable, _pool, trajBuf.AsSpan(0, trajLen), logitsSpan))
                {
                    seq.BlockTable.TruncateTo(initialTokens);
                    return 0;
                }

                int kept = Math.Clamp((int)Math.Round(layerCount * _claspKeepLayerRatio), Math.Min(2, layerCount), layerCount);
                var solved = ClaspLayerSkipSolver.Solve(trajBuf.AsSpan(0, trajLen), layerCount, hiddenDim, kept, keepFirstLayer: true, keepLastLayer: true);
                seq.ClaspActiveLayerMask = solved.ActiveLayerMask;
                seq.ClaspRoundsSinceRefresh = 0;
                Interlocked.Increment(ref _claspSolveCount);
            }
            else
            {
                if (!_runner.ForwardLayerSkipDraft(seq.LastToken, basePos, seq.BlockTable, _pool, seq.ClaspActiveLayerMask!, logitsSpan))
                {
                    seq.BlockTable.TruncateTo(initialTokens);
                    return 0;
                }
                seq.ClaspRoundsSinceRefresh++;
            }

            Sampler activeSampler = seq.SequenceSampler ?? _sampler;
            int drafted = 0;
            int nextTok;
            int recentCap = seq.GeneratedTokens.Count + count;
            int[]? rentedRecent = null;
            Span<int> recentBuf = !isGreedy
                ? (recentCap <= 256
                    ? stackalloc int[recentCap]
                    : (rentedRecent = ArrayPool<int>.Shared.Rent(recentCap)).AsSpan(0, recentCap))
                : Span<int>.Empty;
            int recentLen = 0;
            if (!isGreedy)
            {
                CollectionsMarshal.AsSpan(seq.GeneratedTokens).CopyTo(recentBuf);
                recentLen = seq.GeneratedTokens.Count;
            }

            try
            {
                for (int step = 0; step < count; step++)
                {
                    if (step > 0)
                    {
                        if (!_runner.ForwardLayerSkipDraft(draftOut[step - 1], basePos + step, seq.BlockTable, _pool, seq.ClaspActiveLayerMask!, logitsSpan))
                            break;
                    }

                    if (isGreedy)
                    {
                        nextTok = SampleArgMax(logitsSpan);
                    }
                    else
                    {
                        draftProbsArr ??= ArrayPool<float>.Shared.Rent(_maxDraftTokens * totalVocab);
                        Span<float> qRow = draftProbsArr.AsSpan(step * totalVocab, totalVocab);
                        Sampler.ComputeFilteredDistribution(logitsSpan, seq.SamplingOptions, recentBuf.Slice(0, recentLen), qRow);
                        nextTok = Sampler.SampleFromDistribution(qRow, activeSampler.Rng);
                        if ((uint)nextTok >= (uint)totalVocab) nextTok = SampleArgMax(logitsSpan);
                        recentBuf[recentLen++] = nextTok;
                    }

                    draftOut[step] = nextTok;
                    drafted++;
                }
            }
            finally
            {
                if (rentedRecent != null)
                    ArrayPool<int>.Shared.Return(rentedRecent);
            }

            // Restore exact pre-draft BlockTable length so VerifyDraftChunk overwrites all trailing draft KV cleanly!
            seq.BlockTable.TruncateTo(initialTokens);
            return drafted;
        }
        finally
        {
            if (trajBuf != null) ArrayPool<float>.Shared.Return(trajBuf);
            ArrayPool<float>.Shared.Return(logitsBuf);
        }
    }

    private static int SampleArgMax(ReadOnlySpan<float> logits)
    {
        int bestIdx = 0;
        float bestVal = float.NegativeInfinity;
        for (int i = 0; i < logits.Length; i++)
        {
            if (logits[i] > bestVal)
            {
                bestVal = logits[i];
                bestIdx = i;
            }
        }
        return bestIdx;
    }

    private void RecycleSequenceResources(SequenceState seq)
    {
        if (seq.MtpDrafter != null)
        {
            seq.MtpDrafter.Reset();
            _mtpPool.Push(seq.MtpDrafter);
            seq.MtpDrafter = null;
        }
        if (seq.Eagle3Drafter != null)
        {
            seq.Eagle3Drafter.Reset();
            _eagle3Pool.Push(seq.Eagle3Drafter);
            seq.Eagle3Drafter = null;
        }
        if (seq.GrammarConstraint != null)
        {
            seq.GrammarConstraint.Dispose();
            seq.GrammarConstraint = null;
        }
        seq.GrammarState = GrammarStateHandle.Invalid;
        seq.ClaspActiveLayerMask = null;
        seq.ClaspRoundsSinceRefresh = 0;
        if (seq.HiddenStateHistory != null)
        {
            if (_hiddenHistoryPool.Count < _maxHiddenHistoryPoolSize)
                _hiddenHistoryPool.Push(seq.HiddenStateHistory);
            seq.HiddenStateHistory = null;
        }
    }

    private void ApplySleepExpansionResidual(Span<float> logits)
    {
        var router = _expansionRouter;
        if (router == null || router.ActiveExpertCount <= 0)
            return;

        int dim = router.Dimension;
        int rank = router.Rank;
        if (dim <= 0 || rank <= 0 || logits.Length < dim)
            return;

        float[]? rentedDelta = null;
        float[]? rentedRank = null;
        Span<float> delta = dim <= 512
            ? stackalloc float[dim]
            : (rentedDelta = ArrayPool<float>.Shared.Rent(dim)).AsSpan(0, dim);
        Span<float> rankScratch = rank <= 128
            ? stackalloc float[rank]
            : (rentedRank = ArrayPool<float>.Shared.Rent(rank)).AsSpan(0, rank);

        try
        {
            router.ForwardDelta(logits[..dim], delta, rankScratch);
            float scale = _expansionResidualScale;
            for (int i = 0; i < dim; i++)
            {
                logits[i] += delta[i] * scale;
            }
        }
        finally
        {
            if (rentedDelta != null) ArrayPool<float>.Shared.Return(rentedDelta);
            if (rentedRank != null) ArrayPool<float>.Shared.Return(rentedRank);
        }
    }

    private void CompleteAndRecycleSequence(SequenceState seq)
    {
        RecycleSequenceResources(seq);
        try
        {
            seq.BlockTable.ReleaseAll();
        }
        catch (ObjectDisposedException ex)
        {
            GlacierDiagnostics.LogDebug($"[ContinuousBatchEngine] BlockTable release on disposed pool during cancel: {ex.Message}");
        }
        seq.TokenChannel.Writer.TryComplete();
        string completedText = seq.GeneratedTextBuilder.ToString();
        seq.Completion.TrySetResult(completedText);
        Interlocked.Increment(ref _totalRequestsServed);

        var sleepMemory = _sleepMemory;
        if (sleepMemory != null)
        {
            if (seq.FinishReason == "stop" && !string.IsNullOrWhiteSpace(completedText))
            {
                sleepMemory.RecordTurnCompletion(seq.RawUserQueryForSleep, completedText);
            }
            return;
        }

        var sleepDaemon = _sleepDaemon;
        if (sleepDaemon != null && seq.FinishReason == "stop" && !string.IsNullOrWhiteSpace(completedText))
        {
            int dim = _sleepVectorDimension;
            float[] queryVec = BuildTokenFeatureVector(seq.PromptTokens, dim);
            float[] targetVec = BuildTokenFeatureVector(seq.GeneratedTokens, dim);
            sleepDaemon.QueueDream(new DreamCandidate(
                PromptPrefix: seq.RequestId,
                GeneratedDream: completedText,
                QueryVector: queryVec,
                TargetTeacherOutput: targetVec,
                SemanticSimilarity: 1.0f,
                LevenshteinRatio: 1.0f,
                CompositeScore: 0.90f));
        }
    }

    private static float[] BuildTokenFeatureVector(IReadOnlyList<int> tokens, int dimension)
    {
        float[] vec = new float[dimension];
        if (tokens.Count == 0)
        {
            vec[0] = 1.0f;
            return vec;
        }

        for (int i = 0; i < tokens.Count; i++)
        {
            uint h = (uint)tokens[i] * 2654435761u;
            int idx = (int)(h % (uint)dimension);
            vec[idx] += ((h & 1u) == 0u) ? 1.0f : -1.0f;
        }

        float normSq = 0f;
        for (int i = 0; i < dimension; i++) normSq += vec[i] * vec[i];
        if (normSq > 0f)
        {
            float invNorm = 1.0f / MathF.Sqrt(normSq);
            for (int i = 0; i < dimension; i++) vec[i] *= invNorm;
        }
        else
        {
            vec[0] = 1.0f;
        }
        return vec;
    }

    private static string[]? NormalizeStopSequences(string[]? stops)
    {
        if (stops == null || stops.Length == 0) return null;
        int validCount = 0;
        for (int i = 0; i < stops.Length; i++)
        {
            if (!string.IsNullOrEmpty(stops[i])) validCount++;
        }
        if (validCount == 0) return null;
        if (validCount == stops.Length) return stops;

        var filtered = new string[validCount];
        int idx = 0;
        for (int i = 0; i < stops.Length; i++)
        {
            if (!string.IsNullOrEmpty(stops[i]))
                filtered[idx++] = stops[i];
        }
        return filtered;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private bool IsEosToken(int token)
    {
        return _tokenizer.IsStopToken(token);
    }

    private enum ServeReasoningEffortMode
    {
        Unspecified = 0,
        Off = 1,
        Low = 2,
        Medium = 3,
        High = 4,
        Draft = 5
    }

    private const string VerifiedDraftSystemDirective =
        "During internal reasoning, use ultra-concise symbolic steps or terse bullet points (<=8 words per step), " +
        "end reasoning with a 1-line check of the exact requirement and arithmetic, and keep prose minimal.";

    private static bool TryParseReasoningEffort(string? raw, out ServeReasoningEffortMode mode)
    {
        if (string.IsNullOrWhiteSpace(raw))
        {
            mode = ServeReasoningEffortMode.Unspecified;
            return true;
        }

        switch (raw.Trim().ToLowerInvariant())
        {
            case "off":
            case "none":
                mode = ServeReasoningEffortMode.Off;
                return true;
            case "low":
                mode = ServeReasoningEffortMode.Low;
                return true;
            case "medium":
                mode = ServeReasoningEffortMode.Medium;
                return true;
            case "high":
                mode = ServeReasoningEffortMode.High;
                return true;
            case "draft":
            case "concise":
            case "cod":
            case "fast":
                mode = ServeReasoningEffortMode.Draft;
                return true;
            default:
                mode = ServeReasoningEffortMode.Unspecified;
                return false;
        }
    }

    private static bool? ResolveEffectiveEnableThinking(bool? explicitEnableThinking, ServeReasoningEffortMode effortMode)
    {
        if (explicitEnableThinking.HasValue)
        {
            return explicitEnableThinking.Value;
        }

        return effortMode switch
        {
            ServeReasoningEffortMode.Off => false,
            ServeReasoningEffortMode.Low or ServeReasoningEffortMode.Medium or ServeReasoningEffortMode.High or ServeReasoningEffortMode.Draft => true,
            _ => null
        };
    }

    private static List<(string Role, string Content)> ApplyReasoningEffortToMessages(
        List<(string Role, string Content)> messages,
        ServeReasoningEffortMode mode)
    {
        if (mode != ServeReasoningEffortMode.Draft)
        {
            return messages;
        }

        int firstSystemIdx = -1;
        for (int i = 0; i < messages.Count; i++)
        {
            string role = messages[i].Role?.Trim() ?? string.Empty;
            if (role.Equals("system", StringComparison.OrdinalIgnoreCase) ||
                role.Equals("developer", StringComparison.OrdinalIgnoreCase))
            {
                if (firstSystemIdx < 0)
                {
                    firstSystemIdx = i;
                }
                if (messages[i].Content?.Contains(VerifiedDraftSystemDirective, StringComparison.Ordinal) == true)
                {
                    return messages;
                }
            }
        }

        if (firstSystemIdx >= 0)
        {
            string existing = messages[firstSystemIdx].Content ?? string.Empty;
            string updated = string.IsNullOrWhiteSpace(existing)
                ? VerifiedDraftSystemDirective
                : $"{existing.TrimEnd()}\n\n{VerifiedDraftSystemDirective}";
            messages[firstSystemIdx] = (messages[firstSystemIdx].Role, updated);
        }
        else
        {
            messages.Insert(0, ("system", VerifiedDraftSystemDirective));
        }

        return messages;
    }

    private string FormatPrompt(InferenceRequest req, bool? effectiveEnableThinking, ServeReasoningEffortMode effortMode)
    {
        if (req.Messages != null && req.Messages.Count > 0)
        {
            ToolDialect dialect = OpenAiToolCallHelper.DetectDialect(_tokenizer);
            var list = new List<(string Role, string Content)>(req.Messages.Count + 1);
            var pendingToolResponses = new List<(string Name, string CallId, string Content)>();

            void FlushPendingTools()
            {
                if (pendingToolResponses.Count == 0) return;
                list.Add(("tool_user", OpenAiToolCallHelper.FormatToolResponseGroup(pendingToolResponses, dialect, _tokenizer)));
                pendingToolResponses.Clear();
            }

            foreach (var m in req.Messages)
            {
                string role = m.Role;
                string content = m.Content ?? string.Empty;
                if (string.Equals(role, "tool", StringComparison.OrdinalIgnoreCase))
                {
                    pendingToolResponses.Add((string.Empty, m.ToolCallId ?? string.Empty, content));
                    continue;
                }

                FlushPendingTools();

                if (m.ToolCalls != null && m.ToolCalls.Count > 0)
                {
                    var calls = new List<(string Name, string ArgumentsJson)>(m.ToolCalls.Count);
                    foreach (var tc in m.ToolCalls)
                    {
                        if (!string.IsNullOrEmpty(tc.Function.Name))
                            calls.Add((tc.Function.Name, tc.Function.Arguments ?? "{}"));
                    }
                    if (calls.Count > 0)
                    {
                        string formattedCalls = OpenAiToolCallHelper.FormatAssistantToolCalls(calls, dialect, _tokenizer);
                        content = string.IsNullOrWhiteSpace(content) ? formattedCalls : $"{content.TrimEnd()}\n{formattedCalls}";
                    }
                }
                list.Add((role, content));
            }
            FlushPendingTools();

            bool hasTools = false;
            if (req.Tools.HasValue)
            {
                string? tcSummary = OpenAiToolCallHelper.ExtractToolChoiceSummary(req.ToolChoice);
                string? toolSys = OpenAiToolCallHelper.BuildToolSystemPrompt(req.Tools.Value, tcSummary, dialect, _tokenizer);
                hasTools = !string.IsNullOrEmpty(toolSys);
                list = OpenAiToolCallHelper.InjectToolsIntoMessages(list, toolSys);
            }
            bool hasThinkToken = _tokenizer.TryGetTokenId("<think>", out _)
                || _tokenizer.TryGetTokenId("<|think|>", out _)
                || (_tokenizer.TryGetTokenId("<|start|>", out _) && _tokenizer.TryGetTokenId("<|channel|>", out _));
            bool thinking = effectiveEnableThinking ?? hasThinkToken;
            if (effortMode == ServeReasoningEffortMode.Draft && thinking)
            {
                list = ApplyReasoningEffortToMessages(list, effortMode);
            }
            return _tokenizer.FormatConversation(list, thinkingMode: thinking, sanitizeSystemAndTools: !hasTools);
        }
        return req.Prompt ?? string.Empty;
    }

    private string FormatMessages(IReadOnlyList<ChatMessage> messages, bool? effectiveEnableThinking, ServeReasoningEffortMode effortMode)
    {
        var list = new List<(string Role, string Content)>(messages.Count);
        foreach (var m in messages)
        {
            list.Add((m.Role, m.Content ?? string.Empty));
        }
        bool hasThinkToken = _tokenizer.TryGetTokenId("<think>", out _)
            || _tokenizer.TryGetTokenId("<|think|>", out _)
            || (_tokenizer.TryGetTokenId("<|start|>", out _) && _tokenizer.TryGetTokenId("<|channel|>", out _));
        bool thinking = effectiveEnableThinking ?? hasThinkToken;
        if (effortMode == ServeReasoningEffortMode.Draft && thinking)
        {
            list = ApplyReasoningEffortToMessages(list, effortMode);
        }
        return _tokenizer.FormatConversation(list, thinkingMode: thinking);
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;

        _cts.Cancel();
        _waitingQueue.Writer.TryComplete();
        try
        {
            _loopTask.Wait(2000);
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogDebug($"[Glacier.Serve] ContinuousBatchEngine loop task shutdown: {ex.Message}");
        }

        if (_loopTask.IsCompleted)
        {
            DisposeOwnedResources();
        }
        else
        {
            _ = _loopTask.ContinueWith(
                _ => DisposeOwnedResources(),
                CancellationToken.None,
                TaskContinuationOptions.ExecuteSynchronously,
                TaskScheduler.Default);
        }
    }

    private void DisposeOwnedResources()
    {
        _cts.Dispose();
        while (_mtpPool.TryPop(out var mtp))
        {
            mtp.Dispose();
        }
        while (_eagle3Pool.TryPop(out var e3))
        {
            e3.Dispose();
        }
        _questKvPool?.Dispose();
        _hiddenHistoryPool.Clear();
        _promptLookupProvider.Dispose();
        _runner.Dispose();
        _pool.Dispose();
        _gguf.Dispose();
    }
}
