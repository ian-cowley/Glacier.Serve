namespace Glacier.Serve.Models;

using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Serve.Diagnostics;

public enum ModelVersionState
{
    Loading = 0,
    WarmingUp = 1,
    Ready = 2,
    Unloading = 3,
    Unloaded = 4,
    Failed = 5
}

public sealed record ModelVersionStatusSnapshot(
    string Version,
    ModelVersionState State,
    int ActiveInFlightRequests,
    long TotalRequests,
    long FailedRequests,
    string? ErrorMessage,
    ModelWarmupResult? WarmupResult);

public sealed record ModelStatusSnapshot(
    string Name,
    string? ActivePrimaryVersion,
    TrafficSplitMetricsSnapshot? TrafficMetrics,
    IReadOnlyList<ModelVersionStatusSnapshot> Versions);

public sealed record ModelInferenceResult(
    string ModelName,
    string ModelVersion,
    IReadOnlyList<ModelTensor> Outputs,
    double LatencyMs,
    bool IsCanary);

/// <summary>
/// Thread-safe multi-model, multi-version registry supporting warmup gating,
/// zero-downtime hot-swap promotion, canary percentage splitting, and async shadow mirroring.
/// </summary>
public sealed class ModelRegistry : IAsyncDisposable
{
    private sealed class VersionSlot
    {
        public string Version { get; }
        public IModelPredictor Predictor { get; }
        public ModelMetadata Metadata { get; }
        public int StateRaw; // (int)ModelVersionState
        public int ActiveInFlight;
        public long TotalRequests;
        public long FailedRequests;
        public string? ErrorMessage;
        public ModelWarmupResult? WarmupResult;
        public readonly TaskCompletionSource DrainedTcs = new(TaskCreationOptions.RunContinuationsAsynchronously);

        public VersionSlot(string version, IModelPredictor predictor)
        {
            Version = version;
            Predictor = predictor;
            Metadata = predictor.GetMetadata();
            StateRaw = (int)ModelVersionState.Loading;
        }

        public ModelVersionState State => (ModelVersionState)Volatile.Read(ref StateRaw);

        public bool TryAcquireLease()
        {
            // Spin CAS or Increment+Check pattern to guarantee zero requests enter after Unloading begins
            if (State != ModelVersionState.Ready)
                return false;

            Interlocked.Increment(ref ActiveInFlight);
            if (State != ModelVersionState.Ready)
            {
                if (Interlocked.Decrement(ref ActiveInFlight) == 0 && State == ModelVersionState.Unloading)
                    DrainedTcs.TrySetResult();
                return false;
            }
            return true;
        }

        public void ReleaseLease()
        {
            if (Interlocked.Decrement(ref ActiveInFlight) == 0 && State == ModelVersionState.Unloading)
            {
                DrainedTcs.TrySetResult();
            }
        }
    }

    private sealed class ModelEntry
    {
        public string Name { get; }
        public readonly ConcurrentDictionary<string, VersionSlot> Versions = new(StringComparer.Ordinal);
        public readonly Lock PolicyLock = new();
        private TrafficSplitPolicy? _policy;
        public readonly ConcurrentDictionary<long, Task> PendingShadows = new();
        private long _nextShadowTaskId;

        public ModelEntry(string name) => Name = name;

        public TrafficSplitPolicy? Policy
        {
            get => Volatile.Read(ref _policy);
            set => Volatile.Write(ref _policy, value);
        }

        public long RegisterShadowTask(Task task)
        {
            long id = Interlocked.Increment(ref _nextShadowTaskId);
            PendingShadows[id] = task;
            return id;
        }

        public void UnregisterShadowTask(long id) => PendingShadows.TryRemove(id, out _);
    }

    private readonly ConcurrentDictionary<string, ModelEntry> _models = new(StringComparer.Ordinal);
    private readonly ModelWarmupRunner _warmupRunner;
    private int _disposed;

    public ModelRegistry(ModelWarmupRunner? warmupRunner = null)
    {
        _warmupRunner = warmupRunner ?? new ModelWarmupRunner();
    }

    public bool IsServerLive => Volatile.Read(ref _disposed) == 0;

    public bool IsServerReady
    {
        get
        {
            if (!IsServerLive) return false;
            foreach (var entry in _models.Values)
            {
                foreach (var v in entry.Versions.Values)
                {
                    if (v.State == ModelVersionState.Ready)
                        return true;
                }
            }
            return _models.IsEmpty; // Ready even with 0 models or when at least one version is READY
        }
    }

    public async Task<ModelVersionStatusSnapshot> LoadVersionAsync(
        string modelName,
        string version,
        IModelPredictor predictor,
        ModelWarmupOptions? warmup = null,
        bool autoPromote = true,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentException.ThrowIfNullOrEmpty(modelName);
        ArgumentException.ThrowIfNullOrEmpty(version);
        ArgumentNullException.ThrowIfNull(predictor);

        ModelEntry entry = _models.GetOrAdd(modelName, static name => new ModelEntry(name));
        var slot = new VersionSlot(version, predictor);

        if (!entry.Versions.TryAdd(version, slot))
            throw new InvalidOperationException($"Model '{modelName}' version '{version}' is already registered.");

        try
        {
            if (warmup != null && warmup.Iterations > 0)
            {
                Volatile.Write(ref slot.StateRaw, (int)ModelVersionState.WarmingUp);
                ModelWarmupResult warmupResult = await _warmupRunner.RunAsync(predictor, warmup, cancellationToken).ConfigureAwait(false);
                slot.WarmupResult = warmupResult;

                if (!warmupResult.Succeeded)
                {
                    slot.ErrorMessage = warmupResult.ErrorMessage ?? "Warmup failed.";
                    Volatile.Write(ref slot.StateRaw, (int)ModelVersionState.Failed);
                    throw new InvalidOperationException($"Warmup failed for model '{modelName}' version '{version}': {slot.ErrorMessage}");
                }
            }

            Volatile.Write(ref slot.StateRaw, (int)ModelVersionState.Ready);

            lock (entry.PolicyLock)
            {
                if (autoPromote || entry.Policy == null)
                {
                    TrafficSplitPolicy? prev = entry.Policy;
                    entry.Policy = prev == null
                        ? new TrafficSplitPolicy(version)
                        : new TrafficSplitPolicy(
                            primaryVersion: version,
                            canaryVersion: prev.CanaryVersion != version ? prev.CanaryVersion : null,
                            canaryPercentage: prev.CanaryVersion != version ? prev.CanaryPercentage : 0.0,
                            shadowVersion: prev.ShadowVersion != version ? prev.ShadowVersion : null,
                            shadowPercentage: prev.ShadowVersion != version ? prev.ShadowPercentage : 0.0,
                            divergenceTolerance: prev.DivergenceTolerance);
                }
            }

            return ToVersionSnapshot(slot);
        }
        catch
        {
            if (slot.State != ModelVersionState.Ready)
            {
                Volatile.Write(ref slot.StateRaw, (int)ModelVersionState.Failed);
            }
            throw;
        }
    }

    /// <summary>
    /// Atomically promotes an already READY version to be the active primary version with zero downtime.
    /// </summary>
    public void PromoteVersion(string modelName, string version)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ModelEntry entry = GetModelEntryOrThrow(modelName);
        VersionSlot slot = GetVersionSlotOrThrow(entry, modelName, version);

        if (slot.State != ModelVersionState.Ready)
            throw new InvalidOperationException($"Cannot promote model '{modelName}' version '{version}' in state {slot.State}.");

        lock (entry.PolicyLock)
        {
            TrafficSplitPolicy? prev = entry.Policy;
            string? canary = prev?.CanaryVersion != null && !string.Equals(prev.CanaryVersion, version, StringComparison.Ordinal)
                ? prev.CanaryVersion
                : null;
            double canaryPct = canary != null ? prev!.CanaryPercentage : 0.0;

            string? shadow = prev?.ShadowVersion != null && !string.Equals(prev.ShadowVersion, version, StringComparison.Ordinal)
                ? prev.ShadowVersion
                : null;
            double shadowPct = shadow != null ? prev!.ShadowPercentage : 0.0;

            entry.Policy = new TrafficSplitPolicy(
                primaryVersion: version,
                canaryVersion: canary,
                canaryPercentage: canaryPct,
                shadowVersion: shadow,
                shadowPercentage: shadowPct,
                divergenceTolerance: prev?.DivergenceTolerance ?? 1e-4);
        }
    }

    public void SetTrafficSplitPolicy(string modelName, TrafficSplitPolicy policy)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentNullException.ThrowIfNull(policy);
        ModelEntry entry = GetModelEntryOrThrow(modelName);

        EnsureVersionReady(entry, modelName, policy.PrimaryVersion);
        if (policy.CanaryVersion != null)
            EnsureVersionReady(entry, modelName, policy.CanaryVersion);
        if (policy.ShadowVersion != null)
            EnsureVersionReady(entry, modelName, policy.ShadowVersion);

        lock (entry.PolicyLock)
        {
            entry.Policy = policy;
        }
    }

    /// <summary>
    /// Gracefully drains in-flight requests and unloads the specified model version.
    /// </summary>
    public async Task UnloadVersionAsync(
        string modelName,
        string version,
        TimeSpan? drainTimeout = null,
        CancellationToken cancellationToken = default)
    {
        ModelEntry entry = GetModelEntryOrThrow(modelName);
        VersionSlot slot = GetVersionSlotOrThrow(entry, modelName, version);

        lock (entry.PolicyLock)
        {
            if (entry.Policy != null)
            {
                var p = entry.Policy;
                if (string.Equals(p.PrimaryVersion, version, StringComparison.Ordinal))
                {
                    // Find another ready version to fail over to if available, otherwise clear policy
                    string? fallback = entry.Versions.Values
                        .FirstOrDefault(v => !string.Equals(v.Version, version, StringComparison.Ordinal) && v.State == ModelVersionState.Ready)
                        ?.Version;

                    entry.Policy = fallback != null ? new TrafficSplitPolicy(fallback) : null;
                }
                else if (string.Equals(p.CanaryVersion, version, StringComparison.Ordinal) ||
                         string.Equals(p.ShadowVersion, version, StringComparison.Ordinal))
                {
                    string? canary = string.Equals(p.CanaryVersion, version, StringComparison.Ordinal) ? null : p.CanaryVersion;
                    double canaryPct = canary != null ? p.CanaryPercentage : 0.0;
                    string? shadow = string.Equals(p.ShadowVersion, version, StringComparison.Ordinal) ? null : p.ShadowVersion;
                    double shadowPct = shadow != null ? p.ShadowPercentage : 0.0;
                    entry.Policy = new TrafficSplitPolicy(
                        p.PrimaryVersion,
                        canary,
                        canaryPct,
                        shadow,
                        shadowPct,
                        p.DivergenceTolerance);
                }
            }

            Volatile.Write(ref slot.StateRaw, (int)ModelVersionState.Unloading);
            if (Volatile.Read(ref slot.ActiveInFlight) == 0)
                slot.DrainedTcs.TrySetResult();
        }

        if (Volatile.Read(ref slot.ActiveInFlight) > 0)
        {
            if (drainTimeout.HasValue)
            {
                using var cts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
                cts.CancelAfter(drainTimeout.Value);
                try
                {
                    await slot.DrainedTcs.Task.WaitAsync(cts.Token).ConfigureAwait(false);
                }
                catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
                {
                    // Proceed with forced removal after drain timeout
                }
            }
            else
            {
                await slot.DrainedTcs.Task.WaitAsync(cancellationToken).ConfigureAwait(false);
            }
        }

        entry.Versions.TryRemove(version, out _);
        Volatile.Write(ref slot.StateRaw, (int)ModelVersionState.Unloaded);

        if (slot.Predictor is IAsyncDisposable asyncDisp)
            await asyncDisp.DisposeAsync().ConfigureAwait(false);
        else if (slot.Predictor is IDisposable disp)
            disp.Dispose();
    }

    public async Task<ModelInferenceResult> InferAsync(
        string modelName,
        string? version,
        IReadOnlyList<ModelTensor> inputs,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentException.ThrowIfNullOrEmpty(modelName);
        ArgumentNullException.ThrowIfNull(inputs);

        ModelEntry entry = GetModelEntryOrThrow(modelName);

        if (!string.IsNullOrEmpty(version))
        {
            VersionSlot explicitSlot = GetVersionSlotOrThrow(entry, modelName, version);
            return await ExecuteOnSlotAsync(modelName, explicitSlot, inputs, isCanary: false, policy: null, cancellationToken).ConfigureAwait(false);
        }

        TrafficSplitPolicy? policy = entry.Policy;
        if (policy == null)
            throw new InvalidOperationException($"Model '{modelName}' has no active promoted version.");

        var (targetVersion, isCanary, shouldShadow) = policy.SelectRoute();
        VersionSlot? targetSlot = entry.Versions.TryGetValue(targetVersion, out var foundTarget) ? foundTarget : null;
        if (targetSlot == null || targetSlot.State != ModelVersionState.Ready)
        {
            // Fallback to primary if canary just started unloading
            targetVersion = policy.PrimaryVersion;
            isCanary = false;
            targetSlot = GetVersionSlotOrThrow(entry, modelName, targetVersion);
        }

        ModelInferenceResult result = await ExecuteOnSlotAsync(modelName, targetSlot, inputs, isCanary, policy, cancellationToken).ConfigureAwait(false);

        if (shouldShadow && policy.ShadowVersion != null &&
            entry.Versions.TryGetValue(policy.ShadowVersion, out VersionSlot? shadowSlot) &&
            shadowSlot.State == ModelVersionState.Ready)
        {
            DispatchShadow(entry, shadowSlot, policy, inputs, result.Outputs);
        }

        return result;
    }

    private static async Task<ModelInferenceResult> ExecuteOnSlotAsync(
        string modelName,
        VersionSlot slot,
        IReadOnlyList<ModelTensor> inputs,
        bool isCanary,
        TrafficSplitPolicy? policy,
        CancellationToken cancellationToken)
    {
        if (!slot.TryAcquireLease())
            throw new InvalidOperationException($"Model '{modelName}' version '{slot.Version}' is not ready (state: {slot.State}).");

        long startTick = Stopwatch.GetTimestamp();
        try
        {
            Interlocked.Increment(ref slot.TotalRequests);
            IReadOnlyList<ModelTensor> outputs = await slot.Predictor.PredictAsync(inputs, cancellationToken).ConfigureAwait(false);
            double elapsedMs = Stopwatch.GetElapsedTime(startTick).TotalMilliseconds;
            policy?.RecordServingOutcome(isCanary, elapsedMs);
            return new ModelInferenceResult(modelName, slot.Version, outputs, elapsedMs, isCanary);
        }
        catch
        {
            Interlocked.Increment(ref slot.FailedRequests);
            throw;
        }
        finally
        {
            slot.ReleaseLease();
        }
    }

    private static void DispatchShadow(
        ModelEntry entry,
        VersionSlot shadowSlot,
        TrafficSplitPolicy policy,
        IReadOnlyList<ModelTensor> inputs,
        IReadOnlyList<ModelTensor> primaryOutputs)
    {
        long id = 0;
        Task shadowTask = Task.Run(async () =>
        {
            if (!shadowSlot.TryAcquireLease())
                return;

            long startTick = Stopwatch.GetTimestamp();
            try
            {
                IReadOnlyList<ModelTensor> shadowOutputs = await shadowSlot.Predictor.PredictAsync(inputs, CancellationToken.None).ConfigureAwait(false);
                double elapsedMs = Stopwatch.GetElapsedTime(startTick).TotalMilliseconds;
                policy.RecordShadowSuccess(elapsedMs, primaryOutputs, shadowOutputs);
            }
            catch (Exception ex)
            {
                double elapsedMs = Stopwatch.GetElapsedTime(startTick).TotalMilliseconds;
                policy.RecordShadowFailure(elapsedMs);
                GlacierDiagnostics.LogDebug($"[Glacier.Serve] Shadow execution failed on '{entry.Name}' v'{shadowSlot.Version}': {ex.Message}");
            }
            finally
            {
                shadowSlot.ReleaseLease();
                entry.UnregisterShadowTask(id);
            }
        });

        id = entry.RegisterShadowTask(shadowTask);
        if (shadowTask.IsCompleted)
            entry.UnregisterShadowTask(id);
    }

    public async Task WaitForPendingShadowsAsync(string? modelName = null, CancellationToken cancellationToken = default)
    {
        if (!string.IsNullOrEmpty(modelName))
        {
            if (_models.TryGetValue(modelName, out var entry))
            {
                var tasks = entry.PendingShadows.Values.ToArray();
                if (tasks.Length > 0)
                    await Task.WhenAll(tasks).WaitAsync(cancellationToken).ConfigureAwait(false);
            }
            return;
        }

        var allTasks = new List<Task>();
        foreach (var entry in _models.Values)
            allTasks.AddRange(entry.PendingShadows.Values);

        if (allTasks.Count > 0)
            await Task.WhenAll(allTasks).WaitAsync(cancellationToken).ConfigureAwait(false);
    }

    public bool TryGetModelStatus(string modelName, out ModelStatusSnapshot? snapshot)
    {
        if (!_models.TryGetValue(modelName, out var entry))
        {
            snapshot = null;
            return false;
        }

        var versions = new List<ModelVersionStatusSnapshot>(entry.Versions.Count);
        foreach (var slot in entry.Versions.Values.OrderBy(v => v.Version, StringComparer.Ordinal))
            versions.Add(ToVersionSnapshot(slot));

        TrafficSplitPolicy? policy = entry.Policy;
        snapshot = new ModelStatusSnapshot(
            entry.Name,
            policy?.PrimaryVersion,
            policy?.GetSnapshot(),
            versions);
        return true;
    }

    public bool IsModelReady(string modelName, string? version = null)
    {
        if (!_models.TryGetValue(modelName, out var entry))
            return false;

        if (!string.IsNullOrEmpty(version))
            return entry.Versions.TryGetValue(version, out var slot) && slot.State == ModelVersionState.Ready;

        TrafficSplitPolicy? policy = entry.Policy;
        if (policy != null && entry.Versions.TryGetValue(policy.PrimaryVersion, out var primary))
            return primary.State == ModelVersionState.Ready;

        return false;
    }

    public bool TryGetMetadata(string modelName, string? version, out ModelMetadata? metadata, out IReadOnlyList<string> readyVersions)
    {
        if (!_models.TryGetValue(modelName, out var entry))
        {
            metadata = null;
            readyVersions = Array.Empty<string>();
            return false;
        }

        readyVersions = entry.Versions.Values
            .Where(v => v.State == ModelVersionState.Ready)
            .Select(v => v.Version)
            .OrderBy(v => v, StringComparer.Ordinal)
            .ToArray();

        string? targetVersion = version ?? entry.Policy?.PrimaryVersion ?? readyVersions.FirstOrDefault();
        if (targetVersion != null && entry.Versions.TryGetValue(targetVersion, out var slot))
        {
            metadata = slot.Metadata;
            return true;
        }

        metadata = null;
        return false;
    }

    public TrafficSplitMetricsSnapshot? GetTrafficMetrics(string modelName)
        => _models.TryGetValue(modelName, out var entry) ? entry.Policy?.GetSnapshot() : null;

    public IReadOnlyList<string> ListModels() => _models.Keys.OrderBy(k => k, StringComparer.Ordinal).ToArray();

    private ModelEntry GetModelEntryOrThrow(string modelName)
    {
        if (!_models.TryGetValue(modelName, out var entry))
            throw new KeyNotFoundException($"Model '{modelName}' is not registered.");
        return entry;
    }

    private static VersionSlot GetVersionSlotOrThrow(ModelEntry entry, string modelName, string version)
    {
        if (!entry.Versions.TryGetValue(version, out var slot))
            throw new KeyNotFoundException($"Model '{modelName}' version '{version}' is not registered.");
        return slot;
    }

    private static void EnsureVersionReady(ModelEntry entry, string modelName, string version)
    {
        var slot = GetVersionSlotOrThrow(entry, modelName, version);
        if (slot.State != ModelVersionState.Ready)
            throw new InvalidOperationException($"Model '{modelName}' version '{version}' is not READY (state: {slot.State}).");
    }

    private static ModelVersionStatusSnapshot ToVersionSnapshot(VersionSlot slot) =>
        new(
            slot.Version,
            slot.State,
            Volatile.Read(ref slot.ActiveInFlight),
            Volatile.Read(ref slot.TotalRequests),
            Volatile.Read(ref slot.FailedRequests),
            slot.ErrorMessage,
            slot.WarmupResult);

    public async ValueTask DisposeAsync()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;

        await WaitForPendingShadowsAsync().ConfigureAwait(false);

        foreach (var entry in _models.Values)
        {
            foreach (var version in entry.Versions.Keys.ToArray())
            {
                if (entry.Versions.TryRemove(version, out var slot))
                {
                    Volatile.Write(ref slot.StateRaw, (int)ModelVersionState.Unloaded);
                    if (slot.Predictor is IAsyncDisposable ad)
                        await ad.DisposeAsync().ConfigureAwait(false);
                    else if (slot.Predictor is IDisposable d)
                        d.Dispose();
                }
            }
        }
        _models.Clear();
    }
}
