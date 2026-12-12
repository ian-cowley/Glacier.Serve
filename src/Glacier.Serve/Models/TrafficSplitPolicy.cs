namespace Glacier.Serve.Models;

using System;
using System.Collections.Generic;
using System.Threading;

/// <summary>
/// Thread-safe snapshot of traffic split, latency, and shadow output-divergence metrics.
/// </summary>
public sealed record TrafficSplitMetricsSnapshot(
    string PrimaryVersion,
    string? CanaryVersion,
    double CanaryPercentage,
    string? ShadowVersion,
    double ShadowPercentage,
    long PrimaryCount,
    long CanaryCount,
    long ShadowCount,
    long ShadowSuccessCount,
    long ShadowFailureCount,
    double PrimaryAvgLatencyMs,
    double CanaryAvgLatencyMs,
    double ShadowAvgLatencyMs,
    double LastShadowLatencyMs,
    double LastOutputMaxAbsDivergence,
    double MaxObservedOutputDivergence,
    long DivergenceExceedCount);

/// <summary>
/// Immutable routing specification + live atomic metrics for canary percentage routing and async shadow mirroring.
/// </summary>
public sealed class TrafficSplitPolicy
{
    private long _routeSequence;
    private long _shadowSequence;

    private long _primaryCount;
    private long _canaryCount;
    private long _shadowCount;
    private long _shadowSuccessCount;
    private long _shadowFailureCount;
    private long _primaryLatencyTicks;
    private long _canaryLatencyTicks;
    private long _shadowLatencyTicks;
    private double _lastShadowLatencyMs;
    private double _lastOutputMaxAbsDivergence;
    private double _maxObservedOutputDivergence;
    private long _divergenceExceedCount;
    private readonly Lock _metricLock = new();

    public string PrimaryVersion { get; }
    public string? CanaryVersion { get; }
    public double CanaryPercentage { get; }
    public string? ShadowVersion { get; }
    public double ShadowPercentage { get; }
    public double DivergenceTolerance { get; }

    public TrafficSplitPolicy(
        string primaryVersion,
        string? canaryVersion = null,
        double canaryPercentage = 0.0,
        string? shadowVersion = null,
        double shadowPercentage = 100.0,
        double divergenceTolerance = 1e-4)
    {
        ArgumentException.ThrowIfNullOrEmpty(primaryVersion);
        if (canaryPercentage < 0.0 || canaryPercentage > 100.0 || double.IsNaN(canaryPercentage))
            throw new ArgumentOutOfRangeException(nameof(canaryPercentage), "Canary percentage must be in [0, 100].");
        if (shadowPercentage < 0.0 || shadowPercentage > 100.0 || double.IsNaN(shadowPercentage))
            throw new ArgumentOutOfRangeException(nameof(shadowPercentage), "Shadow percentage must be in [0, 100].");
        if (divergenceTolerance < 0.0 || double.IsNaN(divergenceTolerance))
            throw new ArgumentOutOfRangeException(nameof(divergenceTolerance), "Divergence tolerance must be non-negative.");

        if (canaryPercentage > 0.0 && string.IsNullOrWhiteSpace(canaryVersion))
            throw new ArgumentException("CanaryVersion must be specified when CanaryPercentage > 0.", nameof(canaryVersion));

        PrimaryVersion = primaryVersion;
        CanaryVersion = string.IsNullOrWhiteSpace(canaryVersion) ? null : canaryVersion;
        CanaryPercentage = CanaryVersion == null ? 0.0 : canaryPercentage;
        ShadowVersion = string.IsNullOrWhiteSpace(shadowVersion) ? null : shadowVersion;
        ShadowPercentage = ShadowVersion == null ? 0.0 : shadowPercentage;
        DivergenceTolerance = divergenceTolerance;
    }

    /// <summary>
    /// Selects the serving version using deterministic stride routing across 10,000 basis points
    /// so exact canary percentages hold reliably under both unit tests and production load.
    /// </summary>
    public (string TargetVersion, bool IsCanary, bool ShouldShadow) SelectRoute()
    {
        bool isCanary = false;
        string target = PrimaryVersion;

        if (CanaryVersion != null && CanaryPercentage > 0.0)
        {
            if (CanaryPercentage >= 100.0)
            {
                isCanary = true;
                target = CanaryVersion;
            }
            else
            {
                long seq = Interlocked.Increment(ref _routeSequence) - 1;
                int basisPoints = (int)Math.Round(CanaryPercentage * 100.0);
                // Spread hits evenly using a prime step in mod 10000
                long slot = (seq * 7919L) % 10000L;
                if (slot < basisPoints)
                {
                    isCanary = true;
                    target = CanaryVersion;
                }
            }
        }

        bool shouldShadow = false;
        if (!isCanary && ShadowVersion != null && ShadowPercentage > 0.0 && !string.Equals(ShadowVersion, target, StringComparison.Ordinal))
        {
            if (ShadowPercentage >= 100.0)
            {
                shouldShadow = true;
            }
            else
            {
                long sSeq = Interlocked.Increment(ref _shadowSequence) - 1;
                int basisPoints = (int)Math.Round(ShadowPercentage * 100.0);
                long slot = (sSeq * 7919L) % 10000L;
                shouldShadow = slot < basisPoints;
            }
        }

        return (target, isCanary, shouldShadow);
    }

    internal void RecordServingOutcome(bool isCanary, double latencyMs)
    {
        long micros = (long)(latencyMs * 1000.0);
        if (isCanary)
        {
            Interlocked.Increment(ref _canaryCount);
            Interlocked.Add(ref _canaryLatencyTicks, micros);
        }
        else
        {
            Interlocked.Increment(ref _primaryCount);
            Interlocked.Add(ref _primaryLatencyTicks, micros);
        }
    }

    internal void RecordShadowSuccess(double shadowLatencyMs, IReadOnlyList<ModelTensor> primaryOutputs, IReadOnlyList<ModelTensor> shadowOutputs)
    {
        double maxDiff = ComputeMaxOutputDivergence(primaryOutputs, shadowOutputs);
        bool exceeded = maxDiff > DivergenceTolerance;

        Interlocked.Increment(ref _shadowCount);
        Interlocked.Increment(ref _shadowSuccessCount);
        Interlocked.Add(ref _shadowLatencyTicks, (long)(shadowLatencyMs * 1000.0));
        if (exceeded)
            Interlocked.Increment(ref _divergenceExceedCount);

        lock (_metricLock)
        {
            _lastShadowLatencyMs = shadowLatencyMs;
            _lastOutputMaxAbsDivergence = maxDiff;
            if (maxDiff > _maxObservedOutputDivergence)
                _maxObservedOutputDivergence = maxDiff;
        }
    }

    internal void RecordShadowFailure(double shadowLatencyMs)
    {
        Interlocked.Increment(ref _shadowCount);
        Interlocked.Increment(ref _shadowFailureCount);
        Interlocked.Add(ref _shadowLatencyTicks, (long)(shadowLatencyMs * 1000.0));
        lock (_metricLock)
        {
            _lastShadowLatencyMs = shadowLatencyMs;
        }
    }

    public TrafficSplitMetricsSnapshot GetSnapshot()
    {
        long pCount = Volatile.Read(ref _primaryCount);
        long cCount = Volatile.Read(ref _canaryCount);
        long sCount = Volatile.Read(ref _shadowCount);
        long sOk = Volatile.Read(ref _shadowSuccessCount);
        long sFail = Volatile.Read(ref _shadowFailureCount);
        long pMicros = Volatile.Read(ref _primaryLatencyTicks);
        long cMicros = Volatile.Read(ref _canaryLatencyTicks);
        long sMicros = Volatile.Read(ref _shadowLatencyTicks);
        long divExceed = Volatile.Read(ref _divergenceExceedCount);

        double lastLat;
        double lastDiv;
        double maxDiv;
        lock (_metricLock)
        {
            lastLat = _lastShadowLatencyMs;
            lastDiv = _lastOutputMaxAbsDivergence;
            maxDiv = _maxObservedOutputDivergence;
        }

        return new TrafficSplitMetricsSnapshot(
            PrimaryVersion,
            CanaryVersion,
            CanaryPercentage,
            ShadowVersion,
            ShadowPercentage,
            pCount,
            cCount,
            sCount,
            sOk,
            sFail,
            pCount > 0 ? (pMicros / 1000.0) / pCount : 0.0,
            cCount > 0 ? (cMicros / 1000.0) / cCount : 0.0,
            sCount > 0 ? (sMicros / 1000.0) / sCount : 0.0,
            lastLat,
            lastDiv,
            maxDiv,
            divExceed);
    }

    public static double ComputeMaxOutputDivergence(
        IReadOnlyList<ModelTensor> primaryOutputs,
        IReadOnlyList<ModelTensor> shadowOutputs)
    {
        if (primaryOutputs.Count != shadowOutputs.Count)
            return double.PositiveInfinity;

        double maxDiff = 0.0;
        for (int i = 0; i < primaryOutputs.Count; i++)
        {
            ModelTensor a = primaryOutputs[i];
            ModelTensor b = shadowOutputs[i];
            if (a.DataType != b.DataType || a.ElementCount != b.ElementCount || !a.ShapeSpan.SequenceEqual(b.ShapeSpan))
                return double.PositiveInfinity;

            switch (a.DataType)
            {
                case ModelDataType.FP32:
                {
                    var sa = a.AsFloatSpan();
                    var sb = b.AsFloatSpan();
                    for (int j = 0; j < sa.Length; j++)
                    {
                        double d = Math.Abs((double)sa[j] - sb[j]);
                        if (double.IsNaN(d)) return double.PositiveInfinity;
                        if (d > maxDiff) maxDiff = d;
                    }
                    break;
                }
                case ModelDataType.FP64:
                {
                    var sa = a.AsDoubleSpan();
                    var sb = b.AsDoubleSpan();
                    for (int j = 0; j < sa.Length; j++)
                    {
                        double d = Math.Abs(sa[j] - sb[j]);
                        if (double.IsNaN(d)) return double.PositiveInfinity;
                        if (d > maxDiff) maxDiff = d;
                    }
                    break;
                }
                case ModelDataType.INT32:
                {
                    var sa = a.AsInt32Span();
                    var sb = b.AsInt32Span();
                    for (int j = 0; j < sa.Length; j++)
                    {
                        double d = Math.Abs((double)sa[j] - sb[j]);
                        if (d > maxDiff) maxDiff = d;
                    }
                    break;
                }
                case ModelDataType.INT64:
                {
                    var sa = a.AsInt64Span();
                    var sb = b.AsInt64Span();
                    for (int j = 0; j < sa.Length; j++)
                    {
                        double d = Math.Abs((double)sa[j] - sb[j]);
                        if (d > maxDiff) maxDiff = d;
                    }
                    break;
                }
                case ModelDataType.INT8:
                {
                    var sa = a.AsInt8Span();
                    var sb = b.AsInt8Span();
                    for (int j = 0; j < sa.Length; j++)
                    {
                        double d = Math.Abs((double)sa[j] - sb[j]);
                        if (d > maxDiff) maxDiff = d;
                    }
                    break;
                }
                case ModelDataType.UINT8:
                {
                    var sa = a.AsUInt8Span();
                    var sb = b.AsUInt8Span();
                    for (int j = 0; j < sa.Length; j++)
                    {
                        double d = Math.Abs((double)sa[j] - sb[j]);
                        if (d > maxDiff) maxDiff = d;
                    }
                    break;
                }
                case ModelDataType.BOOL:
                {
                    var sa = a.RawData.Span;
                    var sb = b.RawData.Span;
                    for (int j = 0; j < sa.Length; j++)
                    {
                        if ((sa[j] != 0) != (sb[j] != 0))
                            maxDiff = Math.Max(maxDiff, 1.0);
                    }
                    break;
                }
                case ModelDataType.BYTES:
                {
                    var ba = a.BytesElements;
                    var bb = b.BytesElements;
                    for (int j = 0; j < ba.Count; j++)
                    {
                        if (!ba[j].Span.SequenceEqual(bb[j].Span))
                            maxDiff = Math.Max(maxDiff, 1.0);
                    }
                    break;
                }
            }
        }

        return maxDiff;
    }
}
