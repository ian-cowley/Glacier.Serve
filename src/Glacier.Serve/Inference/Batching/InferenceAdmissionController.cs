using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;

namespace Glacier.Serve.Inference.Batching;

/// <summary>
/// Options controlling OOM-safe VRAM budget reservation, concurrency gating, and FIFO request queueing.
/// </summary>
public sealed class InferenceAdmissionOptions
{
    public long MaxVramBudgetBytes { get; set; } = 8L * 1024 * 1024 * 1024; // 8 GiB default
    public long BytesPerKvToken { get; set; } = 256L * 1024;               // 256 KiB/token estimate
    public int MaxConcurrentRequests { get; set; } = 8;
    public int MaxQueuedRequests { get; set; } = 64;
    public TimeSpan QueueTimeout { get; set; } = TimeSpan.FromSeconds(30);
    public string? FailoverTargetEndpoint { get; set; }
}

/// <summary>
/// Point-in-time telemetry snapshot of <see cref="InferenceAdmissionController"/>.
/// </summary>
public sealed record InferenceAdmissionSnapshot(
    int ActiveRequests,
    int QueuedRequests,
    long ReservedVramBytes,
    long AvailableVramBytes,
    long TotalAdmitted,
    long TotalRejected,
    long TotalFailovers);

/// <summary>
/// Held admission lease reserving a concurrency slot and estimated KV-cache VRAM bytes.
/// Disposing releases both atomically and wakes eligible FIFO waiters.
/// </summary>
public sealed class InferenceAdmissionLease : IDisposable
{
    private InferenceAdmissionController? _owner;
    private readonly long _reservedBytes;

    public long ReservedBytes => _reservedBytes;

    internal InferenceAdmissionLease(InferenceAdmissionController owner, long reservedBytes)
    {
        _owner = owner;
        _reservedBytes = reservedBytes;
    }

    public void Dispose()
    {
        InferenceAdmissionController? owner = Interlocked.Exchange(ref _owner, null);
        owner?.Release(_reservedBytes);
    }
}

/// <summary>
/// OOM-safe VRAM budget and concurrency admission controller with bounded FIFO queueing
/// and explicit failover signaling (<see cref="InferenceOverloadedException"/> HTTP 503/429).
/// </summary>
public sealed class InferenceAdmissionController : IDisposable
{
    private sealed class Waiter(long requiredBytes)
    {
        public long RequiredBytes { get; } = requiredBytes;
        public TaskCompletionSource<InferenceAdmissionLease> Tcs { get; } =
            new(TaskCreationOptions.RunContinuationsAsynchronously);
    }

    private readonly InferenceAdmissionOptions _options;
    private readonly Lock _lock = new();
    private readonly LinkedList<Waiter> _waiters = new();

    private int _activeRequests;
    private long _reservedVramBytes;
    private long _totalAdmitted;
    private long _totalRejected;
    private long _totalFailovers;
    private bool _disposed;

    public InferenceAdmissionOptions Options => _options;

    public InferenceAdmissionController(InferenceAdmissionOptions? options = null)
    {
        _options = options ?? new InferenceAdmissionOptions();
        if (_options.MaxVramBudgetBytes <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "MaxVramBudgetBytes must be positive.");
        if (_options.BytesPerKvToken <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "BytesPerKvToken must be positive.");
        if (_options.MaxConcurrentRequests <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "MaxConcurrentRequests must be positive.");
        if (_options.MaxQueuedRequests < 0)
            throw new ArgumentOutOfRangeException(nameof(options), "MaxQueuedRequests cannot be negative.");
        if (_options.QueueTimeout <= TimeSpan.Zero)
            throw new ArgumentOutOfRangeException(nameof(options), "QueueTimeout must be positive.");
    }

    public long EstimateRequiredVramBytes(int promptTokens, int maxOutputTokens)
    {
        long tokens = (long)Math.Max(1, promptTokens) + Math.Max(1, maxOutputTokens);
        try
        {
            return checked(tokens * _options.BytesPerKvToken);
        }
        catch (OverflowException)
        {
            return long.MaxValue;
        }
    }

    public async Task<InferenceAdmissionLease> AcquireAsync(
        int promptTokens,
        int maxOutputTokens,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        cancellationToken.ThrowIfCancellationRequested();

        long requiredBytes = EstimateRequiredVramBytes(promptTokens, maxOutputTokens);
        if (requiredBytes > _options.MaxVramBudgetBytes)
        {
            lock (_lock)
            {
                _totalFailovers++;
                _totalRejected++;
            }

            string failoverHint = string.IsNullOrWhiteSpace(_options.FailoverTargetEndpoint)
                ? string.Empty
                : $" Failover endpoint: {_options.FailoverTargetEndpoint}.";
            throw new InferenceOverloadedException(
                $"Estimated KV VRAM ({requiredBytes} bytes) exceeds local budget ({_options.MaxVramBudgetBytes} bytes).{failoverHint}",
                statusCode: 503,
                retryAfterSeconds: 5);
        }

        Waiter waiter;
        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_waiters.Count == 0 && CanAdmitUnlocked(requiredBytes))
            {
                return GrantLeaseUnlocked(requiredBytes);
            }

            if (_waiters.Count >= _options.MaxQueuedRequests)
            {
                _totalRejected++;
                throw new InferenceOverloadedException(
                    $"Admission queue is full ({_options.MaxQueuedRequests} queued requests).",
                    statusCode: 429,
                    retryAfterSeconds: 2);
            }

            waiter = new Waiter(requiredBytes);
            _waiters.AddLast(waiter);
        }

        using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        timeoutCts.CancelAfter(_options.QueueTimeout);

        try
        {
            return await waiter.Tcs.Task.WaitAsync(timeoutCts.Token).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            bool removed;
            lock (_lock)
            {
                removed = _waiters.Remove(waiter);
                if (removed && !cancellationToken.IsCancellationRequested)
                {
                    _totalRejected++;
                }
            }

            // If a lease was concurrently granted just as timeout fired, release it cleanly
            if (!removed && waiter.Tcs.Task.IsCompletedSuccessfully)
            {
                waiter.Tcs.Task.Result.Dispose();
            }

            if (cancellationToken.IsCancellationRequested)
                throw;

            throw new InferenceOverloadedException(
                $"Timed out waiting for VRAM/concurrency admission after {_options.QueueTimeout.TotalSeconds:0.#}s.",
                statusCode: 429,
                retryAfterSeconds: 2);
        }
    }

    public InferenceAdmissionSnapshot GetSnapshot()
    {
        lock (_lock)
        {
            return new InferenceAdmissionSnapshot(
                ActiveRequests: _activeRequests,
                QueuedRequests: _waiters.Count,
                ReservedVramBytes: _reservedVramBytes,
                AvailableVramBytes: Math.Max(0L, _options.MaxVramBudgetBytes - _reservedVramBytes),
                TotalAdmitted: _totalAdmitted,
                TotalRejected: _totalRejected,
                TotalFailovers: _totalFailovers);
        }
    }

    internal void Release(long reservedBytes)
    {
        List<Waiter>? admittedWaiters = null;
        List<InferenceAdmissionLease>? admittedLeases = null;

        lock (_lock)
        {
            if (_activeRequests > 0) _activeRequests--;
            _reservedVramBytes = Math.Max(0L, _reservedVramBytes - reservedBytes);

            // Walk FIFO waiters and admit head-of-line requests that fit available slots & VRAM
            LinkedListNode<Waiter>? node = _waiters.First;
            while (node is not null && _activeRequests < _options.MaxConcurrentRequests)
            {
                LinkedListNode<Waiter>? next = node.Next;
                Waiter w = node.Value;
                if (CanAdmitUnlocked(w.RequiredBytes))
                {
                    _waiters.Remove(node);
                    InferenceAdmissionLease lease = GrantLeaseUnlocked(w.RequiredBytes);
                    admittedWaiters ??= [];
                    admittedLeases ??= [];
                    admittedWaiters.Add(w);
                    admittedLeases.Add(lease);
                }
                else
                {
                    // Preserve strict FIFO fairness so large requests are not starved by tiny ones
                    break;
                }
                node = next;
            }
        }

        if (admittedWaiters is not null && admittedLeases is not null)
        {
            for (int i = 0; i < admittedWaiters.Count; i++)
            {
                if (!admittedWaiters[i].Tcs.TrySetResult(admittedLeases[i]))
                {
                    admittedLeases[i].Dispose();
                }
            }
        }
    }

    private bool CanAdmitUnlocked(long requiredBytes) =>
        _activeRequests < _options.MaxConcurrentRequests &&
        _reservedVramBytes + requiredBytes <= _options.MaxVramBudgetBytes;

    private InferenceAdmissionLease GrantLeaseUnlocked(long requiredBytes)
    {
        _activeRequests++;
        _reservedVramBytes += requiredBytes;
        _totalAdmitted++;
        return new InferenceAdmissionLease(this, requiredBytes);
    }

    public void Dispose()
    {
        List<Waiter> cancelled;
        lock (_lock)
        {
            if (_disposed) return;
            _disposed = true;
            cancelled = new List<Waiter>(_waiters);
            _waiters.Clear();
        }

        foreach (Waiter w in cancelled)
        {
            w.Tcs.TrySetCanceled();
        }
    }
}
