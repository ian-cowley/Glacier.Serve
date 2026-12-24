using System;
using System.Threading.Tasks;
using Glacier.Serve.Inference.Batching;
using Xunit;

namespace Glacier.Serve.Tests;

public sealed class InferenceAdmissionControllerTests
{
    [Fact]
    public async Task AcquireAsync_EnforcesConcurrencyAndVramBudgetWithFifoRelease()
    {
        using var ctrl = new InferenceAdmissionController(new InferenceAdmissionOptions
        {
            MaxVramBudgetBytes = 1000,
            BytesPerKvToken = 10,
            MaxConcurrentRequests = 2,
            MaxQueuedRequests = 4,
            QueueTimeout = TimeSpan.FromSeconds(5),
        });

        // 60 tokens -> 600 bytes (admitted immediately)
        InferenceAdmissionLease first = await ctrl.AcquireAsync(40, 20);
        Assert.Equal(600, first.ReservedBytes);
        Assert.Equal(1, ctrl.GetSnapshot().ActiveRequests);

        // 50 tokens -> 500 bytes (600+500 > 1000, must queue!)
        Task<InferenceAdmissionLease> secondTask = ctrl.AcquireAsync(30, 20);
        await Task.Delay(30);
        Assert.False(secondTask.IsCompleted);
        Assert.Equal(1, ctrl.GetSnapshot().QueuedRequests);

        // Release first -> second wakes immediately
        first.Dispose();
        using InferenceAdmissionLease second = await secondTask.WaitAsync(TimeSpan.FromSeconds(2));
        Assert.Equal(500, second.ReservedBytes);
        Assert.Equal(1, ctrl.GetSnapshot().ActiveRequests);
        Assert.Equal(0, ctrl.GetSnapshot().QueuedRequests);
        Assert.Equal(2, ctrl.GetSnapshot().TotalAdmitted);
    }

    [Fact]
    public async Task AcquireAsync_OversizedRequest_SignalsFailover503()
    {
        using var ctrl = new InferenceAdmissionController(new InferenceAdmissionOptions
        {
            MaxVramBudgetBytes = 1000,
            BytesPerKvToken = 100,
            FailoverTargetEndpoint = "http://evo-200:8080",
        });

        InferenceOverloadedException ex = await Assert.ThrowsAsync<InferenceOverloadedException>(
            () => ctrl.AcquireAsync(10, 5));

        Assert.Equal(503, ex.StatusCode);
        Assert.Contains("evo-200", ex.Message);
        Assert.Equal(1, ctrl.GetSnapshot().TotalFailovers);
        Assert.Equal(1, ctrl.GetSnapshot().TotalRejected);
    }

    [Fact]
    public async Task AcquireAsync_QueueFullAndTimeout_Throw429()
    {
        using var ctrl = new InferenceAdmissionController(new InferenceAdmissionOptions
        {
            MaxVramBudgetBytes = 10_000,
            BytesPerKvToken = 10,
            MaxConcurrentRequests = 1,
            MaxQueuedRequests = 1,
            QueueTimeout = TimeSpan.FromMilliseconds(120),
        });

        using InferenceAdmissionLease held = await ctrl.AcquireAsync(10, 10);
        Task<InferenceAdmissionLease> queued = ctrl.AcquireAsync(10, 10);
        await Task.Delay(20);

        // Queue is full -> immediate 429
        InferenceOverloadedException fullEx = await Assert.ThrowsAsync<InferenceOverloadedException>(
            () => ctrl.AcquireAsync(10, 10));
        Assert.Equal(429, fullEx.StatusCode);

        // Queued request hits QueueTimeout -> 429
        InferenceOverloadedException timeoutEx = await Assert.ThrowsAsync<InferenceOverloadedException>(() => queued);
        Assert.Equal(429, timeoutEx.StatusCode);
    }
}
