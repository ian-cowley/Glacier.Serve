using System;

namespace Glacier.Serve.Inference.PagedAttention;

/// <summary>
/// Raised when the underlying GPU accelerator enters a sticky device-lost or fatal driver fault state
/// (e.g. CUDA device reset, illegal memory access, or context destruction), preventing silent corrupted
/// generation and allowing HTTP/SSE endpoints to fail fast with HTTP 503 Service Unavailable.
/// </summary>
public sealed class GpuDeviceLostException : InvalidOperationException
{
    public GpuDeviceLostException(string message, Exception? innerException = null)
        : base(message, innerException)
    {
    }
}
