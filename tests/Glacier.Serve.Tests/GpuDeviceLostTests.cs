using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.Http;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Inference.Memory;
using Glacier.Inference.Model;
using Glacier.Serve.Inference.Batching;
using Glacier.Serve.Inference.Http;
using Glacier.Serve.Inference.PagedAttention;
using Glacier.Serve.Server;
using Xunit;

namespace Glacier.Serve.Tests;

public sealed class GpuDeviceLostTests
{
    private sealed class FaultingDeviceLostRunner : IPagedModelRunner
    {
        private readonly int _vocabSize;
        private readonly int _failOnCall;
        private int _calls;
        private int _deviceLost;
        private volatile string? _reason;

        public FaultingDeviceLostRunner(int vocabSize, int failOnCall)
        {
            _vocabSize = vocabSize;
            _failOnCall = failOnCall;
        }

        public bool IsGpuAccelerated => true;
        public string BackendName => "CUDA (Mock Faulting GPU)";
        public int VocabSize => _vocabSize;
        public int MaxSeqLen => 128;
        public int MaxBatchSize => 4;
        public bool IsDeviceLost => Volatile.Read(ref _deviceLost) != 0;
        public string? DeviceLostReason => _reason;

        private void CheckOrTrip(string op)
        {
            if (IsDeviceLost)
                throw new GpuDeviceLostException(_reason ?? "GPU device lost.");

            if (Interlocked.Increment(ref _calls) >= _failOnCall)
            {
                _reason = $"Simulated CUDA_ERROR_ILLEGAL_ADDRESS during {op}.";
                Volatile.Write(ref _deviceLost, 1);
                throw new GpuDeviceLostException(_reason);
            }
        }

        public bool ForwardToken(int token, int pos, BlockTable blockTable, PagedBlockPool pool, Span<float> logits, bool computeLogits = true)
        {
            CheckOrTrip("ForwardToken");
            if (pos == blockTable.TokenCount && !blockTable.AppendToken(out _, out _))
                return false;
            if (computeLogits && !logits.IsEmpty)
            {
                logits.Clear();
                logits[2] = 10.0f; // deterministic non-EOS token
            }
            return true;
        }

        public bool ForwardPrefillChunk(ReadOnlySpan<int> tokens, int startPos, BlockTable blockTable, PagedBlockPool pool, Span<float> logits, bool computeLogits = true)
        {
            CheckOrTrip("ForwardPrefillChunk");
            for (int i = 0; i < tokens.Length; i++)
            {
                if (startPos + i == blockTable.TokenCount && !blockTable.AppendToken(out _, out _))
                    return false;
            }
            if (computeLogits && !logits.IsEmpty)
            {
                logits.Clear();
                logits[2] = 10.0f;
            }
            return true;
        }

        public bool ForwardBatch(ReadOnlySpan<int> tokens, ReadOnlySpan<int> positions, IReadOnlyList<BlockTable> blockTables, PagedBlockPool pool, Span<float> logitsBatch, Span<bool> successFlags, bool computeLogits = true)
        {
            for (int i = 0; i < tokens.Length; i++)
            {
                successFlags[i] = ForwardToken(
                    tokens[i],
                    positions[i],
                    blockTables[i],
                    pool,
                    computeLogits ? logitsBatch.Slice(i * _vocabSize, _vocabSize) : Span<float>.Empty,
                    computeLogits);
            }
            return true;
        }

        public void Dispose() { }
    }

    private static ContinuousBatchEngine CreateEngineWithRunner(string ggufPath, IPagedModelRunner runner) =>
        new(
            ggufPath,
            totalKvBlocks: 16,
            maxBatchSize: 2,
            maxSeqLen: 64,
            seed: 42,
            defaultReasoningLoopMinPeriod: 1,
            useGpu: false,
            prefillChunkSize: 16,
            defaultMaxReasoningTokens: 0,
            kvCachePrecision: KvCachePrecision.Auto,
            enableSpeculativeDecoding: false,
            maxDraftTokens: 0,
            speculativeBatchThreshold: 1,
            mtpSidecarPath: null,
            maxWaitingQueueSize: 8,
            runnerOverride: runner);

    [Fact]
    public async Task StickyDeviceLost_FailsFastWithHttp503_AndSseErrorPayload()
    {
        string tempDir = M4aTestHelpers.CreateTempDirectory("glacier_devlost");
        string ggufPath = Path.Combine(tempDir, "tiny.gguf");
        try
        {
            string[] vocab = ["<bos>", "<eos>", "hello", "world", "test", "ok"];
            M4aTestHelpers.WriteSyntheticGguf(ggufPath, vocab, eosTokenId: 1, bosTokenId: 0);

            // 1. Non-streaming: trip GPU device-lost on first runner call -> HTTP 503 + sticky subsequent 503!
            {
                using var runner = new FaultingDeviceLostRunner(vocab.Length, failOnCall: 1);
                using var engine = CreateEngineWithRunner(ggufPath, runner);

                int port = M4aTestHelpers.GetFreeTcpPort();
                var builder = GlacierServeApp.CreateBuilder();
                builder.UsePort(port);
                using var app = builder.Build();
                app.MapOpenAiEndpoints(engine, "mock-gpu");
                await app.StartAsync();

                using var http = M4aTestHelpers.CreateHttpClient(port);
                string body = "{\"model\":\"mock-gpu\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],\"max_tokens\":8,\"stream\":false}";

                // First call triggers the GPU fault in-flight -> HTTP 503 Service Unavailable
                using var resp1 = await http.PostAsync("/v1/chat/completions", new StringContent(body, Encoding.UTF8, "application/json"));
                string json1 = await resp1.Content.ReadAsStringAsync();
                Assert.Equal(HttpStatusCode.ServiceUnavailable, resp1.StatusCode);
                Assert.Contains("gpu_device_lost", json1, StringComparison.Ordinal);
                Assert.True(engine.IsDeviceLost);

                // Second call hits the sticky latch immediately in EnqueueAsync -> HTTP 503
                using var resp2 = await http.PostAsync("/v1/chat/completions", new StringContent(body, Encoding.UTF8, "application/json"));
                string json2 = await resp2.Content.ReadAsStringAsync();
                Assert.Equal(HttpStatusCode.ServiceUnavailable, resp2.StatusCode);
                Assert.Contains("gpu_device_lost", json2, StringComparison.Ordinal);
            }

            // 2. Streaming SSE: allow prefill (call 1) to emit 1 token, then fault on decode (call 2) -> SSE error event + [DONE]
            {
                using var runner = new FaultingDeviceLostRunner(vocab.Length, failOnCall: 2);
                using var engine = CreateEngineWithRunner(ggufPath, runner);

                int port = M4aTestHelpers.GetFreeTcpPort();
                var builder = GlacierServeApp.CreateBuilder();
                builder.UsePort(port);
                using var app = builder.Build();
                app.MapOpenAiEndpoints(engine, "mock-gpu");
                await app.StartAsync();

                using var http = M4aTestHelpers.CreateHttpClient(port);
                string body = "{\"model\":\"mock-gpu\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],\"max_tokens\":8,\"stream\":true}";

                using var resp = await http.PostAsync("/v1/chat/completions", new StringContent(body, Encoding.UTF8, "application/json"));
                string sseText = await resp.Content.ReadAsStringAsync();
                Assert.Equal(HttpStatusCode.OK, resp.StatusCode);
                Assert.Contains("gpu_device_lost", sseText, StringComparison.Ordinal);
                Assert.Contains("data: [DONE]", sseText, StringComparison.Ordinal);
                Assert.True(engine.IsDeviceLost);
            }
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }
}
