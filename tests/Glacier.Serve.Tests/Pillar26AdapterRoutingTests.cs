using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.Http;
using System.Text;
using System.Threading.Tasks;
using Glacier.Inference.Model;
using Glacier.Serve.Inference.Batching;
using Glacier.Serve.Inference.Http;
using Glacier.Serve.Server;
using Xunit;

namespace Glacier.Serve.Tests;

public sealed class Pillar26AdapterRoutingTests
{
    [Fact]
    public async Task AdapterIdRouting_LruEviction_StaleCommitInvalidation_AndConflictErrors()
    {
        string tempDir = M4aTestHelpers.CreateTempDirectory("p26_adapter_id");
        try
        {
            const int dim = 16;
            const int ffnDim = 32;
            string[] vocab = ["<bos>", "<eos>", "h", "o", "<|im_start|>", "<|im_end|>", "\u010A"];
            float[] embd = new float[vocab.Length * dim];
            float[] outW = new float[vocab.Length * dim];
            embd[2 * dim + 0] = 1.0f;
            embd[6 * dim + 0] = 1.0f;
            outW[3 * dim + 0] = 10.0f;
            embd[3 * dim + 1] = 1.0f;
            outW[1 * dim + 1] = 10.0f;

            string modelPath = Path.Combine(tempDir, "base.gguf");
            M4aTestHelpers.WriteSyntheticGguf(
                modelPath, vocab, eosTokenId: 1, bosTokenId: 0,
                dim: dim, ffnDim: ffnDim, nHeads: 2, nHeadsKv: 2, layerCount: 1,
                tokenEmbeddings: embd, outputWeights: outW);

            string p1 = Path.Combine(tempDir, "repo1.bin");
            string p2 = Path.Combine(tempDir, "repo2.bin");
            string p3 = Path.Combine(tempDir, "repo3.bin");
            M4aTestHelpers.WriteSyntheticLoraBinary(p1, 1, 2, 4.0f, BuildQEntry(0, dim, 2, 1));
            M4aTestHelpers.WriteSyntheticLoraBinary(p2, 1, 2, 4.0f, BuildQEntry(0, dim, 2, 2));
            M4aTestHelpers.WriteSyntheticLoraBinary(p3, 1, 2, 4.0f, BuildQEntry(0, dim, 2, 3));

            using var engine = new ContinuousBatchEngine(modelPath, totalKvBlocks: 64, maxBatchSize: 8, maxSeqLen: 64, seed: 1, useGpu: false);
            engine.ConfigureLoraAdapterBank(capacity: 2, baseModelSha256: "base-sha-1");
            engine.LoadLoraAdapter("repo-a", p1, "base-sha-1", "commit-a1");
            engine.LoadLoraAdapter("repo-b", p2, "base-sha-1", "commit-b1");

            // Base model SHA mismatch rejected
            Assert.Throws<InvalidOperationException>(() => engine.LoadLoraAdapter("bad-base", p3, "wrong-sha", "c3"));

            int port = M4aTestHelpers.GetFreeTcpPort();
            var builder = GlacierServeApp.CreateBuilder();
            builder.UsePort(port);
            using var app = builder.Build();
            app.MapOpenAiEndpoints(engine, defaultModelName: "gemma4-e4b");
            app.MapOllamaEndpoints(engine, defaultModelName: "gemma4-e4b");
            await app.StartAsync();

            try
            {
                using var http = M4aTestHelpers.CreateHttpClient(port);

                // 1. Valid adapter_id routing with matching repo_commit_sha (including surrounding whitespace)
                using (var okResp = await http.PostAsync("/v1/chat/completions", JsonBody("""{"model":"gemma4-e4b","adapter_id":"repo-a","repo_commit_sha":"  commit-a1  ","messages":[{"role":"user","content":"h"}],"max_tokens":2,"temperature":0}""")))
                {
                    Assert.Equal(HttpStatusCode.OK, okResp.StatusCode);
                }
                Assert.True(engine.GetLoraAdapterBankStats().LastSwapMs < LoraAdapterBank.SwapLatencyGateMs);
                Assert.Equal(0, engine.GetLoraAdapterBankStats().StaleInvalidationCount);

                // 2. Hot-swap to repo-b via adapter_id
                using (var swapResp = await http.PostAsync("/v1/completions", JsonBody("""{"model":"gemma4-e4b","adapter_id":"repo-b","prompt":"h","max_tokens":2,"temperature":0}""")))
                {
                    Assert.Equal(HttpStatusCode.OK, swapResp.StatusCode);
                }

                // 3. Conflicting adapter_id and lora -> 400
                using (var conflictResp = await http.PostAsync("/v1/completions", JsonBody("""{"model":"gemma4-e4b","lora":"repo-a","adapter_id":"repo-b","prompt":"h","max_tokens":2}""")))
                {
                    Assert.Equal(HttpStatusCode.BadRequest, conflictResp.StatusCode);
                }

                // 4. Empty or colon adapter_id -> 400
                using (var badIdResp = await http.PostAsync("/v1/completions", JsonBody("""{"model":"gemma4-e4b","adapter_id":"bad:id","prompt":"h","max_tokens":2}""")))
                {
                    Assert.Equal(HttpStatusCode.BadRequest, badIdResp.StatusCode);
                }

                // 5. LRU eviction: loading repo-c evicts repo-a (repo-b was used more recently)
                engine.LoadLoraAdapter("repo-c", p3, "base-sha-1", "commit-c1");
                Assert.Equal(new[] { "repo-b", "repo-c" }, engine.GetLoadedLoraAdapters());
                Assert.Equal(1, engine.GetLoraAdapterBankStats().EvictionCount);

                // 6. Stale repo_commit_sha invalidates repo-b and returns 404
                using (var staleResp = await http.PostAsync("/v1/chat/completions", JsonBody("""{"model":"gemma4-e4b","adapter_id":"repo-b","repo_commit_sha":"commit-b2","messages":[{"role":"user","content":"h"}],"max_tokens":2}""")))
                {
                    Assert.Equal(HttpStatusCode.NotFound, staleResp.StatusCode);
                }
                Assert.Equal(new[] { "repo-c" }, engine.GetLoadedLoraAdapters());
                Assert.Equal(1, engine.GetLoraAdapterBankStats().StaleInvalidationCount);
            }
            finally
            {
                app.Stop();
            }
        }
        finally
        {
            Directory.Delete(tempDir, recursive: true);
        }
    }

    private static StringContent JsonBody(string json) => new(json, Encoding.UTF8, "application/json");

    private static List<(int Layer, string ProjName, int InDim, int OutDim, float[] A, float[] B)> BuildQEntry(int layer, int dim, int rank, int seed) =>
    [
        (layer, "attn_q", dim, dim, M4aTestHelpers.CreateDeterministicMatrix(dim * rank, 0.05f, seed), M4aTestHelpers.CreateDeterministicMatrix(rank * dim, 0.05f, seed + 10))
    ];
}
