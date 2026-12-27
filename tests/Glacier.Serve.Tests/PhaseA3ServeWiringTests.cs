using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading.Tasks;
using Glacier.Inference.Gguf;
using Glacier.Inference.Gpu;
using Glacier.Inference.Memory;
using Glacier.Serve.Inference.Batching;
using Glacier.Serve.Inference.PagedAttention;
using Glacier.Serve.Serialization;
using Xunit;

namespace Glacier.Serve.Tests;

public sealed class PhaseA3ServeWiringTests
{
    private readonly Xunit.Abstractions.ITestOutputHelper _output;
    public PhaseA3ServeWiringTests(Xunit.Abstractions.ITestOutputHelper output) => _output = output;

    [Fact]
    public void GptOss_CudaPagedRunner_CompactSwa_Tq3_Matches_ContiguousTq3()
    {
        if (!GpuContext.IsSupported) return;
        int layers = 4, dim = 128, nHeads = 16, nHeadsKv = 2, headDim = 64, ffnDim = 256, vocab = 64, swa = 128;
        string path = Path.Combine(Path.GetTempPath(), $"glacier_diag_gptoss_{Guid.NewGuid():N}.gguf");
        try
        {
            var rng = new Random(777);
            int qDim = nHeads * headDim;
            int kvDim = nHeadsKv * headDim;
            var list = new System.Collections.Generic.List<(string, ulong[], float[])>
            {
                ("token_embd.weight", [(ulong)dim, (ulong)vocab], RandF32(rng, vocab * dim, 0.2f)),
                ("output_norm.weight", [(ulong)dim], OnesF32(dim)),
                ("output.weight", [(ulong)dim, (ulong)vocab], RandF32(rng, vocab * dim, 0.2f))
            };
            for (int l = 0; l < layers; l++)
            {
                float[] sinks = new float[nHeads];
                for (int h = 0; h < nHeads; h++) sinks[h] = 2.0f + (float)(rng.NextDouble() * 8.0);
                list.Add(($"blk.{l}.attn_norm.weight", [(ulong)dim], OnesF32(dim)));
                list.Add(($"blk.{l}.attn_q.weight", [(ulong)dim, (ulong)qDim], RandF32(rng, qDim * dim, 0.12f)));
                list.Add(($"blk.{l}.attn_k.weight", [(ulong)dim, (ulong)kvDim], RandF32(rng, kvDim * dim, 0.12f)));
                list.Add(($"blk.{l}.attn_v.weight", [(ulong)dim, (ulong)kvDim], RandF32(rng, kvDim * dim, 0.12f)));
                list.Add(($"blk.{l}.attn_sinks.weight", [(ulong)nHeads], sinks));
                list.Add(($"blk.{l}.attn_output.weight", [(ulong)qDim, (ulong)dim], RandF32(rng, dim * qDim, 0.12f)));
                list.Add(($"blk.{l}.ffn_norm.weight", [(ulong)dim], OnesF32(dim)));
                list.Add(($"blk.{l}.ffn_gate.weight", [(ulong)dim, (ulong)ffnDim], RandF32(rng, ffnDim * dim, 0.12f)));
                list.Add(($"blk.{l}.ffn_up.weight", [(ulong)dim, (ulong)ffnDim], RandF32(rng, ffnDim * dim, 0.12f)));
                list.Add(($"blk.{l}.ffn_down.weight", [(ulong)ffnDim, (ulong)dim], RandF32(rng, dim * ffnDim, 0.12f)));
            }
            using (var fs = File.Create(path))
            using (var bw = new BinaryWriter(fs, Encoding.UTF8))
            {
                string[] tokens = new string[vocab];
                tokens[0] = "<unk>"; tokens[1] = "<s>"; tokens[2] = "</s>";
                for (int i = 3; i < vocab; i++) tokens[i] = ((char)('a' + (i % 26))).ToString();
                bw.Write(0x46554747u); bw.Write(3u); bw.Write((ulong)list.Count); bw.Write(15UL);
                WriteKvString(bw, "general.architecture", "gpt-oss");
                WriteKvU32(bw, "gpt-oss.block_count", (uint)layers);
                WriteKvU32(bw, "gpt-oss.embedding_length", (uint)dim);
                WriteKvU32(bw, "gpt-oss.feed_forward_length", (uint)ffnDim);
                WriteKvU32(bw, "gpt-oss.attention.head_count", (uint)nHeads);
                WriteKvU32(bw, "gpt-oss.attention.head_count_kv", (uint)nHeadsKv);
                WriteKvU32(bw, "gpt-oss.attention.key_length", (uint)headDim);
                WriteKvU32(bw, "gpt-oss.attention.value_length", (uint)headDim);
                WriteKvU32(bw, "gpt-oss.attention.sliding_window", (uint)swa);
                WriteKvU32(bw, "gpt-oss.context_length", 1024u);
                WriteKvF32(bw, "gpt-oss.attention.layer_norm_rms_epsilon", 1e-6f);
                WriteKvString(bw, "tokenizer.ggml.model", "gpt2");
                WriteKvU32(bw, "tokenizer.ggml.bos_token_id", 1u);
                WriteKvU32(bw, "tokenizer.ggml.eos_token_id", 2u);
                WriteKvStringArray(bw, "tokenizer.ggml.tokens", tokens);
                ulong offset = 0;
                foreach (var t in list)
                {
                    WriteGgufString(bw, t.Item1); bw.Write((uint)t.Item2.Length);
                    foreach (ulong d in t.Item2) bw.Write(d);
                    bw.Write((uint)GgufType.F32); bw.Write(offset);
                    offset = (offset + (ulong)t.Item3.Length * 4UL + 31UL) & ~31UL;
                }
                long pos = fs.Position; long pad = ((pos + 31L) & ~31L) - pos;
                for (long i = 0; i < pad; i++) bw.Write((byte)0);
                long dataStart = fs.Position; ulong cur = 0;
                foreach (var t in list)
                {
                    long target = dataStart + (long)cur;
                    while (fs.Position < target) bw.Write((byte)0);
                    bw.Write(MemoryMarshal.AsBytes(t.Item3.AsSpan()));
                    cur = (cur + (ulong)t.Item3.Length * 4UL + 31UL) & ~31UL;
                }
            }

            using var gguf = GgufFile.Open(path);
            using var weights = new Glacier.Inference.Model.ModelWeights(gguf);
            int[] prompt = new int[68];
            for (int i = 0; i < prompt.Length; i++) prompt[i] = 3 + (i * 5) % (vocab - 3);
            int[] decode = [4, 9, 14, 19, 24, 29];

            double Cos(float[] a, float[] b)
            {
                double dot = 0, na = 0, nb = 0;
                for (int i = 0; i < a.Length; i++) { dot += (double)a[i] * b[i]; na += (double)a[i] * a[i]; nb += (double)b[i] * b[i]; }
                return dot / (Math.Sqrt(na) * Math.Sqrt(nb) + 1e-12);
            }
            float MaxD(float[] a, float[] b) { float m = 0; for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i])); return m; }

            foreach (var prec in new[] { KvCachePrecision.Fp16, KvCachePrecision.TurboQuant3 })
            {
                float[] contigPrefill = new float[vocab];
                float[][] contigDec = new float[decode.Length][];
                using (var gpu = new GpuContext(0))
                using (var model = new Qwen2GpuModel(gpu, weights, maxSeqLen: 1024, kvPrecision: prec, allocateContiguousKvCache: true))
                {
                    model.ForwardBatch(prompt, 0, contigPrefill, computeLogits: true);
                    for (int i = 0; i < decode.Length; i++)
                    {
                        contigDec[i] = new float[vocab];
                        model.Forward(decode[i], prompt.Length + i, null, contigDec[i], computeLogits: true);
                    }
                }

                foreach (string noGraph in new[] { "0", "1" })
                {
                    string? prev = Environment.GetEnvironmentVariable("GLACIER_CUDA_NO_GRAPH");
                    Environment.SetEnvironmentVariable("GLACIER_CUDA_NO_GRAPH", noGraph == "1" ? "1" : null);
                    try
                    {
                        Assert.True(CudaPagedTransformerRunner.TryCreate(weights, totalBlocks: 256, blockSize: 16, maxSeqLen: 1024, maxBatchSize: 64, kvPrecision: prec, maxConcurrentSequences: 1, out var runner));
                        using (runner)
                        using (var pool = new PagedBlockPool(256, layers, nHeadsKv, headDim, 16, headDim, allocateHostBuffers: false, kvPrecision: runner.KvPrecision))
                        {
                            var bt = new BlockTable(pool);
                            float[] pagedPrefill = new float[vocab];
                            Assert.True(runner.ForwardPrefillChunk(prompt, 0, bt, pool, pagedPrefill, computeLogits: true));
                            var sb = new StringBuilder();
                            sb.Append($"[{prec} noGraph={noGraph}] prefill={Cos(contigPrefill, pagedPrefill):F8}({MaxD(contigPrefill, pagedPrefill):E2})");
                            for (int i = 0; i < decode.Length; i++)
                            {
                                float[] pd = new float[vocab];
                                Assert.True(runner.ForwardToken(decode[i], prompt.Length + i, bt, pool, pd, computeLogits: true));
                                double cd = Cos(contigDec[i], pd);
                                sb.Append($" | d{i}={cd:F6}({MaxD(contigDec[i], pd):E2})");
                                Assert.True(cd >= 0.99999, $"Decode[{i}] mismatch ({prec}, noGraph={noGraph}): cos={cd:F8}");
                            }
                            Assert.True(Cos(contigPrefill, pagedPrefill) >= 0.99999, $"Prefill mismatch ({prec}, noGraph={noGraph})");
                            _output.WriteLine(sb.ToString());
                        }
                    }
                    finally
                    {
                        Environment.SetEnvironmentVariable("GLACIER_CUDA_NO_GRAPH", prev);
                    }
                }
            }
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public async Task ContinuousBatchEngine_Clasp_Sage2_And_RamQuest_Wire_EndToEnd()
    {
        string path = WriteSyntheticDenseGguf(layers: 2, dim: 128, nHeads: 4, nHeadsKv: 2, headDim: 64, ffnDim: 256, vocab: 64);
        try
        {
            using var engine = new ContinuousBatchEngine(
                path,
                totalKvBlocks: 32,
                maxBatchSize: 2,
                maxSeqLen: 128,
                seed: 42,
                defaultReasoningLoopMinPeriod: 1,
                useGpu: GpuContext.IsSupported,
                prefillChunkSize: 64,
                defaultMaxReasoningTokens: 0,
                kvCachePrecision: KvCachePrecision.Fp16,
                enableSpeculativeDecoding: true,
                maxDraftTokens: 2,
                speculativeBatchThreshold: 4,
                mtpSidecarPath: null,
                maxWaitingQueueSize: 0,
                enableClasp: true,
                claspKeepLayerRatio: 0.5,
                prefillPrecision: PrefillAttentionPrecision.Sage2,
                kvTierMode: KvTierMode.RamQuest,
                eagle3SidecarPath: null,
                strixe2ColdDir: null);

            Assert.Equal(KvTierMode.RamQuest, engine.KvTierMode);
            Assert.NotNull(engine.QuestKvStats);

            if (engine.IsGpuAccelerated)
            {
                Assert.True(engine.IsClaspEnabled);
                Assert.Equal(PrefillAttentionPrecision.Sage2, engine.PrefillPrecision);
            }

            var req = new InferenceRequest
            {
                Model = "test",
                Prompt = "hello world",
                MaxTokens = 6,
                Temperature = 0.0f
            };
            var (state, stream) = await engine.EnqueueAsync(req);
            await foreach (var _ in stream) { }
            string output = await state.Completion.Task;
            Assert.NotNull(output);
            Assert.True(state.GeneratedTokens.Count > 0);

            if (engine.IsGpuAccelerated)
            {
                Assert.True(engine.SpeculativeClaspRounds > 0 || engine.SpeculativePromptLookupRounds > 0);
            }
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public async Task ContinuousBatchEngine_Eagle3Sidecar_FiresDraftRounds_OnCudaAndCpu()
    {
        const int dim = 128;
        const int vocab = 64;
        string modelPath = WriteSyntheticDenseGguf(layers: 2, dim: dim, nHeads: 4, nHeadsKv: 2, headDim: 64, ffnDim: 256, vocab: vocab);
        string sidecarPath = WriteSyntheticPeagleSidecar(dim, vocab);
        try
        {
            using var engine = new ContinuousBatchEngine(
                modelPath,
                totalKvBlocks: 32,
                maxBatchSize: 2,
                maxSeqLen: 128,
                seed: 42,
                defaultReasoningLoopMinPeriod: 1,
                useGpu: GpuContext.IsSupported,
                prefillChunkSize: 64,
                defaultMaxReasoningTokens: 0,
                kvCachePrecision: KvCachePrecision.Fp16,
                enableSpeculativeDecoding: true,
                maxDraftTokens: 2,
                speculativeBatchThreshold: 4,
                mtpSidecarPath: null,
                maxWaitingQueueSize: 0,
                enableClasp: false,
                claspKeepLayerRatio: 0.5,
                prefillPrecision: PrefillAttentionPrecision.Auto,
                kvTierMode: KvTierMode.VramOnly,
                eagle3SidecarPath: sidecarPath,
                strixe2ColdDir: null);

            Assert.True(engine.IsEagle3Enabled);

            var req = new InferenceRequest
            {
                Model = "test",
                Prompt = "abcdefghij",
                MaxTokens = 8,
                Temperature = 0.0f
            };
            var (state, stream) = await engine.EnqueueAsync(req);
            await foreach (var _ in stream) { }
            string output = await state.Completion.Task;
            Assert.NotNull(output);
            Assert.True(state.GeneratedTokens.Count > 0);
            Assert.True(
                engine.SpeculativeEagle3Rounds > 0 || engine.SpeculativePromptLookupRounds > 0,
                $"Expected P-EAGLE speculative draft rounds to fire (eagle3={engine.SpeculativeEagle3Rounds}, lookup={engine.SpeculativePromptLookupRounds}).");
        }
        finally
        {
            if (File.Exists(modelPath)) File.Delete(modelPath);
            if (File.Exists(sidecarPath)) File.Delete(sidecarPath);
        }
    }

    [Fact]
    public async Task ContinuousBatchEngine_ModesTopP_MoeSpecBudget_MtpShortlist_And_PagedGraph_Wire_EndToEnd()
    {
        string path = WriteSyntheticDenseGguf(layers: 2, dim: 128, nHeads: 4, nHeadsKv: 2, headDim: 64, ffnDim: 256, vocab: 64);
        try
        {
            using var engine = new ContinuousBatchEngine(
                path,
                totalKvBlocks: 32,
                maxBatchSize: 2,
                maxSeqLen: 128,
                seed: 42,
                defaultReasoningLoopMinPeriod: 1,
                useGpu: GpuContext.IsSupported,
                prefillChunkSize: 64,
                defaultMaxReasoningTokens: 0,
                kvCachePrecision: GpuContext.IsSupported ? KvCachePrecision.TurboQuant3 : KvCachePrecision.Fp16,
                enableSpeculativeDecoding: false,
                maxDraftTokens: 0,
                speculativeBatchThreshold: 4,
                mtpSidecarPath: null,
                maxWaitingQueueSize: 0,
                enableClasp: false,
                claspKeepLayerRatio: 0.5,
                prefillPrecision: PrefillAttentionPrecision.Auto,
                kvTierMode: KvTierMode.VramOnly,
                eagle3SidecarPath: null,
                strixe2ColdDir: null,
                modesTopP: 0.85f,
                moeSpecBudget: 12,
                mtpShortlistRows: 16);

            Assert.Equal(0.85f, engine.ModesTopP, precision: 5);
            Assert.Equal(12, engine.MoeSpecBudget);
            Assert.Equal(16, engine.MtpShortlistRows);

            var req = new InferenceRequest
            {
                Model = "test",
                Prompt = "hello world",
                MaxTokens = 6,
                Temperature = 0.0f
            };
            var (state, stream) = await engine.EnqueueAsync(req);
            await foreach (var _ in stream) { }
            string output = await state.Completion.Task;
            Assert.NotNull(output);
            Assert.True(state.GeneratedTokens.Count > 0);

            if (engine.IsGpuAccelerated)
            {
                Assert.True(engine.PagedDecodeGraphLaunches > 0, $"Expected PagedDecodeGraphLaunches > 0 on CUDA, got {engine.PagedDecodeGraphLaunches}.");
            }
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    private static string WriteSyntheticPeagleSidecar(int dim, int vocab)
    {
        string path = Path.Combine(Path.GetTempPath(), $"glacier_serve_peagle_{Guid.NewGuid():N}.gguf");
        var rng = new Random(37);
        var list = new (string Name, ulong[] Dims, float[] Data)[]
        {
            ("blk.0.nextn.fc.weight", [(ulong)(3 * dim), (ulong)dim], RandF32(rng, 3 * dim * dim, 0.1f)),
            ("blk.0.nextn.fc.bias", [(ulong)dim], RandF32(rng, dim, 0.05f)),
            ("blk.0.nextn.lm_head.weight", [(ulong)dim, (ulong)vocab], RandF32(rng, vocab * dim, 0.1f))
        };

        using var fs = File.Create(path);
        using var bw = new BinaryWriter(fs, Encoding.UTF8);
        bw.Write(0x46554747u);
        bw.Write(3u);
        bw.Write((ulong)list.Length);
        bw.Write(1UL);
        WriteKvString(bw, "general.architecture", "qwen3moe");

        ulong offset = 0;
        foreach (var t in list)
        {
            WriteGgufString(bw, t.Name);
            bw.Write((uint)t.Dims.Length);
            foreach (ulong d in t.Dims) bw.Write(d);
            bw.Write((uint)GgufType.F32);
            bw.Write(offset);
            ulong bytes = (ulong)t.Data.Length * sizeof(float);
            offset = (offset + bytes + 31UL) & ~31UL;
        }
        long pos = fs.Position;
        long pad = ((pos + 31L) & ~31L) - pos;
        for (long i = 0; i < pad; i++) bw.Write((byte)0);
        long dataStart = fs.Position;
        ulong cur = 0;
        foreach (var t in list)
        {
            long target = dataStart + (long)cur;
            while (fs.Position < target) bw.Write((byte)0);
            bw.Write(MemoryMarshal.AsBytes(t.Data.AsSpan()));
            ulong bytes = (ulong)t.Data.Length * sizeof(float);
            cur = (cur + bytes + 31UL) & ~31UL;
        }
        return path;
    }

    private static string WriteSyntheticDenseGguf(int layers, int dim, int nHeads, int nHeadsKv, int headDim, int ffnDim, int vocab)
    {
        string path = Path.Combine(Path.GetTempPath(), $"glacier_serve_a3_{Guid.NewGuid():N}.gguf");
        var rng = new Random(19);
        int qDim = nHeads * headDim;
        int kvDim = nHeadsKv * headDim;
        var list = new System.Collections.Generic.List<(string, ulong[], float[])>
        {
            ("token_embd.weight", [(ulong)dim, (ulong)vocab], RandF32(rng, vocab * dim, 0.2f)),
            ("output_norm.weight", [(ulong)dim], OnesF32(dim)),
            ("output.weight", [(ulong)dim, (ulong)vocab], RandF32(rng, vocab * dim, 0.2f))
        };
        for (int l = 0; l < layers; l++)
        {
            list.Add(($"blk.{l}.attn_norm.weight", [(ulong)dim], OnesF32(dim)));
            list.Add(($"blk.{l}.attn_q.weight", [(ulong)dim, (ulong)qDim], RandF32(rng, qDim * dim, 0.15f)));
            list.Add(($"blk.{l}.attn_k.weight", [(ulong)dim, (ulong)kvDim], RandF32(rng, kvDim * dim, 0.15f)));
            list.Add(($"blk.{l}.attn_v.weight", [(ulong)dim, (ulong)kvDim], RandF32(rng, kvDim * dim, 0.15f)));
            list.Add(($"blk.{l}.attn_output.weight", [(ulong)qDim, (ulong)dim], RandF32(rng, dim * qDim, 0.15f)));
            list.Add(($"blk.{l}.ffn_norm.weight", [(ulong)dim], OnesF32(dim)));
            list.Add(($"blk.{l}.ffn_gate.weight", [(ulong)dim, (ulong)ffnDim], RandF32(rng, ffnDim * dim, 0.15f)));
            list.Add(($"blk.{l}.ffn_up.weight", [(ulong)dim, (ulong)ffnDim], RandF32(rng, ffnDim * dim, 0.15f)));
            list.Add(($"blk.{l}.ffn_down.weight", [(ulong)ffnDim, (ulong)dim], RandF32(rng, dim * ffnDim, 0.15f)));
        }

        using var fs = File.Create(path);
        using var bw = new BinaryWriter(fs, Encoding.UTF8);

        string[] tokens = new string[vocab];
        tokens[0] = "<unk>";
        tokens[1] = "<s>";
        tokens[2] = "</s>";
        for (int i = 3; i < vocab; i++) tokens[i] = ((char)('a' + (i % 26))).ToString();

        bw.Write(0x46554747u);
        bw.Write(3u);
        bw.Write((ulong)list.Count);
        bw.Write(14UL);

        WriteKvString(bw, "general.architecture", "llama");
        WriteKvU32(bw, "llama.block_count", (uint)layers);
        WriteKvU32(bw, "llama.embedding_length", (uint)dim);
        WriteKvU32(bw, "llama.feed_forward_length", (uint)ffnDim);
        WriteKvU32(bw, "llama.attention.head_count", (uint)nHeads);
        WriteKvU32(bw, "llama.attention.head_count_kv", (uint)nHeadsKv);
        WriteKvU32(bw, "llama.attention.key_length", (uint)headDim);
        WriteKvU32(bw, "llama.attention.value_length", (uint)headDim);
        WriteKvU32(bw, "llama.context_length", 1024u);
        WriteKvF32(bw, "llama.attention.layer_norm_rms_epsilon", 1e-6f);
        WriteKvString(bw, "tokenizer.ggml.model", "gpt2");
        WriteKvU32(bw, "tokenizer.ggml.bos_token_id", 1u);
        WriteKvU32(bw, "tokenizer.ggml.eos_token_id", 2u);
        WriteKvStringArray(bw, "tokenizer.ggml.tokens", tokens);

        ulong offset = 0;
        foreach (var t in list)
        {
            WriteGgufString(bw, t.Item1);
            bw.Write((uint)t.Item2.Length);
            foreach (ulong d in t.Item2) bw.Write(d);
            bw.Write((uint)GgufType.F32);
            bw.Write(offset);
            ulong bytes = (ulong)t.Item3.Length * sizeof(float);
            offset = (offset + bytes + 31UL) & ~31UL;
        }

        long pos = fs.Position;
        long pad = ((pos + 31L) & ~31L) - pos;
        for (long i = 0; i < pad; i++) bw.Write((byte)0);

        long dataStart = fs.Position;
        ulong cur = 0;
        foreach (var t in list)
        {
            long target = dataStart + (long)cur;
            while (fs.Position < target) bw.Write((byte)0);
            bw.Write(MemoryMarshal.AsBytes(t.Item3.AsSpan()));
            ulong bytes = (ulong)t.Item3.Length * sizeof(float);
            cur = (cur + bytes + 31UL) & ~31UL;
        }
        return path;
    }

    private static void WriteGgufString(BinaryWriter bw, string s)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(s);
        bw.Write((ulong)bytes.Length);
        bw.Write(bytes);
    }
    private static void WriteKvString(BinaryWriter bw, string key, string val) { WriteGgufString(bw, key); bw.Write(8u); WriteGgufString(bw, val); }
    private static void WriteKvU32(BinaryWriter bw, string key, uint val) { WriteGgufString(bw, key); bw.Write(4u); bw.Write(val); }
    private static void WriteKvF32(BinaryWriter bw, string key, float val) { WriteGgufString(bw, key); bw.Write(6u); bw.Write(val); }
    private static void WriteKvStringArray(BinaryWriter bw, string key, string[] vals)
    {
        WriteGgufString(bw, key);
        bw.Write(9u); // ARRAY
        bw.Write(8u); // STRING element type
        bw.Write((ulong)vals.Length);
        foreach (string v in vals) WriteGgufString(bw, v);
    }
    private static float[] RandF32(Random rng, int len, float scale)
    {
        float[] a = new float[len];
        for (int i = 0; i < len; i++) a[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * scale);
        return a;
    }
    private static float[] OnesF32(int len) { float[] a = new float[len]; Array.Fill(a, 1.0f); return a; }
}
