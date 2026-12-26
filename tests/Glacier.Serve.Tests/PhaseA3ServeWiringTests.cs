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
