using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Threading.Tasks;
using Glacier.Inference.Memory;
using Glacier.Inference.Quant;

namespace Glacier.Serve.Inference.PagedAttention;

/// <summary>
/// Hardware-accelerated PagedAttention kernel.
/// Computes Multi-Head and Grouped Query Attention (GQA) across non-contiguous physical
/// memory blocks stored in PagedBlockPool, supporting <see cref="KvCachePrecision.Fp32"/>,
/// <see cref="KvCachePrecision.Fp16"/>, <see cref="KvCachePrecision.Fp8"/>,
/// <see cref="KvCachePrecision.Q8_0"/>, and <see cref="KvCachePrecision.Q4_0"/>.
/// </summary>
public static unsafe class PagedAttentionKernel
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ComputeAttention(
        int stageLayer,
        int modelLayer,
        int pos,
        float* qBase,
        float* outBase,
        BlockTable blockTable,
        PagedBlockPool pool,
        int nHeads,
        int nHeadsKv,
        int headDim,
        int vHeadDim,
        float attnScale,
        float* headScores,
        int maxSeqLen,
        float? sinkLogit = null)
    {
        if (maxSeqLen <= 0)
            throw new ArgumentOutOfRangeException(nameof(maxSeqLen), maxSeqLen, "maxSeqLen must be positive.");
        if (pos < 0 || pos >= maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(pos), pos, $"Token position {pos} exceeds valid sequence range [0, {maxSeqLen - 1}].");
        if (blockTable.TokenCount > maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(blockTable), blockTable.TokenCount, $"BlockTable token count {blockTable.TokenCount} exceeds maxSeqLen {maxSeqLen}.");

        int totalTokens = Math.Min(blockTable.TokenCount, pos + 1);
        if (totalTokens == 0) return;

        int groupSize = nHeads / nHeadsKv;
        int blockSize = pool.BlockSize;
        int blockCount = (totalTokens + blockSize - 1) / blockSize;
        KvCachePrecision precision = pool.Precision;

        pool.EnsureHostAccess(requireFp32: precision == KvCachePrecision.Fp32);

        int[] rentedBlockIds = ArrayPool<int>.Shared.Rent(blockCount);
        blockTable.AsSpan().Slice(0, blockCount).CopyTo(rentedBlockIds);

        try
        {
            if (precision != KvCachePrecision.Fp32)
            {
                ComputeAttentionQuantized(
                    stageLayer,
                    qBase,
                    outBase,
                    rentedBlockIds,
                    pool,
                    precision,
                    nHeads,
                    groupSize,
                    headDim,
                    vHeadDim,
                    attnScale,
                    headScores,
                    maxSeqLen,
                    totalTokens,
                    blockSize,
                    blockCount,
                    sinkLogit);
                return;
            }

            if (Vector512.IsHardwareAccelerated && headDim == 128 && vHeadDim == 128 && groupSize >= 2 && (groupSize & 1) == 0)
            {
                int pairCount = groupSize >> 1;
                int totalPairs = nHeadsKv * pairCount;
                Parallel.For(0, totalPairs, pairIdx =>
                {
                    fixed (int* pBlockIds = rentedBlockIds)
                    {
                        int hKv = pairIdx / pairCount;
                        int h0 = hKv * groupSize + (pairIdx % pairCount) * 2;
                        ComputePairAvx512Dim128(
                            stageLayer,
                            h0,
                            hKv,
                            qBase,
                            outBase,
                            pBlockIds,
                            pool,
                            attnScale,
                            headScores,
                            maxSeqLen,
                            totalTokens,
                            blockSize,
                            blockCount,
                            sinkLogit);
                    }
                });
                return;
            }

            Parallel.For(0, nHeads, h =>
            {
                fixed (int* pBlockIds = rentedBlockIds)
                {
                    ComputeSingleHeadFp32(
                        stageLayer,
                        h,
                        h / groupSize,
                        qBase,
                        outBase,
                        pBlockIds,
                        pool,
                        headDim,
                        vHeadDim,
                        attnScale,
                        headScores,
                        maxSeqLen,
                        totalTokens,
                        blockSize,
                        blockCount,
                        sinkLogit);
                }
            });
        }
        finally
        {
            ArrayPool<int>.Shared.Return(rentedBlockIds);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ComputePairAvx512Dim128(
        int stageLayer,
        int h0,
        int hKv,
        float* qBase,
        float* outBase,
        int* blockIds,
        PagedBlockPool pool,
        float attnScale,
        float* headScores,
        int maxSeqLen,
        int totalTokens,
        int blockSize,
        int blockCount,
        float? sinkLogit)
    {
        float* q0 = qBase + h0 * 128;
        float* q1 = q0 + 128;
        float* scores0 = headScores + (long)h0 * maxSeqLen;
        float* scores1 = scores0 + maxSeqLen;

        // Pin both 128-dim query vectors into 16 ZMM registers so K vectors load once for the pair
        var q0_0 = Vector512.Load(q0);
        var q0_1 = Vector512.Load(q0 + 16);
        var q0_2 = Vector512.Load(q0 + 32);
        var q0_3 = Vector512.Load(q0 + 48);
        var q0_4 = Vector512.Load(q0 + 64);
        var q0_5 = Vector512.Load(q0 + 80);
        var q0_6 = Vector512.Load(q0 + 96);
        var q0_7 = Vector512.Load(q0 + 112);

        var q1_0 = Vector512.Load(q1);
        var q1_1 = Vector512.Load(q1 + 16);
        var q1_2 = Vector512.Load(q1 + 32);
        var q1_3 = Vector512.Load(q1 + 48);
        var q1_4 = Vector512.Load(q1 + 64);
        var q1_5 = Vector512.Load(q1 + 80);
        var q1_6 = Vector512.Load(q1 + 96);
        var q1_7 = Vector512.Load(q1 + 112);

        for (int b = 0; b < blockCount; b++)
        {
            int pBlockId = blockIds[b];
            int baseTokenIdx = b * blockSize;
            int tokensInBlock = Math.Min(blockSize, totalTokens - baseTokenIdx);
            float* kPtr = (float*)pool.GetKeyBlockBasePtrUnchecked(pBlockId, stageLayer, hKv);

            for (int t = 0; t < tokensInBlock; t++, kPtr += 128)
            {
                var k0 = Vector512.Load(kPtr);
                var k1 = Vector512.Load(kPtr + 16);
                var k2 = Vector512.Load(kPtr + 32);
                var k3 = Vector512.Load(kPtr + 48);
                var k4 = Vector512.Load(kPtr + 64);
                var k5 = Vector512.Load(kPtr + 80);
                var k6 = Vector512.Load(kPtr + 96);
                var k7 = Vector512.Load(kPtr + 112);

                var s0a = Vector512.Multiply(q0_0, k0);
                var s0b = Vector512.Multiply(q0_1, k1);
                var s1a = Vector512.Multiply(q1_0, k0);
                var s1b = Vector512.Multiply(q1_1, k1);

                s0a = Vector512.FusedMultiplyAdd(q0_2, k2, s0a);
                s0b = Vector512.FusedMultiplyAdd(q0_3, k3, s0b);
                s1a = Vector512.FusedMultiplyAdd(q1_2, k2, s1a);
                s1b = Vector512.FusedMultiplyAdd(q1_3, k3, s1b);

                s0a = Vector512.FusedMultiplyAdd(q0_4, k4, s0a);
                s0b = Vector512.FusedMultiplyAdd(q0_5, k5, s0b);
                s1a = Vector512.FusedMultiplyAdd(q1_4, k4, s1a);
                s1b = Vector512.FusedMultiplyAdd(q1_5, k5, s1b);

                s0a = Vector512.FusedMultiplyAdd(q0_6, k6, s0a);
                s0b = Vector512.FusedMultiplyAdd(q0_7, k7, s0b);
                s1a = Vector512.FusedMultiplyAdd(q1_6, k6, s1a);
                s1b = Vector512.FusedMultiplyAdd(q1_7, k7, s1b);

                int tokIdx = baseTokenIdx + t;
                scores0[tokIdx] = Vector512.Sum(s0a + s0b) * attnScale;
                scores1[tokIdx] = Vector512.Sum(s1a + s1b) * attnScale;
            }
        }

        QuantKernels.Softmax(scores0, totalTokens, sinkLogit);
        QuantKernels.Softmax(scores1, totalTokens, sinkLogit);

        var out0_0 = Vector512<float>.Zero;
        var out0_1 = Vector512<float>.Zero;
        var out0_2 = Vector512<float>.Zero;
        var out0_3 = Vector512<float>.Zero;
        var out0_4 = Vector512<float>.Zero;
        var out0_5 = Vector512<float>.Zero;
        var out0_6 = Vector512<float>.Zero;
        var out0_7 = Vector512<float>.Zero;

        var out1_0 = Vector512<float>.Zero;
        var out1_1 = Vector512<float>.Zero;
        var out1_2 = Vector512<float>.Zero;
        var out1_3 = Vector512<float>.Zero;
        var out1_4 = Vector512<float>.Zero;
        var out1_5 = Vector512<float>.Zero;
        var out1_6 = Vector512<float>.Zero;
        var out1_7 = Vector512<float>.Zero;

        for (int b = 0; b < blockCount; b++)
        {
            int pBlockId = blockIds[b];
            int baseTokenIdx = b * blockSize;
            int tokensInBlock = Math.Min(blockSize, totalTokens - baseTokenIdx);
            float* vPtr = (float*)pool.GetValueBlockBasePtrUnchecked(pBlockId, stageLayer, hKv);

            for (int t = 0; t < tokensInBlock; t++, vPtr += 128)
            {
                int tokIdx = baseTokenIdx + t;
                var vw0 = Vector512.Create(scores0[tokIdx]);
                var vw1 = Vector512.Create(scores1[tokIdx]);

                var v0 = Vector512.Load(vPtr);
                var v1 = Vector512.Load(vPtr + 16);
                out0_0 = Vector512.FusedMultiplyAdd(vw0, v0, out0_0);
                out1_0 = Vector512.FusedMultiplyAdd(vw1, v0, out1_0);
                out0_1 = Vector512.FusedMultiplyAdd(vw0, v1, out0_1);
                out1_1 = Vector512.FusedMultiplyAdd(vw1, v1, out1_1);

                var v2 = Vector512.Load(vPtr + 32);
                var v3 = Vector512.Load(vPtr + 48);
                out0_2 = Vector512.FusedMultiplyAdd(vw0, v2, out0_2);
                out1_2 = Vector512.FusedMultiplyAdd(vw1, v2, out1_2);
                out0_3 = Vector512.FusedMultiplyAdd(vw0, v3, out0_3);
                out1_3 = Vector512.FusedMultiplyAdd(vw1, v3, out1_3);

                var v4 = Vector512.Load(vPtr + 64);
                var v5 = Vector512.Load(vPtr + 80);
                out0_4 = Vector512.FusedMultiplyAdd(vw0, v4, out0_4);
                out1_4 = Vector512.FusedMultiplyAdd(vw1, v4, out1_4);
                out0_5 = Vector512.FusedMultiplyAdd(vw0, v5, out0_5);
                out1_5 = Vector512.FusedMultiplyAdd(vw1, v5, out1_5);

                var v6 = Vector512.Load(vPtr + 96);
                var v7 = Vector512.Load(vPtr + 112);
                out0_6 = Vector512.FusedMultiplyAdd(vw0, v6, out0_6);
                out1_6 = Vector512.FusedMultiplyAdd(vw1, v6, out1_6);
                out0_7 = Vector512.FusedMultiplyAdd(vw0, v7, out0_7);
                out1_7 = Vector512.FusedMultiplyAdd(vw1, v7, out1_7);
            }
        }

        float* out0 = outBase + h0 * 128;
        out0_0.Store(out0);
        out0_1.Store(out0 + 16);
        out0_2.Store(out0 + 32);
        out0_3.Store(out0 + 48);
        out0_4.Store(out0 + 64);
        out0_5.Store(out0 + 80);
        out0_6.Store(out0 + 96);
        out0_7.Store(out0 + 112);

        float* out1 = out0 + 128;
        out1_0.Store(out1);
        out1_1.Store(out1 + 16);
        out1_2.Store(out1 + 32);
        out1_3.Store(out1 + 48);
        out1_4.Store(out1 + 64);
        out1_5.Store(out1 + 80);
        out1_6.Store(out1 + 96);
        out1_7.Store(out1 + 112);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ComputeSingleHeadFp32(
        int stageLayer,
        int h,
        int hKv,
        float* qBase,
        float* outBase,
        int* blockIds,
        PagedBlockPool pool,
        int headDim,
        int vHeadDim,
        float attnScale,
        float* headScores,
        int maxSeqLen,
        int totalTokens,
        int blockSize,
        int blockCount,
        float? sinkLogit)
    {
        float* qHead = qBase + h * headDim;
        float* scores = headScores + (long)h * maxSeqLen;

        // 1. Block-by-block Q * K^T dot products with hoisted block base pointers
        for (int b = 0; b < blockCount; b++)
        {
            int pBlockId = blockIds[b];
            int baseTokenIdx = b * blockSize;
            int tokensInBlock = Math.Min(blockSize, totalTokens - baseTokenIdx);
            float* kPast = (float*)pool.GetKeyBlockBasePtrUnchecked(pBlockId, stageLayer, hKv);

            for (int t = 0; t < tokensInBlock; t++, kPast += headDim)
            {
                float dot = QuantKernels.VecDotF32(qHead, kPast, headDim);
                scores[baseTokenIdx + t] = dot * attnScale;
            }
        }

        // 2. Softmax over all valid tokens in the sequence
        QuantKernels.Softmax(scores, totalTokens, sinkLogit);

        // 3. Block-by-block Value aggregation: Hoard accumulators in CPU registers
        float* outHead = outBase + h * vHeadDim;

        if (Vector512.IsHardwareAccelerated && vHeadDim == 128)
        {
            var acc0 = Vector512<float>.Zero;
            var acc1 = Vector512<float>.Zero;
            var acc2 = Vector512<float>.Zero;
            var acc3 = Vector512<float>.Zero;
            var acc4 = Vector512<float>.Zero;
            var acc5 = Vector512<float>.Zero;
            var acc6 = Vector512<float>.Zero;
            var acc7 = Vector512<float>.Zero;

            for (int b = 0; b < blockCount; b++)
            {
                int pBlockId = blockIds[b];
                int baseTokenIdx = b * blockSize;
                int tokensInBlock = Math.Min(blockSize, totalTokens - baseTokenIdx);
                float* vPast = (float*)pool.GetValueBlockBasePtrUnchecked(pBlockId, stageLayer, hKv);

                for (int t = 0; t < tokensInBlock; t++, vPast += 128)
                {
                    var vw = Vector512.Create(scores[baseTokenIdx + t]);
                    acc0 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(vPast), acc0);
                    acc1 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(vPast + 16), acc1);
                    acc2 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(vPast + 32), acc2);
                    acc3 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(vPast + 48), acc3);
                    acc4 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(vPast + 64), acc4);
                    acc5 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(vPast + 80), acc5);
                    acc6 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(vPast + 96), acc6);
                    acc7 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(vPast + 112), acc7);
                }
            }

            acc0.Store(outHead);
            acc1.Store(outHead + 16);
            acc2.Store(outHead + 32);
            acc3.Store(outHead + 48);
            acc4.Store(outHead + 64);
            acc5.Store(outHead + 80);
            acc6.Store(outHead + 96);
            acc7.Store(outHead + 112);
        }
        else if (Vector512.IsHardwareAccelerated && vHeadDim == 64)
        {
            var acc0 = Vector512<float>.Zero;
            var acc1 = Vector512<float>.Zero;
            var acc2 = Vector512<float>.Zero;
            var acc3 = Vector512<float>.Zero;

            for (int b = 0; b < blockCount; b++)
            {
                int pBlockId = blockIds[b];
                int baseTokenIdx = b * blockSize;
                int tokensInBlock = Math.Min(blockSize, totalTokens - baseTokenIdx);
                float* vPast = (float*)pool.GetValueBlockBasePtrUnchecked(pBlockId, stageLayer, hKv);

                for (int t = 0; t < tokensInBlock; t++, vPast += 64)
                {
                    var vw = Vector512.Create(scores[baseTokenIdx + t]);
                    acc0 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(vPast), acc0);
                    acc1 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(vPast + 16), acc1);
                    acc2 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(vPast + 32), acc2);
                    acc3 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(vPast + 48), acc3);
                }
            }

            acc0.Store(outHead);
            acc1.Store(outHead + 16);
            acc2.Store(outHead + 32);
            acc3.Store(outHead + 48);
        }
        else if (Vector512.IsHardwareAccelerated && vHeadDim == 256)
        {
            var acc0 = Vector512<float>.Zero;
            var acc1 = Vector512<float>.Zero;
            var acc2 = Vector512<float>.Zero;
            var acc3 = Vector512<float>.Zero;
            var acc4 = Vector512<float>.Zero;
            var acc5 = Vector512<float>.Zero;
            var acc6 = Vector512<float>.Zero;
            var acc7 = Vector512<float>.Zero;
            var acc8 = Vector512<float>.Zero;
            var acc9 = Vector512<float>.Zero;
            var acc10 = Vector512<float>.Zero;
            var acc11 = Vector512<float>.Zero;
            var acc12 = Vector512<float>.Zero;
            var acc13 = Vector512<float>.Zero;
            var acc14 = Vector512<float>.Zero;
            var acc15 = Vector512<float>.Zero;

            for (int b = 0; b < blockCount; b++)
            {
                int pBlockId = blockIds[b];
                int baseTokenIdx = b * blockSize;
                int tokensInBlock = Math.Min(blockSize, totalTokens - baseTokenIdx);
                float* vPast = (float*)pool.GetValueBlockBasePtrUnchecked(pBlockId, stageLayer, hKv);

                for (int t = 0; t < tokensInBlock; t++, vPast += 256)
                {
                    var vw = Vector512.Create(scores[baseTokenIdx + t]);
                    acc0 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(vPast), acc0);
                    acc1 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(vPast + 16), acc1);
                    acc2 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(vPast + 32), acc2);
                    acc3 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(vPast + 48), acc3);
                    acc4 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(vPast + 64), acc4);
                    acc5 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(vPast + 80), acc5);
                    acc6 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(vPast + 96), acc6);
                    acc7 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(vPast + 112), acc7);
                    acc8 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(vPast + 128), acc8);
                    acc9 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(vPast + 144), acc9);
                    acc10 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(vPast + 160), acc10);
                    acc11 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(vPast + 176), acc11);
                    acc12 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(vPast + 192), acc12);
                    acc13 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(vPast + 208), acc13);
                    acc14 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(vPast + 224), acc14);
                    acc15 = Vector512.FusedMultiplyAdd(vw, Vector512.Load(vPast + 240), acc15);
                }
            }

            acc0.Store(outHead);
            acc1.Store(outHead + 16);
            acc2.Store(outHead + 32);
            acc3.Store(outHead + 48);
            acc4.Store(outHead + 64);
            acc5.Store(outHead + 80);
            acc6.Store(outHead + 96);
            acc7.Store(outHead + 112);
            acc8.Store(outHead + 128);
            acc9.Store(outHead + 144);
            acc10.Store(outHead + 160);
            acc11.Store(outHead + 176);
            acc12.Store(outHead + 192);
            acc13.Store(outHead + 208);
            acc14.Store(outHead + 224);
            acc15.Store(outHead + 240);
        }
        else if (Vector256.IsHardwareAccelerated && vHeadDim == 64)
        {
            var acc0 = Vector256<float>.Zero;
            var acc1 = Vector256<float>.Zero;
            var acc2 = Vector256<float>.Zero;
            var acc3 = Vector256<float>.Zero;
            var acc4 = Vector256<float>.Zero;
            var acc5 = Vector256<float>.Zero;
            var acc6 = Vector256<float>.Zero;
            var acc7 = Vector256<float>.Zero;

            for (int b = 0; b < blockCount; b++)
            {
                int pBlockId = blockIds[b];
                int baseTokenIdx = b * blockSize;
                int tokensInBlock = Math.Min(blockSize, totalTokens - baseTokenIdx);
                float* vPast = (float*)pool.GetValueBlockBasePtrUnchecked(pBlockId, stageLayer, hKv);

                for (int t = 0; t < tokensInBlock; t++, vPast += 64)
                {
                    var vw = Vector256.Create(scores[baseTokenIdx + t]);
                    acc0 = Vector256.FusedMultiplyAdd(vw, Vector256.Load(vPast), acc0);
                    acc1 = Vector256.FusedMultiplyAdd(vw, Vector256.Load(vPast + 8), acc1);
                    acc2 = Vector256.FusedMultiplyAdd(vw, Vector256.Load(vPast + 16), acc2);
                    acc3 = Vector256.FusedMultiplyAdd(vw, Vector256.Load(vPast + 24), acc3);
                    acc4 = Vector256.FusedMultiplyAdd(vw, Vector256.Load(vPast + 32), acc4);
                    acc5 = Vector256.FusedMultiplyAdd(vw, Vector256.Load(vPast + 40), acc5);
                    acc6 = Vector256.FusedMultiplyAdd(vw, Vector256.Load(vPast + 48), acc6);
                    acc7 = Vector256.FusedMultiplyAdd(vw, Vector256.Load(vPast + 56), acc7);
                }
            }

            acc0.Store(outHead);
            acc1.Store(outHead + 8);
            acc2.Store(outHead + 16);
            acc3.Store(outHead + 24);
            acc4.Store(outHead + 32);
            acc5.Store(outHead + 40);
            acc6.Store(outHead + 48);
            acc7.Store(outHead + 56);
        }
        else if (Vector256.IsHardwareAccelerated && vHeadDim == 128)
        {
            var acc0 = Vector256<float>.Zero;
            var acc1 = Vector256<float>.Zero;
            var acc2 = Vector256<float>.Zero;
            var acc3 = Vector256<float>.Zero;
            var acc4 = Vector256<float>.Zero;
            var acc5 = Vector256<float>.Zero;
            var acc6 = Vector256<float>.Zero;
            var acc7 = Vector256<float>.Zero;
            var acc8 = Vector256<float>.Zero;
            var acc9 = Vector256<float>.Zero;
            var acc10 = Vector256<float>.Zero;
            var acc11 = Vector256<float>.Zero;
            var acc12 = Vector256<float>.Zero;
            var acc13 = Vector256<float>.Zero;
            var acc14 = Vector256<float>.Zero;
            var acc15 = Vector256<float>.Zero;

            for (int b = 0; b < blockCount; b++)
            {
                int pBlockId = blockIds[b];
                int baseTokenIdx = b * blockSize;
                int tokensInBlock = Math.Min(blockSize, totalTokens - baseTokenIdx);
                float* vPast = (float*)pool.GetValueBlockBasePtrUnchecked(pBlockId, stageLayer, hKv);

                for (int t = 0; t < tokensInBlock; t++, vPast += 128)
                {
                    var vw = Vector256.Create(scores[baseTokenIdx + t]);
                    acc0 = Vector256.FusedMultiplyAdd(vw, Vector256.Load(vPast), acc0);
                    acc1 = Vector256.FusedMultiplyAdd(vw, Vector256.Load(vPast + 8), acc1);
                    acc2 = Vector256.FusedMultiplyAdd(vw, Vector256.Load(vPast + 16), acc2);
                    acc3 = Vector256.FusedMultiplyAdd(vw, Vector256.Load(vPast + 24), acc3);
                    acc4 = Vector256.FusedMultiplyAdd(vw, Vector256.Load(vPast + 32), acc4);
                    acc5 = Vector256.FusedMultiplyAdd(vw, Vector256.Load(vPast + 40), acc5);
                    acc6 = Vector256.FusedMultiplyAdd(vw, Vector256.Load(vPast + 48), acc6);
                    acc7 = Vector256.FusedMultiplyAdd(vw, Vector256.Load(vPast + 56), acc7);
                    acc8 = Vector256.FusedMultiplyAdd(vw, Vector256.Load(vPast + 64), acc8);
                    acc9 = Vector256.FusedMultiplyAdd(vw, Vector256.Load(vPast + 72), acc9);
                    acc10 = Vector256.FusedMultiplyAdd(vw, Vector256.Load(vPast + 80), acc10);
                    acc11 = Vector256.FusedMultiplyAdd(vw, Vector256.Load(vPast + 88), acc11);
                    acc12 = Vector256.FusedMultiplyAdd(vw, Vector256.Load(vPast + 96), acc12);
                    acc13 = Vector256.FusedMultiplyAdd(vw, Vector256.Load(vPast + 104), acc13);
                    acc14 = Vector256.FusedMultiplyAdd(vw, Vector256.Load(vPast + 112), acc14);
                    acc15 = Vector256.FusedMultiplyAdd(vw, Vector256.Load(vPast + 120), acc15);
                }
            }

            acc0.Store(outHead);
            acc1.Store(outHead + 8);
            acc2.Store(outHead + 16);
            acc3.Store(outHead + 24);
            acc4.Store(outHead + 32);
            acc5.Store(outHead + 40);
            acc6.Store(outHead + 48);
            acc7.Store(outHead + 56);
            acc8.Store(outHead + 64);
            acc9.Store(outHead + 72);
            acc10.Store(outHead + 80);
            acc11.Store(outHead + 88);
            acc12.Store(outHead + 96);
            acc13.Store(outHead + 104);
            acc14.Store(outHead + 112);
            acc15.Store(outHead + 120);
        }
        else
        {
            new Span<float>(outHead, vHeadDim).Clear();

            for (int b = 0; b < blockCount; b++)
            {
                int pBlockId = blockIds[b];
                int baseTokenIdx = b * blockSize;
                int tokensInBlock = Math.Min(blockSize, totalTokens - baseTokenIdx);
                float* vPast = (float*)pool.GetValueBlockBasePtrUnchecked(pBlockId, stageLayer, hKv);

                for (int t = 0; t < tokensInBlock; t++, vPast += vHeadDim)
                {
                    float w = scores[baseTokenIdx + t];

                    int d = 0;
                    if (Vector512.IsHardwareAccelerated && vHeadDim >= 16)
                    {
                        var vw512 = Vector512.Create(w);
                        int limit512 = vHeadDim - 16;
                        for (; d <= limit512; d += 16)
                        {
                            var vo = Vector512.Load(outHead + d);
                            var vv = Vector512.Load(vPast + d);
                            Vector512.FusedMultiplyAdd(vw512, vv, vo).Store(outHead + d);
                        }
                    }
                    if (Vector256.IsHardwareAccelerated && (vHeadDim - d) >= 8)
                    {
                        var vw256 = Vector256.Create(w);
                        int limit256 = vHeadDim - 8;
                        for (; d <= limit256; d += 8)
                        {
                            var vo = Vector256.Load(outHead + d);
                            var vv = Vector256.Load(vPast + d);
                            Vector256.FusedMultiplyAdd(vw256, vv, vo).Store(outHead + d);
                        }
                    }
                    for (; d < vHeadDim; d++)
                    {
                        outHead[d] += w * vPast[d];
                    }
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ComputeAttentionQuantized(
        int stageLayer,
        float* qBase,
        float* outBase,
        int[] blockIds,
        PagedBlockPool pool,
        KvCachePrecision precision,
        int nHeads,
        int groupSize,
        int headDim,
        int vHeadDim,
        float attnScale,
        float* headScores,
        int maxSeqLen,
        int totalTokens,
        int blockSize,
        int blockCount,
        float? sinkLogit)
    {
        long slotBytesK = pool.KeySlotBytes;
        long slotBytesV = pool.ValueSlotBytes;

        Parallel.For(0, nHeads, h =>
        {
            fixed (int* pBlockIds = blockIds)
            {
                int hKv = h / groupSize;
                float* qHead = qBase + h * headDim;
                float* scores = headScores + (long)h * maxSeqLen;

                // 1. Block-by-block Q * K^T dot products (precision switch & block pointer hoisted outside token loop)
                switch (precision)
                {
                    case KvCachePrecision.Fp16:
                        for (int b = 0; b < blockCount; b++)
                        {
                            int pBlockId = pBlockIds[b];
                            int baseTokenIdx = b * blockSize;
                            int tokensInBlock = Math.Min(blockSize, totalTokens - baseTokenIdx);
                            byte* kPtr = pool.GetKeyBlockBasePtrUnchecked(pBlockId, stageLayer, hKv);
                            for (int t = 0; t < tokensInBlock; t++, kPtr += slotBytesK)
                            {
                                scores[baseTokenIdx + t] = QuantKernels.VecDotF16((Half*)kPtr, qHead, headDim) * attnScale;
                            }
                        }
                        break;

                    case KvCachePrecision.Fp8:
                        for (int b = 0; b < blockCount; b++)
                        {
                            int pBlockId = pBlockIds[b];
                            int baseTokenIdx = b * blockSize;
                            int tokensInBlock = Math.Min(blockSize, totalTokens - baseTokenIdx);
                            byte* kPtr = pool.GetKeyBlockBasePtrUnchecked(pBlockId, stageLayer, hKv);
                            for (int t = 0; t < tokensInBlock; t++, kPtr += slotBytesK)
                            {
                                scores[baseTokenIdx + t] = QuantKernels.VecDotFp8E4M3(kPtr, qHead, headDim) * attnScale;
                            }
                        }
                        break;

                    case KvCachePrecision.Q8_0:
                        for (int b = 0; b < blockCount; b++)
                        {
                            int pBlockId = pBlockIds[b];
                            int baseTokenIdx = b * blockSize;
                            int tokensInBlock = Math.Min(blockSize, totalTokens - baseTokenIdx);
                            byte* kPtr = pool.GetKeyBlockBasePtrUnchecked(pBlockId, stageLayer, hKv);
                            for (int t = 0; t < tokensInBlock; t++, kPtr += slotBytesK)
                            {
                                scores[baseTokenIdx + t] = QuantKernels.VecDotQ8_0Any((BlockQ8_0*)kPtr, qHead, headDim) * attnScale;
                            }
                        }
                        break;

                    case KvCachePrecision.Q4_0:
                        for (int b = 0; b < blockCount; b++)
                        {
                            int pBlockId = pBlockIds[b];
                            int baseTokenIdx = b * blockSize;
                            int tokensInBlock = Math.Min(blockSize, totalTokens - baseTokenIdx);
                            byte* kPtr = pool.GetKeyBlockBasePtrUnchecked(pBlockId, stageLayer, hKv);
                            for (int t = 0; t < tokensInBlock; t++, kPtr += slotBytesK)
                            {
                                scores[baseTokenIdx + t] = QuantKernels.VecDotQ4_0Any((BlockQ4_0*)kPtr, qHead, headDim) * attnScale;
                            }
                        }
                        break;

                    default:
                        throw new NotSupportedException($"Unsupported KV cache precision in PagedAttentionKernel: {precision}.");
                }

                // 2. Softmax over all valid tokens in the sequence
                QuantKernels.Softmax(scores, totalTokens, sinkLogit);

                // 3. Explicitly zero output head before AccumulateScaled* (+=)
                float* outHead = outBase + h * vHeadDim;
                new Span<float>(outHead, vHeadDim).Clear();

                switch (precision)
                {
                    case KvCachePrecision.Fp16:
                        for (int b = 0; b < blockCount; b++)
                        {
                            int pBlockId = pBlockIds[b];
                            int baseTokenIdx = b * blockSize;
                            int tokensInBlock = Math.Min(blockSize, totalTokens - baseTokenIdx);
                            byte* vPtr = pool.GetValueBlockBasePtrUnchecked(pBlockId, stageLayer, hKv);
                            for (int t = 0; t < tokensInBlock; t++, vPtr += slotBytesV)
                            {
                                float w = scores[baseTokenIdx + t];
                                if (w != 0f)
                                    QuantKernels.AccumulateScaledF16((Half*)vPtr, w, outHead, vHeadDim);
                            }
                        }
                        break;

                    case KvCachePrecision.Fp8:
                        for (int b = 0; b < blockCount; b++)
                        {
                            int pBlockId = pBlockIds[b];
                            int baseTokenIdx = b * blockSize;
                            int tokensInBlock = Math.Min(blockSize, totalTokens - baseTokenIdx);
                            byte* vPtr = pool.GetValueBlockBasePtrUnchecked(pBlockId, stageLayer, hKv);
                            for (int t = 0; t < tokensInBlock; t++, vPtr += slotBytesV)
                            {
                                float w = scores[baseTokenIdx + t];
                                if (w != 0f)
                                    QuantKernels.AccumulateScaledFp8E4M3(vPtr, w, outHead, vHeadDim);
                            }
                        }
                        break;

                    case KvCachePrecision.Q8_0:
                        for (int b = 0; b < blockCount; b++)
                        {
                            int pBlockId = pBlockIds[b];
                            int baseTokenIdx = b * blockSize;
                            int tokensInBlock = Math.Min(blockSize, totalTokens - baseTokenIdx);
                            byte* vPtr = pool.GetValueBlockBasePtrUnchecked(pBlockId, stageLayer, hKv);
                            for (int t = 0; t < tokensInBlock; t++, vPtr += slotBytesV)
                            {
                                float w = scores[baseTokenIdx + t];
                                if (w != 0f)
                                    QuantKernels.AccumulateScaledQ8_0((BlockQ8_0*)vPtr, w, outHead, vHeadDim);
                            }
                        }
                        break;

                    case KvCachePrecision.Q4_0:
                        for (int b = 0; b < blockCount; b++)
                        {
                            int pBlockId = pBlockIds[b];
                            int baseTokenIdx = b * blockSize;
                            int tokensInBlock = Math.Min(blockSize, totalTokens - baseTokenIdx);
                            byte* vPtr = pool.GetValueBlockBasePtrUnchecked(pBlockId, stageLayer, hKv);
                            for (int t = 0; t < tokensInBlock; t++, vPtr += slotBytesV)
                            {
                                float w = scores[baseTokenIdx + t];
                                if (w != 0f)
                                    QuantKernels.AccumulateScaledQ4_0((BlockQ4_0*)vPtr, w, outHead, vHeadDim);
                            }
                        }
                        break;
                }
            }
        });
    }
}
