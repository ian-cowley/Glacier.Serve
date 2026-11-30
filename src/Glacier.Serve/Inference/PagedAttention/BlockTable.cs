using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Glacier.Serve.Inference.PagedAttention;

/// <summary>
/// Logical-to-physical virtual page table for an individual sequence.
/// Tracks allocated physical blocks from the PagedBlockPool, allowing sequences
/// to dynamically grow without requiring contiguous physical memory allocation.
/// </summary>
public sealed class BlockTable
{
    private readonly PagedBlockPool _pool;
    private readonly int _blockSize;
    private readonly bool _isPow2BlockSize;
    private readonly int _blockSizeShift;
    private readonly int _blockSizeMask;
    private readonly List<int> _physicalBlockIds = new(16);

    public int TokenCount { get; private set; }
    public int BlockSize => _blockSize;
    public int BlockCount => _physicalBlockIds.Count;
    public IReadOnlyList<int> PhysicalBlockIds => _physicalBlockIds;

    public BlockTable(PagedBlockPool pool)
    {
        _pool = pool ?? throw new ArgumentNullException(nameof(pool));
        _blockSize = pool.BlockSize;
        _isPow2BlockSize = BitOperations.IsPow2((uint)_blockSize);
        _blockSizeShift = BitOperations.TrailingZeroCount((uint)_blockSize);
        _blockSizeMask = _blockSize - 1;
    }

    /// <summary>
    /// Attaches pre-allocated shared prefix blocks to this sequence's virtual page table.
    /// </summary>
    public void AttachPrefixBlocks(ReadOnlySpan<int> prefixBlockIds, int tokenCount)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(tokenCount, 0);
        for (int i = 0; i < prefixBlockIds.Length; i++)
        {
            _physicalBlockIds.Add(prefixBlockIds[i]);
        }
        TokenCount = tokenCount;
    }

    /// <summary>
    /// Allocates physical slot for next token. If block boundary is crossed, allocates new physical block.
    /// Enforces Copy-On-Write if the current block is shared.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool AppendToken(out int physicalBlockId, out int offsetInBlock)
    {
        int offset = _isPow2BlockSize ? (TokenCount & _blockSizeMask) : (TokenCount % _blockSize);
        if (offset == 0)
        {
            if (!_pool.TryAllocateBlock(out int newBlockId))
            {
                physicalBlockId = -1;
                offsetInBlock = -1;
                return false;
            }
            _physicalBlockIds.Add(newBlockId);
        }
        else
        {
            int lastBlockId = _physicalBlockIds[^1];
            if (_pool.GetRefCount(lastBlockId) > 1)
            {
                // COW: Fork shared partial block
                if (!_pool.TryForkBlock(lastBlockId, offset, out int forkedBlockId))
                {
                    physicalBlockId = -1;
                    offsetInBlock = -1;
                    return false;
                }
                _pool.ReleaseBlock(lastBlockId);
                _physicalBlockIds[^1] = forkedBlockId;
            }
        }

        physicalBlockId = _physicalBlockIds[^1];
        offsetInBlock = offset;
        TokenCount++;
        return true;
    }

    /// <summary>
    /// Maps a token index t to its physical block ID and offset within the block.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void GetTokenLocation(int tokenIndex, out int physicalBlockId, out int offsetInBlock)
    {
        if (_isPow2BlockSize)
        {
            physicalBlockId = _physicalBlockIds[tokenIndex >> _blockSizeShift];
            offsetInBlock = tokenIndex & _blockSizeMask;
        }
        else
        {
            physicalBlockId = _physicalBlockIds[tokenIndex / _blockSize];
            offsetInBlock = tokenIndex % _blockSize;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public int GetBlockId(int blockIndex)
    {
        return _physicalBlockIds[blockIndex];
    }

    /// <summary>
    /// Zero-allocation contiguous span view of physical block IDs for direct HtoD transfer.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public ReadOnlySpan<int> AsSpan() => CollectionsMarshal.AsSpan(_physicalBlockIds);

    /// <summary>
    /// Rolls back the virtual page table to <paramref name="newTokenCount"/> tokens,
    /// releasing any trailing physical blocks back to the pool.
    /// </summary>
    public void TruncateTo(int newTokenCount)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(newTokenCount);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(newTokenCount, TokenCount);

        if (newTokenCount == TokenCount)
            return;

        int neededBlocks = newTokenCount == 0 ? 0 : (newTokenCount + _blockSize - 1) / _blockSize;
        for (int i = _physicalBlockIds.Count - 1; i >= neededBlocks; i--)
        {
            _pool.ReleaseBlock(_physicalBlockIds[i]);
            _physicalBlockIds.RemoveAt(i);
        }

        TokenCount = newTokenCount;
    }

    /// <summary>
    /// Recycles all physical blocks back to the pool and resets sequence state.
    /// </summary>
    public void ReleaseAll()
    {
        for (int i = 0; i < _physicalBlockIds.Count; i++)
        {
            _pool.ReleaseBlock(_physicalBlockIds[i]);
        }
        _physicalBlockIds.Clear();
        TokenCount = 0;
    }
}
