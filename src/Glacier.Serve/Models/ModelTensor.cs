namespace Glacier.Serve.Models;

using System;
using System.Buffers;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;

/// <summary>
/// AOT-safe multi-dtype tensor payload supporting FP32, FP64, INT32, INT64, INT8, UINT8, BOOL, and BYTES.
/// Numeric and boolean payloads are stored in little-endian raw byte form; BYTES payloads are stored as element byte buffers.
/// </summary>
public sealed class ModelTensor
{
    private readonly int[] _shape;
    private readonly ReadOnlyMemory<byte> _rawData;
    private readonly ReadOnlyMemory<byte>[]? _bytesElements;

    public string Name { get; }
    public ModelDataType DataType { get; }
    public ReadOnlySpan<int> ShapeSpan => _shape;
    public int[] Shape => (int[])_shape.Clone();
    public int Rank => _shape.Length;
    public long ElementCount { get; }
    public ReadOnlyMemory<byte> RawData => _rawData;
    public IReadOnlyList<ReadOnlyMemory<byte>> BytesElements => _bytesElements ?? Array.Empty<ReadOnlyMemory<byte>>();
    public IReadOnlyDictionary<string, string>? Parameters { get; }

    private ModelTensor(
        string name,
        ModelDataType dataType,
        int[] shape,
        long elementCount,
        ReadOnlyMemory<byte> rawData,
        ReadOnlyMemory<byte>[]? bytesElements,
        IReadOnlyDictionary<string, string>? parameters)
    {
        ArgumentException.ThrowIfNullOrEmpty(name);
        Name = name;
        DataType = dataType;
        _shape = shape;
        ElementCount = elementCount;
        _rawData = rawData;
        _bytesElements = bytesElements;
        Parameters = parameters;
    }

    public static long ComputeElementCount(ReadOnlySpan<int> shape)
    {
        if (shape.IsEmpty)
            return 1; // Scalar

        long count = 1;
        for (int i = 0; i < shape.Length; i++)
        {
            if (shape[i] < 0)
                throw new ArgumentOutOfRangeException(nameof(shape), $"Concrete tensor dimension at index {i} cannot be negative ({shape[i]}).");
            count = checked(count * shape[i]);
        }
        return count;
    }

    private static int[] ValidateAndCloneShape(ReadOnlySpan<int> shape, out long elementCount)
    {
        elementCount = ComputeElementCount(shape);
        return shape.ToArray();
    }

    public static ModelTensor FromFloats(string name, ReadOnlySpan<int> shape, ReadOnlySpan<float> data, IReadOnlyDictionary<string, string>? parameters = null)
        => FromUnmanaged(name, ModelDataType.FP32, shape, data, parameters);

    public static ModelTensor FromDoubles(string name, ReadOnlySpan<int> shape, ReadOnlySpan<double> data, IReadOnlyDictionary<string, string>? parameters = null)
        => FromUnmanaged(name, ModelDataType.FP64, shape, data, parameters);

    public static ModelTensor FromInt32(string name, ReadOnlySpan<int> shape, ReadOnlySpan<int> data, IReadOnlyDictionary<string, string>? parameters = null)
        => FromUnmanaged(name, ModelDataType.INT32, shape, data, parameters);

    public static ModelTensor FromInt64(string name, ReadOnlySpan<int> shape, ReadOnlySpan<long> data, IReadOnlyDictionary<string, string>? parameters = null)
        => FromUnmanaged(name, ModelDataType.INT64, shape, data, parameters);

    public static ModelTensor FromInt8(string name, ReadOnlySpan<int> shape, ReadOnlySpan<sbyte> data, IReadOnlyDictionary<string, string>? parameters = null)
        => FromUnmanaged(name, ModelDataType.INT8, shape, data, parameters);

    public static ModelTensor FromUInt8(string name, ReadOnlySpan<int> shape, ReadOnlySpan<byte> data, IReadOnlyDictionary<string, string>? parameters = null)
    {
        int[] clonedShape = ValidateAndCloneShape(shape, out long elementCount);
        if (data.Length != elementCount)
            throw new ArgumentException($"Data length {data.Length} does not match shape element count {elementCount}.", nameof(data));

        byte[] raw = data.ToArray();
        return new ModelTensor(name, ModelDataType.UINT8, clonedShape, elementCount, raw, null, parameters);
    }

    public static ModelTensor FromBools(string name, ReadOnlySpan<int> shape, ReadOnlySpan<bool> data, IReadOnlyDictionary<string, string>? parameters = null)
    {
        int[] clonedShape = ValidateAndCloneShape(shape, out long elementCount);
        if (data.Length != elementCount)
            throw new ArgumentException($"Data length {data.Length} does not match shape element count {elementCount}.", nameof(data));

        byte[] raw = new byte[data.Length];
        for (int i = 0; i < data.Length; i++)
            raw[i] = data[i] ? (byte)1 : (byte)0;

        return new ModelTensor(name, ModelDataType.BOOL, clonedShape, elementCount, raw, null, parameters);
    }

    public static ModelTensor FromStrings(string name, ReadOnlySpan<int> shape, IReadOnlyList<string> data, IReadOnlyDictionary<string, string>? parameters = null)
    {
        ArgumentNullException.ThrowIfNull(data);
        int[] clonedShape = ValidateAndCloneShape(shape, out long elementCount);
        if (data.Count != elementCount)
            throw new ArgumentException($"Data length {data.Count} does not match shape element count {elementCount}.", nameof(data));

        var items = new ReadOnlyMemory<byte>[data.Count];
        for (int i = 0; i < data.Count; i++)
        {
            items[i] = Encoding.UTF8.GetBytes(data[i] ?? string.Empty);
        }

        return new ModelTensor(name, ModelDataType.BYTES, clonedShape, elementCount, ReadOnlyMemory<byte>.Empty, items, parameters);
    }

    public static ModelTensor FromBytes(string name, ReadOnlySpan<int> shape, IReadOnlyList<ReadOnlyMemory<byte>> data, IReadOnlyDictionary<string, string>? parameters = null)
    {
        ArgumentNullException.ThrowIfNull(data);
        int[] clonedShape = ValidateAndCloneShape(shape, out long elementCount);
        if (data.Count != elementCount)
            throw new ArgumentException($"Data length {data.Count} does not match shape element count {elementCount}.", nameof(data));

        var items = new ReadOnlyMemory<byte>[data.Count];
        for (int i = 0; i < data.Count; i++)
        {
            items[i] = data[i].ToArray();
        }

        return new ModelTensor(name, ModelDataType.BYTES, clonedShape, elementCount, ReadOnlyMemory<byte>.Empty, items, parameters);
    }

    public static ModelTensor FromBytes(string name, ReadOnlySpan<int> shape, IReadOnlyList<byte[]> data, IReadOnlyDictionary<string, string>? parameters = null)
    {
        ArgumentNullException.ThrowIfNull(data);
        int[] clonedShape = ValidateAndCloneShape(shape, out long elementCount);
        if (data.Count != elementCount)
            throw new ArgumentException($"Data length {data.Count} does not match shape element count {elementCount}.", nameof(data));

        var items = new ReadOnlyMemory<byte>[data.Count];
        for (int i = 0; i < data.Count; i++)
        {
            byte[] src = data[i] ?? [];
            byte[] copy = new byte[src.Length];
            src.CopyTo(copy, 0);
            items[i] = copy;
        }

        return new ModelTensor(name, ModelDataType.BYTES, clonedShape, elementCount, ReadOnlyMemory<byte>.Empty, items, parameters);
    }

    public static ModelTensor CreateZeros(string name, ModelDataType dataType, ReadOnlySpan<int> shape, IReadOnlyDictionary<string, string>? parameters = null)
    {
        int[] clonedShape = ValidateAndCloneShape(shape, out long elementCount);
        if (dataType == ModelDataType.BYTES)
        {
            var items = new ReadOnlyMemory<byte>[elementCount];
            for (long i = 0; i < elementCount; i++)
                items[i] = ReadOnlyMemory<byte>.Empty;
            return new ModelTensor(name, ModelDataType.BYTES, clonedShape, elementCount, ReadOnlyMemory<byte>.Empty, items, parameters);
        }

        int elemSize = dataType.GetElementByteSize();
        long totalBytes = checked(elementCount * elemSize);
        if (totalBytes > int.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(shape), "Tensor byte size exceeds maximum single array length.");

        byte[] raw = new byte[(int)totalBytes];
        return new ModelTensor(name, dataType, clonedShape, elementCount, raw, null, parameters);
    }

    /// <summary>
    /// Constructs a <see cref="ModelTensor"/> from KServe raw binary payload bytes.
    /// For BYTES tensors, decodes repeated [uint32 LE byteLength][raw bytes] records.
    /// </summary>
    public static ModelTensor FromRawBytes(
        string name,
        ModelDataType dataType,
        ReadOnlySpan<int> shape,
        ReadOnlySpan<byte> rawBytes,
        IReadOnlyDictionary<string, string>? parameters = null)
    {
        int[] clonedShape = ValidateAndCloneShape(shape, out long elementCount);
        if (dataType == ModelDataType.BYTES)
        {
            // Each BYTES element requires a 4-byte little-endian length prefix.
            if (elementCount > rawBytes.Length / 4)
                throw new ArgumentException("Truncated KServe BYTES tensor header.", nameof(rawBytes));

            var items = new ReadOnlyMemory<byte>[elementCount];
            int offset = 0;
            for (long i = 0; i < elementCount; i++)
            {
                if (offset + 4 > rawBytes.Length)
                    throw new ArgumentException("Truncated KServe BYTES tensor header.", nameof(rawBytes));
                uint len = BinaryPrimitives.ReadUInt32LittleEndian(rawBytes.Slice(offset, 4));
                offset += 4;
                if (len > (uint)(rawBytes.Length - offset))
                    throw new ArgumentException("Truncated KServe BYTES tensor element payload.", nameof(rawBytes));
                items[i] = rawBytes.Slice(offset, (int)len).ToArray();
                offset += (int)len;
            }
            if (offset != rawBytes.Length)
                throw new ArgumentException($"Extra trailing bytes ({rawBytes.Length - offset}) in KServe BYTES tensor payload.", nameof(rawBytes));

            return new ModelTensor(name, ModelDataType.BYTES, clonedShape, elementCount, ReadOnlyMemory<byte>.Empty, items, parameters);
        }

        int elemSize = dataType.GetElementByteSize();
        long expectedBytes = checked(elementCount * elemSize);
        if (rawBytes.Length != expectedBytes)
            throw new ArgumentException($"Raw byte length {rawBytes.Length} does not match expected {expectedBytes} bytes for {dataType} shape.", nameof(rawBytes));

        return new ModelTensor(name, dataType, clonedShape, elementCount, rawBytes.ToArray(), null, parameters);
    }

    private static ModelTensor FromUnmanaged<T>(
        string name,
        ModelDataType dataType,
        ReadOnlySpan<int> shape,
        ReadOnlySpan<T> data,
        IReadOnlyDictionary<string, string>? parameters) where T : unmanaged
    {
        int[] clonedShape = ValidateAndCloneShape(shape, out long elementCount);
        if (data.Length != elementCount)
            throw new ArgumentException($"Data length {data.Length} does not match shape element count {elementCount}.", nameof(data));

        byte[] raw = MemoryMarshal.AsBytes(data).ToArray();
        if (!BitConverter.IsLittleEndian)
            ReverseEndiannessInPlace(raw, dataType.GetElementByteSize());

        return new ModelTensor(name, dataType, clonedShape, elementCount, raw, null, parameters);
    }

    public ReadOnlySpan<float> AsFloatSpan() => AsTypedSpan<float>(ModelDataType.FP32);
    public ReadOnlySpan<double> AsDoubleSpan() => AsTypedSpan<double>(ModelDataType.FP64);
    public ReadOnlySpan<int> AsInt32Span() => AsTypedSpan<int>(ModelDataType.INT32);
    public ReadOnlySpan<long> AsInt64Span() => AsTypedSpan<long>(ModelDataType.INT64);
    public ReadOnlySpan<sbyte> AsInt8Span() => AsTypedSpan<sbyte>(ModelDataType.INT8);
    public ReadOnlySpan<byte> AsUInt8Span() => AsTypedSpan<byte>(ModelDataType.UINT8);

    public bool[] ToBoolArray()
    {
        EnsureType(ModelDataType.BOOL);
        var span = _rawData.Span;
        var result = new bool[span.Length];
        for (int i = 0; i < span.Length; i++)
            result[i] = span[i] != 0;
        return result;
    }

    public string[] ToStringArray()
    {
        EnsureType(ModelDataType.BYTES);
        var elements = BytesElements;
        var result = new string[elements.Count];
        for (int i = 0; i < elements.Count; i++)
            result[i] = Encoding.UTF8.GetString(elements[i].Span);
        return result;
    }

    /// <summary>
    /// Serializes tensor data to KServe v2 binary extension raw bytes.
    /// Numeric/BOOL types return raw little-endian bytes; BYTES returns [uint32 LE length][bytes] records.
    /// </summary>
    public byte[] ToKServeRawBytes()
    {
        if (DataType != ModelDataType.BYTES)
            return _rawData.ToArray();

        var elements = BytesElements;
        long total = 0;
        for (int i = 0; i < elements.Count; i++)
            total = checked(total + 4 + elements[i].Length);

        byte[] output = new byte[total];
        int offset = 0;
        for (int i = 0; i < elements.Count; i++)
        {
            ReadOnlySpan<byte> item = elements[i].Span;
            BinaryPrimitives.WriteUInt32LittleEndian(output.AsSpan(offset, 4), (uint)item.Length);
            offset += 4;
            item.CopyTo(output.AsSpan(offset));
            offset += item.Length;
        }
        return output;
    }

    public int GetKServeRawByteLength()
    {
        if (DataType != ModelDataType.BYTES)
            return _rawData.Length;

        var elements = BytesElements;
        long total = 0;
        for (int i = 0; i < elements.Count; i++)
            total = checked(total + 4 + elements[i].Length);
        return checked((int)total);
    }

    public void WriteKServeRawBytes(IBufferWriter<byte> writer)
    {
        ArgumentNullException.ThrowIfNull(writer);
        if (DataType != ModelDataType.BYTES)
        {
            if (!_rawData.IsEmpty)
            {
                Span<byte> dst = writer.GetSpan(_rawData.Length);
                _rawData.Span.CopyTo(dst);
                writer.Advance(_rawData.Length);
            }
            return;
        }

        var elements = BytesElements;
        for (int i = 0; i < elements.Count; i++)
        {
            ReadOnlySpan<byte> item = elements[i].Span;
            Span<byte> dst = writer.GetSpan(4 + item.Length);
            BinaryPrimitives.WriteUInt32LittleEndian(dst, (uint)item.Length);
            item.CopyTo(dst[4..]);
            writer.Advance(4 + item.Length);
        }
    }

    public ModelTensor WithName(string newName)
    {
        ArgumentException.ThrowIfNullOrEmpty(newName);
        return new ModelTensor(newName, DataType, _shape, ElementCount, _rawData, _bytesElements, Parameters);
    }

    public ModelTensor WithShape(ReadOnlySpan<int> newShape)
    {
        int[] cloned = ValidateAndCloneShape(newShape, out long count);
        if (count != ElementCount)
            throw new ArgumentException($"New shape element count {count} does not match tensor element count {ElementCount}.", nameof(newShape));
        return new ModelTensor(Name, DataType, cloned, ElementCount, _rawData, _bytesElements, Parameters);
    }

    private ReadOnlySpan<T> AsTypedSpan<T>(ModelDataType expected) where T : unmanaged
    {
        EnsureType(expected);
        if (BitConverter.IsLittleEndian || sizeof(byte) == DataType.GetElementByteSize())
            return MemoryMarshal.Cast<byte, T>(_rawData.Span);

        byte[] copy = _rawData.ToArray();
        ReverseEndiannessInPlace(copy, DataType.GetElementByteSize());
        return MemoryMarshal.Cast<byte, T>(copy);
    }

    private void EnsureType(ModelDataType expected)
    {
        if (DataType != expected)
            throw new InvalidOperationException($"Tensor '{Name}' has DataType {DataType}, expected {expected}.");
    }

    private static void ReverseEndiannessInPlace(byte[] buffer, int elementSize)
    {
        if (elementSize <= 1) return;
        for (int i = 0; i < buffer.Length; i += elementSize)
            Array.Reverse(buffer, i, elementSize);
    }
}
