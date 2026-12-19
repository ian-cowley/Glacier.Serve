namespace Glacier.Serve.Serialization;

using System;
using System.Collections.Generic;
using System.Text;
using System.Text.Json;
using Glacier.Serve.Models;

/// <summary>
/// Native AOT-compatible JSON codec for <see cref="ModelTensor"/> using <see cref="JsonElement"/>
/// and <see cref="Utf8JsonWriter"/> (zero reflection).
/// </summary>
internal static class ModelTensorJsonCodec
{
    private const long MaxJsonTensorElements = 16L * 1024 * 1024;

    public static ModelTensor ParseKServeTensor(string name, ModelDataType dataType, int[] shape, JsonElement dataElement)
    {
        long expectedCount = ModelTensor.ComputeElementCount(shape);
        if (expectedCount > MaxJsonTensorElements)
            throw new ArgumentOutOfRangeException(nameof(shape), $"Tensor '{name}' element count {expectedCount} exceeds maximum allowed ({MaxJsonTensorElements}).");

        if (dataElement.ValueKind != JsonValueKind.Array && shape.Length > 0)
            throw new ArgumentException($"Tensor '{name}' data must be a JSON array.", nameof(dataElement));

        long actualCount = CountJsonElementsBounded(dataElement, expectedCount);
        if (actualCount != expectedCount)
            throw new ArgumentException($"Tensor '{name}' data length {actualCount} does not match shape element count {expectedCount}.", nameof(dataElement));

        int count = checked((int)expectedCount);

        switch (dataType)
        {
            case ModelDataType.FP32:
            {
                var buf = new float[count];
                int idx = 0;
                ReadElements(dataElement, buf, ref idx, static e => e.GetSingle());
                ValidateCount(idx, count, name);
                return ModelTensor.FromFloats(name, shape, buf);
            }
            case ModelDataType.FP64:
            {
                var buf = new double[count];
                int idx = 0;
                ReadElements(dataElement, buf, ref idx, static e => e.GetDouble());
                ValidateCount(idx, count, name);
                return ModelTensor.FromDoubles(name, shape, buf);
            }
            case ModelDataType.INT32:
            {
                var buf = new int[count];
                int idx = 0;
                ReadElements(dataElement, buf, ref idx, static e => e.GetInt32());
                ValidateCount(idx, count, name);
                return ModelTensor.FromInt32(name, shape, buf);
            }
            case ModelDataType.INT64:
            {
                var buf = new long[count];
                int idx = 0;
                ReadElements(dataElement, buf, ref idx, static e => e.GetInt64());
                ValidateCount(idx, count, name);
                return ModelTensor.FromInt64(name, shape, buf);
            }
            case ModelDataType.INT8:
            {
                var buf = new sbyte[count];
                int idx = 0;
                ReadElements(dataElement, buf, ref idx, static e => e.GetSByte());
                ValidateCount(idx, count, name);
                return ModelTensor.FromInt8(name, shape, buf);
            }
            case ModelDataType.UINT8:
            {
                var buf = new byte[count];
                int idx = 0;
                ReadElements(dataElement, buf, ref idx, static e => e.GetByte());
                ValidateCount(idx, count, name);
                return ModelTensor.FromUInt8(name, shape, buf);
            }
            case ModelDataType.BOOL:
            {
                var buf = new bool[count];
                int idx = 0;
                ReadElements(dataElement, buf, ref idx, static e => e.ValueKind switch
                {
                    JsonValueKind.True => true,
                    JsonValueKind.False => false,
                    JsonValueKind.Number => e.GetInt64() != 0,
                    _ => throw new FormatException("Invalid boolean tensor element.")
                });
                ValidateCount(idx, count, name);
                return ModelTensor.FromBools(name, shape, buf);
            }
            case ModelDataType.BYTES:
            {
                var buf = new byte[count][];
                int idx = 0;
                ReadElements(dataElement, buf, ref idx, static e => e.ValueKind == JsonValueKind.String
                    ? Encoding.UTF8.GetBytes(e.GetString() ?? string.Empty)
                    : Encoding.UTF8.GetBytes(e.GetRawText()));
                ValidateCount(idx, count, name);
                return ModelTensor.FromBytes(name, shape, buf);
            }
            default:
                throw new ArgumentOutOfRangeException(nameof(dataType), dataType, "Unsupported ModelDataType.");
        }
    }

    public static ModelTensor ParseUntypedJsonTensor(string name, JsonElement element, ModelDataType? expectedType)
    {
        var shapeList = new List<int>(4);
        JsonElement probe = element;
        while (probe.ValueKind == JsonValueKind.Array)
        {
            int len = probe.GetArrayLength();
            shapeList.Add(len);
            if (len == 0)
                break;
            probe = probe[0];
        }

        int[] shape = shapeList.ToArray();
        ModelDataType dtype = expectedType ?? InferDataType(element);
        return ParseKServeTensor(name, dtype, shape, element);
    }

    public static ModelDataType InferDataType(JsonElement element)
    {
        JsonElement leaf = element;
        while (leaf.ValueKind == JsonValueKind.Array)
        {
            if (leaf.GetArrayLength() == 0)
                return ModelDataType.FP32;
            leaf = leaf[0];
        }

        return leaf.ValueKind switch
        {
            JsonValueKind.String => ModelDataType.BYTES,
            JsonValueKind.True or JsonValueKind.False => ModelDataType.BOOL,
            JsonValueKind.Number => ModelDataType.FP32,
            _ => ModelDataType.FP32
        };
    }

    public static void WriteFlatArray(Utf8JsonWriter writer, ModelTensor tensor)
    {
        writer.WriteStartArray();
        WriteElementRange(writer, tensor, 0, checked((int)tensor.ElementCount));
        writer.WriteEndArray();
    }

    public static void WriteNestedArray(Utf8JsonWriter writer, ModelTensor tensor)
    {
        ReadOnlySpan<int> shape = tensor.ShapeSpan;
        if (shape.IsEmpty)
        {
            WriteElementAt(writer, tensor, 0);
            return;
        }

        int offset = 0;
        WriteNestedRecursive(writer, tensor, shape, 0, ref offset);
    }

    public static void WriteBatchSlice(Utf8JsonWriter writer, ModelTensor tensor, int batchIndex)
    {
        ReadOnlySpan<int> shape = tensor.ShapeSpan;
        if (shape.IsEmpty || batchIndex < 0 || batchIndex >= shape[0])
            throw new ArgumentOutOfRangeException(nameof(batchIndex));

        if (shape.Length == 1)
        {
            WriteElementAt(writer, tensor, batchIndex);
            return;
        }

        long sliceLen = ModelTensor.ComputeElementCount(shape[1..]);
        int offset = checked((int)(batchIndex * sliceLen));
        WriteNestedRecursive(writer, tensor, shape, 1, ref offset);
    }

    private static void WriteNestedRecursive(Utf8JsonWriter writer, ModelTensor tensor, ReadOnlySpan<int> shape, int dim, ref int offset)
    {
        if (dim == shape.Length - 1)
        {
            writer.WriteStartArray();
            int len = shape[dim];
            WriteElementRange(writer, tensor, offset, len);
            offset += len;
            writer.WriteEndArray();
            return;
        }

        writer.WriteStartArray();
        int outer = shape[dim];
        for (int i = 0; i < outer; i++)
        {
            WriteNestedRecursive(writer, tensor, shape, dim + 1, ref offset);
        }
        writer.WriteEndArray();
    }

    private static void WriteElementRange(Utf8JsonWriter writer, ModelTensor tensor, int start, int count)
    {
        for (int i = 0; i < count; i++)
            WriteElementAt(writer, tensor, start + i);
    }

    private static void WriteElementAt(Utf8JsonWriter writer, ModelTensor tensor, int index)
    {
        switch (tensor.DataType)
        {
            case ModelDataType.FP32:
                WriteFloat(writer, tensor.AsFloatSpan()[index]);
                break;
            case ModelDataType.FP64:
                WriteDouble(writer, tensor.AsDoubleSpan()[index]);
                break;
            case ModelDataType.INT32:
                writer.WriteNumberValue(tensor.AsInt32Span()[index]);
                break;
            case ModelDataType.INT64:
                writer.WriteNumberValue(tensor.AsInt64Span()[index]);
                break;
            case ModelDataType.INT8:
                writer.WriteNumberValue(tensor.AsInt8Span()[index]);
                break;
            case ModelDataType.UINT8:
                writer.WriteNumberValue(tensor.AsUInt8Span()[index]);
                break;
            case ModelDataType.BOOL:
                writer.WriteBooleanValue(tensor.RawData.Span[index] != 0);
                break;
            case ModelDataType.BYTES:
                writer.WriteStringValue(Encoding.UTF8.GetString(tensor.BytesElements[index].Span));
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(tensor), "Unsupported ModelDataType.");
        }
    }

    private static void WriteFloat(Utf8JsonWriter writer, float v)
    {
        if (float.IsNaN(v)) writer.WriteStringValue("NaN");
        else if (float.IsPositiveInfinity(v)) writer.WriteStringValue("Infinity");
        else if (float.IsNegativeInfinity(v)) writer.WriteStringValue("-Infinity");
        else writer.WriteNumberValue(v);
    }

    private static void WriteDouble(Utf8JsonWriter writer, double v)
    {
        if (double.IsNaN(v)) writer.WriteStringValue("NaN");
        else if (double.IsPositiveInfinity(v)) writer.WriteStringValue("Infinity");
        else if (double.IsNegativeInfinity(v)) writer.WriteStringValue("-Infinity");
        else writer.WriteNumberValue(v);
    }

    private static long CountJsonElementsBounded(JsonElement element, long maxExpected)
    {
        if (element.ValueKind != JsonValueKind.Array)
            return 1;

        long total = 0;
        foreach (JsonElement child in element.EnumerateArray())
        {
            total += CountJsonElementsBounded(child, maxExpected - total);
            if (total > maxExpected)
                return total;
        }
        return total;
    }

    private static void ReadElements<T>(JsonElement element, T[] destination, ref int index, Func<JsonElement, T> converter)
    {
        if (element.ValueKind == JsonValueKind.Array)
        {
            foreach (JsonElement child in element.EnumerateArray())
            {
                ReadElements(child, destination, ref index, converter);
            }
            return;
        }

        if (index >= destination.Length)
            throw new ArgumentException($"Tensor data contains more elements than expected ({destination.Length}).");

        destination[index++] = converter(element);
    }

    private static void ValidateCount(int actual, int expected, string name)
    {
        if (actual != expected)
            throw new ArgumentException($"Tensor '{name}' data length {actual} does not match shape element count {expected}.");
    }
}
