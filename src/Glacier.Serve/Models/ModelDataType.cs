namespace Glacier.Serve.Models;

using System;

/// <summary>
/// Supported tensor element data types aligned with KServe v2 / Open Inference Protocol.
/// </summary>
public enum ModelDataType
{
    FP32 = 0,
    FP64 = 1,
    INT32 = 2,
    INT64 = 3,
    INT8 = 4,
    UINT8 = 5,
    BOOL = 6,
    BYTES = 7
}

public static class ModelDataTypeExtensions
{
    public static string ToKServeString(this ModelDataType dataType) => dataType switch
    {
        ModelDataType.FP32 => "FP32",
        ModelDataType.FP64 => "FP64",
        ModelDataType.INT32 => "INT32",
        ModelDataType.INT64 => "INT64",
        ModelDataType.INT8 => "INT8",
        ModelDataType.UINT8 => "UINT8",
        ModelDataType.BOOL => "BOOL",
        ModelDataType.BYTES => "BYTES",
        _ => throw new ArgumentOutOfRangeException(nameof(dataType), dataType, "Unsupported ModelDataType.")
    };

    public static string ToTensorFlowDType(this ModelDataType dataType) => dataType switch
    {
        ModelDataType.FP32 => "DT_FLOAT",
        ModelDataType.FP64 => "DT_DOUBLE",
        ModelDataType.INT32 => "DT_INT32",
        ModelDataType.INT64 => "DT_INT64",
        ModelDataType.INT8 => "DT_INT8",
        ModelDataType.UINT8 => "DT_UINT8",
        ModelDataType.BOOL => "DT_BOOL",
        ModelDataType.BYTES => "DT_STRING",
        _ => throw new ArgumentOutOfRangeException(nameof(dataType), dataType, "Unsupported ModelDataType.")
    };

    public static ModelDataType ParseKServe(string datatype)
    {
        if (string.IsNullOrWhiteSpace(datatype))
            throw new ArgumentException("Tensor datatype cannot be null or empty.", nameof(datatype));

        return datatype.Trim().ToUpperInvariant() switch
        {
            "FP32" or "FLOAT32" or "FLOAT" or "DT_FLOAT" => ModelDataType.FP32,
            "FP64" or "FLOAT64" or "DOUBLE" or "DT_DOUBLE" => ModelDataType.FP64,
            "INT32" or "DT_INT32" => ModelDataType.INT32,
            "INT64" or "DT_INT64" => ModelDataType.INT64,
            "INT8" or "DT_INT8" => ModelDataType.INT8,
            "UINT8" or "DT_UINT8" => ModelDataType.UINT8,
            "BOOL" or "DT_BOOL" => ModelDataType.BOOL,
            "BYTES" or "STRING" or "DT_STRING" => ModelDataType.BYTES,
            _ => throw new ArgumentException($"Unsupported tensor datatype '{datatype}'.", nameof(datatype))
        };
    }

    public static int GetElementByteSize(this ModelDataType dataType) => dataType switch
    {
        ModelDataType.FP32 => 4,
        ModelDataType.FP64 => 8,
        ModelDataType.INT32 => 4,
        ModelDataType.INT64 => 8,
        ModelDataType.INT8 => 1,
        ModelDataType.UINT8 => 1,
        ModelDataType.BOOL => 1,
        ModelDataType.BYTES => -1,
        _ => throw new ArgumentOutOfRangeException(nameof(dataType), dataType, "Unsupported ModelDataType.")
    };
}
