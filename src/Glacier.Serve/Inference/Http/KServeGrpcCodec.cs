namespace Glacier.Serve.Inference.Http;

using System;
using System.Buffers;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;
using Glacier.Serve.Models;

public sealed record KServeGrpcParameter(
    bool? BoolValue = null,
    long? Int64Value = null,
    string? StringValue = null);

public sealed record KServeGrpcModelReadyRequest(string Name, string Version = "");

public sealed record KServeGrpcInferRequest(
    string ModelName,
    string ModelVersion,
    string Id,
    IReadOnlyList<ModelTensor> Inputs,
    IReadOnlyList<string> RequestedOutputNames,
    IReadOnlyDictionary<string, KServeGrpcParameter>? Parameters = null);

public sealed record KServeGrpcInferResponse(
    string ModelName,
    string ModelVersion,
    string Id,
    IReadOnlyList<ModelTensor> Outputs,
    IReadOnlyDictionary<string, KServeGrpcParameter>? Parameters = null);

/// <summary>
/// Pure C# Native AOT gRPC length-prefixed Protobuf wire framing codec for
/// <c>inference.GRPCInferenceService</c> (<c>ServerLive</c>, <c>ServerReady</c>, <c>ModelReady</c>, <c>ModelInfer</c>)
/// with zero <c>Grpc.AspNetCore</c> or reflection dependencies.
/// </summary>
public static class KServeGrpcCodec
{
    public const string GrpcContentType = "application/grpc";
    public const int FrameHeaderSize = 5;

    public static byte[] FrameMessage(ReadOnlySpan<byte> payload, bool compressed = false)
    {
        byte[] framed = new byte[FrameHeaderSize + payload.Length];
        framed[0] = compressed ? (byte)1 : (byte)0;
        BinaryPrimitives.WriteUInt32BigEndian(framed.AsSpan(1, 4), (uint)payload.Length);
        payload.CopyTo(framed.AsSpan(FrameHeaderSize));
        return framed;
    }

    public static void WriteFrame(IBufferWriter<byte> writer, ReadOnlySpan<byte> payload, bool compressed = false)
    {
        ArgumentNullException.ThrowIfNull(writer);
        Span<byte> dst = writer.GetSpan(FrameHeaderSize + payload.Length);
        dst[0] = compressed ? (byte)1 : (byte)0;
        BinaryPrimitives.WriteUInt32BigEndian(dst.Slice(1, 4), (uint)payload.Length);
        payload.CopyTo(dst[FrameHeaderSize..]);
        writer.Advance(FrameHeaderSize + payload.Length);
    }

    public static bool TryDeframeMessage(
        ReadOnlySpan<byte> framedBytes,
        out bool compressed,
        out ReadOnlySpan<byte> payload,
        out int bytesConsumed)
    {
        compressed = false;
        payload = ReadOnlySpan<byte>.Empty;
        bytesConsumed = 0;

        if (framedBytes.Length < FrameHeaderSize)
            return false;

        compressed = framedBytes[0] != 0;
        uint len = BinaryPrimitives.ReadUInt32BigEndian(framedBytes.Slice(1, 4));
        if (len > (uint)(framedBytes.Length - FrameHeaderSize))
            return false;

        payload = framedBytes.Slice(FrameHeaderSize, (int)len);
        bytesConsumed = FrameHeaderSize + (int)len;
        return true;
    }

    public static byte[] EncodeServerLiveResponse(bool live)
    {
        var writer = new ArrayBufferWriter<byte>(4);
        if (live)
        {
            WriteTag(writer, 1, WireType.Varint);
            WriteVarint(writer, 1);
        }
        return writer.WrittenSpan.ToArray();
    }

    public static bool DecodeServerLiveResponse(ReadOnlySpan<byte> protobuf)
        => DecodeSingleBoolField1(protobuf);

    public static byte[] EncodeServerReadyResponse(bool ready)
        => EncodeServerLiveResponse(ready);

    public static bool DecodeServerReadyResponse(ReadOnlySpan<byte> protobuf)
        => DecodeSingleBoolField1(protobuf);

    public static byte[] EncodeModelReadyRequest(string name, string? version = null)
    {
        var writer = new ArrayBufferWriter<byte>(64);
        if (!string.IsNullOrEmpty(name))
            WriteStringField(writer, 1, name);
        if (!string.IsNullOrEmpty(version))
            WriteStringField(writer, 2, version);
        return writer.WrittenSpan.ToArray();
    }

    public static KServeGrpcModelReadyRequest DecodeModelReadyRequest(ReadOnlySpan<byte> protobuf)
    {
        string name = string.Empty;
        string version = string.Empty;
        var reader = new ProtoReader(protobuf);
        while (!reader.IsAtEnd)
        {
            (int field, WireType wire) = reader.ReadTag();
            switch (field)
            {
                case 1 when wire == WireType.LengthDelimited:
                    name = reader.ReadString();
                    break;
                case 2 when wire == WireType.LengthDelimited:
                    version = reader.ReadString();
                    break;
                default:
                    reader.SkipField(wire);
                    break;
            }
        }
        return new KServeGrpcModelReadyRequest(name, version);
    }

    public static byte[] EncodeModelReadyResponse(bool ready)
        => EncodeServerLiveResponse(ready);

    public static bool DecodeModelReadyResponse(ReadOnlySpan<byte> protobuf)
        => DecodeSingleBoolField1(protobuf);

    public static byte[] EncodeModelInferRequest(KServeGrpcInferRequest request, bool useRawContents = false)
    {
        ArgumentNullException.ThrowIfNull(request);
        var writer = new ArrayBufferWriter<byte>(256);

        if (!string.IsNullOrEmpty(request.ModelName))
            WriteStringField(writer, 1, request.ModelName);
        if (!string.IsNullOrEmpty(request.ModelVersion))
            WriteStringField(writer, 2, request.ModelVersion);
        if (!string.IsNullOrEmpty(request.Id))
            WriteStringField(writer, 3, request.Id);

        if (request.Parameters != null)
        {
            foreach (var (k, v) in request.Parameters)
                WriteParameterMapEntry(writer, 4, k, v);
        }

        for (int i = 0; i < request.Inputs.Count; i++)
        {
            WriteInferTensor(writer, 5, request.Inputs[i], includeContents: !useRawContents);
        }

        for (int i = 0; i < request.RequestedOutputNames.Count; i++)
        {
            WriteRequestedOutputTensor(writer, 6, request.RequestedOutputNames[i]);
        }

        if (useRawContents)
        {
            for (int i = 0; i < request.Inputs.Count; i++)
                WriteBytesField(writer, 7, request.Inputs[i].ToKServeRawBytes());
        }

        return writer.WrittenSpan.ToArray();
    }

    public static KServeGrpcInferRequest DecodeModelInferRequest(ReadOnlySpan<byte> protobuf)
    {
        string modelName = string.Empty;
        string modelVersion = string.Empty;
        string id = string.Empty;
        Dictionary<string, KServeGrpcParameter>? parameters = null;
        var parsedInputs = new List<ParsedProtoTensor>();
        var requestedOutputs = new List<string>();
        var rawInputContents = new List<ReadOnlyMemory<byte>>();

        var reader = new ProtoReader(protobuf);
        while (!reader.IsAtEnd)
        {
            (int field, WireType wire) = reader.ReadTag();
            switch (field)
            {
                case 1 when wire == WireType.LengthDelimited:
                    modelName = reader.ReadString();
                    break;
                case 2 when wire == WireType.LengthDelimited:
                    modelVersion = reader.ReadString();
                    break;
                case 3 when wire == WireType.LengthDelimited:
                    id = reader.ReadString();
                    break;
                case 4 when wire == WireType.LengthDelimited:
                    parameters ??= new Dictionary<string, KServeGrpcParameter>(StringComparer.Ordinal);
                    ReadParameterMapEntry(reader.ReadLengthDelimitedSpan(), parameters);
                    break;
                case 5 when wire == WireType.LengthDelimited:
                    parsedInputs.Add(DecodeProtoTensor(reader.ReadLengthDelimitedSpan()));
                    break;
                case 6 when wire == WireType.LengthDelimited:
                    requestedOutputs.Add(DecodeRequestedOutputName(reader.ReadLengthDelimitedSpan()));
                    break;
                case 7 when wire == WireType.LengthDelimited:
                    rawInputContents.Add(reader.ReadLengthDelimitedSpan().ToArray());
                    break;
                default:
                    reader.SkipField(wire);
                    break;
            }
        }

        var tensors = MaterializeTensors(parsedInputs, rawInputContents);
        return new KServeGrpcInferRequest(modelName, modelVersion, id, tensors, requestedOutputs, parameters);
    }

    public static byte[] EncodeModelInferResponse(KServeGrpcInferResponse response, bool useRawContents = false)
    {
        ArgumentNullException.ThrowIfNull(response);
        var writer = new ArrayBufferWriter<byte>(256);

        if (!string.IsNullOrEmpty(response.ModelName))
            WriteStringField(writer, 1, response.ModelName);
        if (!string.IsNullOrEmpty(response.ModelVersion))
            WriteStringField(writer, 2, response.ModelVersion);
        if (!string.IsNullOrEmpty(response.Id))
            WriteStringField(writer, 3, response.Id);

        if (response.Parameters != null)
        {
            foreach (var (k, v) in response.Parameters)
                WriteParameterMapEntry(writer, 4, k, v);
        }

        for (int i = 0; i < response.Outputs.Count; i++)
        {
            WriteInferTensor(writer, 5, response.Outputs[i], includeContents: !useRawContents);
        }

        if (useRawContents)
        {
            for (int i = 0; i < response.Outputs.Count; i++)
                WriteBytesField(writer, 6, response.Outputs[i].ToKServeRawBytes());
        }

        return writer.WrittenSpan.ToArray();
    }

    public static KServeGrpcInferResponse DecodeModelInferResponse(ReadOnlySpan<byte> protobuf)
    {
        string modelName = string.Empty;
        string modelVersion = string.Empty;
        string id = string.Empty;
        Dictionary<string, KServeGrpcParameter>? parameters = null;
        var parsedOutputs = new List<ParsedProtoTensor>();
        var rawOutputContents = new List<ReadOnlyMemory<byte>>();

        var reader = new ProtoReader(protobuf);
        while (!reader.IsAtEnd)
        {
            (int field, WireType wire) = reader.ReadTag();
            switch (field)
            {
                case 1 when wire == WireType.LengthDelimited:
                    modelName = reader.ReadString();
                    break;
                case 2 when wire == WireType.LengthDelimited:
                    modelVersion = reader.ReadString();
                    break;
                case 3 when wire == WireType.LengthDelimited:
                    id = reader.ReadString();
                    break;
                case 4 when wire == WireType.LengthDelimited:
                    parameters ??= new Dictionary<string, KServeGrpcParameter>(StringComparer.Ordinal);
                    ReadParameterMapEntry(reader.ReadLengthDelimitedSpan(), parameters);
                    break;
                case 5 when wire == WireType.LengthDelimited:
                    parsedOutputs.Add(DecodeProtoTensor(reader.ReadLengthDelimitedSpan()));
                    break;
                case 6 when wire == WireType.LengthDelimited:
                    rawOutputContents.Add(reader.ReadLengthDelimitedSpan().ToArray());
                    break;
                default:
                    reader.SkipField(wire);
                    break;
            }
        }

        var tensors = MaterializeTensors(parsedOutputs, rawOutputContents);
        return new KServeGrpcInferResponse(modelName, modelVersion, id, tensors, parameters);
    }

    private sealed class ParsedProtoTensor
    {
        public string Name = string.Empty;
        public string DataType = string.Empty;
        public readonly List<long> Shape = [];
        public Dictionary<string, KServeGrpcParameter>? Parameters;
        public ParsedTensorContents? Contents;
    }

    private sealed class ParsedTensorContents
    {
        public readonly List<bool> BoolContents = [];
        public readonly List<int> IntContents = [];
        public readonly List<long> Int64Contents = [];
        public readonly List<uint> UintContents = [];
        public readonly List<ulong> Uint64Contents = [];
        public readonly List<float> Fp32Contents = [];
        public readonly List<double> Fp64Contents = [];
        public readonly List<byte[]> BytesContents = [];
    }

    private static List<ModelTensor> MaterializeTensors(
        List<ParsedProtoTensor> parsed,
        List<ReadOnlyMemory<byte>> rawContents)
    {
        bool hasRaw = rawContents.Count > 0;
        if (hasRaw && rawContents.Count != parsed.Count)
            throw new FormatException($"gRPC raw_contents count ({rawContents.Count}) does not match tensor metadata count ({parsed.Count}).");

        var result = new List<ModelTensor>(parsed.Count);
        for (int i = 0; i < parsed.Count; i++)
        {
            ParsedProtoTensor p = parsed[i];
            if (string.IsNullOrEmpty(p.Name))
                throw new FormatException($"Tensor at index {i} is missing name.");

            ModelDataType dtype = ModelDataTypeExtensions.ParseKServe(p.DataType);
            int[] shape = new int[p.Shape.Count];
            for (int d = 0; d < p.Shape.Count; d++)
                shape[d] = checked((int)p.Shape[d]);

            if (hasRaw)
            {
                result.Add(ModelTensor.FromRawBytes(p.Name, dtype, shape, rawContents[i].Span));
                continue;
            }

            ParsedTensorContents c = p.Contents ?? new ParsedTensorContents();
            result.Add(MaterializeFromContents(p.Name, dtype, shape, c));
        }

        return result;
    }

    private static ModelTensor MaterializeFromContents(string name, ModelDataType dtype, int[] shape, ParsedTensorContents c)
    {
        switch (dtype)
        {
            case ModelDataType.FP32:
                return ModelTensor.FromFloats(name, shape, CollectionsMarshal.AsSpan(c.Fp32Contents));
            case ModelDataType.FP64:
                return ModelTensor.FromDoubles(name, shape, CollectionsMarshal.AsSpan(c.Fp64Contents));
            case ModelDataType.INT32:
                return ModelTensor.FromInt32(name, shape, CollectionsMarshal.AsSpan(c.IntContents));
            case ModelDataType.INT64:
                return ModelTensor.FromInt64(name, shape, CollectionsMarshal.AsSpan(c.Int64Contents));
            case ModelDataType.INT8:
            {
                var arr = new sbyte[c.IntContents.Count];
                for (int i = 0; i < arr.Length; i++)
                    arr[i] = checked((sbyte)c.IntContents[i]);
                return ModelTensor.FromInt8(name, shape, arr);
            }
            case ModelDataType.UINT8:
            {
                int count = c.UintContents.Count > 0 ? c.UintContents.Count : c.IntContents.Count;
                var arr = new byte[count];
                if (c.UintContents.Count > 0)
                {
                    for (int i = 0; i < count; i++)
                        arr[i] = checked((byte)c.UintContents[i]);
                }
                else
                {
                    for (int i = 0; i < count; i++)
                        arr[i] = checked((byte)c.IntContents[i]);
                }
                return ModelTensor.FromUInt8(name, shape, arr);
            }
            case ModelDataType.BOOL:
                return ModelTensor.FromBools(name, shape, CollectionsMarshal.AsSpan(c.BoolContents));
            case ModelDataType.BYTES:
                return ModelTensor.FromBytes(name, shape, c.BytesContents);
            default:
                throw new ArgumentOutOfRangeException(nameof(dtype));
        }
    }

    private static ParsedProtoTensor DecodeProtoTensor(ReadOnlySpan<byte> span)
    {
        var tensor = new ParsedProtoTensor();
        var reader = new ProtoReader(span);
        while (!reader.IsAtEnd)
        {
            (int field, WireType wire) = reader.ReadTag();
            switch (field)
            {
                case 1 when wire == WireType.LengthDelimited:
                    tensor.Name = reader.ReadString();
                    break;
                case 2 when wire == WireType.LengthDelimited:
                    tensor.DataType = reader.ReadString();
                    break;
                case 3 when wire == WireType.LengthDelimited:
                    ReadPackedInt64s(reader.ReadLengthDelimitedSpan(), tensor.Shape);
                    break;
                case 3 when wire == WireType.Varint:
                    tensor.Shape.Add((long)reader.ReadVarint());
                    break;
                case 4 when wire == WireType.LengthDelimited:
                    tensor.Parameters ??= new Dictionary<string, KServeGrpcParameter>(StringComparer.Ordinal);
                    ReadParameterMapEntry(reader.ReadLengthDelimitedSpan(), tensor.Parameters);
                    break;
                case 5 when wire == WireType.LengthDelimited:
                    tensor.Contents = DecodeTensorContents(reader.ReadLengthDelimitedSpan());
                    break;
                default:
                    reader.SkipField(wire);
                    break;
            }
        }
        return tensor;
    }

    private static ParsedTensorContents DecodeTensorContents(ReadOnlySpan<byte> span)
    {
        var contents = new ParsedTensorContents();
        var reader = new ProtoReader(span);
        while (!reader.IsAtEnd)
        {
            (int field, WireType wire) = reader.ReadTag();
            switch (field)
            {
                case 1 when wire == WireType.LengthDelimited:
                    var bReader = new ProtoReader(reader.ReadLengthDelimitedSpan());
                    while (!bReader.IsAtEnd) contents.BoolContents.Add(bReader.ReadVarint() != 0);
                    break;
                case 1 when wire == WireType.Varint:
                    contents.BoolContents.Add(reader.ReadVarint() != 0);
                    break;
                case 2 when wire == WireType.LengthDelimited:
                    var iReader = new ProtoReader(reader.ReadLengthDelimitedSpan());
                    while (!iReader.IsAtEnd) contents.IntContents.Add((int)(long)iReader.ReadVarint());
                    break;
                case 2 when wire == WireType.Varint:
                    contents.IntContents.Add((int)(long)reader.ReadVarint());
                    break;
                case 3 when wire == WireType.LengthDelimited:
                    ReadPackedInt64s(reader.ReadLengthDelimitedSpan(), contents.Int64Contents);
                    break;
                case 3 when wire == WireType.Varint:
                    contents.Int64Contents.Add((long)reader.ReadVarint());
                    break;
                case 4 when wire == WireType.LengthDelimited:
                    var uReader = new ProtoReader(reader.ReadLengthDelimitedSpan());
                    while (!uReader.IsAtEnd) contents.UintContents.Add((uint)uReader.ReadVarint());
                    break;
                case 4 when wire == WireType.Varint:
                    contents.UintContents.Add((uint)reader.ReadVarint());
                    break;
                case 5 when wire == WireType.LengthDelimited:
                    var u64Reader = new ProtoReader(reader.ReadLengthDelimitedSpan());
                    while (!u64Reader.IsAtEnd) contents.Uint64Contents.Add(u64Reader.ReadVarint());
                    break;
                case 5 when wire == WireType.Varint:
                    contents.Uint64Contents.Add(reader.ReadVarint());
                    break;
                case 6 when wire == WireType.LengthDelimited:
                    ReadPackedFloats(reader.ReadLengthDelimitedSpan(), contents.Fp32Contents);
                    break;
                case 6 when wire == WireType.Fixed32:
                    contents.Fp32Contents.Add(reader.ReadFloat());
                    break;
                case 7 when wire == WireType.LengthDelimited:
                    ReadPackedDoubles(reader.ReadLengthDelimitedSpan(), contents.Fp64Contents);
                    break;
                case 7 when wire == WireType.Fixed64:
                    contents.Fp64Contents.Add(reader.ReadDouble());
                    break;
                case 8 when wire == WireType.LengthDelimited:
                    contents.BytesContents.Add(reader.ReadLengthDelimitedSpan().ToArray());
                    break;
                default:
                    reader.SkipField(wire);
                    break;
            }
        }
        return contents;
    }

    private static string DecodeRequestedOutputName(ReadOnlySpan<byte> span)
    {
        string name = string.Empty;
        var reader = new ProtoReader(span);
        while (!reader.IsAtEnd)
        {
            (int field, WireType wire) = reader.ReadTag();
            if (field == 1 && wire == WireType.LengthDelimited)
                name = reader.ReadString();
            else
                reader.SkipField(wire);
        }
        return name;
    }

    private static void ReadParameterMapEntry(ReadOnlySpan<byte> span, Dictionary<string, KServeGrpcParameter> target)
    {
        string key = string.Empty;
        KServeGrpcParameter? val = null;
        var reader = new ProtoReader(span);
        while (!reader.IsAtEnd)
        {
            (int field, WireType wire) = reader.ReadTag();
            switch (field)
            {
                case 1 when wire == WireType.LengthDelimited:
                    key = reader.ReadString();
                    break;
                case 2 when wire == WireType.LengthDelimited:
                    val = DecodeInferParameter(reader.ReadLengthDelimitedSpan());
                    break;
                default:
                    reader.SkipField(wire);
                    break;
            }
        }
        if (!string.IsNullOrEmpty(key) && val != null)
            target[key] = val;
    }

    private static KServeGrpcParameter DecodeInferParameter(ReadOnlySpan<byte> span)
    {
        var reader = new ProtoReader(span);
        while (!reader.IsAtEnd)
        {
            (int field, WireType wire) = reader.ReadTag();
            switch (field)
            {
                case 1 when wire == WireType.Varint:
                    return new KServeGrpcParameter(BoolValue: reader.ReadVarint() != 0);
                case 2 when wire == WireType.Varint:
                    return new KServeGrpcParameter(Int64Value: (long)reader.ReadVarint());
                case 3 when wire == WireType.LengthDelimited:
                    return new KServeGrpcParameter(StringValue: reader.ReadString());
                default:
                    reader.SkipField(wire);
                    break;
            }
        }
        return new KServeGrpcParameter();
    }

    private static void WriteInferTensor(ArrayBufferWriter<byte> outer, int fieldNumber, ModelTensor tensor, bool includeContents)
    {
        var inner = new ArrayBufferWriter<byte>(128);
        WriteStringField(inner, 1, tensor.Name);
        WriteStringField(inner, 2, tensor.DataType.ToKServeString());

        if (tensor.Rank > 0)
        {
            var shapeBuf = new ArrayBufferWriter<byte>(tensor.Rank * 4);
            ReadOnlySpan<int> shape = tensor.ShapeSpan;
            for (int d = 0; d < shape.Length; d++)
                WriteVarint(shapeBuf, (ulong)(long)shape[d]);
            WriteBytesField(inner, 3, shapeBuf.WrittenSpan);
        }

        if (includeContents)
        {
            var contentsBuf = new ArrayBufferWriter<byte>(Math.Max(16, tensor.RawData.Length + 8));
            WriteTensorContents(contentsBuf, tensor);
            if (contentsBuf.WrittenCount > 0)
                WriteBytesField(inner, 5, contentsBuf.WrittenSpan);
        }

        WriteBytesField(outer, fieldNumber, inner.WrittenSpan);
    }

    private static void WriteTensorContents(ArrayBufferWriter<byte> writer, ModelTensor tensor)
    {
        switch (tensor.DataType)
        {
            case ModelDataType.BOOL:
            {
                ReadOnlySpan<byte> raw = tensor.RawData.Span;
                if (raw.Length == 0) return;
                WriteTag(writer, 1, WireType.LengthDelimited);
                WriteVarint(writer, (ulong)raw.Length);
                Span<byte> dst = writer.GetSpan(raw.Length);
                for (int i = 0; i < raw.Length; i++)
                    dst[i] = raw[i] != 0 ? (byte)1 : (byte)0;
                writer.Advance(raw.Length);
                break;
            }
            case ModelDataType.INT32:
            {
                ReadOnlySpan<int> span = tensor.AsInt32Span();
                if (span.Length == 0) return;
                var packed = new ArrayBufferWriter<byte>(span.Length * 4);
                for (int i = 0; i < span.Length; i++)
                    WriteVarint(packed, (ulong)(long)span[i]);
                WriteBytesField(writer, 2, packed.WrittenSpan);
                break;
            }
            case ModelDataType.INT8:
            {
                ReadOnlySpan<sbyte> span = tensor.AsInt8Span();
                if (span.Length == 0) return;
                var packed = new ArrayBufferWriter<byte>(span.Length * 2);
                for (int i = 0; i < span.Length; i++)
                    WriteVarint(packed, (ulong)(long)span[i]);
                WriteBytesField(writer, 2, packed.WrittenSpan);
                break;
            }
            case ModelDataType.INT64:
            {
                ReadOnlySpan<long> span = tensor.AsInt64Span();
                if (span.Length == 0) return;
                var packed = new ArrayBufferWriter<byte>(span.Length * 8);
                for (int i = 0; i < span.Length; i++)
                    WriteVarint(packed, (ulong)span[i]);
                WriteBytesField(writer, 3, packed.WrittenSpan);
                break;
            }
            case ModelDataType.UINT8:
            {
                ReadOnlySpan<byte> span = tensor.AsUInt8Span();
                if (span.Length == 0) return;
                var packed = new ArrayBufferWriter<byte>(span.Length * 2);
                for (int i = 0; i < span.Length; i++)
                    WriteVarint(packed, span[i]);
                WriteBytesField(writer, 4, packed.WrittenSpan);
                break;
            }
            case ModelDataType.FP32:
            {
                ReadOnlySpan<byte> raw = tensor.RawData.Span;
                if (raw.Length == 0) return;
                if (BitConverter.IsLittleEndian)
                {
                    WriteBytesField(writer, 6, raw);
                }
                else
                {
                    ReadOnlySpan<float> floats = tensor.AsFloatSpan();
                    var packed = new ArrayBufferWriter<byte>(floats.Length * 4);
                    Span<byte> dst = packed.GetSpan(floats.Length * 4);
                    for (int i = 0; i < floats.Length; i++)
                        BinaryPrimitives.WriteSingleLittleEndian(dst.Slice(i * 4, 4), floats[i]);
                    packed.Advance(floats.Length * 4);
                    WriteBytesField(writer, 6, packed.WrittenSpan);
                }
                break;
            }
            case ModelDataType.FP64:
            {
                ReadOnlySpan<byte> raw = tensor.RawData.Span;
                if (raw.Length == 0) return;
                if (BitConverter.IsLittleEndian)
                {
                    WriteBytesField(writer, 7, raw);
                }
                else
                {
                    ReadOnlySpan<double> doubles = tensor.AsDoubleSpan();
                    var packed = new ArrayBufferWriter<byte>(doubles.Length * 8);
                    Span<byte> dst = packed.GetSpan(doubles.Length * 8);
                    for (int i = 0; i < doubles.Length; i++)
                        BinaryPrimitives.WriteDoubleLittleEndian(dst.Slice(i * 8, 8), doubles[i]);
                    packed.Advance(doubles.Length * 8);
                    WriteBytesField(writer, 7, packed.WrittenSpan);
                }
                break;
            }
            case ModelDataType.BYTES:
            {
                var items = tensor.BytesElements;
                for (int i = 0; i < items.Count; i++)
                    WriteBytesField(writer, 8, items[i].Span);
                break;
            }
        }
    }

    private static void WriteRequestedOutputTensor(ArrayBufferWriter<byte> outer, int fieldNumber, string outputName)
    {
        var inner = new ArrayBufferWriter<byte>(outputName.Length + 4);
        WriteStringField(inner, 1, outputName);
        WriteBytesField(outer, fieldNumber, inner.WrittenSpan);
    }

    private static void WriteParameterMapEntry(ArrayBufferWriter<byte> outer, int fieldNumber, string key, KServeGrpcParameter val)
    {
        var entry = new ArrayBufferWriter<byte>(32);
        WriteStringField(entry, 1, key);

        var paramBuf = new ArrayBufferWriter<byte>(16);
        if (val.BoolValue.HasValue)
        {
            WriteTag(paramBuf, 1, WireType.Varint);
            WriteVarint(paramBuf, val.BoolValue.Value ? 1UL : 0UL);
        }
        else if (val.Int64Value.HasValue)
        {
            WriteTag(paramBuf, 2, WireType.Varint);
            WriteVarint(paramBuf, (ulong)val.Int64Value.Value);
        }
        else if (val.StringValue != null)
        {
            WriteStringField(paramBuf, 3, val.StringValue);
        }

        WriteBytesField(entry, 2, paramBuf.WrittenSpan);
        WriteBytesField(outer, fieldNumber, entry.WrittenSpan);
    }

    private static bool DecodeSingleBoolField1(ReadOnlySpan<byte> protobuf)
    {
        bool result = false;
        var reader = new ProtoReader(protobuf);
        while (!reader.IsAtEnd)
        {
            (int field, WireType wire) = reader.ReadTag();
            if (field == 1 && wire == WireType.Varint)
                result = reader.ReadVarint() != 0;
            else
                reader.SkipField(wire);
        }
        return result;
    }

    private static void ReadPackedInt64s(ReadOnlySpan<byte> span, List<long> target)
    {
        var reader = new ProtoReader(span);
        while (!reader.IsAtEnd)
            target.Add((long)reader.ReadVarint());
    }

    private static void ReadPackedFloats(ReadOnlySpan<byte> span, List<float> target)
    {
        if (span.Length % 4 != 0)
            throw new FormatException("Invalid packed fp32_contents length.");
        for (int i = 0; i < span.Length; i += 4)
            target.Add(BinaryPrimitives.ReadSingleLittleEndian(span.Slice(i, 4)));
    }

    private static void ReadPackedDoubles(ReadOnlySpan<byte> span, List<double> target)
    {
        if (span.Length % 8 != 0)
            throw new FormatException("Invalid packed fp64_contents length.");
        for (int i = 0; i < span.Length; i += 8)
            target.Add(BinaryPrimitives.ReadDoubleLittleEndian(span.Slice(i, 8)));
    }

    private enum WireType : byte
    {
        Varint = 0,
        Fixed64 = 1,
        LengthDelimited = 2,
        Fixed32 = 5
    }

    private static void WriteTag(IBufferWriter<byte> writer, int fieldNumber, WireType wireType)
        => WriteVarint(writer, ((ulong)fieldNumber << 3) | (ulong)wireType);

    private static void WriteVarint(IBufferWriter<byte> writer, ulong value)
    {
        Span<byte> buf = writer.GetSpan(10);
        int i = 0;
        while (value >= 0x80)
        {
            buf[i++] = (byte)((value & 0x7F) | 0x80);
            value >>= 7;
        }
        buf[i++] = (byte)value;
        writer.Advance(i);
    }

    private static void WriteStringField(IBufferWriter<byte> writer, int fieldNumber, string value)
    {
        int byteCount = Encoding.UTF8.GetByteCount(value);
        WriteTag(writer, fieldNumber, WireType.LengthDelimited);
        WriteVarint(writer, (ulong)byteCount);
        if (byteCount > 0)
        {
            Span<byte> dst = writer.GetSpan(byteCount);
            Encoding.UTF8.GetBytes(value, dst);
            writer.Advance(byteCount);
        }
    }

    private static void WriteBytesField(IBufferWriter<byte> writer, int fieldNumber, ReadOnlySpan<byte> bytes)
    {
        WriteTag(writer, fieldNumber, WireType.LengthDelimited);
        WriteVarint(writer, (ulong)bytes.Length);
        if (!bytes.IsEmpty)
        {
            Span<byte> dst = writer.GetSpan(bytes.Length);
            bytes.CopyTo(dst);
            writer.Advance(bytes.Length);
        }
    }

    private ref struct ProtoReader
    {
        private readonly ReadOnlySpan<byte> _data;
        private int _pos;

        public ProtoReader(ReadOnlySpan<byte> data)
        {
            _data = data;
            _pos = 0;
        }

        public readonly bool IsAtEnd => _pos >= _data.Length;

        public (int FieldNumber, WireType WireType) ReadTag()
        {
            ulong raw = ReadVarint();
            int fieldNumber = (int)(raw >> 3);
            var wireType = (WireType)(raw & 0x07);
            if (fieldNumber <= 0)
                throw new FormatException("Invalid Protobuf field number 0.");
            return (fieldNumber, wireType);
        }

        public ulong ReadVarint()
        {
            ulong result = 0;
            int shift = 0;
            while (_pos < _data.Length)
            {
                byte b = _data[_pos++];
                result |= (ulong)(b & 0x7F) << shift;
                if ((b & 0x80) == 0)
                    return result;
                shift += 7;
                if (shift >= 70)
                    throw new FormatException("Malformed Protobuf varint (exceeds 10 bytes).");
            }
            throw new FormatException("Truncated Protobuf varint.");
        }

        public ReadOnlySpan<byte> ReadLengthDelimitedSpan()
        {
            ulong lenU = ReadVarint();
            if (lenU > (ulong)(_data.Length - _pos))
                throw new FormatException("Truncated Protobuf length-delimited field.");
            int len = (int)lenU;
            ReadOnlySpan<byte> slice = _data.Slice(_pos, len);
            _pos += len;
            return slice;
        }

        public string ReadString() => Encoding.UTF8.GetString(ReadLengthDelimitedSpan());

        public float ReadFloat()
        {
            if (_data.Length - _pos < 4)
                throw new FormatException("Truncated Protobuf fixed32 field.");
            float val = BinaryPrimitives.ReadSingleLittleEndian(_data.Slice(_pos, 4));
            _pos += 4;
            return val;
        }

        public double ReadDouble()
        {
            if (_data.Length - _pos < 8)
                throw new FormatException("Truncated Protobuf fixed64 field.");
            double val = BinaryPrimitives.ReadDoubleLittleEndian(_data.Slice(_pos, 8));
            _pos += 8;
            return val;
        }

        public void SkipField(WireType wire)
        {
            switch (wire)
            {
                case WireType.Varint:
                    _ = ReadVarint();
                    break;
                case WireType.Fixed64:
                    if (_data.Length - _pos < 8) throw new FormatException("Truncated Protobuf fixed64 field.");
                    _pos += 8;
                    break;
                case WireType.LengthDelimited:
                    _ = ReadLengthDelimitedSpan();
                    break;
                case WireType.Fixed32:
                    if (_data.Length - _pos < 4) throw new FormatException("Truncated Protobuf fixed32 field.");
                    _pos += 4;
                    break;
                default:
                    throw new FormatException($"Unsupported Protobuf wire type {(int)wire}.");
            }
        }
    }
}
