namespace Glacier.Serve.Parsing;

using System;
using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using Glacier.Serve.Routing;

public enum HttpProtocolVersion : byte
{
    Unknown = 0,
    Http10 = 1,
    Http11 = 2
}

/// <summary>
/// Hardware-accelerated HTTP/1.1 delimiter and header parser using Vector512/Vector256/Vector128 and SearchValues intrinsics.
/// </summary>
public static class HttpSimdParser
{
    private const ulong Http11LittleEndian = 0x312E312F50545448UL; // "HTTP/1.1"
    private const ulong Http10LittleEndian = 0x302E312F50545448UL; // "HTTP/1.0"

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int IndexOfByteVector256(ReadOnlySpan<byte> span, byte value)
    {
        return span.IndexOf(value);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int IndexOfCrlfVector256(ReadOnlySpan<byte> span)
    {
        return span.IndexOfAny((byte)'\r', (byte)'\n');
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool ContainsInvalidTokenOrMethodByte(ReadOnlySpan<byte> span)
    {
        int len = span.Length;
        ref byte src = ref MemoryMarshal.GetReference(span);

        if (Vector256.IsHardwareAccelerated && len >= 32)
        {
            var vLow = Vector256.Create((byte)0x20);
            var vDel = Vector256.Create((byte)0x7E);
            for (int i = 0; i <= len - 32; i += 32)
            {
                var v = Vector256.LoadUnsafe(ref src, (nuint)i);
                var bad = Vector256.BitwiseOr(Vector256.LessThanOrEqual(v, vLow), Vector256.GreaterThan(v, vDel));
                if (Vector256.ExtractMostSignificantBits(bad) != 0)
                    return true;
            }
            var tail = Vector256.LoadUnsafe(ref src, (nuint)(len - 32));
            var tailBad = Vector256.BitwiseOr(Vector256.LessThanOrEqual(tail, vLow), Vector256.GreaterThan(tail, vDel));
            return Vector256.ExtractMostSignificantBits(tailBad) != 0;
        }

        if (Vector128.IsHardwareAccelerated && len >= 16)
        {
            var vLow = Vector128.Create((byte)0x20);
            var vDel = Vector128.Create((byte)0x7E);
            for (int i = 0; i <= len - 16; i += 16)
            {
                var v = Vector128.LoadUnsafe(ref src, (nuint)i);
                var bad = Vector128.BitwiseOr(Vector128.LessThanOrEqual(v, vLow), Vector128.GreaterThan(v, vDel));
                if (Vector128.ExtractMostSignificantBits(bad) != 0)
                    return true;
            }
            var tail = Vector128.LoadUnsafe(ref src, (nuint)(len - 16));
            var tailBad = Vector128.BitwiseOr(Vector128.LessThanOrEqual(tail, vLow), Vector128.GreaterThan(tail, vDel));
            return Vector128.ExtractMostSignificantBits(tailBad) != 0;
        }

        for (int i = 0; i < len; i++)
        {
            byte b = Unsafe.Add(ref src, i);
            if (b <= 0x20 || b >= 0x7F)
                return true;
        }
        return false;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool ContainsInvalidPathByte(ReadOnlySpan<byte> span)
    {
        int len = span.Length;
        ref byte src = ref MemoryMarshal.GetReference(span);

        if (Vector256.IsHardwareAccelerated && len >= 32)
        {
            var vLow = Vector256.Create((byte)0x20);
            var vDel = Vector256.Create((byte)0x7F);
            for (int i = 0; i <= len - 32; i += 32)
            {
                var v = Vector256.LoadUnsafe(ref src, (nuint)i);
                var bad = Vector256.BitwiseOr(Vector256.LessThanOrEqual(v, vLow), Vector256.Equals(v, vDel));
                if (Vector256.ExtractMostSignificantBits(bad) != 0)
                    return true;
            }
            var tail = Vector256.LoadUnsafe(ref src, (nuint)(len - 32));
            var tailBad = Vector256.BitwiseOr(Vector256.LessThanOrEqual(tail, vLow), Vector256.Equals(tail, vDel));
            return Vector256.ExtractMostSignificantBits(tailBad) != 0;
        }

        if (Vector128.IsHardwareAccelerated && len >= 16)
        {
            var vLow = Vector128.Create((byte)0x20);
            var vDel = Vector128.Create((byte)0x7F);
            for (int i = 0; i <= len - 16; i += 16)
            {
                var v = Vector128.LoadUnsafe(ref src, (nuint)i);
                var bad = Vector128.BitwiseOr(Vector128.LessThanOrEqual(v, vLow), Vector128.Equals(v, vDel));
                if (Vector128.ExtractMostSignificantBits(bad) != 0)
                    return true;
            }
            var tail = Vector128.LoadUnsafe(ref src, (nuint)(len - 16));
            var tailBad = Vector128.BitwiseOr(Vector128.LessThanOrEqual(tail, vLow), Vector128.Equals(tail, vDel));
            return Vector128.ExtractMostSignificantBits(tailBad) != 0;
        }

        for (int i = 0; i < len; i++)
        {
            byte b = Unsafe.Add(ref src, i);
            if (b <= 0x20 || b == 0x7F)
                return true;
        }
        return false;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool ContainsInvalidHeaderValueByte(ReadOnlySpan<byte> span)
    {
        int len = span.Length;
        ref byte src = ref MemoryMarshal.GetReference(span);

        if (Vector256.IsHardwareAccelerated && len >= 32)
        {
            var vCtlLimit = Vector256.Create((byte)0x20);
            var vTab = Vector256.Create((byte)0x09);
            var vDel = Vector256.Create((byte)0x7F);
            for (int i = 0; i <= len - 32; i += 32)
            {
                var v = Vector256.LoadUnsafe(ref src, (nuint)i);
                var ctlNotTab = Vector256.AndNot(Vector256.LessThan(v, vCtlLimit), Vector256.Equals(v, vTab));
                var bad = Vector256.BitwiseOr(ctlNotTab, Vector256.Equals(v, vDel));
                if (Vector256.ExtractMostSignificantBits(bad) != 0)
                    return true;
            }
            var tail = Vector256.LoadUnsafe(ref src, (nuint)(len - 32));
            var tailCtlNotTab = Vector256.AndNot(Vector256.LessThan(tail, vCtlLimit), Vector256.Equals(tail, vTab));
            var tailBad = Vector256.BitwiseOr(tailCtlNotTab, Vector256.Equals(tail, vDel));
            return Vector256.ExtractMostSignificantBits(tailBad) != 0;
        }

        if (Vector128.IsHardwareAccelerated && len >= 16)
        {
            var vCtlLimit = Vector128.Create((byte)0x20);
            var vTab = Vector128.Create((byte)0x09);
            var vDel = Vector128.Create((byte)0x7F);
            for (int i = 0; i <= len - 16; i += 16)
            {
                var v = Vector128.LoadUnsafe(ref src, (nuint)i);
                var ctlNotTab = Vector128.AndNot(Vector128.LessThan(v, vCtlLimit), Vector128.Equals(v, vTab));
                var bad = Vector128.BitwiseOr(ctlNotTab, Vector128.Equals(v, vDel));
                if (Vector128.ExtractMostSignificantBits(bad) != 0)
                    return true;
            }
            var tail = Vector128.LoadUnsafe(ref src, (nuint)(len - 16));
            var tailCtlNotTab = Vector128.AndNot(Vector128.LessThan(tail, vCtlLimit), Vector128.Equals(tail, vTab));
            var tailBad = Vector128.BitwiseOr(tailCtlNotTab, Vector128.Equals(tail, vDel));
            return Vector128.ExtractMostSignificantBits(tailBad) != 0;
        }

        for (int i = 0; i < len; i++)
        {
            byte b = Unsafe.Add(ref src, i);
            if ((b < 0x20 && b != 0x09) || b == 0x7F)
                return true;
        }
        return false;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static bool TryParseRequestLine(
        ReadOnlySpan<byte> buffer,
        out ReadOnlySpan<byte> method,
        out ReadOnlySpan<byte> path,
        out int bytesConsumed)
        => TryParseRequestLine(buffer, out method, out path, out _, out bytesConsumed);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static bool TryParseRequestLine(
        ReadOnlySpan<byte> buffer,
        out ReadOnlySpan<byte> method,
        out ReadOnlySpan<byte> path,
        out HttpProtocolVersion version,
        out int bytesConsumed)
    {
        method = default;
        path = default;
        version = HttpProtocolVersion.Unknown;
        bytesConsumed = 0;

        int eol = buffer.IndexOfAny((byte)'\r', (byte)'\n');
        if (eol < 0 || eol + 1 >= buffer.Length || buffer[eol] != (byte)'\r' || buffer[eol + 1] != (byte)'\n')
            return false;

        ReadOnlySpan<byte> line = buffer.Slice(0, eol);

        // 1. Locate first space delimiter separating HTTP Method and Path
        int firstSpace = line.IndexOf((byte)' ');
        if (firstSpace <= 0)
            return false;

        ReadOnlySpan<byte> methodSpan = line.Slice(0, firstSpace);
        if (ContainsInvalidTokenOrMethodByte(methodSpan))
            return false;

        ReadOnlySpan<byte> remaining = line.Slice(firstSpace + 1);

        // 2. Locate second space separating Path and HTTP Version
        int secondSpace = remaining.IndexOf((byte)' ');
        if (secondSpace <= 0)
            return false;

        ReadOnlySpan<byte> pathSpan = remaining.Slice(0, secondSpace);
        if (ContainsInvalidPathByte(pathSpan))
            return false;

        ReadOnlySpan<byte> versionSpan = remaining.Slice(secondSpace + 1);
        if (versionSpan.Length != 8)
            return false;

        if (BitConverter.IsLittleEndian)
        {
            ulong rawVer = Unsafe.ReadUnaligned<ulong>(ref MemoryMarshal.GetReference(versionSpan));
            if (rawVer == Http11LittleEndian)
                version = HttpProtocolVersion.Http11;
            else if (rawVer == Http10LittleEndian)
                version = HttpProtocolVersion.Http10;
            else
                return false;
        }
        else
        {
            if (versionSpan.SequenceEqual("HTTP/1.1"u8))
                version = HttpProtocolVersion.Http11;
            else if (versionSpan.SequenceEqual("HTTP/1.0"u8))
                version = HttpProtocolVersion.Http10;
            else
                return false;
        }

        method = methodSpan;
        path = pathSpan;
        bytesConsumed = eol + 2;
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static bool TryParseHeader(
        ReadOnlySpan<byte> buffer,
        out ReadOnlySpan<byte> headerName,
        out ReadOnlySpan<byte> headerValue,
        out int bytesConsumed)
    {
        headerName = default;
        headerValue = default;
        bytesConsumed = 0;

        int eol = buffer.IndexOfAny((byte)'\r', (byte)'\n');
        if (eol < 0 || eol + 1 >= buffer.Length || buffer[eol] != (byte)'\r' || buffer[eol + 1] != (byte)'\n')
            return false;

        ReadOnlySpan<byte> line = buffer.Slice(0, eol);
        int colonIdx = line.IndexOf((byte)':');
        if (colonIdx <= 0)
            return false;

        ReadOnlySpan<byte> nameSpan = line.Slice(0, colonIdx);
        if (ContainsInvalidTokenOrMethodByte(nameSpan))
            return false;

        ReadOnlySpan<byte> valSpan = line.Slice(colonIdx + 1);

        // RFC 9110 §5.5: Reject NUL and CTL characters (except HTAB) in field values
        if (ContainsInvalidHeaderValueByte(valSpan))
            return false;

        // RFC 9110 §5.5: Trim leading and trailing OWS
        int valStart = 0;
        int valEnd = valSpan.Length;
        ref byte pVal = ref MemoryMarshal.GetReference(valSpan);
        while (valStart < valEnd)
        {
            byte b = Unsafe.Add(ref pVal, valStart);
            if (b != (byte)' ' && b != (byte)'\t')
                break;
            valStart++;
        }
        while (valEnd > valStart)
        {
            byte b = Unsafe.Add(ref pVal, valEnd - 1);
            if (b != (byte)' ' && b != (byte)'\t')
                break;
            valEnd--;
        }

        headerName = nameSpan;
        headerValue = valSpan.Slice(valStart, valEnd - valStart);
        bytesConsumed = eol + 2;
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static HttpMethod ParseMethod(ReadOnlySpan<byte> method)
    {
        if (BitConverter.IsLittleEndian)
        {
            ref byte src = ref MemoryMarshal.GetReference(method);
            switch (method.Length)
            {
                case 3:
                    ushort first2 = Unsafe.ReadUnaligned<ushort>(ref src);
                    byte third = Unsafe.Add(ref src, 2);
                    if (first2 == 0x4547 && third == (byte)'T') return HttpMethod.Get;
                    if (first2 == 0x5550 && third == (byte)'T') return HttpMethod.Put;
                    return HttpMethod.Unknown;

                case 4:
                    uint v4 = Unsafe.ReadUnaligned<uint>(ref src);
                    if (v4 == 0x54534F50U) return HttpMethod.Post;
                    if (v4 == 0x44414548U) return HttpMethod.Head;
                    return HttpMethod.Unknown;

                case 5:
                    if (Unsafe.ReadUnaligned<uint>(ref src) == 0x43544150U && Unsafe.Add(ref src, 4) == (byte)'H')
                        return HttpMethod.Patch;
                    return HttpMethod.Unknown;

                case 6:
                    if (Unsafe.ReadUnaligned<uint>(ref src) == 0x454C4544U &&
                        Unsafe.ReadUnaligned<ushort>(ref Unsafe.Add(ref src, 4)) == 0x4554)
                        return HttpMethod.Delete;
                    return HttpMethod.Unknown;

                case 7:
                    if (Unsafe.ReadUnaligned<uint>(ref src) == 0x4954504FU &&
                        Unsafe.ReadUnaligned<ushort>(ref Unsafe.Add(ref src, 4)) == 0x4E4F &&
                        Unsafe.Add(ref src, 6) == (byte)'S')
                        return HttpMethod.Options;
                    return HttpMethod.Unknown;

                default:
                    return HttpMethod.Unknown;
            }
        }

        if (method.SequenceEqual("GET"u8)) return HttpMethod.Get;
        if (method.SequenceEqual("POST"u8)) return HttpMethod.Post;
        if (method.SequenceEqual("PUT"u8)) return HttpMethod.Put;
        if (method.SequenceEqual("DELETE"u8)) return HttpMethod.Delete;
        if (method.SequenceEqual("PATCH"u8)) return HttpMethod.Patch;
        if (method.SequenceEqual("HEAD"u8)) return HttpMethod.Head;
        if (method.SequenceEqual("OPTIONS"u8)) return HttpMethod.Options;
        return HttpMethod.Unknown;
    }
}
