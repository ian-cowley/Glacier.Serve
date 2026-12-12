namespace Glacier.Serve.Routing;

using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Text;
using System.Threading;
using Glacier.Serve.Diagnostics;

/// <summary>
/// True compressed UTF-8 prefix &amp; parametric segment Radix Tree router.
/// Matches incoming HTTP paths directly over <see cref="ReadOnlySpan{T}"/> of <see cref="byte"/>
/// with zero intermediate string or segment-array heap allocations on static routes,
/// stripping query strings (<c>?...</c>) in place and decoding UTF-8 parameter slices only on match.
/// Supports both <c>{param}</c> and <c>:param</c> route parameter syntax.
/// Thread-safe for concurrent <see cref="AddRoute"/> and lock-free <see cref="TryMatch"/> via copy-on-write snapshots.
/// </summary>
public sealed class RadixTreeRouter : IRouter
{
    private const int MethodCount = 8;

    private sealed class HandlerEntry
    {
        public required RequestDelegate Handler { get; init; }
        public required string[] ParamNames { get; init; }
    }

    private sealed class RadixNode
    {
        public byte[] Prefix;
        public byte[] StaticFirstBytes = [];
        public RadixNode[] StaticChildren = [];
        public RadixNode? ParametricChild;
        public readonly HandlerEntry?[] Handlers = new HandlerEntry?[MethodCount];

        public RadixNode(byte[] prefix)
        {
            Prefix = prefix;
        }

        public RadixNode CloneDeep()
        {
            var copy = new RadixNode(Prefix);
            Array.Copy(Handlers, copy.Handlers, MethodCount);
            if (ParametricChild != null)
            {
                copy.ParametricChild = ParametricChild.CloneDeep();
            }
            if (StaticChildren.Length > 0)
            {
                var firstBytes = new byte[StaticChildren.Length];
                var children = new RadixNode[StaticChildren.Length];
                for (int i = 0; i < StaticChildren.Length; i++)
                {
                    RadixNode clonedChild = StaticChildren[i].CloneDeep();
                    children[i] = clonedChild;
                    firstBytes[i] = clonedChild.Prefix[0];
                }
                copy.StaticFirstBytes = firstBytes;
                copy.StaticChildren = children;
            }
            return copy;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public RadixNode? FindStaticChildByFirstByte(byte firstByte)
        {
            byte[] firstBytes = StaticFirstBytes;
            if (firstBytes.Length == 0)
                return null;
            if (firstBytes.Length == 1)
                return firstBytes[0] == firstByte ? StaticChildren[0] : null;

            int idx = firstBytes.AsSpan().IndexOf(firstByte);
            return idx >= 0 ? StaticChildren[idx] : null;
        }

        public void AddOrReplaceStaticChild(RadixNode child)
        {
            byte first = child.Prefix[0];
            for (int i = 0; i < StaticFirstBytes.Length; i++)
            {
                if (StaticFirstBytes[i] == first)
                {
                    StaticChildren[i] = child;
                    return;
                }
            }

            var expandedFirstBytes = new byte[StaticFirstBytes.Length + 1];
            Array.Copy(StaticFirstBytes, expandedFirstBytes, StaticFirstBytes.Length);
            expandedFirstBytes[^1] = first;
            StaticFirstBytes = expandedFirstBytes;

            var expanded = new RadixNode[StaticChildren.Length + 1];
            Array.Copy(StaticChildren, expanded, StaticChildren.Length);
            expanded[^1] = child;
            StaticChildren = expanded;
        }
    }

    private sealed class RouterState
    {
        public readonly RadixNode Root;
        public readonly int MaxParams;

        public RouterState(RadixNode root, int maxParams)
        {
            Root = root;
            MaxParams = maxParams;
        }
    }

    private readonly Lock _writeLock = new();
    private RouterState _state = new(new RadixNode([]), 0);

    public void AddRoute(HttpMethod method, string routeTemplate, RequestDelegate handler)
    {
        ArgumentNullException.ThrowIfNull(handler);

        if (string.IsNullOrEmpty(routeTemplate))
            routeTemplate = "/";

        // Strip any accidental query string on template registration
        int qIdx = routeTemplate.IndexOf('?');
        if (qIdx >= 0)
            routeTemplate = routeTemplate[..qIdx];

        if (!routeTemplate.StartsWith('/'))
            routeTemplate = "/" + routeTemplate;

        while (routeTemplate.Length > 1 && routeTemplate.EndsWith('/'))
            routeTemplate = routeTemplate[..^1];

        int methodIdx = (int)method;
        if ((uint)methodIdx >= MethodCount)
            throw new ArgumentOutOfRangeException(nameof(method));

        lock (_writeLock)
        {
            RouterState prev = _state;
            RadixNode newRoot = prev.Root.CloneDeep();
            var paramNames = new List<string>(4);
            RadixNode current = newRoot;

            int cursor = 0;
            int staticStart = 0;

            while (cursor < routeTemplate.Length)
            {
                // Detect parameter start right after '/' as either '{name}' or ':name'
                if (cursor > 0 && routeTemplate[cursor - 1] == '/' &&
                    (routeTemplate[cursor] == '{' || routeTemplate[cursor] == ':'))
                {
                    // Flush preceding static bytes (including the '/' right before the parameter)
                    if (cursor > staticStart)
                    {
                        byte[] staticBytes = Encoding.UTF8.GetBytes(routeTemplate, staticStart, cursor - staticStart);
                        current = InsertStaticPrefix(current, staticBytes);
                    }

                    string paramName;
                    if (routeTemplate[cursor] == '{')
                    {
                        int closeBrace = routeTemplate.IndexOf('}', cursor + 1);
                        if (closeBrace < 0)
                            throw new ArgumentException($"Unclosed route parameter brace in template '{routeTemplate}'.", nameof(routeTemplate));

                        paramName = routeTemplate[(cursor + 1)..closeBrace];
                        cursor = closeBrace + 1;
                    }
                    else
                    {
                        int nextSlash = routeTemplate.IndexOf('/', cursor + 1);
                        int end = nextSlash >= 0 ? nextSlash : routeTemplate.Length;
                        paramName = routeTemplate[(cursor + 1)..end];
                        cursor = end;
                    }

                    if (string.IsNullOrEmpty(paramName))
                        throw new ArgumentException($"Empty route parameter name in template '{routeTemplate}'.", nameof(routeTemplate));

                    paramNames.Add(paramName);
                    current.ParametricChild ??= new RadixNode([]);
                    current = current.ParametricChild;
                    staticStart = cursor;
                    continue;
                }

                cursor++;
            }

            if (cursor > staticStart)
            {
                byte[] trailingStatic = Encoding.UTF8.GetBytes(routeTemplate, staticStart, cursor - staticStart);
                current = InsertStaticPrefix(current, trailingStatic);
            }

            int newMaxParams = Math.Max(prev.MaxParams, paramNames.Count);

            current.Handlers[methodIdx] = new HandlerEntry
            {
                Handler = handler,
                ParamNames = paramNames.Count == 0 ? [] : paramNames.ToArray()
            };

            Volatile.Write(ref _state, new RouterState(newRoot, newMaxParams));
        }
    }

    private static RadixNode InsertStaticPrefix(RadixNode parent, ReadOnlySpan<byte> prefix)
    {
        RadixNode current = parent;
        ReadOnlySpan<byte> remaining = prefix;

        while (!remaining.IsEmpty)
        {
            RadixNode? child = current.FindStaticChildByFirstByte(remaining[0]);
            if (child == null)
            {
                var leaf = new RadixNode(remaining.ToArray());
                current.AddOrReplaceStaticChild(leaf);
                return leaf;
            }

            ReadOnlySpan<byte> childPrefix = child.Prefix;
            int lcp = CommonPrefixLength(remaining, childPrefix);

            if (lcp < childPrefix.Length)
            {
                // Split existing edge at LCP on the private cloned snapshot before publishing.
                var splitNode = new RadixNode(childPrefix[..lcp].ToArray());
                current.AddOrReplaceStaticChild(splitNode);
                child.Prefix = childPrefix[lcp..].ToArray();
                splitNode.AddOrReplaceStaticChild(child);
                child = splitNode;
            }

            remaining = remaining[lcp..];
            current = child;
        }

        return current;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int CommonPrefixLength(ReadOnlySpan<byte> a, ReadOnlySpan<byte> b)
    {
        return a.CommonPrefixLength(b);
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public bool TryMatch(HttpMethod method, ReadOnlySpan<byte> path, out RouteMatch match)
    {
        match = default;
        int methodIdx = (int)method;
        if ((uint)methodIdx >= MethodCount || path.IsEmpty)
            return false;

        // Strip query string (?...) directly on the UTF-8 byte span
        int qIdx = path.IndexOf((byte)'?');
        ReadOnlySpan<byte> cleanPath = qIdx >= 0 ? path.Slice(0, qIdx) : path;
        if (cleanPath.IsEmpty)
            return false;

        // Strip trailing '/' when not root "/"
        while (cleanPath.Length > 1 && cleanPath[^1] == (byte)'/')
        {
            cleanPath = cleanPath.Slice(0, cleanPath.Length - 1);
        }

        RouterState state = Volatile.Read(ref _state);
        if (state.MaxParams == 0)
        {
            return MatchStaticOnly(state.Root, methodIdx, cleanPath, out match);
        }

        int capCapacity = Math.Max(8, state.MaxParams);
        Span<(int Offset, int Length)> captures = capCapacity <= 16
            ? stackalloc (int Offset, int Length)[capCapacity]
            : new (int Offset, int Length)[capCapacity];

        return MatchNode(state.Root, methodIdx, cleanPath, 0, captures, 0, out match);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool MatchStaticOnly(RadixNode root, int methodIdx, ReadOnlySpan<byte> cleanPath, out RouteMatch match)
    {
        RadixNode current = root;
        int offset = 0;

        while (offset < cleanPath.Length)
        {
            RadixNode? child = current.FindStaticChildByFirstByte(cleanPath[offset]);
            if (child == null)
            {
                match = default;
                return false;
            }

            byte[] edge = child.Prefix;
            if (!cleanPath.Slice(offset).StartsWith(edge))
            {
                match = default;
                return false;
            }

            offset += edge.Length;
            current = child;
        }

        HandlerEntry? entry = current.Handlers[methodIdx];
        if (entry != null)
        {
            match = new RouteMatch(entry.Handler, []);
            return true;
        }

        match = default;
        return false;
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static bool MatchNode(
        RadixNode node,
        int methodIdx,
        ReadOnlySpan<byte> cleanPath,
        int offset,
        Span<(int Offset, int Length)> captures,
        int paramDepth,
        out RouteMatch match)
    {
        while (true)
        {
            if (offset == cleanPath.Length)
            {
                HandlerEntry? entry = node.Handlers[methodIdx];
                if (entry != null)
                {
                    if (paramDepth == 0 || entry.ParamNames.Length == 0)
                    {
                        match = new RouteMatch(entry.Handler, []);
                    }
                    else
                    {
                        int count = Math.Min(paramDepth, entry.ParamNames.Length);
                        var routeParams = new RouteParameter[count];
                        for (int i = 0; i < count; i++)
                        {
                            var (segOffset, segLen) = captures[i];
                            ReadOnlySpan<byte> rawSeg = cleanPath.Slice(segOffset, segLen);
                            string val = Encoding.UTF8.GetString(rawSeg);
                            if (rawSeg.IndexOf((byte)'%') >= 0)
                            {
                                try
                                {
                                    val = Uri.UnescapeDataString(val);
                                }
                                catch (UriFormatException ex)
                                {
                                    GlacierDiagnostics.LogDebug($"[Glacier.Serve] Invalid percent-encoding in route parameter '{entry.ParamNames[i]}': {ex.Message}");
                                }
                            }
                            routeParams[i] = new RouteParameter(entry.ParamNames[i], val);
                        }
                        match = new RouteMatch(entry.Handler, routeParams);
                    }
                    return true;
                }

                match = default;
                return false;
            }

            // 1. Prioritize static prefix edge match (fast iterative walk when no ParametricChild fallback is needed)
            RadixNode? staticChild = node.FindStaticChildByFirstByte(cleanPath[offset]);
            RadixNode? paramChild = node.ParametricChild;

            if (staticChild != null)
            {
                byte[] edge = staticChild.Prefix;
                if (cleanPath.Slice(offset).StartsWith(edge))
                {
                    if (paramChild == null)
                    {
                        // Zero-recursion tail walk when only static branch can apply
                        node = staticChild;
                        offset += edge.Length;
                        continue;
                    }

                    if (MatchNode(staticChild, methodIdx, cleanPath, offset + edge.Length, captures, paramDepth, out match))
                    {
                        return true;
                    }
                }
            }

            // 2. Fallback to parametric segment edge up to next '/'
            if (paramChild != null)
            {
                ReadOnlySpan<byte> slice = cleanPath.Slice(offset);
                int slashIdx = slice.IndexOf((byte)'/');
                int segLen = slashIdx >= 0 ? slashIdx : slice.Length;
                if (segLen > 0)
                {
                    byte[] firstBytes = paramChild.StaticFirstBytes;
                    if (firstBytes.Length > 0)
                    {
                        ReadOnlySpan<byte> segment = slice.Slice(0, segLen);
                        for (int i = 0; i < firstBytes.Length; i++)
                        {
                            byte fb = firstBytes[i];
                            if (fb == (byte)'/')
                                continue;

                            RadixNode suffixChild = paramChild.StaticChildren[i];
                            byte[] suffix = suffixChild.Prefix;
                            int sepIdx = segment.LastIndexOf(fb);
                            if (sepIdx > 0 && segment.Slice(sepIdx).StartsWith(suffix))
                            {
                                captures[paramDepth] = (offset, sepIdx);
                                if (MatchNode(suffixChild, methodIdx, cleanPath, offset + sepIdx + suffix.Length, captures, paramDepth + 1, out match))
                                    return true;
                            }
                        }
                    }

                    captures[paramDepth] = (offset, segLen);
                    node = paramChild;
                    offset += segLen;
                    paramDepth++;
                    continue;
                }
            }

            match = default;
            return false;
        }
    }
}
