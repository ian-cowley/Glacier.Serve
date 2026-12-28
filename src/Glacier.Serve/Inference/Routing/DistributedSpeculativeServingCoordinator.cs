namespace Glacier.Serve.Inference.Routing;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Net;
using System.Net.Sockets;
using System.Runtime.CompilerServices;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Cluster.Inference.Pipeline;
using Glacier.Cluster.Protocol;
using Glacier.Cluster.Protocol.Inference;
using Glacier.Cluster.Transport;
using Glacier.Serve.Core;
using Glacier.Serve.Diagnostics;
using Glacier.Serve.Serialization;

/// <summary>
/// Zero-allocation token text lookup used by <see cref="SaguaroServingCoordinator"/> and
/// <see cref="SaguaroDiscoTargetServer"/> to advance <see cref="JuDiDivergenceGate"/> without string allocations.
/// </summary>
public delegate ReadOnlySpan<char> SaguaroTokenTextResolver(int tokenId);

/// <summary>
/// Zero-allocation target verifier evaluation callback for a single draft token position.
/// </summary>
public delegate void SaguaroTargetEvaluateTokenCallback(
    ulong sequenceId,
    int seqPos,
    int draftTokenId,
    out int targetArgmaxTokenId,
    out float targetProbOfDraft,
    out float targetMaxProb);

/// <summary>
/// Zero-allocation target callback returning the bonus token at <paramref name="seqPosAfterAccepted"/>
/// when all draft tokens in a round are accepted. Return <c>-1</c> when end-of-sequence is reached.
/// </summary>
public delegate int SaguaroTargetBonusTokenCallback(ulong sequenceId, int seqPosAfterAccepted);

/// <summary>
/// Optional OpenAI chat handler executed by <see cref="ClusterModelRouter.ForwardAsync"/> when live
/// Saguaro/DISCO/JuDi speculation is attached for a request.
/// </summary>
public delegate ValueTask<ChatCompletionResponse?> SaguaroChatCompletionHandler(
    RoutingRequestFeatures features,
    ReadOnlyMemory<byte> originalBody,
    ModelNodeConfig selectedTargetNode,
    SaguaroServingCoordinator coordinator,
    CancellationToken ct);

/// <summary>
/// Result returned by <see cref="SaguaroServingCoordinator.RunSpeculativeSession"/>.
/// </summary>
public sealed class SaguaroSessionResult
{
    public ulong SequenceId { get; init; }
    public int RoundsExecuted { get; init; }
    public int[] CommittedTokenIds { get; init; } = [];
    public string GeneratedText { get; init; } = string.Empty;
    public long ProtectedSpanEvaluations { get; init; }
    public long ProtectedSpanNonExactAccepts { get; init; }
    public long JuDiRelaxedAccepts { get; init; }
    public long ExactAccepts { get; init; }
    public double CacheHitRate { get; init; }
    public double MeanWireRttMs { get; init; }
    public double MeanDraftStallMs { get; init; }
}

/// <summary>
/// Live Cross-PC Async Saguaro + 128-byte DISCO + opt-in JuDi speculative serving coordinator wired
/// into <see cref="ClusterModelRouter"/>.
/// Wraps <see cref="SaguaroFanoutCoordinator"/> and <see cref="JuDiDivergenceGate"/> from
/// <c>Glacier.Cluster</c> with zero GC heap allocations on the steady-state round loop and lock-free
/// telemetry for <c>GET /api/router/status</c>.
/// </summary>
public sealed class SaguaroServingCoordinator : IDisposable
{
    private readonly SaguaroSpeculationConfig _config;
    private readonly SaguaroFanoutCoordinator _inner;
    private readonly JuDiDivergenceGate _zoneGate;
    private long _judiExactAccepts;
    private long _judiRelaxedAccepts;
    private long _judiRejects;
    private long _judiProtectedSpanEvals;
    private long _judiProtectedNonExactAccepts;
    private int _disposed;

    public SaguaroSpeculationConfig Config => _config;
    public SaguaroFanoutCoordinator InnerCoordinator => _inner;
    public JuDiDivergenceGate ZoneGate => _zoneGate;

    public SaguaroServingCoordinator(SaguaroSpeculationConfig config)
    {
        ArgumentNullException.ThrowIfNull(config);
        config.Validate();
        _config = config;
        _inner = new SaguaroFanoutCoordinator(config.FanoutBudget, config.AlphaEstimate);
        _zoneGate = new JuDiDivergenceGate(enabled: config.EnableJuDi, tau: config.JuDiTau);
    }

    /// <summary>
    /// Seeds the coordinator's JuDi delimiter state machine for a new sequence prompt prefix.
    /// Zero heap allocations.
    /// </summary>
    public void BeginSequence(ReadOnlySpan<char> promptPrefix = default)
    {
        _inner.ResetSequenceState();
        _zoneGate.SeedContext(promptPrefix);
    }

    /// <summary>
    /// Executes one zero-allocation overlapped Saguaro/DISCO speculative round over a connected
    /// <c>TCP_NODELAY</c> socket, advancing the coordinator's <see cref="JuDiDivergenceGate"/> zone state
    /// with committed tokens and updating live router telemetry.
    /// </summary>
    public bool ExecuteOverlappedRoundZeroAlloc(
        Socket targetSocket,
        ulong sequenceId,
        int currentSeqPos,
        int prevDraftLen,
        int prevAcceptedCount,
        int prevBonusTokenId,
        ReadOnlySpan<int> acceptAllBonusPredictions,
        SaguaroSyncDraftCallback syncDraftCallback,
        SaguaroPrefetchCallback? asyncPrefetchCallback,
        SaguaroTokenTextResolver tokenTextResolver,
        out DiscoVerifyHeader verifyHeader,
        out DiscoVerifyPayload verifyPayload)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentNullException.ThrowIfNull(tokenTextResolver);

        JuDiSpanZone preZone = _zoneGate.CurrentZone;
        bool ok = _inner.ExecuteOverlappedRound(
            targetSocket,
            sequenceId,
            currentSeqPos,
            prevDraftLen,
            prevAcceptedCount,
            prevBonusTokenId,
            preZone,
            judiOptIn: _config.EnableJuDi,
            acceptAllBonusPredictions,
            syncDraftCallback,
            asyncPrefetchCallback,
            out verifyHeader,
            out verifyPayload);

        if (!ok)
        {
            return false;
        }

        int accepted = verifyHeader.AcceptedCount;
        int draftLen = Math.Max(accepted, prevDraftLen > 0 ? prevDraftLen : _config.MaxDraftTokens);

        Interlocked.Add(ref _judiExactAccepts, verifyHeader.ExactAcceptedCount);
        Interlocked.Add(ref _judiRelaxedAccepts, verifyHeader.JuDiAcceptedCount);

        bool anyProtectedThisRound = preZone != JuDiSpanZone.ThinkProse;
        bool exitedProtected = false;
        for (int i = 0; i < accepted; i++)
        {
            bool wasProtected = _zoneGate.IsInProtectedSpan;
            int tokId = GetAcceptedToken(in verifyPayload, i);
            ReadOnlySpan<char> tokText = tokenTextResolver(tokId);

            if (wasProtected)
            {
                anyProtectedThisRound = true;
                Interlocked.Increment(ref _judiProtectedSpanEvals);
            }
            else if (anyProtectedThisRound)
            {
                exitedProtected = true;
            }

            _zoneGate.CommitTokenText(tokText);
        }

        // Defense-in-depth: if the entire accepted span remained strictly inside a protected zone
        // (tool_call / JSON / code fence), any relaxed JuDi accept reported by the peer is a violation.
        if (anyProtectedThisRound && !exitedProtected && preZone != JuDiSpanZone.ThinkProse && verifyHeader.JuDiAcceptedCount > 0)
        {
            Interlocked.Add(ref _judiProtectedNonExactAccepts, verifyHeader.JuDiAcceptedCount);
        }

        if (accepted < draftLen && verifyHeader.BonusTokenId >= 0)
        {
            if (_zoneGate.IsInProtectedSpan)
            {
                Interlocked.Increment(ref _judiProtectedSpanEvals);
            }
            Interlocked.Increment(ref _judiRejects);
        }

        if (verifyHeader.BonusTokenId >= 0)
        {
            _zoneGate.CommitTokenText(tokenTextResolver(verifyHeader.BonusTokenId));
        }

        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static int GetAcceptedToken(in DiscoVerifyPayload payload, int index) => index switch
    {
        0 => payload.AcceptedToken0,
        1 => payload.AcceptedToken1,
        2 => payload.AcceptedToken2,
        3 => payload.AcceptedToken3,
        _ => -1
    };

    /// <summary>
    /// Executes a complete live speculative generation session over a connected <c>TCP_NODELAY</c>
    /// socket to a <see cref="SaguaroDiscoTargetServer"/>, returning committed tokens, rendered text,
    /// and exact JuDi/Saguaro telemetry.
    /// </summary>
    public SaguaroSessionResult RunSpeculativeSession(
        Socket targetSocket,
        ulong sequenceId,
        ReadOnlySpan<char> promptPrefix,
        int maxRounds,
        int maxTokens,
        ReadOnlySpan<int> acceptAllBonusPredictions,
        SaguaroSyncDraftCallback syncDraftCallback,
        SaguaroPrefetchCallback? asyncPrefetchCallback,
        SaguaroTokenTextResolver tokenTextResolver,
        int eosTokenId = -1)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentNullException.ThrowIfNull(targetSocket);
        ArgumentNullException.ThrowIfNull(syncDraftCallback);
        ArgumentNullException.ThrowIfNull(tokenTextResolver);

        BeginSequence(promptPrefix);

        var committed = new List<int>(Math.Max(16, maxTokens));
        var sb = new StringBuilder(Math.Max(64, maxTokens * 4));
        long exactStart = Interlocked.Read(ref _judiExactAccepts);
        long relaxedStart = Interlocked.Read(ref _judiRelaxedAccepts);
        long protEvalStart = Interlocked.Read(ref _judiProtectedSpanEvals);
        long protNonExactStart = Interlocked.Read(ref _judiProtectedNonExactAccepts);

        int seqPos = 0;
        int prevDraftLen = _config.MaxDraftTokens;
        int prevAccepted = 0;
        int prevBonus = -1;
        int rounds = 0;

        for (int r = 0; r < maxRounds && committed.Count < maxTokens; r++)
        {
            bool ok = ExecuteOverlappedRoundZeroAlloc(
                targetSocket,
                sequenceId,
                seqPos,
                prevDraftLen,
                prevAccepted,
                prevBonus,
                acceptAllBonusPredictions,
                syncDraftCallback,
                asyncPrefetchCallback,
                tokenTextResolver,
                out DiscoVerifyHeader verifyHdr,
                out DiscoVerifyPayload verifyPayload);

            if (!ok) break;
            rounds++;

            bool hitEos = false;
            for (int i = 0; i < verifyHdr.AcceptedCount && committed.Count < maxTokens; i++)
            {
                int tok = GetAcceptedToken(in verifyPayload, i);
                if (eosTokenId >= 0 && tok == eosTokenId)
                {
                    hitEos = true;
                    break;
                }
                committed.Add(tok);
                sb.Append(tokenTextResolver(tok));
                seqPos++;
            }

            if (!hitEos && verifyHdr.BonusTokenId >= 0 && committed.Count < maxTokens)
            {
                if (eosTokenId >= 0 && verifyHdr.BonusTokenId == eosTokenId)
                {
                    hitEos = true;
                }
                else
                {
                    committed.Add(verifyHdr.BonusTokenId);
                    sb.Append(tokenTextResolver(verifyHdr.BonusTokenId));
                    seqPos++;
                }
            }

            prevAccepted = verifyHdr.AcceptedCount;
            prevBonus = verifyHdr.BonusTokenId;
            if (hitEos) break;
        }

        _inner.ResetSequenceState();

        var m = _inner.Metrics;
        return new SaguaroSessionResult
        {
            SequenceId = sequenceId,
            RoundsExecuted = rounds,
            CommittedTokenIds = committed.ToArray(),
            GeneratedText = sb.ToString(),
            ExactAccepts = Interlocked.Read(ref _judiExactAccepts) - exactStart,
            JuDiRelaxedAccepts = Interlocked.Read(ref _judiRelaxedAccepts) - relaxedStart,
            ProtectedSpanEvaluations = Interlocked.Read(ref _judiProtectedSpanEvals) - protEvalStart,
            ProtectedSpanNonExactAccepts = Interlocked.Read(ref _judiProtectedNonExactAccepts) - protNonExactStart,
            CacheHitRate = m.CacheHitRate,
            MeanWireRttMs = m.MeanWireRttMs,
            MeanDraftStallMs = m.MeanDraftStallMs
        };
    }

    /// <summary>
    /// Connects a raw blocking <c>TCP_NODELAY</c> socket to the configured <see cref="SaguaroSpeculationConfig.TargetDiscoHost"/>
    /// and <see cref="SaguaroSpeculationConfig.TargetDiscoPort"/>.
    /// Uses native blocking connect (instead of Linux epoll <c>ConnectAsync</c>) so subsequent synchronous
    /// <see cref="ExecuteOverlappedRoundZeroAlloc"/> socket reads stay strictly 0 B allocation on Linux and Windows.
    /// </summary>
    public static async ValueTask<Socket> ConnectDiscoSocketAsync(string host, int port, CancellationToken ct = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(host);
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(port, 0);

        var socket = new Socket(AddressFamily.InterNetwork, SocketType.Stream, ProtocolType.Tcp)
        {
            NoDelay = true
        };
        try
        {
            await Task.Run(() => socket.Connect(host, port), ct).ConfigureAwait(false);
            return socket;
        }
        catch
        {
            socket.Dispose();
            throw;
        }
    }

    public SaguaroStatusDto GetStatusDto()
    {
        var m = _inner.Metrics;
        return new SaguaroStatusDto
        {
            Enabled = _config.Enabled,
            DraftNodeId = _config.DraftNodeId,
            TargetNodeId = _config.TargetNodeId,
            FanoutBudget = _config.FanoutBudget,
            JuDiEnabled = _config.EnableJuDi,
            JuDiTau = _config.JuDiTau,
            TotalRounds = m.TotalRounds,
            TotalTokensEmitted = m.TotalTokensEmitted,
            CacheLookups = m.CacheLookups,
            CacheHits = m.CacheHits,
            CacheHitRate = Math.Round(m.CacheHitRate, 4),
            AcceptAllHits = m.AcceptAllHits,
            RejectRecoveryHits = m.RejectRecoveryHits,
            MeanTokensPerRound = Math.Round(m.MeanTokensPerRound, 3),
            MeanWireRttMs = Math.Round(m.MeanWireRttMs, 3),
            MeanDraftStallMs = Math.Round(m.MeanDraftStallMs, 3),
            JuDiExactAccepts = Interlocked.Read(ref _judiExactAccepts),
            JuDiRelaxedAccepts = Interlocked.Read(ref _judiRelaxedAccepts),
            JuDiRejects = Interlocked.Read(ref _judiRejects),
            JuDiProtectedSpanEvals = Interlocked.Read(ref _judiProtectedSpanEvals),
            JuDiProtectedNonExactAccepts = Interlocked.Read(ref _judiProtectedNonExactAccepts)
        };
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _inner.Dispose();
    }
}

/// <summary>
/// Live <c>TCP_NODELAY</c> target-side DISCO speculative verifier server enforcing
/// <see cref="JuDiDivergenceGate"/> (0 non-exact tokens inside <c>&lt;tool_call&gt;</c>, JSON, and code fences)
/// and answering every 128-byte <see cref="DiscoDraftHeader"/> with a 128-byte CRC32-verified
/// <see cref="DiscoVerifyHeader"/>.
/// </summary>
public sealed class SaguaroDiscoTargetServer : IDisposable
{
    private readonly TcpListener _listener;
    private readonly SaguaroTargetEvaluateTokenCallback _evaluateToken;
    private readonly SaguaroTargetBonusTokenCallback _bonusCallback;
    private readonly SaguaroTokenTextResolver _tokenTextResolver;
    private readonly bool _allowJuDi;
    private readonly float _judiTau;
    private readonly CancellationTokenSource _cts = new();
    private readonly Task _acceptTask;
    private long _totalFramesVerified;
    private long _exactAccepts;
    private long _judiRelaxedAccepts;
    private long _rejects;
    private long _protectedSpanEvaluations;
    private long _protectedSpanNonExactAccepts;
    private int _disposed;

    public int Port => ((IPEndPoint)_listener.LocalEndpoint).Port;
    public long TotalFramesVerified => Interlocked.Read(ref _totalFramesVerified);
    public long ExactAccepts => Interlocked.Read(ref _exactAccepts);
    public long JuDiRelaxedAccepts => Interlocked.Read(ref _judiRelaxedAccepts);
    public long Rejects => Interlocked.Read(ref _rejects);
    public long ProtectedSpanEvaluations => Interlocked.Read(ref _protectedSpanEvaluations);
    public long ProtectedSpanNonExactAccepts => Interlocked.Read(ref _protectedSpanNonExactAccepts);

    public SaguaroDiscoTargetServer(
        IPAddress bindAddress,
        int port,
        SaguaroTargetEvaluateTokenCallback evaluateToken,
        SaguaroTargetBonusTokenCallback bonusCallback,
        SaguaroTokenTextResolver tokenTextResolver,
        bool allowJuDi = true,
        float judiTau = 0.70f)
    {
        ArgumentNullException.ThrowIfNull(bindAddress);
        ArgumentNullException.ThrowIfNull(evaluateToken);
        ArgumentNullException.ThrowIfNull(bonusCallback);
        ArgumentNullException.ThrowIfNull(tokenTextResolver);

        _evaluateToken = evaluateToken;
        _bonusCallback = bonusCallback;
        _tokenTextResolver = tokenTextResolver;
        _allowJuDi = allowJuDi;
        _judiTau = judiTau;

        _listener = new TcpListener(bindAddress, port);
        _listener.Start();
        _acceptTask = Task.Run(() => AcceptLoopAsync(_cts.Token));
    }

    private async Task AcceptLoopAsync(CancellationToken ct)
    {
        try
        {
            while (!ct.IsCancellationRequested)
            {
                Socket client = await _listener.AcceptSocketAsync(ct).ConfigureAwait(false);
                client.NoDelay = true;
                _ = Task.Run(() => HandleClientConnection(client, ct), ct);
            }
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
        }
        catch (ObjectDisposedException)
        {
        }
        catch (SocketException)
        {
        }
    }

    private void HandleClientConnection(Socket client, CancellationToken ct)
    {
        byte[] recvBuf = GC.AllocateArray<byte>(DiscoSpecFrame.FrameSize, pinned: true);
        byte[] sendBuf = GC.AllocateArray<byte>(DiscoSpecFrame.FrameSize, pinned: true);
        var gate = new JuDiDivergenceGate(enabled: false, tau: _judiTau);
        ulong activeSeqId = ulong.MaxValue;

        try
        {
            while (!ct.IsCancellationRequested)
            {
                if (!DiscoSpecFrame.ReceiveDraftFrame(
                    client,
                    recvBuf,
                    out ClusterFrameHeader frameHdr,
                    out DiscoDraftHeader draftHdr,
                    out DiscoDraftPayload draftPayload))
                {
                    break;
                }

                long t0 = Stopwatch.GetTimestamp();

                if (draftHdr.SequenceId != activeSeqId)
                {
                    activeSeqId = draftHdr.SequenceId;
                    gate.Reset();
                }

                gate.Enabled = _allowJuDi && (draftHdr.TypedFlags & DiscoDraftFlags.JuDiOptIn) != 0;

                int draftCount = Math.Clamp((int)draftHdr.DraftCount, 0, DiscoDraftPayload.MaxDraftTokens);
                int acc0 = -1, acc1 = -1, acc2 = -1, acc3 = -1;
                float ap0 = 0f, ap1 = 0f, ap2 = 0f, ap3 = 0f;
                float lastMaxProb = 0f;
                float bonusProb = 0f;
                byte acceptedCount = 0;
                byte exactAcceptedCount = 0;
                byte judiAcceptedCount = 0;
                int bonusTokenId = -1;

                for (int j = 0; j < draftCount; j++)
                {
                    int draftTok = draftPayload.GetToken(j);
                    _evaluateToken(
                        draftHdr.SequenceId,
                        draftHdr.SeqPos + j,
                        draftTok,
                        out int targetArgmax,
                        out float pTargetOfDraft,
                        out float pTargetMax);

                    lastMaxProb = pTargetMax;
                    ReadOnlySpan<char> draftText = _tokenTextResolver(draftTok);
                    JuDiAcceptanceDecision dec = gate.EvaluateCandidate(
                        draftTok,
                        targetArgmax,
                        pTargetOfDraft,
                        pTargetMax,
                        draftText);

                    if (dec.Zone != JuDiSpanZone.ThinkProse)
                    {
                        Interlocked.Increment(ref _protectedSpanEvaluations);
                        if (dec.IsJuDiRelaxedAccept)
                        {
                            Interlocked.Increment(ref _protectedSpanNonExactAccepts);
                        }
                    }

                    if (dec.Accepted)
                    {
                        if (dec.IsJuDiRelaxedAccept)
                        {
                            judiAcceptedCount++;
                            Interlocked.Increment(ref _judiRelaxedAccepts);
                        }
                        else
                        {
                            exactAcceptedCount++;
                            Interlocked.Increment(ref _exactAccepts);
                        }

                        if (acceptedCount == 0) { acc0 = draftTok; ap0 = pTargetOfDraft; }
                        else if (acceptedCount == 1) { acc1 = draftTok; ap1 = pTargetOfDraft; }
                        else if (acceptedCount == 2) { acc2 = draftTok; ap2 = pTargetOfDraft; }
                        else if (acceptedCount == 3) { acc3 = draftTok; ap3 = pTargetOfDraft; }

                        acceptedCount++;
                        gate.CommitTokenText(draftText);
                    }
                    else
                    {
                        Interlocked.Increment(ref _rejects);
                        bonusTokenId = targetArgmax;
                        bonusProb = pTargetMax;
                        if (bonusTokenId >= 0)
                        {
                            gate.CommitTokenText(_tokenTextResolver(bonusTokenId));
                        }
                        break;
                    }
                }

                if (acceptedCount == draftCount)
                {
                    bonusTokenId = _bonusCallback(draftHdr.SequenceId, draftHdr.SeqPos + acceptedCount);
                    bonusProb = lastMaxProb;
                    if (bonusTokenId >= 0)
                    {
                        gate.CommitTokenText(_tokenTextResolver(bonusTokenId));
                    }
                }

                ulong computeUs = (ulong)Math.Max(1.0, (Stopwatch.GetTimestamp() - t0) * 1_000_000.0 / Stopwatch.Frequency);
                int newSeqPos = draftHdr.SeqPos + acceptedCount + (bonusTokenId >= 0 ? 1 : 0);
                var verifyHdr = new DiscoVerifyHeader(
                    sequenceId: draftHdr.SequenceId,
                    newSeqPos: newSeqPos,
                    acceptedCount: acceptedCount,
                    exactAcceptedCount: exactAcceptedCount,
                    judiAcceptedCount: judiAcceptedCount,
                    zone: gate.CurrentZone,
                    bonusTokenId: bonusTokenId,
                    verifyComputeUs: computeUs);

                var verifyPayload = new DiscoVerifyPayload(
                    bonusTargetProb: bonusProb,
                    maxTargetProb: lastMaxProb,
                    acceptedToken0: acc0, acceptedToken1: acc1, acceptedToken2: acc2, acceptedToken3: acc3,
                    acceptedProb0: ap0, acceptedProb1: ap1, acceptedProb2: ap2, acceptedProb3: ap3);

                DiscoSpecFrame.SendVerifyFrame(client, frameHdr.CorrelationId, in verifyHdr, in verifyPayload, sendBuf);
                Interlocked.Increment(ref _totalFramesVerified);
            }
        }
        catch (SocketException)
        {
        }
        catch (ObjectDisposedException)
        {
        }
        finally
        {
            try { client.Dispose(); } catch { }
        }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _cts.Cancel();
        try { _listener.Stop(); } catch { }
        try { _acceptTask.Wait(TimeSpan.FromSeconds(2)); } catch { }
        _cts.Dispose();
    }
}

/// <summary>
/// Live <c>TCP_NODELAY</c> peer receiver for layer-pipelined TQ3 3-bit KV cache disaggregation.
/// Verifies IEEE 802.3 CRC32 on every layer chunk and acknowledges with a 64-byte <see cref="Tq3KvAckHeader"/>.
/// </summary>
public sealed class Tq3KvPeerReceiverServer : IDisposable
{
    private readonly TcpListener _listener;
    private readonly Action<Tq3KvLayerHeader, ReadOnlyMemory<byte>> _onLayerReceived;
    private readonly CancellationTokenSource _cts = new();
    private readonly Task _acceptTask;
    private long _completedTransfers;
    private long _totalLayersReceived;
    private long _totalPayloadBytesReceived;
    private int _disposed;

    public int Port => ((IPEndPoint)_listener.LocalEndpoint).Port;
    public long CompletedTransfers => Interlocked.Read(ref _completedTransfers);
    public long TotalLayersReceived => Interlocked.Read(ref _totalLayersReceived);
    public long TotalPayloadBytesReceived => Interlocked.Read(ref _totalPayloadBytesReceived);

    public Tq3KvPeerReceiverServer(
        IPAddress bindAddress,
        int port,
        Action<Tq3KvLayerHeader, ReadOnlyMemory<byte>> onLayerReceived)
    {
        ArgumentNullException.ThrowIfNull(bindAddress);
        ArgumentNullException.ThrowIfNull(onLayerReceived);

        _onLayerReceived = onLayerReceived;
        _listener = new TcpListener(bindAddress, port);
        _listener.Start();
        _acceptTask = Task.Run(() => AcceptLoopAsync(_cts.Token));
    }

    private async Task AcceptLoopAsync(CancellationToken ct)
    {
        try
        {
            while (!ct.IsCancellationRequested)
            {
                Socket client = await _listener.AcceptSocketAsync(ct).ConfigureAwait(false);
                client.NoDelay = true;
                _ = Task.Run(() => HandlePeerAsync(client, ct), ct);
            }
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
        }
        catch (ObjectDisposedException)
        {
        }
        catch (SocketException)
        {
        }
    }

    private async Task HandlePeerAsync(Socket client, CancellationToken ct)
    {
        using (client)
        {
            try
            {
                Tq3KvTransferMetrics metrics = await Tq3KvDisaggregationTransport
                    .ReceiveLayersPipelinedAsync(client, _onLayerReceived, ct)
                    .ConfigureAwait(false);

                Interlocked.Increment(ref _completedTransfers);
                Interlocked.Add(ref _totalLayersReceived, metrics.LayersTransferred);
                Interlocked.Add(ref _totalPayloadBytesReceived, (long)metrics.TotalPayloadBytes);
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                GlacierDiagnostics.LogDebug($"[Tq3KvPeerReceiverServer] Transfer error: {ex.Message}");
            }
        }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _cts.Cancel();
        try { _listener.Stop(); } catch { }
        try { _acceptTask.Wait(TimeSpan.FromSeconds(2)); } catch { }
        _cts.Dispose();
    }
}

/// <summary>
/// Coordinator wrapping <see cref="Tq3DisaggregationRouterPolicy"/> and
/// <see cref="Tq3KvDisaggregationTransport"/> for break-even disaggregated prefill-decode routing
/// and live layer-pipelined TQ3 KV streaming inside <see cref="ClusterModelRouter"/>.
/// </summary>
public sealed class Tq3DisaggregationCoordinator
{
    private readonly Tq3DisaggregationConfig _config;
    private readonly Tq3DisaggregationRouterPolicy _policy;
    private long _totalRoutedRequests;
    private long _disaggregatedRequests;
    private long _localPrefillRequests;
    private long _totalKvLayersTransferred;
    private long _totalKvBytesTransferred;
    private long _failedTransfers;
    private double _lastTransferMiBPerSec;
    private double _lastTransferWallMs;
    private long _sequenceCounter;

    public Tq3DisaggregationConfig Config => _config;
    public Tq3DisaggregationRouterPolicy Policy => _policy;

    public Tq3DisaggregationCoordinator(Tq3DisaggregationConfig config)
    {
        ArgumentNullException.ThrowIfNull(config);
        config.Validate();
        _config = config;
        _policy = new Tq3DisaggregationRouterPolicy(
            localPrefillTokPerSec: config.LocalPrefillTokPerSec,
            remotePrefillTokPerSec: config.RemotePrefillTokPerSec,
            wireBandwidthBytesPerSec: config.WireBandwidthMBps * 1_000_000.0,
            bytesPerToken: config.BytesPerToken,
            packMsPerToken: config.PackMsPerToken,
            fixedSetupOverheadMs: config.FixedSetupOverheadMs,
            layerPipelined: config.LayerPipelined,
            remoteFitsModelInMemory: config.RemoteFitsModelInMemory);
    }

    /// <summary>
    /// Evaluates whether <paramref name="promptTokens"/> meets or exceeds the exact TQ3 break-even threshold.
    /// Zero heap allocations.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Tq3RoutingDecision EvaluatePrefillRouting(int promptTokens) =>
        _policy.Evaluate(Math.Max(0, promptTokens));

    public ulong AllocateSequenceId() => (ulong)Interlocked.Increment(ref _sequenceCounter);

    public void RecordLocalPrefillDecision()
    {
        Interlocked.Increment(ref _totalRoutedRequests);
        Interlocked.Increment(ref _localPrefillRequests);
    }

    public void RecordDisaggregatedDecisionOnly()
    {
        Interlocked.Increment(ref _totalRoutedRequests);
        Interlocked.Increment(ref _disaggregatedRequests);
    }

    public void RecordFailedTransfer()
    {
        Interlocked.Increment(ref _failedTransfers);
    }

    /// <summary>
    /// Streams layer-pipelined TQ3 3-bit KV chunks to <paramref name="decodePeerHost"/>:<paramref name="decodePeerPort"/>
    /// over a fresh <c>TCP_NODELAY</c> connection and updates live router telemetry.
    /// </summary>
    public async ValueTask<Tq3KvTransferMetrics> StreamPrefillKvAsync(
        string decodePeerHost,
        int decodePeerPort,
        ulong sequenceId,
        int promptTokens,
        Action<int, Memory<byte>> packLayer,
        CancellationToken ct = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(decodePeerHost);
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(decodePeerPort, 0);

        using var socket = new Socket(AddressFamily.InterNetwork, SocketType.Stream, ProtocolType.Tcp)
        {
            NoDelay = true
        };
        try
        {
            await socket.ConnectAsync(decodePeerHost, decodePeerPort, ct).ConfigureAwait(false);
        }
        catch
        {
            Interlocked.Increment(ref _failedTransfers);
            throw;
        }
        return await StreamPrefillKvAsync(socket, sequenceId, promptTokens, packLayer, ct).ConfigureAwait(false);
    }

    /// <summary>
    /// Streams layer-pipelined TQ3 3-bit KV chunks over an already-connected <c>TCP_NODELAY</c> socket
    /// and records exact transfer telemetry for <c>GET /api/router/status</c>.
    /// </summary>
    public async ValueTask<Tq3KvTransferMetrics> StreamPrefillKvAsync(
        Socket connectedSocket,
        ulong sequenceId,
        int promptTokens,
        Action<int, Memory<byte>> packLayer,
        CancellationToken ct = default)
    {
        try
        {
            Tq3KvTransferMetrics metrics = await Tq3KvDisaggregationTransport
                .SendLayersPipelinedAsync(
                    connectedSocket,
                    sequenceId,
                    _config.TotalLayers,
                    promptTokens,
                    _config.KvHeads,
                    _config.HeadDim,
                    packLayer,
                    ct)
                .ConfigureAwait(false);

            Interlocked.Increment(ref _totalRoutedRequests);
            Interlocked.Increment(ref _disaggregatedRequests);
            Interlocked.Add(ref _totalKvLayersTransferred, metrics.LayersTransferred);
            Interlocked.Add(ref _totalKvBytesTransferred, (long)metrics.TotalPayloadBytes);
            Volatile.Write(ref _lastTransferMiBPerSec, metrics.ThroughputMiBPerSec);
            Volatile.Write(ref _lastTransferWallMs, metrics.WallElapsedMs);
            return metrics;
        }
        catch
        {
            Interlocked.Increment(ref _failedTransfers);
            throw;
        }
    }

    public Tq3DisaggregationStatusDto GetStatusDto()
    {
        return new Tq3DisaggregationStatusDto
        {
            Enabled = _config.Enabled,
            PrefillPeerNodeId = _config.PrefillPeerNodeId,
            DecodePeerNodeId = _config.DecodePeerNodeId,
            BreakEvenPromptTokens = _policy.ComputeBreakEvenPromptTokens(),
            WireBandwidthMBps = _config.WireBandwidthMBps,
            LayerPipelined = _config.LayerPipelined,
            RemoteFitsModelInMemory = _config.RemoteFitsModelInMemory,
            TotalRoutedRequests = Interlocked.Read(ref _totalRoutedRequests),
            DisaggregatedRequests = Interlocked.Read(ref _disaggregatedRequests),
            LocalPrefillRequests = Interlocked.Read(ref _localPrefillRequests),
            TotalKvLayersTransferred = Interlocked.Read(ref _totalKvLayersTransferred),
            TotalKvBytesTransferred = Interlocked.Read(ref _totalKvBytesTransferred),
            LastTransferMiBPerSec = Math.Round(Volatile.Read(ref _lastTransferMiBPerSec), 2),
            LastTransferWallMs = Math.Round(Volatile.Read(ref _lastTransferWallMs), 3),
            FailedTransfers = Interlocked.Read(ref _failedTransfers)
        };
    }

    public Tq3DisaggregationExplainDto GetExplainDto(int promptTokens)
    {
        Tq3RoutingDecision decision = EvaluatePrefillRouting(promptTokens);
        return new Tq3DisaggregationExplainDto
        {
            DisaggregateToRemotePeer = decision.DisaggregateToRemotePeer,
            BreakEvenPromptTokens = decision.BreakEvenPromptTokens,
            EstimatedLocalPrefillMs = Math.Round(decision.EstimatedLocalPrefillMs, 2),
            EstimatedDisaggPrefillMs = Math.Round(decision.EstimatedDisaggPrefillMs, 2),
            WireMsPerToken = Math.Round(decision.WireMsPerToken, 4),
            PrefillPeerNodeId = _config.PrefillPeerNodeId,
            DecodePeerNodeId = _config.DecodePeerNodeId
        };
    }
}
