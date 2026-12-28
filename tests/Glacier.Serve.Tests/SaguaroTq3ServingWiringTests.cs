using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Net;
using System.Net.Http;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Cluster.Inference.Pipeline;
using Glacier.Cluster.Protocol.Inference;
using Glacier.Cluster.Transport;
using Glacier.Serve.Inference.Batching;
using Glacier.Serve.Inference.Http;
using Glacier.Serve.Inference.Routing;
using Glacier.Serve.Serialization;
using Glacier.Serve.Server;
using Xunit;

namespace Glacier.Serve.Tests;

public sealed class SaguaroTq3ServingWiringTests
{
    private static int GetAvailablePort()
    {
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        return ((IPEndPoint)listener.LocalEndpoint).Port;
    }

    private static ClusterRouterConfig BuildBaseConfig(string prefillUrl, string decodeUrl) => new()
    {
        DefaultModelAlias = "auto",
        HealthCheckIntervalSeconds = 0,
        CircuitBreakerSeconds = 10,
        EnableAutoFailover = true,
        EnableTaskClassification = true,
        Nodes =
        [
            new ModelNodeConfig
            {
                Id = "prefill-fast",
                BaseUrl = prefillUrl,
                UpstreamModel = "gemma4-26b-prefill",
                Tier = 1,
                Priority = 10,
                MaxConcurrentRequests = 4,
                Capabilities = new ModelNodeCapabilities
                {
                    Modalities = ["text"],
                    SupportsTools = true,
                    SupportsStreaming = true,
                    MaxContextTokens = 65536,
                    EstimatedDecodeTokPerSec = 45,
                    IntelligenceRank = 85,
                    Strengths = ["general", "coding", "long-context"]
                }
            },
            new ModelNodeConfig
            {
                Id = "decode-target",
                BaseUrl = decodeUrl,
                UpstreamModel = "gemma4-26b-decode",
                Tier = 1,
                Priority = 20,
                MaxConcurrentRequests = 4,
                Capabilities = new ModelNodeCapabilities
                {
                    Modalities = ["text"],
                    SupportsTools = true,
                    SupportsStreaming = true,
                    MaxContextTokens = 65536,
                    EstimatedDecodeTokPerSec = 95,
                    IntelligenceRank = 85,
                    Strengths = ["general", "coding", "long-context"]
                }
            }
        ],
        Rules =
        [
            new RoutingRuleConfig
            {
                Name = "default-route",
                MatchModelAliases = ["auto"],
                SortBy = "priority_asc"
            }
        ]
    };

    [Fact]
    public void SaguaroAndTq3Config_RoundTripsThroughAotJson_AndValidatesBounds()
    {
        var cfg = BuildBaseConfig("http://127.0.0.1:18101", "http://127.0.0.1:18102");
        cfg.SaguaroSpeculation = new SaguaroSpeculationConfig
        {
            Enabled = true,
            DraftNodeId = "prefill-fast",
            TargetNodeId = "decode-target",
            TargetDiscoHost = "127.0.0.1",
            TargetDiscoPort = 19100,
            FanoutBudget = 4,
            AlphaEstimate = 0.72f,
            EnableJuDi = true,
            JuDiTau = 0.70f,
            MaxDraftTokens = 4
        };
        cfg.Tq3Disaggregation = new Tq3DisaggregationConfig
        {
            Enabled = true,
            PrefillPeerNodeId = "prefill-fast",
            DecodePeerNodeId = "decode-target",
            DecodePeerTq3Host = "127.0.0.1",
            DecodePeerTq3Port = 19200,
            LocalPrefillTokPerSec = 435.0,
            RemotePrefillTokPerSec = 1200.0,
            WireBandwidthMBps = 111.4,
            TotalLayers = 25,
            KvHeads = 1,
            HeadDim = 256
        };

        string json = cfg.ToJson();
        var loaded = ClusterRouterConfig.FromJson(json);

        Assert.NotNull(loaded.SaguaroSpeculation);
        Assert.True(loaded.SaguaroSpeculation!.Enabled);
        Assert.Equal(4, loaded.SaguaroSpeculation.FanoutBudget);
        Assert.True(loaded.SaguaroSpeculation.EnableJuDi);
        Assert.Equal(0.70f, loaded.SaguaroSpeculation.JuDiTau);

        Assert.NotNull(loaded.Tq3Disaggregation);
        Assert.True(loaded.Tq3Disaggregation!.Enabled);
        Assert.Equal("prefill-fast", loaded.Tq3Disaggregation.PrefillPeerNodeId);
        Assert.Equal("decode-target", loaded.Tq3Disaggregation.DecodePeerNodeId);
        Assert.Equal((ushort)25, loaded.Tq3Disaggregation.TotalLayers);

        // Validation guards
        var badSaguaro = ClusterRouterConfig.FromJson(json);
        badSaguaro.SaguaroSpeculation!.FanoutBudget = 99;
        Assert.Throws<InvalidOperationException>(() => badSaguaro.Validate());

        var badJuDi = ClusterRouterConfig.FromJson(json);
        badJuDi.SaguaroSpeculation!.JuDiTau = 1.5f;
        Assert.Throws<InvalidOperationException>(() => badJuDi.Validate());

        var badTq3 = ClusterRouterConfig.FromJson(json);
        badTq3.Tq3Disaggregation!.HeadDim = 250; // not multiple of 8
        Assert.Throws<InvalidOperationException>(() => badTq3.Validate());
    }

    [Fact]
    public async Task SaguaroServingCoordinator_SteadyHotLoop_AllocatesZeroHeapBytes_OverLiveLoopbackSocket()
    {
        // Deterministic token vocabulary for zero-alloc token text resolution
        string[] vocab = [" hello", " world", " fast", " draft", " next", " step", " good", " ok"];
        SaguaroTokenTextResolver resolve = id => (uint)id < (uint)vocab.Length ? vocab[id].AsSpan() : ReadOnlySpan<char>.Empty;

        SaguaroTargetEvaluateTokenCallback targetEval = (ulong _, int pos, int draftTok, out int argmax, out float pDraft, out float pMax) =>
        {
            argmax = pos % vocab.Length;
            pMax = 0.85f;
            pDraft = draftTok == argmax ? 0.85f : 0.10f;
        };
        SaguaroTargetBonusTokenCallback bonusCb = (_, posAfter) => posAfter % vocab.Length;

        using var server = new SaguaroDiscoTargetServer(
            IPAddress.Loopback,
            port: 0,
            targetEval,
            bonusCb,
            resolve,
            allowJuDi: false);

        var cfg = new SaguaroSpeculationConfig
        {
            Enabled = true,
            FanoutBudget = 4,
            AlphaEstimate = 0.80f,
            EnableJuDi = false,
            MaxDraftTokens = 4
        };
        using var coordinator = new SaguaroServingCoordinator(cfg);
        using Socket client = await SaguaroServingCoordinator.ConnectDiscoSocketAsync("127.0.0.1", server.Port);

        SaguaroSyncDraftCallback syncDraft = (int seqPos, out DiscoDraftPayload payload, Span<DraftPositionDistribution> dists) =>
        {
            int t0 = seqPos % vocab.Length;
            int t1 = (seqPos + 1) % vocab.Length;
            int t2 = (seqPos + 2) % vocab.Length;
            int t3 = (seqPos + 3) % vocab.Length;
            payload = new DiscoDraftPayload(t0, t1, t2, t3, 0.85f, 0.85f, 0.85f, 0.85f,
                (t0 + 1) % vocab.Length, (t1 + 1) % vocab.Length, (t2 + 1) % vocab.Length, (t3 + 1) % vocab.Length,
                0.10f, 0.10f, 0.10f, 0.10f);
            dists[0] = new DraftPositionDistribution(t0, 0.85f, new DraftTokenCandidate((t0 + 1) % vocab.Length, 0.10f), altCount: 1);
            dists[1] = new DraftPositionDistribution(t1, 0.85f, new DraftTokenCandidate((t1 + 1) % vocab.Length, 0.10f), altCount: 1);
            dists[2] = new DraftPositionDistribution(t2, 0.85f, new DraftTokenCandidate((t2 + 1) % vocab.Length, 0.10f), altCount: 1);
            dists[3] = new DraftPositionDistribution(t3, 0.85f, new DraftTokenCandidate((t3 + 1) % vocab.Length, 0.10f), altCount: 1);
            return 4;
        };

        SaguaroPrefetchCallback prefetch = (int basePos, ReadOnlySpan<SaguaroBranchTarget> branches, Span<SaguaroCacheEntry> slots) =>
        {
            for (int i = 0; i < branches.Length; i++)
            {
                int nextStart = basePos + branches[i].AcceptedPrefixLen + 1;
                int t0 = nextStart % vocab.Length;
                int t1 = (nextStart + 1) % vocab.Length;
                int t2 = (nextStart + 2) % vocab.Length;
                int t3 = (nextStart + 3) % vocab.Length;
                slots[i].Occupied = true;
                slots[i].PrecomputedDraftCount = 4;
                slots[i].PrecomputedNextDraft = new DiscoDraftPayload(
                    t0, t1, t2, t3, 0.85f, 0.85f, 0.85f, 0.85f,
                    (t0 + 1) % vocab.Length, (t1 + 1) % vocab.Length, (t2 + 1) % vocab.Length, (t3 + 1) % vocab.Length,
                    0.10f, 0.10f, 0.10f, 0.10f);
            }
        };

        long steadyAllocBytes = RunZeroAllocRoundsSync(coordinator, client, syncDraft, prefetch, resolve, vocab.Length, warmupRounds: 15, measuredRounds: 30);

        Assert.Equal(0L, steadyAllocBytes);
        var status = coordinator.GetStatusDto();
        Assert.Equal(45, status.TotalRounds);
        Assert.True(status.CacheHitRate >= 0.90, $"Expected high Saguaro cache hit rate, got {status.CacheHitRate:F3}");
        Assert.Equal(0L, status.JuDiProtectedNonExactAccepts);
    }

    private static long RunZeroAllocRoundsSync(
        SaguaroServingCoordinator coordinator,
        Socket client,
        SaguaroSyncDraftCallback syncDraft,
        SaguaroPrefetchCallback prefetch,
        SaguaroTokenTextResolver resolve,
        int vocabLen,
        int warmupRounds,
        int measuredRounds)
    {
        coordinator.BeginSequence();
        int seqPos = 0;
        int prevAccepted = 0;
        int prevBonus = -1;
        Span<int> bonusPreds = stackalloc int[2];

        for (int r = 0; r < warmupRounds; r++)
        {
            bonusPreds[0] = (seqPos + 4) % vocabLen;
            bonusPreds[1] = (seqPos + 5) % vocabLen;
            Assert.True(coordinator.ExecuteOverlappedRoundZeroAlloc(
                client, sequenceId: 77, seqPos, 4, prevAccepted, prevBonus,
                bonusPreds, syncDraft, prefetch, resolve,
                out DiscoVerifyHeader vh, out _));
            prevAccepted = vh.AcceptedCount;
            prevBonus = vh.BonusTokenId;
            seqPos += vh.AcceptedCount + 1;
        }

        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int r = 0; r < measuredRounds; r++)
        {
            bonusPreds[0] = (seqPos + 4) % vocabLen;
            bonusPreds[1] = (seqPos + 5) % vocabLen;
            Assert.True(coordinator.ExecuteOverlappedRoundZeroAlloc(
                client, sequenceId: 77, seqPos, 4, prevAccepted, prevBonus,
                bonusPreds, syncDraft, prefetch, resolve,
                out DiscoVerifyHeader vh, out _));
            prevAccepted = vh.AcceptedCount;
            prevBonus = vh.BonusTokenId;
            seqPos += vh.AcceptedCount + 1;
        }
        return GC.GetAllocatedBytesForCurrentThread() - allocBefore;
    }

    [Fact]
    public async Task LiveSaguaroDiscoJuDi_EnforcesZeroNonExactTokensInsideToolCallJsonAndCodeFence_WhileRelaxingProse()
    {
        // Token vocabulary mixing prose, <tool_call>, JSON, and markdown code fence
        string[] vocab =
        [
            "<think>",        // 0
            " Let",           // 1
            " us",            // 2  (prose near-tie alt = 3 " we")
            " we",            // 3  (prose near-tie draft)
            " solve",         // 4
            " it.</think>",   // 5
            "<tool_call>",    // 6  (enters ToolCall protected zone!)
            "{\"fn\":",       // 7  (near-tie draft = 8 MUST BE REJECTED!)
            "{\"bad\":",      // 8
            "\"calc\"}",      // 9
            "</tool_call>",   // 10 (exits ToolCall)
            " Here:",         // 11 (prose)
            "```csharp\n",    // 12 (enters CodeFence protected zone!)
            "return 42;",     // 13 (near-tie draft = 14 MUST BE REJECTED!)
            "return 99;",     // 14
            "\n```",          // 15 (exits CodeFence)
            " Done."          // 16 (EOS-like tail)
        ];

        // Ground-truth target argmax token stream
        int[] targetSeq = [0, 1, 2, 4, 5, 6, 7, 9, 10, 11, 12, 13, 15, 16];

        // Adversarial drafter proposes near-tie alternatives (p_target = 0.85 * p_max >= 0.70 * p_max)
        // at pos 2 (prose -> SHOULD accept via JuDi), pos 6 (inside <tool_call> -> MUST reject!),
        // and pos 11 (inside ```csharp -> MUST reject!).
        int GetDraftToken(int pos) => pos switch
        {
            2 => 3,   // prose near-tie (" we" vs " us") -> JuDi relaxes!
            6 => 8,   // inside <tool_call> ("{\"bad\":" vs "{\"fn\":") -> MUST REJECT!
            11 => 14, // inside ```csharp ("return 99;" vs "return 42;") -> MUST REJECT!
            _ => pos < targetSeq.Length ? targetSeq[pos] : 16
        };

        SaguaroTokenTextResolver resolve = id => (uint)id < (uint)vocab.Length ? vocab[id].AsSpan() : ReadOnlySpan<char>.Empty;

        SaguaroTargetEvaluateTokenCallback targetEval = (ulong _, int pos, int draftTok, out int argmax, out float pDraft, out float pMax) =>
        {
            argmax = pos < targetSeq.Length ? targetSeq[pos] : 16;
            pMax = 0.50f;
            if (draftTok == argmax)
            {
                pDraft = 0.50f;
            }
            else if ((pos == 2 && draftTok == 3) || (pos == 6 && draftTok == 8) || (pos == 11 && draftTok == 14))
            {
                // Deliberate high-probability near-tie (0.43 / 0.50 = 0.86 >= tau=0.70)
                pDraft = 0.43f;
            }
            else
            {
                pDraft = 0.02f;
            }
        };
        SaguaroTargetBonusTokenCallback bonusCb = (_, posAfter) => posAfter < targetSeq.Length ? targetSeq[posAfter] : -1;

        using var server = new SaguaroDiscoTargetServer(
            IPAddress.Loopback,
            port: 0,
            targetEval,
            bonusCb,
            resolve,
            allowJuDi: true,
            judiTau: 0.70f);

        var cfg = new SaguaroSpeculationConfig
        {
            Enabled = true,
            FanoutBudget = 4,
            AlphaEstimate = 0.70f,
            EnableJuDi = true,
            JuDiTau = 0.70f,
            MaxDraftTokens = 4
        };
        using var coordinator = new SaguaroServingCoordinator(cfg);
        using Socket client = await SaguaroServingCoordinator.ConnectDiscoSocketAsync("127.0.0.1", server.Port);

        SaguaroSyncDraftCallback syncDraft = (int seqPos, out DiscoDraftPayload payload, Span<DraftPositionDistribution> dists) =>
        {
            int t0 = GetDraftToken(seqPos);
            int t1 = GetDraftToken(seqPos + 1);
            int t2 = GetDraftToken(seqPos + 2);
            int t3 = GetDraftToken(seqPos + 3);
            payload = new DiscoDraftPayload(t0, t1, t2, t3, 0.75f, 0.75f, 0.75f, 0.75f);
            dists[0] = new DraftPositionDistribution(t0, 0.75f);
            dists[1] = new DraftPositionDistribution(t1, 0.75f);
            dists[2] = new DraftPositionDistribution(t2, 0.75f);
            dists[3] = new DraftPositionDistribution(t3, 0.75f);
            return 4;
        };

        SaguaroPrefetchCallback prefetch = (int basePos, ReadOnlySpan<SaguaroBranchTarget> branches, Span<SaguaroCacheEntry> slots) =>
        {
            for (int i = 0; i < branches.Length; i++)
            {
                int nextStart = basePos + branches[i].AcceptedPrefixLen + 1;
                slots[i].Occupied = true;
                slots[i].PrecomputedDraftCount = 4;
                slots[i].PrecomputedNextDraft = new DiscoDraftPayload(
                    GetDraftToken(nextStart),
                    GetDraftToken(nextStart + 1),
                    GetDraftToken(nextStart + 2),
                    GetDraftToken(nextStart + 3),
                    0.75f, 0.75f, 0.75f, 0.75f);
            }
        };

        var result = coordinator.RunSpeculativeSession(
            client,
            sequenceId: 404,
            promptPrefix: ReadOnlySpan<char>.Empty,
            maxRounds: 20,
            maxTokens: targetSeq.Length,
            acceptAllBonusPredictions: [targetSeq[4]],
            syncDraft,
            prefetch,
            resolve);

        // 1. Prose near-tie at pos 2 WAS relaxed by opt-in JuDi!
        Assert.Equal(3, result.CommittedTokenIds[2]);
        Assert.True(result.JuDiRelaxedAccepts >= 1, "Expected JuDi to accept the prose near-tie token.");
        Assert.True(server.JuDiRelaxedAccepts >= 1);

        // 2. Protected spans (<tool_call> and ```csharp) had ZERO non-exact accepts on BOTH server & coordinator!
        Assert.True(server.ProtectedSpanEvaluations > 0);
        Assert.Equal(0L, server.ProtectedSpanNonExactAccepts);
        Assert.Equal(0L, result.ProtectedSpanNonExactAccepts);

        // 3. Exact token parity inside <tool_call> and code fence!
        Assert.Contains("<tool_call>{\"fn\":\"calc\"}</tool_call>", result.GeneratedText);
        Assert.DoesNotContain("{\"bad\":", result.GeneratedText);
        Assert.Contains("```csharp\nreturn 42;\n```", result.GeneratedText);
        Assert.DoesNotContain("return 99;", result.GeneratedText);
    }

    [Fact]
    public async Task ClusterModelRouter_EndToEnd_WiresTq3Disaggregation_SaguaroChat_AndStatusTelemetry()
    {
        int upstreamPort = GetAvailablePort();
        int routerPort = GetAvailablePort();

        // 1. Live TQ3 KV peer receiver (simulating decode peer ingesting 25 layers over TCP_NODELAY)
        var receivedLayers = new ConcurrentBag<(ulong SeqId, ushort Layer, int Bytes)>();
        using var tq3Receiver = new Tq3KvPeerReceiverServer(
            IPAddress.Loopback,
            port: 0,
            (hdr, payload) => receivedLayers.Add((hdr.SequenceId, hdr.LayerIndex, payload.Length)));

        // 2. Live upstream mock decode OpenAI server
        using var upstreamApp = GlacierServeApp.CreateBuilder().UsePort(upstreamPort).Build();
        upstreamApp.MapPost("/v1/chat/completions", async ctx =>
        {
            await ctx.Response.WriteJsonAsync(
                new ChatCompletionResponse
                {
                    Id = "chatcmpl-decode",
                    Model = "gemma4-26b-decode",
                    Created = DateTimeOffset.UtcNow.ToUnixTimeSeconds(),
                    Choices =
                    [
                        new ChatChoice
                        {
                            Index = 0,
                            FinishReason = "stop",
                            Message = new ChatMessage { Role = "assistant", Content = "decoded-ok" }
                        }
                    ]
                },
                ServeJsonContext.Default.ChatCompletionResponse,
                ctx.RequestAborted);
        });
        await upstreamApp.StartAsync();

        // 3. Live DISCO target verifier for Saguaro OpenAI chat path
        string[] vocab = [" hi", " from", " saguaro", " <tool_call>", "{\"ok\":1}", "</tool_call>"];
        SaguaroTokenTextResolver resolve = id => (uint)id < (uint)vocab.Length ? vocab[id].AsSpan() : ReadOnlySpan<char>.Empty;
        using var discoServer = new SaguaroDiscoTargetServer(
            IPAddress.Loopback,
            port: 0,
            (ulong _, int pos, int draftTok, out int argmax, out float pDraft, out float pMax) =>
            {
                argmax = Math.Min(pos, vocab.Length - 1);
                pMax = 0.90f;
                pDraft = draftTok == argmax ? 0.90f : 0.05f;
            },
            (_, posAfter) => posAfter < vocab.Length ? posAfter : -1,
            resolve,
            allowJuDi: true);

        // 4. Configure ClusterModelRouter with BOTH TQ3 Disaggregation and Saguaro Speculation
        var config = BuildBaseConfig($"http://127.0.0.1:{upstreamPort}", $"http://127.0.0.1:{upstreamPort}");
        config.Tq3Disaggregation = new Tq3DisaggregationConfig
        {
            Enabled = true,
            PrefillPeerNodeId = "prefill-fast",
            DecodePeerNodeId = "decode-target",
            DecodePeerTq3Host = "127.0.0.1",
            DecodePeerTq3Port = tq3Receiver.Port,
            LocalPrefillTokPerSec = 435.0,
            RemotePrefillTokPerSec = 1200.0,
            WireBandwidthMBps = 111.4,
            FixedSetupOverheadMs = 50.0, // breakEven ~ 35 tokens!
            TotalLayers = 25,
            KvHeads = 1,
            HeadDim = 256
        };
        config.SaguaroSpeculation = new SaguaroSpeculationConfig
        {
            Enabled = true,
            DraftNodeId = "prefill-fast",
            TargetNodeId = "decode-target",
            TargetDiscoHost = "127.0.0.1",
            TargetDiscoPort = discoServer.Port,
            FanoutBudget = 4,
            EnableJuDi = true,
            JuDiTau = 0.70f,
            MaxDraftTokens = 4
        };

        using var router = new ClusterModelRouter(config);
        router.AttachTq3LayerPacker((layerIdx, dest) => dest.Span.Fill((byte)(layerIdx + 1)));

        using var routerApp = GlacierServeApp.CreateBuilder().UsePort(routerPort).Build();
        routerApp.MapClusterRouter(router);
        await routerApp.StartAsync();

        using var http = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{routerPort}") };

            // A. POST /api/router/explain on short prompt vs long prompt -> verify break-even routing!
            // Note: RequestFeatureExtractor adds max_tokens hint (default 512) -> supply small max_tokens=16 for short prompt!
            string shortPayload = """{"model":"auto","max_tokens":16,"messages":[{"role":"user","content":"Hi"}]}""";
            string longPromptText = new string('x', 2400); // ~667 prompt tokens >> breakEven (~35)
            string longPayload = $"{{\"model\":\"auto\",\"max_tokens\":64,\"messages\":[{{\"role\":\"user\",\"content\":\"{longPromptText}\"}}]}}";

            using var explainShortResp = await http.PostAsync("/api/router/explain", new StringContent(shortPayload, Encoding.UTF8, "application/json"));
            Assert.Equal(HttpStatusCode.OK, explainShortResp.StatusCode);
            var explainShort = JsonSerializer.Deserialize(await explainShortResp.Content.ReadAsStringAsync(), ServeJsonContext.Default.RoutingExplainResponse)!;
            Assert.NotNull(explainShort.Tq3Disaggregation);
            Assert.True(explainShort.Tq3Disaggregation!.BreakEvenPromptTokens > 0);
            Assert.False(explainShort.Tq3Disaggregation.DisaggregateToRemotePeer);
            Assert.Equal(true, explainShort.SaguaroSpeculationEligible);

            using var explainLongResp = await http.PostAsync("/api/router/explain", new StringContent(longPayload, Encoding.UTF8, "application/json"));
            Assert.Equal(HttpStatusCode.OK, explainLongResp.StatusCode);
            var explainLong = JsonSerializer.Deserialize(await explainLongResp.Content.ReadAsStringAsync(), ServeJsonContext.Default.RoutingExplainResponse)!;
            Assert.True(explainLong.Tq3Disaggregation!.DisaggregateToRemotePeer);

            // B. POST /v1/chat/completions short prompt -> stays local (0 TQ3 transfers)
            using var shortChatResp = await http.PostAsync("/v1/chat/completions", new StringContent(shortPayload, Encoding.UTF8, "application/json"));
            Assert.Equal(HttpStatusCode.OK, shortChatResp.StatusCode);
            Assert.Equal("false", shortChatResp.Headers.GetValues("X-Glacier-Tq3-Disaggregated").First());
            Assert.Empty(receivedLayers);

            // C. POST /v1/chat/completions long prompt -> live 25-layer TQ3 KV wire transfer + routes decode to decode-target!
            using var longChatResp = await http.PostAsync("/v1/chat/completions", new StringContent(longPayload, Encoding.UTF8, "application/json"));
            Assert.Equal(HttpStatusCode.OK, longChatResp.StatusCode);
            Assert.Equal("true", longChatResp.Headers.GetValues("X-Glacier-Tq3-Disaggregated").First());
            Assert.Equal("25", longChatResp.Headers.GetValues("X-Glacier-Tq3-Layers").First());
            Assert.Equal("decode-target", longChatResp.Headers.GetValues("X-Glacier-Node").First());
            Assert.Equal(25, receivedLayers.Count);
            Assert.Equal(1L, tq3Receiver.CompletedTransfers);

            // D. Attach live Saguaro chat handler -> POST /v1/chat/completions runs live 128B DISCO session!
            router.AttachSaguaroChatHandler(async (features, body, targetNode, coord, ct) =>
            {
                using Socket sock = await SaguaroServingCoordinator.ConnectDiscoSocketAsync(
                    coord.Config.TargetDiscoHost!, coord.Config.TargetDiscoPort, ct);
                var session = coord.RunSpeculativeSession(
                    sock,
                    sequenceId: 9001,
                    promptPrefix: ReadOnlySpan<char>.Empty,
                    maxRounds: 4,
                    maxTokens: vocab.Length,
                    acceptAllBonusPredictions: [4],
                    (int pos, out DiscoDraftPayload payload, Span<DraftPositionDistribution> dists) =>
                    {
                        payload = new DiscoDraftPayload(
                            Math.Min(pos, vocab.Length - 1),
                            Math.Min(pos + 1, vocab.Length - 1),
                            Math.Min(pos + 2, vocab.Length - 1),
                            Math.Min(pos + 3, vocab.Length - 1),
                            0.9f, 0.9f, 0.9f, 0.9f);
                        return 4;
                    },
                    asyncPrefetchCallback: null,
                    resolve);

                return new ChatCompletionResponse
                {
                    Id = "chatcmpl-saguaro",
                    Model = targetNode.UpstreamModel,
                    Created = DateTimeOffset.UtcNow.ToUnixTimeSeconds(),
                    Choices =
                    [
                        new ChatChoice
                        {
                            Index = 0,
                            FinishReason = "stop",
                            Message = new ChatMessage { Role = "assistant", Content = session.GeneratedText }
                        }
                    ]
                };
            });

            using var sagResp = await http.PostAsync("/v1/chat/completions", new StringContent(shortPayload, Encoding.UTF8, "application/json"));
            Assert.Equal(HttpStatusCode.OK, sagResp.StatusCode);
            Assert.Equal("true", sagResp.Headers.GetValues("X-Glacier-Saguaro-Enabled").First());
            Assert.Equal("0", sagResp.Headers.GetValues("X-Glacier-JuDi-Protected-NonExact").First());
            var sagBody = JsonSerializer.Deserialize(await sagResp.Content.ReadAsStringAsync(), ServeJsonContext.Default.ChatCompletionResponse)!;
            Assert.Contains("<tool_call>{\"ok\":1}</tool_call>", sagBody.Choices[0].Message.Content);

            // E. GET /api/router/status surfaces BOTH Saguaro & TQ3 live telemetry!
            using var statusResp = await http.GetAsync("/api/router/status");
            Assert.Equal(HttpStatusCode.OK, statusResp.StatusCode);
            var status = JsonSerializer.Deserialize(await statusResp.Content.ReadAsStringAsync(), ServeJsonContext.Default.ClusterRouterStatusResponse)!;

            Assert.NotNull(status.Tq3Disaggregation);
            Assert.True(status.Tq3Disaggregation!.Enabled);
            Assert.Equal(2, status.Tq3Disaggregation.TotalRoutedRequests);
            Assert.Equal(1, status.Tq3Disaggregation.DisaggregatedRequests);
            Assert.Equal(1, status.Tq3Disaggregation.LocalPrefillRequests);
            Assert.Equal(25, status.Tq3Disaggregation.TotalKvLayersTransferred);
            Assert.True(status.Tq3Disaggregation.TotalKvBytesTransferred > 0);
            Assert.Equal(0, status.Tq3Disaggregation.FailedTransfers);

            Assert.NotNull(status.SaguaroSpeculation);
            Assert.True(status.SaguaroSpeculation!.Enabled);
            Assert.True(status.SaguaroSpeculation.TotalRounds >= 1);
            Assert.True(status.SaguaroSpeculation.TotalTokensEmitted >= vocab.Length);
            Assert.Equal(0, status.SaguaroSpeculation.JuDiProtectedNonExactAccepts);
    }

    [Fact]
    public async Task Tq3Disaggregation_TransportFailure_FallsBackGracefullyToLocalPrefill()
    {
        int upstreamPort = GetAvailablePort();
        int routerPort = GetAvailablePort();
        int closedPort = GetAvailablePort(); // no listener bound -> connection refused!

        using var upstreamApp = GlacierServeApp.CreateBuilder().UsePort(upstreamPort).Build();
        upstreamApp.MapPost("/v1/chat/completions", async ctx =>
        {
            await ctx.Response.WriteJsonAsync(
                new ChatCompletionResponse
                {
                    Id = "chatcmpl-fallback",
                    Model = "gemma4-26b-decode",
                    Created = DateTimeOffset.UtcNow.ToUnixTimeSeconds(),
                    Choices = [new ChatChoice { Index = 0, FinishReason = "stop", Message = new ChatMessage { Role = "assistant", Content = "fallback-ok" } }]
                },
                ServeJsonContext.Default.ChatCompletionResponse,
                ctx.RequestAborted);
        });
        await upstreamApp.StartAsync();

        var config = BuildBaseConfig($"http://127.0.0.1:{upstreamPort}", $"http://127.0.0.1:{upstreamPort}");
        config.Tq3Disaggregation = new Tq3DisaggregationConfig
        {
            Enabled = true,
            PrefillPeerNodeId = "prefill-fast",
            DecodePeerNodeId = "decode-target",
            DecodePeerTq3Host = "127.0.0.1",
            DecodePeerTq3Port = closedPort,
            LocalPrefillTokPerSec = 435.0,
            RemotePrefillTokPerSec = 1200.0,
            WireBandwidthMBps = 111.4,
            FixedSetupOverheadMs = 50.0,
            TotalLayers = 4,
            KvHeads = 1,
            HeadDim = 256
        };

        using var router = new ClusterModelRouter(config);
        router.AttachTq3LayerPacker((_, dest) => dest.Span.Fill(0xAB));

        using var routerApp = GlacierServeApp.CreateBuilder().UsePort(routerPort).Build();
        routerApp.MapClusterRouter(router);
        await routerApp.StartAsync();

        using var http = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{routerPort}") };
        string longPrompt = new string('z', 2000);
        string payload = $"{{\"model\":\"auto\",\"max_tokens\":64,\"messages\":[{{\"role\":\"user\",\"content\":\"{longPrompt}\"}}]}}";

        using var resp = await http.PostAsync("/v1/chat/completions", new StringContent(payload, Encoding.UTF8, "application/json"));
        Assert.Equal(HttpStatusCode.OK, resp.StatusCode);
        Assert.Equal("false", resp.Headers.GetValues("X-Glacier-Tq3-Disaggregated").First());

        var status = router.GetStatus();
        Assert.Equal(1, status.Tq3Disaggregation!.FailedTransfers);
        Assert.Equal(1, status.Tq3Disaggregation.LocalPrefillRequests);
        Assert.Equal(0, status.Tq3Disaggregation.DisaggregatedRequests);
    }
}
