using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Serve.Inference.Http;
using Glacier.Serve.Inference.Routing;
using Glacier.Serve.Server;
using Xunit;

namespace Glacier.Serve.Tests;

public sealed class ClusterModelRouterTests
{
    private static int GetAvailablePort()
    {
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        return ((IPEndPoint)listener.LocalEndpoint).Port;
    }

    private static ClusterRouterConfig BuildSampleConfig(
        string fastUrl = "http://127.0.0.1:18001",
        string smallUrl = "http://127.0.0.1:18002",
        string deepUrl = "http://127.0.0.1:18003",
        string embedUrl = "http://127.0.0.1:18004")
    {
        return new ClusterRouterConfig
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
                    Id = "embed-node",
                    BaseUrl = embedUrl,
                    UpstreamModel = "embed-v1",
                    Tier = 0,
                    Priority = 10,
                    MaxConcurrentRequests = 1,
                    Capabilities = new ModelNodeCapabilities
                    {
                        Modalities = ["embeddings"],
                        SupportsTools = false,
                        SupportsStreaming = false,
                        MaxContextTokens = 8192,
                        EstimatedDecodeTokPerSec = 50,
                        IntelligenceRank = 20,
                        Strengths = ["embeddings", "low-power"]
                    }
                },
                new ModelNodeConfig
                {
                    Id = "small-node",
                    BaseUrl = smallUrl,
                    UpstreamModel = "small-3b",
                    Tier = 3,
                    Priority = 20,
                    MaxConcurrentRequests = 1,
                    DisableThinking = true,
                    Capabilities = new ModelNodeCapabilities
                    {
                        Modalities = ["text"],
                        SupportsTools = true,
                        SupportsThinking = false,
                        SupportsStreaming = true,
                        MaxContextTokens = 32768,
                        EstimatedDecodeTokPerSec = 18,
                        IntelligenceRank = 40,
                        Strengths = ["fast", "tool-calling", "trivial"]
                    }
                },
                new ModelNodeConfig
                {
                    Id = "fast-node",
                    BaseUrl = fastUrl,
                    UpstreamModel = "mid-26b",
                    Tier = 1,
                    Priority = 10,
                    MaxConcurrentRequests = 2,
                    DefaultTemperature = 0.6,
                    Capabilities = new ModelNodeCapabilities
                    {
                        Modalities = ["text", "vision"],
                        SupportsTools = true,
                        SupportsThinking = true,
                        SupportsStreaming = true,
                        MaxContextTokens = 32768,
                        EstimatedDecodeTokPerSec = 80,
                        IntelligenceRank = 80,
                        Strengths = ["general", "coding", "sql", "vision", "fast"]
                    }
                },
                new ModelNodeConfig
                {
                    Id = "deep-node",
                    BaseUrl = deepUrl,
                    UpstreamModel = "deep-95b",
                    Tier = 2,
                    Priority = 15,
                    MaxConcurrentRequests = 1,
                    Capabilities = new ModelNodeCapabilities
                    {
                        Modalities = ["text"],
                        SupportsTools = true,
                        SupportsThinking = true,
                        SupportsStreaming = true,
                        MaxContextTokens = 65536,
                        EstimatedDecodeTokPerSec = 30,
                        IntelligenceRank = 95,
                        Strengths = ["coding", "csharp", "python", "math", "long-context"]
                    }
                }
            ],
            Rules =
            [
                new RoutingRuleConfig
                {
                    Name = "embeddings",
                    RequireEmbeddings = true,
                    SortBy = "priority_asc"
                },
                new RoutingRuleConfig
                {
                    Name = "vision",
                    MatchModelAliases = ["auto", "vision"],
                    RequireVision = true,
                    SortBy = "intelligence_desc"
                },
                new RoutingRuleConfig
                {
                    Name = "deep-specialists",
                    MatchModelAliases = ["auto", "deep-code"],
                    MatchTaskKinds = ["csharp", "math"],
                    MinIntelligence = 85,
                    SortBy = "intelligence_desc",
                    FallbackNodeIds = ["fast-node"]
                },
                new RoutingRuleConfig
                {
                    Name = "trivial-low-power",
                    MatchModelAliases = ["auto"],
                    MatchTaskKinds = ["trivial"],
                    MaxIntelligence = 50,
                    PreferredTiers = [3, 1],
                    SortBy = "tier_asc",
                    FallbackNodeIds = ["fast-node"]
                },
                new RoutingRuleConfig
                {
                    Name = "fast-alias",
                    MatchModelAliases = ["fast"],
                    SortBy = "speed_desc"
                },
                new RoutingRuleConfig
                {
                    Name = "general-coding",
                    MatchModelAliases = ["auto", "smart"],
                    MinIntelligence = 70,
                    SortBy = "speed_desc",
                    FallbackNodeIds = ["deep-node"]
                }
            ]
        };
    }

    [Fact]
    public void Config_RoundTrips_Through_Aot_JsonContext()
    {
        var original = BuildSampleConfig();
        string json = original.ToJson();
        var loaded = ClusterRouterConfig.FromJson(json);

        Assert.Equal("auto", loaded.DefaultModelAlias);
        Assert.Equal(4, loaded.Nodes.Count);
        Assert.Equal(6, loaded.Rules.Count);
        Assert.Equal("mid-26b", loaded.Nodes.Single(n => n.Id == "fast-node").UpstreamModel);
    }

    [Fact]
    public void Config_Validate_Rejects_Invalid_Definitions()
    {
        var badUrl = BuildSampleConfig();
        badUrl.Nodes[0].BaseUrl = "ftp://example.com";
        Assert.Throws<InvalidOperationException>(() => badUrl.Validate());

        var dupId = BuildSampleConfig();
        dupId.Nodes[1].Id = dupId.Nodes[0].Id;
        Assert.Throws<InvalidOperationException>(() => dupId.Validate());

        var badConc = BuildSampleConfig();
        badConc.Nodes[0].MaxConcurrentRequests = 0;
        Assert.Throws<InvalidOperationException>(() => badConc.Validate());

        var literalSecret = BuildSampleConfig();
        literalSecret.Nodes[0].ApiKeyEnvVar = "sk-1234567890-not-an-env-var";
        Assert.Throws<InvalidOperationException>(() => literalSecret.Validate());
    }

    [Fact]
    public void Routing_Selects_By_Capabilities_And_TaskKind()
    {
        using var router = new ClusterModelRouter(BuildSampleConfig());

        // 1. Trivial prompt -> lesser tier-3 small-node
        var trivialBody = Encoding.UTF8.GetBytes("""{"model":"auto","messages":[{"role":"user","content":"Hi there!"}]}""");
        var trivial = router.SelectCandidates(RequestFeatureExtractor.AnalyzeChatRequest(trivialBody, null, true));
        Assert.Equal("trivial-low-power", trivial.RuleName);
        Assert.Equal("small-node", trivial.Candidates[0].Id);
        Assert.Contains(trivial.Candidates, c => c.Id == "fast-node");

        // 2. C# task -> deep-node (intelligence 95)
        var csBody = Encoding.UTF8.GetBytes("""{"model":"auto","messages":[{"role":"user","content":"Implement a lock-free C# Span<T> parser for .NET 10 Native AOT."}]}""");
        var cs = router.SelectCandidates(RequestFeatureExtractor.AnalyzeChatRequest(csBody, null, true));
        Assert.Equal("deep-specialists", cs.RuleName);
        Assert.Equal("deep-node", cs.Candidates[0].Id);

        // 3. Vision request -> only fast-node has vision modality
        var visionBody = Encoding.UTF8.GetBytes("""{"model":"auto","messages":[{"role":"user","content":[{"type":"text","text":"Describe"},{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}]}]}""");
        var vision = router.SelectCandidates(RequestFeatureExtractor.AnalyzeChatRequest(visionBody, null, true));
        Assert.Equal("vision", vision.RuleName);
        Assert.Single(vision.Candidates);
        Assert.Equal("fast-node", vision.Candidates[0].Id);

        // 4. Long context (45k chars -> >12k tok; force via large max_tokens? test header override + direct)
        var directBody = Encoding.UTF8.GetBytes("""{"model":"deep-node","messages":[{"role":"user","content":"hello"}]}""");
        var direct = router.SelectCandidates(RequestFeatureExtractor.AnalyzeChatRequest(directBody, null, true));
        Assert.Equal("direct", direct.RuleName);
        Assert.Equal("deep-node", direct.Candidates[0].Id);

        // 5. Fast alias -> speed_desc -> fast-node (80 tok/s) ahead of deep-node (30 tok/s)
        var fastBody = Encoding.UTF8.GetBytes("""{"model":"fast","messages":[{"role":"user","content":"Explain TCP."}]}""");
        var fast = router.SelectCandidates(RequestFeatureExtractor.AnalyzeChatRequest(fastBody, null, true));
        Assert.Equal("fast-alias", fast.RuleName);
        Assert.Equal("fast-node", fast.Candidates[0].Id);

        // 6. Embeddings -> only embed-node
        var embedBody = Encoding.UTF8.GetBytes("""{"model":"auto","input":"hello world"}""");
        var embed = router.SelectCandidates(RequestFeatureExtractor.AnalyzeEmbeddingsRequest(embedBody));
        Assert.Equal("embeddings", embed.RuleName);
        Assert.Single(embed.Candidates);
        Assert.Equal("embed-node", embed.Candidates[0].Id);
    }

    [Fact]
    public void Request_Rewrite_Updates_Model_And_Preserves_Tools()
    {
        var node = BuildSampleConfig().Nodes.Single(n => n.Id == "small-node");
        byte[] body = Encoding.UTF8.GetBytes("""{"model":"auto","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"ping"}}]}""");
        byte[] rewritten = RequestFeatureExtractor.RewriteUpstreamRequestBody(body, node);

        using var doc = JsonDocument.Parse(rewritten);
        Assert.Equal("small-3b", doc.RootElement.GetProperty("model").GetString());
        Assert.Equal(1, doc.RootElement.GetProperty("tools").GetArrayLength());
        Assert.False(doc.RootElement.GetProperty("chat_template_kwargs").GetProperty("enable_thinking").GetBoolean());
    }

    [Fact]
    public async Task Http_Integration_Proxies_Streams_FailsOver_And_Explains()
    {
        int fastPort = GetAvailablePort();
        int deepPort = GetAvailablePort();
        int embedPort = GetAvailablePort();
        int routerPort = GetAvailablePort();

        string? lastDeepReceivedModel = null;
        bool failFast = false;

        using var fastUpstream = GlacierServeApp.CreateBuilder().UsePort(fastPort).Build();
        fastUpstream.MapGet("/v1/models", ctx => ctx.Response.WriteUtf8Async("""{"object":"list","data":[]}""", ctx.RequestAborted));
        fastUpstream.MapPost("/v1/chat/completions", async ctx =>
        {
            if (failFast)
            {
                ctx.Response.StatusCode = 503;
                await ctx.Response.WriteUtf8Async("""{"error":{"message":"busy"}}""", ctx.RequestAborted);
                return;
            }

            using var doc = JsonDocument.Parse(ctx.Request.Body);
            bool stream = doc.RootElement.TryGetProperty("stream", out var sEl) && sEl.GetBoolean();
            if (stream)
            {
                ctx.Response.ContentType = "text/event-stream; charset=utf-8";
                ctx.Response.UseChunkedTransfer = true;
                await ctx.Response.WriteSseEventAsync("data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n"u8.ToArray(), ctx.RequestAborted);
                await ctx.Response.WriteSseEventAsync("data: [DONE]\n\n"u8.ToArray(), ctx.RequestAborted);
                await ctx.Response.CompleteChunkedAsync(ctx.RequestAborted);
                return;
            }

            string upstreamModel = doc.RootElement.GetProperty("model").GetString() ?? "";
            await ctx.Response.WriteUtf8Async(
                $$"""{"id":"c1","object":"chat.completion","model":"{{upstreamModel}}","choices":[{"index":0,"message":{"role":"assistant","content":"from-fast"},"finish_reason":"stop"}]}""",
                ctx.RequestAborted);
        });

        using var deepUpstream = GlacierServeApp.CreateBuilder().UsePort(deepPort).Build();
        deepUpstream.MapGet("/v1/models", ctx => ctx.Response.WriteUtf8Async("""{"object":"list","data":[]}""", ctx.RequestAborted));
        deepUpstream.MapPost("/v1/chat/completions", async ctx =>
        {
            using var doc = JsonDocument.Parse(ctx.Request.Body);
            lastDeepReceivedModel = doc.RootElement.GetProperty("model").GetString();
            await ctx.Response.WriteUtf8Async(
                $$"""{"id":"c2","object":"chat.completion","model":"{{lastDeepReceivedModel}}","choices":[{"index":0,"message":{"role":"assistant","content":"from-deep"},"finish_reason":"stop"}]}""",
                ctx.RequestAborted);
        });

        using var embedUpstream = GlacierServeApp.CreateBuilder().UsePort(embedPort).Build();
        embedUpstream.MapGet("/v1/models", ctx => ctx.Response.WriteUtf8Async("""{"object":"list","data":[]}""", ctx.RequestAborted));
        embedUpstream.MapPost("/v1/embeddings", async ctx =>
        {
            await ctx.Response.WriteUtf8Async("""{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.1,0.2]}]}""", ctx.RequestAborted);
        });

        var cfg = BuildSampleConfig(
            fastUrl: $"http://127.0.0.1:{fastPort}",
            smallUrl: $"http://127.0.0.1:{GetAvailablePort()}",
            deepUrl: $"http://127.0.0.1:{deepPort}",
            embedUrl: $"http://127.0.0.1:{embedPort}");

        using var router = new ClusterModelRouter(cfg);
        using var routerApp = GlacierServeApp.CreateBuilder().UsePort(routerPort).Build();
        routerApp.MapClusterRouter(router);

        await fastUpstream.StartAsync();
        await deepUpstream.StartAsync();
        await embedUpstream.StartAsync();
        await routerApp.StartAsync();

        using var client = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{routerPort}") };

        // 1. /v1/models advertises virtual aliases + nodes
        string modelsJson = await client.GetStringAsync("/v1/models");
        Assert.Contains("auto", modelsJson);
        Assert.Contains("deep-code", modelsJson);
        Assert.Contains("fast-node", modelsJson);

        // 2. /api/router/explain dry-run
        using var explainResp = await client.PostAsync(
            "/api/router/explain",
            new StringContent("""{"model":"auto","messages":[{"role":"user","content":"Debug this C# async Channel deadlock in .NET 10."}]}""", Encoding.UTF8, "application/json"));
        explainResp.EnsureSuccessStatusCode();
        using var explainDoc = JsonDocument.Parse(await explainResp.Content.ReadAsStringAsync());
        Assert.Equal("deep-specialists", explainDoc.RootElement.GetProperty("matched_rule").GetString());
        Assert.Equal("deep-node", explainDoc.RootElement.GetProperty("candidates")[0].GetProperty("id").GetString());

        // 3. Normal chat -> fast-node with model rewrite + headers
        using var chatResp = await client.PostAsync(
            "/v1/chat/completions",
            new StringContent("""{"model":"smart","messages":[{"role":"user","content":"Write a concise SQL query using GROUP BY on orders."}]}""", Encoding.UTF8, "application/json"));
        chatResp.EnsureSuccessStatusCode();
        Assert.Equal("fast-node", chatResp.Headers.GetValues("X-Glacier-Node").Single());
        Assert.Equal("mid-26b", chatResp.Headers.GetValues("X-Glacier-Model").Single());
        Assert.Contains("from-fast", await chatResp.Content.ReadAsStringAsync());

        // 4. SSE streaming pass-through
        using var streamResp = await client.PostAsync(
            "/v1/chat/completions",
            new StringContent("""{"model":"fast","stream":true,"messages":[{"role":"user","content":"hello"}]}""", Encoding.UTF8, "application/json"));
        streamResp.EnsureSuccessStatusCode();
        string sse = await streamResp.Content.ReadAsStringAsync();
        Assert.Contains("data: {\"choices\"", sse);
        Assert.Contains("data: [DONE]", sse);

        // 5. Failover: fast-node returns 503 -> automatically fails over to deep-node
        failFast = true;
        using var failoverResp = await client.PostAsync(
            "/v1/chat/completions",
            new StringContent("""{"model":"smart","messages":[{"role":"user","content":"Write a Python helper to sort dicts."}]}""", Encoding.UTF8, "application/json"));
        failoverResp.EnsureSuccessStatusCode();
        Assert.Equal("deep-node", failoverResp.Headers.GetValues("X-Glacier-Node").Single());
        Assert.Equal("deep-95b", lastDeepReceivedModel);
        Assert.Contains("from-deep", await failoverResp.Content.ReadAsStringAsync());

        // 6. Status shows circuit open on fast-node
        using var statusDoc = JsonDocument.Parse(await client.GetStringAsync("/api/router/status"));
        var fastStatus = statusDoc.RootElement.GetProperty("nodes").EnumerateArray().Single(n => n.GetProperty("id").GetString() == "fast-node");
        Assert.True(fastStatus.GetProperty("circuit_open").GetBoolean());

        // 7. Embeddings routed to embed-node
        using var embResp = await client.PostAsync(
            "/v1/embeddings",
            new StringContent("""{"model":"auto","input":"hello world"}""", Encoding.UTF8, "application/json"));
        embResp.EnsureSuccessStatusCode();
        Assert.Equal("embed-node", embResp.Headers.GetValues("X-Glacier-Node").Single());
    }

    [Fact]
    public async Task Concurrency_Cap_Spills_Over_To_Secondary_Node()
    {
        int node1Port = GetAvailablePort();
        int node2Port = GetAvailablePort();
        int routerPort = GetAvailablePort();

        var node1Entered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var releaseNode1 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

        using var node1 = GlacierServeApp.CreateBuilder().UsePort(node1Port).Build();
        node1.MapPost("/v1/chat/completions", async ctx =>
        {
            node1Entered.TrySetResult();
            await releaseNode1.Task;
            await ctx.Response.WriteUtf8Async("""{"id":"n1","object":"chat.completion","model":"m1","choices":[{"index":0,"message":{"role":"assistant","content":"n1"},"finish_reason":"stop"}]}""", ctx.RequestAborted);
        });

        using var node2 = GlacierServeApp.CreateBuilder().UsePort(node2Port).Build();
        node2.MapPost("/v1/chat/completions", async ctx =>
        {
            await ctx.Response.WriteUtf8Async("""{"id":"n2","object":"chat.completion","model":"m2","choices":[{"index":0,"message":{"role":"assistant","content":"n2"},"finish_reason":"stop"}]}""", ctx.RequestAborted);
        });

        var cfg = new ClusterRouterConfig
        {
            HealthCheckIntervalSeconds = 0,
            Nodes =
            [
                new ModelNodeConfig { Id = "n1", BaseUrl = $"http://127.0.0.1:{node1Port}", UpstreamModel = "m1", Priority = 1, MaxConcurrentRequests = 1 },
                new ModelNodeConfig { Id = "n2", BaseUrl = $"http://127.0.0.1:{node2Port}", UpstreamModel = "m2", Priority = 2, MaxConcurrentRequests = 1 }
            ],
            Rules =
            [
                new RoutingRuleConfig { Name = "all", MatchModelAliases = ["auto"], SortBy = "priority_asc" }
            ]
        };

        using var router = new ClusterModelRouter(cfg);
        using var routerApp = GlacierServeApp.CreateBuilder().UsePort(routerPort).Build();
        routerApp.MapClusterRouter(router);

        await node1.StartAsync();
        await node2.StartAsync();
        await routerApp.StartAsync();

        using var client = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{routerPort}") };
        var body = """{"model":"auto","messages":[{"role":"user","content":"hello"}]}""";

        var req1Task = client.PostAsync("/v1/chat/completions", new StringContent(body, Encoding.UTF8, "application/json"));
        await node1Entered.Task.WaitAsync(TimeSpan.FromSeconds(5));

        using var resp2 = await client.PostAsync("/v1/chat/completions", new StringContent(body, Encoding.UTF8, "application/json"));
        resp2.EnsureSuccessStatusCode();
        Assert.Equal("n2", resp2.Headers.GetValues("X-Glacier-Node").Single());

        releaseNode1.TrySetResult();
        using var resp1 = await req1Task;
        resp1.EnsureSuccessStatusCode();
        Assert.Equal("n1", resp1.Headers.GetValues("X-Glacier-Node").Single());
    }
}
