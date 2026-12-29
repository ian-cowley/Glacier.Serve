namespace Glacier.Serve.Inference.Routing;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Cluster.Transport;
using Glacier.Serve.Core;
using Glacier.Serve.Diagnostics;
using Glacier.Serve.Serialization;

/// <summary>
/// Resolved routing plan for a request before contacting upstream nodes.
/// </summary>
public sealed record RoutingDecision(
    string RuleName,
    string Reason,
    IReadOnlyList<ModelNodeConfig> Candidates);

/// <summary>
/// Configurable, Native AOT-compatible multi-node OpenAI model router.
/// Routes <c>/v1/chat/completions</c> and <c>/v1/embeddings</c> across heterogeneous
/// upstream servers (<c>litert-lm serve</c>, <c>strix-serve</c>, <c>llama-server</c>, vLLM,
/// Ollama, or cloud gateways) using model capabilities, task kinds, tier priorities,
/// per-node concurrency caps, health checks, and automatic circuit-breaker failover.
/// </summary>
public sealed class ClusterModelRouter : IDisposable
{
    private readonly ClusterRouterConfig _config;
    private readonly HttpClient _httpClient;
    private readonly HttpClient _healthClient;
    private readonly bool _ownsHttpClient;
    private readonly Dictionary<string, NodeRuntimeState> _states = new(StringComparer.OrdinalIgnoreCase);
    private readonly List<ModelNodeConfig> _allNodes;
    private readonly SaguaroServingCoordinator? _saguaroCoordinator;
    private readonly Tq3DisaggregationCoordinator? _tq3Coordinator;
    private SaguaroChatCompletionHandler? _saguaroChatHandler;
    private Action<int, Memory<byte>>? _tq3LayerPacker;
    private CancellationTokenSource? _healthCts;
    private Task? _healthLoopTask;
    private bool _disposed;

    public ClusterRouterConfig Config => _config;
    public SaguaroServingCoordinator? SaguaroCoordinator => _saguaroCoordinator;
    public Tq3DisaggregationCoordinator? Tq3Coordinator => _tq3Coordinator;

    /// <summary>
    /// Registers a live Saguaro/DISCO/JuDi speculative completion handler invoked by
    /// <see cref="ForwardAsync"/> on non-embedding chat completions when
    /// <see cref="ClusterRouterConfig.SaguaroSpeculation"/> is enabled.
    /// </summary>
    public void AttachSaguaroChatHandler(SaguaroChatCompletionHandler? handler) =>
        _saguaroChatHandler = handler;

    /// <summary>
    /// Registers the TQ3 KV layer packing callback invoked when a long-context prompt crosses
    /// <see cref="Tq3DisaggregationRouterPolicy.ComputeBreakEvenPromptTokens"/> and streams over
    /// <see cref="Tq3KvDisaggregationTransport"/>.
    /// </summary>
    public void AttachTq3LayerPacker(Action<int, Memory<byte>>? layerPacker) =>
        _tq3LayerPacker = layerPacker;

    public ClusterModelRouter(ClusterRouterConfig config, HttpClient? httpClient = null)
    {
        ArgumentNullException.ThrowIfNull(config);
        config.Validate();

        _config = config;
        _allNodes = [.. config.Nodes];
        if (httpClient is null)
        {
            _httpClient = new HttpClient(new SocketsHttpHandler
            {
                PooledConnectionLifetime = TimeSpan.FromMinutes(5),
                AutomaticDecompression = DecompressionMethods.None
            })
            {
                Timeout = TimeSpan.FromSeconds(config.RequestTimeoutSeconds)
            };
            _ownsHttpClient = true;
        }
        else
        {
            _httpClient = httpClient;
        }

        _healthClient = new HttpClient(new SocketsHttpHandler
        {
            PooledConnectionLifetime = TimeSpan.FromMinutes(2),
            ConnectTimeout = TimeSpan.FromSeconds(config.HealthCheckTimeoutSeconds)
        })
        {
            Timeout = TimeSpan.FromSeconds(config.HealthCheckTimeoutSeconds)
        };

        foreach (var node in _allNodes)
        {
            _states[node.Id] = new NodeRuntimeState(node);
        }

        if (config.SaguaroSpeculation is { Enabled: true } saguaroCfg)
        {
            _saguaroCoordinator = new SaguaroServingCoordinator(saguaroCfg);
        }

        if (config.Tq3Disaggregation is { Enabled: true } tq3Cfg)
        {
            _tq3Coordinator = new Tq3DisaggregationCoordinator(tq3Cfg);
        }
    }

    /// <summary>
    /// Starts periodic background health probing using <see cref="ClusterRouterConfig.HealthCheckIntervalSeconds"/>.
    /// </summary>
    public void StartBackgroundHealthChecks()
    {
        if (_config.HealthCheckIntervalSeconds <= 0 || _healthLoopTask is not null)
        {
            return;
        }

        _healthCts = new CancellationTokenSource();
        var ct = _healthCts.Token;
        _healthLoopTask = Task.Run(async () =>
        {
            while (!ct.IsCancellationRequested)
            {
                try
                {
                    await ProbeAllNodesAsync(ct).ConfigureAwait(false);
                }
                catch (OperationCanceledException) when (ct.IsCancellationRequested)
                {
                    break;
                }
                catch (Exception ex)
                {
                    GlacierDiagnostics.LogDebug($"[ClusterModelRouter] Health probe cycle error: {ex.Message}");
                }

                try
                {
                    await Task.Delay(TimeSpan.FromSeconds(_config.HealthCheckIntervalSeconds), ct).ConfigureAwait(false);
                }
                catch (OperationCanceledException)
                {
                    break;
                }
            }
        }, ct);
    }

    public async Task ProbeAllNodesAsync(CancellationToken ct = default)
    {
        var tasks = new List<Task>(_allNodes.Count);
        foreach (var node in _allNodes)
        {
            if (!node.Enabled) continue;
            tasks.Add(ProbeNodeAsync(node, ct));
        }
        await Task.WhenAll(tasks).ConfigureAwait(false);
    }

    private async Task ProbeNodeAsync(ModelNodeConfig node, CancellationToken ct)
    {
        if (!_states.TryGetValue(node.Id, out var state)) return;
        string healthPath = string.IsNullOrWhiteSpace(node.HealthPath) ? "/v1/models" : node.HealthPath;
        if (!healthPath.StartsWith('/')) healthPath = "/" + healthPath;
        string url = node.BaseUrl.TrimEnd('/') + healthPath;

        using var req = new HttpRequestMessage(HttpMethod.Get, url);
        ApplyAuthHeader(req, node);

        try
        {
            using var resp = await _healthClient.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
            state.MarkHealth((int)resp.StatusCode < 500, (int)resp.StatusCode < 500 ? null : $"HTTP {(int)resp.StatusCode}");
        }
        catch (Exception ex)
        {
            state.MarkHealth(false, ex.Message);
        }
    }

    /// <summary>
    /// Selects and ranks eligible upstream nodes for the extracted request features.
    /// </summary>
    public RoutingDecision SelectCandidates(RoutingRequestFeatures features)
    {
        ArgumentNullException.ThrowIfNull(features);

        // 1. Direct node targeting by node id or upstream_model (when not asking for a virtual alias).
        var direct = _allNodes.FirstOrDefault(n =>
            n.Enabled &&
            (string.Equals(n.Id, features.RequestedModel, StringComparison.OrdinalIgnoreCase) ||
             string.Equals(n.UpstreamModel, features.RequestedModel, StringComparison.OrdinalIgnoreCase)) &&
            MeetsHardRequestCapabilities(n, features));

        if (direct is not null)
        {
            bool aliasClaimed = _config.Rules.Any(r =>
                r.MatchModelAliases is not null &&
                r.MatchModelAliases.Any(a => string.Equals(a, features.RequestedModel, StringComparison.OrdinalIgnoreCase)));

            if (!aliasClaimed)
            {
                return new RoutingDecision(
                    RuleName: "direct",
                    Reason: $"Direct match for requested model '{features.RequestedModel}'.",
                    Candidates: [direct]);
            }
        }

        // 2. Evaluate declarative rules in priority order.
        foreach (var rule in _config.Rules)
        {
            if (!RuleMatches(rule, features)) continue;

            var eligible = _allNodes
                .Where(n => n.Enabled && MeetsHardRequestCapabilities(n, features) && MeetsRuleCapabilities(n, rule, features))
                .ToList();

            var ordered = RankCandidates(eligible, rule);
            AppendFallbacks(ordered, rule.FallbackNodeIds, features);

            if (ordered.Count > 0)
            {
                return new RoutingDecision(
                    RuleName: rule.Name,
                    Reason: $"Matched rule '{rule.Name}' (task={features.TaskKind}, tools={features.HasTools}, vision={features.HasVision}, audio={features.HasAudio}, ctx~{features.EstimatedContextTokens}).",
                    Candidates: ordered);
            }
        }

        // 3. Safe default fallback matching hard request capabilities.
        var fallbackRule = new RoutingRuleConfig { Name = "default", SortBy = "priority_asc" };
        var defaults = RankCandidates(
            _allNodes.Where(n => n.Enabled && MeetsHardRequestCapabilities(n, features)).ToList(),
            fallbackRule);

        return new RoutingDecision(
            RuleName: "default",
            Reason: defaults.Count > 0
                ? $"No rule matched; using default capability-filtered priority order (task={features.TaskKind})."
                : $"No enabled node satisfies required capabilities (task={features.TaskKind}, vision={features.HasVision}, audio={features.HasAudio}, tools={features.HasTools}, embeddings={features.IsEmbeddings}).",
            Candidates: defaults);
    }

    public async ValueTask ForwardAsync(
        HttpContext ctx,
        RoutingRequestFeatures features,
        ReadOnlyMemory<byte> originalBody,
        string upstreamPath)
    {
        var decision = SelectCandidates(features);
        if (decision.Candidates.Count == 0)
        {
            await WriteJsonErrorAsync(ctx.Response, 503, "no_eligible_node", decision.Reason, ctx.RequestAborted).ConfigureAwait(false);
            return;
        }

        // 1. Live Cross-PC Async Saguaro + DISCO + JuDi Speculative Chat Path (when enabled & handler attached)
        if (!features.IsEmbeddings &&
            _saguaroCoordinator is not null &&
            _saguaroChatHandler is not null)
        {
            var targetNode = ResolvePreferredNode(decision.Candidates, _saguaroCoordinator.Config.TargetNodeId) ?? decision.Candidates[0];
            ChatCompletionResponse? specResponse = await _saguaroChatHandler(
                features,
                originalBody,
                targetNode,
                _saguaroCoordinator,
                ctx.RequestAborted).ConfigureAwait(false);

            if (specResponse is not null)
            {
                var statusSnap = _saguaroCoordinator.GetStatusDto();
                ctx.Response.StatusCode = 200;
                ctx.Response.Headers["X-Glacier-Node"] = targetNode.Id;
                ctx.Response.Headers["X-Glacier-Model"] = targetNode.UpstreamModel;
                ctx.Response.Headers["X-Glacier-Rule"] = decision.RuleName;
                ctx.Response.Headers["X-Glacier-Saguaro-Enabled"] = "true";
                ctx.Response.Headers["X-Glacier-Saguaro-Fanout"] = statusSnap.FanoutBudget.ToString(CultureInfo.InvariantCulture);
                ctx.Response.Headers["X-Glacier-Saguaro-Cache-HitRate"] = statusSnap.CacheHitRate.ToString("F4", CultureInfo.InvariantCulture);
                ctx.Response.Headers["X-Glacier-JuDi-Enabled"] = statusSnap.JuDiEnabled ? "true" : "false";
                ctx.Response.Headers["X-Glacier-JuDi-Protected-NonExact"] = statusSnap.JuDiProtectedNonExactAccepts.ToString(CultureInfo.InvariantCulture);

                await ctx.Response.WriteJsonAsync(
                    specResponse,
                    ServeJsonContext.Default.ChatCompletionResponse,
                    ctx.RequestAborted).ConfigureAwait(false);
                return;
            }
        }

        // 2. TQ3 3-Bit KV Disaggregated Prefill-Decode Break-Even Policy & Live Wire Streaming
        Tq3RoutingDecision? tq3Decision = null;
        Tq3KvTransferMetrics? tq3Transfer = null;
        ulong tq3SeqId = 0;
        IReadOnlyList<ModelNodeConfig> candidateList = decision.Candidates;

        if (!features.IsEmbeddings && _tq3Coordinator is not null)
        {
            var eval = _tq3Coordinator.EvaluatePrefillRouting(features.EstimatedContextTokens);
            tq3Decision = eval;

            if (eval.DisaggregateToRemotePeer)
            {
                var tq3Cfg = _tq3Coordinator.Config;
                if (!string.IsNullOrWhiteSpace(tq3Cfg.DecodePeerTq3Host) &&
                    tq3Cfg.DecodePeerTq3Port > 0 &&
                    _tq3LayerPacker is not null)
                {
                    tq3SeqId = _tq3Coordinator.AllocateSequenceId();
                    try
                    {
                        tq3Transfer = await _tq3Coordinator.StreamPrefillKvAsync(
                            tq3Cfg.DecodePeerTq3Host,
                            tq3Cfg.DecodePeerTq3Port,
                            tq3SeqId,
                            Math.Max(1, features.EstimatedContextTokens),
                            _tq3LayerPacker,
                            ctx.RequestAborted).ConfigureAwait(false);
                    }
                    catch (Exception ex) when (ex is not OperationCanceledException)
                    {
                        GlacierDiagnostics.LogWarning($"[ClusterModelRouter] TQ3 KV disaggregation stream failed; falling back to local prefill: {ex.Message}");
                        tq3Decision = eval with { DisaggregateToRemotePeer = false };
                        _tq3Coordinator.RecordLocalPrefillDecision();
                    }
                }
                else
                {
                    _tq3Coordinator.RecordDisaggregatedDecisionOnly();
                }

                // Prefer configured DecodePeerNodeId if disaggregated prefill succeeded
                if (tq3Decision.Value.DisaggregateToRemotePeer && !string.IsNullOrWhiteSpace(tq3Cfg.DecodePeerNodeId))
                {
                    var decodeNode = ResolvePreferredNode(candidateList, tq3Cfg.DecodePeerNodeId);
                    if (decodeNode is not null && !string.Equals(candidateList[0].Id, decodeNode.Id, StringComparison.OrdinalIgnoreCase))
                    {
                        var reordered = new List<ModelNodeConfig>(candidateList.Count) { decodeNode };
                        foreach (var c in candidateList)
                        {
                            if (!string.Equals(c.Id, decodeNode.Id, StringComparison.OrdinalIgnoreCase))
                                reordered.Add(c);
                        }
                        candidateList = reordered;
                    }
                }
            }
            else
            {
                _tq3Coordinator.RecordLocalPrefillDecision();
            }
        }

        string? lastError = null;
        int maxAttempts = _config.EnableAutoFailover ? candidateList.Count : 1;

        for (int attempt = 0; attempt < maxAttempts; attempt++)
        {
            var node = candidateList[attempt];
            var state = _states[node.Id];

            // Skip saturated nodes when another candidate can serve immediately.
            bool acquired = state.ConcurrencyGate.Wait(0);
            if (!acquired)
            {
                if (attempt + 1 < maxAttempts)
                {
                    continue;
                }

                // All candidates are currently busy; wait on the top candidate.
                node = candidateList[0];
                state = _states[node.Id];
                try
                {
                    await state.ConcurrencyGate.WaitAsync(ctx.RequestAborted).ConfigureAwait(false);
                    acquired = true;
                }
                catch (OperationCanceledException)
                {
                    return;
                }
            }

            state.BeginRequest();
            var sw = Stopwatch.StartNew();
            try
            {
                byte[] rewritten = RequestFeatureExtractor.RewriteUpstreamRequestBody(originalBody, node, features.IsEmbeddings);
                string url = node.BaseUrl.TrimEnd('/') + upstreamPath;

                using var req = new HttpRequestMessage(HttpMethod.Post, url)
                {
                    Content = new ByteArrayContent(rewritten)
                };
                req.Content.Headers.ContentType = new MediaTypeHeaderValue("application/json");
                ApplyAuthHeader(req, node);

                using var resp = await _httpClient.SendAsync(
                    req,
                    features.Stream ? HttpCompletionOption.ResponseHeadersRead : HttpCompletionOption.ResponseContentRead,
                    ctx.RequestAborted).ConfigureAwait(false);

                int status = (int)resp.StatusCode;
                if (status >= 500 && _config.EnableAutoFailover && attempt + 1 < maxAttempts)
                {
                    lastError = $"Node '{node.Id}' returned HTTP {status}.";
                    state.RecordFailure(lastError, _config.CircuitBreakerSeconds);
                    continue;
                }

                ctx.Response.StatusCode = status;
                ctx.Response.Headers["X-Glacier-Node"] = node.Id;
                ctx.Response.Headers["X-Glacier-Model"] = node.UpstreamModel;
                ctx.Response.Headers["X-Glacier-Rule"] = decision.RuleName;

                if (_saguaroCoordinator is not null)
                {
                    ctx.Response.Headers["X-Glacier-Saguaro-Enabled"] = "true";
                    ctx.Response.Headers["X-Glacier-Saguaro-Fanout"] = _saguaroCoordinator.Config.FanoutBudget.ToString(CultureInfo.InvariantCulture);
                    ctx.Response.Headers["X-Glacier-JuDi-Enabled"] = _saguaroCoordinator.Config.EnableJuDi ? "true" : "false";
                }

                if (tq3Decision.HasValue)
                {
                    ctx.Response.Headers["X-Glacier-Tq3-Disaggregated"] = tq3Decision.Value.DisaggregateToRemotePeer ? "true" : "false";
                    ctx.Response.Headers["X-Glacier-Tq3-BreakEven"] = tq3Decision.Value.BreakEvenPromptTokens.ToString(CultureInfo.InvariantCulture);
                    if (tq3Transfer.HasValue)
                    {
                        ctx.Response.Headers["X-Glacier-Tq3-Sequence-Id"] = tq3SeqId.ToString(CultureInfo.InvariantCulture);
                        ctx.Response.Headers["X-Glacier-Tq3-Layers"] = tq3Transfer.Value.LayersTransferred.ToString(CultureInfo.InvariantCulture);
                        ctx.Response.Headers["X-Glacier-Tq3-MiBps"] = tq3Transfer.Value.ThroughputMiBPerSec.ToString("F2", CultureInfo.InvariantCulture);
                    }
                }

                if (features.Stream && status is >= 200 and < 300)
                {
                    ctx.Response.ContentType = resp.Content.Headers.ContentType?.ToString() ?? "text/event-stream; charset=utf-8";
                    ctx.Response.Headers["Cache-Control"] = "no-cache";
                    ctx.Response.UseChunkedTransfer = true;
                    await ctx.Response.EnsureHeadersSentAsync(null, ctx.RequestAborted).ConfigureAwait(false);

                    await using var stream = await resp.Content.ReadAsStreamAsync(ctx.RequestAborted).ConfigureAwait(false);
                    byte[] buffer = new byte[4096];
                    int read;
                    while ((read = await stream.ReadAsync(buffer.AsMemory(), ctx.RequestAborted).ConfigureAwait(false)) > 0)
                    {
                        await ctx.Response.WriteChunkAsync(buffer.AsMemory(0, read), ctx.RequestAborted).ConfigureAwait(false);
                    }
                    await ctx.Response.CompleteChunkedAsync(ctx.RequestAborted).ConfigureAwait(false);
                }
                else
                {
                    byte[] respBytes = await resp.Content.ReadAsByteArrayAsync(ctx.RequestAborted).ConfigureAwait(false);
                    ctx.Response.ContentType = resp.Content.Headers.ContentType?.ToString() ?? "application/json; charset=utf-8";
                    await ctx.Response.WriteBytesAsync(respBytes, ctx.RequestAborted).ConfigureAwait(false);
                }

                sw.Stop();
                if (status < 500)
                {
                    state.RecordSuccess(sw.Elapsed.TotalMilliseconds);
                }
                else
                {
                    state.RecordFailure($"HTTP {status}", _config.CircuitBreakerSeconds);
                }
                return;
            }
            catch (OperationCanceledException) when (ctx.RequestAborted.IsCancellationRequested)
            {
                return;
            }
            catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException or IOException or JsonException)
            {
                sw.Stop();
                lastError = $"Node '{node.Id}' failed: {ex.Message}";
                state.RecordFailure(lastError, _config.CircuitBreakerSeconds);
                GlacierDiagnostics.LogWarning($"[ClusterModelRouter] {lastError}");

                if (ctx.Response.HeadersSent)
                {
                    return;
                }
            }
            finally
            {
                state.EndRequest();
                if (acquired)
                {
                    state.ConcurrencyGate.Release();
                }
            }
        }

        await WriteJsonErrorAsync(
            ctx.Response,
            502,
            "all_nodes_failed",
            lastError ?? "All candidate upstream nodes failed.",
            ctx.RequestAborted).ConfigureAwait(false);
    }

    public ClusterRouterStatusResponse GetStatus()
    {
        var now = DateTimeOffset.UtcNow;
        var list = new List<ClusterNodeStatusDto>(_allNodes.Count);
        int healthyCount = 0;

        foreach (var node in _allNodes)
        {
            var s = _states[node.Id];
            bool circuitOpen = s.IsCircuitOpen(now);
            bool healthy = node.Enabled && s.IsHealthy && !circuitOpen;
            if (healthy) healthyCount++;
            list.Add(s.ToDto(node, now));
        }

        return new ClusterRouterStatusResponse
        {
            DefaultModelAlias = _config.DefaultModelAlias,
            HealthyNodes = healthyCount,
            TotalNodes = _allNodes.Count,
            RuleCount = _config.Rules.Count,
            Nodes = list,
            SaguaroSpeculation = _saguaroCoordinator?.GetStatusDto(),
            Tq3Disaggregation = _tq3Coordinator?.GetStatusDto()
        };
    }

    public RoutingExplainResponse Explain(RoutingRequestFeatures features)
    {
        var decision = SelectCandidates(features);
        var now = DateTimeOffset.UtcNow;
        var candidates = new List<RoutingCandidateDto>(decision.Candidates.Count);
        foreach (var n in decision.Candidates)
        {
            var s = _states[n.Id];
            candidates.Add(new RoutingCandidateDto
            {
                Id = n.Id,
                UpstreamModel = n.UpstreamModel,
                Tier = n.Tier,
                Healthy = s.IsHealthy,
                CircuitOpen = s.IsCircuitOpen(now),
                InFlight = s.InFlight,
                IntelligenceRank = n.Capabilities.IntelligenceRank,
                EstimatedDecodeTokPerSec = n.Capabilities.EstimatedDecodeTokPerSec
            });
        }

        return new RoutingExplainResponse
        {
            RequestedModel = features.RequestedModel,
            TaskKind = features.TaskKind,
            HasTools = features.HasTools,
            HasVision = features.HasVision,
            HasAudio = features.HasAudio,
            EstimatedContextTokens = features.EstimatedContextTokens,
            MatchedRule = decision.RuleName,
            Reason = decision.Reason,
            Candidates = candidates,
            SaguaroSpeculationEligible = _saguaroCoordinator is not null ? !features.IsEmbeddings : null,
            Tq3Disaggregation = (_tq3Coordinator is not null && !features.IsEmbeddings)
                ? _tq3Coordinator.GetExplainDto(features.EstimatedContextTokens)
                : null
        };
    }

    private static ModelNodeConfig? ResolvePreferredNode(IReadOnlyList<ModelNodeConfig> candidates, string? preferredId)
    {
        if (string.IsNullOrWhiteSpace(preferredId)) return null;
        for (int i = 0; i < candidates.Count; i++)
        {
            if (string.Equals(candidates[i].Id, preferredId, StringComparison.OrdinalIgnoreCase))
                return candidates[i];
        }
        return null;
    }

    public List<string> GetAdvertisedModelIds()
    {
        var ids = new List<string>();
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        void Add(string? id)
        {
            if (!string.IsNullOrWhiteSpace(id) && seen.Add(id)) ids.Add(id);
        }

        Add(_config.DefaultModelAlias);
        foreach (var rule in _config.Rules)
        {
            if (rule.MatchModelAliases is null) continue;
            foreach (var alias in rule.MatchModelAliases)
            {
                Add(alias);
            }
        }
        foreach (var node in _allNodes)
        {
            if (node.Enabled) Add(node.Id);
        }

        return ids;
    }

    private static bool RuleMatches(RoutingRuleConfig rule, RoutingRequestFeatures features)
    {
        if (rule.MatchModelAliases is { Count: > 0 })
        {
            bool modelMatched = rule.MatchModelAliases.Any(a =>
                string.Equals(a, "*", StringComparison.Ordinal) ||
                string.Equals(a, features.RequestedModel, StringComparison.OrdinalIgnoreCase));
            if (!modelMatched) return false;
        }

        if (rule.MatchTaskKinds is { Count: > 0 })
        {
            bool taskMatched = rule.MatchTaskKinds.Any(t =>
                string.Equals(t, "*", StringComparison.Ordinal) ||
                string.Equals(t, features.TaskKind, StringComparison.OrdinalIgnoreCase));
            if (!taskMatched) return false;
        }

        if (rule.RequireTools == true && !features.HasTools) return false;
        if (rule.RequireVision == true && !features.HasVision) return false;
        if (rule.RequireAudio == true && !features.HasAudio) return false;
        if (rule.RequireEmbeddings == true && !features.IsEmbeddings) return false;

        return true;
    }

    private static bool MeetsHardRequestCapabilities(ModelNodeConfig node, RoutingRequestFeatures features)
    {
        var caps = node.Capabilities;
        if (features.IsEmbeddings)
        {
            return HasModality(caps, "embeddings");
        }

        if (!HasModality(caps, "text")) return false;
        if (features.HasVision && !HasModality(caps, "vision")) return false;
        if (features.HasAudio && !HasModality(caps, "audio")) return false;
        if (features.HasTools && !caps.SupportsTools) return false;
        if (features.Stream && !caps.SupportsStreaming) return false;
        if (features.EstimatedContextTokens > 0 && caps.MaxContextTokens < features.EstimatedContextTokens) return false;

        return true;
    }

    private static bool MeetsRuleCapabilities(ModelNodeConfig node, RoutingRuleConfig rule, RoutingRequestFeatures features)
    {
        var caps = node.Capabilities;

        if (rule.ExcludeNodeIds is { Count: > 0 } &&
            rule.ExcludeNodeIds.Any(id => string.Equals(id, node.Id, StringComparison.OrdinalIgnoreCase)))
        {
            return false;
        }

        if (rule.RequireTools == true && !caps.SupportsTools) return false;
        if (rule.RequireVision == true && !HasModality(caps, "vision")) return false;
        if (rule.RequireAudio == true && !HasModality(caps, "audio")) return false;
        if (rule.RequireThinking == true && !caps.SupportsThinking) return false;
        if (rule.RequireEmbeddings == true && !HasModality(caps, "embeddings")) return false;

        int minCtx = Math.Max(rule.MinContextTokens ?? 0, features.EstimatedContextTokens);
        if (minCtx > 0 && caps.MaxContextTokens < minCtx) return false;

        if (rule.MinIntelligence.HasValue && caps.IntelligenceRank < rule.MinIntelligence.Value) return false;
        if (rule.MaxIntelligence.HasValue && caps.IntelligenceRank > rule.MaxIntelligence.Value) return false;
        if (rule.MinDecodeTokPerSec.HasValue && caps.EstimatedDecodeTokPerSec < rule.MinDecodeTokPerSec.Value) return false;

        if (rule.RequiredStrengths is { Count: > 0 })
        {
            foreach (string req in rule.RequiredStrengths)
            {
                if (!caps.Strengths.Any(s => string.Equals(s, req, StringComparison.OrdinalIgnoreCase)))
                {
                    return false;
                }
            }
        }

        return true;
    }

    private List<ModelNodeConfig> RankCandidates(List<ModelNodeConfig> eligible, RoutingRuleConfig rule)
    {
        if (eligible.Count <= 1) return eligible;

        var now = DateTimeOffset.UtcNow;
        var preferredNodeOrder = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        if (rule.PreferredNodeIds is { Count: > 0 })
        {
            for (int i = 0; i < rule.PreferredNodeIds.Count; i++)
            {
                preferredNodeOrder.TryAdd(rule.PreferredNodeIds[i], i);
            }
        }

        var preferredTierOrder = new Dictionary<int, int>();
        if (rule.PreferredTiers is { Count: > 0 })
        {
            for (int i = 0; i < rule.PreferredTiers.Count; i++)
            {
                preferredTierOrder.TryAdd(rule.PreferredTiers[i], i);
            }
        }

        string sortBy = (rule.SortBy ?? "priority_asc").Trim().ToLowerInvariant();

        eligible.Sort((a, b) =>
        {
            var sa = _states[a.Id];
            var sb = _states[b.Id];

            bool aHealthy = sa.IsHealthy && !sa.IsCircuitOpen(now);
            bool bHealthy = sb.IsHealthy && !sb.IsCircuitOpen(now);
            int cmp = bHealthy.CompareTo(aHealthy);
            if (cmp != 0) return cmp;

            bool aHasSlot = sa.InFlight < a.MaxConcurrentRequests;
            bool bHasSlot = sb.InFlight < b.MaxConcurrentRequests;
            cmp = bHasSlot.CompareTo(aHasSlot);
            if (cmp != 0) return cmp;

            int aPrefNode = preferredNodeOrder.TryGetValue(a.Id, out int an) ? an : int.MaxValue;
            int bPrefNode = preferredNodeOrder.TryGetValue(b.Id, out int bn) ? bn : int.MaxValue;
            cmp = aPrefNode.CompareTo(bPrefNode);
            if (cmp != 0) return cmp;

            int aPrefTier = preferredTierOrder.TryGetValue(a.Tier, out int at) ? at : int.MaxValue;
            int bPrefTier = preferredTierOrder.TryGetValue(b.Tier, out int bt) ? bt : int.MaxValue;
            cmp = aPrefTier.CompareTo(bPrefTier);
            if (cmp != 0) return cmp;

            cmp = sortBy switch
            {
                "tier_asc" => a.Tier.CompareTo(b.Tier),
                "speed_desc" => b.Capabilities.EstimatedDecodeTokPerSec.CompareTo(a.Capabilities.EstimatedDecodeTokPerSec),
                "intelligence_desc" => b.Capabilities.IntelligenceRank.CompareTo(a.Capabilities.IntelligenceRank),
                "least_loaded" => ((double)sa.InFlight / a.MaxConcurrentRequests).CompareTo((double)sb.InFlight / b.MaxConcurrentRequests),
                _ => a.Priority.CompareTo(b.Priority)
            };
            if (cmp != 0) return cmp;

            return a.Priority.CompareTo(b.Priority);
        });

        return eligible;
    }

    private void AppendFallbacks(List<ModelNodeConfig> ordered, List<string>? fallbackIds, RoutingRequestFeatures features)
    {
        if (fallbackIds is null || fallbackIds.Count == 0) return;
        var seen = new HashSet<string>(ordered.Select(n => n.Id), StringComparer.OrdinalIgnoreCase);

        foreach (string id in fallbackIds)
        {
            if (seen.Contains(id)) continue;
            var node = _allNodes.FirstOrDefault(n =>
                n.Enabled &&
                string.Equals(n.Id, id, StringComparison.OrdinalIgnoreCase) &&
                MeetsHardRequestCapabilities(n, features));
            if (node is not null)
            {
                ordered.Add(node);
                seen.Add(node.Id);
            }
        }
    }

    private static bool HasModality(ModelNodeCapabilities caps, string modality)
    {
        return caps.Modalities.Any(m => string.Equals(m, modality, StringComparison.OrdinalIgnoreCase));
    }

    private static void ApplyAuthHeader(HttpRequestMessage req, ModelNodeConfig node)
    {
        if (string.IsNullOrWhiteSpace(node.ApiKeyEnvVar)) return;
        string? token = Environment.GetEnvironmentVariable(node.ApiKeyEnvVar);
        if (!string.IsNullOrWhiteSpace(token))
        {
            req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
        }
    }

    private static async ValueTask WriteJsonErrorAsync(HttpResponse response, int statusCode, string type, string message, CancellationToken ct)
    {
        response.StatusCode = statusCode;
        var err = new ApiErrorResponse
        {
            Error = new ApiErrorDetail
            {
                Type = type,
                Message = message
            }
        };
        await response.WriteJsonAsync(err, ServeJsonContext.Default.ApiErrorResponse, ct).ConfigureAwait(false);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        _healthCts?.Cancel();
        _healthCts?.Dispose();
        _healthClient.Dispose();
        if (_ownsHttpClient)
        {
            _httpClient.Dispose();
        }
        _saguaroCoordinator?.Dispose();

        foreach (var state in _states.Values)
        {
            state.Dispose();
        }
    }

    private sealed class NodeRuntimeState : IDisposable
    {
        private readonly object _lock = new();
        private long _totalRequests;
        private long _failedRequests;
        private int _inFlight;
        private double _ewmaLatencyMs;
        private bool _isHealthy = true;
        private DateTimeOffset _circuitOpenUntilUtc = DateTimeOffset.MinValue;
        private string? _lastError;
        private DateTimeOffset? _lastCheckedUtc;

        public SemaphoreSlim ConcurrencyGate { get; }
        public bool IsHealthy { get { lock (_lock) return _isHealthy; } }
        public int InFlight => Volatile.Read(ref _inFlight);

        public NodeRuntimeState(ModelNodeConfig node)
        {
            ConcurrencyGate = new SemaphoreSlim(node.MaxConcurrentRequests, node.MaxConcurrentRequests);
        }

        public bool IsCircuitOpen(DateTimeOffset nowUtc)
        {
            lock (_lock) return nowUtc < _circuitOpenUntilUtc;
        }

        public void BeginRequest()
        {
            Interlocked.Increment(ref _totalRequests);
            Interlocked.Increment(ref _inFlight);
        }

        public void EndRequest()
        {
            Interlocked.Decrement(ref _inFlight);
        }

        public void RecordSuccess(double elapsedMs)
        {
            lock (_lock)
            {
                _isHealthy = true;
                _circuitOpenUntilUtc = DateTimeOffset.MinValue;
                _lastError = null;
                _lastCheckedUtc = DateTimeOffset.UtcNow;
                _ewmaLatencyMs = _ewmaLatencyMs <= 0
                    ? elapsedMs
                    : (0.25 * elapsedMs) + (0.75 * _ewmaLatencyMs);
            }
        }

        public void RecordFailure(string error, int circuitBreakerSeconds)
        {
            Interlocked.Increment(ref _failedRequests);
            lock (_lock)
            {
                _lastError = error;
                _lastCheckedUtc = DateTimeOffset.UtcNow;
                if (circuitBreakerSeconds > 0)
                {
                    _circuitOpenUntilUtc = DateTimeOffset.UtcNow.AddSeconds(circuitBreakerSeconds);
                }
            }
        }

        public void MarkHealth(bool healthy, string? error)
        {
            lock (_lock)
            {
                _isHealthy = healthy;
                _lastCheckedUtc = DateTimeOffset.UtcNow;
                if (healthy)
                {
                    _lastError = null;
                    _circuitOpenUntilUtc = DateTimeOffset.MinValue;
                }
                else
                {
                    _lastError = error;
                }
            }
        }

        public ClusterNodeStatusDto ToDto(ModelNodeConfig node, DateTimeOffset nowUtc)
        {
            lock (_lock)
            {
                return new ClusterNodeStatusDto
                {
                    Id = node.Id,
                    BaseUrl = node.BaseUrl,
                    UpstreamModel = node.UpstreamModel,
                    Tier = node.Tier,
                    Priority = node.Priority,
                    Enabled = node.Enabled,
                    Healthy = node.Enabled && _isHealthy && nowUtc >= _circuitOpenUntilUtc,
                    CircuitOpen = nowUtc < _circuitOpenUntilUtc,
                    InFlight = Volatile.Read(ref _inFlight),
                    MaxConcurrentRequests = node.MaxConcurrentRequests,
                    TotalRequests = Interlocked.Read(ref _totalRequests),
                    FailedRequests = Interlocked.Read(ref _failedRequests),
                    EwmaLatencyMs = Math.Round(_ewmaLatencyMs, 2),
                    LastError = _lastError,
                    LastCheckedUtc = _lastCheckedUtc?.ToString("O")
                };
            }
        }

        public void Dispose()
        {
            ConcurrencyGate.Dispose();
        }
    }
}
