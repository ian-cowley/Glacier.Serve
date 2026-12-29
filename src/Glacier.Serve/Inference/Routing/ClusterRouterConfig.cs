namespace Glacier.Serve.Inference.Routing;

using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;
using Glacier.Serve.Serialization;

/// <summary>
/// Declarative, Native AOT-serializable configuration for <see cref="ClusterModelRouter"/>.
/// Allows routing OpenAI-compatible requests across heterogeneous local/remote nodes using
/// model capabilities, task kinds, tier priorities, concurrency caps, and failover rules.
/// </summary>
public sealed partial class ClusterRouterConfig
{
    [JsonPropertyName("default_model_alias")]
    public string DefaultModelAlias { get; set; } = "auto";

    [JsonPropertyName("health_check_interval_seconds")]
    public int HealthCheckIntervalSeconds { get; set; } = 15;

    [JsonPropertyName("health_check_timeout_seconds")]
    public int HealthCheckTimeoutSeconds { get; set; } = 3;

    [JsonPropertyName("request_timeout_seconds")]
    public int RequestTimeoutSeconds { get; set; } = 180;

    [JsonPropertyName("circuit_breaker_seconds")]
    public int CircuitBreakerSeconds { get; set; } = 20;

    [JsonPropertyName("enable_auto_failover")]
    public bool EnableAutoFailover { get; set; } = true;

    [JsonPropertyName("enable_task_classification")]
    public bool EnableTaskClassification { get; set; } = true;

    [JsonPropertyName("nodes")]
    public List<ModelNodeConfig> Nodes { get; set; } = [];

    [JsonPropertyName("rules")]
    public List<RoutingRuleConfig> Rules { get; set; } = [];

    /// <summary>
    /// Optional Cross-PC Async Saguaro + 128B DISCO + opt-in JuDi speculative serving configuration.
    /// Disabled by default for backwards compatibility.
    /// </summary>
    [JsonPropertyName("saguaro_speculation")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public SaguaroSpeculationConfig? SaguaroSpeculation { get; set; }

    /// <summary>
    /// Optional TQ3 3-bit KV cache disaggregated prefill-decode routing and streaming configuration.
    /// Disabled by default for backwards compatibility.
    /// </summary>
    [JsonPropertyName("tq3_disaggregation")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public Tq3DisaggregationConfig? Tq3Disaggregation { get; set; }

    [GeneratedRegex(@"^[A-Za-z_][A-Za-z0-9_]*$")]
    private static partial Regex EnvVarNameRegex();

    public static ClusterRouterConfig LoadFromFile(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        string json = File.ReadAllText(path);
        return FromJson(json);
    }

    public static ClusterRouterConfig FromJson(string json)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(json);
        var config = JsonSerializer.Deserialize(json, ServeJsonContext.Default.ClusterRouterConfig)
            ?? throw new InvalidDataException("ClusterRouterConfig JSON deserialized to null.");
        config.Validate();
        return config;
    }

    public string ToJson()
    {
        return JsonSerializer.Serialize(this, ServeJsonContext.Default.ClusterRouterConfig);
    }

    /// <summary>
    /// Validates node definitions, URLs, concurrency caps, and credential env-var names.
    /// Throws <see cref="InvalidOperationException"/> if the configuration is invalid.
    /// </summary>
    public void Validate()
    {
        if (Nodes is null || Nodes.Count == 0)
        {
            throw new InvalidOperationException("ClusterRouterConfig must define at least one node.");
        }

        if (HealthCheckIntervalSeconds < 0)
        {
            throw new InvalidOperationException("health_check_interval_seconds must be >= 0.");
        }

        if (HealthCheckTimeoutSeconds <= 0)
        {
            throw new InvalidOperationException("health_check_timeout_seconds must be > 0.");
        }

        if (RequestTimeoutSeconds <= 0)
        {
            throw new InvalidOperationException("request_timeout_seconds must be > 0.");
        }

        if (CircuitBreakerSeconds < 0)
        {
            throw new InvalidOperationException("circuit_breaker_seconds must be >= 0.");
        }

        var seenIds = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var node in Nodes)
        {
            if (string.IsNullOrWhiteSpace(node.Id))
            {
                throw new InvalidOperationException("Every node must have a non-empty 'id'.");
            }

            if (!seenIds.Add(node.Id))
            {
                throw new InvalidOperationException($"Duplicate node id '{node.Id}' in ClusterRouterConfig.");
            }

            if (string.IsNullOrWhiteSpace(node.BaseUrl) ||
                !Uri.TryCreate(node.BaseUrl, UriKind.Absolute, out var uri) ||
                (uri.Scheme != Uri.UriSchemeHttp && uri.Scheme != Uri.UriSchemeHttps))
            {
                throw new InvalidOperationException(
                    $"Node '{node.Id}' has invalid base_url '{node.BaseUrl}'. Must be an absolute http:// or https:// URL.");
            }

            if (string.IsNullOrWhiteSpace(node.UpstreamModel))
            {
                throw new InvalidOperationException($"Node '{node.Id}' must define a non-empty 'upstream_model'.");
            }

            if (node.MaxConcurrentRequests < 1)
            {
                throw new InvalidOperationException($"Node '{node.Id}' max_concurrent_requests must be >= 1.");
            }

            if (node.Weight < 1)
            {
                throw new InvalidOperationException($"Node '{node.Id}' weight must be >= 1.");
            }

            if (!string.IsNullOrWhiteSpace(node.ApiKeyEnvVar) && !EnvVarNameRegex().IsMatch(node.ApiKeyEnvVar))
            {
                throw new InvalidOperationException(
                    $"Node '{node.Id}' api_key_env_var must be an environment variable name (e.g. 'MY_NODE_API_KEY'), never a literal secret.");
            }

            node.Capabilities ??= new ModelNodeCapabilities();
            if (node.Capabilities.Modalities is null || node.Capabilities.Modalities.Count == 0)
            {
                node.Capabilities.Modalities = ["text"];
            }
        }

        if (Rules is not null)
        {
            foreach (var rule in Rules)
            {
                if (string.IsNullOrWhiteSpace(rule.Name))
                {
                    throw new InvalidOperationException("Every routing rule must have a non-empty 'name'.");
                }
            }
        }

        SaguaroSpeculation?.Validate();
        Tq3Disaggregation?.Validate();
    }
}

/// <summary>
/// Describes a single OpenAI-compatible upstream model node (e.g., <c>litert-lm serve</c>,
/// <c>llama-server</c>, <c>strix-serve</c>, vLLM, Ollama, or remote gateway).
/// </summary>
public sealed class ModelNodeConfig
{
    [JsonPropertyName("id")]
    public string Id { get; set; } = string.Empty;

    [JsonPropertyName("base_url")]
    public string BaseUrl { get; set; } = string.Empty;

    [JsonPropertyName("upstream_model")]
    public string UpstreamModel { get; set; } = string.Empty;

    /// <summary>
    /// Optional environment variable name supplying a Bearer token for this upstream node.
    /// Never place raw API keys in configuration files.
    /// </summary>
    [JsonPropertyName("api_key_env_var")]
    public string? ApiKeyEnvVar { get; set; }

    [JsonPropertyName("tier")]
    public int Tier { get; set; } = 1;

    [JsonPropertyName("priority")]
    public int Priority { get; set; } = 100;

    [JsonPropertyName("max_concurrent_requests")]
    public int MaxConcurrentRequests { get; set; } = 2;

    [JsonPropertyName("weight")]
    public int Weight { get; set; } = 1;

    [JsonPropertyName("health_path")]
    public string HealthPath { get; set; } = "/v1/models";

    [JsonPropertyName("enabled")]
    public bool Enabled { get; set; } = true;

    [JsonPropertyName("default_temperature")]
    public double? DefaultTemperature { get; set; }

    [JsonPropertyName("default_max_tokens")]
    public int? DefaultMaxTokens { get; set; }

    [JsonPropertyName("disable_thinking")]
    public bool? DisableThinking { get; set; }

    [JsonPropertyName("capabilities")]
    public ModelNodeCapabilities Capabilities { get; set; } = new();
}

/// <summary>
/// Declares the capabilities and performance profile of a model node so routing rules can
/// select the right tier automatically without hardcoding machine names.
/// </summary>
public sealed class ModelNodeCapabilities
{
    [JsonPropertyName("modalities")]
    public List<string> Modalities { get; set; } = ["text"];

    [JsonPropertyName("supports_tools")]
    public bool SupportsTools { get; set; } = true;

    [JsonPropertyName("supports_thinking")]
    public bool SupportsThinking { get; set; }

    [JsonPropertyName("supports_streaming")]
    public bool SupportsStreaming { get; set; } = true;

    [JsonPropertyName("max_context_tokens")]
    public int MaxContextTokens { get; set; } = 8192;

    [JsonPropertyName("estimated_decode_tok_per_sec")]
    public double EstimatedDecodeTokPerSec { get; set; }

    [JsonPropertyName("intelligence_rank")]
    public int IntelligenceRank { get; set; } = 50;

    [JsonPropertyName("strengths")]
    public List<string> Strengths { get; set; } = [];
}

/// <summary>
/// A declarative capability- and task-based routing rule evaluated in order.
/// </summary>
public sealed class RoutingRuleConfig
{
    [JsonPropertyName("name")]
    public string Name { get; set; } = string.Empty;

    [JsonPropertyName("match_model_aliases")]
    public List<string>? MatchModelAliases { get; set; }

    [JsonPropertyName("match_task_kinds")]
    public List<string>? MatchTaskKinds { get; set; }

    [JsonPropertyName("require_tools")]
    public bool? RequireTools { get; set; }

    [JsonPropertyName("require_vision")]
    public bool? RequireVision { get; set; }

    [JsonPropertyName("require_audio")]
    public bool? RequireAudio { get; set; }

    [JsonPropertyName("require_thinking")]
    public bool? RequireThinking { get; set; }

    [JsonPropertyName("require_embeddings")]
    public bool? RequireEmbeddings { get; set; }

    [JsonPropertyName("min_context_tokens")]
    public int? MinContextTokens { get; set; }

    [JsonPropertyName("min_intelligence")]
    public int? MinIntelligence { get; set; }

    [JsonPropertyName("max_intelligence")]
    public int? MaxIntelligence { get; set; }

    [JsonPropertyName("min_decode_tok_per_sec")]
    public double? MinDecodeTokPerSec { get; set; }

    [JsonPropertyName("required_strengths")]
    public List<string>? RequiredStrengths { get; set; }

    [JsonPropertyName("preferred_tiers")]
    public List<int>? PreferredTiers { get; set; }

    [JsonPropertyName("preferred_node_ids")]
    public List<string>? PreferredNodeIds { get; set; }

    [JsonPropertyName("exclude_node_ids")]
    public List<string>? ExcludeNodeIds { get; set; }

    /// <summary>
    /// Candidate ordering strategy within matching healthy nodes:
    /// <c>priority_asc</c>, <c>tier_asc</c>, <c>speed_desc</c>, <c>intelligence_desc</c>, or <c>least_loaded</c>.
    /// </summary>
    [JsonPropertyName("sort_by")]
    public string SortBy { get; set; } = "priority_asc";

    [JsonPropertyName("fallback_node_ids")]
    public List<string>? FallbackNodeIds { get; set; }
}

/// <summary>
/// AOT-serializable status snapshot for <c>GET /api/router/status</c>.
/// </summary>
public sealed class ClusterRouterStatusResponse
{
    [JsonPropertyName("default_model_alias")]
    public string DefaultModelAlias { get; set; } = "auto";

    [JsonPropertyName("healthy_nodes")]
    public int HealthyNodes { get; set; }

    [JsonPropertyName("total_nodes")]
    public int TotalNodes { get; set; }

    [JsonPropertyName("rule_count")]
    public int RuleCount { get; set; }

    [JsonPropertyName("nodes")]
    public List<ClusterNodeStatusDto> Nodes { get; set; } = [];

    [JsonPropertyName("saguaro_speculation")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public SaguaroStatusDto? SaguaroSpeculation { get; set; }

    [JsonPropertyName("tq3_disaggregation")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public Tq3DisaggregationStatusDto? Tq3Disaggregation { get; set; }
}

public sealed class ClusterNodeStatusDto
{
    [JsonPropertyName("id")]
    public string Id { get; set; } = string.Empty;

    [JsonPropertyName("base_url")]
    public string BaseUrl { get; set; } = string.Empty;

    [JsonPropertyName("upstream_model")]
    public string UpstreamModel { get; set; } = string.Empty;

    [JsonPropertyName("tier")]
    public int Tier { get; set; }

    [JsonPropertyName("priority")]
    public int Priority { get; set; }

    [JsonPropertyName("enabled")]
    public bool Enabled { get; set; }

    [JsonPropertyName("healthy")]
    public bool Healthy { get; set; }

    [JsonPropertyName("circuit_open")]
    public bool CircuitOpen { get; set; }

    [JsonPropertyName("in_flight")]
    public int InFlight { get; set; }

    [JsonPropertyName("max_concurrent_requests")]
    public int MaxConcurrentRequests { get; set; }

    [JsonPropertyName("total_requests")]
    public long TotalRequests { get; set; }

    [JsonPropertyName("failed_requests")]
    public long FailedRequests { get; set; }

    [JsonPropertyName("ewma_latency_ms")]
    public double EwmaLatencyMs { get; set; }

    [JsonPropertyName("last_error")]
    public string? LastError { get; set; }

    [JsonPropertyName("last_checked_utc")]
    public string? LastCheckedUtc { get; set; }
}

/// <summary>
/// Dry-run routing explanation payload for <c>POST /api/router/explain</c>.
/// </summary>
public sealed class RoutingExplainResponse
{
    [JsonPropertyName("requested_model")]
    public string RequestedModel { get; set; } = string.Empty;

    [JsonPropertyName("task_kind")]
    public string TaskKind { get; set; } = "general";

    [JsonPropertyName("has_tools")]
    public bool HasTools { get; set; }

    [JsonPropertyName("has_vision")]
    public bool HasVision { get; set; }

    [JsonPropertyName("has_audio")]
    public bool HasAudio { get; set; }

    [JsonPropertyName("estimated_context_tokens")]
    public int EstimatedContextTokens { get; set; }

    [JsonPropertyName("matched_rule")]
    public string MatchedRule { get; set; } = string.Empty;

    [JsonPropertyName("reason")]
    public string Reason { get; set; } = string.Empty;

    [JsonPropertyName("candidates")]
    public List<RoutingCandidateDto> Candidates { get; set; } = [];

    [JsonPropertyName("saguaro_speculation_eligible")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? SaguaroSpeculationEligible { get; set; }

    [JsonPropertyName("tq3_disaggregation")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public Tq3DisaggregationExplainDto? Tq3Disaggregation { get; set; }
}

/// <summary>
/// Declarative configuration for Cross-PC Async Saguaro geometric fan-out + 128-byte DISCO
/// TCP_NODELAY speculative coordination + opt-in JuDi delimiter-aware divergence gating.
/// </summary>
public sealed class SaguaroSpeculationConfig
{
    [JsonPropertyName("enabled")]
    public bool Enabled { get; set; }

    [JsonPropertyName("draft_node_id")]
    public string? DraftNodeId { get; set; }

    [JsonPropertyName("target_node_id")]
    public string? TargetNodeId { get; set; }

    [JsonPropertyName("target_disco_host")]
    public string? TargetDiscoHost { get; set; }

    [JsonPropertyName("target_disco_port")]
    public int TargetDiscoPort { get; set; }

    [JsonPropertyName("fanout_budget")]
    public int FanoutBudget { get; set; } = 4;

    [JsonPropertyName("alpha_estimate")]
    public float AlphaEstimate { get; set; } = 0.68f;

    [JsonPropertyName("enable_judi")]
    public bool EnableJuDi { get; set; }

    [JsonPropertyName("judi_tau")]
    public float JuDiTau { get; set; } = 0.70f;

    [JsonPropertyName("max_draft_tokens")]
    public int MaxDraftTokens { get; set; } = 4;

    public void Validate()
    {
        if (FanoutBudget < 0 || FanoutBudget > Glacier.Cluster.Inference.Pipeline.SaguaroFanoutCoordinator.MaxSupportedBudget)
        {
            throw new InvalidOperationException(
                $"saguaro_speculation.fanout_budget ({FanoutBudget}) must be in [0, {Glacier.Cluster.Inference.Pipeline.SaguaroFanoutCoordinator.MaxSupportedBudget}].");
        }

        if (!float.IsFinite(AlphaEstimate) || AlphaEstimate <= 0f || AlphaEstimate >= 1f)
        {
            throw new InvalidOperationException("saguaro_speculation.alpha_estimate must be finite and in (0, 1).");
        }

        if (!float.IsFinite(JuDiTau) || JuDiTau <= 0f || JuDiTau > 1f)
        {
            throw new InvalidOperationException("saguaro_speculation.judi_tau must be finite and in (0, 1].");
        }

        if (MaxDraftTokens < 1 || MaxDraftTokens > Glacier.Cluster.Protocol.Inference.DiscoDraftPayload.MaxDraftTokens)
        {
            throw new InvalidOperationException(
                $"saguaro_speculation.max_draft_tokens ({MaxDraftTokens}) must be in [1, {Glacier.Cluster.Protocol.Inference.DiscoDraftPayload.MaxDraftTokens}].");
        }

        if (TargetDiscoPort < 0 || TargetDiscoPort > 65535)
        {
            throw new InvalidOperationException($"saguaro_speculation.target_disco_port ({TargetDiscoPort}) must be in [0, 65535].");
        }
    }
}

/// <summary>
/// Declarative configuration for TQ3 3-bit KV disaggregated prefill-decode routing and
/// layer-pipelined TCP_NODELAY KV streaming.
/// </summary>
public sealed class Tq3DisaggregationConfig
{
    [JsonPropertyName("enabled")]
    public bool Enabled { get; set; }

    [JsonPropertyName("prefill_peer_node_id")]
    public string? PrefillPeerNodeId { get; set; }

    [JsonPropertyName("decode_peer_node_id")]
    public string? DecodePeerNodeId { get; set; }

    [JsonPropertyName("decode_peer_tq3_host")]
    public string? DecodePeerTq3Host { get; set; }

    [JsonPropertyName("decode_peer_tq3_port")]
    public int DecodePeerTq3Port { get; set; }

    [JsonPropertyName("local_prefill_tok_per_sec")]
    public double LocalPrefillTokPerSec { get; set; } = 435.0;

    [JsonPropertyName("remote_prefill_tok_per_sec")]
    public double RemotePrefillTokPerSec { get; set; } = 1200.0;

    [JsonPropertyName("wire_bandwidth_mb_per_sec")]
    public double WireBandwidthMBps { get; set; } = 111.4;

    [JsonPropertyName("bytes_per_token")]
    public int BytesPerToken { get; set; } = Glacier.Cluster.Transport.Tq3DisaggregationRouterPolicy.DefaultTq3BytesPerToken;

    [JsonPropertyName("pack_ms_per_token")]
    public double PackMsPerToken { get; set; } = 0.00696;

    [JsonPropertyName("fixed_setup_overhead_ms")]
    public double FixedSetupOverheadMs { get; set; } = 50.0;

    [JsonPropertyName("layer_pipelined")]
    public bool LayerPipelined { get; set; } = true;

    [JsonPropertyName("remote_fits_model_in_memory")]
    public bool RemoteFitsModelInMemory { get; set; } = true;

    [JsonPropertyName("total_layers")]
    public ushort TotalLayers { get; set; } = 25;

    [JsonPropertyName("kv_heads")]
    public ushort KvHeads { get; set; } = 1;

    [JsonPropertyName("head_dim")]
    public ushort HeadDim { get; set; } = 256;

    public void Validate()
    {
        if (!double.IsFinite(LocalPrefillTokPerSec) || LocalPrefillTokPerSec <= 0.0)
            throw new InvalidOperationException("tq3_disaggregation.local_prefill_tok_per_sec must be > 0.");
        if (!double.IsFinite(RemotePrefillTokPerSec) || RemotePrefillTokPerSec <= 0.0)
            throw new InvalidOperationException("tq3_disaggregation.remote_prefill_tok_per_sec must be > 0.");
        if (!double.IsFinite(WireBandwidthMBps) || WireBandwidthMBps <= 0.0)
            throw new InvalidOperationException("tq3_disaggregation.wire_bandwidth_mb_per_sec must be > 0.");
        if (BytesPerToken < 1)
            throw new InvalidOperationException("tq3_disaggregation.bytes_per_token must be >= 1.");
        if (!double.IsFinite(PackMsPerToken) || PackMsPerToken < 0.0)
            throw new InvalidOperationException("tq3_disaggregation.pack_ms_per_token must be >= 0.");
        if (!double.IsFinite(FixedSetupOverheadMs) || FixedSetupOverheadMs < 0.0)
            throw new InvalidOperationException("tq3_disaggregation.fixed_setup_overhead_ms must be >= 0.");
        if (TotalLayers < 1)
            throw new InvalidOperationException("tq3_disaggregation.total_layers must be >= 1.");
        if (KvHeads < 1)
            throw new InvalidOperationException("tq3_disaggregation.kv_heads must be >= 1.");
        if (HeadDim < 8 || (HeadDim % 8) != 0)
            throw new InvalidOperationException("tq3_disaggregation.head_dim must be a positive multiple of 8.");
        if (DecodePeerTq3Port < 0 || DecodePeerTq3Port > 65535)
            throw new InvalidOperationException($"tq3_disaggregation.decode_peer_tq3_port ({DecodePeerTq3Port}) must be in [0, 65535].");
    }
}

/// <summary>
/// Live telemetry snapshot for Saguaro/DISCO/JuDi speculative serving exposed on <c>GET /api/router/status</c>.
/// </summary>
public sealed class SaguaroStatusDto
{
    [JsonPropertyName("enabled")] public bool Enabled { get; set; }
    [JsonPropertyName("draft_node_id")] public string? DraftNodeId { get; set; }
    [JsonPropertyName("target_node_id")] public string? TargetNodeId { get; set; }
    [JsonPropertyName("fanout_budget")] public int FanoutBudget { get; set; }
    [JsonPropertyName("judi_enabled")] public bool JuDiEnabled { get; set; }
    [JsonPropertyName("judi_tau")] public float JuDiTau { get; set; }
    [JsonPropertyName("total_rounds")] public long TotalRounds { get; set; }
    [JsonPropertyName("total_tokens_emitted")] public long TotalTokensEmitted { get; set; }
    [JsonPropertyName("cache_lookups")] public long CacheLookups { get; set; }
    [JsonPropertyName("cache_hits")] public long CacheHits { get; set; }
    [JsonPropertyName("cache_hit_rate")] public double CacheHitRate { get; set; }
    [JsonPropertyName("accept_all_hits")] public long AcceptAllHits { get; set; }
    [JsonPropertyName("reject_recovery_hits")] public long RejectRecoveryHits { get; set; }
    [JsonPropertyName("mean_tokens_per_round")] public double MeanTokensPerRound { get; set; }
    [JsonPropertyName("mean_wire_rtt_ms")] public double MeanWireRttMs { get; set; }
    [JsonPropertyName("mean_draft_stall_ms")] public double MeanDraftStallMs { get; set; }
    [JsonPropertyName("judi_exact_accepts")] public long JuDiExactAccepts { get; set; }
    [JsonPropertyName("judi_relaxed_accepts")] public long JuDiRelaxedAccepts { get; set; }
    [JsonPropertyName("judi_rejects")] public long JuDiRejects { get; set; }
    [JsonPropertyName("judi_protected_span_evals")] public long JuDiProtectedSpanEvals { get; set; }
    [JsonPropertyName("judi_protected_non_exact_accepts")] public long JuDiProtectedNonExactAccepts { get; set; }
}

/// <summary>
/// Live telemetry snapshot for TQ3 3-bit KV disaggregated prefill-decode exposed on <c>GET /api/router/status</c>.
/// </summary>
public sealed class Tq3DisaggregationStatusDto
{
    [JsonPropertyName("enabled")] public bool Enabled { get; set; }
    [JsonPropertyName("prefill_peer_node_id")] public string? PrefillPeerNodeId { get; set; }
    [JsonPropertyName("decode_peer_node_id")] public string? DecodePeerNodeId { get; set; }
    [JsonPropertyName("break_even_prompt_tokens")] public int BreakEvenPromptTokens { get; set; }
    [JsonPropertyName("wire_bandwidth_mb_per_sec")] public double WireBandwidthMBps { get; set; }
    [JsonPropertyName("layer_pipelined")] public bool LayerPipelined { get; set; }
    [JsonPropertyName("remote_fits_model_in_memory")] public bool RemoteFitsModelInMemory { get; set; }
    [JsonPropertyName("total_routed_requests")] public long TotalRoutedRequests { get; set; }
    [JsonPropertyName("disaggregated_requests")] public long DisaggregatedRequests { get; set; }
    [JsonPropertyName("local_prefill_requests")] public long LocalPrefillRequests { get; set; }
    [JsonPropertyName("total_kv_layers_transferred")] public long TotalKvLayersTransferred { get; set; }
    [JsonPropertyName("total_kv_bytes_transferred")] public long TotalKvBytesTransferred { get; set; }
    [JsonPropertyName("last_transfer_mib_per_sec")] public double LastTransferMiBPerSec { get; set; }
    [JsonPropertyName("last_transfer_wall_ms")] public double LastTransferWallMs { get; set; }
    [JsonPropertyName("failed_transfers")] public long FailedTransfers { get; set; }
}

/// <summary>
/// Per-request TQ3 disaggregation routing explanation surfaced on <c>POST /api/router/explain</c>.
/// </summary>
public sealed class Tq3DisaggregationExplainDto
{
    [JsonPropertyName("disaggregate_to_remote_peer")] public bool DisaggregateToRemotePeer { get; set; }
    [JsonPropertyName("break_even_prompt_tokens")] public int BreakEvenPromptTokens { get; set; }
    [JsonPropertyName("estimated_local_prefill_ms")] public double EstimatedLocalPrefillMs { get; set; }
    [JsonPropertyName("estimated_disagg_prefill_ms")] public double EstimatedDisaggPrefillMs { get; set; }
    [JsonPropertyName("wire_ms_per_token")] public double WireMsPerToken { get; set; }
    [JsonPropertyName("prefill_peer_node_id")] public string? PrefillPeerNodeId { get; set; }
    [JsonPropertyName("decode_peer_node_id")] public string? DecodePeerNodeId { get; set; }
}

public sealed class RoutingCandidateDto
{
    [JsonPropertyName("id")]
    public string Id { get; set; } = string.Empty;

    [JsonPropertyName("upstream_model")]
    public string UpstreamModel { get; set; } = string.Empty;

    [JsonPropertyName("tier")]
    public int Tier { get; set; }

    [JsonPropertyName("healthy")]
    public bool Healthy { get; set; }

    [JsonPropertyName("circuit_open")]
    public bool CircuitOpen { get; set; }

    [JsonPropertyName("in_flight")]
    public int InFlight { get; set; }

    [JsonPropertyName("intelligence_rank")]
    public int IntelligenceRank { get; set; }

    [JsonPropertyName("estimated_decode_tok_per_sec")]
    public double EstimatedDecodeTokPerSec { get; set; }
}
