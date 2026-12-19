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
