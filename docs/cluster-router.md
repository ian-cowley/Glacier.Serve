# Configurable Capability-Based Multi-Node Router (`ClusterModelRouter`)

`Glacier.Serve` includes a Native AOT-compatible, JSON-configurable OpenAI gateway that routes `/v1/chat/completions` and `/v1/embeddings` across any mix of heterogeneous upstream servers (`litert-lm serve`, `llama-server`, `strix-serve`, vLLM, Ollama, or remote OpenAI-compatible APIs).

## Quick Start

```csharp
using Glacier.Serve.Inference.Http;
using Glacier.Serve.Inference.Routing;
using Glacier.Serve.Server;

var config = ClusterRouterConfig.LoadFromFile("cluster-router.json");
using var router = new ClusterModelRouter(config);
router.StartBackgroundHealthChecks();

using var app = GlacierServeApp.CreateBuilder().UsePort(5055).Build();
app.MapClusterRouter(router);
await app.StartAsync();
```

See [examples/cluster-router.example.json](examples/cluster-router.example.json) for a generic multi-tier starting template.

## Exposed Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Returns `200` when at least one enabled node is healthy (`503` otherwise) |
| `GET` | `/v1/models` | Advertises virtual model aliases from rules plus enabled node IDs |
| `POST` | `/v1/chat/completions` | Routes non-streaming or SSE streaming chat requests with automatic failover |
| `POST` | `/v1/embeddings` | Routes embedding requests to nodes declaring `"embeddings"` modality |
| `GET` | `/api/router/status` | Live per-node health, circuit breaker, in-flight count, and EWMA latency |
| `POST` | `/api/router/explain` | Dry-run routing decision showing extracted features and ranked candidates |

Every proxied response includes diagnostic headers:
- `X-Glacier-Node`: Selected node ID
- `X-Glacier-Model`: Rewritten upstream model name
- `X-Glacier-Rule`: Matched rule name (`direct`, rule name, or `default`)

Clients can optionally send `X-Glacier-Task` (e.g. `csharp`, `sql`, `trivial`, `math`, `vision`) to override automatic task classification.

## Capability-Based Routing & Secrets Hygiene

- **Hard capability filters** always apply: `vision`, `audio`, `embeddings`, `tools`, `streaming`, and estimated context size (`max_context_tokens`).
- **Rule filters** match virtual `match_model_aliases`, `match_task_kinds`, `min_intelligence` / `max_intelligence` (`1..100`), `min_decode_tok_per_sec`, `required_strengths`, `preferred_tiers`, `preferred_node_ids`, and `exclude_node_ids`.
- **Sorting strategies (`sort_by`):** `priority_asc`, `tier_asc`, `speed_desc`, `intelligence_desc`, or `least_loaded`.
- **Per-node concurrency caps:** `max_concurrent_requests` protects shared or thermal-limited machines (set `1` to avoid saturating a host running other workloads). When a node is full and another eligible candidate has a free slot, traffic spills over immediately.
- **Zero-secret config:** Never put literal API keys in JSON files. Use `api_key_env_var` to name an environment variable (validated by `ClusterRouterConfig.Validate()`).
