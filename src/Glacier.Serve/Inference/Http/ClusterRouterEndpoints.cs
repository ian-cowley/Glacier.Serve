namespace Glacier.Serve.Inference.Http;

using System;
using System.Collections.Generic;
using System.Text.Json;
using System.Threading.Tasks;
using Glacier.Serve.Core;
using Glacier.Serve.Inference.Routing;
using Glacier.Serve.Serialization;
using Glacier.Serve.Server;

public sealed record ClusterRouterEndpointOptions(
    bool MapOpenAiRoutes = true,
    bool MapHealthRoute = true,
    bool MapEmbeddingsRoute = true,
    string StatusPath = "/api/router/status",
    string ExplainPath = "/api/router/explain");

/// <summary>
/// HTTP endpoints exposing <see cref="ClusterModelRouter"/> as a single OpenAI-compatible
/// multi-node gateway (<c>/v1/models</c>, <c>/v1/chat/completions</c>, <c>/v1/embeddings</c>,
/// <c>/api/router/status</c>, and <c>/api/router/explain</c>).
/// </summary>
public static class ClusterRouterEndpoints
{
    public static void MapClusterRouter(
        this GlacierServeApp app,
        ClusterModelRouter router,
        ClusterRouterEndpointOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(app);
        ArgumentNullException.ThrowIfNull(router);

        options ??= new ClusterRouterEndpointOptions();
        string statusPath = string.IsNullOrWhiteSpace(options.StatusPath) ? "/api/router/status" : options.StatusPath;
        string explainPath = string.IsNullOrWhiteSpace(options.ExplainPath) ? "/api/router/explain" : options.ExplainPath;

        app.MapGet(statusPath, async ctx =>
        {
            await ctx.Response.WriteJsonAsync(
                router.GetStatus(),
                ServeJsonContext.Default.ClusterRouterStatusResponse,
                ctx.RequestAborted).ConfigureAwait(false);
        });

        app.MapPost(explainPath, async ctx =>
        {
            RoutingRequestFeatures features;
            try
            {
                string? taskOverride = ctx.Request.Header("X-Glacier-Task");
                features = RequestFeatureExtractor.AnalyzeChatRequest(
                    ctx.Request.Body,
                    taskOverride,
                    router.Config.EnableTaskClassification,
                    router.Config.DefaultModelAlias);
            }
            catch (JsonException ex)
            {
                await WriteBadRequestAsync(ctx.Response, $"Invalid JSON request body: {ex.Message}", ctx.RequestAborted).ConfigureAwait(false);
                return;
            }

            await ctx.Response.WriteJsonAsync(
                router.Explain(features),
                ServeJsonContext.Default.RoutingExplainResponse,
                ctx.RequestAborted).ConfigureAwait(false);
        });

        if (options.MapHealthRoute)
        {
            app.MapGet("/health", async ctx =>
            {
                var status = router.GetStatus();
                ctx.Response.StatusCode = status.HealthyNodes > 0 ? 200 : 503;
                ctx.Response.ContentType = "application/json; charset=utf-8";
                string state = status.HealthyNodes > 0 ? "ok" : "degraded";
                await ctx.Response.WriteUtf8Async(
                    $"{{\"status\":\"{state}\",\"healthy_nodes\":{status.HealthyNodes},\"total_nodes\":{status.TotalNodes}}}",
                    ctx.RequestAborted).ConfigureAwait(false);
            });
        }

        if (options.MapOpenAiRoutes)
        {
            app.MapGet("/v1/models", async ctx =>
            {
                long now = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
                var ids = router.GetAdvertisedModelIds();
                var cards = new List<ModelCard>(ids.Count);
                foreach (string id in ids)
                {
                    cards.Add(new ModelCard
                    {
                        Id = id,
                        Object = "model",
                        Created = now,
                        OwnedBy = "glacier-router"
                    });
                }

                await ctx.Response.WriteJsonAsync(
                    new ModelListResponse { Object = "list", Data = cards },
                    ServeJsonContext.Default.ModelListResponse,
                    ctx.RequestAborted).ConfigureAwait(false);
            });

            app.MapPost("/v1/chat/completions", async ctx =>
            {
                RoutingRequestFeatures features;
                try
                {
                    string? taskOverride = ctx.Request.Header("X-Glacier-Task");
                    features = RequestFeatureExtractor.AnalyzeChatRequest(
                        ctx.Request.Body,
                        taskOverride,
                        router.Config.EnableTaskClassification,
                        router.Config.DefaultModelAlias);
                }
                catch (JsonException ex)
                {
                    await WriteBadRequestAsync(ctx.Response, $"Invalid JSON request body: {ex.Message}", ctx.RequestAborted).ConfigureAwait(false);
                    return;
                }

                await router.ForwardAsync(ctx, features, ctx.Request.Body, "/v1/chat/completions").ConfigureAwait(false);
            });
        }

        if (options.MapEmbeddingsRoute)
        {
            app.MapPost("/v1/embeddings", async ctx =>
            {
                RoutingRequestFeatures features;
                try
                {
                    features = RequestFeatureExtractor.AnalyzeEmbeddingsRequest(
                        ctx.Request.Body,
                        router.Config.DefaultModelAlias);
                }
                catch (JsonException ex)
                {
                    await WriteBadRequestAsync(ctx.Response, $"Invalid JSON request body: {ex.Message}", ctx.RequestAborted).ConfigureAwait(false);
                    return;
                }

                await router.ForwardAsync(ctx, features, ctx.Request.Body, "/v1/embeddings").ConfigureAwait(false);
            });
        }
    }

    private static ValueTask WriteBadRequestAsync(HttpResponse response, string message, System.Threading.CancellationToken ct)
    {
        response.StatusCode = 400;
        var err = new ApiErrorResponse
        {
            Error = new ApiErrorDetail
            {
                Type = "invalid_request_error",
                Message = message
            }
        };
        return response.WriteJsonAsync(err, ServeJsonContext.Default.ApiErrorResponse, ct);
    }
}
