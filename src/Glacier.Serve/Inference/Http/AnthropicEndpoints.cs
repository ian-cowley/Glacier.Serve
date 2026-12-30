using System;
using System.Collections.Generic;
using System.IO;
using System.Net.Sockets;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Inference.Engine;
using Glacier.Inference.Grammar;
using Glacier.Serve.Core;
using Glacier.Serve.Inference.Batching;
using Glacier.Serve.Inference.Validation;
using Glacier.Serve.Server;

namespace Glacier.Serve.Inference.Http;

/// <summary>
/// Completed non-streaming result returned by an <see cref="IAnthropicCompletionBackend"/>.
/// </summary>
public sealed record AnthropicCompletionResult(
    string RequestId,
    string Model,
    string Text,
    int InputTokens,
    int OutputTokens,
    string FinishReason);

/// <summary>
/// Decoupled completion backend for <see cref="AnthropicEndpoints"/> enabling both
/// <see cref="ContinuousBatchEngine"/> execution and deterministic loopback testing.
/// </summary>
public interface IAnthropicCompletionBackend
{
    Task<AnthropicCompletionResult> CompleteAsync(InferenceRequest request, string defaultModelName, CancellationToken cancellationToken);
    IAsyncEnumerable<string> StreamAsync(InferenceRequest request, string defaultModelName, Action<string, string, int, int, string> onMetadata, CancellationToken cancellationToken);
    int EstimateTokens(InferenceRequest request);
}

internal sealed class ContinuousBatchAnthropicBackend(ContinuousBatchEngine engine) : IAnthropicCompletionBackend
{
    public async Task<AnthropicCompletionResult> CompleteAsync(
        InferenceRequest request,
        string defaultModelName,
        CancellationToken cancellationToken)
    {
        var (state, _) = await engine.EnqueueAsync(request, defaultModelName, cancellationToken).ConfigureAwait(false);
        string text = await state.Completion.Task.WaitAsync(cancellationToken).ConfigureAwait(false);
        string modelName = !string.IsNullOrEmpty(request.Model)
            ? request.Model
            : (!string.IsNullOrEmpty(state.LoraAdapterName) ? $"{defaultModelName}:{state.LoraAdapterName}" : defaultModelName);
        return new AnthropicCompletionResult(
            state.RequestId,
            modelName,
            text,
            state.PromptTokens.Length,
            state.GeneratedTokens.Count,
            state.FinishReason ?? "stop");
    }

    public async IAsyncEnumerable<string> StreamAsync(
        InferenceRequest request,
        string defaultModelName,
        Action<string, string, int, int, string> onMetadata,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var (state, tokenStream) = await engine.EnqueueAsync(request, defaultModelName, cancellationToken).ConfigureAwait(false);
        string modelName = !string.IsNullOrEmpty(request.Model)
            ? request.Model
            : (!string.IsNullOrEmpty(state.LoraAdapterName) ? $"{defaultModelName}:{state.LoraAdapterName}" : defaultModelName);

        onMetadata(state.RequestId, modelName, state.PromptTokens.Length, 0, "stop");
        await foreach (string token in tokenStream.WithCancellation(cancellationToken).ConfigureAwait(false))
        {
            yield return token;
        }
        onMetadata(state.RequestId, modelName, state.PromptTokens.Length, state.GeneratedTokens.Count, state.FinishReason ?? "stop");
    }

    public int EstimateTokens(InferenceRequest request) => AnthropicEndpoints.EstimateInputTokens(request);
}

/// <summary>
/// Native AOT Anthropic Messages API endpoints (<c>POST /v1/messages</c> and <c>POST /v1/messages/count_tokens</c>)
/// with tool-use block conversion, strict tool-call validation telemetry, streaming SSE, and optional
/// <see cref="InferenceAdmissionController"/> VRAM/concurrency gating.
/// </summary>
public static class AnthropicEndpoints
{
    public static void MapAnthropicEndpoints(
        this GlacierServeApp app,
        ContinuousBatchEngine engine,
        string defaultModelName = "glacier-enterprise-7b",
        InferenceAdmissionController? admission = null)
    {
        ArgumentNullException.ThrowIfNull(engine);
        MapAnthropicEndpoints(app, new ContinuousBatchAnthropicBackend(engine), defaultModelName, admission);
    }

    public static void MapAnthropicEndpoints(
        this GlacierServeApp app,
        IAnthropicCompletionBackend backend,
        string defaultModelName = "glacier-enterprise-7b",
        InferenceAdmissionController? admission = null)
    {
        ArgumentNullException.ThrowIfNull(app);
        ArgumentNullException.ThrowIfNull(backend);

        // POST /v1/messages
        app.MapPost("/v1/messages", async ctx =>
        {
            if (!TryParseMessagesRequest(ctx.Request.Body, requireMaxTokens: true, out InferenceRequest? req, out JsonElement? declaredTools, out string? parseError))
            {
                await WriteAnthropicErrorAsync(ctx.Response, 400, "invalid_request_error", parseError ?? "Invalid JSON body.", ctx.RequestAborted).ConfigureAwait(false);
                return;
            }

            using var requestCts = CancellationTokenSource.CreateLinkedTokenSource(ctx.RequestAborted);
            InferenceAdmissionLease? lease = null;

            try
            {
                int estInputTokens = backend.EstimateTokens(req!);
                if (admission is not null)
                {
                    try
                    {
                        lease = await admission.AcquireAsync(estInputTokens, req!.EffectiveMaxTokens, requestCts.Token).ConfigureAwait(false);
                    }
                    catch (InferenceOverloadedException ex)
                    {
                        ctx.Response.Headers["Retry-After"] = Math.Max(1, ex.RetryAfterSeconds).ToString();
                        int httpStatus = ex.StatusCode == 503 ? 529 : ex.StatusCode;
                        await WriteAnthropicErrorAsync(ctx.Response, httpStatus, "overloaded_error", ex.Message, requestCts.Token).ConfigureAwait(false);
                        return;
                    }
                }

                if (req!.Stream)
                {
                    await HandleStreamingMessagesAsync(ctx, backend, req, defaultModelName, requestCts.Token).ConfigureAwait(false);
                }
                else
                {
                    AnthropicCompletionResult result = await backend.CompleteAsync(req, defaultModelName, requestCts.Token).ConfigureAwait(false);
                    List<OpenAiToolCall>? outToolCalls = null;
                    string? cleanText = result.Text;

                    if (declaredTools.HasValue)
                    {
                        var (textWithoutCalls, parsedCalls) = OpenAiToolCallHelper.ExtractToolCalls(result.Text);
                        if (parsedCalls.Count > 0)
                        {
                            cleanText = string.IsNullOrEmpty(textWithoutCalls) ? null : textWithoutCalls;
                            outToolCalls = new List<OpenAiToolCall>(parsedCalls.Count);
                            foreach (var pc in parsedCalls)
                            {
                                outToolCalls.Add(new OpenAiToolCall
                                {
                                    Id = pc.Id,
                                    Type = "function",
                                    Function = new OpenAiToolCallFunction { Name = pc.Name, Arguments = pc.ArgumentsJson }
                                });
                            }

                            ToolCallValidationReport validation = ToolCallContractValidator.ValidateToolCalls(outToolCalls, declaredTools);
                            ctx.Response.Headers["X-Glacier-Tool-Valid"] = validation.IsValid ? "true" : "false";
                            if (!validation.IsValid && req.ToolChoice.HasValue)
                            {
                                ctx.Response.Headers["X-Glacier-Grammar-Mismatch"] = "true";
                                ToolCallContractValidator.RecordGrammarValidationMismatch($"Anthropic tool_use ({result.RequestId})", validation.Errors);
                            }
                        }
                        else if (req.ToolChoice.HasValue &&
                                 req.ToolChoice.Value.ValueKind == JsonValueKind.Object &&
                                 req.ToolChoice.Value.TryGetProperty("type", out JsonElement tcType) &&
                                 (string.Equals(tcType.GetString(), "tool", StringComparison.OrdinalIgnoreCase) ||
                                  string.Equals(tcType.GetString(), "any", StringComparison.OrdinalIgnoreCase)))
                        {
                            ctx.Response.Headers["X-Glacier-Tool-Valid"] = "false";
                            ctx.Response.Headers["X-Glacier-Grammar-Mismatch"] = "true";
                            ToolCallContractValidator.RecordGrammarValidationMismatch(
                                $"Anthropic forced tool_choice ({result.RequestId})",
                                ["Forced tool_choice produced zero parsed tool_use blocks."]);
                        }
                    }

                    string stopReason = outToolCalls is { Count: > 0 }
                        ? "tool_use"
                        : MapStopReason(result.FinishReason);
                    string msgId = NormalizeMessageId(result.RequestId);

                    byte[] payload = SerializeMessageResponse(msgId, result.Model, cleanText, outToolCalls, stopReason, result.InputTokens, result.OutputTokens);
                    ctx.Response.StatusCode = 200;
                    ctx.Response.ContentType = "application/json; charset=utf-8";
                    await ctx.Response.WriteBytesAsync(payload, requestCts.Token).ConfigureAwait(false);
                }
            }
            catch (InferenceOverloadedException ex)
            {
                ctx.Response.Headers["Retry-After"] = Math.Max(1, ex.RetryAfterSeconds).ToString();
                int httpStatus = ex.StatusCode == 503 ? 529 : ex.StatusCode;
                await WriteAnthropicErrorAsync(ctx.Response, httpStatus, "overloaded_error", ex.Message, requestCts.Token).ConfigureAwait(false);
            }
            catch (ArgumentException ex)
            {
                await WriteAnthropicErrorAsync(ctx.Response, 400, "invalid_request_error", ex.Message, requestCts.Token).ConfigureAwait(false);
            }
            catch (KeyNotFoundException ex)
            {
                await WriteAnthropicErrorAsync(ctx.Response, 404, "not_found_error", ex.Message, requestCts.Token).ConfigureAwait(false);
            }
            catch (Exception ex) when (ex is OperationCanceledException or IOException or SocketException)
            {
                requestCts.Cancel();
            }
            finally
            {
                lease?.Dispose();
            }
        });

        // POST /v1/messages/count_tokens
        app.MapPost("/v1/messages/count_tokens", async ctx =>
        {
            if (!TryParseMessagesRequest(ctx.Request.Body, requireMaxTokens: false, out InferenceRequest? req, out _, out string? parseError))
            {
                await WriteAnthropicErrorAsync(ctx.Response, 400, "invalid_request_error", parseError ?? "Invalid JSON body.", ctx.RequestAborted).ConfigureAwait(false);
                return;
            }

            int inputTokens = backend.EstimateTokens(req!);
            using var ms = new MemoryStream();
            using (var w = new Utf8JsonWriter(ms))
            {
                w.WriteStartObject();
                w.WriteNumber("input_tokens", inputTokens);
                w.WriteEndObject();
            }
            ctx.Response.StatusCode = 200;
            ctx.Response.ContentType = "application/json; charset=utf-8";
            await ctx.Response.WriteBytesAsync(ms.ToArray(), ctx.RequestAborted).ConfigureAwait(false);
        });
    }

    internal static int EstimateInputTokens(InferenceRequest request)
    {
        int chars = 0;
        if (request.Messages is not null)
        {
            foreach (ChatMessage msg in request.Messages)
            {
                chars += msg.Content?.Length ?? 0;
                if (msg.ToolCalls is not null)
                {
                    foreach (OpenAiToolCall tc in msg.ToolCalls)
                    {
                        chars += (tc.Function?.Name?.Length ?? 0) + (tc.Function?.Arguments?.Length ?? 0);
                    }
                }
            }
        }
        if (request.Tools.HasValue)
        {
            chars += request.Tools.Value.GetRawText().Length;
        }
        return Math.Max(1, (int)Math.Ceiling(chars / 4.0));
    }

    private static async Task HandleStreamingMessagesAsync(
        HttpContext ctx,
        IAnthropicCompletionBackend backend,
        InferenceRequest req,
        string defaultModelName,
        CancellationToken ct)
    {
        ctx.Response.ContentType = "text/event-stream";
        ctx.Response.Headers["Cache-Control"] = "no-cache";
        ctx.Response.UseChunkedTransfer = true;
        await ctx.Response.EnsureHeadersSentAsync(null, ct).ConfigureAwait(false);

        string msgId = NormalizeMessageId(Guid.NewGuid().ToString("N"));
        string modelName = string.IsNullOrEmpty(req.Model) ? defaultModelName : req.Model;
        int inputTokens = backend.EstimateTokens(req);
        int outputTokens = 0;
        string finishReason = "stop";
        bool started = false;

        async Task EnsureStreamStartedAsync()
        {
            if (started) return;
            started = true;
            await WriteSseEventAsync(ctx.Response, "message_start", SerializeMessageStartEvent(msgId, modelName, inputTokens), ct).ConfigureAwait(false);
            await WriteSseEventAsync(ctx.Response, "content_block_start", "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}", ct).ConfigureAwait(false);
        }

        await foreach (string chunk in backend.StreamAsync(req, defaultModelName, (id, model, inTok, outTok, reason) =>
        {
            msgId = NormalizeMessageId(id);
            if (!string.IsNullOrEmpty(model)) modelName = model;
            if (inTok > 0) inputTokens = inTok;
            if (outTok > 0) outputTokens = outTok;
            if (!string.IsNullOrEmpty(reason)) finishReason = reason;
        }, ct).ConfigureAwait(false))
        {
            if (ctx.IsClientDisconnected) return;
            await EnsureStreamStartedAsync().ConfigureAwait(false);
            await WriteSseEventAsync(ctx.Response, "content_block_delta", SerializeTextDeltaEvent(chunk), ct).ConfigureAwait(false);
        }

        await EnsureStreamStartedAsync().ConfigureAwait(false);
        await WriteSseEventAsync(ctx.Response, "content_block_stop", "{\"type\":\"content_block_stop\",\"index\":0}", ct).ConfigureAwait(false);
        await WriteSseEventAsync(ctx.Response, "message_delta", SerializeMessageDeltaEvent(MapStopReason(finishReason), outputTokens), ct).ConfigureAwait(false);
        await WriteSseEventAsync(ctx.Response, "message_stop", "{\"type\":\"message_stop\"}", ct).ConfigureAwait(false);
        await ctx.Response.CompleteChunkedAsync(ct).ConfigureAwait(false);
    }

    private static async Task WriteSseEventAsync(HttpResponse response, string eventName, string jsonData, CancellationToken ct)
    {
        byte[] chunk = Encoding.UTF8.GetBytes($"event: {eventName}\ndata: {jsonData}\n\n");
        await response.WriteChunkAsync(chunk, ct).ConfigureAwait(false);
    }

    private static bool TryParseMessagesRequest(
        ReadOnlyMemory<byte> body,
        bool requireMaxTokens,
        out InferenceRequest? request,
        out JsonElement? declaredToolsClone,
        out string? errorMessage)
    {
        request = null;
        declaredToolsClone = null;
        errorMessage = null;

        if (body.IsEmpty)
        {
            errorMessage = "Request body cannot be empty.";
            return false;
        }

        JsonDocument doc;
        try
        {
            doc = JsonDocument.Parse(body);
        }
        catch (JsonException ex)
        {
            errorMessage = $"Invalid JSON request body: {ex.Message}";
            return false;
        }

        using (doc)
        {
            JsonElement root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object)
            {
                errorMessage = "Request body must be a JSON object.";
                return false;
            }

            int maxTokens = 256;
            if (root.TryGetProperty("max_tokens", out JsonElement mtEl))
            {
                if (mtEl.ValueKind != JsonValueKind.Number || !mtEl.TryGetInt32(out maxTokens) || maxTokens <= 0)
                {
                    errorMessage = "'max_tokens' must be a positive integer.";
                    return false;
                }
            }
            else if (requireMaxTokens)
            {
                errorMessage = "Missing required integer field 'max_tokens'.";
                return false;
            }

            var req = new InferenceRequest
            {
                MaxTokens = maxTokens,
                Messages = new List<ChatMessage>(),
            };

            if (root.TryGetProperty("model", out JsonElement modelEl) && modelEl.ValueKind == JsonValueKind.String)
                req.Model = modelEl.GetString() ?? string.Empty;
            if (root.TryGetProperty("adapter_id", out JsonElement adapterIdEl) && adapterIdEl.ValueKind == JsonValueKind.String)
                req.AdapterId = adapterIdEl.GetString();
            if (root.TryGetProperty("repo_commit_sha", out JsonElement commitShaEl) && commitShaEl.ValueKind == JsonValueKind.String)
                req.RepoCommitSha = commitShaEl.GetString();
            if (root.TryGetProperty("lora", out JsonElement loraEl) && loraEl.ValueKind == JsonValueKind.String)
                req.Lora = loraEl.GetString();

            if (root.TryGetProperty("temperature", out JsonElement tempEl) && tempEl.TryGetSingle(out float temp))
                req.Temperature = temp;
            if (root.TryGetProperty("top_p", out JsonElement topPEl) && topPEl.TryGetSingle(out float topP))
                req.TopP = topP;
            if (root.TryGetProperty("top_k", out JsonElement topKEl) && topKEl.TryGetInt32(out int topK))
                req.TopK = topK;
            if (root.TryGetProperty("stream", out JsonElement streamEl) && streamEl.ValueKind is JsonValueKind.True or JsonValueKind.False)
                req.Stream = streamEl.GetBoolean();

            if (root.TryGetProperty("stop_sequences", out JsonElement stopEl) && stopEl.ValueKind == JsonValueKind.Array)
            {
                var stops = new List<string>();
                foreach (JsonElement s in stopEl.EnumerateArray())
                {
                    if (s.ValueKind == JsonValueKind.String && s.GetString() is { Length: > 0 } str)
                        stops.Add(str);
                }
                if (stops.Count > 0) req.Stop = stops.ToArray();
            }

            if (root.TryGetProperty("thinking", out JsonElement thinkEl) && thinkEl.ValueKind == JsonValueKind.Object)
            {
                string tType = thinkEl.TryGetProperty("type", out JsonElement ttEl) && ttEl.ValueKind == JsonValueKind.String
                    ? (ttEl.GetString() ?? string.Empty)
                    : string.Empty;
                if (string.Equals(tType, "enabled", StringComparison.OrdinalIgnoreCase))
                {
                    req.EnableThinking = true;
                    if (thinkEl.TryGetProperty("budget_tokens", out JsonElement btEl) && btEl.TryGetInt32(out int bt) && bt > 0)
                    {
                        req.MaxThinkingTokens = bt;
                    }
                }
                else if (string.Equals(tType, "disabled", StringComparison.OrdinalIgnoreCase))
                {
                    req.EnableThinking = false;
                }
            }

            // system: string or [{ type: "text", text: "..." }]
            if (root.TryGetProperty("system", out JsonElement sysEl))
            {
                string sysText = ExtractTextBlocks(sysEl);
                if (!string.IsNullOrEmpty(sysText))
                {
                    req.Messages.Add(new ChatMessage { Role = "system", Content = sysText });
                }
            }

            if (root.TryGetProperty("messages", out JsonElement msgsEl) && msgsEl.ValueKind == JsonValueKind.Array)
            {
                foreach (JsonElement m in msgsEl.EnumerateArray())
                {
                    if (m.ValueKind != JsonValueKind.Object) continue;
                    string role = m.TryGetProperty("role", out JsonElement rEl) && rEl.ValueKind == JsonValueKind.String
                        ? (rEl.GetString() ?? "user")
                        : "user";

                    if (!m.TryGetProperty("content", out JsonElement cEl))
                    {
                        req.Messages.Add(new ChatMessage { Role = role, Content = string.Empty });
                        continue;
                    }

                    if (cEl.ValueKind == JsonValueKind.String)
                    {
                        req.Messages.Add(new ChatMessage { Role = role, Content = cEl.GetString() ?? string.Empty });
                        continue;
                    }

                    if (cEl.ValueKind == JsonValueKind.Array)
                    {
                        var textSb = new StringBuilder();
                        List<OpenAiToolCall>? toolCalls = null;
                        var toolResults = new List<ChatMessage>();

                        foreach (JsonElement block in cEl.EnumerateArray())
                        {
                            if (block.ValueKind != JsonValueKind.Object) continue;
                            string bType = block.TryGetProperty("type", out JsonElement btEl) && btEl.ValueKind == JsonValueKind.String
                                ? (btEl.GetString() ?? string.Empty)
                                : string.Empty;

                            if (string.Equals(bType, "text", StringComparison.Ordinal) &&
                                block.TryGetProperty("text", out JsonElement tEl) && tEl.ValueKind == JsonValueKind.String)
                            {
                                if (textSb.Length > 0) textSb.Append('\n');
                                textSb.Append(tEl.GetString());
                            }
                            else if (string.Equals(bType, "tool_use", StringComparison.Ordinal))
                            {
                                toolCalls ??= [];
                                string id = block.TryGetProperty("id", out JsonElement idEl) ? (idEl.GetString() ?? string.Empty) : string.Empty;
                                string name = block.TryGetProperty("name", out JsonElement nameEl) ? (nameEl.GetString() ?? string.Empty) : string.Empty;
                                string inputJson = block.TryGetProperty("input", out JsonElement inEl) ? inEl.GetRawText() : "{}";
                                toolCalls.Add(new OpenAiToolCall
                                {
                                    Id = id,
                                    Type = "function",
                                    Function = new OpenAiToolCallFunction { Name = name, Arguments = inputJson }
                                });
                            }
                            else if (string.Equals(bType, "tool_result", StringComparison.Ordinal))
                            {
                                string toolUseId = block.TryGetProperty("tool_use_id", out JsonElement tidEl) ? (tidEl.GetString() ?? string.Empty) : string.Empty;
                                string resContent = block.TryGetProperty("content", out JsonElement rcEl) ? ExtractTextBlocks(rcEl) : string.Empty;
                                toolResults.Add(new ChatMessage { Role = "tool", ToolCallId = toolUseId, Content = resContent });
                            }
                        }

                        if (textSb.Length > 0 || toolCalls is not null)
                        {
                            req.Messages.Add(new ChatMessage
                            {
                                Role = role,
                                Content = textSb.Length > 0 ? textSb.ToString() : null,
                                ToolCalls = toolCalls
                            });
                        }
                        req.Messages.AddRange(toolResults);
                    }
                }
            }

            // Convert Anthropic tools[] -> OpenAI tools[] JSON element so ContinuousBatchEngine & validator work uniformly
            if (root.TryGetProperty("tools", out JsonElement toolsEl) && toolsEl.ValueKind == JsonValueKind.Array)
            {
                declaredToolsClone = toolsEl.Clone();
                using var toolsMs = new MemoryStream();
                using (var tw = new Utf8JsonWriter(toolsMs))
                {
                    tw.WriteStartArray();
                    foreach (JsonElement t in toolsEl.EnumerateArray())
                    {
                        if (t.ValueKind != JsonValueKind.Object) continue;
                        string name = t.TryGetProperty("name", out JsonElement nEl) ? (nEl.GetString() ?? string.Empty) : string.Empty;
                        if (name.Length == 0) continue;
                        string desc = t.TryGetProperty("description", out JsonElement dEl) ? (dEl.GetString() ?? string.Empty) : string.Empty;

                        tw.WriteStartObject();
                        tw.WriteString("type", "function");
                        tw.WriteStartObject("function");
                        tw.WriteString("name", name);
                        if (desc.Length > 0) tw.WriteString("description", desc);
                        if (t.TryGetProperty("input_schema", out JsonElement schemaEl))
                        {
                            tw.WritePropertyName("parameters");
                            schemaEl.WriteTo(tw);
                        }
                        tw.WriteEndObject();
                        tw.WriteEndObject();
                    }
                    tw.WriteEndArray();
                }
                using JsonDocument convertedDoc = JsonDocument.Parse(toolsMs.ToArray());
                req.Tools = convertedDoc.RootElement.Clone();
            }

            if (root.TryGetProperty("tool_choice", out JsonElement tcEl))
            {
                req.ToolChoice = tcEl.Clone();
            }

            try
            {
                RequestGrammarResolver.ValidateRequestConstraints(req);
            }
            catch (GrammarCompilationException ex)
            {
                errorMessage = ex.Message;
                return false;
            }

            request = req;
            return true;
        }
    }

    private static string ExtractTextBlocks(JsonElement elem)
    {
        if (elem.ValueKind == JsonValueKind.String)
            return elem.GetString() ?? string.Empty;

        if (elem.ValueKind == JsonValueKind.Array)
        {
            var sb = new StringBuilder();
            foreach (JsonElement item in elem.EnumerateArray())
            {
                if (item.ValueKind == JsonValueKind.Object &&
                    item.TryGetProperty("type", out JsonElement tEl) &&
                    string.Equals(tEl.GetString(), "text", StringComparison.Ordinal) &&
                    item.TryGetProperty("text", out JsonElement textEl) &&
                    textEl.ValueKind == JsonValueKind.String)
                {
                    if (sb.Length > 0) sb.Append('\n');
                    sb.Append(textEl.GetString());
                }
                else if (item.ValueKind == JsonValueKind.String)
                {
                    if (sb.Length > 0) sb.Append('\n');
                    sb.Append(item.GetString());
                }
            }
            return sb.ToString();
        }

        return string.Empty;
    }

    private static byte[] SerializeMessageResponse(
        string msgId,
        string model,
        string? text,
        List<OpenAiToolCall>? toolCalls,
        string stopReason,
        int inputTokens,
        int outputTokens)
    {
        using var ms = new MemoryStream();
        using (var w = new Utf8JsonWriter(ms))
        {
            w.WriteStartObject();
            w.WriteString("id", msgId);
            w.WriteString("type", "message");
            w.WriteString("role", "assistant");
            w.WriteString("model", model);

            w.WriteStartArray("content");
            if (!string.IsNullOrEmpty(text))
            {
                w.WriteStartObject();
                w.WriteString("type", "text");
                w.WriteString("text", text);
                w.WriteEndObject();
            }

            if (toolCalls is not null)
            {
                foreach (OpenAiToolCall tc in toolCalls)
                {
                    w.WriteStartObject();
                    w.WriteString("type", "tool_use");
                    w.WriteString("id", string.IsNullOrEmpty(tc.Id) ? $"toolu_{Guid.NewGuid():N}" : tc.Id);
                    w.WriteString("name", tc.Function.Name);
                    w.WritePropertyName("input");
                    try
                    {
                        using JsonDocument argDoc = JsonDocument.Parse(string.IsNullOrWhiteSpace(tc.Function.Arguments) ? "{}" : tc.Function.Arguments);
                        argDoc.RootElement.WriteTo(w);
                    }
                    catch (JsonException)
                    {
                        w.WriteStartObject();
                        w.WriteString("_raw", tc.Function.Arguments);
                        w.WriteEndObject();
                    }
                    w.WriteEndObject();
                }
            }
            w.WriteEndArray();

            w.WriteString("stop_reason", stopReason);
            w.WriteNull("stop_sequence");

            w.WriteStartObject("usage");
            w.WriteNumber("input_tokens", inputTokens);
            w.WriteNumber("output_tokens", outputTokens);
            w.WriteEndObject();

            w.WriteEndObject();
        }
        return ms.ToArray();
    }

    private static string SerializeMessageStartEvent(string msgId, string model, int inputTokens)
    {
        using var ms = new MemoryStream();
        using (var w = new Utf8JsonWriter(ms))
        {
            w.WriteStartObject();
            w.WriteString("type", "message_start");
            w.WriteStartObject("message");
            w.WriteString("id", msgId);
            w.WriteString("type", "message");
            w.WriteString("role", "assistant");
            w.WriteString("model", model);
            w.WriteStartArray("content");
            w.WriteEndArray();
            w.WriteNull("stop_reason");
            w.WriteNull("stop_sequence");
            w.WriteStartObject("usage");
            w.WriteNumber("input_tokens", inputTokens);
            w.WriteNumber("output_tokens", 0);
            w.WriteEndObject();
            w.WriteEndObject();
            w.WriteEndObject();
        }
        return Encoding.UTF8.GetString(ms.ToArray());
    }

    private static string SerializeTextDeltaEvent(string text)
    {
        using var ms = new MemoryStream();
        using (var w = new Utf8JsonWriter(ms))
        {
            w.WriteStartObject();
            w.WriteString("type", "content_block_delta");
            w.WriteNumber("index", 0);
            w.WriteStartObject("delta");
            w.WriteString("type", "text_delta");
            w.WriteString("text", text);
            w.WriteEndObject();
            w.WriteEndObject();
        }
        return Encoding.UTF8.GetString(ms.ToArray());
    }

    private static string SerializeMessageDeltaEvent(string stopReason, int outputTokens)
    {
        using var ms = new MemoryStream();
        using (var w = new Utf8JsonWriter(ms))
        {
            w.WriteStartObject();
            w.WriteString("type", "message_delta");
            w.WriteStartObject("delta");
            w.WriteString("stop_reason", stopReason);
            w.WriteNull("stop_sequence");
            w.WriteEndObject();
            w.WriteStartObject("usage");
            w.WriteNumber("output_tokens", outputTokens);
            w.WriteEndObject();
            w.WriteEndObject();
        }
        return Encoding.UTF8.GetString(ms.ToArray());
    }

    private static async Task WriteAnthropicErrorAsync(HttpResponse response, int statusCode, string errorType, string message, CancellationToken ct)
    {
        using var ms = new MemoryStream();
        using (var w = new Utf8JsonWriter(ms))
        {
            w.WriteStartObject();
            w.WriteString("type", "error");
            w.WriteStartObject("error");
            w.WriteString("type", errorType);
            w.WriteString("message", message);
            w.WriteEndObject();
            w.WriteEndObject();
        }
        response.StatusCode = statusCode;
        response.ContentType = "application/json; charset=utf-8";
        await response.WriteBytesAsync(ms.ToArray(), ct).ConfigureAwait(false);
    }

    private static string NormalizeMessageId(string rawId)
    {
        if (string.IsNullOrWhiteSpace(rawId)) return $"msg_{Guid.NewGuid():N}";
        return rawId.StartsWith("msg_", StringComparison.Ordinal) ? rawId : $"msg_{rawId}";
    }

    private static string MapStopReason(string? finishReason) => finishReason switch
    {
        "length" => "max_tokens",
        "tool_calls" => "tool_use",
        "stop_sequence" => "stop_sequence",
        _ => "end_turn",
    };
}
