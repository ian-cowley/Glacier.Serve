namespace Glacier.Serve.Inference.Routing;

using System;
using System.Buffers;
using System.Text;
using System.Text.Json;

/// <summary>
/// Extracted request characteristics used by <see cref="ClusterModelRouter"/> to match
/// capability- and task-based routing rules without reflection.
/// </summary>
public sealed record RoutingRequestFeatures(
    string RequestedModel,
    bool Stream,
    bool HasTools,
    bool HasVision,
    bool HasAudio,
    bool IsEmbeddings,
    int EstimatedContextTokens,
    string TaskKind);

/// <summary>
/// Pure <c>System.Text.Json</c> feature extraction and lossless OpenAI request body rewriting.
/// </summary>
public static class RequestFeatureExtractor
{
    public static RoutingRequestFeatures AnalyzeChatRequest(
        ReadOnlyMemory<byte> body,
        string? taskHeaderOverride,
        bool enableTaskClassification,
        string defaultModelAlias = "auto")
    {
        if (body.IsEmpty)
        {
            return new RoutingRequestFeatures(
                defaultModelAlias,
                Stream: false,
                HasTools: false,
                HasVision: false,
                HasAudio: false,
                IsEmbeddings: false,
                EstimatedContextTokens: 0,
                TaskKind: NormalizeTaskKind(taskHeaderOverride) ?? "general");
        }

        using var doc = JsonDocument.Parse(body);
        var root = doc.RootElement;
        if (root.ValueKind != JsonValueKind.Object)
        {
            throw new JsonException("Chat completion payload must be a JSON object.");
        }

        string requestedModel = root.TryGetProperty("model", out var modelEl) && modelEl.ValueKind == JsonValueKind.String
            ? (modelEl.GetString() ?? defaultModelAlias)
            : defaultModelAlias;
        if (string.IsNullOrWhiteSpace(requestedModel))
        {
            requestedModel = defaultModelAlias;
        }

        bool stream = root.TryGetProperty("stream", out var streamEl) && streamEl.ValueKind == JsonValueKind.True;
        bool hasTools = (root.TryGetProperty("tools", out var toolsEl) && toolsEl.ValueKind == JsonValueKind.Array && toolsEl.GetArrayLength() > 0)
            || (root.TryGetProperty("functions", out var funcsEl) && funcsEl.ValueKind == JsonValueKind.Array && funcsEl.GetArrayLength() > 0);

        bool hasVision = false;
        bool hasAudio = false;
        int totalChars = 0;
        var lastUserText = new StringBuilder();

        if (root.TryGetProperty("messages", out var msgsEl) && msgsEl.ValueKind == JsonValueKind.Array)
        {
            foreach (var msg in msgsEl.EnumerateArray())
            {
                if (msg.ValueKind != JsonValueKind.Object) continue;
                bool isUser = msg.TryGetProperty("role", out var roleEl)
                    && roleEl.ValueKind == JsonValueKind.String
                    && string.Equals(roleEl.GetString(), "user", StringComparison.OrdinalIgnoreCase);

                if (isUser)
                {
                    lastUserText.Clear();
                }

                if (!msg.TryGetProperty("content", out var contentEl)) continue;

                if (contentEl.ValueKind == JsonValueKind.String)
                {
                    string s = contentEl.GetString() ?? string.Empty;
                    totalChars += s.Length;
                    if (isUser) lastUserText.Append(s);
                }
                else if (contentEl.ValueKind == JsonValueKind.Array)
                {
                    foreach (var part in contentEl.EnumerateArray())
                    {
                        if (part.ValueKind != JsonValueKind.Object) continue;
                        string? partType = part.TryGetProperty("type", out var typeEl) && typeEl.ValueKind == JsonValueKind.String
                            ? typeEl.GetString()
                            : null;

                        if (string.Equals(partType, "image_url", StringComparison.OrdinalIgnoreCase) ||
                            string.Equals(partType, "input_image", StringComparison.OrdinalIgnoreCase) ||
                            string.Equals(partType, "image", StringComparison.OrdinalIgnoreCase))
                        {
                            hasVision = true;
                        }
                        else if (string.Equals(partType, "input_audio", StringComparison.OrdinalIgnoreCase) ||
                                 string.Equals(partType, "audio", StringComparison.OrdinalIgnoreCase))
                        {
                            hasAudio = true;
                        }
                        else if (part.TryGetProperty("text", out var textEl) && textEl.ValueKind == JsonValueKind.String)
                        {
                            string s = textEl.GetString() ?? string.Empty;
                            totalChars += s.Length;
                            if (isUser) lastUserText.Append(' ').Append(s);
                        }
                    }
                }
            }
        }

        int maxTokensHint = 0;
        if (root.TryGetProperty("max_tokens", out var mtEl) && mtEl.ValueKind == JsonValueKind.Number && mtEl.TryGetInt32(out int mt) && mt > 0)
        {
            maxTokensHint = mt;
        }
        else if (root.TryGetProperty("max_completion_tokens", out var mctEl) && mctEl.ValueKind == JsonValueKind.Number && mctEl.TryGetInt32(out int mct) && mct > 0)
        {
            maxTokensHint = mct;
        }

        // Conservative ~3.6 chars/token estimate plus small tool schema allowance.
        int estPromptTokens = Math.Max(1, (int)Math.Ceiling(totalChars / 3.6)) + (hasTools ? 256 : 0) + (hasVision ? 512 : 0);
        int estContext = estPromptTokens + (maxTokensHint > 0 ? Math.Min(maxTokensHint, 4096) : 512);

        string? overrideKind = NormalizeTaskKind(taskHeaderOverride);
        string taskKind = overrideKind ?? (enableTaskClassification
            ? ClassifyTaskKind(lastUserText.ToString(), hasVision, hasAudio, hasTools, estPromptTokens)
            : "general");

        return new RoutingRequestFeatures(
            requestedModel,
            stream,
            hasTools,
            hasVision,
            hasAudio,
            IsEmbeddings: false,
            EstimatedContextTokens: estContext,
            TaskKind: taskKind);
    }

    public static RoutingRequestFeatures AnalyzeEmbeddingsRequest(ReadOnlyMemory<byte> body, string defaultModelAlias = "auto")
    {
        if (body.IsEmpty)
        {
            return new RoutingRequestFeatures(defaultModelAlias, false, false, false, false, IsEmbeddings: true, 128, "embeddings");
        }

        using var doc = JsonDocument.Parse(body);
        var root = doc.RootElement;
        string requestedModel = root.TryGetProperty("model", out var modelEl) && modelEl.ValueKind == JsonValueKind.String
            ? (modelEl.GetString() ?? defaultModelAlias)
            : defaultModelAlias;
        if (string.IsNullOrWhiteSpace(requestedModel))
        {
            requestedModel = defaultModelAlias;
        }

        int totalChars = 0;
        if (root.TryGetProperty("input", out var inputEl))
        {
            if (inputEl.ValueKind == JsonValueKind.String)
            {
                totalChars += (inputEl.GetString() ?? string.Empty).Length;
            }
            else if (inputEl.ValueKind == JsonValueKind.Array)
            {
                foreach (var item in inputEl.EnumerateArray())
                {
                    if (item.ValueKind == JsonValueKind.String)
                    {
                        totalChars += (item.GetString() ?? string.Empty).Length;
                    }
                }
            }
        }

        int estTokens = Math.Max(1, (int)Math.Ceiling(totalChars / 3.6));
        return new RoutingRequestFeatures(requestedModel, false, false, false, false, IsEmbeddings: true, estTokens, "embeddings");
    }

    /// <summary>
    /// Rewrites only the <c>model</c> field (and optionally fills unset <c>temperature</c>,
    /// <c>max_tokens</c>, and <c>chat_template_kwargs.enable_thinking</c>) while preserving all
    /// other OpenAI fields verbatim.
    /// </summary>
    public static byte[] RewriteUpstreamRequestBody(ReadOnlyMemory<byte> originalBody, ModelNodeConfig node, bool isEmbeddings = false)
    {
        using var doc = JsonDocument.Parse(originalBody);
        var root = doc.RootElement;
        var buffer = new ArrayBufferWriter<byte>(Math.Max(256, originalBody.Length + 128));
        using (var writer = new Utf8JsonWriter(buffer))
        {
            writer.WriteStartObject();
            bool hasModel = false;
            bool hasTemperature = false;
            bool hasMaxTokens = false;
            bool hasChatTemplateKwargs = false;

            foreach (var prop in root.EnumerateObject())
            {
                if (string.Equals(prop.Name, "model", StringComparison.Ordinal))
                {
                    writer.WriteString("model", node.UpstreamModel);
                    hasModel = true;
                }
                else
                {
                    if (string.Equals(prop.Name, "temperature", StringComparison.Ordinal)) hasTemperature = true;
                    if (string.Equals(prop.Name, "max_tokens", StringComparison.Ordinal) ||
                        string.Equals(prop.Name, "max_completion_tokens", StringComparison.Ordinal))
                    {
                        hasMaxTokens = true;
                    }
                    if (string.Equals(prop.Name, "chat_template_kwargs", StringComparison.Ordinal)) hasChatTemplateKwargs = true;

                    prop.WriteTo(writer);
                }
            }

            if (!hasModel)
            {
                writer.WriteString("model", node.UpstreamModel);
            }

            if (!isEmbeddings)
            {
                if (!hasTemperature && node.DefaultTemperature.HasValue)
                {
                    writer.WriteNumber("temperature", node.DefaultTemperature.Value);
                }

                if (!hasMaxTokens && node.DefaultMaxTokens.HasValue && node.DefaultMaxTokens.Value > 0)
                {
                    writer.WriteNumber("max_tokens", node.DefaultMaxTokens.Value);
                }

                if (!hasChatTemplateKwargs && node.DisableThinking == true)
                {
                    writer.WritePropertyName("chat_template_kwargs");
                    writer.WriteStartObject();
                    writer.WriteBoolean("enable_thinking", false);
                    writer.WriteEndObject();
                }
            }

            writer.WriteEndObject();
        }

        return buffer.WrittenSpan.ToArray();
    }

    private static string? NormalizeTaskKind(string? raw)
    {
        if (string.IsNullOrWhiteSpace(raw)) return null;
        return raw.Trim().ToLowerInvariant();
    }

    private static string ClassifyTaskKind(string userText, bool hasVision, bool hasAudio, bool hasTools, int estPromptTokens)
    {
        if (hasVision) return "vision";
        if (hasAudio) return "audio";

        string lower = userText.ToLowerInvariant();

        if (ContainsAny(lower, ".net", "c#", "csharp", "dotnet", "span<", "valuetask", "async channel", "linq", "ef core", "wpf", "asp.net", "native aot"))
        {
            return "csharp";
        }

        if (ContainsAny(lower, "select ", "join ", "group by", "with recursive", "sqlite", "postgres", "sql server", "t-sql", "query"))
        {
            if (ContainsAny(lower, "sql", "select ", "with recursive", "sqlite", "postgres", "t-sql", "table"))
            {
                return "sql";
            }
        }

        if (ContainsAny(lower, "python", "pytest", "pandas", "numpy", "dataclass", "def ", "asyncio", "pydantic"))
        {
            return "python";
        }

        if (ContainsAny(lower, "prove ", "theorem", "eigenvalue", "integral", "derivative", "probability", "bayes", "matrix", "differential equation", "modular"))
        {
            return "math";
        }

        if (hasTools)
        {
            return "tool_call";
        }

        if (ContainsAny(lower, "refactor", "architecture", "debug", "stack trace", "concurrency", "deadlock", "race condition", "benchmark", "optimize", "implement ", "write a "))
        {
            return "coding";
        }

        if (estPromptTokens < 80 && userText.Length < 140 && !userText.Contains("```", StringComparison.Ordinal))
        {
            return "trivial";
        }

        return "general";
    }

    private static bool ContainsAny(string text, params string[] needles)
    {
        foreach (string needle in needles)
        {
            if (text.Contains(needle, StringComparison.Ordinal))
            {
                return true;
            }
        }
        return false;
    }
}
