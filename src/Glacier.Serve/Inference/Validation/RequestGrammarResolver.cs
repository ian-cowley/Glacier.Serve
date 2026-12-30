using System;
using System.IO;
using System.Text;
using System.Text.Json;
using Glacier.Inference.Grammar;
using Glacier.Inference.Tokenizer;
using Glacier.Serve.Inference.Batching;

namespace Glacier.Serve.Inference.Validation;

/// <summary>
/// Translates OpenAI (<c>response_format</c>, strict <c>tools</c>, <c>tool_choice</c>),
/// Anthropic (<c>tools</c>, forced <c>tool_choice</c>), and FlashCUA RIL CFG requests
/// into compiled <see cref="IGrammarConstraint"/> instances via <see cref="GrammarCache"/>.
/// Explicitly rejects unsupported JSON Schema keywords and excessive nesting depth (&gt; 16)
/// with <see cref="GrammarCompilationException"/> (HTTP 400 <c>invalid_request_error</c>).
/// </summary>
public static class RequestGrammarResolver
{
    public const int DefaultMaxRecursionDepth = 16;
    public const int DefaultCompileTimeoutMs = 250;

    /// <summary>
    /// Validates request schema / tool constraints eagerly (without needing a tokenizer) so endpoints
    /// reject unsupported schema keywords or depth &gt; 16 with HTTP 400 <c>invalid_request_error</c>.
    /// </summary>
    public static void ValidateRequestConstraints(InferenceRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);

        if (request.ResponseFormat.HasValue && request.ResponseFormat.Value.ValueKind == JsonValueKind.Object)
        {
            JsonElement rf = request.ResponseFormat.Value;
            string rfType = GetStringProperty(rf, "type") ?? "text";

            if (string.Equals(rfType, "json_schema", StringComparison.OrdinalIgnoreCase))
            {
                if (!rf.TryGetProperty("json_schema", out JsonElement jsEl) || jsEl.ValueKind != JsonValueKind.Object)
                {
                    throw new GrammarCompilationException(
                        GrammarCompileErrorCode.InvalidArgument,
                        "response_format 'json_schema' requires a 'json_schema' object.");
                }

                if (jsEl.TryGetProperty("schema", out JsonElement schemaEl))
                {
                    GrammarCompiler.ValidateJsonSchemaSupport(schemaEl, DefaultMaxRecursionDepth);
                }
            }
            else if (string.Equals(rfType, "regex", StringComparison.OrdinalIgnoreCase))
            {
                string? pat = GetStringProperty(rf, "regex") ?? GetStringProperty(rf, "pattern");
                if (string.IsNullOrEmpty(pat))
                {
                    throw new GrammarCompilationException(
                        GrammarCompileErrorCode.InvalidArgument,
                        "response_format 'regex' requires a non-empty 'regex' pattern.");
                }
            }
            else if (string.Equals(rfType, "grammar", StringComparison.OrdinalIgnoreCase) ||
                     string.Equals(rfType, "cfg", StringComparison.OrdinalIgnoreCase))
            {
                string? cfg = GetStringProperty(rf, "grammar") ?? GetStringProperty(rf, "cfg");
                if (string.IsNullOrWhiteSpace(cfg))
                {
                    throw new GrammarCompilationException(
                        GrammarCompileErrorCode.InvalidArgument,
                        "response_format 'grammar' requires a non-empty 'grammar' CFG string.");
                }
            }
        }

        if (request.Tools.HasValue && request.Tools.Value.ValueKind == JsonValueKind.Array)
        {
            bool forcedChoice = IsForcedToolChoice(request.ToolChoice, out string? forcedName);
            bool foundForced = string.IsNullOrEmpty(forcedName);

            foreach (JsonElement item in request.Tools.Value.EnumerateArray())
            {
                if (item.ValueKind != JsonValueKind.Object) continue;

                string name = string.Empty;
                bool strict = false;
                JsonElement? schema = null;

                if (item.TryGetProperty("function", out JsonElement fnEl) && fnEl.ValueKind == JsonValueKind.Object)
                {
                    name = GetStringProperty(fnEl, "name") ?? string.Empty;
                    strict = fnEl.TryGetProperty("strict", out JsonElement sEl) && sEl.ValueKind == JsonValueKind.True;
                    if (fnEl.TryGetProperty("parameters", out JsonElement pEl)) schema = pEl;
                }
                else
                {
                    name = GetStringProperty(item, "name") ?? string.Empty;
                    strict = item.TryGetProperty("strict", out JsonElement sEl) && sEl.ValueKind == JsonValueKind.True;
                    if (item.TryGetProperty("input_schema", out JsonElement isEl)) schema = isEl;
                }

                if (!string.IsNullOrEmpty(forcedName) && string.Equals(name, forcedName, StringComparison.Ordinal))
                    foundForced = true;

                if ((strict || forcedChoice) && schema.HasValue)
                {
                    GrammarCompiler.ValidateJsonSchemaSupport(schema.Value, DefaultMaxRecursionDepth);
                }
            }

            if (!foundForced)
            {
                throw new GrammarCompilationException(
                    GrammarCompileErrorCode.InvalidArgument,
                    $"Forced tool_choice '{forcedName}' does not match any declared tool.");
            }
        }
    }

    /// <summary>
    /// Compiles an <see cref="IGrammarConstraint"/> for <paramref name="request"/> when structured output,
    /// strict tool calling, forced <c>tool_choice</c>, regex, or FlashCUA RIL CFG is requested.
    /// Returns <c>null</c> for unconstrained free-form text generation.
    /// </summary>
    public static IGrammarConstraint? TryCompileForRequest(
        InferenceRequest request,
        BpeTokenizer tokenizer,
        bool promptStartsInThink,
        bool isGemmaChannel,
        int thinkStartTokenId = -1,
        int thinkEndTokenId = -1,
        GrammarCache? cache = null)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(tokenizer);

        ValidateRequestConstraints(request);

        GrammarVocabulary vocab = GrammarVocabulary.FromTokenizer(tokenizer);
        return TryCompileForRequest(
            request,
            vocab,
            promptStartsInThink,
            isGemmaChannel,
            thinkStartTokenId,
            thinkEndTokenId,
            cache);
    }

    public static IGrammarConstraint? TryCompileForRequest(
        InferenceRequest request,
        GrammarVocabulary vocab,
        bool promptStartsInThink,
        bool isGemmaChannel,
        int thinkStartTokenId = -1,
        int thinkEndTokenId = -1,
        GrammarCache? cache = null)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(vocab);

        ValidateRequestConstraints(request);

        bool enableThinkGate = request.EffectiveEnableThinking != false &&
            (promptStartsInThink
             || isGemmaChannel
             || thinkStartTokenId >= 0
             || vocab.ThinkStartTokenId >= 0
             || request.EffectiveEnableThinking == true);

        // 1. Forced or strict tool_choice / tools
        if (request.Tools.HasValue && request.Tools.Value.ValueKind == JsonValueKind.Array && request.Tools.Value.GetArrayLength() > 0)
        {
            if (IsToolChoiceNone(request.ToolChoice))
            {
                // tool_choice: "none" -> skip tool grammar, fall through to response_format if any
            }
            else
            {
                bool forced = IsForcedToolChoice(request.ToolChoice, out _);
                bool hasStrictTool = HasAnyStrictTool(request.Tools.Value);

                if (forced || hasStrictTool)
                {
                    string contractJson = BuildToolContractJson(
                        request.Tools.Value,
                        request.ToolChoice,
                        envelope: forced ? "qwen_xml" : "qwen_xml_body");

                    var opts = new GrammarCompileOptions
                    {
                        Kind = GrammarKind.ToolCall,
                        Strict = hasStrictTool || forced,
                        MaxRecursionDepth = DefaultMaxRecursionDepth,
                        CompileTimeoutMs = DefaultCompileTimeoutMs,
                        EnableThinkDormancyGate = enableThinkGate,
                        PromptStartsInThink = promptStartsInThink,
                        IsGemmaChannel = isGemmaChannel,
                        ThinkStartTokenId = thinkStartTokenId,
                        ThinkEndTokenId = thinkEndTokenId,
                        // When tool_choice is "auto" (not forced) with strict tools, stay dormant until <tool_call> opens!
                        ArmAfterTag = forced ? null : "<tool_call>"
                    };

                    return GrammarCompiler.Compile(vocab, contractJson, opts, cache);
                }
            }
        }

        // 2. response_format (json_schema, json_object, regex, grammar/cfg, flashcua_ril)
        if (request.ResponseFormat.HasValue && request.ResponseFormat.Value.ValueKind == JsonValueKind.Object)
        {
            JsonElement rf = request.ResponseFormat.Value;
            string rfType = GetStringProperty(rf, "type") ?? "text";

            if (string.Equals(rfType, "text", StringComparison.OrdinalIgnoreCase))
                return null;

            var baseOpts = new GrammarCompileOptions
            {
                MaxRecursionDepth = DefaultMaxRecursionDepth,
                CompileTimeoutMs = DefaultCompileTimeoutMs,
                EnableThinkDormancyGate = enableThinkGate,
                PromptStartsInThink = promptStartsInThink,
                IsGemmaChannel = isGemmaChannel,
                ThinkStartTokenId = thinkStartTokenId,
                ThinkEndTokenId = thinkEndTokenId
            };

            if (string.Equals(rfType, "json_object", StringComparison.OrdinalIgnoreCase))
            {
                return GrammarCompiler.Compile(
                    vocab,
                    """{"type":"object"}""",
                    baseOpts with { Kind = GrammarKind.JsonSchema, Strict = false },
                    cache);
            }

            if (string.Equals(rfType, "json_schema", StringComparison.OrdinalIgnoreCase))
            {
                JsonElement jsEl = rf.GetProperty("json_schema");
                bool strict = jsEl.TryGetProperty("strict", out JsonElement sEl) && sEl.ValueKind == JsonValueKind.True;
                string schemaJson = jsEl.TryGetProperty("schema", out JsonElement scEl)
                    ? scEl.GetRawText()
                    : """{"type":"object"}""";

                return GrammarCompiler.Compile(
                    vocab,
                    schemaJson,
                    baseOpts with { Kind = GrammarKind.JsonSchema, Strict = strict },
                    cache);
            }

            if (string.Equals(rfType, "regex", StringComparison.OrdinalIgnoreCase))
            {
                string pat = GetStringProperty(rf, "regex") ?? GetStringProperty(rf, "pattern") ?? string.Empty;
                return GrammarCompiler.Compile(
                    vocab,
                    pat,
                    baseOpts with { Kind = GrammarKind.Regex },
                    cache);
            }

            if (string.Equals(rfType, "flashcua_ril", StringComparison.OrdinalIgnoreCase))
            {
                return GrammarCompiler.Compile(
                    vocab,
                    GrammarPresets.FlashCuaRilCfg,
                    baseOpts with { Kind = GrammarKind.Cfg },
                    cache);
            }

            if (string.Equals(rfType, "grammar", StringComparison.OrdinalIgnoreCase) ||
                string.Equals(rfType, "cfg", StringComparison.OrdinalIgnoreCase))
            {
                string cfg = GetStringProperty(rf, "grammar") ?? GetStringProperty(rf, "cfg") ?? string.Empty;
                return GrammarCompiler.Compile(
                    vocab,
                    cfg,
                    baseOpts with { Kind = GrammarKind.Cfg },
                    cache);
            }

            throw new GrammarCompilationException(
                GrammarCompileErrorCode.UnsupportedKeyword,
                $"Unsupported response_format type '{rfType}'.");
        }

        return null;
    }

    private static string BuildToolContractJson(JsonElement toolsEl, JsonElement? toolChoiceEl, string envelope)
    {
        using var ms = new MemoryStream();
        using (var w = new Utf8JsonWriter(ms))
        {
            w.WriteStartObject();
            w.WriteString("envelope", envelope);
            w.WritePropertyName("tools");
            toolsEl.WriteTo(w);
            if (toolChoiceEl.HasValue && toolChoiceEl.Value.ValueKind != JsonValueKind.Undefined && toolChoiceEl.Value.ValueKind != JsonValueKind.Null)
            {
                w.WritePropertyName("tool_choice");
                toolChoiceEl.Value.WriteTo(w);
            }
            w.WriteEndObject();
        }
        return Encoding.UTF8.GetString(ms.ToArray());
    }

    private static bool IsToolChoiceNone(JsonElement? tc)
    {
        if (!tc.HasValue) return false;
        if (tc.Value.ValueKind == JsonValueKind.String)
            return string.Equals(tc.Value.GetString(), "none", StringComparison.OrdinalIgnoreCase);
        if (tc.Value.ValueKind == JsonValueKind.Object)
            return string.Equals(GetStringProperty(tc.Value, "type"), "none", StringComparison.OrdinalIgnoreCase);
        return false;
    }

    private static bool IsForcedToolChoice(JsonElement? tc, out string? forcedToolName)
    {
        forcedToolName = null;
        if (!tc.HasValue) return false;

        if (tc.Value.ValueKind == JsonValueKind.String)
        {
            string s = tc.Value.GetString() ?? string.Empty;
            return string.Equals(s, "required", StringComparison.OrdinalIgnoreCase) ||
                   string.Equals(s, "any", StringComparison.OrdinalIgnoreCase);
        }

        if (tc.Value.ValueKind == JsonValueKind.Object)
        {
            string? type = GetStringProperty(tc.Value, "type");
            if (string.Equals(type, "any", StringComparison.OrdinalIgnoreCase) ||
                string.Equals(type, "required", StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }

            // OpenAI forced function: { "type": "function", "function": { "name": "..." } }
            if (tc.Value.TryGetProperty("function", out JsonElement fnEl) && fnEl.ValueKind == JsonValueKind.Object)
            {
                forcedToolName = GetStringProperty(fnEl, "name");
                return !string.IsNullOrEmpty(forcedToolName);
            }

            // Anthropic forced tool: { "type": "tool", "name": "..." }
            if (string.Equals(type, "tool", StringComparison.OrdinalIgnoreCase))
            {
                forcedToolName = GetStringProperty(tc.Value, "name");
                return !string.IsNullOrEmpty(forcedToolName);
            }
        }

        return false;
    }

    private static bool HasAnyStrictTool(JsonElement toolsEl)
    {
        foreach (JsonElement item in toolsEl.EnumerateArray())
        {
            if (item.ValueKind != JsonValueKind.Object) continue;
            if (item.TryGetProperty("function", out JsonElement fnEl) &&
                fnEl.ValueKind == JsonValueKind.Object &&
                fnEl.TryGetProperty("strict", out JsonElement sEl) &&
                sEl.ValueKind == JsonValueKind.True)
            {
                return true;
            }
            if (item.TryGetProperty("strict", out JsonElement s2) && s2.ValueKind == JsonValueKind.True)
            {
                return true;
            }
        }
        return false;
    }

    private static string? GetStringProperty(JsonElement obj, string name) =>
        obj.TryGetProperty(name, out JsonElement el) && el.ValueKind == JsonValueKind.String
            ? el.GetString()
            : null;
}
