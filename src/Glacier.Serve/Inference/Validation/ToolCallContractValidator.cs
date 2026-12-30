using System;
using System.Collections.Generic;
using System.Text.Json;
using System.Threading;
using Glacier.Serve.Diagnostics;
using Glacier.Serve.Inference.Batching;

namespace Glacier.Serve.Inference.Validation;

/// <summary>
/// Validation report covering emitted tool calls or structured <c>response_format</c> outputs.
/// </summary>
public sealed record ToolCallValidationReport(
    bool IsValid,
    int ValidatedCount,
    IReadOnlyList<string> Errors,
    string? ExtractedJson = null);

/// <summary>
/// Validates emitted OpenAI/Anthropic tool calls and <c>response_format</c> outputs against declared JSON Schemas.
/// Zero-reflection, Native AOT safe.
/// </summary>
public static class ToolCallContractValidator
{
    private static long s_grammarMismatchCount;

    /// <summary>
    /// Total count of defense-in-depth alerts where grammar-constrained output failed post-hoc validation.
    /// Any non-zero value indicates a grammar/validator contract divergence and triggers a loud alert.
    /// </summary>
    public static long GrammarMismatchCount => Interlocked.Read(ref s_grammarMismatchCount);

    /// <summary>
    /// Optional hook invoked whenever grammar-constrained decoding diverges from post-hoc validation.
    /// </summary>
    public static event Action<string, IReadOnlyList<string>>? OnGrammarValidationMismatch;

    public static void ResetGrammarMismatchCount() => Interlocked.Exchange(ref s_grammarMismatchCount, 0);

    /// <summary>
    /// Records a loud defense-in-depth alert when grammar-constrained output fails post-hoc contract validation.
    /// </summary>
    public static void RecordGrammarValidationMismatch(string context, IReadOnlyList<string> errors)
    {
        Interlocked.Increment(ref s_grammarMismatchCount);
        string joined = errors.Count > 0 ? string.Join("; ", errors) : "unknown validation failure";
        GlacierDiagnostics.LogError($"[Glacier.Serve][GRAMMAR_MISMATCH_ALERT] {context}: {joined}");
        OnGrammarValidationMismatch?.Invoke(context, errors);
    }

    private sealed record DeclaredToolSchema(string Name, JsonElement? ParametersSchema, bool Strict);

    public static ToolCallValidationReport ValidateToolCalls(
        IReadOnlyList<OpenAiToolCall> toolCalls,
        JsonElement? declaredToolsJson)
    {
        ArgumentNullException.ThrowIfNull(toolCalls);
        var errors = new List<string>();
        Dictionary<string, DeclaredToolSchema> declared = ParseDeclaredTools(declaredToolsJson);

        for (int i = 0; i < toolCalls.Count; i++)
        {
            OpenAiToolCall call = toolCalls[i];
            string toolName = call.Function?.Name ?? string.Empty;
            if (string.IsNullOrWhiteSpace(toolName))
            {
                errors.Add($"tool_calls[{i}]: missing function name.");
                continue;
            }

            if (declared.Count > 0 && !declared.TryGetValue(toolName, out _))
            {
                errors.Add($"tool_calls[{i}]: tool '{toolName}' was not declared in request tools.");
                continue;
            }

            string rawArgs = string.IsNullOrWhiteSpace(call.Function?.Arguments) ? "{}" : call.Function!.Arguments;
            JsonDocument argsDoc;
            try
            {
                argsDoc = JsonDocument.Parse(rawArgs);
            }
            catch (JsonException ex)
            {
                errors.Add($"tool_calls[{i}] ({toolName}): invalid JSON arguments ({ex.Message}).");
                continue;
            }

            using (argsDoc)
            {
                if (argsDoc.RootElement.ValueKind != JsonValueKind.Object)
                {
                    errors.Add($"tool_calls[{i}] ({toolName}): arguments must be a JSON object.");
                    continue;
                }

                if (declared.TryGetValue(toolName, out DeclaredToolSchema? spec) && spec.ParametersSchema.HasValue)
                {
                    SchemaValidationResult res = JsonSchemaValidator.Validate(
                        argsDoc.RootElement,
                        spec.ParametersSchema.Value,
                        forceNoAdditionalProperties: spec.Strict);
                    if (!res.IsValid)
                    {
                        foreach (string err in res.Errors)
                        {
                            errors.Add($"tool_calls[{i}] ({toolName}): {err}");
                        }
                    }
                }
            }
        }

        return new ToolCallValidationReport(errors.Count == 0, toolCalls.Count, errors);
    }

    public static ToolCallValidationReport ValidateResponseFormat(
        string? rawOutput,
        JsonElement? responseFormatJson)
    {
        if (!responseFormatJson.HasValue || responseFormatJson.Value.ValueKind != JsonValueKind.Object)
            return new ToolCallValidationReport(true, 1, Array.Empty<string>(), rawOutput);

        JsonElement rf = responseFormatJson.Value;
        string rfType = rf.TryGetProperty("type", out JsonElement typeEl) && typeEl.ValueKind == JsonValueKind.String
            ? (typeEl.GetString() ?? "text")
            : "text";

        if (string.Equals(rfType, "text", StringComparison.OrdinalIgnoreCase))
            return new ToolCallValidationReport(true, 1, Array.Empty<string>(), rawOutput);

        if (!JsonSchemaValidator.TryExtractJsonPayload(rawOutput, out string extractedJson))
        {
            return new ToolCallValidationReport(
                false,
                1,
                [$"response_format '{rfType}': output is not valid JSON."],
                null);
        }

        try
        {
            using JsonDocument doc = JsonDocument.Parse(extractedJson);
            if (string.Equals(rfType, "json_object", StringComparison.OrdinalIgnoreCase))
            {
                return doc.RootElement.ValueKind == JsonValueKind.Object
                    ? new ToolCallValidationReport(true, 1, Array.Empty<string>(), extractedJson)
                    : new ToolCallValidationReport(false, 1, ["response_format 'json_object': root JSON value must be an object."], extractedJson);
            }

            if (string.Equals(rfType, "json_schema", StringComparison.OrdinalIgnoreCase))
            {
                if (!rf.TryGetProperty("json_schema", out JsonElement jsObj) || jsObj.ValueKind != JsonValueKind.Object)
                {
                    return new ToolCallValidationReport(true, 1, Array.Empty<string>(), extractedJson);
                }

                bool strict = jsObj.TryGetProperty("strict", out JsonElement strictEl) && strictEl.ValueKind == JsonValueKind.True;
                if (jsObj.TryGetProperty("schema", out JsonElement schemaEl))
                {
                    SchemaValidationResult res = JsonSchemaValidator.Validate(doc.RootElement, schemaEl, forceNoAdditionalProperties: strict);
                    return new ToolCallValidationReport(res.IsValid, 1, res.Errors, extractedJson);
                }
            }

            return new ToolCallValidationReport(true, 1, Array.Empty<string>(), extractedJson);
        }
        catch (JsonException ex)
        {
            return new ToolCallValidationReport(false, 1, [$"response_format '{rfType}': JSON parse failed ({ex.Message})."], null);
        }
    }

    private static Dictionary<string, DeclaredToolSchema> ParseDeclaredTools(JsonElement? declaredToolsJson)
    {
        var map = new Dictionary<string, DeclaredToolSchema>(StringComparer.Ordinal);
        if (!declaredToolsJson.HasValue || declaredToolsJson.Value.ValueKind != JsonValueKind.Array)
            return map;

        foreach (JsonElement item in declaredToolsJson.Value.EnumerateArray())
        {
            if (item.ValueKind != JsonValueKind.Object) continue;

            // OpenAI shape: { type: "function", function: { name, parameters, strict } }
            if (item.TryGetProperty("function", out JsonElement fnEl) && fnEl.ValueKind == JsonValueKind.Object)
            {
                string name = fnEl.TryGetProperty("name", out JsonElement nEl) && nEl.ValueKind == JsonValueKind.String
                    ? (nEl.GetString() ?? string.Empty)
                    : string.Empty;
                if (name.Length == 0) continue;

                JsonElement? schema = fnEl.TryGetProperty("parameters", out JsonElement pEl) ? pEl : null;
                bool strict = fnEl.TryGetProperty("strict", out JsonElement sEl) && sEl.ValueKind == JsonValueKind.True;
                map[name] = new DeclaredToolSchema(name, schema, strict);
                continue;
            }

            // Anthropic shape: { name, input_schema }
            if (item.TryGetProperty("name", out JsonElement anEl) && anEl.ValueKind == JsonValueKind.String)
            {
                string name = anEl.GetString() ?? string.Empty;
                if (name.Length == 0) continue;
                JsonElement? schema = item.TryGetProperty("input_schema", out JsonElement isEl) ? isEl : null;
                map[name] = new DeclaredToolSchema(name, schema, Strict: false);
            }
        }

        return map;
    }
}
