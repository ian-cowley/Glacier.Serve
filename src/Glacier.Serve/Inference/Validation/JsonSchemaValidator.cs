using System;
using System.Collections.Generic;
using System.Text.Json;

namespace Glacier.Serve.Inference.Validation;

/// <summary>
/// Result of validating a JSON value against a JSON Schema definition.
/// </summary>
public sealed record SchemaValidationResult(bool IsValid, IReadOnlyList<string> Errors)
{
    public static readonly SchemaValidationResult Success = new(true, Array.Empty<string>());
}

/// <summary>
/// Zero-reflection, Native AOT-compatible JSON Schema subset validator operating directly on <see cref="JsonElement"/>.
/// Supports <c>type</c>, <c>required</c>, <c>properties</c>, <c>additionalProperties</c>,
/// <c>enum</c>, <c>const</c>, <c>minLength</c>/<c>maxLength</c>, numeric bounds,
/// <c>items</c>/<c>minItems</c>/<c>maxItems</c>, and <c>anyOf</c>/<c>oneOf</c>/<c>allOf</c>.
/// </summary>
public static class JsonSchemaValidator
{
    public static SchemaValidationResult Validate(
        JsonElement instance,
        JsonElement schema,
        bool forceNoAdditionalProperties = false,
        int maxDepth = 32)
    {
        var errors = new List<string>();
        ValidateCore(instance, schema, "$", forceNoAdditionalProperties, depth: 0, maxDepth, errors);
        return errors.Count == 0
            ? SchemaValidationResult.Success
            : new SchemaValidationResult(false, errors);
    }

    /// <summary>
    /// Extracts a JSON payload from either raw model text or a markdown <c>```json ... ```</c> fenced block.
    /// </summary>
    public static bool TryExtractJsonPayload(string? rawModelOutput, out string extractedJson)
    {
        extractedJson = string.Empty;
        if (string.IsNullOrWhiteSpace(rawModelOutput))
            return false;

        string trimmed = rawModelOutput.Trim();
        if (IsValidJson(trimmed))
        {
            extractedJson = trimmed;
            return true;
        }

        // Check fenced markdown blocks: ```json ... ``` or ``` ... ```
        int fenceStart = trimmed.IndexOf("```", StringComparison.Ordinal);
        while (fenceStart >= 0)
        {
            int lineEnd = trimmed.IndexOf('\n', fenceStart + 3);
            if (lineEnd < 0) break;

            int fenceEnd = trimmed.IndexOf("```", lineEnd + 1, StringComparison.Ordinal);
            if (fenceEnd < 0) break;

            string candidate = trimmed[(lineEnd + 1)..fenceEnd].Trim();
            if (IsValidJson(candidate))
            {
                extractedJson = candidate;
                return true;
            }
            fenceStart = trimmed.IndexOf("```", fenceEnd + 3, StringComparison.Ordinal);
        }

        return false;
    }

    private static bool IsValidJson(string text)
    {
        try
        {
            using JsonDocument _ = JsonDocument.Parse(text);
            return true;
        }
        catch (JsonException)
        {
            return false;
        }
    }

    private static void ValidateCore(
        JsonElement instance,
        JsonElement schema,
        string path,
        bool forceNoAdditionalProperties,
        int depth,
        int maxDepth,
        List<string> errors)
    {
        if (depth > maxDepth)
        {
            errors.Add($"{path}: exceeded maximum schema validation depth ({maxDepth}).");
            return;
        }

        if (schema.ValueKind == JsonValueKind.True) return;
        if (schema.ValueKind == JsonValueKind.False)
        {
            errors.Add($"{path}: value is disallowed by false schema.");
            return;
        }
        if (schema.ValueKind != JsonValueKind.Object) return;

        // const
        if (schema.TryGetProperty("const", out JsonElement constElem) && !JsonElementsEqual(instance, constElem))
        {
            errors.Add($"{path}: expected constant value {constElem.GetRawText()}.");
        }

        // enum
        if (schema.TryGetProperty("enum", out JsonElement enumElem) && enumElem.ValueKind == JsonValueKind.Array)
        {
            bool found = false;
            foreach (JsonElement candidate in enumElem.EnumerateArray())
            {
                if (JsonElementsEqual(instance, candidate))
                {
                    found = true;
                    break;
                }
            }
            if (!found)
            {
                errors.Add($"{path}: value {instance.GetRawText()} is not in allowed enum set.");
            }
        }

        // type
        if (schema.TryGetProperty("type", out JsonElement typeElem))
        {
            if (typeElem.ValueKind == JsonValueKind.String)
            {
                string expectedType = typeElem.GetString() ?? string.Empty;
                if (!MatchesType(instance, expectedType))
                {
                    errors.Add($"{path}: expected type '{expectedType}' but got '{GetJsonTypeName(instance)}'.");
                }
            }
            else if (typeElem.ValueKind == JsonValueKind.Array)
            {
                bool anyMatch = false;
                foreach (JsonElement t in typeElem.EnumerateArray())
                {
                    if (t.ValueKind == JsonValueKind.String && MatchesType(instance, t.GetString() ?? string.Empty))
                    {
                        anyMatch = true;
                        break;
                    }
                }
                if (!anyMatch)
                {
                    errors.Add($"{path}: value of type '{GetJsonTypeName(instance)}' does not match allowed types {typeElem.GetRawText()}.");
                }
            }
        }

        // String constraints
        if (instance.ValueKind == JsonValueKind.String)
        {
            string s = instance.GetString() ?? string.Empty;
            if (schema.TryGetProperty("minLength", out JsonElement minLenEl) && minLenEl.TryGetInt32(out int minLen) && s.Length < minLen)
                errors.Add($"{path}: string length {s.Length} < minLength {minLen}.");
            if (schema.TryGetProperty("maxLength", out JsonElement maxLenEl) && maxLenEl.TryGetInt32(out int maxLen) && s.Length > maxLen)
                errors.Add($"{path}: string length {s.Length} > maxLength {maxLen}.");
        }

        // Numeric constraints
        if (instance.ValueKind == JsonValueKind.Number && instance.TryGetDouble(out double numVal))
        {
            if (schema.TryGetProperty("minimum", out JsonElement minEl) && minEl.TryGetDouble(out double minVal) && numVal < minVal)
                errors.Add($"{path}: value {numVal} < minimum {minVal}.");
            if (schema.TryGetProperty("maximum", out JsonElement maxEl) && maxEl.TryGetDouble(out double maxVal) && numVal > maxVal)
                errors.Add($"{path}: value {numVal} > maximum {maxVal}.");
            if (schema.TryGetProperty("exclusiveMinimum", out JsonElement exMinEl) && exMinEl.TryGetDouble(out double exMin) && numVal <= exMin)
                errors.Add($"{path}: value {numVal} <= exclusiveMinimum {exMin}.");
            if (schema.TryGetProperty("exclusiveMaximum", out JsonElement exMaxEl) && exMaxEl.TryGetDouble(out double exMax) && numVal >= exMax)
                errors.Add($"{path}: value {numVal} >= exclusiveMaximum {exMax}.");
        }

        // Object constraints
        if (instance.ValueKind == JsonValueKind.Object)
        {
            if (schema.TryGetProperty("required", out JsonElement reqEl) && reqEl.ValueKind == JsonValueKind.Array)
            {
                foreach (JsonElement r in reqEl.EnumerateArray())
                {
                    if (r.ValueKind == JsonValueKind.String)
                    {
                        string propName = r.GetString() ?? string.Empty;
                        if (!instance.TryGetProperty(propName, out _))
                        {
                            errors.Add($"{path}: missing required property '{propName}'.");
                        }
                    }
                }
            }

            bool hasProps = schema.TryGetProperty("properties", out JsonElement propsEl) && propsEl.ValueKind == JsonValueKind.Object;
            bool hasAdditional = schema.TryGetProperty("additionalProperties", out JsonElement addEl);
            bool disallowAdditional = hasAdditional
                ? addEl.ValueKind == JsonValueKind.False
                : forceNoAdditionalProperties;

            foreach (JsonProperty prop in instance.EnumerateObject())
            {
                string childPath = $"{path}.{prop.Name}";
                if (hasProps && propsEl.TryGetProperty(prop.Name, out JsonElement propSchema))
                {
                    ValidateCore(prop.Value, propSchema, childPath, forceNoAdditionalProperties, depth + 1, maxDepth, errors);
                }
                else if (disallowAdditional)
                {
                    errors.Add($"{childPath}: unexpected additional property '{prop.Name}'.");
                }
                else if (hasAdditional && addEl.ValueKind == JsonValueKind.Object)
                {
                    ValidateCore(prop.Value, addEl, childPath, forceNoAdditionalProperties, depth + 1, maxDepth, errors);
                }
            }
        }

        // Array constraints
        if (instance.ValueKind == JsonValueKind.Array)
        {
            int len = instance.GetArrayLength();
            if (schema.TryGetProperty("minItems", out JsonElement minItemsEl) && minItemsEl.TryGetInt32(out int minItems) && len < minItems)
                errors.Add($"{path}: array length {len} < minItems {minItems}.");
            if (schema.TryGetProperty("maxItems", out JsonElement maxItemsEl) && maxItemsEl.TryGetInt32(out int maxItems) && len > maxItems)
                errors.Add($"{path}: array length {len} > maxItems {maxItems}.");

            if (schema.TryGetProperty("items", out JsonElement itemsEl))
            {
                int idx = 0;
                foreach (JsonElement item in instance.EnumerateArray())
                {
                    ValidateCore(item, itemsEl, $"{path}[{idx}]", forceNoAdditionalProperties, depth + 1, maxDepth, errors);
                    idx++;
                }
            }
        }

        // Combinators: allOf / anyOf / oneOf
        if (schema.TryGetProperty("allOf", out JsonElement allOfEl) && allOfEl.ValueKind == JsonValueKind.Array)
        {
            foreach (JsonElement sub in allOfEl.EnumerateArray())
            {
                ValidateCore(instance, sub, path, forceNoAdditionalProperties, depth + 1, maxDepth, errors);
            }
        }

        if (schema.TryGetProperty("anyOf", out JsonElement anyOfEl) && anyOfEl.ValueKind == JsonValueKind.Array)
        {
            bool anyOk = false;
            foreach (JsonElement sub in anyOfEl.EnumerateArray())
            {
                var subErrors = new List<string>();
                ValidateCore(instance, sub, path, forceNoAdditionalProperties, depth + 1, maxDepth, subErrors);
                if (subErrors.Count == 0)
                {
                    anyOk = true;
                    break;
                }
            }
            if (!anyOk)
            {
                errors.Add($"{path}: value did not satisfy any branch of 'anyOf'.");
            }
        }

        if (schema.TryGetProperty("oneOf", out JsonElement oneOfEl) && oneOfEl.ValueKind == JsonValueKind.Array)
        {
            int matchCount = 0;
            foreach (JsonElement sub in oneOfEl.EnumerateArray())
            {
                var subErrors = new List<string>();
                ValidateCore(instance, sub, path, forceNoAdditionalProperties, depth + 1, maxDepth, subErrors);
                if (subErrors.Count == 0) matchCount++;
            }
            if (matchCount != 1)
            {
                errors.Add($"{path}: value matched {matchCount} branches of 'oneOf' (expected exactly 1).");
            }
        }
    }

    private static bool MatchesType(JsonElement element, string typeName) => typeName switch
    {
        "object" => element.ValueKind == JsonValueKind.Object,
        "array" => element.ValueKind == JsonValueKind.Array,
        "string" => element.ValueKind == JsonValueKind.String,
        "boolean" => element.ValueKind is JsonValueKind.True or JsonValueKind.False,
        "null" => element.ValueKind == JsonValueKind.Null,
        "number" => element.ValueKind == JsonValueKind.Number,
        "integer" => element.ValueKind == JsonValueKind.Number && IsIntegerNumber(element),
        _ => true,
    };

    private static bool IsIntegerNumber(JsonElement el)
    {
        if (el.TryGetInt64(out _)) return true;
        if (el.TryGetDouble(out double d) && double.IsFinite(d))
            return Math.Truncate(d) == d;
        return false;
    }

    private static string GetJsonTypeName(JsonElement el) => el.ValueKind switch
    {
        JsonValueKind.Object => "object",
        JsonValueKind.Array => "array",
        JsonValueKind.String => "string",
        JsonValueKind.Number => IsIntegerNumber(el) ? "integer" : "number",
        JsonValueKind.True or JsonValueKind.False => "boolean",
        JsonValueKind.Null => "null",
        _ => "undefined",
    };

    private static bool JsonElementsEqual(JsonElement a, JsonElement b)
    {
        if (a.ValueKind != b.ValueKind)
        {
            if (a.ValueKind is JsonValueKind.True or JsonValueKind.False || b.ValueKind is JsonValueKind.True or JsonValueKind.False)
                return false;
            return false;
        }

        switch (a.ValueKind)
        {
            case JsonValueKind.String:
                return string.Equals(a.GetString(), b.GetString(), StringComparison.Ordinal);
            case JsonValueKind.Number:
                if (a.TryGetDecimal(out decimal da) && b.TryGetDecimal(out decimal db))
                    return da == db;
                return a.GetDouble() == b.GetDouble();
            case JsonValueKind.True:
            case JsonValueKind.False:
            case JsonValueKind.Null:
                return true;
            case JsonValueKind.Array:
                if (a.GetArrayLength() != b.GetArrayLength()) return false;
                using (var ea = a.EnumerateArray())
                using (var eb = b.EnumerateArray())
                {
                    while (ea.MoveNext() && eb.MoveNext())
                    {
                        if (!JsonElementsEqual(ea.Current, eb.Current)) return false;
                    }
                }
                return true;
            case JsonValueKind.Object:
                int countA = 0;
                foreach (JsonProperty pa in a.EnumerateObject())
                {
                    countA++;
                    if (!b.TryGetProperty(pa.Name, out JsonElement bv) || !JsonElementsEqual(pa.Value, bv))
                        return false;
                }
                int countB = 0;
                foreach (JsonProperty _ in b.EnumerateObject()) countB++;
                return countA == countB;
            default:
                return false;
        }
    }
}
