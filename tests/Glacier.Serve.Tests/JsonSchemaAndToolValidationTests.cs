using System.Text.Json;
using Glacier.Serve.Inference.Batching;
using Glacier.Serve.Inference.Validation;
using Xunit;

namespace Glacier.Serve.Tests;

public sealed class JsonSchemaAndToolValidationTests
{
    [Fact]
    public void Validate_ObjectTypesBoundsEnumsAndCombinators_WorkProperly()
    {
        using JsonDocument schemaDoc = JsonDocument.Parse("""
            {
              "type": "object",
              "required": ["name", "count", "mode", "tags", "meta"],
              "additionalProperties": false,
              "properties": {
                "name": { "type": "string", "minLength": 2, "maxLength": 20 },
                "count": { "type": "integer", "minimum": 1, "maximum": 100 },
                "mode": { "enum": ["fast", "strict"] },
                "version": { "const": 2 },
                "tags": { "type": "array", "minItems": 1, "maxItems": 3, "items": { "type": "string" } },
                "meta": {
                  "anyOf": [
                    { "type": "null" },
                    { "type": "object", "required": ["ok"], "properties": { "ok": { "type": "boolean" } } }
                  ]
                }
              }
            }
            """);

        using JsonDocument goodDoc = JsonDocument.Parse("""
            {"name":"glacier","count":42,"mode":"strict","version":2,"tags":["aot"],"meta":{"ok":true}}
            """);
        SchemaValidationResult ok = JsonSchemaValidator.Validate(goodDoc.RootElement, schemaDoc.RootElement);
        Assert.True(ok.IsValid);
        Assert.Empty(ok.Errors);

        using JsonDocument badDoc = JsonDocument.Parse("""
            {"name":"x","count":3.5,"mode":"other","version":1,"tags":[],"meta":{"ok":"nope"},"extra":true}
            """);
        SchemaValidationResult bad = JsonSchemaValidator.Validate(badDoc.RootElement, schemaDoc.RootElement);
        Assert.False(bad.IsValid);
        Assert.True(bad.Errors.Count >= 6);
    }

    [Fact]
    public void Validate_OneOfAndAllOf_EnforceExpectedBranchCounts()
    {
        using JsonDocument oneOfSchema = JsonDocument.Parse("""
            {
              "oneOf": [
                { "type": "integer", "minimum": 10 },
                { "type": "integer", "maximum": 5 }
              ]
            }
            """);
        using JsonDocument matchOne = JsonDocument.Parse("12");
        using JsonDocument matchNone = JsonDocument.Parse("7");
        Assert.True(JsonSchemaValidator.Validate(matchOne.RootElement, oneOfSchema.RootElement).IsValid);
        Assert.False(JsonSchemaValidator.Validate(matchNone.RootElement, oneOfSchema.RootElement).IsValid);

        using JsonDocument allOfSchema = JsonDocument.Parse("""
            {
              "allOf": [
                { "type": "number", "minimum": 1 },
                { "type": "number", "maximum": 10 }
              ]
            }
            """);
        using JsonDocument validAll = JsonDocument.Parse("5.5");
        using JsonDocument invalidAll = JsonDocument.Parse("15");
        Assert.True(JsonSchemaValidator.Validate(validAll.RootElement, allOfSchema.RootElement).IsValid);
        Assert.False(JsonSchemaValidator.Validate(invalidAll.RootElement, allOfSchema.RootElement).IsValid);
    }

    [Fact]
    public void ValidateToolCalls_DetectsUndeclaredBadJsonMissingArgsAndStrictExtras()
    {
        using JsonDocument toolsDoc = JsonDocument.Parse("""
            [
              {
                "type": "function",
                "function": {
                  "name": "get_weather",
                  "strict": true,
                  "parameters": {
                    "type": "object",
                    "required": ["city"],
                    "properties": { "city": { "type": "string" } }
                  }
                }
              }
            ]
            """);

        var validCalls = new[]
        {
            new OpenAiToolCall { Id = "1", Function = new OpenAiToolCallFunction { Name = "get_weather", Arguments = """{"city":"London"}""" } }
        };
        Assert.True(ToolCallContractValidator.ValidateToolCalls(validCalls, toolsDoc.RootElement).IsValid);

        var badCalls = new[]
        {
            new OpenAiToolCall { Id = "2", Function = new OpenAiToolCallFunction { Name = "unknown_fn", Arguments = "{}" } },
            new OpenAiToolCall { Id = "3", Function = new OpenAiToolCallFunction { Name = "get_weather", Arguments = "{bad" } },
            new OpenAiToolCall { Id = "4", Function = new OpenAiToolCallFunction { Name = "get_weather", Arguments = """{"extra":1}""" } }
        };
        ToolCallValidationReport report = ToolCallContractValidator.ValidateToolCalls(badCalls, toolsDoc.RootElement);
        Assert.False(report.IsValid);
        Assert.Equal(3, report.ValidatedCount);
        Assert.True(report.Errors.Count >= 4);
    }

    [Fact]
    public void ValidateResponseFormat_ExtractsFencedJsonAndValidatesSchema()
    {
        using JsonDocument rfDoc = JsonDocument.Parse("""
            {
              "type": "json_schema",
              "json_schema": {
                "name": "verdict",
                "strict": true,
                "schema": {
                  "type": "object",
                  "required": ["pass", "score"],
                  "properties": {
                    "pass": { "type": "boolean" },
                    "score": { "type": "number", "minimum": 0, "maximum": 1 }
                  }
                }
              }
            }
            """);

        string fenced = "Here is the output:\n```json\n{\"pass\":true,\"score\":0.92}\n```";
        ToolCallValidationReport ok = ToolCallContractValidator.ValidateResponseFormat(fenced, rfDoc.RootElement);
        Assert.True(ok.IsValid);
        Assert.Equal("{\"pass\":true,\"score\":0.92}", ok.ExtractedJson);

        ToolCallValidationReport bad = ToolCallContractValidator.ValidateResponseFormat("not json at all", rfDoc.RootElement);
        Assert.False(bad.IsValid);
    }
}
