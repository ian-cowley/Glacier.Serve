namespace Glacier.Serve.Inference.Http;

using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Serve.Core;
using Glacier.Serve.Models;
using Glacier.Serve.Serialization;
using Glacier.Serve.Server;

/// <summary>
/// KServe v2 / Open Inference Protocol HTTP REST + Binary Tensor Data Extension endpoints:
/// - GET  /v2/health/live
/// - GET  /v2/health/ready
/// - GET  /v2/models/{name}
/// - GET  /v2/models/{name}/ready
/// - POST /v2/models/{name}/infer
/// - POST /v2/models/{name}/versions/{version}/infer
/// </summary>
public static class KServeEndpoints
{
    public const string BinaryHeaderLengthHeader = "Inference-Header-Content-Length";
    private const string LegacyBinaryHeaderLengthHeader = "Infer-Header-Content-Length";

    public static GlacierServeApp MapKServeEndpoints(this GlacierServeApp app, ModelRegistry registry)
    {
        ArgumentNullException.ThrowIfNull(app);
        ArgumentNullException.ThrowIfNull(registry);

        app.MapGet("/v2/health/live", async ctx =>
        {
            bool live = registry.IsServerLive;
            ctx.Response.StatusCode = live ? 200 : 503;
            await ctx.Response.WriteJsonAsync(
                new KServeServerLiveResponse { Live = live },
                ModelServeJsonContext.Default.KServeServerLiveResponse,
                ctx.RequestAborted).ConfigureAwait(false);
        });

        app.MapGet("/v2/health/ready", async ctx =>
        {
            bool ready = registry.IsServerReady;
            ctx.Response.StatusCode = ready ? 200 : 503;
            await ctx.Response.WriteJsonAsync(
                new KServeServerReadyResponse { Ready = ready },
                ModelServeJsonContext.Default.KServeServerReadyResponse,
                ctx.RequestAborted).ConfigureAwait(false);
        });

        app.MapGet("/v2/models/{name}", async ctx =>
        {
            string? name = ctx.Request.Param("name");
            if (string.IsNullOrEmpty(name) || !registry.TryGetMetadata(name, null, out ModelMetadata? metadata, out var readyVersions) || metadata == null)
            {
                await WriteKServeErrorAsync(ctx.Response, 404, $"Model '{name}' not found.", ctx.RequestAborted).ConfigureAwait(false);
                return;
            }

            var resp = new KServeModelMetadataResponse
            {
                Name = metadata.Name,
                Versions = [.. readyVersions],
                Platform = metadata.Platform
            };
            foreach (var inp in metadata.Inputs)
            {
                resp.Inputs.Add(new KServeTensorMetadata
                {
                    Name = inp.Name,
                    DataType = inp.DataType.ToKServeString(),
                    Shape = (int[])inp.Shape.Clone()
                });
            }
            foreach (var outp in metadata.Outputs)
            {
                resp.Outputs.Add(new KServeTensorMetadata
                {
                    Name = outp.Name,
                    DataType = outp.DataType.ToKServeString(),
                    Shape = (int[])outp.Shape.Clone()
                });
            }

            ctx.Response.StatusCode = 200;
            await ctx.Response.WriteJsonAsync(resp, ModelServeJsonContext.Default.KServeModelMetadataResponse, ctx.RequestAborted).ConfigureAwait(false);
        });

        app.MapGet("/v2/models/{name}/ready", async ctx =>
        {
            string? name = ctx.Request.Param("name");
            if (string.IsNullOrEmpty(name) || !registry.TryGetModelStatus(name, out _))
            {
                await WriteKServeErrorAsync(ctx.Response, 404, $"Model '{name}' not found.", ctx.RequestAborted).ConfigureAwait(false);
                return;
            }

            bool ready = registry.IsModelReady(name);
            ctx.Response.StatusCode = ready ? 200 : 503;
            await ctx.Response.WriteJsonAsync(
                new KServeModelReadyResponse { Name = name, Ready = ready },
                ModelServeJsonContext.Default.KServeModelReadyResponse,
                ctx.RequestAborted).ConfigureAwait(false);
        });

        app.MapGet("/v2/models/{name}/versions/{version}/ready", async ctx =>
        {
            string? name = ctx.Request.Param("name");
            string? version = ctx.Request.Param("version");
            if (string.IsNullOrEmpty(name) || string.IsNullOrEmpty(version) || !registry.TryGetModelStatus(name, out _))
            {
                await WriteKServeErrorAsync(ctx.Response, 404, $"Model '{name}' version '{version}' not found.", ctx.RequestAborted).ConfigureAwait(false);
                return;
            }

            bool ready = registry.IsModelReady(name, version);
            ctx.Response.StatusCode = ready ? 200 : 503;
            await ctx.Response.WriteJsonAsync(
                new KServeModelReadyResponse { Name = name, Ready = ready },
                ModelServeJsonContext.Default.KServeModelReadyResponse,
                ctx.RequestAborted).ConfigureAwait(false);
        });

        app.MapPost("/v2/models/{name}/infer", async ctx =>
        {
            string? name = ctx.Request.Param("name");
            await HandleInferAsync(ctx, registry, name, version: null).ConfigureAwait(false);
        });

        app.MapPost("/v2/models/{name}/versions/{version}/infer", async ctx =>
        {
            string? name = ctx.Request.Param("name");
            string? version = ctx.Request.Param("version");
            await HandleInferAsync(ctx, registry, name, version).ConfigureAwait(false);
        });

        return app;
    }

    private static async Task HandleInferAsync(HttpContext ctx, ModelRegistry registry, string? modelName, string? version)
    {
        if (string.IsNullOrEmpty(modelName))
        {
            await WriteKServeErrorAsync(ctx.Response, 400, "Model name is required.", ctx.RequestAborted).ConfigureAwait(false);
            return;
        }

        if (ctx.Request.Body.IsEmpty)
        {
            await WriteKServeErrorAsync(ctx.Response, 400, "Request body is empty.", ctx.RequestAborted).ConfigureAwait(false);
            return;
        }

        ReadOnlySpan<byte> bodySpan = ctx.Request.Body.Span;
        ReadOnlySpan<byte> jsonHeaderSpan = bodySpan;
        ReadOnlySpan<byte> rawBinaryTail = ReadOnlySpan<byte>.Empty;
        bool requestUsedBinaryExtension = false;

        string? headerLenStr = ctx.Request.Header(BinaryHeaderLengthHeader) ?? ctx.Request.Header(LegacyBinaryHeaderLengthHeader);
        if (!string.IsNullOrEmpty(headerLenStr))
        {
            if (!int.TryParse(headerLenStr, NumberStyles.Integer, CultureInfo.InvariantCulture, out int headerLen) ||
                headerLen <= 0 ||
                headerLen > bodySpan.Length)
            {
                await WriteKServeErrorAsync(ctx.Response, 400, $"Invalid {BinaryHeaderLengthHeader} value '{headerLenStr}'.", ctx.RequestAborted).ConfigureAwait(false);
                return;
            }
            jsonHeaderSpan = bodySpan[..headerLen];
            rawBinaryTail = bodySpan[headerLen..];
            requestUsedBinaryExtension = true;
        }

        KServeInferRequest? req;
        try
        {
            req = JsonSerializer.Deserialize(jsonHeaderSpan, ModelServeJsonContext.Default.KServeInferRequest);
        }
        catch (JsonException ex)
        {
            await WriteKServeErrorAsync(ctx.Response, 400, $"Malformed JSON inference payload: {ex.Message}", ctx.RequestAborted).ConfigureAwait(false);
            return;
        }

        if (req == null || req.Inputs.Count == 0)
        {
            await WriteKServeErrorAsync(ctx.Response, 400, "Inference request must include at least one input tensor.", ctx.RequestAborted).ConfigureAwait(false);
            return;
        }

        var inputTensors = new List<ModelTensor>(req.Inputs.Count);
        int binaryOffset = 0;

        try
        {
            for (int i = 0; i < req.Inputs.Count; i++)
            {
                KServeInferInput inp = req.Inputs[i];
                if (string.IsNullOrEmpty(inp.Name))
                    throw new ArgumentException($"Input at index {i} is missing 'name'.");

                ModelDataType dtype = ModelDataTypeExtensions.ParseKServe(inp.DataType);

                if (TryGetIntParameter(inp.Parameters, "binary_data_size", out int binarySize))
                {
                    if (binarySize < 0 || binaryOffset + binarySize > rawBinaryTail.Length)
                        throw new ArgumentException($"Input '{inp.Name}' binary_data_size ({binarySize}) exceeds remaining binary body.");

                    ReadOnlySpan<byte> slice = rawBinaryTail.Slice(binaryOffset, binarySize);
                    binaryOffset += binarySize;
                    inputTensors.Add(ModelTensor.FromRawBytes(inp.Name, dtype, inp.Shape, slice));
                }
                else if (inp.Data.HasValue && inp.Data.Value.ValueKind != JsonValueKind.Null && inp.Data.Value.ValueKind != JsonValueKind.Undefined)
                {
                    inputTensors.Add(ModelTensorJsonCodec.ParseKServeTensor(inp.Name, dtype, inp.Shape, inp.Data.Value));
                }
                else
                {
                    throw new ArgumentException($"Input '{inp.Name}' must specify 'data' or 'parameters.binary_data_size'.");
                }
            }
        }
        catch (Exception ex) when (ex is ArgumentException or FormatException or InvalidOperationException)
        {
            await WriteKServeErrorAsync(ctx.Response, 400, ex.Message, ctx.RequestAborted).ConfigureAwait(false);
            return;
        }

        ModelInferenceResult result;
        try
        {
            result = await registry.InferAsync(modelName, version, inputTensors, ctx.RequestAborted).ConfigureAwait(false);
        }
        catch (KeyNotFoundException ex)
        {
            await WriteKServeErrorAsync(ctx.Response, 404, ex.Message, ctx.RequestAborted).ConfigureAwait(false);
            return;
        }
        catch (InvalidOperationException ex)
        {
            await WriteKServeErrorAsync(ctx.Response, 503, ex.Message, ctx.RequestAborted).ConfigureAwait(false);
            return;
        }
        catch (Exception ex) when (ex is ArgumentException or FormatException)
        {
            await WriteKServeErrorAsync(ctx.Response, 400, ex.Message, ctx.RequestAborted).ConfigureAwait(false);
            return;
        }

        IReadOnlyList<ModelTensor> filteredOutputs = FilterRequestedOutputs(result.Outputs, req.Outputs);
        bool globalBinaryOut = TryGetBoolParameter(req.Parameters, "binary_data_output", out bool bOut)
            ? bOut
            : requestUsedBinaryExtension && !HasExplicitJsonOutputRequest(req.Outputs);

        bool anyBinaryOutput = globalBinaryOut;
        if (!anyBinaryOutput && req.Outputs != null)
        {
            for (int i = 0; i < req.Outputs.Count; i++)
            {
                if (TryGetBoolParameter(req.Outputs[i].Parameters, "binary_data", out bool perOut) && perOut)
                {
                    anyBinaryOutput = true;
                    break;
                }
            }
        }

        await WriteInferResponseAsync(
            ctx.Response,
            result.ModelName,
            result.ModelVersion,
            req.Id,
            filteredOutputs,
            req.Outputs,
            globalBinaryOut,
            anyBinaryOutput,
            ctx.RequestAborted).ConfigureAwait(false);
    }

    private static IReadOnlyList<ModelTensor> FilterRequestedOutputs(
        IReadOnlyList<ModelTensor> outputs,
        List<KServeInferRequestedOutput>? requestedOutputs)
    {
        if (requestedOutputs == null || requestedOutputs.Count == 0)
            return outputs;

        var selected = new List<ModelTensor>(requestedOutputs.Count);
        for (int i = 0; i < requestedOutputs.Count; i++)
        {
            string reqName = requestedOutputs[i].Name;
            for (int j = 0; j < outputs.Count; j++)
            {
                if (string.Equals(outputs[j].Name, reqName, StringComparison.Ordinal))
                {
                    selected.Add(outputs[j]);
                    break;
                }
            }
        }
        return selected.Count > 0 ? selected : outputs;
    }

    private static bool HasExplicitJsonOutputRequest(List<KServeInferRequestedOutput>? requestedOutputs)
    {
        if (requestedOutputs == null) return false;
        for (int i = 0; i < requestedOutputs.Count; i++)
        {
            if (TryGetBoolParameter(requestedOutputs[i].Parameters, "binary_data", out bool bd) && !bd)
                return true;
        }
        return false;
    }

    private static bool ShouldOutputBeBinary(
        string outputName,
        List<KServeInferRequestedOutput>? requestedOutputs,
        bool globalBinaryOut)
    {
        if (requestedOutputs != null)
        {
            for (int i = 0; i < requestedOutputs.Count; i++)
            {
                if (string.Equals(requestedOutputs[i].Name, outputName, StringComparison.Ordinal) &&
                    TryGetBoolParameter(requestedOutputs[i].Parameters, "binary_data", out bool perOut))
                {
                    return perOut;
                }
            }
        }
        return globalBinaryOut;
    }

    private static async ValueTask WriteInferResponseAsync(
        HttpResponse response,
        string modelName,
        string modelVersion,
        string? requestId,
        IReadOnlyList<ModelTensor> outputs,
        List<KServeInferRequestedOutput>? requestedOutputs,
        bool globalBinaryOut,
        bool anyBinaryOutput,
        CancellationToken ct)
    {
        response.StatusCode = 200;

        var buffer = HttpResponse.RentJsonBuffer();
        try
        {
            var binaryOutputs = anyBinaryOutput ? new List<ModelTensor>(outputs.Count) : null;

            using (var writer = new Utf8JsonWriter(buffer))
            {
                writer.WriteStartObject();
                writer.WriteString("model_name", modelName);
                writer.WriteString("model_version", modelVersion);
                if (!string.IsNullOrEmpty(requestId))
                    writer.WriteString("id", requestId);

                writer.WritePropertyName("outputs");
                writer.WriteStartArray();
                for (int i = 0; i < outputs.Count; i++)
                {
                    ModelTensor tensor = outputs[i];
                    bool useBinary = anyBinaryOutput && ShouldOutputBeBinary(tensor.Name, requestedOutputs, globalBinaryOut);

                    writer.WriteStartObject();
                    writer.WriteString("name", tensor.Name);
                    writer.WritePropertyName("shape");
                    writer.WriteStartArray();
                    ReadOnlySpan<int> shape = tensor.ShapeSpan;
                    for (int d = 0; d < shape.Length; d++)
                        writer.WriteNumberValue(shape[d]);
                    writer.WriteEndArray();
                    writer.WriteString("datatype", tensor.DataType.ToKServeString());

                    if (useBinary)
                    {
                        int byteLen = tensor.GetKServeRawByteLength();
                        writer.WritePropertyName("parameters");
                        writer.WriteStartObject();
                        writer.WriteNumber("binary_data_size", byteLen);
                        writer.WriteEndObject();
                        binaryOutputs!.Add(tensor);
                    }
                    else
                    {
                        writer.WritePropertyName("data");
                        ModelTensorJsonCodec.WriteFlatArray(writer, tensor);
                    }

                    writer.WriteEndObject();
                }
                writer.WriteEndArray();
                writer.WriteEndObject();
            }

            if (!anyBinaryOutput || binaryOutputs == null || binaryOutputs.Count == 0)
            {
                response.ContentType = "application/json; charset=utf-8";
                await response.WriteBytesAsync(buffer.WrittenMemory, ct).ConfigureAwait(false);
                return;
            }

            int jsonHeaderLen = buffer.WrittenCount;
            for (int i = 0; i < binaryOutputs.Count; i++)
                binaryOutputs[i].WriteKServeRawBytes(buffer);

            response.ContentType = "application/octet-stream";
            response.Headers[BinaryHeaderLengthHeader] = jsonHeaderLen.ToString(CultureInfo.InvariantCulture);
            await response.WriteBytesAsync(buffer.WrittenMemory, ct).ConfigureAwait(false);
        }
        finally
        {
            HttpResponse.ReturnJsonBuffer(buffer);
        }
    }

    private static bool TryGetIntParameter(Dictionary<string, JsonElement>? parameters, string key, out int value)
    {
        value = 0;
        if (parameters != null && parameters.TryGetValue(key, out JsonElement elem) && elem.ValueKind == JsonValueKind.Number)
            return elem.TryGetInt32(out value);
        return false;
    }

    private static bool TryGetBoolParameter(Dictionary<string, JsonElement>? parameters, string key, out bool value)
    {
        value = false;
        if (parameters != null && parameters.TryGetValue(key, out JsonElement elem))
        {
            if (elem.ValueKind == JsonValueKind.True) { value = true; return true; }
            if (elem.ValueKind == JsonValueKind.False) { value = false; return true; }
        }
        return false;
    }

    private static async ValueTask WriteKServeErrorAsync(HttpResponse response, int statusCode, string message, CancellationToken ct)
    {
        response.StatusCode = statusCode;
        await response.WriteJsonAsync(
            new KServeErrorResponse { Error = message },
            ModelServeJsonContext.Default.KServeErrorResponse,
            ct).ConfigureAwait(false);
    }
}
