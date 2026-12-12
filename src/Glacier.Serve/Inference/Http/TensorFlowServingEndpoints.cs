namespace Glacier.Serve.Inference.Http;

using System;
using System.Collections.Generic;
using System.Text.Json;
using System.Threading.Tasks;
using Glacier.Serve.Core;
using Glacier.Serve.Models;
using Glacier.Serve.Serialization;
using Glacier.Serve.Server;

/// <summary>
/// TensorFlow Serving v1 REST API endpoints:
/// - GET  /v1/models/{name}
/// - GET  /v1/models/{name}/versions/{version}/metadata
/// - POST /v1/models/{name}:predict
/// - POST /v1/models/{name}/versions/{version}:predict
/// </summary>
public static class TensorFlowServingEndpoints
{
    public static GlacierServeApp MapTensorFlowServingEndpoints(this GlacierServeApp app, ModelRegistry registry)
    {
        ArgumentNullException.ThrowIfNull(app);
        ArgumentNullException.ThrowIfNull(registry);

        app.MapGet("/v1/models/{name}", async ctx =>
        {
            string? name = ctx.Request.Param("name");
            if (string.IsNullOrEmpty(name) || !registry.TryGetModelStatus(name, out ModelStatusSnapshot? status) || status == null)
            {
                await WriteTfErrorAsync(ctx.Response, 404, $"Model '{name}' not found.").ConfigureAwait(false);
                return;
            }

            var response = new TfModelStatusResponse();
            foreach (var v in status.Versions)
            {
                (string tfState, string errCode, string errMsg) = v.State switch
                {
                    ModelVersionState.Ready => ("AVAILABLE", "OK", string.Empty),
                    ModelVersionState.Loading or ModelVersionState.WarmingUp => ("LOADING", "OK", string.Empty),
                    ModelVersionState.Unloading => ("UNLOADING", "OK", string.Empty),
                    ModelVersionState.Failed => ("END", "INTERNAL", v.ErrorMessage ?? "Model version failed."),
                    _ => ("END", "OK", string.Empty)
                };

                response.ModelVersionStatus.Add(new TfModelVersionStatus
                {
                    Version = v.Version,
                    State = tfState,
                    Status = new TfStatusDetail
                    {
                        ErrorCode = errCode,
                        ErrorMessage = errMsg
                    }
                });
            }

            ctx.Response.StatusCode = 200;
            await ctx.Response.WriteJsonAsync(response, ModelServeJsonContext.Default.TfModelStatusResponse, ctx.RequestAborted).ConfigureAwait(false);
        });

        app.MapGet("/v1/models/{name}/versions/{version}/metadata", async ctx =>
        {
            string? name = ctx.Request.Param("name");
            string? version = ctx.Request.Param("version");

            if (string.IsNullOrEmpty(name) || string.IsNullOrEmpty(version) ||
                !registry.TryGetMetadata(name, version, out ModelMetadata? metadata, out _) || metadata == null)
            {
                await WriteTfErrorAsync(ctx.Response, 404, $"Model '{name}' version '{version}' metadata not found.").ConfigureAwait(false);
                return;
            }

            var sigEntry = new TfSignatureDefEntry();
            foreach (var inp in metadata.Inputs)
                sigEntry.Inputs[inp.Name] = ToTfTensorInfo(inp);
            foreach (var outp in metadata.Outputs)
                sigEntry.Outputs[outp.Name] = ToTfTensorInfo(outp);

            var resp = new TfModelMetadataResponse
            {
                ModelSpec = new TfModelSpec
                {
                    Name = metadata.Name,
                    SignatureName = "serving_default",
                    Version = metadata.Version
                },
                Metadata = new TfMetadataContainer
                {
                    SignatureDef = new TfSignatureDefMap
                    {
                        SignatureDef = new Dictionary<string, TfSignatureDefEntry>(StringComparer.Ordinal)
                        {
                            ["serving_default"] = sigEntry
                        }
                    }
                }
            };

            ctx.Response.StatusCode = 200;
            await ctx.Response.WriteJsonAsync(resp, ModelServeJsonContext.Default.TfModelMetadataResponse, ctx.RequestAborted).ConfigureAwait(false);
        });

        app.MapPost("/v1/models/{name}:predict", async ctx =>
        {
            string? name = ctx.Request.Param("name");
            await HandlePredictAsync(ctx, registry, name, version: null).ConfigureAwait(false);
        });

        app.MapPost("/v1/models/{name}/versions/{version}:predict", async ctx =>
        {
            string? name = ctx.Request.Param("name");
            string? version = ctx.Request.Param("version");
            await HandlePredictAsync(ctx, registry, name, version).ConfigureAwait(false);
        });

        return app;
    }

    private static async Task HandlePredictAsync(HttpContext ctx, ModelRegistry registry, string? modelName, string? version)
    {
        if (string.IsNullOrEmpty(modelName) || !registry.TryGetMetadata(modelName, version, out ModelMetadata? metadata, out _) || metadata == null)
        {
            await WriteTfErrorAsync(ctx.Response, 404, $"Model '{modelName}'{(version != null ? $" version '{version}'" : "")} not found.").ConfigureAwait(false);
            return;
        }

        if (ctx.Request.Body.IsEmpty)
        {
            await WriteTfErrorAsync(ctx.Response, 400, "Request body is empty.").ConfigureAwait(false);
            return;
        }

        TfPredictRequest? req;
        try
        {
            req = JsonSerializer.Deserialize(ctx.Request.Body.Span, ModelServeJsonContext.Default.TfPredictRequest);
        }
        catch (JsonException ex)
        {
            await WriteTfErrorAsync(ctx.Response, 400, $"Malformed JSON payload: {ex.Message}").ConfigureAwait(false);
            return;
        }

        if (req == null)
        {
            await WriteTfErrorAsync(ctx.Response, 400, "Invalid JSON predict request.").ConfigureAwait(false);
            return;
        }

        bool hasInstances = req.Instances.HasValue && req.Instances.Value.ValueKind != JsonValueKind.Null && req.Instances.Value.ValueKind != JsonValueKind.Undefined;
        bool hasInputs = req.Inputs.HasValue && req.Inputs.Value.ValueKind != JsonValueKind.Null && req.Inputs.Value.ValueKind != JsonValueKind.Undefined;

        if (hasInstances == hasInputs)
        {
            await WriteTfErrorAsync(ctx.Response, 400, "Request must specify exactly one of 'instances' or 'inputs'.").ConfigureAwait(false);
            return;
        }

        List<ModelTensor> inputTensors;
        bool inputsWasNamedMap = false;
        try
        {
            if (hasInstances)
                inputTensors = ParseInstancesSchema(req.Instances!.Value, metadata);
            else
                (inputTensors, inputsWasNamedMap) = ParseInputsSchema(req.Inputs!.Value, metadata);
        }
        catch (Exception ex) when (ex is ArgumentException or FormatException or InvalidOperationException)
        {
            await WriteTfErrorAsync(ctx.Response, 400, ex.Message).ConfigureAwait(false);
            return;
        }

        ModelInferenceResult result;
        try
        {
            result = await registry.InferAsync(modelName, version, inputTensors, ctx.RequestAborted).ConfigureAwait(false);
        }
        catch (KeyNotFoundException ex)
        {
            await WriteTfErrorAsync(ctx.Response, 404, ex.Message).ConfigureAwait(false);
            return;
        }
        catch (InvalidOperationException ex)
        {
            await WriteTfErrorAsync(ctx.Response, 503, ex.Message).ConfigureAwait(false);
            return;
        }
        catch (Exception ex) when (ex is ArgumentException or FormatException)
        {
            await WriteTfErrorAsync(ctx.Response, 400, ex.Message).ConfigureAwait(false);
            return;
        }

        await WritePredictResponseAsync(ctx.Response, result.Outputs, isInstancesSchema: hasInstances, inputsWasNamedMap, ctx.RequestAborted).ConfigureAwait(false);
    }

    private static List<ModelTensor> ParseInstancesSchema(JsonElement instancesElement, ModelMetadata metadata)
    {
        if (instancesElement.ValueKind != JsonValueKind.Array)
            throw new ArgumentException("'instances' must be a JSON array.");

        int batchCount = instancesElement.GetArrayLength();
        if (batchCount == 0)
            throw new ArgumentException("'instances' array cannot be empty.");

        JsonElement first = instancesElement[0];
        var expectedTypes = BuildExpectedTypeMap(metadata);

        if (first.ValueKind == JsonValueKind.Object)
        {
            // Row-wise named input objects: [{"x": [...], "y": ...}, ...]
            var keys = new List<string>();
            foreach (var prop in first.EnumerateObject())
                keys.Add(prop.Name);

            var result = new List<ModelTensor>(keys.Count);
            foreach (string key in keys)
            {
                var perRow = new List<ModelTensor>(batchCount);
                expectedTypes.TryGetValue(key, out ModelDataType? expectedType);
                for (int i = 0; i < batchCount; i++)
                {
                    JsonElement row = instancesElement[i];
                    if (row.ValueKind != JsonValueKind.Object || !row.TryGetProperty(key, out JsonElement val))
                        throw new ArgumentException($"Instance at index {i} is missing required input '{key}'.");
                    perRow.Add(ModelTensorJsonCodec.ParseUntypedJsonTensor(key, val, expectedType));
                }
                result.Add(StackBatchTensors(key, perRow));
            }
            return result;
        }

        // Unnamed instances array: [[...], [...]] mapped to first input tensor
        string defaultInputName = metadata.Inputs.Count > 0 ? metadata.Inputs[0].Name : "inputs";
        expectedTypes.TryGetValue(defaultInputName, out ModelDataType? defaultType);
        ModelTensor singleTensor = ModelTensorJsonCodec.ParseUntypedJsonTensor(defaultInputName, instancesElement, defaultType);
        return [singleTensor];
    }

    private static (List<ModelTensor> Tensors, bool WasNamedMap) ParseInputsSchema(JsonElement inputsElement, ModelMetadata metadata)
    {
        var expectedTypes = BuildExpectedTypeMap(metadata);

        if (inputsElement.ValueKind == JsonValueKind.Object)
        {
            var tensors = new List<ModelTensor>();
            foreach (var prop in inputsElement.EnumerateObject())
            {
                expectedTypes.TryGetValue(prop.Name, out ModelDataType? expectedType);
                tensors.Add(ModelTensorJsonCodec.ParseUntypedJsonTensor(prop.Name, prop.Value, expectedType));
            }
            if (tensors.Count == 0)
                throw new ArgumentException("'inputs' object cannot be empty.");
            return (tensors, true);
        }

        string defaultInputName = metadata.Inputs.Count > 0 ? metadata.Inputs[0].Name : "inputs";
        expectedTypes.TryGetValue(defaultInputName, out ModelDataType? defaultType);
        return ([ModelTensorJsonCodec.ParseUntypedJsonTensor(defaultInputName, inputsElement, defaultType)], false);
    }

    private static ModelTensor StackBatchTensors(string name, List<ModelTensor> items)
    {
        int batchCount = items.Count;
        ModelTensor first = items[0];
        int[] firstShape = first.Shape;
        int[] stackedShape = new int[1 + firstShape.Length];
        stackedShape[0] = batchCount;
        firstShape.CopyTo(stackedShape, 1);

        if (first.DataType == ModelDataType.BYTES)
        {
            int perItem = checked((int)first.ElementCount);
            var combined = new ReadOnlyMemory<byte>[checked(batchCount * perItem)];
            for (int i = 0; i < batchCount; i++)
            {
                if (!items[i].ShapeSpan.SequenceEqual(firstShape))
                    throw new ArgumentException($"Inconsistent instance shape for input '{name}' at index {i}.");
                var elems = items[i].BytesElements;
                for (int j = 0; j < perItem; j++)
                    combined[i * perItem + j] = elems[j];
            }
            return ModelTensor.FromBytes(name, stackedShape, combined);
        }

        int rawSliceLen = first.RawData.Length;
        byte[] combinedRaw = new byte[checked(batchCount * rawSliceLen)];
        for (int i = 0; i < batchCount; i++)
        {
            if (!items[i].ShapeSpan.SequenceEqual(firstShape))
                throw new ArgumentException($"Inconsistent instance shape for input '{name}' at index {i}.");
            items[i].RawData.Span.CopyTo(combinedRaw.AsSpan(i * rawSliceLen));
        }
        return ModelTensor.FromRawBytes(name, first.DataType, stackedShape, combinedRaw);
    }

    private static Dictionary<string, ModelDataType?> BuildExpectedTypeMap(ModelMetadata metadata)
    {
        var map = new Dictionary<string, ModelDataType?>(StringComparer.Ordinal);
        foreach (var spec in metadata.Inputs)
            map[spec.Name] = spec.DataType;
        return map;
    }

    private static async ValueTask WritePredictResponseAsync(
        HttpResponse response,
        IReadOnlyList<ModelTensor> outputs,
        bool isInstancesSchema,
        bool inputsWasNamedMap,
        System.Threading.CancellationToken ct)
    {
        response.StatusCode = 200;
        response.ContentType = "application/json; charset=utf-8";

        var buffer = HttpResponse.RentJsonBuffer();
        try
        {
            using (var writer = new Utf8JsonWriter(buffer))
            {
                writer.WriteStartObject();
                if (isInstancesSchema)
                {
                    writer.WritePropertyName("predictions");
                    writer.WriteStartArray();
                    if (outputs.Count == 1)
                    {
                        ModelTensor single = outputs[0];
                        int batchSize = single.Rank > 0 ? single.ShapeSpan[0] : 1;
                        if (single.Rank == 0)
                        {
                            ModelTensorJsonCodec.WriteNestedArray(writer, single);
                        }
                        else
                        {
                            for (int i = 0; i < batchSize; i++)
                                ModelTensorJsonCodec.WriteBatchSlice(writer, single, i);
                        }
                    }
                    else if (outputs.Count > 1)
                    {
                        int batchSize = outputs[0].Rank > 0 ? outputs[0].ShapeSpan[0] : 1;
                        for (int i = 0; i < batchSize; i++)
                        {
                            writer.WriteStartObject();
                            for (int o = 0; o < outputs.Count; o++)
                            {
                                writer.WritePropertyName(outputs[o].Name);
                                if (outputs[o].Rank > 0 && i < outputs[o].ShapeSpan[0])
                                    ModelTensorJsonCodec.WriteBatchSlice(writer, outputs[o], i);
                                else
                                    ModelTensorJsonCodec.WriteNestedArray(writer, outputs[o]);
                            }
                            writer.WriteEndObject();
                        }
                    }
                    writer.WriteEndArray();
                }
                else
                {
                    writer.WritePropertyName("outputs");
                    if (outputs.Count == 1 && !inputsWasNamedMap)
                    {
                        ModelTensorJsonCodec.WriteNestedArray(writer, outputs[0]);
                    }
                    else
                    {
                        writer.WriteStartObject();
                        for (int o = 0; o < outputs.Count; o++)
                        {
                            writer.WritePropertyName(outputs[o].Name);
                            ModelTensorJsonCodec.WriteNestedArray(writer, outputs[o]);
                        }
                        writer.WriteEndObject();
                    }
                }
                writer.WriteEndObject();
            }

            await response.WriteBytesAsync(buffer.WrittenMemory, ct).ConfigureAwait(false);
        }
        finally
        {
            HttpResponse.ReturnJsonBuffer(buffer);
        }
    }

    private static TfTensorInfo ToTfTensorInfo(ModelTensorSpec spec)
    {
        var shape = new TfTensorShape { UnknownRank = false };
        for (int i = 0; i < spec.Shape.Length; i++)
            shape.Dim.Add(new TfTensorShapeDim { Size = spec.Shape[i].ToString() });

        return new TfTensorInfo
        {
            DType = spec.DataType.ToTensorFlowDType(),
            TensorShape = shape,
            Name = spec.Name
        };
    }

    private static async ValueTask WriteTfErrorAsync(HttpResponse response, int statusCode, string message)
    {
        response.StatusCode = statusCode;
        var err = new KServeErrorResponse { Error = message };
        await response.WriteJsonAsync(err, ModelServeJsonContext.Default.KServeErrorResponse).ConfigureAwait(false);
    }
}
