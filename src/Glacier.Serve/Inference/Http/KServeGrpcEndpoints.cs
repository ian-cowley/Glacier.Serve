namespace Glacier.Serve.Inference.Http;

using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using Glacier.Serve.Core;
using Glacier.Serve.Models;
using Glacier.Serve.Server;

/// <summary>
/// KServe v2 <c>inference.GRPCInferenceService</c> endpoints over native <c>application/grpc</c> framing:
/// - POST /inference.GRPCInferenceService/ServerLive
/// - POST /inference.GRPCInferenceService/ServerReady
/// - POST /inference.GRPCInferenceService/ModelReady
/// - POST /inference.GRPCInferenceService/ModelInfer
/// </summary>
public static class KServeGrpcEndpoints
{
    private const int GrpcStatusOk = 0;
    private const int GrpcStatusInvalidArgument = 3;
    private const int GrpcStatusNotFound = 5;
    private const int GrpcStatusUnimplemented = 12;
    private const int GrpcStatusInternal = 13;
    private const int GrpcStatusUnavailable = 14;

    public static GlacierServeApp MapKServeGrpcEndpoints(this GlacierServeApp app, ModelRegistry registry)
    {
        ArgumentNullException.ThrowIfNull(app);
        ArgumentNullException.ThrowIfNull(registry);

        app.MapPost("/inference.GRPCInferenceService/ServerLive", async ctx =>
        {
            if (!TryValidateGrpcRequest(ctx, out _))
            {
                await WriteGrpcErrorAsync(ctx.Response, GrpcStatusInvalidArgument, "Invalid gRPC frame.").ConfigureAwait(false);
                return;
            }

            byte[] proto = KServeGrpcCodec.EncodeServerLiveResponse(registry.IsServerLive);
            await WriteGrpcOkAsync(ctx.Response, proto, ctx.RequestAborted).ConfigureAwait(false);
        });

        app.MapPost("/inference.GRPCInferenceService/ServerReady", async ctx =>
        {
            if (!TryValidateGrpcRequest(ctx, out _))
            {
                await WriteGrpcErrorAsync(ctx.Response, GrpcStatusInvalidArgument, "Invalid gRPC frame.").ConfigureAwait(false);
                return;
            }

            byte[] proto = KServeGrpcCodec.EncodeServerReadyResponse(registry.IsServerReady);
            await WriteGrpcOkAsync(ctx.Response, proto, ctx.RequestAborted).ConfigureAwait(false);
        });

        app.MapPost("/inference.GRPCInferenceService/ModelReady", async ctx =>
        {
            if (!TryValidateGrpcRequest(ctx, out ReadOnlySpan<byte> payload, out bool compressed))
            {
                await WriteGrpcErrorAsync(ctx.Response, GrpcStatusInvalidArgument, "Invalid gRPC frame.").ConfigureAwait(false);
                return;
            }
            if (compressed)
            {
                await WriteGrpcErrorAsync(ctx.Response, GrpcStatusUnimplemented, "gRPC compression is not supported.").ConfigureAwait(false);
                return;
            }

            KServeGrpcModelReadyRequest req;
            try
            {
                req = KServeGrpcCodec.DecodeModelReadyRequest(payload);
            }
            catch (FormatException ex)
            {
                await WriteGrpcErrorAsync(ctx.Response, GrpcStatusInvalidArgument, ex.Message).ConfigureAwait(false);
                return;
            }

            if (string.IsNullOrEmpty(req.Name))
            {
                await WriteGrpcErrorAsync(ctx.Response, GrpcStatusInvalidArgument, "Model name is required.").ConfigureAwait(false);
                return;
            }

            bool ready = registry.IsModelReady(req.Name, string.IsNullOrEmpty(req.Version) ? null : req.Version);
            byte[] proto = KServeGrpcCodec.EncodeModelReadyResponse(ready);
            await WriteGrpcOkAsync(ctx.Response, proto, ctx.RequestAborted).ConfigureAwait(false);
        });

        app.MapPost("/inference.GRPCInferenceService/ModelInfer", async ctx =>
        {
            if (!TryValidateGrpcRequest(ctx, out ReadOnlySpan<byte> payload, out bool compressed))
            {
                await WriteGrpcErrorAsync(ctx.Response, GrpcStatusInvalidArgument, "Invalid gRPC frame.").ConfigureAwait(false);
                return;
            }
            if (compressed)
            {
                await WriteGrpcErrorAsync(ctx.Response, GrpcStatusUnimplemented, "gRPC compression is not supported.").ConfigureAwait(false);
                return;
            }

            KServeGrpcInferRequest req;
            try
            {
                req = KServeGrpcCodec.DecodeModelInferRequest(payload);
            }
            catch (Exception ex) when (ex is FormatException or ArgumentException or OverflowException)
            {
                await WriteGrpcErrorAsync(ctx.Response, GrpcStatusInvalidArgument, ex.Message).ConfigureAwait(false);
                return;
            }

            if (string.IsNullOrEmpty(req.ModelName))
            {
                await WriteGrpcErrorAsync(ctx.Response, GrpcStatusInvalidArgument, "ModelName is required.").ConfigureAwait(false);
                return;
            }

            ModelInferenceResult result;
            try
            {
                string? targetVersion = string.IsNullOrEmpty(req.ModelVersion) ? null : req.ModelVersion;
                result = await registry.InferAsync(req.ModelName, targetVersion, req.Inputs, ctx.RequestAborted).ConfigureAwait(false);
            }
            catch (KeyNotFoundException ex)
            {
                await WriteGrpcErrorAsync(ctx.Response, GrpcStatusNotFound, ex.Message).ConfigureAwait(false);
                return;
            }
            catch (InvalidOperationException ex)
            {
                await WriteGrpcErrorAsync(ctx.Response, GrpcStatusUnavailable, ex.Message).ConfigureAwait(false);
                return;
            }
            catch (Exception ex) when (ex is ArgumentException or FormatException)
            {
                await WriteGrpcErrorAsync(ctx.Response, GrpcStatusInvalidArgument, ex.Message).ConfigureAwait(false);
                return;
            }
            catch (Exception ex)
            {
                string message = app.IncludeExceptionDetailsInErrors ? ex.Message : "Internal server error.";
                await WriteGrpcErrorAsync(ctx.Response, GrpcStatusInternal, message).ConfigureAwait(false);
                return;
            }

            IReadOnlyList<ModelTensor> outputs = result.Outputs;
            if (req.RequestedOutputNames.Count > 0)
            {
                var filtered = new List<ModelTensor>(req.RequestedOutputNames.Count);
                for (int i = 0; i < req.RequestedOutputNames.Count; i++)
                {
                    string outName = req.RequestedOutputNames[i];
                    for (int j = 0; j < outputs.Count; j++)
                    {
                        if (string.Equals(outputs[j].Name, outName, StringComparison.Ordinal))
                        {
                            filtered.Add(outputs[j]);
                            break;
                        }
                    }
                }
                if (filtered.Count > 0)
                    outputs = filtered;
            }

            bool useRawOutput = req.Parameters != null &&
                                req.Parameters.TryGetValue("binary_data_output", out var p) &&
                                p.BoolValue == true;

            var grpcResp = new KServeGrpcInferResponse(
                result.ModelName,
                result.ModelVersion,
                req.Id,
                outputs);

            byte[] proto = KServeGrpcCodec.EncodeModelInferResponse(grpcResp, useRawContents: useRawOutput);
            await WriteGrpcOkAsync(ctx.Response, proto, ctx.RequestAborted).ConfigureAwait(false);
        });

        return app;
    }

    public static GlacierServeApp MapModelServingEndpoints(this GlacierServeApp app, ModelRegistry registry)
    {
        app.MapTensorFlowServingEndpoints(registry);
        app.MapKServeEndpoints(registry);
        app.MapKServeGrpcEndpoints(registry);
        return app;
    }

    private static bool TryValidateGrpcRequest(HttpContext ctx, out ReadOnlySpan<byte> payload)
        => TryValidateGrpcRequest(ctx, out payload, out _);

    private static bool TryValidateGrpcRequest(HttpContext ctx, out ReadOnlySpan<byte> payload, out bool compressed)
    {
        payload = ReadOnlySpan<byte>.Empty;
        compressed = false;

        string? ct = ctx.Request.Header("Content-Type");
        if (!string.IsNullOrEmpty(ct) && !ct.StartsWith(KServeGrpcCodec.GrpcContentType, StringComparison.OrdinalIgnoreCase))
            return false;

        ReadOnlySpan<byte> body = ctx.Request.Body.Span;
        if (!KServeGrpcCodec.TryDeframeMessage(body, out compressed, out payload, out int consumed))
            return false;

        return consumed == body.Length;
    }

    private static async ValueTask WriteGrpcOkAsync(HttpResponse response, ReadOnlyMemory<byte> protobufPayload, System.Threading.CancellationToken ct)
    {
        response.StatusCode = 200;
        response.ContentType = KServeGrpcCodec.GrpcContentType;
        response.Headers["grpc-status"] = GrpcStatusOk.ToString();
        byte[] framed = KServeGrpcCodec.FrameMessage(protobufPayload.Span);
        await response.WriteBytesAsync(framed, ct).ConfigureAwait(false);
    }

    private static async ValueTask WriteGrpcErrorAsync(HttpResponse response, int grpcStatus, string message)
    {
        response.StatusCode = 200;
        response.ContentType = KServeGrpcCodec.GrpcContentType;
        response.Headers["grpc-status"] = grpcStatus.ToString();
        response.Headers["grpc-message"] = Uri.EscapeDataString(message.Replace('\r', ' ').Replace('\n', ' '));
        await response.WriteBytesAsync(ReadOnlyMemory<byte>.Empty).ConfigureAwait(false);
    }
}
