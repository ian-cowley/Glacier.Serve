namespace Glacier.Serve.Inference.Http;

using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;
using Glacier.Media;
using Glacier.Serve.Core;
using Glacier.Serve.Diagnostics;
using Glacier.Serve.Serialization;
using Glacier.Serve.Server;

/// <summary>
/// Native AOT OpenAI-compatible multimodal HTTP endpoints mapped onto <see cref="GlacierServeApp"/>:
/// <c>POST /v1/audio/speech</c>, <c>POST /v1/audio/transcriptions</c>,
/// <c>POST /v1/images/generations</c>, <c>POST /v1/videos/generations</c>,
/// <c>POST /v1/embeddings</c>, and <c>GET /v1/media/capabilities</c>.
/// </summary>
public static class OpenAiMediaEndpoints
{
    public static void MapOpenAiMediaEndpoints(this GlacierServeApp app, OpenAiMediaService service)
    {
        ArgumentNullException.ThrowIfNull(app);
        ArgumentNullException.ThrowIfNull(service);

        // 1. POST /v1/audio/speech
        app.MapPost("/v1/audio/speech", async ctx =>
        {
            OpenAiSpeechRequest? req = DeserializeBody(ctx.Request, ServeJsonContext.Default.OpenAiSpeechRequest);
            if (req == null)
            {
                await WriteErrorAsync(ctx.Response, 400, "Invalid JSON request body for /v1/audio/speech.", "invalid_request_error", ctx.RequestAborted);
                return;
            }

            await ExecuteEndpointAsync(ctx, app.IncludeExceptionDetailsInErrors, async () =>
            {
                MediaBinaryResponse res = await service.SynthesizeSpeechAsync(req, ctx.RequestAborted).ConfigureAwait(false);
                ctx.Response.StatusCode = res.StatusCode;
                ctx.Response.ContentType = res.ContentType;
                await ctx.Response.WriteBytesAsync(res.Payload, ctx.RequestAborted).ConfigureAwait(false);
            }).ConfigureAwait(false);
        });

        // 2. POST /v1/audio/transcriptions (multipart/form-data OR raw WAV/PCM)
        app.MapPost("/v1/audio/transcriptions", async ctx =>
        {
            await ExecuteEndpointAsync(ctx, app.IncludeExceptionDetailsInErrors, async () =>
            {
                if (ctx.Request.Body.IsEmpty)
                {
                    await WriteErrorAsync(ctx.Response, 400, "Request body must contain audio data (multipart/form-data or raw WAV/PCM).", "invalid_request_error", ctx.RequestAborted);
                    return;
                }

                string? contentType = ctx.Request.Header("Content-Type");
                ReadOnlyMemory<byte> audioBytes;
                string? fileName = null;
                string? fileContentType = contentType;
                string? language = ctx.Request.Query("language");
                string? responseFormat = ctx.Request.Query("response_format");
                int sampleRate = ParseSampleRateOrDefault(ctx.Request.Query("sample_rate"));

                if (!string.IsNullOrEmpty(contentType) &&
                    contentType.Contains("multipart/form-data", StringComparison.OrdinalIgnoreCase))
                {
                    string? boundary = ExtractMultipartBoundary(contentType);
                    if (string.IsNullOrEmpty(boundary))
                    {
                        await WriteErrorAsync(ctx.Response, 400, "Missing multipart/form-data boundary parameter.", "invalid_request_error", ctx.RequestAborted);
                        return;
                    }

                    MultipartFormParseResult parsed = ParseMultipartFormData(ctx.Request.Body, boundary);
                    if (parsed.FileBytes.IsEmpty)
                    {
                        await WriteErrorAsync(ctx.Response, 400, "Multipart request is missing required audio 'file' part.", "invalid_request_error", ctx.RequestAborted);
                        return;
                    }

                    audioBytes = parsed.FileBytes;
                    fileName = parsed.FileName;
                    fileContentType = parsed.FileContentType;
                    if (parsed.Fields.TryGetValue("language", out string? formLang) && !string.IsNullOrWhiteSpace(formLang))
                        language = formLang;
                    if (parsed.Fields.TryGetValue("response_format", out string? formFmt) && !string.IsNullOrWhiteSpace(formFmt))
                        responseFormat = formFmt;
                    if (parsed.Fields.TryGetValue("sample_rate", out string? formSr))
                        sampleRate = ParseSampleRateOrDefault(formSr, sampleRate);
                }
                else
                {
                    audioBytes = ctx.Request.Body;
                }

                MediaBinaryResponse res = await service.TranscribeAudioAsync(
                    audioBytes,
                    fileName,
                    fileContentType,
                    language,
                    responseFormat,
                    sampleRate,
                    ctx.RequestAborted).ConfigureAwait(false);

                ctx.Response.StatusCode = res.StatusCode;
                ctx.Response.ContentType = res.ContentType;
                await ctx.Response.WriteBytesAsync(res.Payload, ctx.RequestAborted).ConfigureAwait(false);
            }).ConfigureAwait(false);
        });

        // 3. POST /v1/images/generations
        app.MapPost("/v1/images/generations", async ctx =>
        {
            OpenAiImageGenerationRequest? req = DeserializeBody(ctx.Request, ServeJsonContext.Default.OpenAiImageGenerationRequest);
            if (req == null)
            {
                await WriteErrorAsync(ctx.Response, 400, "Invalid JSON request body for /v1/images/generations.", "invalid_request_error", ctx.RequestAborted);
                return;
            }

            await ExecuteEndpointAsync(ctx, app.IncludeExceptionDetailsInErrors, async () =>
            {
                MediaBinaryResponse res = await service.GenerateImagesAsync(req, ctx.RequestAborted).ConfigureAwait(false);
                ctx.Response.StatusCode = res.StatusCode;
                ctx.Response.ContentType = res.ContentType;
                await ctx.Response.WriteBytesAsync(res.Payload, ctx.RequestAborted).ConfigureAwait(false);
            }).ConfigureAwait(false);
        });

        // 4. POST /v1/videos/generations
        app.MapPost("/v1/videos/generations", async ctx =>
        {
            OpenAiVideoGenerationRequest? req = DeserializeBody(ctx.Request, ServeJsonContext.Default.OpenAiVideoGenerationRequest);
            if (req == null)
            {
                await WriteErrorAsync(ctx.Response, 400, "Invalid JSON request body for /v1/videos/generations.", "invalid_request_error", ctx.RequestAborted);
                return;
            }

            await ExecuteEndpointAsync(ctx, app.IncludeExceptionDetailsInErrors, async () =>
            {
                MediaBinaryResponse res = await service.GenerateVideoAsync(req, ctx.RequestAborted).ConfigureAwait(false);
                ctx.Response.StatusCode = res.StatusCode;
                ctx.Response.ContentType = res.ContentType;
                await ctx.Response.WriteBytesAsync(res.Payload, ctx.RequestAborted).ConfigureAwait(false);
            }).ConfigureAwait(false);
        });

        // 5. POST /v1/embeddings (text + multimodal image/audio + Matryoshka)
        app.MapPost("/v1/embeddings", async ctx =>
        {
            OpenAiEmbeddingRequest? req = DeserializeBody(ctx.Request, ServeJsonContext.Default.OpenAiEmbeddingRequest);
            if (req == null)
            {
                await WriteErrorAsync(ctx.Response, 400, "Invalid JSON request body for /v1/embeddings.", "invalid_request_error", ctx.RequestAborted);
                return;
            }

            await ExecuteEndpointAsync(ctx, app.IncludeExceptionDetailsInErrors, async () =>
            {
                OpenAiEmbeddingResponse res = await service.CreateEmbeddingsAsync(req, ctx.RequestAborted).ConfigureAwait(false);
                await ctx.Response.WriteJsonAsync(res, ServeJsonContext.Default.OpenAiEmbeddingResponse, ctx.RequestAborted).ConfigureAwait(false);
            }).ConfigureAwait(false);
        });

        // 6. GET /v1/media/capabilities
        app.MapGet("/v1/media/capabilities", async ctx =>
        {
            await ExecuteEndpointAsync(ctx, app.IncludeExceptionDetailsInErrors, async () =>
            {
                MediaCapabilitiesResponse caps = service.GetCapabilities();
                await ctx.Response.WriteJsonAsync(caps, ServeJsonContext.Default.MediaCapabilitiesResponse, ctx.RequestAborted).ConfigureAwait(false);
            }).ConfigureAwait(false);
        });
    }

    private static async Task ExecuteEndpointAsync(HttpContext ctx, bool includeExceptionDetails, Func<Task> action)
    {
        try
        {
            await action().ConfigureAwait(false);
        }
        catch (MediaServiceUnavailableException ex)
        {
            await WriteErrorAsync(ctx.Response, 503, ex.Message, "service_unavailable", ctx.RequestAborted).ConfigureAwait(false);
        }
        catch (ArgumentOutOfRangeException ex)
        {
            await WriteErrorAsync(ctx.Response, 400, ex.Message, "invalid_request_error", ctx.RequestAborted).ConfigureAwait(false);
        }
        catch (ArgumentException ex)
        {
            await WriteErrorAsync(ctx.Response, 400, ex.Message, "invalid_request_error", ctx.RequestAborted).ConfigureAwait(false);
        }
        catch (FormatException ex)
        {
            await WriteErrorAsync(ctx.Response, 400, ex.Message, "invalid_request_error", ctx.RequestAborted).ConfigureAwait(false);
        }
        catch (InvalidDataException ex)
        {
            await WriteErrorAsync(ctx.Response, 400, ex.Message, "invalid_request_error", ctx.RequestAborted).ConfigureAwait(false);
        }
        catch (NotSupportedException ex)
        {
            await WriteErrorAsync(ctx.Response, 501, ex.Message, "not_implemented", ctx.RequestAborted).ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is OperationCanceledException or IOException or SocketException)
        {
            // Client disconnected or aborted
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogWarning($"[Glacier.Serve] Unhandled error in OpenAI media endpoint: {ex.Message}", ex);
            string message = includeExceptionDetails ? ex.Message : "An internal server error occurred.";
            await WriteErrorAsync(ctx.Response, 500, message, "server_error", ctx.RequestAborted).ConfigureAwait(false);
        }
    }

    private static T? DeserializeBody<T>(HttpRequest request, System.Text.Json.Serialization.Metadata.JsonTypeInfo<T> typeInfo)
        where T : class
    {
        if (request.Body.IsEmpty) return null;
        try
        {
            return JsonSerializer.Deserialize(request.Body.Span, typeInfo);
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogDebug($"[Glacier.Serve] Failed to deserialize OpenAI media request body: {ex.Message}");
            return null;
        }
    }

    private static ValueTask WriteErrorAsync(
        HttpResponse response,
        int statusCode,
        string message,
        string errorType,
        System.Threading.CancellationToken ct)
    {
        if (response.HeadersSent)
            return ValueTask.CompletedTask;

        response.StatusCode = statusCode;
        var err = new ApiErrorResponse
        {
            Error = new ApiErrorDetail
            {
                Message = message,
                Type = errorType
            }
        };
        return response.WriteJsonAsync(err, ServeJsonContext.Default.ApiErrorResponse, ct);
    }

    private static int ParseSampleRateOrDefault(string? raw, int fallback = MediaRagInterop.EmbeddingAudioSampleRate)
    {
        if (!string.IsNullOrWhiteSpace(raw) &&
            int.TryParse(raw.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out int parsed) &&
            parsed > 0 && parsed <= 384_000)
        {
            return parsed;
        }
        return fallback;
    }

    // =========================================================================
    // Pure-C# Binary-Safe AOT multipart/form-data Parser
    // =========================================================================

    public sealed class MultipartFormParseResult
    {
        public ReadOnlyMemory<byte> FileBytes { get; set; } = ReadOnlyMemory<byte>.Empty;
        public string? FileName { get; set; }
        public string? FileContentType { get; set; }
        public Dictionary<string, string> Fields { get; } = new(StringComparer.OrdinalIgnoreCase);
    }

    public static string? ExtractMultipartBoundary(string contentType)
    {
        if (string.IsNullOrWhiteSpace(contentType))
            return null;

        ReadOnlySpan<char> span = contentType.AsSpan();
        while (!span.IsEmpty)
        {
            int semi = span.IndexOf(';');
            ReadOnlySpan<char> part = (semi >= 0 ? span[..semi] : span).Trim();
            span = semi >= 0 ? span[(semi + 1)..] : ReadOnlySpan<char>.Empty;

            if (part.StartsWith("boundary=", StringComparison.OrdinalIgnoreCase))
            {
                ReadOnlySpan<char> val = part["boundary=".Length..].Trim();
                if (val.Length >= 2 && val[0] == '"' && val[^1] == '"')
                    val = val[1..^1];
                return val.IsEmpty ? null : val.ToString();
            }
        }
        return null;
    }

    public static MultipartFormParseResult ParseMultipartFormData(ReadOnlyMemory<byte> body, string boundary)
    {
        var result = new MultipartFormParseResult();
        byte[] delimiter = Encoding.ASCII.GetBytes("--" + boundary);
        ReadOnlySpan<byte> span = body.Span;

        int pos = span.IndexOf(delimiter);
        if (pos < 0)
            return result;

        while (pos >= 0)
        {
            int partStart = pos + delimiter.Length;
            if (partStart + 1 < span.Length && span[partStart] == (byte)'-' && span[partStart + 1] == (byte)'-')
                break; // Closing boundary "--boundary--"

            // Skip CRLF or LF after boundary
            if (partStart + 1 < span.Length && span[partStart] == (byte)'\r' && span[partStart + 1] == (byte)'\n')
                partStart += 2;
            else if (partStart < span.Length && span[partStart] == (byte)'\n')
                partStart += 1;

            int nextRel = span[partStart..].IndexOf(delimiter);
            int nextPos = nextRel >= 0 ? partStart + nextRel : -1;
            int partEnd = nextPos >= 0 ? nextPos : span.Length;

            // Trim trailing CRLF / LF preceding the next boundary
            if (partEnd >= partStart + 2 && span[partEnd - 2] == (byte)'\r' && span[partEnd - 1] == (byte)'\n')
                partEnd -= 2;
            else if (partEnd >= partStart + 1 && span[partEnd - 1] == (byte)'\n')
                partEnd -= 1;

            if (partEnd > partStart)
            {
                ReadOnlySpan<byte> partSpan = span[partStart..partEnd];
                int headerEnd = partSpan.IndexOf("\r\n\r\n"u8);
                int sepLen = 4;
                if (headerEnd < 0)
                {
                    headerEnd = partSpan.IndexOf("\n\n"u8);
                    sepLen = 2;
                }

                if (headerEnd >= 0)
                {
                    string headerText = Encoding.UTF8.GetString(partSpan[..headerEnd]);
                    int payloadStart = partStart + headerEnd + sepLen;
                    int payloadLen = partEnd - payloadStart;

                    string? fieldName = null;
                    string? fileName = null;
                    string? partContentType = null;

                    foreach (string rawLine in headerText.Split('\n'))
                    {
                        string line = rawLine.Trim();
                        if (line.StartsWith("Content-Disposition:", StringComparison.OrdinalIgnoreCase))
                        {
                            ParseDispositionParams(line, out fieldName, out fileName);
                        }
                        else if (line.StartsWith("Content-Type:", StringComparison.OrdinalIgnoreCase))
                        {
                            partContentType = line["Content-Type:".Length..].Trim();
                        }
                    }

                    if (!string.IsNullOrEmpty(fileName) ||
                        string.Equals(fieldName, "file", StringComparison.OrdinalIgnoreCase))
                    {
                        result.FileBytes = body.Slice(payloadStart, payloadLen);
                        result.FileName = fileName;
                        result.FileContentType = partContentType;
                    }
                    else if (!string.IsNullOrEmpty(fieldName))
                    {
                        result.Fields[fieldName] = Encoding.UTF8.GetString(span.Slice(payloadStart, payloadLen)).Trim();
                    }
                }
            }

            pos = nextPos;
        }

        return result;
    }

    private static void ParseDispositionParams(string headerLine, out string? name, out string? fileName)
    {
        name = null;
        fileName = null;

        int idx = 0;
        while (idx < headerLine.Length)
        {
            int semi = headerLine.IndexOf(';', idx);
            string segment = (semi >= 0 ? headerLine[idx..semi] : headerLine[idx..]).Trim();
            idx = semi >= 0 ? semi + 1 : headerLine.Length;

            if (segment.StartsWith("name=", StringComparison.OrdinalIgnoreCase))
                name = UnquoteParam(segment["name=".Length..]);
            else if (segment.StartsWith("filename=", StringComparison.OrdinalIgnoreCase))
                fileName = UnquoteParam(segment["filename=".Length..]);
        }
    }

    private static string UnquoteParam(string val)
    {
        string trimmed = val.Trim();
        if (trimmed.Length >= 2 && trimmed[0] == '"' && trimmed[^1] == '"')
            return trimmed[1..^1];
        return trimmed;
    }
}
