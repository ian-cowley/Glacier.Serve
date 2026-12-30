namespace Glacier.Serve.Inference.Http;

using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Inference.Embedding;
using Glacier.Media;
using Glacier.Media.Audio;
using Glacier.Media.Image;
using Glacier.Media.Image.Gguf;
using Glacier.Media.Video;
using Glacier.Media.Video.Ltx2;
using Glacier.Serve.Serialization;
using OpenAiSpeechRequest = Glacier.Serve.Serialization.OpenAiSpeechRequest;

/// <summary>
/// Raw 24-bit RGB image payload returned by a custom image generator callback in <see cref="OpenAiMediaService"/>.
/// </summary>
public sealed record GeneratedImagePayload(byte[] Rgb24, int Width, int Height, string? RevisedPrompt = null);

/// <summary>
/// Encoded binary or JSON HTTP payload produced by <see cref="OpenAiMediaService"/>.
/// </summary>
public sealed record MediaBinaryResponse(byte[] Payload, string ContentType, int StatusCode = 200);

/// <summary>
/// Thrown when an OpenAI media endpoint is invoked for a modality whose backend engine is not loaded.
/// </summary>
public sealed class MediaServiceUnavailableException : InvalidOperationException
{
    public MediaServiceUnavailableException(string message) : base(message)
    {
    }
}

/// <summary>
/// Configuration and backend engine attachments for <see cref="OpenAiMediaService"/>.
/// </summary>
public sealed class OpenAiMediaServiceOptions
{
    public ISpeechSynthesizer? SpeechSynthesizer { get; init; }
    public bool OwnsSynthesizer { get; init; } = true;
    public string TtsModelId { get; init; } = "kitten-tts";

    public ISpeechRecognizer? SpeechRecognizer { get; init; }
    public bool OwnsRecognizer { get; init; } = true;
    public string SttModelId { get; init; } = "whisper-1";

    public DiffusionGgufPipeline? ImagePipeline { get; init; }
    public bool OwnsImagePipeline { get; init; } = true;
    public string ImageModelId { get; init; } = "flux-schnell";
    public Func<OpenAiImageGenerationRequest, CancellationToken, Task<IReadOnlyList<GeneratedImagePayload>>>? CustomImageGenerator { get; init; }

    public VideoGenerationPipeline? VideoPipeline { get; init; }
    public bool OwnsVideoPipeline { get; init; } = true;
    public Ltx2GenerationPipeline? Ltx2VideoPipeline { get; init; }
    public bool OwnsLtx2VideoPipeline { get; init; } = true;
    public string VideoModelId { get; init; } = "wan-2.1";
    public Func<OpenAiVideoGenerationRequest, CancellationToken, Task<VideoGenerationResult>>? CustomVideoGenerator { get; init; }

    public EmbeddingGemma2Model? EmbeddingModel { get; init; }
    public bool OwnsEmbeddingModel { get; init; } = true;
    public string EmbeddingModelId { get; init; } = "embeddinggemma-2";

    public MediaDevicePreference PreferredDevice { get; init; } = MediaDevicePreference.Auto;

    /// <summary>
    /// Optional silicon topology probe override (defaults to <see cref="MediaStageOrchestrator.PlanForHardware"/>).
    /// </summary>
    public Func<MediaPlacementPlan>? PlacementProbe { get; init; }
}

/// <summary>
/// Unified Native AOT multimodal serving orchestrator backing OpenAI-compatible
/// Speech TTS, Audio Transcriptions (STT), Image Generation, Video Generation,
/// Multimodal Embeddings (text/image/audio), and heterogeneous hardware capability reporting.
/// </summary>
public sealed class OpenAiMediaService : IDisposable
{
    private readonly ISpeechSynthesizer? _synthesizer;
    private readonly bool _ownsSynthesizer;
    private readonly string _ttsModelId;

    private readonly ISpeechRecognizer? _recognizer;
    private readonly bool _ownsRecognizer;
    private readonly string _sttModelId;

    private readonly DiffusionGgufPipeline? _imagePipeline;
    private readonly bool _ownsImagePipeline;
    private readonly string _imageModelId;
    private readonly Func<OpenAiImageGenerationRequest, CancellationToken, Task<IReadOnlyList<GeneratedImagePayload>>>? _customImageGenerator;

    private readonly VideoGenerationPipeline? _videoPipeline;
    private readonly bool _ownsVideoPipeline;
    private readonly Ltx2GenerationPipeline? _ltx2VideoPipeline;
    private readonly bool _ownsLtx2VideoPipeline;
    private readonly string _videoModelId;
    private readonly Func<OpenAiVideoGenerationRequest, CancellationToken, Task<VideoGenerationResult>>? _customVideoGenerator;

    private readonly EmbeddingGemma2Model? _embeddingModel;
    private readonly bool _ownsEmbeddingModel;
    private readonly string _embeddingModelId;

    private readonly MediaDevicePreference _preferredDevice;
    private readonly Func<MediaPlacementPlan> _placementProbe;

    private readonly SemaphoreSlim _ttsLock = new(1, 1);
    private readonly SemaphoreSlim _sttLock = new(1, 1);
    private readonly SemaphoreSlim _imageLock = new(1, 1);
    private readonly SemaphoreSlim _videoLock = new(1, 1);
    private readonly SemaphoreSlim _embedLock = new(1, 1);

    private int _disposed;

    public OpenAiMediaService(OpenAiMediaServiceOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        _synthesizer = options.SpeechSynthesizer;
        _ownsSynthesizer = options.OwnsSynthesizer;
        _ttsModelId = string.IsNullOrWhiteSpace(options.TtsModelId) ? "kitten-tts" : options.TtsModelId.Trim();

        _recognizer = options.SpeechRecognizer;
        _ownsRecognizer = options.OwnsRecognizer;
        _sttModelId = string.IsNullOrWhiteSpace(options.SttModelId) ? "whisper-1" : options.SttModelId.Trim();

        _imagePipeline = options.ImagePipeline;
        _ownsImagePipeline = options.OwnsImagePipeline;
        _imageModelId = string.IsNullOrWhiteSpace(options.ImageModelId) ? "flux-schnell" : options.ImageModelId.Trim();
        _customImageGenerator = options.CustomImageGenerator;

        _videoPipeline = options.VideoPipeline;
        _ownsVideoPipeline = options.OwnsVideoPipeline;
        _ltx2VideoPipeline = options.Ltx2VideoPipeline;
        _ownsLtx2VideoPipeline = options.OwnsLtx2VideoPipeline;
        _videoModelId = string.IsNullOrWhiteSpace(options.VideoModelId)
            ? (_ltx2VideoPipeline != null ? "ltx-2" : "wan-2.1")
            : options.VideoModelId.Trim();
        _customVideoGenerator = options.CustomVideoGenerator;

        _embeddingModel = options.EmbeddingModel;
        _ownsEmbeddingModel = options.OwnsEmbeddingModel;
        _embeddingModelId = string.IsNullOrWhiteSpace(options.EmbeddingModelId) ? "embeddinggemma-2" : options.EmbeddingModelId.Trim();

        _preferredDevice = options.PreferredDevice;
        _placementProbe = options.PlacementProbe ?? (() => MediaStageOrchestrator.PlanForHardware());
    }

    public bool HasTts => _synthesizer != null;
    public bool HasStt => _recognizer != null;
    public bool HasImage => _customImageGenerator != null || _imagePipeline != null;
    public bool HasVideo => _customVideoGenerator != null || _ltx2VideoPipeline != null || _videoPipeline != null;
    public bool HasEmbeddings => _embeddingModel != null;
    public MediaDevicePreference PreferredDevice => _preferredDevice;

    /// <summary>
    /// Synthesizes speech for <c>POST /v1/audio/speech</c> in 16-bit WAV or raw 16-bit PCM format.
    /// </summary>
    public async Task<MediaBinaryResponse> SynthesizeSpeechAsync(
        OpenAiSpeechRequest request,
        CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(request);
        if (_synthesizer == null)
            throw new MediaServiceUnavailableException("No TTS speech synthesizer engine is loaded on this server.");
        if (string.IsNullOrWhiteSpace(request.Input))
            throw new ArgumentException("Field 'input' must be a non-empty text string.", nameof(request));

        string format = string.IsNullOrWhiteSpace(request.ResponseFormat)
            ? "wav"
            : request.ResponseFormat.Trim().ToLowerInvariant();
        if (format is not ("wav" or "pcm"))
            throw new ArgumentException($"Unsupported speech response_format '{request.ResponseFormat}'. Supported formats: 'wav', 'pcm'.", nameof(request));

        float speed = request.Speed ?? 1.0f;
        if (!float.IsFinite(speed) || speed <= 0.1f || speed > 4.0f)
            throw new ArgumentOutOfRangeException(nameof(request), "Speech 'speed' must be finite and within (0.1, 4.0].");

        float pitchScale = request.PitchScale ?? 1.0f;
        float energyScale = request.EnergyScale ?? 1.0f;
        if (!float.IsFinite(pitchScale) || pitchScale <= 0f)
            throw new ArgumentOutOfRangeException(nameof(request), "Speech 'pitch_scale' must be finite and positive.");
        if (!float.IsFinite(energyScale) || energyScale <= 0f)
            throw new ArgumentOutOfRangeException(nameof(request), "Speech 'energy_scale' must be finite and positive.");

        byte[]? refWav = null;
        if (!string.IsNullOrWhiteSpace(request.ReferenceAudioB64))
        {
            try
            {
                refWav = Convert.FromBase64String(request.ReferenceAudioB64.Trim());
            }
            catch (FormatException ex)
            {
                throw new ArgumentException("Field 'reference_audio_b64' is not valid base64.", nameof(request), ex);
            }
        }

        string voice = ResolveVoiceName(request.Voice, _synthesizer);
        var synthOptions = new TtsSynthesisOptions
        {
            Voice = voice,
            Speed = speed,
            PitchScale = pitchScale,
            EnergyScale = energyScale,
            Instructions = string.IsNullOrWhiteSpace(request.Instructions) ? null : request.Instructions.Trim(),
            Locale = string.IsNullOrWhiteSpace(request.Locale) ? null : request.Locale.Trim(),
            ReferenceAudioWav = refWav,
            ReferenceText = string.IsNullOrWhiteSpace(request.ReferenceText) ? null : request.ReferenceText.Trim()
        };

        await _ttsLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            float[] samples = await Task.Run(
                () => _synthesizer.Synthesize(request.Input, synthOptions),
                cancellationToken).ConfigureAwait(false);

            using var ms = new MemoryStream(checked(samples.Length * sizeof(short) + WavWriter.HeaderSize));
            if (format == "pcm")
            {
                WavWriter.WriteRawPcm16(ms, samples, channels: 1);
                return new MediaBinaryResponse(ms.ToArray(), $"audio/pcm; rate={_synthesizer.SampleRate}; channels=1; encoding=signed-int16");
            }

            WavWriter.WritePcm16(ms, samples, _synthesizer.SampleRate, channels: 1);
            return new MediaBinaryResponse(ms.ToArray(), "audio/wav");
        }
        finally
        {
            _ttsLock.Release();
        }
    }

    /// <summary>
    /// Transcribes WAV or raw 16-bit PCM audio for <c>POST /v1/audio/transcriptions</c> in
    /// <c>json</c>, <c>verbose_json</c>, <c>text</c>, <c>srt</c>, or <c>vtt</c> format.
    /// </summary>
    public async Task<MediaBinaryResponse> TranscribeAudioAsync(
        ReadOnlyMemory<byte> audioBytes,
        string? fileName = null,
        string? contentType = null,
        string? language = null,
        string? responseFormat = null,
        int rawSampleRate = MediaRagInterop.EmbeddingAudioSampleRate,
        CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();
        if (_recognizer == null)
            throw new MediaServiceUnavailableException("No STT speech recognizer engine is loaded on this server.");
        if (audioBytes.IsEmpty)
            throw new ArgumentException("Audio payload must not be empty.", nameof(audioBytes));

        string format = string.IsNullOrWhiteSpace(responseFormat)
            ? "json"
            : responseFormat.Trim().ToLowerInvariant();
        if (format is not ("json" or "verbose_json" or "text" or "srt" or "vtt"))
            throw new ArgumentException(
                $"Unsupported transcription response_format '{responseFormat}'. Supported: 'json', 'verbose_json', 'text', 'srt', 'vtt'.",
                nameof(responseFormat));

        float[] pcm16k = DecodeAudioPayloadTo16kMono(audioBytes.Span, fileName, contentType, rawSampleRate);
        if (pcm16k.Length == 0)
            throw new ArgumentException("Decoded audio stream contains zero samples.", nameof(audioBytes));

        TranscriptionResult result;
        await _sttLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            result = await _recognizer.TranscribeDetailedAsync(
                pcm16k,
                MediaRagInterop.EmbeddingAudioSampleRate,
                string.IsNullOrWhiteSpace(language) ? null : language.Trim(),
                cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            _sttLock.Release();
        }

        double durationSec = result.DurationSeconds ?? ((double)pcm16k.Length / MediaRagInterop.EmbeddingAudioSampleRate);

        return format switch
        {
            "json" => new MediaBinaryResponse(
                JsonSerializer.SerializeToUtf8Bytes(
                    new OpenAiTranscriptionResponse { Text = result.Text },
                    ServeJsonContext.Default.OpenAiTranscriptionResponse),
                "application/json; charset=utf-8"),

            "verbose_json" => new MediaBinaryResponse(
                JsonSerializer.SerializeToUtf8Bytes(
                    BuildVerboseTranscription(result, language, durationSec),
                    ServeJsonContext.Default.OpenAiVerboseTranscriptionResponse),
                "application/json; charset=utf-8"),

            "text" => new MediaBinaryResponse(
                Encoding.UTF8.GetBytes(result.Text),
                "text/plain; charset=utf-8"),

            "srt" => new MediaBinaryResponse(
                Encoding.UTF8.GetBytes(FormatSubtitlesSrt(result, durationSec)),
                "text/plain; charset=utf-8"),

            "vtt" => new MediaBinaryResponse(
                Encoding.UTF8.GetBytes(FormatSubtitlesVtt(result, durationSec)),
                "text/vtt; charset=utf-8"),

            _ => throw new ArgumentException($"Unsupported transcription response_format '{format}'.")
        };
    }

    /// <summary>
    /// Generates one or more images for <c>POST /v1/images/generations</c>, returning OpenAI <c>b64_json</c>
    /// JSON or direct binary <c>image/png</c> / <c>image/qoi</c> bytes.
    /// </summary>
    public async Task<MediaBinaryResponse> GenerateImagesAsync(
        OpenAiImageGenerationRequest request,
        CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(request);
        if (!HasImage)
            throw new MediaServiceUnavailableException("No image generation pipeline is loaded on this server.");
        if (string.IsNullOrWhiteSpace(request.Prompt))
            throw new ArgumentException("Field 'prompt' is required for image generation.", nameof(request));

        ParseImageSize(request.Size, out int width, out int height);
        int count = Math.Clamp(request.N ?? 1, 1, 4);
        string format = string.IsNullOrWhiteSpace(request.ResponseFormat)
            ? "b64_json"
            : request.ResponseFormat.Trim().ToLowerInvariant();
        if (format is not ("b64_json" or "png" or "qoi"))
            throw new ArgumentException(
                $"Unsupported image response_format '{request.ResponseFormat}'. Supported: 'b64_json', 'png', 'qoi'.",
                nameof(request));

        FlowSolverKind solver = ParseSolver(request.Solver, FlowSolverKind.Euler);
        FlowGuidanceMode guidanceMode = ParseGuidanceMode(request.GuidanceMode, FlowGuidanceMode.StandardCfg);
        float cfgScale = request.CfgScale ?? request.GuidanceScale ?? 3.5f;
        if (!float.IsFinite(cfgScale) || cfgScale < 0f)
            throw new ArgumentOutOfRangeException(nameof(request), cfgScale, "cfg_scale must be finite and non-negative.");
        int? steps = request.Steps.HasValue ? Math.Clamp(request.Steps.Value, 1, 200) : null;

        IReadOnlyList<GeneratedImagePayload> images;
        await _imageLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            if (_customImageGenerator != null)
            {
                images = await _customImageGenerator(request, cancellationToken).ConfigureAwait(false);
            }
            else
            {
                var list = new List<GeneratedImagePayload>(count);
                for (int idx = 0; idx < count; idx++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    int? itemSeed = request.Seed.HasValue ? unchecked(request.Seed.Value + idx) : null;
                    var opts = new FluxGenerationOptions
                    {
                        Width = width,
                        Height = height,
                        NumSteps = steps,
                        GuidanceScale = cfgScale,
                        Seed = itemSeed,
                        NegativePrompt = request.NegativePrompt,
                        Solver = solver,
                        GuidanceMode = guidanceMode,
                        UseDynamicTimeShift = true,
                        EvictDiTBeforeVaeDecode = true
                    };
                    ImageGenerationResult gen = await Task.Run(
                        () => _imagePipeline!.Generate(request.Prompt, opts),
                        cancellationToken).ConfigureAwait(false);
                    list.Add(new GeneratedImagePayload(gen.RgbPixels, gen.Width, gen.Height));
                }
                images = list;
            }
        }
        finally
        {
            _imageLock.Release();
        }

        if (images.Count == 0)
            throw new InvalidOperationException("Image generator produced zero images.");

        if (format == "png")
        {
            GeneratedImagePayload first = images[0];
            byte[] png = PngWriter.EncodePng24(first.Rgb24, first.Width, first.Height);
            return new MediaBinaryResponse(png, "image/png");
        }

        if (format == "qoi")
        {
            GeneratedImagePayload first = images[0];
            byte[] qoi = QoiCodec.Encode(first.Rgb24, first.Width, first.Height, channels: 3);
            return new MediaBinaryResponse(qoi, "image/qoi");
        }

        var response = new OpenAiImageGenerationResponse
        {
            Created = DateTimeOffset.UtcNow.ToUnixTimeSeconds(),
            Data = new List<OpenAiImageDataDto>(images.Count)
        };

        for (int i = 0; i < images.Count; i++)
        {
            GeneratedImagePayload img = images[i];
            byte[] png = PngWriter.EncodePng24(img.Rgb24, img.Width, img.Height);
            response.Data.Add(new OpenAiImageDataDto
            {
                B64Json = Convert.ToBase64String(png),
                Format = "png",
                Width = img.Width,
                Height = img.Height,
                RevisedPrompt = img.RevisedPrompt
            });
        }

        return new MediaBinaryResponse(
            JsonSerializer.SerializeToUtf8Bytes(response, ServeJsonContext.Default.OpenAiImageGenerationResponse),
            "application/json; charset=utf-8");
    }

    /// <summary>
    /// Generates a video clip for <c>POST /v1/videos/generations</c> (T2V, I2V, or FLF2V) and encodes it
    /// to <c>gif</c>, <c>apng</c>, <c>avi</c> (MJPEG), or <c>y4m</c>.
    /// </summary>
    public async Task<MediaBinaryResponse> GenerateVideoAsync(
        OpenAiVideoGenerationRequest request,
        CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(request);
        if (!HasVideo)
            throw new MediaServiceUnavailableException("No video generation pipeline is loaded on this server.");
        if (string.IsNullOrWhiteSpace(request.Prompt))
            throw new ArgumentException("Field 'prompt' is required for video generation.", nameof(request));

        int width = request.Width ?? 256;
        int height = request.Height ?? 256;
        int numFrames = request.NumFrames ?? 17;
        int fps = Math.Clamp(request.Fps ?? 16, 1, 120);
        int steps = Math.Clamp(request.Steps ?? 16, 1, 200);
        float cfgScale = request.CfgScale ?? 5.0f;

        if (width <= 0 || height <= 0 || numFrames <= 0)
            throw new ArgumentOutOfRangeException(nameof(request), "Video width, height, and num_frames must be positive.");
        if (width > 2048 || height > 2048 || numFrames > 256 || checked((long)width * height * numFrames) > 256_000_000L)
            throw new ArgumentOutOfRangeException(nameof(request), "Video dimensions or frame count exceed maximum allowed bounds (2048x2048, 256 frames, 256M total pixel-frames).");
        if (!float.IsFinite(cfgScale) || cfgScale < 0f)
            throw new ArgumentOutOfRangeException(nameof(request), cfgScale, "cfg_scale must be finite and non-negative.");
        float strength = request.Strength ?? 0.75f;
        if (!float.IsFinite(strength) || strength < 0f || strength > 1f)
            throw new ArgumentOutOfRangeException(nameof(request), strength, "strength must be finite and in [0.0, 1.0].");

        string format = string.IsNullOrWhiteSpace(request.Format)
            ? (_ltx2VideoPipeline != null ? "mp4" : "apng")
            : request.Format.Trim().ToLowerInvariant();
        if (format is not ("gif" or "apng" or "avi" or "y4m" or "mp4"))
            throw new ArgumentException(
                $"Unsupported video format '{request.Format}'. Supported: 'gif', 'apng', 'avi', 'y4m', 'mp4'.",
                nameof(request));

        string respFmt = string.IsNullOrWhiteSpace(request.ResponseFormat)
            ? "b64_json"
            : request.ResponseFormat.Trim().ToLowerInvariant();
        if (respFmt is not ("b64_json" or "binary" or "raw"))
            throw new ArgumentException(
                $"Unsupported video response_format '{request.ResponseFormat}'. Supported: 'b64_json', 'binary'.",
                nameof(request));

        FlowSolverKind solver = ParseSolver(request.Solver, FlowSolverKind.UniPc2M);
        FlowGuidanceMode guidanceMode = ParseGuidanceMode(request.GuidanceMode, FlowGuidanceMode.CfgZeroStar);
        CameraMotion motion = string.IsNullOrWhiteSpace(request.Motion)
            ? VideoGenerationPipeline.InferMotionFromPrompt(request.Prompt, CameraMotion.PanRight)
            : ParseCameraMotion(request.Motion);

        DecodedRgbImage? firstFrame = !string.IsNullOrWhiteSpace(request.FirstFrameB64)
            ? DecodeBase64Image(request.FirstFrameB64)
            : null;
        DecodedRgbImage? lastFrame = !string.IsNullOrWhiteSpace(request.LastFrameB64)
            ? DecodeBase64Image(request.LastFrameB64)
            : null;

        VideoGenerationResult result;
        await _videoLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            if (_customVideoGenerator != null)
            {
                result = await _customVideoGenerator(request, cancellationToken).ConfigureAwait(false);
            }
            else if (_ltx2VideoPipeline != null)
            {
                float durationSec = request.DurationSec is > 0f
                    ? request.DurationSec.Value
                    : (numFrames / (float)Math.Max(1, fps));
                var ltxOpts = new Ltx2GenerationOptions
                {
                    Width = width,
                    Height = height,
                    DurationSec = durationSec,
                    Fps = fps,
                    NumSteps = request.Steps ?? 8,
                    GuidanceScale = request.CfgScale ?? 1.0f,
                    Seed = request.Seed ?? 42,
                    Upscale2x = request.Upscale ?? false,
                    WeightPrecision = _ltx2VideoPipeline.WeightPrecision,
                    FirstFrameRgb = firstFrame?.Rgb24,
                    FirstFrameWidth = firstFrame?.Width ?? 0,
                    FirstFrameHeight = firstFrame?.Height ?? 0,
                    LastFrameRgb = lastFrame?.Rgb24,
                    LastFrameWidth = lastFrame?.Width ?? 0,
                    LastFrameHeight = lastFrame?.Height ?? 0,
                    ConditioningStrength = strength
                };
                result = await Task.Run(
                    () => _ltx2VideoPipeline.Generate(request.Prompt, ltxOpts),
                    cancellationToken).ConfigureAwait(false);
            }
            else
            {
                var opts = new VideoGenerationOptions
                {
                    Solver = solver,
                    GuidanceMode = guidanceMode,
                    NegativePrompt = string.IsNullOrWhiteSpace(request.NegativePrompt)
                        ? VideoGenerationOptions.DefaultNegativePrompt
                        : request.NegativePrompt,
                    Strength = strength,
                    EvictDiTBeforeVaeDecode = true
                };

                result = await Task.Run(() =>
                {
                    if (firstFrame.HasValue && lastFrame.HasValue)
                    {
                        return _videoPipeline!.GenerateFromFirstLastFrames(
                            firstFrame.Value.Rgb24, firstFrame.Value.Width, firstFrame.Value.Height,
                            lastFrame.Value.Rgb24, lastFrame.Value.Width, lastFrame.Value.Height,
                            request.Prompt, width, height, numFrames, fps, steps, motion, request.Seed, cfgScale, opts);
                    }
                    if (firstFrame.HasValue)
                    {
                        return _videoPipeline!.GenerateFromImage(
                            firstFrame.Value.Rgb24, firstFrame.Value.Width, firstFrame.Value.Height,
                            request.Prompt, width, height, numFrames, fps, steps, motion, request.Seed, cfgScale, opts);
                    }
                    return _videoPipeline!.Generate(
                        request.Prompt, width, height, numFrames, fps, steps, motion, request.Seed, cfgScale, opts);
                }, cancellationToken).ConfigureAwait(false);
            }
        }
        finally
        {
            _videoLock.Release();
        }

        (byte[] encodedBytes, string mimeType) = EncodeVideoContainer(result, format);

        if (respFmt is "binary" or "raw")
        {
            return new MediaBinaryResponse(encodedBytes, mimeType);
        }

        string? audioB64 = null;
        if (result.HasAudio)
        {
            using var wavMs = new MemoryStream(checked(result.AudioSamples!.Length * sizeof(short) + WavWriter.HeaderSize));
            WavWriter.WritePcm16(wavMs, result.AudioSamples, result.AudioSampleRate, (short)result.AudioChannels);
            audioB64 = Convert.ToBase64String(wavMs.ToArray());
        }

        var dto = new OpenAiVideoGenerationResponse
        {
            Created = DateTimeOffset.UtcNow.ToUnixTimeSeconds(),
            Format = format,
            MimeType = mimeType,
            Width = result.Width,
            Height = result.Height,
            NumFrames = result.NumFrames,
            Fps = result.Fps,
            ElapsedMs = result.ElapsedMilliseconds,
            B64Json = Convert.ToBase64String(encodedBytes),
            HasAudio = result.HasAudio ? true : null,
            AudioB64 = audioB64,
            AudioSampleRate = result.HasAudio ? result.AudioSampleRate : null,
            AudioChannels = result.HasAudio ? result.AudioChannels : null
        };

        return new MediaBinaryResponse(
            JsonSerializer.SerializeToUtf8Bytes(dto, ServeJsonContext.Default.OpenAiVideoGenerationResponse),
            "application/json; charset=utf-8");
    }

    /// <summary>
    /// Computes L2-normalized dense embeddings for <c>POST /v1/embeddings</c> supporting text strings,
    /// <c>data:image/*;base64,...</c> / <c>data:audio/*;base64,...</c> URIs, multimodal objects,
    /// mixed batch arrays, and Matryoshka dimensionality truncation (<c>768 | 512 | 256 | 128</c>).
    /// </summary>
    public async Task<OpenAiEmbeddingResponse> CreateEmbeddingsAsync(
        OpenAiEmbeddingRequest request,
        CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(request);
        if (_embeddingModel == null)
            throw new MediaServiceUnavailableException("No EmbeddingGemma 2 model is loaded on this server.");

        int dims = ValidateMatryoshkaDimensions(request.Dimensions, _embeddingModel.EmbeddingDimension);
        List<EmbeddingInputItem> items = ParseEmbeddingInputs(request);
        if (items.Count == 0)
            throw new ArgumentException("At least one text, image, or audio input is required for /v1/embeddings.", nameof(request));

        var dataList = new List<OpenAiEmbeddingDataDto>(items.Count);
        int estimatedTokens = 0;

        await _embedLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            for (int i = 0; i < items.Count; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                EmbeddingInputItem item = items[i];
                float[] vec;

                switch (item.Modality)
                {
                    case "image":
                    {
                        if (!_embeddingModel.SupportsImages)
                            throw new MediaServiceUnavailableException("Vision multimodal projector (mmproj) is not attached to EmbeddingGemma 2.");
                        DecodedRgbImage img = DecodeBase64Image(item.Payload, item.FormatHint);
                        vec = await Task.Run(
                            () => _embeddingModel.EmbedImage(img.Rgb24, img.Width, img.Height, dims),
                            cancellationToken).ConfigureAwait(false);
                        estimatedTokens += 280;
                        break;
                    }

                    case "audio":
                    {
                        if (!_embeddingModel.SupportsAudio)
                            throw new MediaServiceUnavailableException("Audio multimodal projector (mmproj) is not attached to EmbeddingGemma 2.");
                        byte[] rawAudio = DecodeBase64Payload(item.Payload, out string? mime);
                        float[] pcm16k = DecodeAudioPayloadTo16kMono(rawAudio, item.FormatHint, mime, item.SampleRate);
                        vec = await Task.Run(
                            () => _embeddingModel.EmbedAudio(pcm16k, dims),
                            cancellationToken).ConfigureAwait(false);
                        estimatedTokens += Math.Max(1, pcm16k.Length / 1600);
                        break;
                    }

                    default:
                    {
                        string text = item.Payload;
                        vec = await Task.Run(
                            () => _embeddingModel.Embed(text, dims),
                            cancellationToken).ConfigureAwait(false);
                        estimatedTokens += Math.Max(1, (text.Length + 3) / 4);
                        break;
                    }
                }

                dataList.Add(new OpenAiEmbeddingDataDto
                {
                    Object = "embedding",
                    Index = i,
                    Embedding = vec,
                    Modality = item.Modality
                });
            }
        }
        finally
        {
            _embedLock.Release();
        }

        return new OpenAiEmbeddingResponse
        {
            Object = "list",
            Model = string.IsNullOrWhiteSpace(request.Model) ? _embeddingModelId : request.Model.Trim(),
            Data = dataList,
            Usage = new OpenAiEmbeddingUsageDto
            {
                PromptTokens = estimatedTokens,
                TotalTokens = estimatedTokens
            }
        };
    }

    /// <summary>
    /// Probes heterogeneous silicon topology (NVIDIA CUDA dGPU + AMD ROCm/HIP UMA iGPU + CPU),
    /// VRAM headroom, and loaded multimodal engines for <c>GET /v1/media/capabilities</c>.
    /// </summary>
    public MediaCapabilitiesResponse GetCapabilities()
    {
        ThrowIfDisposed();
        MediaPlacementPlan plan = _placementProbe();

        List<int>? supportedDims = null;
        if (_embeddingModel != null)
        {
            supportedDims = new List<int>(EmbeddingGemma2Model.MatryoshkaDimensions.Length);
            foreach (int d in EmbeddingGemma2Model.MatryoshkaDimensions)
                supportedDims.Add(d);
        }

        return new MediaCapabilitiesResponse
        {
            Topology = plan.Topology.ToString(),
            DitDevice = plan.DitDevice.ToString(),
            VaeDevice = plan.VaeDevice.ToString(),
            TextEncoderDevice = plan.TextEncoderDevice.ToString(),
            SupportsConcurrentStageOverlap = plan.SupportsConcurrentStageOverlap,
            RequiresDitEvictionBeforeVae = plan.RequiresDitEvictionBeforeVae,
            RecommendAsyncBlockStreaming = plan.RecommendAsyncBlockStreaming,
            Rationale = plan.Rationale,
            PrimaryGpu = ToDeviceDto(plan.PrimaryGpu),
            SecondaryGpu = ToDeviceDto(plan.SecondaryGpu),
            Engines = new MediaLoadedEnginesDto
            {
                TtsLoaded = _synthesizer != null,
                TtsModel = _synthesizer != null ? _ttsModelId : null,
                TtsBackend = _synthesizer?.ActiveBackend,
                TtsNeural = _synthesizer?.IsNeural ?? false,
                TtsSampleRate = _synthesizer?.SampleRate,
                TtsVoices = _synthesizer != null ? _synthesizer.AvailableVoices.OrderBy(v => v, StringComparer.OrdinalIgnoreCase).ToList() : null,

                SttLoaded = _recognizer != null,
                SttModel = _recognizer != null ? _sttModelId : null,
                SttBackend = _recognizer?.ActiveBackend,
                SttLocal = _recognizer?.SupportsLocalDecoding ?? false,

                ImageLoaded = HasImage,
                ImageModel = HasImage ? _imageModelId : null,
                ImageBackend = _imagePipeline != null ? _imagePipeline.ActiveBackend : (_customImageGenerator != null ? "CustomProvider" : null),

                VideoLoaded = HasVideo,
                VideoModel = HasVideo ? _videoModelId : null,
                VideoBackend = _ltx2VideoPipeline != null
                    ? _ltx2VideoPipeline.ActiveBackend
                    : (_videoPipeline != null ? _videoPipeline.ActiveBackend : (_customVideoGenerator != null ? "CustomProvider" : null)),
                VideoHasAudio = _ltx2VideoPipeline != null ? true : null,

                EmbeddingsLoaded = _embeddingModel != null,
                EmbeddingsModel = _embeddingModel != null ? _embeddingModelId : null,
                EmbeddingsBackend = _embeddingModel?.BackendName,
                EmbeddingsDimensions = _embeddingModel?.EmbeddingDimension,
                EmbeddingsSupportsImages = _embeddingModel?.SupportsImages ?? false,
                EmbeddingsSupportsAudio = _embeddingModel?.SupportsAudio ?? false,
                EmbeddingsSupportedDimensions = supportedDims
            }
        };
    }

    // =========================================================================
    // Shared Parsing & Formatting Helpers
    // =========================================================================

    public static FlowSolverKind ParseSolver(string? value, FlowSolverKind fallback = FlowSolverKind.Euler)
    {
        if (string.IsNullOrWhiteSpace(value)) return fallback;
        string normalized = value.Trim().ToLowerInvariant().Replace("-", "", StringComparison.Ordinal).Replace("_", "", StringComparison.Ordinal);
        return normalized switch
        {
            "euler" => FlowSolverKind.Euler,
            "heun" or "rk2heun" => FlowSolverKind.Heun,
            "midpoint" or "rk2" => FlowSolverKind.Midpoint,
            "dpm++2m" or "dpmpp2m" or "dpmsolverplusplus2m" or "dpm2m" => FlowSolverKind.DpmSolverPlusPlus2M,
            "unipc" or "unipc2m" => FlowSolverKind.UniPc2M,
            _ => throw new ArgumentException(
                $"Unknown ODE solver '{value}'. Valid values: euler, heun, midpoint, dpm++2m, unipc2m.",
                nameof(value))
        };
    }

    public static FlowGuidanceMode ParseGuidanceMode(string? value, FlowGuidanceMode fallback = FlowGuidanceMode.StandardCfg)
    {
        if (string.IsNullOrWhiteSpace(value)) return fallback;
        string normalized = value.Trim().ToLowerInvariant().Replace("-", "", StringComparison.Ordinal).Replace("_", "", StringComparison.Ordinal);
        return normalized switch
        {
            "standard" or "standardcfg" or "cfg" => FlowGuidanceMode.StandardCfg,
            "cfgzerostar" or "cfgzero" or "cfg0" or "cfg0*" or "cfgzero*" => FlowGuidanceMode.CfgZeroStar,
            "apg" or "adaptiveprojectedguidance" => FlowGuidanceMode.AdaptiveProjectedGuidance,
            _ => throw new ArgumentException(
                $"Unknown guidance_mode '{value}'. Valid values: standard, cfg_zero_star, apg.",
                nameof(value))
        };
    }

    public static CameraMotion ParseCameraMotion(string? value, CameraMotion fallback = CameraMotion.PanRight)
    {
        if (string.IsNullOrWhiteSpace(value)) return fallback;
        string normalized = value.Trim().ToLowerInvariant().Replace("-", "", StringComparison.Ordinal).Replace("_", "", StringComparison.Ordinal);
        return normalized switch
        {
            "panleft" => CameraMotion.PanLeft,
            "panright" => CameraMotion.PanRight,
            "tiltup" => CameraMotion.TiltUp,
            "tiltdown" => CameraMotion.TiltDown,
            "zoomin" => CameraMotion.ZoomIn,
            "zoomout" => CameraMotion.ZoomOut,
            "orbit" => CameraMotion.Orbit,
            "fluid" or "dynamic" or "dynamicfluid" => CameraMotion.DynamicFluid,
            "static" => CameraMotion.Static,
            _ => fallback
        };
    }

    public static MediaDevicePreference ParseDevicePreference(string? value)
    {
        if (string.IsNullOrWhiteSpace(value)) return MediaDevicePreference.Auto;
        return value.Trim().ToLowerInvariant() switch
        {
            "auto" => MediaDevicePreference.Auto,
            "cuda" or "nvidia" => MediaDevicePreference.Cuda,
            "hip" or "rocm" or "amd" => MediaDevicePreference.Hip,
            "cpu" => MediaDevicePreference.Cpu,
            _ => throw new ArgumentException(
                $"Unknown media device '{value}'. Valid values: auto, cuda, hip, cpu.",
                nameof(value))
        };
    }

    public static void ParseImageSize(string? size, out int width, out int height)
    {
        if (string.IsNullOrWhiteSpace(size))
        {
            width = 512;
            height = 512;
            return;
        }

        string trimmed = size.Trim();
        int sep = trimmed.IndexOfAny(['x', 'X']);
        if (sep <= 0 || sep >= trimmed.Length - 1 ||
            !int.TryParse(trimmed[..sep], NumberStyles.Integer, CultureInfo.InvariantCulture, out width) ||
            !int.TryParse(trimmed[(sep + 1)..], NumberStyles.Integer, CultureInfo.InvariantCulture, out height) ||
            width <= 0 || height <= 0 || width > 4096 || height > 4096)
        {
            throw new ArgumentException($"Invalid image size '{size}'. Expected '<width>x<height>' (e.g. '512x512').", nameof(size));
        }
    }

    private static string ResolveVoiceName(string? requestedVoice, ISpeechSynthesizer synth)
    {
        if (!string.IsNullOrWhiteSpace(requestedVoice))
            return requestedVoice.Trim();

        foreach (string v in synth.AvailableVoices)
        {
            if (string.Equals(v, "bella", StringComparison.OrdinalIgnoreCase))
                return v;
        }
        foreach (string v in synth.AvailableVoices)
            return v;

        return "bella";
    }

    private static float[] DecodeAudioPayloadTo16kMono(
        ReadOnlySpan<byte> audioBytes,
        string? fileName,
        string? contentType,
        int rawSampleRate)
    {
        // Auto-detect RIFF WAVE container
        if (audioBytes.Length >= 12 &&
            audioBytes[0] == (byte)'R' && audioBytes[1] == (byte)'I' && audioBytes[2] == (byte)'F' && audioBytes[3] == (byte)'F' &&
            audioBytes[8] == (byte)'W' && audioBytes[9] == (byte)'A' && audioBytes[10] == (byte)'V' && audioBytes[11] == (byte)'E')
        {
            return MediaRagInterop.DecodeWavTo16kMono(audioBytes).Pcm16kMono;
        }

        bool looksPcm =
            (contentType != null && (contentType.Contains("pcm", StringComparison.OrdinalIgnoreCase) || contentType.Contains("l16", StringComparison.OrdinalIgnoreCase) || contentType.Contains("octet-stream", StringComparison.OrdinalIgnoreCase))) ||
            (fileName != null && (fileName.EndsWith(".pcm", StringComparison.OrdinalIgnoreCase) || fileName.EndsWith(".raw", StringComparison.OrdinalIgnoreCase)));

        if (!looksPcm)
        {
            // Try WAV decoder anyway to surface clear RIFF error if corrupt WAV was submitted
            if (fileName != null && fileName.EndsWith(".wav", StringComparison.OrdinalIgnoreCase))
                return MediaRagInterop.DecodeWavTo16kMono(audioBytes).Pcm16kMono;
        }

        if ((audioBytes.Length & 1) != 0)
            throw new ArgumentException("Raw 16-bit PCM audio byte length must be even.");

        int sampleCount = audioBytes.Length / 2;
        float[] samples = new float[sampleCount];
        for (int i = 0; i < sampleCount; i++)
        {
            short s = BinaryPrimitives.ReadInt16LittleEndian(audioBytes.Slice(i * 2, 2));
            samples[i] = s / 32768.0f;
        }

        int srcRate = rawSampleRate > 0 ? rawSampleRate : MediaRagInterop.EmbeddingAudioSampleRate;
        return MediaRagInterop.PreparePcm16kMono(samples, srcRate);
    }

    private static DecodedRgbImage DecodeBase64Image(string base64OrDataUri, string? formatHint = null)
    {
        byte[] bytes = DecodeBase64Payload(base64OrDataUri, out string? mime);
        string? hint = formatHint ?? MimeToFormatHint(mime);
        return MediaRagInterop.DecodeImageToRgb24(bytes, hint);
    }

    private static byte[] DecodeBase64Payload(string base64OrDataUri, out string? mimeType)
    {
        mimeType = null;
        string trimmed = base64OrDataUri.Trim();
        if (trimmed.StartsWith("data:", StringComparison.OrdinalIgnoreCase))
        {
            int comma = trimmed.IndexOf(',');
            if (comma < 0)
                throw new ArgumentException("Malformed data URI payload (missing comma delimiter).");

            string header = trimmed[5..comma];
            int semi = header.IndexOf(';');
            mimeType = semi >= 0 ? header[..semi].Trim() : header.Trim();
            trimmed = trimmed[(comma + 1)..];
        }

        try
        {
            return Convert.FromBase64String(trimmed);
        }
        catch (FormatException ex)
        {
            throw new ArgumentException($"Invalid Base64 media payload: {ex.Message}", ex);
        }
    }

    private static string? MimeToFormatHint(string? mime)
    {
        if (string.IsNullOrWhiteSpace(mime)) return null;
        string m = mime.Trim().ToLowerInvariant();
        if (m.Contains("png", StringComparison.Ordinal)) return ".png";
        if (m.Contains("jpeg", StringComparison.Ordinal) || m.Contains("jpg", StringComparison.Ordinal)) return ".jpg";
        if (m.Contains("bmp", StringComparison.Ordinal)) return ".bmp";
        if (m.Contains("qoi", StringComparison.Ordinal)) return ".qoi";
        if (m.Contains("wav", StringComparison.Ordinal)) return ".wav";
        if (m.Contains("pcm", StringComparison.Ordinal) || m.Contains("l16", StringComparison.Ordinal)) return ".pcm";
        return null;
    }

    private static (byte[] Bytes, string MimeType) EncodeVideoContainer(VideoGenerationResult result, string format)
    {
        switch (format)
        {
            case "mp4":
                return (Mp4Muxer.EncodeMjpegMp4(result.Frames, result.Width, result.Height, result.Fps), "video/mp4");

            case "gif":
                return (GifWriter.EncodeGif(result.Frames, result.Width, result.Height, result.Fps, GifEncodingOptions.HighCompression), "image/gif");

            case "y4m":
            {
                using var ms = new MemoryStream();
                Y4mWriter.WriteY4m(ms, result.Frames, result.Width, result.Height, result.Fps);
                return (ms.ToArray(), "video/x-raw-yuv");
            }

            case "apng":
            {
                string tmp = Path.Combine(Path.GetTempPath(), $"glacier_serve_{Guid.NewGuid():N}.apng");
                try
                {
                    ApngWriter.SaveApng(tmp, result.Frames, result.Width, result.Height, result.Fps, adaptiveFiltering: true);
                    return (File.ReadAllBytes(tmp), "image/apng");
                }
                finally
                {
                    TryDeleteTempFile(tmp);
                }
            }

            case "avi":
            {
                string tmp = Path.Combine(Path.GetTempPath(), $"glacier_serve_{Guid.NewGuid():N}.avi");
                try
                {
                    AviWriter.SaveMjpegAvi(tmp, result.Frames, result.Width, result.Height, result.Fps);
                    return (File.ReadAllBytes(tmp), "video/x-msvideo");
                }
                finally
                {
                    TryDeleteTempFile(tmp);
                }
            }

            default:
                throw new ArgumentException($"Unsupported video format '{format}'.", nameof(format));
        }
    }

    private static void TryDeleteTempFile(string path)
    {
        try
        {
            if (File.Exists(path)) File.Delete(path);
        }
        catch
        {
            // Best-effort cleanup
        }
    }

    private static int ValidateMatryoshkaDimensions(int? requested, int nativeDim)
    {
        if (!requested.HasValue || requested.Value == 0)
            return nativeDim;

        int dims = requested.Value;
        foreach (int supported in EmbeddingGemma2Model.MatryoshkaDimensions)
        {
            if (dims == supported)
                return dims;
        }

        throw new ArgumentOutOfRangeException(
            nameof(requested),
            $"Unsupported Matryoshka dimensions '{dims}'. Supported values: 768, 512, 256, 128.");
    }

    private readonly record struct EmbeddingInputItem(string Modality, string Payload, string? FormatHint = null, int SampleRate = MediaRagInterop.EmbeddingAudioSampleRate);

    private static List<EmbeddingInputItem> ParseEmbeddingInputs(OpenAiEmbeddingRequest request)
    {
        var list = new List<EmbeddingInputItem>();

        if (request.Input.HasValue && request.Input.Value.ValueKind != JsonValueKind.Null && request.Input.Value.ValueKind != JsonValueKind.Undefined)
        {
            JsonElement el = request.Input.Value;
            if (el.ValueKind == JsonValueKind.Array)
            {
                foreach (JsonElement item in el.EnumerateArray())
                    AppendEmbeddingElement(item, list);
            }
            else
            {
                AppendEmbeddingElement(el, list);
            }
        }

        if (!string.IsNullOrWhiteSpace(request.Image))
            list.Add(new EmbeddingInputItem("image", request.Image));
        if (!string.IsNullOrWhiteSpace(request.Audio))
            list.Add(new EmbeddingInputItem("audio", request.Audio));

        return list;
    }

    private static void AppendEmbeddingElement(JsonElement el, List<EmbeddingInputItem> list)
    {
        if (el.ValueKind == JsonValueKind.String)
        {
            string s = el.GetString() ?? string.Empty;
            if (s.StartsWith("data:image/", StringComparison.OrdinalIgnoreCase))
            {
                list.Add(new EmbeddingInputItem("image", s));
            }
            else if (s.StartsWith("data:audio/", StringComparison.OrdinalIgnoreCase))
            {
                list.Add(new EmbeddingInputItem("audio", s));
            }
            else
            {
                list.Add(new EmbeddingInputItem("text", s));
            }
            return;
        }

        if (el.ValueKind == JsonValueKind.Object)
        {
            string? explicitType = el.TryGetProperty("type", out JsonElement tEl) && tEl.ValueKind == JsonValueKind.String
                ? tEl.GetString()?.Trim().ToLowerInvariant()
                : null;
            string? formatHint = el.TryGetProperty("format", out JsonElement fEl) && fEl.ValueKind == JsonValueKind.String
                ? fEl.GetString()
                : (el.TryGetProperty("mime_type", out JsonElement mEl) && mEl.ValueKind == JsonValueKind.String ? MimeToFormatHint(mEl.GetString()) : null);
            int sampleRate = el.TryGetProperty("sample_rate", out JsonElement srEl) && srEl.TryGetInt32(out int parsedSr) && parsedSr > 0
                ? parsedSr
                : MediaRagInterop.EmbeddingAudioSampleRate;

            if (explicitType == "image" || explicitType == "image_url" ||
                el.TryGetProperty("image", out _) || el.TryGetProperty("image_base64", out _) || el.TryGetProperty("image_url", out _))
            {
                string? b64 = TryReadStringProperty(el, "image")
                    ?? TryReadStringProperty(el, "image_base64")
                    ?? TryReadStringProperty(el, "b64")
                    ?? TryReadStringProperty(el, "data");
                if (b64 == null && el.TryGetProperty("image_url", out JsonElement urlObj))
                {
                    b64 = urlObj.ValueKind == JsonValueKind.String
                        ? urlObj.GetString()
                        : TryReadStringProperty(urlObj, "url");
                }
                if (string.IsNullOrWhiteSpace(b64))
                    throw new ArgumentException("Multimodal image embedding item is missing base64 image data.");
                list.Add(new EmbeddingInputItem("image", b64, formatHint));
                return;
            }

            if (explicitType == "audio" || explicitType == "input_audio" ||
                el.TryGetProperty("audio", out _) || el.TryGetProperty("audio_base64", out _) || el.TryGetProperty("input_audio", out _))
            {
                string? b64 = TryReadStringProperty(el, "audio")
                    ?? TryReadStringProperty(el, "audio_base64")
                    ?? TryReadStringProperty(el, "b64")
                    ?? TryReadStringProperty(el, "data");
                if (b64 == null && el.TryGetProperty("input_audio", out JsonElement audioObj))
                {
                    b64 = audioObj.ValueKind == JsonValueKind.String
                        ? audioObj.GetString()
                        : TryReadStringProperty(audioObj, "data");
                }
                if (string.IsNullOrWhiteSpace(b64))
                    throw new ArgumentException("Multimodal audio embedding item is missing base64 audio data.");
                list.Add(new EmbeddingInputItem("audio", b64, formatHint, sampleRate));
                return;
            }

            string? text = TryReadStringProperty(el, "text") ?? TryReadStringProperty(el, "input");
            if (text != null)
            {
                list.Add(new EmbeddingInputItem("text", text));
                return;
            }

            throw new ArgumentException("Unrecognized multimodal object inside /v1/embeddings 'input'. Expected text, image, or audio fields.");
        }

        throw new ArgumentException($"Unsupported JSON token '{el.ValueKind}' inside /v1/embeddings 'input'.");
    }

    private static string? TryReadStringProperty(JsonElement obj, string propertyName)
    {
        if (obj.ValueKind == JsonValueKind.Object &&
            obj.TryGetProperty(propertyName, out JsonElement prop) &&
            prop.ValueKind == JsonValueKind.String)
        {
            return prop.GetString();
        }
        return null;
    }

    private static OpenAiVerboseTranscriptionResponse BuildVerboseTranscription(
        TranscriptionResult result,
        string? requestedLanguage,
        double durationSec)
    {
        List<OpenAiTranscriptionSegmentDto>? segs = null;
        if (result.Segments is { Count: > 0 })
        {
            segs = new List<OpenAiTranscriptionSegmentDto>(result.Segments.Count);
            foreach (var s in result.Segments)
            {
                segs.Add(new OpenAiTranscriptionSegmentDto
                {
                    Id = s.Id,
                    Start = s.StartSeconds,
                    End = s.EndSeconds,
                    Text = s.Text,
                    Confidence = s.Confidence
                });
            }
        }
        else if (!string.IsNullOrEmpty(result.Text))
        {
            segs =
            [
                new OpenAiTranscriptionSegmentDto
                {
                    Id = 0,
                    Start = 0.0,
                    End = durationSec,
                    Text = result.Text,
                    Confidence = 1.0f
                }
            ];
        }

        List<OpenAiTranscriptionWordDto>? words = null;
        if (result.Words is { Count: > 0 })
        {
            words = new List<OpenAiTranscriptionWordDto>(result.Words.Count);
            foreach (var w in result.Words)
            {
                words.Add(new OpenAiTranscriptionWordDto
                {
                    Word = w.Word,
                    Start = w.StartSeconds,
                    End = w.EndSeconds,
                    Confidence = w.Confidence
                });
            }
        }

        return new OpenAiVerboseTranscriptionResponse
        {
            Task = "transcribe",
            Language = result.Language ?? requestedLanguage ?? "en",
            Duration = durationSec,
            Text = result.Text,
            Segments = segs,
            Words = words
        };
    }

    public static string FormatSubtitlesSrt(TranscriptionResult result, double durationSec)
    {
        var sb = new StringBuilder();
        IReadOnlyList<TranscriptionSegment> segments = result.Segments is { Count: > 0 }
            ? result.Segments
            : [new TranscriptionSegment(0, 0.0, Math.Max(0.0, durationSec), result.Text)];

        for (int i = 0; i < segments.Count; i++)
        {
            TranscriptionSegment seg = segments[i];
            sb.Append(i + 1).Append('\n');
            sb.Append(FormatTimestamp(seg.StartSeconds, ',')).Append(" --> ").Append(FormatTimestamp(seg.EndSeconds, ',')).Append('\n');
            sb.Append(seg.Text.Trim()).Append("\n\n");
        }
        return sb.ToString();
    }

    public static string FormatSubtitlesVtt(TranscriptionResult result, double durationSec)
    {
        var sb = new StringBuilder();
        sb.Append("WEBVTT\n\n");
        IReadOnlyList<TranscriptionSegment> segments = result.Segments is { Count: > 0 }
            ? result.Segments
            : [new TranscriptionSegment(0, 0.0, Math.Max(0.0, durationSec), result.Text)];

        for (int i = 0; i < segments.Count; i++)
        {
            TranscriptionSegment seg = segments[i];
            sb.Append(FormatTimestamp(seg.StartSeconds, '.')).Append(" --> ").Append(FormatTimestamp(seg.EndSeconds, '.')).Append('\n');
            sb.Append(seg.Text.Trim()).Append("\n\n");
        }
        return sb.ToString();
    }

    private static string FormatTimestamp(double seconds, char msSeparator)
    {
        double clamped = Math.Max(0.0, seconds);
        TimeSpan ts = TimeSpan.FromSeconds(clamped);
        int totalHours = (int)ts.TotalHours;
        return string.Create(
            CultureInfo.InvariantCulture,
            $"{totalHours:D2}:{ts.Minutes:D2}:{ts.Seconds:D2}{msSeparator}{ts.Milliseconds:D3}");
    }

    private static MediaDeviceCapabilityDto? ToDeviceDto(MediaDeviceProbe? probe)
    {
        if (probe == null) return null;
        return new MediaDeviceCapabilityDto
        {
            Backend = probe.Backend.ToString(),
            DeviceName = probe.DeviceName,
            Arch = probe.ArchString,
            TotalVramBytes = probe.TotalVramBytes,
            SafeAvailableBytes = probe.SafeAvailableBytes,
            IsIntegratedApu = probe.IsIntegratedApu,
            WmmaAvailable = probe.IsWmmaAvailable,
            MmaQ8Available = probe.IsMmaQ8Available,
            WarpSize = probe.WarpSize
        };
    }

    private void ThrowIfDisposed()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;

        if (_ownsSynthesizer) _synthesizer?.Dispose();
        if (_ownsRecognizer) _recognizer?.Dispose();
        if (_ownsImagePipeline) _imagePipeline?.Dispose();
        if (_ownsVideoPipeline) _videoPipeline?.Dispose();
        if (_ownsLtx2VideoPipeline) _ltx2VideoPipeline?.Dispose();
        if (_ownsEmbeddingModel) _embeddingModel?.Dispose();

        _ttsLock.Dispose();
        _sttLock.Dispose();
        _imageLock.Dispose();
        _videoLock.Dispose();
        _embedLock.Dispose();
    }
}
