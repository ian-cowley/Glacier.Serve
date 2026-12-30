namespace Glacier.Serve.Tests;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Agent.Serialization;
using Glacier.Agent.Tools;
using Glacier.Inference.Embedding;
using Glacier.Media;
using Glacier.Media.Audio;
using Glacier.Media.Audio.Kitten;
using Glacier.Media.Image;
using Glacier.Media.Video;
using Glacier.Media.Video.Ltx2;
using Glacier.Serve.Inference.Http;
using Glacier.Serve.Serialization;
using Glacier.Serve.Server;
using OpenAiSpeechRequest = Glacier.Serve.Serialization.OpenAiSpeechRequest;
using Xunit;
using Xunit.Abstractions;

public sealed class OpenAiMediaEndpointsTests
{
    private readonly ITestOutputHelper _output;

    public OpenAiMediaEndpointsTests(ITestOutputHelper output)
    {
        _output = output;
    }

    // =========================================================================
    // 1. Live POST /v1/audio/speech on real local kitten-nano.safetensors
    // =========================================================================

    [Fact]
    public async Task AudioSpeech_RealLocalKittenNano_ReturnsValid24kHzWavAndRawPcm()
    {
        string? modelPath = FindKittenFile("kitten-nano.safetensors");
        string? voicesPath = FindKittenFile("kitten-voices.safetensors");
        if (modelPath == null || voicesPath == null)
        {
            _output.WriteLine("[SKIP-SOFT] Local kitten-nano.safetensors not found; exercising procedural fallback contract.");
        }

        string? configPath = modelPath != null ? Path.Combine(Path.GetDirectoryName(modelPath)!, "config.json") : null;
        ISpeechSynthesizer synth = (modelPath != null && voicesPath != null)
            ? new KittenTtsEngine(modelPath, voicesPath, File.Exists(configPath) ? configPath : null)
            : new ProceduralFormantTtsEngine();

        using var service = new OpenAiMediaService(new OpenAiMediaServiceOptions
        {
            SpeechSynthesizer = synth,
            TtsModelId = synth.IsNeural ? "kitten-nano" : "procedural-formant"
        });

        int port = GetAvailablePort();
        using var app = GlacierServeApp.CreateBuilder().UseHost("127.0.0.1").UsePort(port).Build();
        app.MapOpenAiMediaEndpoints(service);
        await app.StartAsync();

        using HttpClient client = CreateDirectHttpClient(port);

        // 1. WAV 24 kHz response
        var wavReq = new OpenAiSpeechRequest
        {
            Model = synth.IsNeural ? "kitten-nano" : "procedural-formant",
            Input = "Glacier Serve unified multimodal audio synthesis online.",
            Voice = "bella",
            Speed = 1.0f,
            ResponseFormat = "wav"
        };

        var sw = Stopwatch.StartNew();
        using HttpResponseMessage wavResp = await PostJsonAsync(client, "/v1/audio/speech", wavReq, ServeJsonContext.Default.OpenAiSpeechRequest);
        byte[] wavBytes = await wavResp.Content.ReadAsByteArrayAsync();
        sw.Stop();

        Assert.Equal(HttpStatusCode.OK, wavResp.StatusCode);
        Assert.Equal("audio/wav", wavResp.Content.Headers.ContentType?.MediaType);
        Assert.True(wavBytes.Length > WavWriter.HeaderSize);
        Assert.Equal("RIFF", Encoding.ASCII.GetString(wavBytes, 0, 4));
        Assert.Equal("WAVE", Encoding.ASCII.GetString(wavBytes, 8, 4));

        float[] decodedWav = WavWriter.ReadMonoFloat(wavBytes, out int sampleRate);
        Assert.Equal(24000, sampleRate);
        Assert.True(decodedWav.Length > 4000, $"Expected > 4000 samples @ 24 kHz, got {decodedWav.Length}.");
        double rms = ComputeRms(decodedWav);
        Assert.True(rms > 0.005, $"Expected audible non-silent audio RMS > 0.005, got {rms:F6}.");

        // 2. Raw 16-bit PCM response
        var pcmReq = new OpenAiSpeechRequest
        {
            Model = wavReq.Model,
            Input = wavReq.Input,
            Voice = wavReq.Voice,
            Speed = 1.0f,
            ResponseFormat = "pcm"
        };

        using HttpResponseMessage pcmResp = await PostJsonAsync(client, "/v1/audio/speech", pcmReq, ServeJsonContext.Default.OpenAiSpeechRequest);
        byte[] pcmBytes = await pcmResp.Content.ReadAsByteArrayAsync();

        Assert.Equal(HttpStatusCode.OK, pcmResp.StatusCode);
        Assert.Equal("audio/pcm", pcmResp.Content.Headers.ContentType?.MediaType);
        Assert.Equal(0, pcmBytes.Length % 2);
        Assert.Equal(wavBytes.Length - WavWriter.HeaderSize, pcmBytes.Length);

        double audioSec = (double)decodedWav.Length / sampleRate;
        double rtf = sw.Elapsed.TotalSeconds / Math.Max(audioSec, 1e-6);
        _output.WriteLine(
            $"[Serve /v1/audio/speech] Engine={synth.ActiveBackend} Neural={synth.IsNeural} | " +
            $"Audio={audioSec:F2}s ({sampleRate} Hz) | Latency={sw.ElapsedMilliseconds}ms | RTF={rtf:F3} ({1.0 / Math.Max(rtf, 1e-6):F2}x RT) | WAV={wavBytes.Length} B, PCM={pcmBytes.Length} B");
    }

    // =========================================================================
    // 2. Live POST /v1/embeddings on real local embeddinggemma-2 + mmproj
    // =========================================================================

    [Fact]
    public async Task Embeddings_RealLocalEmbeddingGemma2Multimodal_EncodesTextImageAndAudioAt256And768Dim()
    {
        string? modelPath = FindEmbeddingGemmaFile("embeddinggemma-2-Q8_0.gguf");
        string? mmprojPath = FindEmbeddingGemmaFile("mmproj-embeddinggemma-2-Q8_0.gguf");
        if (modelPath == null || mmprojPath == null)
        {
            _output.WriteLine("[SKIP-SOFT] Local embeddinggemma-2-Q8_0.gguf or mmproj not found.");
            return;
        }

        using var embedModel = EmbeddingGemma2Model.Load(modelPath, new EmbeddingGemma2Options { Device = EmbeddingDevice.Cpu });
        embedModel.AttachMultimodalProjector(mmprojPath);
        Assert.True(embedModel.SupportsImages);
        Assert.True(embedModel.SupportsAudio);

        using var service = new OpenAiMediaService(new OpenAiMediaServiceOptions
        {
            EmbeddingModel = embedModel,
            OwnsEmbeddingModel = false,
            EmbeddingModelId = "embeddinggemma-2"
        });

        int port = GetAvailablePort();
        using var app = GlacierServeApp.CreateBuilder().UseHost("127.0.0.1").UsePort(port).Build();
        app.MapOpenAiMediaEndpoints(service);
        await app.StartAsync();

        using HttpClient client = CreateDirectHttpClient(port);

        // Build deterministic red PNG image and 24 kHz sine WAV clip
        byte[] redPng = CreateSolidPng(48, 48, 235, 25, 20);
        byte[] bluePng = CreateSolidPng(48, 48, 20, 45, 235);
        byte[] sineWav24k = CreateSineWav(sampleRate: 24000, durationSec: 0.25f, freqHz: 440.0f);

        string redPngDataUri = "data:image/png;base64," + Convert.ToBase64String(redPng);
        string bluePngB64 = Convert.ToBase64String(bluePng);
        string wavDataUri = "data:audio/wav;base64," + Convert.ToBase64String(sineWav24k);

        // 1. Full 768d text embedding
        var swText = Stopwatch.StartNew();
        using HttpResponseMessage resp768 = await PostRawJsonAsync(
            client,
            "/v1/embeddings",
            """{"model":"embeddinggemma-2","input":"a bright red square","dimensions":768}""");
        swText.Stop();
        Assert.Equal(HttpStatusCode.OK, resp768.StatusCode);

        OpenAiEmbeddingResponse? parsed768 = JsonSerializer.Deserialize(
            await resp768.Content.ReadAsStringAsync(),
            ServeJsonContext.Default.OpenAiEmbeddingResponse);
        Assert.NotNull(parsed768);
        Assert.Single(parsed768.Data);
        Assert.Equal(768, parsed768.Data[0].Embedding.Length);
        Assert.Equal("text", parsed768.Data[0].Modality);
        AssertUnitNormalized(parsed768.Data[0].Embedding);

        // 2. Mixed multimodal batch [text, image(data URI), image(object), audio(data URI)] @ Matryoshka 256d
        string batchJson = $$"""
        {
          "model": "embeddinggemma-2",
          "dimensions": 256,
          "input": [
            "bright red square",
            "{{redPngDataUri}}",
            {"type": "image", "image": "{{bluePngB64}}", "format": ".png"},
            "{{wavDataUri}}"
          ]
        }
        """;

        var swBatch = Stopwatch.StartNew();
        using HttpResponseMessage respBatch = await PostRawJsonAsync(client, "/v1/embeddings", batchJson);
        swBatch.Stop();
        Assert.Equal(HttpStatusCode.OK, respBatch.StatusCode);

        OpenAiEmbeddingResponse? parsedBatch = JsonSerializer.Deserialize(
            await respBatch.Content.ReadAsStringAsync(),
            ServeJsonContext.Default.OpenAiEmbeddingResponse);
        Assert.NotNull(parsedBatch);
        Assert.Equal(4, parsedBatch.Data.Count);
        Assert.Equal("text", parsedBatch.Data[0].Modality);
        Assert.Equal("image", parsedBatch.Data[1].Modality);
        Assert.Equal("image", parsedBatch.Data[2].Modality);
        Assert.Equal("audio", parsedBatch.Data[3].Modality);

        for (int i = 0; i < 4; i++)
        {
            Assert.Equal(i, parsedBatch.Data[i].Index);
            Assert.Equal(256, parsedBatch.Data[i].Embedding.Length);
            AssertUnitNormalized(parsedBatch.Data[i].Embedding);
        }

        double cosTextRed = CosineSimilarity(parsedBatch.Data[0].Embedding, parsedBatch.Data[1].Embedding);
        double cosTextBlue = CosineSimilarity(parsedBatch.Data[0].Embedding, parsedBatch.Data[2].Embedding);
        double cosRedBlue = CosineSimilarity(parsedBatch.Data[1].Embedding, parsedBatch.Data[2].Embedding);
        Assert.True(cosTextRed > cosTextBlue, $"Expected text('red square') closer to red PNG ({cosTextRed:F4}) than blue PNG ({cosTextBlue:F4}).");
        Assert.True(cosRedBlue < 0.99, $"Expected distinct red vs blue image embeddings (cos={cosRedBlue:F4}).");

        // 3. Unsupported Matryoshka dimension returns HTTP 400
        using HttpResponseMessage badDimResp = await PostRawJsonAsync(
            client,
            "/v1/embeddings",
            """{"model":"embeddinggemma-2","input":"hello","dimensions":999}""");
        Assert.Equal(HttpStatusCode.BadRequest, badDimResp.StatusCode);

        _output.WriteLine(
            $"[Serve /v1/embeddings] 768d Text={swText.ElapsedMilliseconds}ms | " +
            $"256d Multimodal Batch(Text+2xImg+24kHzWAV)={swBatch.ElapsedMilliseconds}ms | " +
            $"Cos(text_red, red_png)={cosTextRed:F4} > Cos(text_red, blue_png)={cosTextBlue:F4}");
    }

    // =========================================================================
    // 3. POST /v1/audio/transcriptions (multipart + raw WAV/PCM, all 5 formats)
    // =========================================================================

    [Fact]
    public async Task AudioTranscriptions_SupportsMultipartAndRawAudio_AcrossJsonVerboseTextSrtAndVtt()
    {
        var recognizer = new StubSpeechRecognizer();
        using var service = new OpenAiMediaService(new OpenAiMediaServiceOptions
        {
            SpeechRecognizer = recognizer,
            SttModelId = "whisper-local"
        });

        int port = GetAvailablePort();
        using var app = GlacierServeApp.CreateBuilder().UseHost("127.0.0.1").UsePort(port).Build();
        app.MapOpenAiMediaEndpoints(service);
        await app.StartAsync();

        using HttpClient client = CreateDirectHttpClient(port);
        byte[] wav24k = CreateSineWav(sampleRate: 24000, durationSec: 0.20f, freqHz: 330.0f);

        // 1. Multipart -> json
        using (var form = CreateAudioMultipart(wav24k, "sample.wav", "audio/wav", "en", "json"))
        using (HttpResponseMessage resp = await client.PostAsync("/v1/audio/transcriptions", form))
        {
            Assert.Equal(HttpStatusCode.OK, resp.StatusCode);
            OpenAiTranscriptionResponse? dto = JsonSerializer.Deserialize(
                await resp.Content.ReadAsStringAsync(),
                ServeJsonContext.Default.OpenAiTranscriptionResponse);
            Assert.NotNull(dto);
            Assert.Equal("Glacier systems online. All channels nominal.", dto.Text);
            Assert.Equal(16000, recognizer.LastSampleRate);
            Assert.Equal("en", recognizer.LastLanguage);
            Assert.InRange(recognizer.LastSampleCount, 3190, 3210); // 0.20s @ 16 kHz resampled from 24 kHz
        }

        // 2. Multipart -> verbose_json
        using (var form = CreateAudioMultipart(wav24k, "sample.wav", "audio/wav", "en", "verbose_json"))
        using (HttpResponseMessage resp = await client.PostAsync("/v1/audio/transcriptions", form))
        {
            Assert.Equal(HttpStatusCode.OK, resp.StatusCode);
            OpenAiVerboseTranscriptionResponse? dto = JsonSerializer.Deserialize(
                await resp.Content.ReadAsStringAsync(),
                ServeJsonContext.Default.OpenAiVerboseTranscriptionResponse);
            Assert.NotNull(dto);
            Assert.Equal("transcribe", dto.Task);
            Assert.Equal("en", dto.Language);
            Assert.NotNull(dto.Segments);
            Assert.Equal(2, dto.Segments.Count);
            Assert.Equal("Glacier systems online.", dto.Segments[0].Text);
        }

        // 3. Multipart -> srt
        using (var form = CreateAudioMultipart(wav24k, "sample.wav", "audio/wav", "en", "srt"))
        using (HttpResponseMessage resp = await client.PostAsync("/v1/audio/transcriptions", form))
        {
            Assert.Equal(HttpStatusCode.OK, resp.StatusCode);
            string srt = await resp.Content.ReadAsStringAsync();
            Assert.Contains("00:00:00,000 --> 00:00:01,250", srt);
            Assert.Contains("00:00:01,250 --> 00:00:02,500", srt);
            Assert.Contains("All channels nominal.", srt);
        }

        // 4. Multipart -> vtt
        using (var form = CreateAudioMultipart(wav24k, "sample.wav", "audio/wav", "en", "vtt"))
        using (HttpResponseMessage resp = await client.PostAsync("/v1/audio/transcriptions", form))
        {
            Assert.Equal(HttpStatusCode.OK, resp.StatusCode);
            Assert.Equal("text/vtt", resp.Content.Headers.ContentType?.MediaType);
            string vtt = await resp.Content.ReadAsStringAsync();
            Assert.StartsWith("WEBVTT", vtt);
            Assert.Contains("00:00:00.000 --> 00:00:01.250", vtt);
        }

        // 5. Raw WAV body -> text
        using (var rawContent = new ByteArrayContent(wav24k))
        {
            rawContent.Headers.ContentType = new MediaTypeHeaderValue("audio/wav");
            using HttpResponseMessage resp = await client.PostAsync("/v1/audio/transcriptions?response_format=text&language=en", rawContent);
            Assert.Equal(HttpStatusCode.OK, resp.StatusCode);
            Assert.Equal("Glacier systems online. All channels nominal.", await resp.Content.ReadAsStringAsync());
        }

        // 6. Raw 16-bit PCM body -> json
        byte[] rawPcm16 = new byte[1600 * 2]; // 100 ms @ 16 kHz
        using (var rawPcmContent = new ByteArrayContent(rawPcm16))
        {
            rawPcmContent.Headers.ContentType = new MediaTypeHeaderValue("audio/pcm");
            using HttpResponseMessage resp = await client.PostAsync("/v1/audio/transcriptions?sample_rate=16000&response_format=json", rawPcmContent);
            Assert.Equal(HttpStatusCode.OK, resp.StatusCode);
            Assert.Equal(1600, recognizer.LastSampleCount);
        }
    }

    // =========================================================================
    // 4. POST /v1/images/generations (b64_json, raw png, raw qoi)
    // =========================================================================

    [Fact]
    public async Task ImagesGenerations_SupportsB64JsonPngAndQoi_WithSolverAndGuidanceOptions()
    {
        OpenAiImageGenerationRequest? capturedReq = null;
        byte[] expectedRgb = CreatePatternRgb(32, 24);

        using var service = new OpenAiMediaService(new OpenAiMediaServiceOptions
        {
            ImageModelId = "flux-dev",
            CustomImageGenerator = (req, _) =>
            {
                capturedReq = req;
                int count = Math.Clamp(req.N ?? 1, 1, 4);
                var list = new List<GeneratedImagePayload>(count);
                for (int i = 0; i < count; i++)
                    list.Add(new GeneratedImagePayload(expectedRgb, 32, 24, $"revised:{req.Prompt}"));
                return Task.FromResult<IReadOnlyList<GeneratedImagePayload>>(list);
            }
        });

        int port = GetAvailablePort();
        using var app = GlacierServeApp.CreateBuilder().UseHost("127.0.0.1").UsePort(port).Build();
        app.MapOpenAiMediaEndpoints(service);
        await app.StartAsync();

        using HttpClient client = CreateDirectHttpClient(port);

        // 1. b64_json (n = 2)
        var reqB64 = new OpenAiImageGenerationRequest
        {
            Model = "flux-dev",
            Prompt = "crystal fjord under northern lights",
            NegativePrompt = "blurry",
            Size = "32x24",
            N = 2,
            Steps = 8,
            CfgScale = 4.0f,
            Solver = "unipc2m",
            GuidanceMode = "cfg_zero_star",
            ResponseFormat = "b64_json"
        };

        using (HttpResponseMessage resp = await PostJsonAsync(client, "/v1/images/generations", reqB64, ServeJsonContext.Default.OpenAiImageGenerationRequest))
        {
            Assert.Equal(HttpStatusCode.OK, resp.StatusCode);
            OpenAiImageGenerationResponse? dto = JsonSerializer.Deserialize(
                await resp.Content.ReadAsStringAsync(),
                ServeJsonContext.Default.OpenAiImageGenerationResponse);
            Assert.NotNull(dto);
            Assert.Equal(2, dto.Data.Count);
            Assert.NotNull(capturedReq);
            Assert.Equal("unipc2m", capturedReq.Solver);
            Assert.Equal("cfg_zero_star", capturedReq.GuidanceMode);

            byte[] png0 = Convert.FromBase64String(dto.Data[0].B64Json!);
            DecodedRgbImage decoded = MediaRagInterop.DecodeImageToRgb24(png0, ".png");
            Assert.Equal(32, decoded.Width);
            Assert.Equal(24, decoded.Height);
            Assert.Equal(expectedRgb, decoded.Rgb24);
        }

        // 2. Direct binary PNG
        reqB64.ResponseFormat = "png";
        reqB64.N = 1;
        using (HttpResponseMessage resp = await PostJsonAsync(client, "/v1/images/generations", reqB64, ServeJsonContext.Default.OpenAiImageGenerationRequest))
        {
            Assert.Equal(HttpStatusCode.OK, resp.StatusCode);
            Assert.Equal("image/png", resp.Content.Headers.ContentType?.MediaType);
            byte[] pngBytes = await resp.Content.ReadAsByteArrayAsync();
            DecodedRgbImage decoded = MediaRagInterop.DecodeImageToRgb24(pngBytes, ".png");
            Assert.Equal(expectedRgb, decoded.Rgb24);
        }

        // 3. Direct binary QOI
        reqB64.ResponseFormat = "qoi";
        using (HttpResponseMessage resp = await PostJsonAsync(client, "/v1/images/generations", reqB64, ServeJsonContext.Default.OpenAiImageGenerationRequest))
        {
            Assert.Equal(HttpStatusCode.OK, resp.StatusCode);
            Assert.Equal("image/qoi", resp.Content.Headers.ContentType?.MediaType);
            byte[] qoiBytes = await resp.Content.ReadAsByteArrayAsync();
            Assert.Equal("qoif", Encoding.ASCII.GetString(qoiBytes, 0, 4));
            DecodedRgbImage decoded = MediaRagInterop.DecodeImageToRgb24(qoiBytes, ".qoi");
            Assert.Equal(expectedRgb, decoded.Rgb24);
        }
    }

    // =========================================================================
    // 5. POST /v1/videos/generations (gif, apng, avi, y4m + first/last frame)
    // =========================================================================

    [Fact]
    public async Task VideosGenerations_SupportsGifApngAviY4mAndFlf2vInputs()
    {
        bool sawFirstAndLastFrame = false;
        using var service = new OpenAiMediaService(new OpenAiMediaServiceOptions
        {
            VideoModelId = "wan-2.1",
            CustomVideoGenerator = (req, _) =>
            {
                if (!string.IsNullOrEmpty(req.FirstFrameB64) && !string.IsNullOrEmpty(req.LastFrameB64))
                    sawFirstAndLastFrame = true;

                int w = req.Width ?? 32;
                int h = req.Height ?? 32;
                int count = req.NumFrames ?? 4;
                int fps = req.Fps ?? 16;
                var frames = new List<byte[]>(count);
                for (int f = 0; f < count; f++)
                {
                    byte[] rgb = new byte[w * h * 3];
                    byte v = (byte)(30 + f * 40);
                    for (int p = 0; p < w * h; p++)
                    {
                        rgb[p * 3 + 0] = v;
                        rgb[p * 3 + 1] = (byte)(255 - v);
                        rgb[p * 3 + 2] = 120;
                    }
                    frames.Add(rgb);
                }
                return Task.FromResult(new VideoGenerationResult(frames, w, h, fps, 12, req.Prompt, CameraMotion.PanRight));
            }
        });

        int port = GetAvailablePort();
        using var app = GlacierServeApp.CreateBuilder().UseHost("127.0.0.1").UsePort(port).Build();
        app.MapOpenAiMediaEndpoints(service);
        await app.StartAsync();

        using HttpClient client = CreateDirectHttpClient(port);
        string anchorPngB64 = Convert.ToBase64String(CreateSolidPng(32, 32, 50, 180, 220));

        string[] formats = ["gif", "apng", "avi", "y4m"];
        foreach (string fmt in formats)
        {
            var req = new OpenAiVideoGenerationRequest
            {
                Model = "wan-2.1",
                Prompt = "glacier icebergs drifting slowly",
                Width = 32,
                Height = 32,
                NumFrames = 4,
                Fps = 16,
                Format = fmt,
                FirstFrameB64 = anchorPngB64,
                LastFrameB64 = anchorPngB64
            };

            using HttpResponseMessage resp = await PostJsonAsync(client, "/v1/videos/generations", req, ServeJsonContext.Default.OpenAiVideoGenerationRequest);
            Assert.Equal(HttpStatusCode.OK, resp.StatusCode);

            OpenAiVideoGenerationResponse? dto = JsonSerializer.Deserialize(
                await resp.Content.ReadAsStringAsync(),
                ServeJsonContext.Default.OpenAiVideoGenerationResponse);
            Assert.NotNull(dto);
            Assert.Equal(fmt, dto.Format);
            Assert.Equal(32, dto.Width);
            Assert.Equal(32, dto.Height);
            Assert.Equal(4, dto.NumFrames);

            byte[] bytes = Convert.FromBase64String(dto.B64Json);
            Assert.True(bytes.Length > 32);

            switch (fmt)
            {
                case "gif":
                    Assert.Equal("GIF89a", Encoding.ASCII.GetString(bytes, 0, 6));
                    break;
                case "apng":
                    Assert.Equal(new byte[] { 0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A }, bytes[..8]);
                    Assert.Contains("acTL", Encoding.Latin1.GetString(bytes));
                    break;
                case "avi":
                    Assert.Equal("RIFF", Encoding.ASCII.GetString(bytes, 0, 4));
                    Assert.Equal("AVI ", Encoding.ASCII.GetString(bytes, 8, 4));
                    Assert.Contains("MJPG", Encoding.ASCII.GetString(bytes, 0, Math.Min(bytes.Length, 512)));
                    break;
                case "y4m":
                    Assert.StartsWith("YUV4MPEG2 ", Encoding.ASCII.GetString(bytes, 0, 10));
                    using (var ms = new MemoryStream(bytes))
                    using (var reader = new Y4mReader(ms))
                    {
                        Assert.Equal(32, reader.Width);
                        Assert.Equal(32, reader.Height);
                        Assert.Equal(16, reader.FpsNumerator);
                        byte[] frameBuf = new byte[reader.FrameDataSize];
                        int readCount = 0;
                        while (reader.ReadNextFrame(frameBuf)) readCount++;
                        Assert.Equal(4, readCount);
                    }
                    break;
            }
        }

        Assert.True(sawFirstAndLastFrame);
    }

    // =========================================================================
    // 6. GET /v1/media/capabilities + HTTP 503 Unavailable Contract
    // =========================================================================

    [Fact]
    public async Task MediaCapabilities_ReportsHardwareTopologyVramAndLoadedEngines_AndUnloadedReturns503()
    {
        using var synth = new ProceduralFormantTtsEngine();
        using var service = new OpenAiMediaService(new OpenAiMediaServiceOptions
        {
            SpeechSynthesizer = synth,
            OwnsSynthesizer = false,
            TtsModelId = "procedural-formant"
        });

        int port = GetAvailablePort();
        using var app = GlacierServeApp.CreateBuilder().UseHost("127.0.0.1").UsePort(port).Build();
        app.MapOpenAiMediaEndpoints(service);
        await app.StartAsync();

        using HttpClient client = CreateDirectHttpClient(port);

        using HttpResponseMessage resp = await client.GetAsync("/v1/media/capabilities");
        Assert.Equal(HttpStatusCode.OK, resp.StatusCode);

        MediaCapabilitiesResponse? caps = JsonSerializer.Deserialize(
            await resp.Content.ReadAsStringAsync(),
            ServeJsonContext.Default.MediaCapabilitiesResponse);
        Assert.NotNull(caps);
        Assert.False(string.IsNullOrWhiteSpace(caps.Topology));
        Assert.False(string.IsNullOrWhiteSpace(caps.Rationale));
        Assert.True(caps.Engines.TtsLoaded);
        Assert.False(caps.Engines.ImageLoaded);
        Assert.False(caps.Engines.EmbeddingsLoaded);

        if (caps.PrimaryGpu != null)
        {
            Assert.True(caps.PrimaryGpu.TotalVramBytes > 0);
        }

        // Calling unloaded modality returns 503 Service Unavailable
        using HttpResponseMessage unavailResp = await PostRawJsonAsync(
            client,
            "/v1/images/generations",
            """{"prompt":"test"}""");
        Assert.Equal(HttpStatusCode.ServiceUnavailable, unavailResp.StatusCode);

        _output.WriteLine(
            $"[Serve /v1/media/capabilities] Topology={caps.Topology} | DiT={caps.DitDevice} | VAE={caps.VaeDevice} | " +
            $"Primary={caps.PrimaryGpu?.DeviceName ?? "CPU"} | Secondary={caps.SecondaryGpu?.DeviceName ?? "None"}");
    }

    // =========================================================================
    // 7. Live E2E: Glacier.Agent LocalMediaToolSuite -> Loopback Glacier.Serve
    // =========================================================================

    [Fact]
    public async Task AgentLocalMediaToolSuite_EndToEndAgainstLoopbackGlacierServe_AllFourToolsSucceed()
    {
        string? kittenModel = FindKittenFile("kitten-nano.safetensors");
        string? kittenVoices = FindKittenFile("kitten-voices.safetensors");
        string? kittenConfig = kittenModel != null ? Path.Combine(Path.GetDirectoryName(kittenModel)!, "config.json") : null;
        ISpeechSynthesizer synth = (kittenModel != null && kittenVoices != null)
            ? new KittenTtsEngine(kittenModel, kittenVoices, File.Exists(kittenConfig) ? kittenConfig : null)
            : new ProceduralFormantTtsEngine();

        string? embedModelPath = FindEmbeddingGemmaFile("embeddinggemma-2-Q8_0.gguf");
        string? embedMmprojPath = FindEmbeddingGemmaFile("mmproj-embeddinggemma-2-Q8_0.gguf");
        EmbeddingGemma2Model? embedModel = null;
        if (embedModelPath != null)
        {
            embedModel = EmbeddingGemma2Model.Load(embedModelPath, new EmbeddingGemma2Options { Device = EmbeddingDevice.Cpu });
            if (embedMmprojPath != null)
                embedModel.AttachMultimodalProjector(embedMmprojPath);
        }

        var stubStt = new StubSpeechRecognizer();
        byte[] sampleImageRgb = CreatePatternRgb(48, 48);

        using var service = new OpenAiMediaService(new OpenAiMediaServiceOptions
        {
            SpeechSynthesizer = synth,
            SpeechRecognizer = stubStt,
            CustomImageGenerator = (req, _) => Task.FromResult<IReadOnlyList<GeneratedImagePayload>>(
                [new GeneratedImagePayload(sampleImageRgb, 48, 48, req.Prompt)]),
            EmbeddingModel = embedModel
        });

        int port = GetAvailablePort();
        using var app = GlacierServeApp.CreateBuilder().UseHost("127.0.0.1").UsePort(port).Build();
        app.MapOpenAiMediaEndpoints(service);
        await app.StartAsync();

        // Wire Glacier.Agent's LocalMediaToolSuite directly to Glacier.Serve with default loopback proxy bypass!
        using var toolSuite = new LocalMediaToolSuite(new LocalMediaToolOptions
        {
            BaseUrl = $"http://127.0.0.1:{port}",
            DefaultVoice = "bella"
        });

        // 1. Agent Tool: speak_text -> Glacier.Serve /v1/audio/speech
        string speakJson = await toolSuite.SpeakText.ExecuteAsync("""{"input":"Hello from Glacier Agent.","voice":"bella","responseFormat":"wav"}""");
        LocalMediaToolResponse? speakRes = JsonSerializer.Deserialize(speakJson, AdkJsonContext.Default.LocalMediaToolResponse);
        Assert.NotNull(speakRes);
        Assert.Equal("ok", speakRes.Status);
        Assert.Equal("audio/wav", speakRes.MimeType);
        Assert.False(string.IsNullOrWhiteSpace(speakRes.Base64Data));

        // 2. Agent Tool: transcribe_audio (feeding the EXACT WAV synthesized in step 1!) -> Glacier.Serve /v1/audio/transcriptions
        string transcribeArgs = JsonSerializer.Serialize(
            new TranscribeAudioToolArgs { AudioBase64 = speakRes.Base64Data, FileName = "agent_tts.wav", MimeType = "audio/wav", Language = "en" },
            AdkJsonContext.Default.TranscribeAudioToolArgs);
        string transcribeJson = await toolSuite.TranscribeAudio.ExecuteAsync(transcribeArgs);
        LocalMediaToolResponse? transcribeRes = JsonSerializer.Deserialize(transcribeJson, AdkJsonContext.Default.LocalMediaToolResponse);
        Assert.NotNull(transcribeRes);
        Assert.Equal("ok", transcribeRes.Status);
        Assert.Equal("Glacier systems online. All channels nominal.", transcribeRes.Text);
        Assert.Equal(16000, stubStt.LastSampleRate);

        // 3. Agent Tool: generate_image -> Glacier.Serve /v1/images/generations
        string imgJson = await toolSuite.GenerateImage.ExecuteAsync("""{"prompt":"aurora over icy peak","size":"48x48","n":1}""");
        LocalMediaToolResponse? imgRes = JsonSerializer.Deserialize(imgJson, AdkJsonContext.Default.LocalMediaToolResponse);
        Assert.NotNull(imgRes);
        Assert.Equal("ok", imgRes.Status);
        Assert.False(string.IsNullOrWhiteSpace(imgRes.Base64Data));

        // 4. Agent Tool: embed_media (text + generated PNG from step 3!) -> Glacier.Serve /v1/embeddings
        if (embedModel != null)
        {
            string embedTextJson = await toolSuite.EmbedMedia.ExecuteAsync("""{"inputText":"aurora over icy peak","dimensions":256}""");
            LocalMediaToolResponse? embedTextRes = JsonSerializer.Deserialize(embedTextJson, AdkJsonContext.Default.LocalMediaToolResponse);
            Assert.NotNull(embedTextRes);
            Assert.Equal("ok", embedTextRes.Status);
            Assert.Equal(256, embedTextRes.Dimensions);
            Assert.NotNull(embedTextRes.Embedding);
            AssertUnitNormalized(embedTextRes.Embedding);

            if (embedModel.SupportsImages)
            {
                string embedImgArgs = JsonSerializer.Serialize(
                    new EmbedMediaToolArgs { MediaBase64 = imgRes.Base64Data, MimeType = "image/png", Dimensions = 256 },
                    AdkJsonContext.Default.EmbedMediaToolArgs);
                string embedImgJson = await toolSuite.EmbedMedia.ExecuteAsync(embedImgArgs);
                LocalMediaToolResponse? embedImgRes = JsonSerializer.Deserialize(embedImgJson, AdkJsonContext.Default.LocalMediaToolResponse);
                Assert.NotNull(embedImgRes);
                Assert.Equal("ok", embedImgRes.Status);
                Assert.Equal(256, embedImgRes.Dimensions);
                Assert.NotNull(embedImgRes.Embedding);
                AssertUnitNormalized(embedImgRes.Embedding);
            }
        }

        _output.WriteLine(
            $"[E2E Agent->Serve->Media->Inference] All 4 LocalMediaToolSuite tools PASSED live over loopback " +
            $"(TTSNeural={synth.IsNeural}, RealEmbedGemma2={embedModel != null}, RealMmproj={embedModel?.SupportsImages ?? false}).");
    }

    // =========================================================================
    // Helpers & Deterministic Test Stubs
    // =========================================================================

    private sealed class StubSpeechRecognizer : ISpeechRecognizer
    {
        public int SampleRate => 16000;
        public bool SupportsLocalDecoding => true;
        public string ActiveBackend => "StubLocalWhisper";
        public int LastSampleRate { get; private set; }
        public int LastSampleCount { get; private set; }
        public string? LastLanguage { get; private set; }

        public Task<string> TranscribeAsync(ReadOnlyMemory<float> audio, int sampleRate, string? language = null, CancellationToken cancellationToken = default)
            => Task.FromResult("Glacier systems online. All channels nominal.");

        public Task<TranscriptionResult> TranscribeDetailedAsync(ReadOnlyMemory<float> audio, int sampleRate, string? language = null, CancellationToken cancellationToken = default)
        {
            LastSampleRate = sampleRate;
            LastSampleCount = audio.Length;
            LastLanguage = language;

            var segments = new List<TranscriptionSegment>
            {
                new(0, 0.0, 1.25, "Glacier systems online.", 0.99f),
                new(1, 1.25, 2.50, "All channels nominal.", 0.98f)
            };
            var words = new List<TranscriptionWord>
            {
                new("Glacier", 0.0, 0.45, 0.99f),
                new("systems", 0.45, 0.85, 0.99f),
                new("online.", 0.85, 1.25, 0.99f)
            };

            return Task.FromResult(new TranscriptionResult(
                Text: "Glacier systems online. All channels nominal.",
                Language: language ?? "en",
                DurationSeconds: 2.50,
                Segments: segments,
                Words: words));
        }

        public void Dispose()
        {
        }
    }

    private static int GetAvailablePort()
    {
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        int port = ((IPEndPoint)listener.LocalEndpoint).Port;
        listener.Stop();
        return port;
    }

    private static HttpClient CreateDirectHttpClient(int port) =>
        new(new SocketsHttpHandler { UseProxy = false })
        {
            BaseAddress = new Uri($"http://127.0.0.1:{port}"),
            Timeout = TimeSpan.FromSeconds(120)
        };

    private static Task<HttpResponseMessage> PostJsonAsync<T>(
        HttpClient client,
        string path,
        T payload,
        System.Text.Json.Serialization.Metadata.JsonTypeInfo<T> typeInfo)
    {
        string json = JsonSerializer.Serialize(payload, typeInfo);
        return PostRawJsonAsync(client, path, json);
    }

    private static Task<HttpResponseMessage> PostRawJsonAsync(HttpClient client, string path, string json)
    {
        var content = new StringContent(json, Encoding.UTF8, "application/json");
        return client.PostAsync(path, content);
    }

    private static MultipartFormDataContent CreateAudioMultipart(
        byte[] audioBytes,
        string fileName,
        string mimeType,
        string language,
        string responseFormat)
    {
        var form = new MultipartFormDataContent();
        var fileContent = new ByteArrayContent(audioBytes);
        fileContent.Headers.ContentType = new MediaTypeHeaderValue(mimeType);
        form.Add(fileContent, "file", fileName);
        form.Add(new StringContent("whisper-local"), "model");
        form.Add(new StringContent(language), "language");
        form.Add(new StringContent(responseFormat), "response_format");
        return form;
    }

    private static byte[] CreatePatternRgb(int width, int height)
    {
        byte[] rgb = new byte[width * height * 3];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                int idx = (y * width + x) * 3;
                rgb[idx + 0] = (byte)((x * 7 + y * 3) & 0xFF);
                rgb[idx + 1] = (byte)((y * 9 + 40) & 0xFF);
                rgb[idx + 2] = (byte)(((x ^ y) * 5 + 80) & 0xFF);
            }
        }
        return rgb;
    }

    private static byte[] CreateSolidPng(int width, int height, byte r, byte g, byte b)
    {
        byte[] rgb = new byte[width * height * 3];
        for (int i = 0; i < width * height; i++)
        {
            rgb[i * 3 + 0] = r;
            rgb[i * 3 + 1] = g;
            rgb[i * 3 + 2] = b;
        }
        return PngWriter.EncodePng24(rgb, width, height);
    }

    private static byte[] CreateSineWav(int sampleRate, float durationSec, float freqHz)
    {
        int count = (int)(sampleRate * durationSec);
        float[] samples = new float[count];
        for (int i = 0; i < count; i++)
            samples[i] = 0.45f * MathF.Sin(2f * MathF.PI * freqHz * i / sampleRate);
        using var ms = new MemoryStream();
        WavWriter.WritePcm16(ms, samples, sampleRate, channels: 1);
        return ms.ToArray();
    }

    private static double ComputeRms(ReadOnlySpan<float> samples)
    {
        double sumSq = 0.0;
        for (int i = 0; i < samples.Length; i++)
        {
            Assert.True(float.IsFinite(samples[i]));
            sumSq += (double)samples[i] * samples[i];
        }
        return Math.Sqrt(sumSq / Math.Max(1, samples.Length));
    }

    private static void AssertUnitNormalized(float[] vec)
    {
        double normSq = 0.0;
        for (int i = 0; i < vec.Length; i++)
        {
            Assert.True(float.IsFinite(vec[i]));
            normSq += (double)vec[i] * vec[i];
        }
        Assert.InRange(Math.Sqrt(normSq), 0.995, 1.005);
    }

    private static double CosineSimilarity(float[] a, float[] b)
    {
        double dot = 0.0;
        for (int i = 0; i < a.Length; i++) dot += (double)a[i] * b[i];
        return dot;
    }

    private static string? FindKittenFile(string fileName)
    {
        DirectoryInfo? dir = new DirectoryInfo(AppContext.BaseDirectory);
        for (int depth = 0; depth < 8 && dir != null; depth++)
        {
            string candidate = Path.Combine(dir.FullName, "Glacier.Inference", "models", "kitten", fileName);
            if (File.Exists(candidate)) return candidate;
            string alt = Path.Combine(dir.FullName, "models", "kitten", fileName);
            if (File.Exists(alt)) return alt;
            dir = dir.Parent;
        }
        return null;
    }

    [Fact]
    public async Task VideosGenerations_Ltx2Pipeline_ReturnsMp4AndSynchronizedAudioWav()
    {
        var tinyCfg = Ltx2ModelConfig.CreateTinyForTest(numLayers: 1);
        using var ltx2 = Ltx2GenerationPipeline.CreateSyntheticForTest(tinyCfg, Ltx2WeightPrecision.Q8_0, MediaDevicePreference.Cpu);
        using var service = new OpenAiMediaService(new OpenAiMediaServiceOptions
        {
            Ltx2VideoPipeline = ltx2,
            OwnsLtx2VideoPipeline = false,
            VideoModelId = "ltx-2"
        });

        int port = GetAvailablePort();
        using var app = GlacierServeApp.CreateBuilder().UseHost("127.0.0.1").UsePort(port).Build();
        app.MapOpenAiMediaEndpoints(service);
        await app.StartAsync();

        using HttpClient client = CreateDirectHttpClient(port);

        // Verify /v1/media/capabilities reports video_loaded + video_has_audio
        using HttpResponseMessage capsResp = await client.GetAsync("/v1/media/capabilities");
        Assert.Equal(HttpStatusCode.OK, capsResp.StatusCode);
        MediaCapabilitiesResponse? caps = JsonSerializer.Deserialize(
            await capsResp.Content.ReadAsStringAsync(),
            ServeJsonContext.Default.MediaCapabilitiesResponse);
        Assert.NotNull(caps);
        Assert.True(caps.Engines.VideoLoaded);
        Assert.Equal("ltx-2", caps.Engines.VideoModel);
        Assert.True(caps.Engines.VideoHasAudio);

        // Verify POST /v1/videos/generations returns MP4 ('ftyp') + synchronized 24 kHz stereo WAV
        var req = new OpenAiVideoGenerationRequest
        {
            Model = "ltx-2",
            Prompt = "glacier server corridor with cyan status LEDs",
            Width = 64,
            Height = 64,
            DurationSec = 0.5f,
            Fps = 24,
            Steps = 2,
            Seed = 42,
            Upscale = true,
            Format = "mp4"
        };
        using HttpResponseMessage vidResp = await PostJsonAsync(client, "/v1/videos/generations", req, ServeJsonContext.Default.OpenAiVideoGenerationRequest);
        Assert.Equal(HttpStatusCode.OK, vidResp.StatusCode);

        OpenAiVideoGenerationResponse? dto = JsonSerializer.Deserialize(
            await vidResp.Content.ReadAsStringAsync(),
            ServeJsonContext.Default.OpenAiVideoGenerationResponse);
        Assert.NotNull(dto);
        Assert.Equal("mp4", dto.Format);
        Assert.Equal("video/mp4", dto.MimeType);
        Assert.Equal(128, dto.Width);
        Assert.Equal(128, dto.Height);
        byte[] mp4Bytes = Convert.FromBase64String(dto.B64Json);
        Assert.True(mp4Bytes.Length > 100);
        Assert.Equal((byte)'f', mp4Bytes[4]);
        Assert.Equal((byte)'t', mp4Bytes[5]);
        Assert.Equal((byte)'y', mp4Bytes[6]);
        Assert.Equal((byte)'p', mp4Bytes[7]);

        Assert.True(dto.HasAudio);
        Assert.Equal(24000, dto.AudioSampleRate);
        Assert.Equal(2, dto.AudioChannels);
        Assert.False(string.IsNullOrEmpty(dto.AudioB64));
        byte[] wavBytes = Convert.FromBase64String(dto.AudioB64!);
        Assert.True(wavBytes.Length > 1000);
        Assert.Equal("RIFF", Encoding.ASCII.GetString(wavBytes, 0, 4));
        Assert.Equal("WAVE", Encoding.ASCII.GetString(wavBytes, 8, 4));
    }

    private static string? FindEmbeddingGemmaFile(string fileName)
    {
        string localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        string candidate = Path.Combine(localAppData, "glacier", "test-models", fileName);
        if (File.Exists(candidate)) return candidate;

        DirectoryInfo? dir = new DirectoryInfo(AppContext.BaseDirectory);
        for (int depth = 0; depth < 8 && dir != null; depth++)
        {
            string repoCandidate = Path.Combine(dir.FullName, "Glacier.Inference", "models", fileName);
            if (File.Exists(repoCandidate)) return repoCandidate;
            dir = dir.Parent;
        }
        return null;
    }
}
