using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Net;
using System.Net.Http;
using System.Net.Sockets;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Inference.Gguf;
using Glacier.Inference.Grammar;
using Glacier.Inference.Model;
using Glacier.Inference.Sampling;
using Glacier.Inference.Tokenizer;
using Glacier.Serve.Inference.Batching;
using Glacier.Serve.Inference.Http;
using Glacier.Serve.Inference.PagedAttention;
using Glacier.Serve.Inference.Validation;
using Glacier.Serve.Server;
using Xunit;

namespace Glacier.Serve.Tests;

public sealed class Pillar25ServeGrammarParityTests
{
    private static (GrammarVocabulary Vocab, Dictionary<string, int> Map, int EosId) BuildTestVocab()
    {
        var pieces = new List<byte[]>();
        var map = new Dictionary<string, int>(StringComparer.Ordinal);
        void Add(string s)
        {
            map[s] = pieces.Count;
            pieces.Add(Encoding.UTF8.GetBytes(s));
        }

        for (int b = 0x20; b <= 0x7E; b++) Add(((char)b).ToString());
        Add(": ");
        Add(", ");
        Add("\": ");
        Add("true");
        Add("false");
        Add("null");
        Add("city");
        Add("London");
        Add("name");
        Add("arguments");
        Add("get_weather");
        Add("<tool_call>");
        Add("</tool_call>");
        Add("«click!");
        Add("«type!");
        Add("«done»");
        Add("«");
        Add("»");
        Add("<think>");
        Add("</think>");

        int eosId = pieces.Count;
        pieces.Add(Array.Empty<byte>());
        map["<eos>"] = eosId;

        var vocab = GrammarVocabulary.FromByteTable(
            "serve-p25-test-vocab",
            pieces.ToArray(),
            [eosId],
            thinkStartTokenId: map["<think>"],
            thinkEndTokenId: map["</think>"]);
        return (vocab, map, eosId);
    }

    [Fact]
    public void OpenAiResponseFormatStrictJsonSchema_CompilesAndEnforces100PercentValidOutput()
    {
        var (vocab, map, eosId) = BuildTestVocab();
        using var rfDoc = JsonDocument.Parse("""
            {
              "type": "json_schema",
              "json_schema": {
                "name": "weather_verdict",
                "strict": true,
                "schema": {
                  "type": "object",
                  "required": ["city", "ok"],
                  "properties": {
                    "city": { "type": "string", "minLength": 2, "maxLength": 12 },
                    "ok": { "type": "boolean" }
                  }
                }
              }
            }
            """);

        var req = new InferenceRequest { ResponseFormat = rfDoc.RootElement.Clone(), EnableThinking = false };
        using var grammar = RequestGrammarResolver.TryCompileForRequest(req, vocab, promptStartsInThink: false, isGemmaChannel: false, cache: new GrammarCache());
        Assert.NotNull(grammar);

        // Decode with adversarial logits trying to emit non-JSON tokens
        var sampler = new Sampler(77);
        var state = grammar!.InitialState;
        var mask = new uint[grammar.MaskWordCount];
        var sb = new StringBuilder();
        var rng = new Random(99);

        for (int step = 0; step < 64; step++)
        {
            grammar.FillNextTokenMask(state, mask);
            var logits = new float[vocab.VocabSize];
            for (int i = 0; i < logits.Length; i++) logits[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            logits[map["«"]] = 100f;
            logits[map["London"]] = 5f;
            logits[map["true"]] = 5f;
            logits[eosId] = 6f;

            int tok = sampler.Sample(logits, SamplingOptions.Greedy, ReadOnlySpan<int>.Empty, mask);
            Assert.True(grammar.TryAdvance(state, tok, out var next));
            state = next;
            if (tok == eosId) break;
            sb.Append(Encoding.UTF8.GetString(vocab.TokenBytes[tok]));
        }

        string generated = sb.ToString();
        ToolCallValidationReport report = ToolCallContractValidator.ValidateResponseFormat(generated, req.ResponseFormat);
        Assert.True(report.IsValid, $"Grammar-constrained output failed post-hoc validator: {string.Join("; ", report.Errors)} | output={generated}");
    }

    [Theory]
    [InlineData("""{"type":"json_schema","json_schema":{"name":"bad","strict":true,"schema":{"type":"object","patternProperties":{"^a":{"type":"string"}}}}}""")]
    [InlineData("""{"type":"json_schema","json_schema":{"name":"bad","strict":true,"schema":{"$ref":"#/$defs/x"}}}""")]
    [InlineData("""{"type":"json_schema","json_schema":{"name":"bad","strict":true,"schema":{"not":{"type":"null"}}}}""")]
    [InlineData("""{"type":"json_schema","json_schema":{"name":"bad","strict":true,"schema":{"type":"array","uniqueItems":true,"items":{"type":"string"}}}}""")]
    public void UnsupportedSchemaKeywords_RejectExplicitlyWithHttp400InvalidRequestError(string rfJson)
    {
        using var rfDoc = JsonDocument.Parse(rfJson);
        var req = new InferenceRequest { ResponseFormat = rfDoc.RootElement.Clone(), EnableThinking = false };

        var ex = Assert.Throws<GrammarCompilationException>(() => RequestGrammarResolver.ValidateRequestConstraints(req));
        Assert.Equal(GrammarCompileErrorCode.UnsupportedKeyword, ex.ErrorCode);
        Assert.Equal(400, ex.HttpStatusCode);
        Assert.Equal("invalid_request_error", ex.ApiErrorType);
    }

    [Fact]
    public void FlashCuaRilResponseFormat_CompilesAndExceeds100TokensPerSecond()
    {
        var (vocab, map, eosId) = BuildTestVocab();
        using var rfDoc = JsonDocument.Parse("""{ "type": "flashcua_ril" }""");
        var req = new InferenceRequest { ResponseFormat = rfDoc.RootElement.Clone(), EnableThinking = false };

        using var grammar = RequestGrammarResolver.TryCompileForRequest(req, vocab, promptStartsInThink: false, isGemmaChannel: false, cache: new GrammarCache());
        Assert.NotNull(grammar);

        string[] sequence = ["«click!", "5", "1", "1", ",", "4", "1", "3", "»"];
        var mask = new uint[grammar!.MaskWordCount];
        var sw = Stopwatch.StartNew();
        const int rounds = 200;
        int totalTokens = 0;

        for (int r = 0; r < rounds; r++)
        {
            var st = grammar.InitialState;
            foreach (string piece in sequence)
            {
                grammar.FillNextTokenMask(st, mask);
                int tid = map[piece];
                Assert.True(grammar.IsTokenAllowed(st, tid));
                Assert.True(grammar.TryAdvance(st, tid, out st));
                totalTokens++;
            }
            Assert.True(grammar.IsAccepting(st));
            Assert.True(grammar.IsTokenAllowed(st, eosId));
        }
        sw.Stop();

        double tokPerSec = totalTokens / Math.Max(1e-6, sw.Elapsed.TotalSeconds);
        Assert.True(tokPerSec > 100.0, $"FlashCUA RIL grammar decode throughput ({tokPerSec:F1} tok/s) below 100 tok/s gate.");
    }

    [Fact]
    public void StrictTools_AutoToolChoice_ArmsOnOpenTagAndAcceptsClosingToolCallTag()
    {
        var (vocab, map, eosId) = BuildTestVocab();
        using var toolsDoc = JsonDocument.Parse("""
            [
              {
                "type": "function",
                "function": {
                  "name": "get_weather",
                  "strict": true,
                  "parameters": {
                    "type": "object",
                    "required": ["city"],
                    "additionalProperties": false,
                    "properties": {
                      "city": { "type": "string", "minLength": 2 }
                    }
                  }
                }
              }
            ]
            """);
        using var tcDoc = JsonDocument.Parse(""" "auto" """);

        var req = new InferenceRequest
        {
            Tools = toolsDoc.RootElement.Clone(),
            ToolChoice = tcDoc.RootElement.Clone(),
            EnableThinking = false
        };

        using var grammar = RequestGrammarResolver.TryCompileForRequest(req, vocab, promptStartsInThink: false, isGemmaChannel: false, cache: new GrammarCache());
        Assert.NotNull(grammar);

        // 1. Starts dormant during free-form prose until <tool_call>
        var state = grammar!.InitialState;
        Assert.True(grammar.IsDormant(state));
        Assert.True(grammar.IsTokenAllowed(state, map["L"]));
        Assert.True(grammar.TryAdvance(state, map["L"], out state));
        Assert.True(grammar.IsDormant(state));

        // 2. Emitting <tool_call> immediately arms the strict tool-call JSON body + closing </tool_call>
        Assert.True(grammar.TryAdvance(state, map["<tool_call>"], out state));
        Assert.False(grammar.IsDormant(state));
        Assert.False(grammar.IsTokenAllowed(state, map["L"]));
        Assert.True(grammar.IsTokenAllowed(state, map["{"]));

        string[] bodyTokens =
        [
            "{", "\"", "name", "\": ", "\"", "get_weather", "\"", ", ",
            "\"", "arguments", "\": ", "{", "\"", "city", "\": ", "\"", "London", "\"", "}", "}"
        ];
        foreach (string piece in bodyTokens)
        {
            Assert.True(grammar.IsTokenAllowed(state, map[piece]), $"Expected '{piece}' to be allowed in tool_call body.");
            Assert.True(grammar.TryAdvance(state, map[piece], out state));
        }

        // Before </tool_call>, EOS is disallowed and closing </tool_call> MUST be allowed!
        Assert.False(grammar.IsAccepting(state));
        Assert.False(grammar.IsTokenAllowed(state, eosId));
        Assert.True(grammar.IsTokenAllowed(state, map["</tool_call>"]));

        Assert.True(grammar.TryAdvance(state, map["</tool_call>"], out state));
        Assert.True(grammar.IsAccepting(state));
        Assert.True(grammar.IsTokenAllowed(state, eosId));
    }

    [Fact]
    public async Task AnthropicEndpoints_ForcedToolChoiceAndUnsupportedKeywordRejection_AndMismatchAlert()
    {
        ToolCallContractValidator.ResetGrammarMismatchCount();
        var alerts = new List<string>();
        void OnAlert(string ctx, IReadOnlyList<string> errs) => alerts.Add($"{ctx}: {string.Join("; ", errs)}");
        ToolCallContractValidator.OnGrammarValidationMismatch += OnAlert;

        InferenceRequest? capturedReq = null;
        var backend = new StubBackend(req =>
        {
            capturedReq = req;
            if (req.Messages is { Count: > 0 } && req.Messages[^1].Content?.Contains("TRIGGER_MISMATCH", StringComparison.Ordinal) == true)
            {
                // Simulate a defense-in-depth mismatch where a forced tool_choice returned invalid args
                return new AnthropicCompletionResult("m1", "glacier-test", """<tool_call>{"name":"get_weather","arguments":{"bad":1}}</tool_call>""", 12, 8, "stop");
            }
            return new AnthropicCompletionResult("ok1", "glacier-test", """<tool_call>{"name":"get_weather","arguments":{"city":"London"}}</tool_call>""", 12, 8, "stop");
        });

        int port = GetAvailablePort();
        using var app = GlacierServeApp.CreateBuilder().UseHost("127.0.0.1").UsePort(port).Build();
        app.MapAnthropicEndpoints(backend, "glacier-test");
        using var cts = new CancellationTokenSource();
        Task serverTask = app.StartAsync(cts.Token);

        try
        {
            using var client = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{port}") };

            // 1. Forced Anthropic tool_choice forwards cleanly and compiles grammar
            using var okResp = await PostJsonAsync(client, "/v1/messages", """
                {
                  "model": "glacier-test",
                  "max_tokens": 64,
                  "messages": [{"role":"user","content":"Check London"}],
                  "tool_choice": {"type":"tool","name":"get_weather"},
                  "tools": [{
                    "name": "get_weather",
                    "description": "Weather lookup",
                    "input_schema": {
                      "type": "object",
                      "required": ["city"],
                      "additionalProperties": false,
                      "properties": { "city": { "type": "string", "minLength": 2 } }
                    }
                  }]
                }
                """);
            Assert.Equal(HttpStatusCode.OK, okResp.StatusCode);
            Assert.True(okResp.Headers.TryGetValues("X-Glacier-Tool-Valid", out var tv) && string.Join("", tv) == "true");
            Assert.NotNull(capturedReq);
            Assert.True(capturedReq!.ToolChoice.HasValue);

            var (vocab, _, _) = BuildTestVocab();
            using var compiledToolGrammar = RequestGrammarResolver.TryCompileForRequest(capturedReq, vocab, promptStartsInThink: false, isGemmaChannel: false, cache: new GrammarCache());
            Assert.NotNull(compiledToolGrammar);

            // 2. Unsupported schema keyword inside Anthropic forced tool_choice -> HTTP 400 invalid_request_error
            using var badResp = await PostJsonAsync(client, "/v1/messages", """
                {
                  "model": "glacier-test",
                  "max_tokens": 64,
                  "messages": [{"role":"user","content":"Check"}],
                  "tool_choice": {"type":"tool","name":"get_weather"},
                  "tools": [{
                    "name": "get_weather",
                    "input_schema": {
                      "type": "object",
                      "patternProperties": { "^x": { "type": "string" } }
                    }
                  }]
                }
                """);
            Assert.Equal(HttpStatusCode.BadRequest, badResp.StatusCode);
            string badBody = await badResp.Content.ReadAsStringAsync();
            Assert.Contains("invalid_request_error", badBody, StringComparison.Ordinal);
            Assert.Contains("patternProperties", badBody, StringComparison.Ordinal);

            // 3. Defense-in-depth mismatch triggers loud metric counter & X-Glacier-Grammar-Mismatch header
            using var mismatchResp = await PostJsonAsync(client, "/v1/messages", """
                {
                  "model": "glacier-test",
                  "max_tokens": 64,
                  "messages": [{"role":"user","content":"TRIGGER_MISMATCH"}],
                  "tool_choice": {"type":"tool","name":"get_weather"},
                  "tools": [{
                    "name": "get_weather",
                    "input_schema": {
                      "type": "object",
                      "required": ["city"],
                      "additionalProperties": false,
                      "properties": { "city": { "type": "string" } }
                    }
                  }]
                }
                """);
            Assert.Equal(HttpStatusCode.OK, mismatchResp.StatusCode);
            Assert.True(mismatchResp.Headers.TryGetValues("X-Glacier-Grammar-Mismatch", out var mm) && string.Join("", mm) == "true");
            Assert.True(ToolCallContractValidator.GrammarMismatchCount >= 1);
            Assert.NotEmpty(alerts);
        }
        finally
        {
            ToolCallContractValidator.OnGrammarValidationMismatch -= OnAlert;
            cts.Cancel();
            try { await serverTask; } catch (OperationCanceledException) { }
        }
    }

    [Fact]
    public async Task OpenAiEndpoints_ContinuousBatchEngine_EnforcesStrictJsonSchemaAndRejectsUnsupportedKeywordWith400()
    {
        string tmpDir = M4aTestHelpers.CreateTempDirectory("p25_serve_e2e");
        string ggufPath = System.IO.Path.Combine(tmpDir, "tiny.gguf");
        try
        {
            // Minimal GPT-2 byte vocabulary containing all ASCII printable chars + <|im_end|>
            var tokens = new List<string>();
            for (int b = 0x20; b <= 0x7E; b++)
            {
                char ch = b == ' ' ? '\u0120' : (char)b;
                tokens.Add(ch.ToString());
            }
            tokens.Add("true");
            tokens.Add("false");
            tokens.Add("ok");
            int bosId = tokens.Count;
            tokens.Add("<|im_start|>");
            int eosId = tokens.Count;
            tokens.Add("<|im_end|>");

            // Give deterministic positive hidden state (dim 0 = +1) so dot(h, outW[v]) == bias[v] exactly!
            int vocabSize = tokens.Count;
            var embd = new float[vocabSize * 16];
            var outW = new float[vocabSize * 16];
            for (int v = 0; v < vocabSize; v++)
            {
                embd[v * 16 + 0] = 1.0f;
                string tok = tokens[v];
                float bias = tok switch
                {
                    "!" => 5.0f, // Illegal everywhere outside strings -> must be blocked by grammar bitmask
                    "{" or "}" or "\"" or ":" or "ok" or "true" or "<|im_end|>" => 1.5f,
                    "\u0120" => -5.0f, // Avoid spinning on whitespace
                    _ => 0.1f
                };
                outW[v * 16 + 0] = bias;
            }

            M4aTestHelpers.WriteSyntheticGguf(
                ggufPath,
                tokens.ToArray(),
                eosTokenId: eosId,
                bosTokenId: bosId,
                dim: 16,
                ffnDim: 32,
                nHeads: 2,
                nHeadsKv: 2,
                layerCount: 1,
                tokenEmbeddings: embd,
                outputWeights: outW);

            using var engine = new ContinuousBatchEngine(ggufPath, totalKvBlocks: 32, maxBatchSize: 2, maxSeqLen: 128, useGpu: false);
            int port = M4aTestHelpers.GetFreeTcpPort();
            using var app = GlacierServeApp.CreateBuilder().UseHost("127.0.0.1").UsePort(port).Build();
            app.MapOpenAiEndpoints(engine, "tiny-p25");

            using var cts = new CancellationTokenSource();
            Task serverTask = app.StartAsync(cts.Token);

            try
            {
                using var client = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{port}") };

                // 1. Strict response_format json_schema generates 100% valid JSON despite random synthetic weights!
                using var okResp = await PostJsonAsync(client, "/v1/chat/completions", """
                    {
                      "model": "tiny-p25",
                      "temperature": 0.0,
                      "max_tokens": 32,
                      "messages": [{"role":"user","content":"status"}],
                      "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                          "name": "ping",
                          "strict": true,
                          "schema": {
                            "type": "object",
                            "required": ["ok"],
                            "additionalProperties": false,
                            "properties": {
                              "ok": { "type": "boolean" }
                            }
                          }
                        }
                      }
                    }
                    """);
                Assert.Equal(HttpStatusCode.OK, okResp.StatusCode);
                Assert.True(okResp.Headers.TryGetValues("X-Glacier-Schema-Valid", out var sv) && string.Join("", sv) == "true");
                Assert.False(okResp.Headers.Contains("X-Glacier-Grammar-Mismatch"));

                string okBody = await okResp.Content.ReadAsStringAsync();
                using var respDoc = JsonDocument.Parse(okBody);
                string content = respDoc.RootElement.GetProperty("choices")[0].GetProperty("message").GetProperty("content").GetString()!;
                using var payloadDoc = JsonDocument.Parse(content);
                Assert.Equal(JsonValueKind.Object, payloadDoc.RootElement.ValueKind);
                Assert.True(payloadDoc.RootElement.TryGetProperty("ok", out var okEl));
                Assert.True(okEl.ValueKind is JsonValueKind.True or JsonValueKind.False);

                // 2. Unsupported schema keyword returns HTTP 400 invalid_request_error
                using var badResp = await PostJsonAsync(client, "/v1/chat/completions", """
                    {
                      "model": "tiny-p25",
                      "max_tokens": 16,
                      "messages": [{"role":"user","content":"status"}],
                      "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                          "name": "bad_schema",
                          "strict": true,
                          "schema": {
                            "type": "object",
                            "patternProperties": { "^x": { "type": "string" } }
                          }
                        }
                      }
                    }
                    """);
                Assert.Equal(HttpStatusCode.BadRequest, badResp.StatusCode);
                string badBody = await badResp.Content.ReadAsStringAsync();
                Assert.Contains("invalid_request_error", badBody, StringComparison.Ordinal);
                Assert.Contains("patternProperties", badBody, StringComparison.Ordinal);
            }
            finally
            {
                cts.Cancel();
                try { await serverTask; } catch (OperationCanceledException) { }
            }
        }
        finally
        {
            try { System.IO.Directory.Delete(tmpDir, recursive: true); } catch { }
        }
    }

    private static async Task<HttpResponseMessage> PostJsonAsync(HttpClient client, string path, string json)
    {
        using var content = new StringContent(json, Encoding.UTF8, "application/json");
        return await client.PostAsync(path, content);
    }

    private static int GetAvailablePort()
    {
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        return ((IPEndPoint)listener.LocalEndpoint).Port;
    }

    private sealed class StubBackend(Func<InferenceRequest, AnthropicCompletionResult> handler) : IAnthropicCompletionBackend
    {
        public Task<AnthropicCompletionResult> CompleteAsync(InferenceRequest request, string defaultModelName, CancellationToken cancellationToken)
            => Task.FromResult(handler(request));

        public async IAsyncEnumerable<string> StreamAsync(
            InferenceRequest request,
            string defaultModelName,
            Action<string, string, int, int, string> onMetadata,
            [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            AnthropicCompletionResult r = handler(request);
            onMetadata(r.RequestId, r.Model, r.InputTokens, r.OutputTokens, r.FinishReason);
            yield return r.Text;
            await Task.CompletedTask;
        }

        public int EstimateTokens(InferenceRequest request) => AnthropicEndpoints.EstimateInputTokens(request);
    }
}
