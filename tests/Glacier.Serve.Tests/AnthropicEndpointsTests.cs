using System;
using System.Collections.Generic;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Net.Sockets;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Serve.Inference.Batching;
using Glacier.Serve.Inference.Http;
using Glacier.Serve.Server;
using Xunit;

namespace Glacier.Serve.Tests;

public sealed class AnthropicEndpointsTests
{
    [Fact]
    public async Task Messages_NonStreamingAndToolValidation_ReturnExactAnthropicShape()
    {
        var backend = new StubAnthropicBackend(req =>
        {
            if (req.Tools.HasValue)
            {
                bool invalid = req.Messages!.Any(m => m.Content?.Contains("BAD_ARGS", StringComparison.Ordinal) == true);
                string args = invalid ? """{"wrong":123}""" : """{"city":"London"}""";
                return new AnthropicCompletionResult(
                    "abc123",
                    "glacier-test",
                    $"<tool_call>{{\"name\":\"get_weather\",\"arguments\":{args}}}</tool_call>",
                    18,
                    12,
                    "stop");
            }
            return new AnthropicCompletionResult("txt1", "glacier-test", "Hello from Glacier!", 10, 4, "stop");
        });

        int port = GetAvailablePort();
        using var app = GlacierServeApp.CreateBuilder().UseHost("127.0.0.1").UsePort(port).Build();
        app.MapAnthropicEndpoints(backend, "glacier-test");
        using var cts = new CancellationTokenSource();
        Task serverTask = app.StartAsync(cts.Token);

        try
        {
            using var client = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{port}") };

            // 1. Plain text with system content array + thinking block
            using HttpResponseMessage textResp = await PostJsonAsync(client, "/v1/messages", """
                {
                  "model": "glacier-test",
                  "max_tokens": 64,
                  "system": [{"type":"text","text":"Be brief."}],
                  "thinking": {"type":"enabled","budget_tokens":128},
                  "messages": [{"role":"user","content":"Hi"}]
                }
                """);
            Assert.Equal(HttpStatusCode.OK, textResp.StatusCode);
            using (JsonDocument doc = JsonDocument.Parse(await textResp.Content.ReadAsStringAsync()))
            {
                Assert.Equal("message", doc.RootElement.GetProperty("type").GetString());
                Assert.Equal("assistant", doc.RootElement.GetProperty("role").GetString());
                Assert.Equal("end_turn", doc.RootElement.GetProperty("stop_reason").GetString());
                Assert.StartsWith("msg_", doc.RootElement.GetProperty("id").GetString());
                Assert.Equal("Hello from Glacier!", doc.RootElement.GetProperty("content")[0].GetProperty("text").GetString());
            }

            // 2. Valid tool_use response
            using HttpResponseMessage toolOk = await PostJsonAsync(client, "/v1/messages", """
                {
                  "max_tokens": 64,
                  "messages": [{"role":"user","content":"Weather?"}],
                  "tools": [{
                    "name": "get_weather",
                    "description": "Get city weather",
                    "input_schema": {
                      "type": "object",
                      "required": ["city"],
                      "properties": { "city": { "type": "string" } }
                    }
                  }]
                }
                """);
            Assert.Equal(HttpStatusCode.OK, toolOk.StatusCode);
            Assert.Equal("true", toolOk.Headers.GetValues("X-Glacier-Tool-Valid").Single());
            using (JsonDocument doc = JsonDocument.Parse(await toolOk.Content.ReadAsStringAsync()))
            {
                Assert.Equal("tool_use", doc.RootElement.GetProperty("stop_reason").GetString());
                JsonElement block = doc.RootElement.GetProperty("content")[0];
                Assert.Equal("tool_use", block.GetProperty("type").GetString());
                Assert.Equal("get_weather", block.GetProperty("name").GetString());
                Assert.Equal("London", block.GetProperty("input").GetProperty("city").GetString());
            }

            // 3. Invalid tool_use arguments flagged via header
            using HttpResponseMessage toolBad = await PostJsonAsync(client, "/v1/messages", """
                {
                  "max_tokens": 64,
                  "messages": [{"role":"user","content":"BAD_ARGS"}],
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
            Assert.Equal(HttpStatusCode.OK, toolBad.StatusCode);
            Assert.Equal("false", toolBad.Headers.GetValues("X-Glacier-Tool-Valid").Single());

            // 4. count_tokens endpoint
            using HttpResponseMessage countResp = await PostJsonAsync(client, "/v1/messages/count_tokens", """
                {"system":"sys","messages":[{"role":"user","content":"Count these input tokens please."}]}
                """);
            Assert.Equal(HttpStatusCode.OK, countResp.StatusCode);
            using (JsonDocument doc = JsonDocument.Parse(await countResp.Content.ReadAsStringAsync()))
            {
                Assert.True(doc.RootElement.GetProperty("input_tokens").GetInt32() > 0);
            }

            // 5. Missing max_tokens returns Anthropic 400 error JSON
            using HttpResponseMessage badReq = await PostJsonAsync(client, "/v1/messages", """
                {"messages":[{"role":"user","content":"hi"}]}
                """);
            Assert.Equal(HttpStatusCode.BadRequest, badReq.StatusCode);
            using (JsonDocument doc = JsonDocument.Parse(await badReq.Content.ReadAsStringAsync()))
            {
                Assert.Equal("error", doc.RootElement.GetProperty("type").GetString());
                Assert.Equal("invalid_request_error", doc.RootElement.GetProperty("error").GetProperty("type").GetString());
            }
        }
        finally
        {
            cts.Cancel();
            try { await serverTask; } catch (OperationCanceledException) { }
        }
    }

    [Fact]
    public async Task Messages_StreamingAndOverloadGuard_EmitExpectedSseAnd529()
    {
        var backend = new StubAnthropicBackend(_ => new AnthropicCompletionResult("s1", "glacier-test", "ok", 5, 2, "stop"));
        using var admission = new InferenceAdmissionController(new InferenceAdmissionOptions
        {
            MaxVramBudgetBytes = 50,
            BytesPerKvToken = 10,
            MaxConcurrentRequests = 1,
        });

        int port = GetAvailablePort();
        using var app = GlacierServeApp.CreateBuilder().UseHost("127.0.0.1").UsePort(port).Build();
        app.MapAnthropicEndpoints(backend, "glacier-test", admission);
        using var cts = new CancellationTokenSource();
        Task serverTask = app.StartAsync(cts.Token);

        try
        {
            using var client = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{port}") };

            // Streaming SSE sequence (fits in 50-byte budget: 1+2=3 tokens -> 30 bytes)
            using HttpResponseMessage sseResp = await PostJsonAsync(client, "/v1/messages", """
                {"max_tokens":2,"stream":true,"messages":[{"role":"user","content":"hi"}]}
                """);
            Assert.Equal(HttpStatusCode.OK, sseResp.StatusCode);
            string sseBody = await sseResp.Content.ReadAsStringAsync();
            int iStart = sseBody.IndexOf("event: message_start", StringComparison.Ordinal);
            int iBlockStart = sseBody.IndexOf("event: content_block_start", StringComparison.Ordinal);
            int iDelta = sseBody.IndexOf("event: content_block_delta", StringComparison.Ordinal);
            int iBlockStop = sseBody.IndexOf("event: content_block_stop", StringComparison.Ordinal);
            int iMsgDelta = sseBody.IndexOf("event: message_delta", StringComparison.Ordinal);
            int iMsgStop = sseBody.IndexOf("event: message_stop", StringComparison.Ordinal);
            Assert.True(iStart >= 0 && iStart < iBlockStart && iBlockStart < iDelta && iDelta < iBlockStop && iBlockStop < iMsgDelta && iMsgDelta < iMsgStop);

            // Oversized request triggers OOM-safe 529 overloaded_error + Retry-After
            using HttpResponseMessage overloaded = await PostJsonAsync(client, "/v1/messages", """
                {"max_tokens":20,"messages":[{"role":"user","content":"too big"}]}
                """);
            Assert.Equal(529, (int)overloaded.StatusCode);
            Assert.True(overloaded.Headers.Contains("Retry-After"));
            using JsonDocument doc = JsonDocument.Parse(await overloaded.Content.ReadAsStringAsync());
            Assert.Equal("overloaded_error", doc.RootElement.GetProperty("error").GetProperty("type").GetString());
        }
        finally
        {
            cts.Cancel();
            try { await serverTask; } catch (OperationCanceledException) { }
        }
    }

    private static Task<HttpResponseMessage> PostJsonAsync(HttpClient client, string path, string json) =>
        client.PostAsync(path, new StringContent(json, Encoding.UTF8, "application/json"));

    private static int GetAvailablePort()
    {
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        return ((IPEndPoint)listener.LocalEndpoint).Port;
    }

    private sealed class StubAnthropicBackend(Func<InferenceRequest, AnthropicCompletionResult> handler) : IAnthropicCompletionBackend
    {
        public Task<AnthropicCompletionResult> CompleteAsync(InferenceRequest request, string defaultModelName, CancellationToken cancellationToken)
            => Task.FromResult(handler(request));

        public async IAsyncEnumerable<string> StreamAsync(
            InferenceRequest request,
            string defaultModelName,
            Action<string, string, int, int, string> onMetadata,
            [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            onMetadata("stream1", defaultModelName, 5, 0, "stop");
            yield return "Hello ";
            yield return "Anthropic";
            onMetadata("stream1", defaultModelName, 5, 2, "stop");
            await Task.CompletedTask;
        }

        public int EstimateTokens(InferenceRequest request) => AnthropicEndpoints.EstimateInputTokens(request);
    }
}
