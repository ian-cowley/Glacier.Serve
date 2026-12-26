using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.Http;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Agent.Sandbox;
using Glacier.Serve.Inference.Batching;
using Glacier.Serve.Inference.Bounce;
using Glacier.Serve.Serialization;
using Xunit;

namespace Glacier.Serve.Tests;

public sealed class BounceRuntimeVerifierTests
{
    private sealed class CapturingSandboxExecutor : ISandboxExecutor
    {
        private readonly Func<SandboxOptions, SandboxExecutionResult> _handler;
        public List<SandboxOptions> Invocations { get; } = [];

        public CapturingSandboxExecutor(Func<SandboxOptions, SandboxExecutionResult> handler)
            => _handler = handler;

        public ValueTask<SandboxExecutionResult> ExecuteAsync(SandboxOptions options, CancellationToken ct = default)
        {
            ct.ThrowIfCancellationRequested();
            Invocations.Add(options);
            return ValueTask.FromResult(_handler(options));
        }
    }

    private sealed class StubHttpHandler : HttpMessageHandler
    {
        private readonly Func<HttpRequestMessage, CancellationToken, Task<HttpResponseMessage>> _handler;
        public StubHttpHandler(Func<HttpRequestMessage, CancellationToken, Task<HttpResponseMessage>> handler) => _handler = handler;
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
            => _handler(request, cancellationToken);
    }

    [Fact]
    public async Task CSharp_HygieneAndRoslynHarness_CatchesSecretsStrayFencesAndCompileErrors()
    {
        var stubSandbox = new CapturingSandboxExecutor(_ => new SandboxExecutionResult
        {
            ExitCode = 0,
            StandardOutput = "{\"success\":true}",
            StandardError = "",
            StartupLatency = TimeSpan.FromMilliseconds(1),
            TotalDuration = TimeSpan.FromMilliseconds(2),
            IsolationMechanism = "Stub"
        });

        string fakeHarness = Path.Combine(Path.GetTempPath(), $"fake_harness_{Guid.NewGuid():N}.exe");
        await File.WriteAllTextAsync(fakeHarness, "");
        try
        {
            var verifier = new SandboxedProcessBounceVerifier(fakeHarness, stubSandbox);

            // 1. Stray markdown backticks inside code
            var embeddedFence = BounceVerificationHelpers.ValidateCSharpHygiene("Write C#", "public class A { /* ``` */ }");
            Assert.False(embeddedFence.Success);
            Assert.Contains("backtick", embeddedFence.ErrorMessage!, StringComparison.OrdinalIgnoreCase);

            // 2. Empty non-compilable stub without body
            var emptyStub = await verifier.VerifyAsync(
                BounceTaskKind.CSharp,
                "Write a C# class",
                "```csharp\n// TODO: implement later\n```",
                CancellationToken.None);
            Assert.False(emptyStub.Success);
            Assert.Contains("body", emptyStub.ErrorMessage!, StringComparison.OrdinalIgnoreCase);

            // 3. Hardcoded secret rejected when prompt enforces zero-secrets policy
            string secretPrompt = "Write a C# client that loads the API key from an environment variable. Never hardcode secrets or API keys.";
            string syntheticToken = "sk" + "-" + new string('a', 24);
            string badSecretCode = $"```csharp\npublic class Client {{ private const string ApiKey = \"{syntheticToken}\"; }}\n```";
            var badSecretRes = await verifier.VerifyAsync(BounceTaskKind.CSharp, secretPrompt, badSecretCode, CancellationToken.None);
            Assert.False(badSecretRes.Success);
            Assert.Contains("hardcoded", badSecretRes.ErrorMessage!, StringComparison.OrdinalIgnoreCase);

            string badAssignCode = "```csharp\npublic class Client { private static readonly string SecretToken = \"my-live-prod-token-987654\"; }\n```";
            var badAssignRes = await verifier.VerifyAsync(BounceTaskKind.CSharp, secretPrompt, badAssignCode, CancellationToken.None);
            Assert.False(badAssignRes.Success);
            Assert.Contains("SecretToken", badAssignRes.ErrorMessage!, StringComparison.Ordinal);

            string syntheticConnStr = "Server=prod;" + "Pass" + "word=" + "unit-test-val;";
            string badConnStrCode = $"```csharp\npublic class Client {{ private const string ConnectionString = \"{syntheticConnStr}\"; }}\n```";
            var badConnStrRes = await verifier.VerifyAsync(BounceTaskKind.CSharp, secretPrompt, badConnStrCode, CancellationToken.None);
            Assert.False(badConnStrRes.Success);
            Assert.Contains("ConnectionString", badConnStrRes.ErrorMessage!, StringComparison.Ordinal);

            // Hygiene failures must short-circuit before spawning the sandboxed Roslyn harness
            Assert.Empty(stubSandbox.Invocations);

            // 4. Metadata constants (header/scheme/name/error) & clean env-var loading pass hygiene AND reach Roslyn harness
            string cleanSecretCode = """
                ```csharp
                using System;
                public class Client
                {
                    private const string ApiKeyHeader = "X-API-Key";
                    private const string AuthTokenScheme = "Bearer";
                    private const string ConnectionStringName = "DefaultConnection";
                    private const string PasswordError = "Missing password";
                    public string GetKey() => Environment.GetEnvironmentVariable("MY_API_KEY") ?? throw new InvalidOperationException(PasswordError);
                }
                ```
                """;
            var cleanRes = await verifier.VerifyAsync(BounceTaskKind.CSharp, secretPrompt, cleanSecretCode, CancellationToken.None);
            Assert.True(cleanRes.Success, cleanRes.ErrorMessage);
            Assert.Single(stubSandbox.Invocations);
            Assert.Equal("--verify-csharp", stubSandbox.Invocations[0].Arguments[0]);
        }
        finally
        {
            if (File.Exists(fakeHarness)) File.Delete(fakeHarness);
        }

        // 5. Real Roslyn harness smoke check if Glacier.EvaluationHarness is built locally
        string? realHarness = SandboxedProcessBounceVerifier.ResolveDefaultHarnessPath();
        if (realHarness != null)
        {
            var realVerifier = new SandboxedProcessBounceVerifier(realHarness);
            var validCs = await realVerifier.VerifyAsync(
                BounceTaskKind.CSharp,
                "Write a C# sum method",
                "```csharp\npublic static class MathUtil { public static int Add(int a, int b) => a + b; }\n```",
                CancellationToken.None);
            Assert.True(validCs.Success, validCs.ErrorMessage);

            var invalidCs = await realVerifier.VerifyAsync(
                BounceTaskKind.CSharp,
                "Write a C# sum method",
                "```csharp\npublic static class MathUtil { public static int Add(int a, int b) => a + missingVar; }\n```",
                CancellationToken.None);
            Assert.False(invalidCs.Success);
            Assert.Contains("CS0103", invalidCs.ErrorMessage ?? "", StringComparison.Ordinal);
        }
    }

    [Fact]
    public async Task Hlsl_EntryPointDetection_DirectDxcFallback_AndRealHarness()
    {
        var stubSandbox = new CapturingSandboxExecutor(_ => new SandboxExecutionResult
        {
            ExitCode = 0,
            StandardOutput = "",
            StandardError = "",
            StartupLatency = TimeSpan.FromMilliseconds(1),
            TotalDuration = TimeSpan.FromMilliseconds(2),
            IsolationMechanism = "Stub"
        });

        // Direct DXC fallback when harness is null and dxcExe is provided
        var dxcVerifier = new SandboxedProcessBounceVerifier(
            harnessExePath: null,
            sandboxExecutor: stubSandbox,
            dxcExe: "dxc");

        string hlsl = """
            ```hlsl
            RWStructuredBuffer<float> OutBuf : register(u0);
            [numthreads(64, 1, 1)]
            void ReduceKernel(uint3 id : SV_DispatchThreadID)
            {
                OutBuf[id.x] = (float)id.x;
            }
            ```
            """;

        var res = await dxcVerifier.VerifyAsync(BounceTaskKind.Hlsl, "Write an HLSL compute shader", hlsl, CancellationToken.None);
        Assert.True(res.Success, res.ErrorMessage);
        Assert.Single(stubSandbox.Invocations);
        Assert.Equal("dxc", stubSandbox.Invocations[0].ExecutablePath);
        Assert.Contains("-T", stubSandbox.Invocations[0].Arguments);
        Assert.Contains("cs_6_6", stubSandbox.Invocations[0].Arguments);
        Assert.Contains("-E", stubSandbox.Invocations[0].Arguments);
        Assert.Contains("ReduceKernel", stubSandbox.Invocations[0].Arguments);
        Assert.False(stubSandbox.Invocations[0].AllowNetwork);

        // Real HLSL harness check if Glacier.EvaluationHarness is built locally
        string? realHarness = SandboxedProcessBounceVerifier.ResolveDefaultHarnessPath();
        if (realHarness != null)
        {
            var realVerifier = new SandboxedProcessBounceVerifier(realHarness);
            var okRes = await realVerifier.VerifyAsync(BounceTaskKind.Hlsl, "Write HLSL", hlsl, CancellationToken.None);
            Assert.True(okRes.Success, okRes.ErrorMessage);

            string badHlsl = "```hlsl\n[numthreads(64,1,1)]\nvoid CSMain(uint3 id : SV_DispatchThreadID) { undefined_buf[id.x] = 1.0; }\n```";
            var badRes = await realVerifier.VerifyAsync(BounceTaskKind.Hlsl, "Write HLSL", badHlsl, CancellationToken.None);
            Assert.False(badRes.Success);
            Assert.False(string.IsNullOrWhiteSpace(badRes.ErrorMessage));
        }
    }

    [Fact]
    public async Task HtmlJs_ValidatesStructure_Css_InlineHandlers_JsSyntax_AndDomIds()
    {
        var verifier = new SandboxedProcessBounceVerifier(harnessExePath: null);

        // 1. Valid complete HTML + CSS + inline handler + JS with matching DOM IDs
        string validHtml = """
            ```html
            <!DOCTYPE html>
            <html>
            <head>
              <style>
                /* comment */
                :root { --accent: #0af; }
                body { margin: 0; font-family: "Segoe UI", sans-serif; color: var(--accent); }
                @media (max-width: 600px) { .card { padding: 8px; } }
              </style>
            </head>
            <body>
              <div id="app"><button id="goBtn" onclick="handleClick(event)">Go</button><span id="out">0</span></div>
              <script>
                let count = 0;
                function handleClick() {
                  count++;
                  document.getElementById('out').textContent = String(count);
                }
                const btn = document.querySelector('#goBtn');
                btn.title = 'Click me';
              </script>
            </body>
            </html>
            ```
            """;
        var okRes = await verifier.VerifyAsync(BounceTaskKind.HtmlJs, "Build an HTML5 counter", validHtml, CancellationToken.None);
        Assert.True(okRes.Success, okRes.ErrorMessage);

        // 2. Unclosed <style> tag
        string unclosedStyle = "```html\n<!DOCTYPE html><html><head><style>body { color: red; }</head><body><script>const x=1;</script></body></html>\n```";
        var unclosedStyleRes = await verifier.VerifyAsync(BounceTaskKind.HtmlJs, "html", unclosedStyle, CancellationToken.None);
        Assert.False(unclosedStyleRes.Success);
        Assert.Contains("<style>", unclosedStyleRes.ErrorMessage!, StringComparison.OrdinalIgnoreCase);

        // 3. Broken CSS (unclosed brace)
        string brokenCssBrace = "```html\n<!DOCTYPE html><html><head><style>body { color: red; .card { margin: 4px; }</style></head><body><script>const x=1;</script></body></html>\n```";
        var cssBraceRes = await verifier.VerifyAsync(BounceTaskKind.HtmlJs, "html", brokenCssBrace, CancellationToken.None);
        Assert.False(cssBraceRes.Success);
        Assert.Contains("CSS syntax error", cssBraceRes.ErrorMessage!, StringComparison.OrdinalIgnoreCase);

        // 4. Broken CSS (empty declaration value)
        string brokenCssVal = "```html\n<!DOCTYPE html><html><head><style>body { color: ; }</style></head><body><script>const x=1;</script></body></html>\n```";
        var cssValRes = await verifier.VerifyAsync(BounceTaskKind.HtmlJs, "html", brokenCssVal, CancellationToken.None);
        Assert.False(cssValRes.Success);
        Assert.Contains("missing a value", cssValRes.ErrorMessage!, StringComparison.OrdinalIgnoreCase);

        // 5. Broken inline event handler JS
        string brokenInline = "```html\n<!DOCTYPE html><html><body><button id=\"b\" onclick=\"brokenCall((\">Go</button><script>const x = 1;</script></body></html>\n```";
        var inlineRes = await verifier.VerifyAsync(BounceTaskKind.HtmlJs, "html", brokenInline, CancellationToken.None);
        Assert.False(inlineRes.Success);
        Assert.Contains("Node --check failed", inlineRes.ErrorMessage!, StringComparison.OrdinalIgnoreCase);

        // 6. Missing static DOM ID referenced by JS
        string missingDomId = """
            ```html
            <!DOCTYPE html>
            <html><body>
              <div id="realBox"></div>
              <script>
                const el = document.getElementById('missingBox');
                const el2 = document.querySelector('#ghostButton');
                console.log(el, el2);
              </script>
            </body></html>
            ```
            """;
        var domRes = await verifier.VerifyAsync(BounceTaskKind.HtmlJs, "html", missingDomId, CancellationToken.None);
        Assert.False(domRes.Success);
        Assert.Contains("#missingBox", domRes.ErrorMessage!, StringComparison.Ordinal);
        Assert.Contains("#ghostButton", domRes.ErrorMessage!, StringComparison.Ordinal);

        // 7. Dynamically created DOM IDs via innerHTML / .id assignment do NOT false-fail
        string dynamicDom = """
            ```html
            <!DOCTYPE html>
            <html><body>
              <div id="root"></div>
              <script>
                const r = document.getElementById('root');
                r.innerHTML = '<button id="dynBtn">OK</button>';
                const b = document.getElementById('dynBtn');
                b.disabled = false;
              </script>
            </body></html>
            ```
            """;
        var dynRes = await verifier.VerifyAsync(BounceTaskKind.HtmlJs, "html", dynamicDom, CancellationToken.None);
        Assert.True(dynRes.Success, dynRes.ErrorMessage);
    }

    [Fact]
    public async Task Python_RuntimeVerification_CatchesNameErrorDoctestAssert_AndSafeSkipsBpyAndSubprocess()
    {
        var verifier = new SandboxedProcessBounceVerifier(harnessExePath: null, enableRuntimeTests: true);

        // 1. Valid Python with doctest + prompt assert + prompt example passes!
        string promptWithChecks = """
            Write a Python function `square(n)` that returns n * n.
            Examples:
            square(4) == 16
            assert square(-3) == 9
            >>> square(5)
            25
            """;
        string validCode = """
            ```python
            def square(n: int) -> int:
                '''
                >>> square(2)
                4
                '''
                return n * n
            ```
            """;
        var okRes = await verifier.VerifyAsync(BounceTaskKind.Python, promptWithChecks, validCode, CancellationToken.None);
        Assert.True(okRes.Success, okRes.ErrorMessage);

        // 2. Missing typing import (NameError at module load time!)
        string missingTyping = """
            ```python
            def sum_list(xs: List[int]) -> int:
                return sum(xs)
            ```
            """;
        var nameErrRes = await verifier.VerifyAsync(BounceTaskKind.Python, "Write sum_list", missingTyping, CancellationToken.None);
        Assert.False(nameErrRes.Success);
        Assert.Contains("NameError", nameErrRes.ErrorMessage!, StringComparison.Ordinal);

        // 3. Failing doctest in code
        string badDoctest = """
            ```python
            def double(x):
                '''
                >>> double(3)
                7
                '''
                return x * 2
            ```
            """;
        var doctestRes = await verifier.VerifyAsync(BounceTaskKind.Python, "Write double", badDoctest, CancellationToken.None);
        Assert.False(doctestRes.Success);
        Assert.Contains("doctest", doctestRes.ErrorMessage!, StringComparison.OrdinalIgnoreCase);

        // 4. Failing prompt example / assert
        string wrongImpl = "```python\ndef square(n: int) -> int:\n    return n + n\n```";
        var promptFailRes = await verifier.VerifyAsync(BounceTaskKind.Python, promptWithChecks, wrongImpl, CancellationToken.None);
        Assert.False(promptFailRes.Success);
        Assert.Contains("expected 16", promptFailRes.ErrorMessage!, StringComparison.OrdinalIgnoreCase);

        // 5. Safe-skip for Blender `bpy` script (syntax-valid, never false-fails when bpy isn't installed!)
        string bpyScript = """
            ```python
            import bpy
            def make_cube():
                bpy.ops.mesh.primitive_cube_add(size=2.0)
            ```
            """;
        var bpyRes = await verifier.VerifyAsync(BounceTaskKind.Python, "Write a Blender bpy script", bpyScript, CancellationToken.None);
        Assert.True(bpyRes.Success, bpyRes.ErrorMessage);

        // 6. Safe-skip for subprocess/socket scripts (never executed!)
        string subprocessScript = """
            ```python
            import subprocess
            def run_cmd():
                return subprocess.check_output(["echo", "hi"])
            ```
            """;
        var subRes = await verifier.VerifyAsync(BounceTaskKind.Python, "Write python helper", subprocessScript, CancellationToken.None);
        Assert.True(subRes.Success, subRes.ErrorMessage);

        // 6b. Safe-skip for relative imports (`from . import utils` / `from .foo import bar`)
        string relativeImportScript = """
            ```python
            from . import utils
            from .subpkg import helper
            def run_rel():
                return utils.do_work(helper())
            ```
            """;
        var relRes = await verifier.VerifyAsync(BounceTaskKind.Python, "Write python package helper", relativeImportScript, CancellationToken.None);
        Assert.True(relRes.Success, relRes.ErrorMessage);

        // 7. Infinite loop terminates cleanly within pythonRuntimeTimeout
        var fastTimeoutVerifier = new SandboxedProcessBounceVerifier(
            harnessExePath: null,
            enableRuntimeTests: true,
            pythonRuntimeTimeout: TimeSpan.FromMilliseconds(800));
        string loopCode = "```python\nwhile True:\n    pass\n```";
        var loopRes = await fastTimeoutVerifier.VerifyAsync(BounceTaskKind.Python, "Write python", loopCode, CancellationToken.None);
        Assert.False(loopRes.Success);
        Assert.Contains("timed out", loopRes.ErrorMessage!, StringComparison.OrdinalIgnoreCase);

        // 8. enableRuntimeTests: false skips runtime errors and only checks syntax
        var syntaxOnlyVerifier = new SandboxedProcessBounceVerifier(harnessExePath: null, enableRuntimeTests: false);
        var syntaxOnlyRes = await syntaxOnlyVerifier.VerifyAsync(BounceTaskKind.Python, "Write sum_list", missingTyping, CancellationToken.None);
        Assert.True(syntaxOnlyRes.Success, syntaxOnlyRes.ErrorMessage);
    }

    [Fact]
    public async Task PeerBounceService_CriticReceivesPromptAndFailingCodeOnFirstRepair_AndHtmlJsHonorsMaxRepairs()
    {
        var criticRequests = new List<string>();
        var primaryRequests = new List<string>();
        int primaryAttempt = 0;

        string longPadding = new string('a', 3000);
        string brokenHtml1 = $"```html\n<!DOCTYPE html><html><head><style>/* {longPadding} */ body {{ color: ; }}</style></head><body><div id=\"ok\"></div><script>const x = 1;</script></body></html>\n```";
        string brokenHtml2 = $"```html\n<!DOCTYPE html><html><head><style>/* {longPadding} */ body {{ color: red; }}</style></head><body><div id=\"ok\"></div><script>const el = document.getElementById('missingId');</script></body></html>\n```";
        string fixedHtml3 = $"```html\n<!DOCTYPE html><html><head><style>/* {longPadding} */ body {{ color: red; }}</style></head><body><div id=\"missingId\"></div><script>const el = document.getElementById('missingId');</script></body></html>\n```";

        var handler = new StubHttpHandler(async (req, ct) =>
        {
            if (req.Method == HttpMethod.Get && req.RequestUri!.AbsolutePath == "/v1/models")
            {
                string modelId = req.RequestUri.Host.Contains("critic", StringComparison.Ordinal) ? "mock-critic" : "mock-primary";
                return new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new StringContent($"{{\"object\":\"list\",\"data\":[{{\"id\":\"{modelId}\"}}]}}", Encoding.UTF8, "application/json")
                };
            }

            string body = await req.Content!.ReadAsStringAsync(ct);
            if (req.RequestUri!.Host.Contains("critic", StringComparison.Ordinal))
            {
                criticRequests.Add(body);
                string hint = body.Contains("Verifier error:", StringComparison.Ordinal)
                    ? "- Fix the CSS/DOM error reported by the verifier."
                    : "- Keep HTML, CSS, and DOM IDs consistent.";
                var resp = new ChatCompletionResponse
                {
                    Id = "c",
                    Created = 1,
                    Model = "mock-critic",
                    Choices = [new ChatChoice { Index = 0, Message = new ChatMessage { Role = "assistant", Content = hint }, FinishReason = "stop" }],
                    Usage = new ChatUsage { PromptTokens = 10, CompletionTokens = 10, TotalTokens = 20 }
                };
                return new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new StringContent(JsonSerializer.Serialize(resp, ServeJsonContext.Default.ChatCompletionResponse), Encoding.UTF8, "application/json")
                };
            }

            primaryRequests.Add(body);
            int call = Interlocked.Increment(ref primaryAttempt);
            string reply = call switch
            {
                1 => brokenHtml1,
                2 => brokenHtml2,
                _ => fixedHtml3
            };
            var pResp = new ChatCompletionResponse
            {
                Id = $"p-{call}",
                Created = 1,
                Model = "mock-primary",
                Choices = [new ChatChoice { Index = 0, Message = new ChatMessage { Role = "assistant", Content = reply }, FinishReason = "stop" }],
                Usage = new ChatUsage { PromptTokens = 20, CompletionTokens = 30, TotalTokens = 50 }
            };
            return new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(JsonSerializer.Serialize(pResp, ServeJsonContext.Default.ChatCompletionResponse), Encoding.UTF8, "application/json")
            };
        });

        using var http = new HttpClient(handler);
        var verifier = new SandboxedProcessBounceVerifier(harnessExePath: null);
        var bounce = new PeerBounceService(
            http,
            verifier,
            primaryEndpoint: "http://mock-primary.local:18080",
            criticEndpoint: "http://mock-critic.local:18081",
            compilerBounceEnabled: true,
            maxRepairs: 2);

        Assert.Equal(TimeSpan.FromSeconds(45), bounce.CriticTimeout);

        var result = await bounce.CompleteAsync(
            [new ChatMessage { Role = "user", Content = "Create a single-file HTML5 app with JavaScript." }],
            requestedModel: null,
            temperature: 0.0,
            maxTokens: 2048,
            CancellationToken.None);

        // Must execute 2 repairs on HtmlJs (NOT capped at 1!) and succeed on attempt 2
        Assert.Equal(2, result.RepairsUsed);
        Assert.True(result.CriticAssisted);
        Assert.Contains("id=\"missingId\"", result.Content, StringComparison.Ordinal);

        // Critic called 3 times: 1 initial brief + 2 repair hints (on attempt=0 AND attempt=1!)
        Assert.Equal(3, criticRequests.Count);
        // First repair hint (attempt=0) MUST include both prompt excerpt AND failing code AND verifier error!
        Assert.Contains("Create a single-file HTML5 app", criticRequests[1], StringComparison.Ordinal);
        Assert.Contains("Failing response:", criticRequests[1], StringComparison.Ordinal);
        Assert.Contains("missing a value", criticRequests[1], StringComparison.OrdinalIgnoreCase);

        // Repair turn sent to primary MUST NOT truncate the 3100-char HTML at 2400 chars!
        using var repairDoc = JsonDocument.Parse(primaryRequests[1]);
        var messages = repairDoc.RootElement.GetProperty("messages");
        string? assistantRepairCtx = null;
        foreach (var msg in messages.EnumerateArray())
        {
            if (msg.GetProperty("role").GetString() == "assistant")
                assistantRepairCtx = msg.GetProperty("content").GetString();
        }
        Assert.NotNull(assistantRepairCtx);
        Assert.Contains("</html>", assistantRepairCtx, StringComparison.Ordinal);
    }

    [Fact]
    public async Task FinalAnswer_RejectsMarkdownWrappers_AndAcceptsPlainText()
    {
        var verifier = new SandboxedProcessBounceVerifier(harnessExePath: null);

        foreach (string bad in new[]
        {
            "Reasoning...\nFINAL_ANSWER: **18**",
            "Reasoning...\nFINAL_ANSWER: 18**",
            "Reasoning...\n**FINAL_ANSWER: 95/291**",
            "Reasoning...\nFINAL_ANSWER: *610*",
            "Reasoning...\nFINAL_ANSWER: `18`"
        })
        {
            var res = await verifier.VerifyAsync(BounceTaskKind.FinalAnswer, "Solve and end with FINAL_ANSWER:", bad, CancellationToken.None);
            Assert.False(res.Success, $"Expected markdown-wrapped answer to fail: {bad}");
            Assert.Equal("FINAL_ANSWER value must be plain text without markdown formatting (*, **, or backticks).", res.ErrorMessage);
        }

        foreach (string good in new[]
        {
            "Reasoning...\nFINAL_ANSWER: 18",
            "Reasoning...\nFINAL_ANSWER: 95/291",
            "Reasoning...\nFINAL_ANSWER: 2*x + 1"
        })
        {
            var res = await verifier.VerifyAsync(BounceTaskKind.FinalAnswer, "Solve and end with FINAL_ANSWER:", good, CancellationToken.None);
            Assert.True(res.Success, $"Expected plain answer to pass: {good} ({res.ErrorMessage})");
        }
    }

    [Fact]
    public void ClassifyRequest_HandlesGenericBpyCssAndJsPrompts()
    {
        Assert.Equal(
            BounceTaskKind.Python,
            PeerBounceService.ClassifyRequest([new ChatMessage { Role = "user", Content = "Write a Blender bpy script that creates a torus." }], 1024));

        Assert.Equal(
            BounceTaskKind.HtmlJs,
            PeerBounceService.ClassifyRequest([new ChatMessage { Role = "user", Content = "Build an HTML page with CSS styling and JS interactivity." }], 1024));

        Assert.Equal(
            BounceTaskKind.HtmlJs,
            PeerBounceService.ClassifyRequest([new ChatMessage { Role = "user", Content = "Create an HTML dashboard with inline CSS layout." }], 1024));
    }

    [Fact]
    public async Task PeerBounceService_VerifyFirstMode_SkipsUpfrontCriticOnPass_AndConsultsCriticOnlyOnFailure()
    {
        int criticCalls = 0;
        int primaryCalls = 0;
        string[] primaryReplies =
        [
            "Working cleanly.\nFINAL_ANSWER: 18",
            "Working...\nFINAL_ANSWER: 18**",
            "Fixed plain text.\nFINAL_ANSWER: 18"
        ];

        var handler = new StubHttpHandler(async (req, ct) =>
        {
            if (req.Method == HttpMethod.Get && req.RequestUri!.AbsolutePath == "/v1/models")
            {
                string modelId = req.RequestUri.Host.Contains("critic", StringComparison.Ordinal) ? "mock-critic" : "mock-primary";
                return new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new StringContent($"{{\"object\":\"list\",\"data\":[{{\"id\":\"{modelId}\"}}]}}", Encoding.UTF8, "application/json")
                };
            }

            string body = await req.Content!.ReadAsStringAsync(ct);
            if (req.RequestUri!.Host.Contains("critic", StringComparison.Ordinal))
            {
                Interlocked.Increment(ref criticCalls);
                Assert.Contains("Verifier error:", body, StringComparison.Ordinal);
                var cResp = new ChatCompletionResponse
                {
                    Id = "c",
                    Created = 1,
                    Model = "mock-critic",
                    Choices = [new ChatChoice { Index = 0, Message = new ChatMessage { Role = "assistant", Content = "- Remove trailing ** from FINAL_ANSWER." }, FinishReason = "stop" }],
                    Usage = new ChatUsage { PromptTokens = 10, CompletionTokens = 10, TotalTokens = 20 }
                };
                return new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new StringContent(JsonSerializer.Serialize(cResp, ServeJsonContext.Default.ChatCompletionResponse), Encoding.UTF8, "application/json")
                };
            }

            int idx = Interlocked.Increment(ref primaryCalls) - 1;
            var pResp = new ChatCompletionResponse
            {
                Id = $"p-{idx}",
                Created = 1,
                Model = "mock-primary",
                Choices = [new ChatChoice { Index = 0, Message = new ChatMessage { Role = "assistant", Content = primaryReplies[idx] }, FinishReason = "stop" }],
                Usage = new ChatUsage { PromptTokens = 20, CompletionTokens = 20, TotalTokens = 40 }
            };
            return new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(JsonSerializer.Serialize(pResp, ServeJsonContext.Default.ChatCompletionResponse), Encoding.UTF8, "application/json")
            };
        });

        using var http = new HttpClient(handler);
        var verifier = new SandboxedProcessBounceVerifier(harnessExePath: null);
        var bounce = new PeerBounceService(
            http,
            verifier,
            primaryEndpoint: "http://mock-primary.local:18080",
            criticEndpoint: "http://mock-critic.local:18081",
            compilerBounceEnabled: true,
            maxRepairs: 2,
            verifyFirst: true);

        Assert.True(bounce.VerifyFirst);
        Assert.True(bounce.GetStatus().VerifyFirst);

        string longReasoningPrompt = "Compute the exact integer answer for this multi-step quantitative reasoning problem carefully and conclude with a line starting with FINAL_ANSWER: followed by the integer.";

        // 1. First draft passes verification -> ZERO critic calls!
        var firstPass = await bounce.CompleteAsync(
            [new ChatMessage { Role = "user", Content = longReasoningPrompt }],
            requestedModel: null,
            temperature: 0.0,
            maxTokens: 512,
            CancellationToken.None);
        Assert.Equal(0, firstPass.RepairsUsed);
        Assert.False(firstPass.CriticAssisted);
        Assert.Equal(0, criticCalls);
        Assert.Equal(1, primaryCalls);

        // 2. First draft fails verification (FINAL_ANSWER: 18**) -> lazy critic called ONCE on repair, then passes!
        var repaired = await bounce.CompleteAsync(
            [new ChatMessage { Role = "user", Content = longReasoningPrompt }],
            requestedModel: null,
            temperature: 0.0,
            maxTokens: 512,
            CancellationToken.None);
        Assert.Equal(1, repaired.RepairsUsed);
        Assert.True(repaired.CriticAssisted);
        Assert.Equal(1, criticCalls);
        Assert.Equal(3, primaryCalls);
        Assert.Contains("FINAL_ANSWER: 18", repaired.Content, StringComparison.Ordinal);
        Assert.DoesNotContain("**", repaired.Content, StringComparison.Ordinal);

        var status = bounce.GetStatus();
        Assert.True(status.VerifyFirst);
        Assert.Equal(1, status.CriticAssistedRequests);
        Assert.Equal(1, status.VerifierFirstPassOk);
        Assert.Equal(1, status.RepairsSucceeded);
    }

    [Theory]
    [InlineData(
        "Of 136 evaluation tasks, 74 require C#, 57 require HLSL, and 14 require both. How many require neither? End with FINAL_ANSWER: <integer>.",
        BounceTaskKind.FinalAnswer)]
    [InlineData(
        "Write clean C# inside ```csharp ... ``` implementing Add(int a, int b), then end with FINAL_ANSWER: done.",
        BounceTaskKind.CSharp)]
    [InlineData(
        "Write a Python function fib(n) inside ```python ... ``` and end with FINAL_ANSWER: ok.",
        BounceTaskKind.Python)]
    [InlineData(
        "Provide a single Python-compatible regular expression inside ```regex ... ``` matching semver tags.",
        BounceTaskKind.Regex)]
    [InlineData(
        "Write a Python function parse_tags(text) using a regular expression to extract hashtags.",
        BounceTaskKind.Python)]
    [InlineData(
        "Write a Python script that reads rows from a sqlite database and computes aggregates.",
        BounceTaskKind.Python)]
    [InlineData(
        "Produce a unified diff fixing the bug in this reference code:\n```python\ndef rate_limit_allow(ts):\n    return True\n```",
        BounceTaskKind.UnifiedDiff)]
    [InlineData(
        "Patch the module using --- a/rate_limiter.py and +++ b/rate_limiter.py:\n```python\ndef allow():\n    return False\n```",
        BounceTaskKind.UnifiedDiff)]
    [InlineData(
        "Unlike python dicts, write a query inside ```sql\nSELECT id, name FROM users;\n```.",
        BounceTaskKind.General)]
    [InlineData(
        "Write a sqlite-compatible SELECT query (not python) returning the top 5 rows.",
        BounceTaskKind.General)]
    [InlineData(
        "Summarize the python module metadata and return only raw valid JSON with no markdown code fences.",
        BounceTaskKind.General)]
    public void ClassifyRequest_RespectsSpecificityAndPreventsCrossCategoryRegressions(string prompt, BounceTaskKind expected)
    {
        var actual = PeerBounceService.ClassifyRequest([new ChatMessage { Role = "user", Content = prompt }], maxTokens: 1024);
        Assert.Equal(expected, actual);
    }

    [Fact]
    public async Task ExtractCodeBlock_AndNewVerifiers_EnforceStrictTags_UnifiedDiff_Regex_AndGenericStructLayout()
    {
        // 1. ExtractCodeBlock must not return mismatched explicit language tags, while untagged blocks still fall back
        Assert.Null(SandboxedProcessBounceVerifier.ExtractCodeBlock("```regex\n^v\\d+$\n```", "python", "py"));
        Assert.Null(SandboxedProcessBounceVerifier.ExtractCodeBlock("```csharp\npublic class A {}\n```", "hlsl", "fx"));
        Assert.Equal("print(42)", SandboxedProcessBounceVerifier.ExtractCodeBlock("```\nprint(42)\n```", "python", "py"));
        Assert.Equal("x = 1", SandboxedProcessBounceVerifier.ExtractCodeBlock("```regex\n^a$\n```\n```python\nx = 1\n```", "python", "py"));

        // 2. UnifiedDiff validation (helper + verifier)
        const string validDiff = """
            --- a/foo.py
            +++ b/foo.py
            @@ -1,3 +1,4 @@
             def f():
            -    return 1
            +    return 2
            """;
        Assert.True(BounceVerificationHelpers.ValidateUnifiedDiff(validDiff).Success);

        var strayBackticksDiff = BounceVerificationHelpers.ValidateUnifiedDiff("--- a/foo.py\n+++ b/foo.py\n@@ -1,1 +1,1 @@\n```");
        Assert.False(strayBackticksDiff.Success);
        Assert.Contains("backtick", strayBackticksDiff.ErrorMessage!, StringComparison.OrdinalIgnoreCase);

        var badHunkDiff = BounceVerificationHelpers.ValidateUnifiedDiff("--- a/foo.py\n+++ b/foo.py\n@@ def foo @@\n-a\n+b");
        Assert.False(badHunkDiff.Success);
        Assert.Contains("numeric hunk header", badHunkDiff.ErrorMessage!, StringComparison.OrdinalIgnoreCase);

        var verifier = new SandboxedProcessBounceVerifier(harnessExePath: null);
        Assert.True((await verifier.VerifyAsync(BounceTaskKind.UnifiedDiff, "diff", $"```diff\n{validDiff}\n```", CancellationToken.None)).Success);
        Assert.False((await verifier.VerifyAsync(BounceTaskKind.UnifiedDiff, "diff", $"```diff\n--- a/foo.py\n+++ b/foo.py\n@@ def foo @@\n-a\n+b\n```", CancellationToken.None)).Success);

        // 3. Regex validation (helper + verifier)
        Assert.True(BounceVerificationHelpers.ValidateRegexBlock(@"^(?P<name>[a-z_][a-z0-9_]*)-(?P<ver>\d+)$").Success);
        Assert.False(BounceVerificationHelpers.ValidateRegexBlock("import re\n^(?P<name>[a-z]+)$").Success);
        Assert.False(BounceVerificationHelpers.ValidateRegexBlock("re.compile(r'^[a-z]+$')").Success);
        Assert.False(BounceVerificationHelpers.ValidateRegexBlock("line1\nline2").Success);
        Assert.False(BounceVerificationHelpers.ValidateRegexBlock("^[a-z]+$```").Success);

        Assert.True((await verifier.VerifyAsync(BounceTaskKind.Regex, "regex", "```regex\n^(?P<id>[0-9]+)$\n```", CancellationToken.None)).Success);
        Assert.False((await verifier.VerifyAsync(BounceTaskKind.Regex, "regex", "```python\nimport re\np = re.compile(r'^a$')\n```", CancellationToken.None)).Success);

        // 4. Real EvaluationHarness --verify-csharp rejects [StructLayout(LayoutKind.Explicit)] nested in a generic class
        string? realHarness = SandboxedProcessBounceVerifier.ResolveDefaultHarnessPath();
        if (realHarness != null)
        {
            var realVerifier = new SandboxedProcessBounceVerifier(realHarness);
            const string genericExplicitLayout = """
                ```csharp
                using System.Runtime.InteropServices;
                public sealed class SpscRingBuffer<T>
                {
                    [StructLayout(LayoutKind.Explicit, Size = 64)]
                    private struct ProducerState
                    {
                        [FieldOffset(0)] public long Head;
                    }
                    private ProducerState _state;
                    public long GetHead() => _state.Head;
                }
                ```
                """;
            var badLayoutRes = await realVerifier.VerifyAsync(BounceTaskKind.CSharp, "Write SpscRingBuffer<T>", genericExplicitLayout, CancellationToken.None);
            Assert.False(badLayoutRes.Success);
            Assert.Contains("TYPE_LOAD_ERROR", badLayoutRes.ErrorMessage ?? string.Empty, StringComparison.Ordinal);

            const string nonGenericExplicitLayout = """
                ```csharp
                using System.Runtime.InteropServices;
                [StructLayout(LayoutKind.Explicit, Size = 64)]
                public struct PaddedCursor
                {
                    [FieldOffset(0)] public long Value;
                }
                public sealed class SpscRingBuffer<T>
                {
                    private PaddedCursor _cursor;
                    public long GetValue() => _cursor.Value;
                }
                ```
                """;
            var goodLayoutRes = await realVerifier.VerifyAsync(BounceTaskKind.CSharp, "Write SpscRingBuffer<T>", nonGenericExplicitLayout, CancellationToken.None);
            Assert.True(goodLayoutRes.Success, goodLayoutRes.ErrorMessage);
        }
    }

    [Fact]
    public async Task PeerBounceService_BackwardCompatSignatures_AndToolCallReasoningPromotionAndRepair()
    {
        // 1. Backward compatibility of 8-argument BounceCompletionResult constructor
        var legacyResult = new BounceCompletionResult("ok", "stop", "m", 10, 5, 0, false, false);
        Assert.Null(legacyResult.Timings);
        Assert.Null(legacyResult.ReasoningContent);

        int primaryCalls = 0;
        var primaryRequestBodies = new List<string>();
        var handler = new StubHttpHandler(async (req, ct) =>
        {
            if (req.Method == HttpMethod.Get && req.RequestUri!.AbsolutePath == "/v1/models")
            {
                return new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new StringContent("{\"object\":\"list\",\"data\":[{\"id\":\"mock-primary\"}]}", Encoding.UTF8, "application/json")
                };
            }

            string body = await req.Content!.ReadAsStringAsync(ct);
            primaryRequestBodies.Add(body);
            int call = Interlocked.Increment(ref primaryCalls);

            // Call 1: empty content, valid <tool_call> inside reasoning_content -> promoted cleanly with 0 repairs
            // Call 2: empty content, plain thought text only in reasoning_content -> triggers repair
            // Call 3: repair turn succeeds with visible <tool_call> in content
            ChatMessage msg = call switch
            {
                1 => new ChatMessage
                {
                    Role = "assistant",
                    Content = "",
                    ReasoningContent = "Thinking... <tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.cs\"}}</tool_call>"
                },
                2 => new ChatMessage
                {
                    Role = "assistant",
                    Content = "",
                    ReasoningContent = "I should inspect a.cs first before deciding what to patch."
                },
                _ => new ChatMessage
                {
                    Role = "assistant",
                    Content = "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.cs\"}}</tool_call>"
                }
            };

            var resp = new ChatCompletionResponse
            {
                Id = $"p-{call}",
                Created = 1,
                Model = "mock-primary",
                Choices = [new ChatChoice { Index = 0, Message = msg, FinishReason = "stop" }],
                Usage = new ChatUsage { PromptTokens = 15, CompletionTokens = 12, TotalTokens = 27 }
            };
            return new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(JsonSerializer.Serialize(resp, ServeJsonContext.Default.ChatCompletionResponse), Encoding.UTF8, "application/json")
            };
        });

        using var http = new HttpClient(handler);
        var verifier = new SandboxedProcessBounceVerifier(harnessExePath: null);
        var bounce = new PeerBounceService(
            http,
            verifier,
            primaryEndpoint: "http://mock-primary.local:18080",
            criticEndpoint: null,
            compilerBounceEnabled: true,
            maxRepairs: 2);

        var toolPrompt = new[]
        {
            new ChatMessage { Role = "user", Content = "Call read_file using <tool_call>{\"name\": ..., \"arguments\": ...}</tool_call>." }
        };

        // 2. Legacy 5-arg CompleteAsync + reasoning_content <tool_call> promotion (0 repairs)
        var promoted = await bounce.CompleteAsync(toolPrompt, requestedModel: null, temperature: 0.0, maxTokens: 512, CancellationToken.None);
        Assert.Equal(0, promoted.RepairsUsed);
        Assert.Equal("<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.cs\"}}</tool_call>", promoted.Content);
        Assert.NotNull(promoted.ReasoningContent);
        Assert.Equal(1, primaryCalls);

        // 3. Empty content + thought-only reasoning_content triggers repair with non-empty assistant placeholder + [PROTOCOL HINT]
        var repaired = await bounce.CompleteAsync(toolPrompt, requestedModel: null, temperature: 0.0, maxTokens: 512, CancellationToken.None);
        Assert.Equal(1, repaired.RepairsUsed);
        Assert.Equal(3, primaryCalls);
        Assert.Equal("<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.cs\"}}</tool_call>", repaired.Content);

        using var repairDoc = JsonDocument.Parse(primaryRequestBodies[2]);
        var messages = repairDoc.RootElement.GetProperty("messages");
        string? assistantTurn = null;
        string? userRepairPrompt = null;
        foreach (var m in messages.EnumerateArray())
        {
            string? role = m.GetProperty("role").GetString();
            if (role == "assistant") assistantTurn = m.GetProperty("content").GetString();
            if (role == "user") userRepairPrompt = m.GetProperty("content").GetString();
        }
        Assert.NotNull(assistantTurn);
        Assert.False(string.IsNullOrWhiteSpace(assistantTurn));
        Assert.Contains("[No visible content emitted", assistantTurn, StringComparison.Ordinal);
        Assert.Contains("inspect a.cs first", assistantTurn, StringComparison.Ordinal);
        Assert.NotNull(userRepairPrompt);
        Assert.Contains("[PROTOCOL HINT]", userRepairPrompt, StringComparison.Ordinal);
        Assert.Contains("visible `content`", userRepairPrompt, StringComparison.Ordinal);
    }

    [Fact]
    public async Task PeerBounceService_RepairHints_DisableThinkingOnEmptyToolCall_XmlAttrToolCall_AndCs1615Simd()
    {
        int primaryCall = 0;
        var primaryBodies = new List<string>();
        var handler = new StubHttpHandler(async (req, ct) =>
        {
            if (req.Method == HttpMethod.Get && req.RequestUri!.AbsolutePath == "/v1/models")
            {
                return new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new StringContent("{\"object\":\"list\",\"data\":[{\"id\":\"mock-primary\"}]}", Encoding.UTF8, "application/json")
                };
            }

            string body = await req.Content!.ReadAsStringAsync(ct);
            primaryBodies.Add(body);
            int call = Interlocked.Increment(ref primaryCall);

            ChatMessage msg = call switch
            {
                // Scenario 1 (calls 1->2): empty content ToolCall -> repair disables thinking & omits reasoning_effort
                1 => new ChatMessage { Role = "assistant", Content = "", ReasoningContent = "Need to inspect file." },
                2 => new ChatMessage { Role = "assistant", Content = "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.cs\"}}</tool_call>" },
                // Scenario 2 (calls 3->4): XML attribute-style <tool_call name=...> -> protocol hint emitted
                3 => new ChatMessage { Role = "assistant", Content = "<tool_call name=\"read_file\" path=\"a.cs\" />" },
                4 => new ChatMessage { Role = "assistant", Content = "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.cs\"}}</tool_call>" },
                // Scenario 3 (calls 5->6): C# CS1615 compiler error -> SIMD Avx.LoadVector256 / LoadUnsafe hint emitted
                5 => new ChatMessage { Role = "assistant", Content = "```csharp\npublic static class S { public static float Dot(System.ReadOnlySpan<float> a) { return a.Length; } }\n```" },
                _ => new ChatMessage { Role = "assistant", Content = "```csharp\npublic static class S { public static float Dot(System.ReadOnlySpan<float> a) { return a[0]; } }\n```" }
            };

            var resp = new ChatCompletionResponse
            {
                Id = $"p-{call}",
                Created = 1,
                Model = "mock-primary",
                Choices = [new ChatChoice { Index = 0, Message = msg, FinishReason = "stop" }],
                Usage = new ChatUsage { PromptTokens = 10, CompletionTokens = 10, TotalTokens = 20 }
            };
            return new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(JsonSerializer.Serialize(resp, ServeJsonContext.Default.ChatCompletionResponse), Encoding.UTF8, "application/json")
            };
        });

        int sandboxCall = 0;
        var stubSandbox = new CapturingSandboxExecutor(_ =>
        {
            int c = Interlocked.Increment(ref sandboxCall);
            return c == 1
                ? new SandboxExecutionResult
                {
                    ExitCode = 1,
                    StandardOutput = "{\"success\":false,\"diagnostic_id\":\"CS1615\",\"error\":\"CS1615: Argument 1 may not be passed with the 'ref' keyword\"}",
                    StandardError = "",
                    StartupLatency = TimeSpan.FromMilliseconds(1),
                    TotalDuration = TimeSpan.FromMilliseconds(2),
                    IsolationMechanism = "Stub"
                }
                : new SandboxExecutionResult
                {
                    ExitCode = 0,
                    StandardOutput = "{\"success\":true}",
                    StandardError = "",
                    StartupLatency = TimeSpan.FromMilliseconds(1),
                    TotalDuration = TimeSpan.FromMilliseconds(2),
                    IsolationMechanism = "Stub"
                };
        });

        string fakeHarness = Path.Combine(Path.GetTempPath(), $"fake_harness_{Guid.NewGuid():N}.exe");
        await File.WriteAllTextAsync(fakeHarness, "");
        try
        {
            using var http = new HttpClient(handler);
            var verifier = new SandboxedProcessBounceVerifier(fakeHarness, stubSandbox);
            var bounce = new PeerBounceService(
                http,
                verifier,
                primaryEndpoint: "http://mock-primary.local:18080",
                criticEndpoint: null,
                compilerBounceEnabled: true,
                maxRepairs: 2);

            var toolPrompt = new[] { new ChatMessage { Role = "user", Content = "Call read_file using <tool_call>{\"name\": ..., \"arguments\": ...}</tool_call>." } };
            var initialKwargs = new ChatTemplateKwargs { EnableThinking = true, ReasoningEffort = "low" };

            // 1. Empty-content ToolCall repair forces disableThinking: true and omits reasoning_effort
            var r1 = await bounce.CompleteAsync(toolPrompt, null, 0.0, 512, "low", initialKwargs, CancellationToken.None);
            Assert.Equal(1, r1.RepairsUsed);
            using (var initialDoc = JsonDocument.Parse(primaryBodies[0]))
            {
                Assert.Equal("low", initialDoc.RootElement.GetProperty("reasoning_effort").GetString());
                Assert.True(initialDoc.RootElement.GetProperty("chat_template_kwargs").GetProperty("enable_thinking").GetBoolean());
            }
            using (var repairDoc1 = JsonDocument.Parse(primaryBodies[1]))
            {
                Assert.False(repairDoc1.RootElement.TryGetProperty("reasoning_effort", out _));
                Assert.False(repairDoc1.RootElement.GetProperty("chat_template_kwargs").GetProperty("enable_thinking").GetBoolean());
            }

            // 2. Attribute-style <tool_call name=...> emits JSON protocol hint and keeps reasoning_effort
            var r2 = await bounce.CompleteAsync(toolPrompt, null, 0.0, 512, "low", initialKwargs, CancellationToken.None);
            Assert.Equal(1, r2.RepairsUsed);
            using (var repairDoc2 = JsonDocument.Parse(primaryBodies[3]))
            {
                Assert.Equal("low", repairDoc2.RootElement.GetProperty("reasoning_effort").GetString());
                string userMsg2 = repairDoc2.RootElement.GetProperty("messages")[2].GetProperty("content").GetString()!;
                Assert.Contains("[PROTOCOL HINT]", userMsg2, StringComparison.Ordinal);
                Assert.Contains("XML attributes inside <tool_call", userMsg2, StringComparison.Ordinal);
            }

            // 3. C# CS1615 emits Avx.LoadVector256(float*) vs Vector256.LoadUnsafe(ref ...) guidance
            var csPrompt = new[] { new ChatMessage { Role = "user", Content = "Write C# SIMD dot product using ReadOnlySpan<float>." } };
            var r3 = await bounce.CompleteAsync(csPrompt, null, 0.0, 512, "low", initialKwargs, CancellationToken.None);
            Assert.Equal(1, r3.RepairsUsed);
            using (var repairDoc3 = JsonDocument.Parse(primaryBodies[5]))
            {
                string userMsg3 = repairDoc3.RootElement.GetProperty("messages")[2].GetProperty("content").GetString()!;
                Assert.Contains("[COMPILER HINT]", userMsg3, StringComparison.Ordinal);
                Assert.Contains("Avx.LoadVector256(float*)", userMsg3, StringComparison.Ordinal);
                Assert.Contains("Vector256.LoadUnsafe(ref", userMsg3, StringComparison.Ordinal);
            }
        }
        finally
        {
            if (File.Exists(fakeHarness)) File.Delete(fakeHarness);
        }
    }

    [Fact]
    public async Task PeerBounceService_EscalateOnFail_ZeroCostOnPrimaryPass_EscalatesWithOneRepair_AndFallsBackGracefully()
    {
        var primaryReplies = new Queue<string>([
            // Case 1: Primary passes immediately -> ZERO escalation, ZERO critic calls
            "Clean answer.\nFINAL_ANSWER: 42",
            // Case 2: Primary fails initial + 1 repair -> escalates to critic, critic passes on 1st try
            "Broken draft.\nFINAL_ANSWER: **18**",
            "Still broken.\nFINAL_ANSWER: 18**",
            // Case 3: Primary fails initial + 1 repair -> escalates to critic, critic fails 1st try & passes on its 1 repair turn
            "Broken draft.\nFINAL_ANSWER: `99`",
            "Still broken.\nFINAL_ANSWER: **99**",
            // Case 4: Primary fails initial + 1 repair -> critic throws HTTP 500 -> graceful fallback to primary
            "Broken draft.\nFINAL_ANSWER: **7**",
            "Still broken.\nFINAL_ANSWER: 7**"
        ]);

        var criticBodies = new List<string>();
        int criticCall = 0;

        var handler = new StubHttpHandler(async (req, ct) =>
        {
            if (req.Method == HttpMethod.Get && req.RequestUri!.AbsolutePath == "/v1/models")
            {
                string modelId = req.RequestUri.Host.Contains("critic", StringComparison.Ordinal) ? "strong-critic" : "fast-primary";
                return new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new StringContent($"{{\"object\":\"list\",\"data\":[{{\"id\":\"{modelId}\"}}]}}", Encoding.UTF8, "application/json")
                };
            }

            string body = await req.Content!.ReadAsStringAsync(ct);
            if (req.RequestUri!.Host.Contains("critic", StringComparison.Ordinal))
            {
                criticBodies.Add(body);
                int idx = Interlocked.Increment(ref criticCall);
                // Repair hints during primary repairs have "Verifier error:" in user message (from TryFetchCriticRepairHintAsync)
                if (body.Contains("Verifier error:", StringComparison.Ordinal))
                {
                    var hintResp = new ChatCompletionResponse
                    {
                        Id = $"ch-{idx}",
                        Created = 1,
                        Model = "strong-critic",
                        Choices = [new ChatChoice { Index = 0, Message = new ChatMessage { Role = "assistant", Content = "- Remove markdown formatting." }, FinishReason = "stop" }],
                        Usage = new ChatUsage { PromptTokens = 10, CompletionTokens = 8, TotalTokens = 18 }
                    };
                    return new HttpResponseMessage(HttpStatusCode.OK)
                    {
                        Content = new StringContent(JsonSerializer.Serialize(hintResp, ServeJsonContext.Default.ChatCompletionResponse), Encoding.UTF8, "application/json")
                    };
                }

                // Escalation calls (in order: Case 2 first try OK, Case 3 first try bad, Case 3 repair OK, Case 4 HTTP 500)
                if (body.Contains("Case4Prompt", StringComparison.Ordinal))
                {
                    return new HttpResponseMessage(HttpStatusCode.InternalServerError)
                    {
                        Content = new StringContent("{\"error\":\"critic overloaded\"}", Encoding.UTF8, "application/json")
                    };
                }

                string escContent;
                if (body.Contains("Case2Prompt", StringComparison.Ordinal))
                {
                    escContent = "Solved cleanly.\nFINAL_ANSWER: 18";
                }
                else if (body.Contains("[LOCAL VERIFIER ERROR]", StringComparison.Ordinal))
                {
                    escContent = "Repaired cleanly.\nFINAL_ANSWER: 99";
                }
                else
                {
                    escContent = "First escalated try.\nFINAL_ANSWER: **99**";
                }

                var escResp = new ChatCompletionResponse
                {
                    Id = $"esc-{idx}",
                    Created = 1,
                    Model = "strong-critic",
                    Choices = [new ChatChoice { Index = 0, Message = new ChatMessage { Role = "assistant", Content = escContent }, FinishReason = "stop" }],
                    Usage = new ChatUsage { PromptTokens = 25, CompletionTokens = 15, TotalTokens = 40 }
                };
                return new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new StringContent(JsonSerializer.Serialize(escResp, ServeJsonContext.Default.ChatCompletionResponse), Encoding.UTF8, "application/json")
                };
            }

            string reply = primaryReplies.Dequeue();
            var pResp = new ChatCompletionResponse
            {
                Id = "p",
                Created = 1,
                Model = "fast-primary",
                Choices = [new ChatChoice { Index = 0, Message = new ChatMessage { Role = "assistant", Content = reply }, FinishReason = "stop" }],
                Usage = new ChatUsage { PromptTokens = 20, CompletionTokens = 10, TotalTokens = 30 }
            };
            return new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(JsonSerializer.Serialize(pResp, ServeJsonContext.Default.ChatCompletionResponse), Encoding.UTF8, "application/json")
            };
        });

        using var http = new HttpClient(handler);
        var verifier = new SandboxedProcessBounceVerifier(harnessExePath: null);
        var bounce = new PeerBounceService(
            http,
            verifier,
            primaryEndpoint: "http://fast-primary.local:18080",
            criticEndpoint: "http://strong-critic.local:18081",
            compilerBounceEnabled: true,
            maxRepairs: 1,
            verifyFirst: true,
            escalateOnFail: true);

        Assert.True(bounce.EscalateOnFail);
        Assert.True(bounce.GetStatus().EscalateOnFail);

        // Case 1: Primary passes -> ZERO critic/escalation calls
        var r1 = await bounce.CompleteAsync(
            [new ChatMessage { Role = "user", Content = "Case1Prompt: Solve and end with FINAL_ANSWER: <int>." }],
            null, 0.0, 256, CancellationToken.None);
        Assert.Equal("fast-primary", r1.ModelId);
        Assert.Contains("FINAL_ANSWER: 42", r1.Content, StringComparison.Ordinal);
        Assert.Empty(criticBodies);
        Assert.Equal(0, bounce.GetStatus().EscalationsTriggered);

        // Case 2: Primary fails all repairs -> escalates with original prompt + verifier error -> critic passes 1st try
        var r2 = await bounce.CompleteAsync(
            [new ChatMessage { Role = "user", Content = "Case2Prompt: Solve and end with FINAL_ANSWER: <int>." }],
            null, 0.0, 256, CancellationToken.None);
        Assert.Equal("strong-critic", r2.ModelId);
        Assert.True(r2.CriticAssisted);
        Assert.Contains("FINAL_ANSWER: 18", r2.Content, StringComparison.Ordinal);
        Assert.Contains(criticBodies, b => b.Contains("Case2Prompt", StringComparison.Ordinal) && b.Contains("Escalation Notice", StringComparison.Ordinal));
        Assert.Equal(1, bounce.GetStatus().EscalationsTriggered);
        Assert.Equal(1, bounce.GetStatus().EscalationsSucceeded);

        // Case 3: Escalated critic fails its 1st try and succeeds on its 1 local repair turn
        var r3 = await bounce.CompleteAsync(
            [new ChatMessage { Role = "user", Content = "Case3Prompt: Solve and end with FINAL_ANSWER: <int>." }],
            null, 0.0, 256, CancellationToken.None);
        Assert.Equal("strong-critic", r3.ModelId);
        Assert.Contains("FINAL_ANSWER: 99", r3.Content, StringComparison.Ordinal);
        Assert.Equal(2, bounce.GetStatus().EscalationsTriggered);
        Assert.Equal(2, bounce.GetStatus().EscalationsSucceeded);

        // Case 4: Escalated critic HTTP 500 -> graceful fallback to primary draft (no exception)
        var r4 = await bounce.CompleteAsync(
            [new ChatMessage { Role = "user", Content = "Case4Prompt: Solve and end with FINAL_ANSWER: <int>." }],
            null, 0.0, 256, CancellationToken.None);
        Assert.Equal("fast-primary", r4.ModelId);
        Assert.Contains("FINAL_ANSWER: 7**", r4.Content, StringComparison.Ordinal);
        var st = bounce.GetStatus();
        Assert.Equal(3, st.EscalationsTriggered);
        Assert.Equal(2, st.EscalationsSucceeded);
        Assert.True(st.CriticFallbacks >= 1);
    }

    [Fact]
    public async Task PeerBounceService_EscalateOnFail_WithZeroMaxRepairs_StillVerifiesAndEscalates()
    {
        var handler = new StubHttpHandler(async (req, ct) =>
        {
            if (req.Method == HttpMethod.Get && req.RequestUri!.AbsolutePath == "/v1/models")
            {
                string modelId = req.RequestUri.Host.Contains("critic", StringComparison.Ordinal) ? "strong-critic" : "fast-primary";
                return new HttpResponseMessage(HttpStatusCode.OK)
                {
                    Content = new StringContent($"{{\"object\":\"list\",\"data\":[{{\"id\":\"{modelId}\"}}]}}", Encoding.UTF8, "application/json")
                };
            }

            _ = await req.Content!.ReadAsStringAsync(ct);
            bool isCritic = req.RequestUri!.Host.Contains("critic", StringComparison.Ordinal);
            string reply = isCritic ? "FINAL_ANSWER: 55" : "FINAL_ANSWER: **55**";
            var resp = new ChatCompletionResponse
            {
                Id = isCritic ? "c" : "p",
                Created = 1,
                Model = isCritic ? "strong-critic" : "fast-primary",
                Choices = [new ChatChoice { Index = 0, Message = new ChatMessage { Role = "assistant", Content = reply }, FinishReason = "stop" }],
                Usage = new ChatUsage { PromptTokens = 10, CompletionTokens = 10, TotalTokens = 20 }
            };
            return new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(JsonSerializer.Serialize(resp, ServeJsonContext.Default.ChatCompletionResponse), Encoding.UTF8, "application/json")
            };
        });

        using var http = new HttpClient(handler);
        var verifier = new SandboxedProcessBounceVerifier(harnessExePath: null);
        var bounce = new PeerBounceService(
            http,
            verifier,
            primaryEndpoint: "http://fast-primary.local:18080",
            criticEndpoint: "http://strong-critic.local:18081",
            compilerBounceEnabled: true,
            maxRepairs: 0,
            verifyFirst: true,
            escalateOnFail: true);

        var res = await bounce.CompleteAsync(
            [new ChatMessage { Role = "user", Content = "Compute value and end with FINAL_ANSWER: <int>." }],
            null, 0.0, 256, CancellationToken.None);

        Assert.Equal("strong-critic", res.ModelId);
        Assert.Equal("FINAL_ANSWER: 55", res.Content);
        Assert.Equal(0, res.RepairsUsed);
        Assert.Equal(1, bounce.GetStatus().EscalationsTriggered);
        Assert.Equal(1, bounce.GetStatus().EscalationsSucceeded);
    }
}
