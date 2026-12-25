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
}
