namespace Glacier.Serve.Inference.Bounce;

using System;
using System.Buffers;
using System.Collections.Generic;
using System.ComponentModel;
using System.IO;
using System.Net.Http;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Agent.Sandbox;
using Glacier.Serve.Diagnostics;
using Glacier.Serve.Inference.Batching;
using Glacier.Serve.Serialization;

public enum BounceTaskKind
{
    Bypass,
    CSharp,
    Hlsl,
    HtmlJs,
    Python,
    UnifiedDiff,
    Regex,
    ToolCall,
    FinalAnswer,
    General
}

public sealed record BounceVerificationResult(bool Success, string? ErrorMessage);

public interface IBounceVerifier
{
    Task<BounceVerificationResult> VerifyAsync(BounceTaskKind kind, string promptText, string completionText, CancellationToken ct);
}

public sealed record BounceCompletionResult(
    string Content,
    string FinishReason,
    string ModelId,
    int PromptTokens,
    int CompletionTokens,
    int RepairsUsed,
    bool CriticAssisted,
    bool Bypassed)
{
    public BounceCompletionResult(
        string content,
        string finishReason,
        string modelId,
        int promptTokens,
        int completionTokens,
        int repairsUsed,
        bool criticAssisted,
        bool bypassed,
        UpstreamTimings? timings,
        string? reasoningContent = null)
        : this(content, finishReason, modelId, promptTokens, completionTokens, repairsUsed, criticAssisted, bypassed)
    {
        Timings = timings;
        ReasoningContent = reasoningContent;
    }

    public UpstreamTimings? Timings { get; init; }
    public string? ReasoningContent { get; init; }
}

/// <summary>
/// OS-isolated compiler/syntax bounce verifier backed by <see cref="ISandboxExecutor"/>
/// (Windows Job Objects + restricted token, or Linux <c>clone3</c>/<c>unshare</c> namespaces).
/// </summary>
public sealed partial class SandboxedProcessBounceVerifier : IBounceVerifier
{
    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);

    private readonly string? _harnessExePath;
    private readonly string? _dxcExePath;
    private readonly ISandboxExecutor _sandbox;
    private readonly string _pythonExe;
    private readonly bool _isCustomPythonExe;
    private readonly string _nodeExe;
    private readonly TimeSpan _harnessTimeout;
    private readonly TimeSpan _scriptTimeout;
    private readonly TimeSpan _pythonRuntimeTimeout;
    private readonly long? _memoryLimitBytes;
    private readonly int? _maxProcesses;
    private readonly bool _allowNetwork;
    private readonly bool _enableNamespaceIsolation;
    private readonly bool _enableRuntimeTests;

    [GeneratedRegex(@"```([^\r\n`]*)\r?\n(.*?)```", RegexOptions.Singleline)]
    private static partial Regex FencedCodeBlockRegex();

    [GeneratedRegex(@"\[numthreads\([^\]]+\)\]\s*(?:\[[^\]]+\]\s*)*void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", RegexOptions.Singleline)]
    private static partial Regex HlslEntryRegex();

    [GeneratedRegex(@"<tool_call>\s*(\{.*?\})\s*</tool_call>", RegexOptions.Singleline)]
    private static partial Regex ToolCallRegex();

    [GeneratedRegex(@"FINAL_ANSWER:\s*([^\r\n]+)")]
    private static partial Regex FinalAnswerRegex();

    [GeneratedRegex(@"<script\b([^>]*)>(.*?)</script>", RegexOptions.Singleline | RegexOptions.IgnoreCase)]
    private static partial Regex ScriptBlockRegex();

    [GeneratedRegex(@"(?:^|\s)type\s*=\s*(?:""([^""]*)""|'([^']*)'|([^\s""'>]+))", RegexOptions.IgnoreCase)]
    private static partial Regex ScriptTypeAttrRegex();

    public static string? ResolveDefaultHarnessPath(string? currentDirectory = null, string? baseDirectory = null)
    {
        string exeName = OperatingSystem.IsWindows() ? "Glacier.EvaluationHarness.exe" : "Glacier.EvaluationHarness";
        string baseDir = string.IsNullOrWhiteSpace(baseDirectory) ? AppContext.BaseDirectory : baseDirectory;
        string cwd = string.IsNullOrWhiteSpace(currentDirectory) ? Directory.GetCurrentDirectory() : currentDirectory;

        string directBase = Path.GetFullPath(Path.Combine(baseDir, exeName));
        if (File.Exists(directBase))
            return directBase;

        string directCwd = Path.GetFullPath(Path.Combine(cwd, exeName));
        if (File.Exists(directCwd))
            return directCwd;

        foreach (string startRoot in new[] { cwd, baseDir })
        {
            string? dir = startRoot;
            for (int depth = 0; depth < 6 && !string.IsNullOrEmpty(dir); depth++)
            {
                string releaseCandidate = Path.GetFullPath(Path.Combine(dir, "tests", "Glacier.EvaluationHarness", "bin", "Release", "net10.0", exeName));
                if (File.Exists(releaseCandidate))
                    return releaseCandidate;

                string debugCandidate = Path.GetFullPath(Path.Combine(dir, "tests", "Glacier.EvaluationHarness", "bin", "Debug", "net10.0", exeName));
                if (File.Exists(debugCandidate))
                    return debugCandidate;

                dir = Path.GetDirectoryName(dir);
            }
        }

        return null;
    }

    public static string? ResolveDefaultDxcPath()
    {
        string exeName = OperatingSystem.IsWindows() ? "dxc.exe" : "dxc";
        string? pathEnv = Environment.GetEnvironmentVariable("PATH");
        if (!string.IsNullOrWhiteSpace(pathEnv))
        {
            foreach (string dir in pathEnv.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            {
                try
                {
                    string candidate = Path.Combine(dir, exeName);
                    if (File.Exists(candidate))
                        return candidate;
                }
                catch (ArgumentException)
                {
                }
            }
        }
        return null;
    }

    public string? HarnessExePath => _harnessExePath;
    public string? DxcExePath => _dxcExePath;
    public bool EnableRuntimeTests => _enableRuntimeTests;
    public TimeSpan PythonRuntimeTimeout => _pythonRuntimeTimeout;
    public ISandboxExecutor SandboxExecutor => _sandbox;
    public string? LastIsolationMechanism { get; private set; }
    public TimeSpan? LastStartupLatency { get; private set; }

    public SandboxedProcessBounceVerifier(
        string? harnessExePath,
        ISandboxExecutor? sandboxExecutor = null,
        string pythonExe = "python",
        string nodeExe = "node",
        TimeSpan? harnessTimeout = null,
        TimeSpan? scriptTimeout = null,
        long? memoryLimitBytes = null,
        int? maxProcesses = null,
        bool allowNetwork = false,
        bool enableNamespaceIsolation = true,
        bool enableRuntimeTests = true,
        TimeSpan? pythonRuntimeTimeout = null,
        string? dxcExe = null)
    {
        _harnessExePath = string.IsNullOrWhiteSpace(harnessExePath) ? null : harnessExePath;
        _dxcExePath = string.IsNullOrWhiteSpace(dxcExe) ? null : dxcExe;
        _sandbox = sandboxExecutor ?? new OsProcessSandbox();
        _pythonExe = string.IsNullOrWhiteSpace(pythonExe) ? "python" : pythonExe;
        _isCustomPythonExe = !string.Equals(_pythonExe, "python", StringComparison.OrdinalIgnoreCase) &&
                             !string.Equals(_pythonExe, "python3", StringComparison.OrdinalIgnoreCase);
        _nodeExe = string.IsNullOrWhiteSpace(nodeExe) ? "node" : nodeExe;
        _harnessTimeout = harnessTimeout ?? TimeSpan.FromSeconds(15);
        _scriptTimeout = scriptTimeout ?? TimeSpan.FromSeconds(8);
        _pythonRuntimeTimeout = pythonRuntimeTimeout ?? TimeSpan.FromSeconds(4);
        _memoryLimitBytes = memoryLimitBytes;
        _maxProcesses = maxProcesses;
        _allowNetwork = allowNetwork;
        _enableNamespaceIsolation = enableNamespaceIsolation;
        _enableRuntimeTests = enableRuntimeTests;
    }

    public async Task<BounceVerificationResult> VerifyAsync(
        BounceTaskKind kind,
        string promptText,
        string completionText,
        CancellationToken ct)
    {
        if (string.IsNullOrWhiteSpace(completionText))
            return new BounceVerificationResult(false, "Model returned an empty response.");

        switch (kind)
        {
            case BounceTaskKind.ToolCall:
                return VerifyToolCall(completionText);

            case BounceTaskKind.FinalAnswer:
                return VerifyFinalAnswer(completionText);

            case BounceTaskKind.CSharp:
            {
                string? code = ExtractCodeBlock(completionText, "csharp", "cs");
                if (string.IsNullOrWhiteSpace(code))
                    return new BounceVerificationResult(false, "Missing ```csharp code block.");
                var hygiene = BounceVerificationHelpers.ValidateCSharpHygiene(promptText, code);
                if (!hygiene.Success)
                    return hygiene;
                if (string.IsNullOrWhiteSpace(_harnessExePath))
                    return new BounceVerificationResult(false, "C# compiler verification harness is not configured.");
                if (!File.Exists(_harnessExePath))
                    return new BounceVerificationResult(false, $"C# compiler verification harness was not found at '{_harnessExePath}'.");
                return await RunHarnessAsync("--verify-csharp", code, ".cs", extraArgs: null, ct).ConfigureAwait(false);
            }

            case BounceTaskKind.Hlsl:
            {
                string? code = ExtractCodeBlock(completionText, "hlsl", "fx");
                if (string.IsNullOrWhiteSpace(code))
                    return new BounceVerificationResult(false, "Missing ```hlsl code block.");
                string entry = DetectHlslEntry(code);
                if (!string.IsNullOrWhiteSpace(_harnessExePath))
                {
                    if (!File.Exists(_harnessExePath))
                        return new BounceVerificationResult(false, $"HLSL compiler verification harness was not found at '{_harnessExePath}'.");
                    return await RunHarnessAsync("--verify-hlsl", code, ".hlsl", ["cs_6_6", entry], ct).ConfigureAwait(false);
                }
                if (!string.IsNullOrWhiteSpace(_dxcExePath))
                {
                    return await RunDirectDxcAsync(code, entry, ct).ConfigureAwait(false);
                }
                return new BounceVerificationResult(false, "HLSL compiler verification harness is not configured.");
            }

            case BounceTaskKind.HtmlJs:
                return await VerifyHtmlJsAsync(completionText, ct).ConfigureAwait(false);

            case BounceTaskKind.Python:
                return await VerifyPythonAsync(promptText, completionText, ct).ConfigureAwait(false);

            case BounceTaskKind.UnifiedDiff:
            {
                string? diff = ExtractCodeBlock(completionText, "diff", "patch");
                if (string.IsNullOrWhiteSpace(diff))
                {
                    if (completionText.Contains("--- ", StringComparison.Ordinal) &&
                        completionText.Contains("+++ ", StringComparison.Ordinal))
                    {
                        diff = completionText.Trim();
                    }
                    else
                    {
                        return new BounceVerificationResult(false, "Missing ```diff unified diff block.");
                    }
                }
                return BounceVerificationHelpers.ValidateUnifiedDiff(diff);
            }

            case BounceTaskKind.Regex:
            {
                string? pattern = ExtractCodeBlock(completionText, "regex", "regexp");
                if (string.IsNullOrWhiteSpace(pattern))
                    return new BounceVerificationResult(false, "Missing ```regex code block containing only the raw regular expression.");
                return BounceVerificationHelpers.ValidateRegexBlock(pattern);
            }

            default:
                return new BounceVerificationResult(true, null);
        }
    }

    public static string? ExtractCodeBlock(string text, params string[] langs)
    {
        var matches = FencedCodeBlockRegex().Matches(text);
        if (matches.Count == 0)
            return null;

        if (langs == null || langs.Length == 0)
            return matches[^1].Groups[2].Value.Trim();

        foreach (string lang in langs)
        {
            for (int i = matches.Count - 1; i >= 0; i--)
            {
                string info = matches[i].Groups[1].Value.Trim();
                int spaceIdx = info.IndexOfAny([' ', '\t']);
                if (spaceIdx >= 0)
                    info = info[..spaceIdx];

                if (string.Equals(info, lang, StringComparison.OrdinalIgnoreCase))
                    return matches[i].Groups[2].Value.Trim();
            }
        }

        // Fall back ONLY to untagged fenced blocks (empty info string), never unrelated explicit language tags
        for (int i = matches.Count - 1; i >= 0; i--)
        {
            string info = matches[i].Groups[1].Value.Trim();
            if (info.Length == 0)
                return matches[i].Groups[2].Value.Trim();
        }

        return null;
    }

    internal static bool TryExtractValidToolCall(string text, out string toolCallMarkup)
    {
        toolCallMarkup = string.Empty;
        if (string.IsNullOrWhiteSpace(text))
            return false;

        var matches = ToolCallRegex().Matches(text);
        for (int i = matches.Count - 1; i >= 0; i--)
        {
            string candidate = matches[i].Value.Trim();
            if (VerifyToolCall(candidate).Success)
            {
                toolCallMarkup = candidate;
                return true;
            }
        }
        return false;
    }

    private static string DetectHlslEntry(string code)
    {
        var m = HlslEntryRegex().Match(code);
        if (m.Success) return m.Groups[1].Value;
        return code.Contains("CSMain", StringComparison.Ordinal) ? "CSMain" : "main";
    }

    private static BounceVerificationResult VerifyToolCall(string text)
    {
        var m = ToolCallRegex().Match(text);
        if (!m.Success)
            return new BounceVerificationResult(false, "Response must wrap valid JSON inside <tool_call>{...}</tool_call> tags.");
        try
        {
            string json = m.Groups[1].Value;
            int maxBytes = Encoding.UTF8.GetMaxByteCount(json.Length);
            byte[]? rented = null;
            Span<byte> utf8 = maxBytes <= 1024
                ? stackalloc byte[1024]
                : (rented = ArrayPool<byte>.Shared.Rent(maxBytes)).AsSpan(0, maxBytes);
            try
            {
                int written = Encoding.UTF8.GetBytes(json, utf8);
                var reader = new Utf8JsonReader(utf8[..written]);
                if (!reader.Read() || reader.TokenType != JsonTokenType.StartObject)
                    return new BounceVerificationResult(false, "Invalid JSON inside <tool_call>: expected JSON object.");

                bool hasValidName = false;
                bool hasObjectArgs = false;

                while (reader.Read())
                {
                    if (reader.TokenType == JsonTokenType.EndObject)
                        break;

                    if (reader.TokenType != JsonTokenType.PropertyName)
                        continue;

                    bool isName = reader.ValueTextEquals("name"u8);
                    bool isArgs = reader.ValueTextEquals("arguments"u8);

                    if (!reader.Read())
                        break;

                    if (isName)
                    {
                        hasValidName = reader.TokenType == JsonTokenType.String && !string.IsNullOrWhiteSpace(reader.GetString());
                    }
                    else if (isArgs)
                    {
                        hasObjectArgs = reader.TokenType == JsonTokenType.StartObject;
                    }

                    if (reader.TokenType is JsonTokenType.StartObject or JsonTokenType.StartArray)
                        reader.Skip();
                }

                if (!hasValidName)
                    return new BounceVerificationResult(false, "<tool_call> JSON must contain a non-empty string \"name\" field.");
                if (!hasObjectArgs)
                    return new BounceVerificationResult(false, "<tool_call> JSON must contain an object \"arguments\" field.");
                return new BounceVerificationResult(true, null);
            }
            finally
            {
                if (rented != null)
                    ArrayPool<byte>.Shared.Return(rented);
            }
        }
        catch (JsonException ex)
        {
            return new BounceVerificationResult(false, $"Invalid JSON inside <tool_call>: {ex.Message}");
        }
    }

    private static BounceVerificationResult VerifyFinalAnswer(string text)
    {
        var matches = FinalAnswerRegex().Matches(text);
        if (matches.Count == 0)
            return new BounceVerificationResult(false, "Response truncated or missing required `FINAL_ANSWER: <value>` line.");

        string val = matches[^1].Groups[1].Value.Trim();
        if (string.IsNullOrWhiteSpace(val))
            return new BounceVerificationResult(false, "Response truncated or missing required `FINAL_ANSWER: <value>` line.");

        if (val.StartsWith('*') ||
            val.EndsWith('*') ||
            val.Contains("**", StringComparison.Ordinal) ||
            val.Contains('`', StringComparison.Ordinal))
        {
            return new BounceVerificationResult(false, "FINAL_ANSWER value must be plain text without markdown formatting (*, **, or backticks).");
        }

        return new BounceVerificationResult(true, null);
    }

    private static bool IsJavaScriptScriptTag(string attributes, out bool isModule)
    {
        isModule = false;
        if (string.IsNullOrWhiteSpace(attributes))
            return true;

        var typeMatch = ScriptTypeAttrRegex().Match(attributes);
        if (!typeMatch.Success)
            return true;

        string rawType = typeMatch.Groups[1].Success
            ? typeMatch.Groups[1].Value
            : typeMatch.Groups[2].Success
                ? typeMatch.Groups[2].Value
                : typeMatch.Groups[3].Value;

        string mediaType = rawType.Trim();
        int semiIdx = mediaType.IndexOf(';');
        if (semiIdx >= 0)
            mediaType = mediaType[..semiIdx].Trim();

        if (mediaType.Length == 0)
            return true;

        if (string.Equals(mediaType, "text/javascript", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(mediaType, "application/javascript", StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }

        if (string.Equals(mediaType, "module", StringComparison.OrdinalIgnoreCase))
        {
            isModule = true;
            return true;
        }

        return false;
    }

    private async Task<BounceVerificationResult> VerifyHtmlJsAsync(string text, CancellationToken ct)
    {
        string? html = ExtractCodeBlock(text, "html", "htm");
        if (string.IsNullOrWhiteSpace(html))
        {
            if (text.Contains("<!DOCTYPE html", StringComparison.OrdinalIgnoreCase) || text.Contains("<html", StringComparison.OrdinalIgnoreCase))
                html = text;
            else
                return new BounceVerificationResult(false, "Missing ```html single-file document.");
        }

        // 1. HTML structure & balanced structural tags
        var htmlCheck = BounceVerificationHelpers.ValidateHtmlStructure(html);
        if (!htmlCheck.Success)
            return htmlCheck;

        // 2. Pure-C# CSS validator across all <style> blocks
        var cssCheck = BounceVerificationHelpers.ValidateCssBlocks(html);
        if (!cssCheck.Success)
            return cssCheck;

        // 3. JavaScript syntax (all <script> blocks + inline event handlers) via sandboxed node --check
        var scriptMatches = ScriptBlockRegex().Matches(html);
        if (scriptMatches.Count == 0)
            return new BounceVerificationResult(false, "HTML document is missing a closed <script>...</script> block.");

        var sb = new StringBuilder();
        int jsBlockCount = 0;
        bool hasModule = false;
        foreach (Match sm in scriptMatches)
        {
            string attrs = sm.Groups[1].Value;
            if (!IsJavaScriptScriptTag(attrs, out bool isModule))
                continue;

            jsBlockCount++;
            hasModule |= isModule;
            sb.AppendLine(sm.Groups[2].Value);
        }

        string inlineHandlersJs = BounceVerificationHelpers.ExtractInlineEventHandlersAsJs(html);
        string combinedJsForDom = sb.ToString();
        if (!string.IsNullOrWhiteSpace(inlineHandlersJs))
        {
            sb.AppendLine(inlineHandlersJs);
            combinedJsForDom = combinedJsForDom + "\n" + inlineHandlersJs;
        }

        if (jsBlockCount == 0 && string.IsNullOrWhiteSpace(inlineHandlersJs))
            return new BounceVerificationResult(true, null);

        string tempDir = CreateIsolatedTempDir();
        string tmpJs = Path.Combine(tempDir, hasModule ? "check.mjs" : "check.js");
        try
        {
            await File.WriteAllTextAsync(tmpJs, sb.ToString(), Utf8NoBom, ct).ConfigureAwait(false);
            var res = await RunSandboxedAsync(_nodeExe, ["--check", tmpJs], tempDir, _scriptTimeout, ct).ConfigureAwait(false);
            if (!OperatingSystem.IsWindows()
                && _enableNamespaceIsolation
                && !res.TimedOut
                && res.ExitCode != 0
                && res.StandardError.Contains("Native stack trace", StringComparison.OrdinalIgnoreCase))
            {
                // Node.js 22/24 on some Linux kernels/CI containers aborts in node::Start under CLONE_NEWPID
                // when /proc is not remounted. Retry --check (parse-only, no execution) inside the same
                // OsProcessSandbox with namespace isolation disabled (retaining NO_NEW_PRIVS, rlimits, and timeout).
                res = await RunSandboxedAsync(_nodeExe, ["--check", tmpJs], tempDir, _scriptTimeout, ct, enableNamespaceIsolationOverride: false).ConfigureAwait(false);
            }
            if (res.TimedOut)
            {
                return new BounceVerificationResult(false, $"Node --check timed out after {_scriptTimeout.TotalMilliseconds:F0} ms.");
            }
            if (res.ExitCode != 0)
            {
                string err = string.IsNullOrWhiteSpace(res.StandardError) ? "JavaScript syntax error in <script> block." : res.StandardError.Trim();
                if (err.Length > 800) err = err[..800];
                return new BounceVerificationResult(false, $"Node --check failed: {err}");
            }

            // 4. Static DOM ID cross-reference check (document.getElementById / querySelector('#id'))
            var domCheck = BounceVerificationHelpers.ValidateDomIdReferences(html, combinedJsForDom);
            if (!domCheck.Success)
                return domCheck;

            return new BounceVerificationResult(true, null);
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception ex)
        {
            return new BounceVerificationResult(false, $"JavaScript syntax verifier '{_nodeExe}' unavailable or failed to launch: {ex.Message}");
        }
        finally
        {
            CleanupTempDir(tempDir);
        }
    }

    private async Task<BounceVerificationResult> VerifyPythonAsync(string promptText, string text, CancellationToken ct)
    {
        string? code = ExtractCodeBlock(text, "python", "py");
        if (string.IsNullOrWhiteSpace(code))
            return new BounceVerificationResult(false, "Missing ```python code block.");

        string tempDir = CreateIsolatedTempDir();
        string tmpPy = Path.Combine(tempDir, "check.py");
        try
        {
            await File.WriteAllTextAsync(tmpPy, code, Utf8NoBom, ct).ConfigureAwait(false);
            string resolvedPython = _pythonExe;
            SandboxExecutionResult res;
            try
            {
                res = await RunSandboxedAsync(resolvedPython, ["-m", "py_compile", tmpPy], tempDir, _scriptTimeout, ct).ConfigureAwait(false);
            }
            catch (Exception ex) when (!OperatingSystem.IsWindows()
                                       && string.Equals(_pythonExe, "python", StringComparison.Ordinal)
                                       && (ex is Win32Exception or FileNotFoundException or InvalidOperationException))
            {
                resolvedPython = "python3";
                res = await RunSandboxedAsync(resolvedPython, ["-m", "py_compile", tmpPy], tempDir, _scriptTimeout, ct).ConfigureAwait(false);
            }

            if (res.TimedOut)
            {
                return new BounceVerificationResult(false, $"Python py_compile timed out after {_scriptTimeout.TotalMilliseconds:F0} ms.");
            }
            if (res.ExitCode != 0)
            {
                string err = string.IsNullOrWhiteSpace(res.StandardError) ? "Python syntax error." : res.StandardError.Trim();
                if (err.Length > 800) err = err[..800];
                return new BounceVerificationResult(false, $"Python py_compile failed: {err}");
            }

            if (!_enableRuntimeTests)
                return new BounceVerificationResult(true, null);

            // Stage B: Sandboxed runtime & generic test verification (AST-filtered, 4s timeout, no network, memory limit)
            string runnerPy = Path.Combine(tempDir, "_glacier_verify_runner.py");
            string promptFile = Path.Combine(tempDir, "prompt.txt");
            await File.WriteAllTextAsync(runnerPy, BounceVerificationHelpers.PythonRuntimeVerifierScript, Utf8NoBom, ct).ConfigureAwait(false);
            await File.WriteAllTextAsync(promptFile, promptText ?? string.Empty, Utf8NoBom, ct).ConfigureAwait(false);

            long runtimeMemLimit = _memoryLimitBytes ?? (512L * 1024 * 1024);
            var runtimeRes = await RunSandboxedAsync(
                resolvedPython,
                ["-I", "-B", runnerPy, tmpPy, promptFile],
                tempDir,
                _pythonRuntimeTimeout,
                ct,
                memoryLimitBytesOverride: runtimeMemLimit,
                allowNetworkOverride: false).ConfigureAwait(false);

            if (runtimeRes.TimedOut)
            {
                return new BounceVerificationResult(false, $"Python runtime verification timed out after {_pythonRuntimeTimeout.TotalMilliseconds:F0} ms (possible infinite loop or excessive work).");
            }
            if (runtimeRes.ExitCode != 0)
            {
                string err = !string.IsNullOrWhiteSpace(runtimeRes.StandardError)
                    ? runtimeRes.StandardError.Trim()
                    : !string.IsNullOrWhiteSpace(runtimeRes.StandardOutput)
                        ? runtimeRes.StandardOutput.Trim()
                        : "Python runtime verification failed.";
                if (err.Length > 1000) err = err[..1000];
                return new BounceVerificationResult(false, err);
            }

            return new BounceVerificationResult(true, null);
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception ex) when (!_isCustomPythonExe && ex is Win32Exception or FileNotFoundException or InvalidOperationException)
        {
            GlacierDiagnostics.LogDebug($"[PeerBounceService] Python binary '{_pythonExe}' unavailable; using pure-C# Python syntax verifier: {ex.Message}");
            return VerifyPythonSyntaxPureCSharp(code);
        }
        catch (Exception ex)
        {
            return new BounceVerificationResult(false, $"Python syntax verifier '{_pythonExe}' unavailable or failed to launch: {ex.Message}");
        }
        finally
        {
            CleanupTempDir(tempDir);
        }
    }

    internal static BounceVerificationResult VerifyPythonSyntaxPureCSharp(string code)
    {
        if (string.IsNullOrWhiteSpace(code))
            return new BounceVerificationResult(false, "Python py_compile failed (lexical): empty code block.");

        var delimiterStack = new Stack<(char Open, int Line)>();
        var indentStack = new List<int> { 0 };
        bool expectingIndentBlock = false;

        bool inTripleSingle = false;
        bool inTripleDouble = false;
        bool inSingle = false;
        bool inDouble = false;
        bool lineContinuation = false;
        int lineNumber = 0;

        string normalized = code.Replace("\r\n", "\n", StringComparison.Ordinal).Replace("\r", "\n", StringComparison.Ordinal);
        string[] lines = normalized.Split('\n');
        int lineCount = (normalized.EndsWith('\n') && lines.Length > 0 && lines[^1].Length == 0)
            ? lines.Length - 1
            : lines.Length;
        for (int li = 0; li < lineCount; li++)
        {
            lineNumber = li + 1;
            string line = lines[li];

            // Compute leading indentation only when not continuing a string, open bracket expression, or trailing '\'
            if (!inTripleSingle && !inTripleDouble && !inSingle && !inDouble && delimiterStack.Count == 0 && !lineContinuation)
            {
                int indent = 0;
                bool hasSpace = false;
                bool hasTab = false;
                int p = 0;
                while (p < line.Length && (line[p] == ' ' || line[p] == '\t'))
                {
                    if (line[p] == ' ')
                    {
                        hasSpace = true;
                        indent++;
                    }
                    else
                    {
                        hasTab = true;
                        indent += 8;
                    }
                    p++;
                }

                bool isBlankOrComment = p >= line.Length || line[p] == '#';
                if (!isBlankOrComment)
                {
                    if (hasSpace && hasTab)
                        return new BounceVerificationResult(false, $"Python py_compile failed (lexical): inconsistent use of tabs and spaces in indentation at line {lineNumber}.");

                    if (expectingIndentBlock)
                    {
                        if (indent <= indentStack[^1])
                            return new BounceVerificationResult(false, $"Python py_compile failed (lexical): expected an indented block at line {lineNumber}.");
                        indentStack.Add(indent);
                        expectingIndentBlock = false;
                    }
                    else if (indent > indentStack[^1])
                    {
                        return new BounceVerificationResult(false, $"Python py_compile failed (lexical): unexpected indent at line {lineNumber}.");
                    }
                    else if (indent < indentStack[^1])
                    {
                        while (indentStack.Count > 1 && indent < indentStack[^1])
                        {
                            indentStack.RemoveAt(indentStack.Count - 1);
                        }
                        if (indent != indentStack[^1])
                            return new BounceVerificationResult(false, $"Python py_compile failed (lexical): unindent does not match any outer indentation level at line {lineNumber}.");
                    }
                }
            }

            bool nextLineContinuation = false;
            char lastNonWsChar = '\0';
            int codeStartIdx = -1;

            for (int ci = 0; ci < line.Length; ci++)
            {
                char ch = line[ci];

                if (inTripleSingle)
                {
                    if (ch == '\\' && ci + 1 < line.Length) { ci++; continue; }
                    if (ch == '\'' && ci + 2 < line.Length && line[ci + 1] == '\'' && line[ci + 2] == '\'')
                    {
                        inTripleSingle = false;
                        ci += 2;
                        lastNonWsChar = '\'';
                    }
                    continue;
                }

                if (inTripleDouble)
                {
                    if (ch == '\\' && ci + 1 < line.Length) { ci++; continue; }
                    if (ch == '"' && ci + 2 < line.Length && line[ci + 1] == '"' && line[ci + 2] == '"')
                    {
                        inTripleDouble = false;
                        ci += 2;
                        lastNonWsChar = '"';
                    }
                    continue;
                }

                if (inSingle)
                {
                    if (ch == '\\')
                    {
                        if (ci + 1 < line.Length) { ci++; }
                        else { nextLineContinuation = true; }
                        continue;
                    }
                    if (ch == '\'')
                    {
                        inSingle = false;
                        lastNonWsChar = '\'';
                    }
                    continue;
                }

                if (inDouble)
                {
                    if (ch == '\\')
                    {
                        if (ci + 1 < line.Length) { ci++; }
                        else { nextLineContinuation = true; }
                        continue;
                    }
                    if (ch == '"')
                    {
                        inDouble = false;
                        lastNonWsChar = '"';
                    }
                    continue;
                }

                if (ch == '#')
                    break;

                if (ch is ' ' or '\t')
                    continue;

                if (codeStartIdx < 0)
                    codeStartIdx = ci;

                if (ch == '\'' && ci + 2 < line.Length && line[ci + 1] == '\'' && line[ci + 2] == '\'')
                {
                    inTripleSingle = true;
                    ci += 2;
                    continue;
                }

                if (ch == '"' && ci + 2 < line.Length && line[ci + 1] == '"' && line[ci + 2] == '"')
                {
                    inTripleDouble = true;
                    ci += 2;
                    continue;
                }

                if (ch == '\'')
                {
                    inSingle = true;
                    continue;
                }

                if (ch == '"')
                {
                    inDouble = true;
                    continue;
                }

                if (ch is '(' or '[' or '{')
                {
                    delimiterStack.Push((ch, lineNumber));
                }
                else if (ch is ')' or ']' or '}')
                {
                    if (delimiterStack.Count == 0)
                        return new BounceVerificationResult(false, $"Python py_compile failed (lexical): unmatched '{ch}' at line {lineNumber}.");

                    var (open, _) = delimiterStack.Pop();
                    bool matches = (open == '(' && ch == ')') || (open == '[' && ch == ']') || (open == '{' && ch == '}');
                    if (!matches)
                        return new BounceVerificationResult(false, $"Python py_compile failed (lexical): closing '{ch}' does not match '{open}' at line {lineNumber}.");
                }

                if (ch == '\\')
                {
                    if (ci != line.Length - 1)
                        return new BounceVerificationResult(false, $"Python py_compile failed (lexical): unexpected character after line continuation character at line {lineNumber}.");

                    nextLineContinuation = true;
                    lastNonWsChar = '\\';
                    continue;
                }

                lastNonWsChar = ch;
            }

            if ((inSingle || inDouble) && !nextLineContinuation)
                return new BounceVerificationResult(false, $"Python py_compile failed (lexical): unterminated string literal at line {lineNumber}.");

            lineContinuation = nextLineContinuation;

            if (!inTripleSingle && !inTripleDouble && !inSingle && !inDouble && delimiterStack.Count == 0 && codeStartIdx >= 0)
            {
                if (lastNonWsChar == ':')
                {
                    expectingIndentBlock = true;
                }
                else if (StartsWithPythonBlockKeyword(line.AsSpan(codeStartIdx)) && lastNonWsChar != '\\')
                {
                    // Multi-line header only valid if brackets were left open (already checked Count == 0)
                    // or an inline suite follows ':' on the same line
                    if (!ContainsColonOutsideQuotes(line.AsSpan(codeStartIdx)))
                        return new BounceVerificationResult(false, $"Python py_compile failed (lexical): expected ':' at end of block statement on line {lineNumber}.");
                }
            }
        }

        if (inTripleSingle || inTripleDouble)
            return new BounceVerificationResult(false, "Python py_compile failed (lexical): unterminated triple-quoted string literal.");

        if (inSingle || inDouble)
            return new BounceVerificationResult(false, $"Python py_compile failed (lexical): unterminated string literal at line {lineNumber}.");

        if (lineContinuation)
            return new BounceVerificationResult(false, $"Python py_compile failed (lexical): unexpected EOF after line continuation at line {lineNumber}.");

        if (delimiterStack.Count > 0)
        {
            var (open, openLine) = delimiterStack.Peek();
            return new BounceVerificationResult(false, $"Python py_compile failed (lexical): '{open}' at line {openLine} was never closed.");
        }

        if (expectingIndentBlock)
            return new BounceVerificationResult(false, $"Python py_compile failed (lexical): expected an indented block after line {lineNumber}.");

        return new BounceVerificationResult(true, null);
    }

    private static bool StartsWithPythonBlockKeyword(ReadOnlySpan<char> trimmed)
    {
        return MatchesKeyword(trimmed, "def") ||
               MatchesKeyword(trimmed, "class") ||
               MatchesKeyword(trimmed, "if") ||
               MatchesKeyword(trimmed, "elif") ||
               MatchesKeyword(trimmed, "else") ||
               MatchesKeyword(trimmed, "for") ||
               MatchesKeyword(trimmed, "while") ||
               MatchesKeyword(trimmed, "try") ||
               MatchesKeyword(trimmed, "except") ||
               MatchesKeyword(trimmed, "finally") ||
               MatchesKeyword(trimmed, "with") ||
               MatchesKeyword(trimmed, "async");
    }

    private static bool MatchesKeyword(ReadOnlySpan<char> span, string kw)
    {
        if (!span.StartsWith(kw, StringComparison.Ordinal))
            return false;
        if (span.Length == kw.Length)
            return true;
        char next = span[kw.Length];
        return next is ' ' or '\t' or '(' or ':';
    }

    private static bool ContainsColonOutsideQuotes(ReadOnlySpan<char> span)
    {
        bool inS = false, inD = false;
        for (int i = 0; i < span.Length; i++)
        {
            char c = span[i];
            if (inS) { if (c == '\\') i++; else if (c == '\'') inS = false; continue; }
            if (inD) { if (c == '\\') i++; else if (c == '"') inD = false; continue; }
            if (c == '#') break;
            if (c == '\'') inS = true;
            else if (c == '"') inD = true;
            else if (c == ':') return true;
        }
        return false;
    }

    private async Task<BounceVerificationResult> RunHarnessAsync(
        string flag,
        string code,
        string ext,
        string[]? extraArgs,
        CancellationToken ct)
    {
        string tempDir = CreateIsolatedTempDir();
        string tmp = Path.Combine(tempDir, $"verify{ext}");
        try
        {
            await File.WriteAllTextAsync(tmp, code, Utf8NoBom, ct).ConfigureAwait(false);
            var args = new List<string> { flag, tmp };
            if (extraArgs != null) args.AddRange(extraArgs);

            var res = await RunSandboxedAsync(_harnessExePath!, args, tempDir, _harnessTimeout, ct).ConfigureAwait(false);
            if (res.TimedOut)
            {
                return new BounceVerificationResult(false, $"Compiler verification timed out after {_harnessTimeout.TotalMilliseconds:F0} ms.");
            }
            if (res.ExitCode == 0)
                return new BounceVerificationResult(true, null);

            string detail = res.StandardOutput;
            try
            {
                var diagPayload = JsonSerializer.Deserialize(res.StandardOutput, ServeJsonContext.Default.HarnessDiagnosticPayload);
                if (diagPayload != null && !string.IsNullOrWhiteSpace(diagPayload.Error))
                {
                    detail = string.IsNullOrWhiteSpace(diagPayload.DiagnosticId)
                        ? diagPayload.Error
                        : $"{diagPayload.DiagnosticId}: {diagPayload.Error}";
                }
            }
            catch (JsonException ex)
            {
                GlacierDiagnostics.LogDebug($"[PeerBounceService] Harness diagnostic output was not JSON: {ex.Message}");
                if (string.IsNullOrWhiteSpace(detail)) detail = res.StandardError;
            }
            if (string.IsNullOrWhiteSpace(detail)) detail = "Compiler verification failed.";
            if (detail.Length > 1200) detail = detail[..1200];
            return new BounceVerificationResult(false, detail.Trim());
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception ex)
        {
            return new BounceVerificationResult(false, $"Failed to launch compiler verification harness '{_harnessExePath}': {ex.Message}");
        }
        finally
        {
            CleanupTempDir(tempDir);
        }
    }

    private async Task<BounceVerificationResult> RunDirectDxcAsync(string code, string entry, CancellationToken ct)
    {
        string tempDir = CreateIsolatedTempDir();
        string tmpHlsl = Path.Combine(tempDir, "shader.hlsl");
        string tmpOut = Path.Combine(tempDir, "shader.dxil");
        try
        {
            await File.WriteAllTextAsync(tmpHlsl, code, Utf8NoBom, ct).ConfigureAwait(false);
            var res = await RunSandboxedAsync(
                _dxcExePath!,
                ["-T", "cs_6_6", "-E", entry, "-Fo", tmpOut, tmpHlsl],
                tempDir,
                _harnessTimeout,
                ct).ConfigureAwait(false);
            if (res.TimedOut)
                return new BounceVerificationResult(false, $"DXC HLSL compilation timed out after {_harnessTimeout.TotalMilliseconds:F0} ms.");
            if (res.ExitCode == 0)
                return new BounceVerificationResult(true, null);

            string detail = !string.IsNullOrWhiteSpace(res.StandardError)
                ? res.StandardError.Trim()
                : !string.IsNullOrWhiteSpace(res.StandardOutput)
                    ? res.StandardOutput.Trim()
                    : "DXC HLSL compilation failed.";
            if (detail.Length > 1200) detail = detail[..1200];
            return new BounceVerificationResult(false, $"DXC failed (entry={entry}, profile=cs_6_6): {detail}");
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception ex)
        {
            return new BounceVerificationResult(false, $"Failed to launch DXC compiler '{_dxcExePath}': {ex.Message}");
        }
        finally
        {
            CleanupTempDir(tempDir);
        }
    }

    private async Task<SandboxExecutionResult> RunSandboxedAsync(
        string executable,
        IReadOnlyList<string> args,
        string workingDirectory,
        TimeSpan timeout,
        CancellationToken ct,
        bool? enableNamespaceIsolationOverride = null,
        long? memoryLimitBytesOverride = null,
        bool? allowNetworkOverride = null)
    {
        var options = new SandboxOptions
        {
            ExecutablePath = executable,
            Arguments = args,
            WorkingDirectory = workingDirectory,
            Timeout = timeout,
            MemoryLimitBytes = memoryLimitBytesOverride ?? _memoryLimitBytes,
            AllowNetwork = allowNetworkOverride ?? _allowNetwork,
            MaxProcesses = _maxProcesses,
            EnableNamespaceIsolation = enableNamespaceIsolationOverride ?? _enableNamespaceIsolation
        };

        var result = await _sandbox.ExecuteAsync(options, ct).ConfigureAwait(false);
        LastIsolationMechanism = result.IsolationMechanism;
        LastStartupLatency = result.StartupLatency;
        return result;
    }

    private static string CreateIsolatedTempDir()
    {
        string dir = Path.Combine(Path.GetTempPath(), $"glacier_bounce_{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        return dir;
    }

    private static void CleanupTempDir(string dir)
    {
        try
        {
            if (Directory.Exists(dir))
            {
                Directory.Delete(dir, recursive: true);
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            GlacierDiagnostics.LogDebug($"[PeerBounceService] Temp directory cleanup skipped for '{dir}': {ex.Message}");
        }
    }
}

/// <summary>
/// Compatibility bounce verifier delegating all process execution to <see cref="SandboxedProcessBounceVerifier"/>
/// (zero unsandboxed <c>Process.Start</c> calls).
/// </summary>
public sealed class LocalProcessBounceVerifier : IBounceVerifier
{
    private readonly SandboxedProcessBounceVerifier _inner;

    public LocalProcessBounceVerifier(string? harnessExePath, string pythonExe = "python", string nodeExe = "node")
        : this(harnessExePath, sandboxExecutor: null, pythonExe, nodeExe)
    {
    }

    public LocalProcessBounceVerifier(
        string? harnessExePath,
        ISandboxExecutor? sandboxExecutor,
        string pythonExe = "python",
        string nodeExe = "node")
    {
        _inner = new SandboxedProcessBounceVerifier(harnessExePath, sandboxExecutor, pythonExe, nodeExe);
    }

    public ISandboxExecutor SandboxExecutor => _inner.SandboxExecutor;
    public string? LastIsolationMechanism => _inner.LastIsolationMechanism;
    public TimeSpan? LastStartupLatency => _inner.LastStartupLatency;

    public static string? ExtractCodeBlock(string text, params string[] langs)
        => SandboxedProcessBounceVerifier.ExtractCodeBlock(text, langs);

    public Task<BounceVerificationResult> VerifyAsync(
        BounceTaskKind kind,
        string promptText,
        string completionText,
        CancellationToken ct)
        => _inner.VerifyAsync(kind, promptText, completionText, ct);
}

/// <summary>
/// Compiler- and peer-critic-backed auto-repair completion router.
/// </summary>
public sealed partial class PeerBounceService
{
    [GeneratedRegex(@"\bdef\s+[a-zA-Z_][a-zA-Z0-9_]*\s*\(")]
    private static partial Regex PythonDefRegex();

    [GeneratedRegex(@"\bbpy\b")]
    private static partial Regex PythonBpyWordRegex();

    [GeneratedRegex(@"\bjs\b")]
    private static partial Regex HtmlJsWordRegex();

    [GeneratedRegex(@"<think>.*?</think>\s*", RegexOptions.Singleline)]
    private static partial Regex ThinkTagRegex();

    private readonly HttpClient _http;
    private readonly IBounceVerifier _verifier;
    private readonly string _primaryEndpoint;
    private readonly string? _criticEndpoint;
    private readonly bool _compilerBounceEnabled;
    private readonly bool _verifyFirst;
    private readonly bool _escalateOnFail;
    private readonly int _maxRepairs;
    private readonly TimeSpan _criticTimeout;

    private string? _cachedPrimaryModel;
    private string? _cachedCriticModel;

    private long _totalRequests;
    private long _bypassedRequests;
    private long _criticAssistedRequests;
    private long _criticFallbacks;
    private long _verifierChecks;
    private long _verifierFirstPassOk;
    private long _repairAttempts;
    private long _repairsSucceeded;
    private long _escalationsTriggered;
    private long _escalationsSucceeded;

    public PeerBounceService(
        HttpClient httpClient,
        IBounceVerifier verifier,
        string primaryEndpoint,
        string? criticEndpoint = null,
        bool compilerBounceEnabled = true,
        int maxRepairs = 2,
        TimeSpan? criticTimeout = null,
        bool verifyFirst = false,
        bool escalateOnFail = false)
    {
        ArgumentNullException.ThrowIfNull(httpClient);
        ArgumentNullException.ThrowIfNull(verifier);
        ArgumentException.ThrowIfNullOrWhiteSpace(primaryEndpoint);

        _http = httpClient;
        _verifier = verifier;
        _primaryEndpoint = primaryEndpoint.TrimEnd('/');
        _criticEndpoint = string.IsNullOrWhiteSpace(criticEndpoint) ? null : criticEndpoint.TrimEnd('/');
        _compilerBounceEnabled = compilerBounceEnabled;
        _verifyFirst = verifyFirst;
        _escalateOnFail = escalateOnFail;
        _maxRepairs = Math.Clamp(maxRepairs, 0, 3);
        _criticTimeout = criticTimeout ?? TimeSpan.FromSeconds(45);
    }

    public TimeSpan CriticTimeout => _criticTimeout;
    public bool VerifyFirst => _verifyFirst;
    public bool EscalateOnFail => _escalateOnFail;

    public BounceStatusResponse GetStatus() => new()
    {
        PrimaryEndpoint = _primaryEndpoint,
        CriticEndpoint = _criticEndpoint,
        CompilerBounceEnabled = _compilerBounceEnabled,
        VerifyFirst = _verifyFirst,
        EscalateOnFail = _escalateOnFail,
        MaxRepairs = _maxRepairs,
        TotalRequests = Interlocked.Read(ref _totalRequests),
        BypassedRequests = Interlocked.Read(ref _bypassedRequests),
        CriticAssistedRequests = Interlocked.Read(ref _criticAssistedRequests),
        CriticFallbacks = Interlocked.Read(ref _criticFallbacks),
        VerifierChecks = Interlocked.Read(ref _verifierChecks),
        VerifierFirstPassOk = Interlocked.Read(ref _verifierFirstPassOk),
        RepairAttempts = Interlocked.Read(ref _repairAttempts),
        RepairsSucceeded = Interlocked.Read(ref _repairsSucceeded),
        EscalationsTriggered = Interlocked.Read(ref _escalationsTriggered),
        EscalationsSucceeded = Interlocked.Read(ref _escalationsSucceeded),
    };

    public static BounceTaskKind ClassifyRequest(IReadOnlyList<ChatMessage> messages, int maxTokens)
    {
        ArgumentNullException.ThrowIfNull(messages);

        string userText = "";
        var fullSb = new StringBuilder();
        foreach (var m in messages)
        {
            fullSb.Append('\n').Append(m.Content);
            if (string.Equals(m.Role, "user", StringComparison.OrdinalIgnoreCase))
                userText = m.Content ?? "";
        }

        string lower = userText.ToLowerInvariant();
        string fullLower = fullSb.ToString().ToLowerInvariant();

        // 1. Bypass direct retrieval / sleep-memory / NIAH haystack prompts / short probes (zero latency overhead)
        if (fullLower.Contains("consolidated episodic memory", StringComparison.Ordinal) ||
            fullLower.Contains("sleep memory", StringComparison.Ordinal) ||
            fullLower.Contains("recall the exact", StringComparison.Ordinal) ||
            (userText.Length > 3200 &&
             !lower.Contains("```", StringComparison.Ordinal) &&
             !lower.Contains("csharp", StringComparison.Ordinal) &&
             !lower.Contains("hlsl", StringComparison.Ordinal) &&
             !lower.Contains("python", StringComparison.Ordinal) &&
             !lower.Contains("html", StringComparison.Ordinal) &&
             !lower.Contains("css", StringComparison.Ordinal) &&
             !lower.Contains("javascript", StringComparison.Ordinal) &&
             !PythonBpyWordRegex().IsMatch(lower)) ||
            maxTokens <= 96)
        {
            return BounceTaskKind.Bypass;
        }

        // 2. <tool_call> prompts
        if (userText.Contains("<tool_call>", StringComparison.OrdinalIgnoreCase) || lower.Contains("tool_call", StringComparison.Ordinal))
            return BounceTaskKind.ToolCall;

        // 3. Explicit FINAL_ANSWER: prompts BEFORE code keywords (unless prompt asks to write/implement code or a shader)
        if (userText.Contains("FINAL_ANSWER:", StringComparison.Ordinal) && !RequestsCodeImplementation(lower))
            return BounceTaskKind.FinalAnswer;

        // 4. Explicit unified diff prompts BEFORE Python (may embed reference Python code)
        if (lower.Contains("unified diff", StringComparison.Ordinal) ||
            lower.Contains("```diff", StringComparison.Ordinal) ||
            (userText.Contains("--- a/", StringComparison.Ordinal) && userText.Contains("+++ b/", StringComparison.Ordinal)))
        {
            return BounceTaskKind.UnifiedDiff;
        }

        // 5. Explicit regex prompts BEFORE Python (never match bare "regular expression" before "python")
        if (lower.Contains("```regex", StringComparison.Ordinal) ||
            lower.Contains("inside ```regex", StringComparison.Ordinal))
        {
            return BounceTaskKind.Regex;
        }

        // 6. Explicit SQL / raw-JSON output prompts BEFORE Python (never match bare "sqlite" before "python")
        if (lower.Contains("```sql", StringComparison.Ordinal) ||
            lower.Contains("sqlite-compatible select", StringComparison.Ordinal) ||
            lower.Contains("sqlite-compatible `select`", StringComparison.Ordinal) ||
            (lower.Contains("return only raw valid json", StringComparison.Ordinal) &&
             lower.Contains("no markdown code fences", StringComparison.Ordinal)))
        {
            return BounceTaskKind.General;
        }

        // 7. Standard code & web categories
        if (lower.Contains("hlsl", StringComparison.Ordinal) || lower.Contains("cs_6_6", StringComparison.Ordinal) || lower.Contains("groupshared", StringComparison.Ordinal) || lower.Contains("numthreads", StringComparison.Ordinal) || lower.Contains("compute shader", StringComparison.Ordinal))
            return BounceTaskKind.Hlsl;

        if (lower.Contains("csharp", StringComparison.Ordinal) || lower.Contains("c#", StringComparison.Ordinal) || lower.Contains(".net 10", StringComparison.Ordinal) || lower.Contains("vector256", StringComparison.Ordinal) || lower.Contains("roslyn", StringComparison.Ordinal) || lower.Contains("readonlyspan", StringComparison.Ordinal))
            return BounceTaskKind.CSharp;

        if (lower.Contains("single-file html", StringComparison.Ordinal) ||
            lower.Contains("html5", StringComparison.Ordinal) ||
            lower.Contains("<!doctype html", StringComparison.Ordinal) ||
            (lower.Contains("html", StringComparison.Ordinal) &&
             (lower.Contains("javascript", StringComparison.Ordinal) ||
              lower.Contains("css", StringComparison.Ordinal) ||
              lower.Contains("<script", StringComparison.Ordinal) ||
              lower.Contains("<style", StringComparison.Ordinal) ||
              HtmlJsWordRegex().IsMatch(lower))))
        {
            return BounceTaskKind.HtmlJs;
        }

        if (lower.Contains("python", StringComparison.Ordinal) ||
            PythonBpyWordRegex().IsMatch(lower) ||
            PythonDefRegex().IsMatch(userText))
        {
            return BounceTaskKind.Python;
        }

        return BounceTaskKind.General;
    }

    private static bool RequestsCodeImplementation(string lower)
    {
        return lower.Contains("```csharp", StringComparison.Ordinal) ||
               lower.Contains("```cs", StringComparison.Ordinal) ||
               lower.Contains("```hlsl", StringComparison.Ordinal) ||
               lower.Contains("```fx", StringComparison.Ordinal) ||
               lower.Contains("```python", StringComparison.Ordinal) ||
               lower.Contains("```py", StringComparison.Ordinal) ||
               lower.Contains("```html", StringComparison.Ordinal) ||
               lower.Contains("```diff", StringComparison.Ordinal) ||
               lower.Contains("```sql", StringComparison.Ordinal) ||
               lower.Contains("```regex", StringComparison.Ordinal) ||
               lower.Contains("write clean c#", StringComparison.Ordinal) ||
               lower.Contains("write unsafe c#", StringComparison.Ordinal) ||
               lower.Contains("write c#", StringComparison.Ordinal) ||
               lower.Contains("write a c#", StringComparison.Ordinal) ||
               lower.Contains("single-file html", StringComparison.Ordinal) ||
               lower.Contains("compute shader", StringComparison.Ordinal) ||
               lower.Contains("write a python", StringComparison.Ordinal) ||
               lower.Contains("write python", StringComparison.Ordinal) ||
               lower.Contains("implement the following in", StringComparison.Ordinal);
    }

    public Task<BounceCompletionResult> CompleteAsync(
        IReadOnlyList<ChatMessage> messages,
        string? requestedModel,
        double temperature,
        int maxTokens,
        CancellationToken ct)
        => CompleteAsync(messages, requestedModel, temperature, maxTokens, reasoningEffort: null, chatTemplateKwargs: null, ct);

    public async Task<BounceCompletionResult> CompleteAsync(
        IReadOnlyList<ChatMessage> messages,
        string? requestedModel,
        double temperature,
        int maxTokens,
        string? reasoningEffort,
        ChatTemplateKwargs? chatTemplateKwargs,
        CancellationToken ct)
    {
        ArgumentNullException.ThrowIfNull(messages);

        ChatMessage[] messageArray = messages as ChatMessage[] ?? new List<ChatMessage>(messages).ToArray();

        Interlocked.Increment(ref _totalRequests);
        int effectiveMaxTokens = maxTokens > 0 ? maxTokens : 1024;
        var kind = ClassifyRequest(messageArray, effectiveMaxTokens);
        string primaryModel = await ResolveModelIdAsync(_primaryEndpoint, isCritic: false, requestedModel, ct).ConfigureAwait(false);

        if (kind == BounceTaskKind.Bypass)
        {
            Interlocked.Increment(ref _bypassedRequests);
            var direct = await CallEndpointAsync(
                _primaryEndpoint,
                primaryModel,
                messageArray,
                temperature,
                effectiveMaxTokens,
                disableThinking: false,
                reasoningEffort,
                chatTemplateKwargs,
                timeout: null,
                ct).ConfigureAwait(false);
            return new BounceCompletionResult(
                direct.Content,
                direct.FinishReason,
                primaryModel,
                direct.PromptTokens,
                direct.CompletionTokens,
                0,
                false,
                true,
                direct.Timings,
                direct.ReasoningContent);
        }

        string userPrompt = "";
        for (int i = messageArray.Length - 1; i >= 0; i--)
        {
            if (string.Equals(messageArray[i].Role, "user", StringComparison.OrdinalIgnoreCase))
            {
                userPrompt = messageArray[i].Content ?? "";
                break;
            }
        }

        // Stage 1: Optional Peer Architect Contract Brief (skipped in verify-first/lazy-critic mode)
        bool criticAssisted = false;
        string? peerBrief = null;
        if (!_verifyFirst && _criticEndpoint != null && ShouldConsultCritic(kind, userPrompt))
        {
            peerBrief = await TryFetchCriticBriefAsync(kind, userPrompt, ct).ConfigureAwait(false);
            if (!string.IsNullOrWhiteSpace(peerBrief))
            {
                criticAssisted = true;
                Interlocked.Increment(ref _criticAssistedRequests);
            }
        }

        var workingMessages = BuildPrimaryMessages(messageArray, peerBrief);
        var primaryResp = await CallEndpointAsync(
            _primaryEndpoint,
            primaryModel,
            workingMessages,
            temperature,
            effectiveMaxTokens,
            disableThinking: false,
            reasoningEffort,
            chatTemplateKwargs,
            timeout: null,
            ct).ConfigureAwait(false);
        int totalPromptTokens = primaryResp.PromptTokens;
        int totalCompletionTokens = primaryResp.CompletionTokens;
        string currentText = primaryResp.Content;
        string? currentReasoning = primaryResp.ReasoningContent;
        string currentFinish = primaryResp.FinishReason;
        UpstreamTimings? latestTimings = primaryResp.Timings;

        if (kind == BounceTaskKind.ToolCall &&
            !currentText.Contains("<tool_call>", StringComparison.OrdinalIgnoreCase) &&
            !string.IsNullOrWhiteSpace(currentReasoning) &&
            SandboxedProcessBounceVerifier.TryExtractValidToolCall(currentReasoning, out string promotedToolCall))
        {
            currentText = promotedToolCall;
        }

        bool canEscalate = _escalateOnFail && _criticEndpoint != null;
        if (!_compilerBounceEnabled || (_maxRepairs == 0 && !canEscalate) || kind == BounceTaskKind.General)
        {
            return new BounceCompletionResult(
                currentText,
                currentFinish,
                primaryModel,
                totalPromptTokens,
                totalCompletionTokens,
                0,
                criticAssisted,
                false,
                latestTimings,
                currentReasoning);
        }

        // Stage 2: Local Generic Verifier + Up to _maxRepairs Auto-Repair Turns
        int effectiveMaxRepairs = _maxRepairs;
        int assistantContextCap = kind == BounceTaskKind.HtmlJs ? 8000 : 4000;
        int repairsUsed = 0;
        bool verified = false;
        BounceVerificationResult? lastVerify = null;
        for (int attempt = 0; attempt <= effectiveMaxRepairs; attempt++)
        {
            Interlocked.Increment(ref _verifierChecks);
            var verify = await _verifier.VerifyAsync(kind, userPrompt, currentText, ct).ConfigureAwait(false);
            lastVerify = verify;
            if (verify.Success)
            {
                verified = true;
                if (attempt == 0)
                    Interlocked.Increment(ref _verifierFirstPassOk);
                else
                    Interlocked.Increment(ref _repairsSucceeded);
                break;
            }

            if (attempt == effectiveMaxRepairs)
                break;

            repairsUsed++;
            Interlocked.Increment(ref _repairAttempts);

            string? criticHint = null;
            if (_criticEndpoint != null)
            {
                string failingForCritic = string.IsNullOrWhiteSpace(currentText) && !string.IsNullOrWhiteSpace(currentReasoning)
                    ? $"[No visible content; reasoning_content excerpt]\n{currentReasoning}"
                    : currentText;
                criticHint = await TryFetchCriticRepairHintAsync(
                    kind,
                    userPrompt,
                    failingForCritic,
                    verify.ErrorMessage ?? "Verification failed",
                    ct).ConfigureAwait(false);
                if (!string.IsNullOrWhiteSpace(criticHint) && !criticAssisted)
                {
                    criticAssisted = true;
                    Interlocked.Increment(ref _criticAssistedRequests);
                }
            }

            var repairPrompt = new StringBuilder();
            repairPrompt.AppendLine($"[LOCAL VERIFIER ERROR] {verify.ErrorMessage}");
            if (string.IsNullOrWhiteSpace(currentText))
            {
                if (kind == BounceTaskKind.ToolCall)
                {
                    repairPrompt.AppendLine("[PROTOCOL HINT] Your previous visible response `content` was empty (internal reasoning alone does not execute). Emit ONLY the required `<tool_call>{\"name\": ..., \"arguments\": ...}</tool_call>` directly in visible `content`.");
                }
                else
                {
                    repairPrompt.AppendLine("[PROTOCOL HINT] Your previous visible response `content` was empty (internal reasoning alone does not execute). Emit the complete required answer directly in visible `content`.");
                }
            }
            AppendGenericRepairHint(repairPrompt, kind, verify.ErrorMessage, currentText, currentReasoning);
            if (!string.IsNullOrWhiteSpace(criticHint))
                repairPrompt.AppendLine($"[ARCHITECT HINT] {criticHint}");
            repairPrompt.AppendLine("Fix ONLY this error and return the complete, corrected, concise final response in the exact required format.");

            string assistantTurnContent;
            if (string.IsNullOrWhiteSpace(currentText))
            {
                if (!string.IsNullOrWhiteSpace(currentReasoning))
                {
                    string excerpt = currentReasoning.Length > 600 ? currentReasoning[..600] + "..." : currentReasoning;
                    assistantTurnContent = $"[No visible content emitted; internal reasoning excerpt: {excerpt}]";
                }
                else
                {
                    assistantTurnContent = "[No visible content emitted]";
                }
            }
            else
            {
                assistantTurnContent = currentText.Length > assistantContextCap ? currentText[..assistantContextCap] : currentText;
            }

            var repairMessages = new List<ChatMessage>(workingMessages)
            {
                new() { Role = "assistant", Content = assistantTurnContent },
                new() { Role = "user", Content = repairPrompt.ToString() }
            };

            bool forceDisableThinkingOnRepair = kind == BounceTaskKind.ToolCall && string.IsNullOrWhiteSpace(currentText);
            try
            {
                var repaired = await CallEndpointAsync(
                    _primaryEndpoint,
                    primaryModel,
                    repairMessages.ToArray(),
                    0.0,
                    effectiveMaxTokens,
                    disableThinking: forceDisableThinkingOnRepair,
                    forceDisableThinkingOnRepair ? null : reasoningEffort,
                    chatTemplateKwargs,
                    timeout: null,
                    ct).ConfigureAwait(false);
                totalPromptTokens += repaired.PromptTokens;
                totalCompletionTokens += repaired.CompletionTokens;
                latestTimings = repaired.Timings ?? latestTimings;
                currentReasoning = repaired.ReasoningContent;

                string repairedText = repaired.Content;
                if (kind == BounceTaskKind.ToolCall &&
                    !repairedText.Contains("<tool_call>", StringComparison.OrdinalIgnoreCase) &&
                    !string.IsNullOrWhiteSpace(repaired.ReasoningContent) &&
                    SandboxedProcessBounceVerifier.TryExtractValidToolCall(repaired.ReasoningContent, out string repairedPromoted))
                {
                    repairedText = repairedPromoted;
                }

                if (!string.IsNullOrWhiteSpace(repairedText))
                {
                    currentText = repairedText;
                    currentFinish = repaired.FinishReason;
                }
            }
            catch (OperationCanceledException) when (ct.IsCancellationRequested)
            {
                throw;
            }
            catch
            {
                // Keep best primary response gracefully if a repair turn overflows context or times out.
                break;
            }
        }

        // Stage 3: Optional Escalation to Critic on Persistent Verification Failure
        if (!verified && canEscalate)
        {
            Interlocked.Increment(ref _escalationsTriggered);
            TimeSpan escalationTimeout = TimeSpan.FromTicks(Math.Min(TimeSpan.FromMinutes(5).Ticks, _criticTimeout.Ticks * 2));
            try
            {
                string criticModel = await ResolveModelIdAsync(_criticEndpoint!, isCritic: true, null, ct).ConfigureAwait(false);
                var escalationMessages = BuildEscalationMessages(messageArray, lastVerify?.ErrorMessage);
                var escResp = await CallEndpointAsync(
                    _criticEndpoint!,
                    criticModel,
                    escalationMessages,
                    temperature,
                    effectiveMaxTokens,
                    disableThinking: false,
                    reasoningEffort,
                    chatTemplateKwargs,
                    timeout: escalationTimeout,
                    ct).ConfigureAwait(false);
                totalPromptTokens += escResp.PromptTokens;
                totalCompletionTokens += escResp.CompletionTokens;

                string escText = escResp.Content;
                string? escReasoning = escResp.ReasoningContent;
                string escFinish = escResp.FinishReason;
                UpstreamTimings? escTimings = escResp.Timings ?? latestTimings;

                if (kind == BounceTaskKind.ToolCall &&
                    !escText.Contains("<tool_call>", StringComparison.OrdinalIgnoreCase) &&
                    !string.IsNullOrWhiteSpace(escReasoning) &&
                    SandboxedProcessBounceVerifier.TryExtractValidToolCall(escReasoning, out string escPromoted))
                {
                    escText = escPromoted;
                }

                // Up to 1 local verify + repair pass on the escalated response
                bool escVerified = false;
                for (int escAttempt = 0; escAttempt <= 1; escAttempt++)
                {
                    Interlocked.Increment(ref _verifierChecks);
                    var escVerify = await _verifier.VerifyAsync(kind, userPrompt, escText, ct).ConfigureAwait(false);
                    if (escVerify.Success)
                    {
                        escVerified = true;
                        break;
                    }

                    if (escAttempt == 1)
                        break;

                    var escRepairPrompt = new StringBuilder();
                    escRepairPrompt.AppendLine($"[LOCAL VERIFIER ERROR] {escVerify.ErrorMessage}");
                    if (string.IsNullOrWhiteSpace(escText))
                    {
                        escRepairPrompt.AppendLine(kind == BounceTaskKind.ToolCall
                            ? "[PROTOCOL HINT] Your previous visible response `content` was empty. Emit ONLY the required `<tool_call>{\"name\": ..., \"arguments\": ...}</tool_call>` directly in visible `content`."
                            : "[PROTOCOL HINT] Your previous visible response `content` was empty. Emit the complete required answer directly in visible `content`.");
                    }
                    AppendGenericRepairHint(escRepairPrompt, kind, escVerify.ErrorMessage, escText, escReasoning);
                    escRepairPrompt.AppendLine("Fix ONLY this error and return the complete, corrected, concise final response in the exact required format.");

                    string escAssistantTurn = string.IsNullOrWhiteSpace(escText)
                        ? "[No visible content emitted]"
                        : (escText.Length > assistantContextCap ? escText[..assistantContextCap] : escText);

                    var escRepairMessages = new List<ChatMessage>(escalationMessages)
                    {
                        new() { Role = "assistant", Content = escAssistantTurn },
                        new() { Role = "user", Content = escRepairPrompt.ToString() }
                    };

                    bool disableThinkOnEscRepair = kind == BounceTaskKind.ToolCall && string.IsNullOrWhiteSpace(escText);
                    var escRepaired = await CallEndpointAsync(
                        _criticEndpoint!,
                        criticModel,
                        escRepairMessages.ToArray(),
                        0.0,
                        effectiveMaxTokens,
                        disableThinking: disableThinkOnEscRepair,
                        disableThinkOnEscRepair ? null : reasoningEffort,
                        chatTemplateKwargs,
                        timeout: escalationTimeout,
                        ct).ConfigureAwait(false);
                    totalPromptTokens += escRepaired.PromptTokens;
                    totalCompletionTokens += escRepaired.CompletionTokens;
                    escTimings = escRepaired.Timings ?? escTimings;
                    escReasoning = escRepaired.ReasoningContent;

                    string escRepairedText = escRepaired.Content;
                    if (kind == BounceTaskKind.ToolCall &&
                        !escRepairedText.Contains("<tool_call>", StringComparison.OrdinalIgnoreCase) &&
                        !string.IsNullOrWhiteSpace(escRepaired.ReasoningContent) &&
                        SandboxedProcessBounceVerifier.TryExtractValidToolCall(escRepaired.ReasoningContent, out string escRepPromoted))
                    {
                        escRepairedText = escRepPromoted;
                    }

                    if (!string.IsNullOrWhiteSpace(escRepairedText))
                    {
                        escText = escRepairedText;
                        escFinish = escRepaired.FinishReason;
                    }
                }

                if (escVerified)
                {
                    Interlocked.Increment(ref _escalationsSucceeded);
                    if (!criticAssisted)
                    {
                        criticAssisted = true;
                        Interlocked.Increment(ref _criticAssistedRequests);
                    }
                    return new BounceCompletionResult(
                        escText,
                        escFinish,
                        criticModel,
                        totalPromptTokens,
                        totalCompletionTokens,
                        repairsUsed,
                        criticAssisted,
                        false,
                        escTimings,
                        escReasoning);
                }
                else if (string.IsNullOrWhiteSpace(currentText) && !string.IsNullOrWhiteSpace(escText))
                {
                    if (!criticAssisted)
                    {
                        criticAssisted = true;
                        Interlocked.Increment(ref _criticAssistedRequests);
                    }
                    return new BounceCompletionResult(
                        escText,
                        escFinish,
                        criticModel,
                        totalPromptTokens,
                        totalCompletionTokens,
                        repairsUsed,
                        criticAssisted,
                        false,
                        escTimings,
                        escReasoning);
                }
            }
            catch (OperationCanceledException) when (ct.IsCancellationRequested)
            {
                throw;
            }
            catch
            {
                Interlocked.Increment(ref _criticFallbacks);
            }
        }

        return new BounceCompletionResult(
            currentText,
            currentFinish,
            primaryModel,
            totalPromptTokens,
            totalCompletionTokens,
            repairsUsed,
            criticAssisted,
            false,
            latestTimings,
            currentReasoning);
    }

    private static ChatMessage[] BuildEscalationMessages(ChatMessage[] original, string? verifierError)
    {
        string errExcerpt = string.IsNullOrWhiteSpace(verifierError)
            ? "The initial draft failed local compiler/runtime verification."
            : (verifierError.Length > 1000 ? verifierError[..1000] : verifierError);
        string escalationNote =
            $"\n\n[Escalation Notice — Primary draft failed local verification with error: {errExcerpt}]\n" +
            "Solve the original request cleanly from scratch, avoid this verification error, and return the complete response in the exact required format.";

        var list = new List<ChatMessage>(original.Length + 1);
        int lastUserIdx = -1;
        for (int i = original.Length - 1; i >= 0; i--)
        {
            if (string.Equals(original[i].Role, "user", StringComparison.OrdinalIgnoreCase))
            {
                lastUserIdx = i;
                break;
            }
        }

        for (int i = 0; i < original.Length; i++)
        {
            if (i == lastUserIdx)
            {
                list.Add(new ChatMessage { Role = original[i].Role, Content = (original[i].Content ?? string.Empty) + escalationNote });
            }
            else
            {
                list.Add(original[i]);
            }
        }

        if (lastUserIdx < 0)
        {
            list.Add(new ChatMessage { Role = "user", Content = escalationNote.TrimStart() });
        }

        return list.ToArray();
    }

    private static void AppendGenericRepairHint(
        StringBuilder repairPrompt,
        BounceTaskKind kind,
        string? errorMessage,
        string currentText,
        string? currentReasoning)
    {
        string err = errorMessage ?? string.Empty;

        if (kind == BounceTaskKind.CSharp)
        {
            if (err.Contains("CS8329", StringComparison.Ordinal) ||
                err.Contains("CS1615", StringComparison.Ordinal) ||
                (err.Contains("CS1503", StringComparison.Ordinal) && err.Contains("ReadOnlySpan", StringComparison.Ordinal)))
            {
                repairPrompt.AppendLine("[COMPILER HINT] ReadOnlySpan<T> elements are readonly: Avx.LoadVector256(float*) takes a raw pointer (no ref) inside fixed (float* p = span), whereas Vector256.LoadUnsafe(ref MemoryMarshal.GetReference(span), (nuint)i) takes ref T (not a pointer), or use Vector256.Create(span.Slice(i, 8)); keep ReadOnlySpan<T> (not Span<T>) when casting from ReadOnlySpan.");
            }
            else if (err.Contains("CS0117", StringComparison.Ordinal) && err.Contains("Half", StringComparison.Ordinal))
            {
                repairPrompt.AppendLine("[COMPILER HINT] System.Half uses standard casts ((float)h, (Half)f), BitConverter.UInt16BitsToHalf(ushort), or *(Half*)ptr — Half has no Read/ToSingle method.");
            }
            else if (err.Contains("TYPE_LOAD_ERROR", StringComparison.Ordinal))
            {
                repairPrompt.AppendLine("[COMPILER HINT] The CLR forbids [StructLayout(LayoutKind.Explicit)] on generic types or structs nested inside generic classes; pad cache lines with explicit long fields or move non-generic structs outside the generic class.");
            }
        }
        else if (kind == BounceTaskKind.ToolCall)
        {
            if (currentText.Contains("<function=", StringComparison.OrdinalIgnoreCase) ||
                (currentReasoning?.Contains("<function=", StringComparison.OrdinalIgnoreCase) ?? false))
            {
                repairPrompt.AppendLine("[PROTOCOL HINT] Do NOT use XML <function=...> or <parameter=...> tags; emit strictly valid JSON inside <tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call>.");
            }
            else if (currentText.Contains("<tool_call", StringComparison.OrdinalIgnoreCase) &&
                     currentText.Contains("name=", StringComparison.OrdinalIgnoreCase))
            {
                repairPrompt.AppendLine("[PROTOCOL HINT] Do NOT use XML attributes inside <tool_call ...>; emit strictly valid JSON inside <tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call> rather than XML attributes.");
            }
        }
        else if (kind == BounceTaskKind.Hlsl)
        {
            if (currentText.Contains("Shader \"", StringComparison.Ordinal) ||
                err.Contains("Shader", StringComparison.OrdinalIgnoreCase))
            {
                repairPrompt.AppendLine("[COMPILER HINT] Write raw Direct3D 12 compute HLSL (cbuffer, StructuredBuffer/RWStructuredBuffer, [numthreads(...)], void CSMain(...)), NOT Unity ShaderLab (Shader \"...\" { Properties { ... } }).");
            }
        }
    }

    private static bool ShouldConsultCritic(BounceTaskKind kind, string userPrompt)
    {
        return kind switch
        {
            BounceTaskKind.CSharp => true,
            BounceTaskKind.Hlsl => true,
            BounceTaskKind.HtmlJs => true,
            BounceTaskKind.Python => userPrompt.Length >= 100,
            BounceTaskKind.FinalAnswer => userPrompt.Length >= 120,
            _ => false
        };
    }

    private async Task<string?> TryFetchCriticBriefAsync(BounceTaskKind kind, string userPrompt, CancellationToken ct)
    {
        try
        {
            string criticModel = await ResolveModelIdAsync(_criticEndpoint!, isCritic: true, null, ct).ConfigureAwait(false);
            string sysPrompt = kind == BounceTaskKind.FinalAnswer
                ? "You are a concise quantitative reviewer. Give at most 4 short bullet points outlining the exact equation/method and pitfalls to avoid. No LaTeX bloat, max 120 tokens."
                : "You are a principal systems architect. List at most 5 terse bullet points of critical compiler rules, API signatures, and edge cases to satisfy for this task. Do NOT write full code. Max 150 tokens.";

            var msgs = new ChatMessage[]
            {
                new() { Role = "system", Content = sysPrompt },
                new() { Role = "user", Content = userPrompt.Length > 2500 ? userPrompt[..2500] : userPrompt }
            };

            var resp = await CallEndpointAsync(_criticEndpoint!, criticModel, msgs, 0.0, 180, disableThinking: true, reasoningEffort: null, chatTemplateKwargs: null, timeout: _criticTimeout, ct).ConfigureAwait(false);
            string clean = StripThinkTags(resp.Content);
            return string.IsNullOrWhiteSpace(clean) ? null : clean;
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            throw;
        }
        catch
        {
            Interlocked.Increment(ref _criticFallbacks);
            return null;
        }
    }

    private async Task<string?> TryFetchCriticRepairHintAsync(
        BounceTaskKind kind,
        string userPrompt,
        string failingResponse,
        string errorMessage,
        CancellationToken ct)
    {
        try
        {
            string criticModel = await ResolveModelIdAsync(_criticEndpoint!, isCritic: true, null, ct).ConfigureAwait(false);
            string promptExcerpt = userPrompt.Length > 1200 ? userPrompt[..1200] + "\n...[truncated]" : userPrompt;
            string codeExcerpt = failingResponse.Length > 4000 ? failingResponse[..4000] + "\n...[truncated]" : failingResponse;
            string errExcerpt = errorMessage.Length > 1000 ? errorMessage[..1000] : errorMessage;

            var userMsg = new StringBuilder();
            userMsg.AppendLine($"Task kind: {kind}");
            if (!string.IsNullOrWhiteSpace(promptExcerpt))
            {
                userMsg.AppendLine("Prompt:");
                userMsg.AppendLine(promptExcerpt);
            }
            userMsg.AppendLine("Failing response:");
            userMsg.AppendLine(codeExcerpt);
            userMsg.AppendLine("Verifier error:");
            userMsg.AppendLine(errExcerpt);

            var msgs = new ChatMessage[]
            {
                new() { Role = "system", Content = "You are a concise compiler/runtime code reviewer. In 2-4 crisp bullet points, pinpoint the exact bug in the failing code and the minimal fix needed to pass verification. No filler." },
                new() { Role = "user", Content = userMsg.ToString() }
            };
            var resp = await CallEndpointAsync(_criticEndpoint!, criticModel, msgs, 0.0, 220, disableThinking: true, reasoningEffort: null, chatTemplateKwargs: null, timeout: _criticTimeout, ct).ConfigureAwait(false);
            string clean = StripThinkTags(resp.Content);
            return string.IsNullOrWhiteSpace(clean) ? null : clean;
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            throw;
        }
        catch
        {
            Interlocked.Increment(ref _criticFallbacks);
            return null;
        }
    }

    private static ChatMessage[] BuildPrimaryMessages(ChatMessage[] original, string? peerBrief)
    {
        if (string.IsNullOrWhiteSpace(peerBrief))
            return original;

        var list = new List<ChatMessage>(original.Length + 1);
        string note = $"\n\n[Peer Architect Guardrails — apply concisely]:\n{peerBrief}";
        bool mergedIntoSystem = false;
        foreach (var m in original)
        {
            if (!mergedIntoSystem && string.Equals(m.Role, "system", StringComparison.OrdinalIgnoreCase))
            {
                list.Add(new ChatMessage { Role = m.Role, Content = m.Content + note });
                mergedIntoSystem = true;
            }
            else
            {
                list.Add(m);
            }
        }
        if (!mergedIntoSystem)
        {
            list.Insert(0, new ChatMessage
            {
                Role = "system",
                Content = "Follow these concise engineering guardrails carefully:" + note
            });
        }
        return list.ToArray();
    }

    private static string StripThinkTags(string text)
    {
        if (string.IsNullOrWhiteSpace(text)) return "";
        return ThinkTagRegex().Replace(text, "").Trim();
    }

    private async Task<string> ResolveModelIdAsync(string endpoint, bool isCritic, string? fallback, CancellationToken ct)
    {
        string? cached = isCritic
            ? Volatile.Read(ref _cachedCriticModel)
            : Volatile.Read(ref _cachedPrimaryModel);
        if (!string.IsNullOrWhiteSpace(cached))
            return cached;

        try
        {
            using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            cts.CancelAfter(TimeSpan.FromSeconds(5));
            string json = await _http.GetStringAsync($"{endpoint}/v1/models", cts.Token).ConfigureAwait(false);
            var models = JsonSerializer.Deserialize(json, ServeJsonContext.Default.ModelListResponse);
            if (models?.Data is { Count: > 0 })
            {
                string? id = models.Data[0].Id;
                if (!string.IsNullOrWhiteSpace(id))
                {
                    if (isCritic) Volatile.Write(ref _cachedCriticModel, id);
                    else Volatile.Write(ref _cachedPrimaryModel, id);
                    return id;
                }
            }
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception ex)
        {
            GlacierDiagnostics.LogDebug($"[PeerBounceService] Model resolution fallback for '{endpoint}': {ex.Message}");
        }

        return string.IsNullOrWhiteSpace(fallback) ? "glacier-primary" : fallback;
    }

    private sealed record EndpointCallResult(
        string Content,
        string? ReasoningContent,
        string FinishReason,
        int PromptTokens,
        int CompletionTokens,
        UpstreamTimings? Timings);

    private async Task<EndpointCallResult> CallEndpointAsync(
        string endpoint,
        string modelId,
        ChatMessage[] messages,
        double temperature,
        int maxTokens,
        bool disableThinking,
        string? reasoningEffort,
        ChatTemplateKwargs? chatTemplateKwargs,
        TimeSpan? timeout,
        CancellationToken ct)
    {
        var payload = new BounceChatPayload
        {
            Model = modelId,
            Messages = messages,
            Temperature = temperature,
            MaxTokens = maxTokens > 0 ? maxTokens : 1024,
            Stream = false,
            ReasoningEffort = disableThinking || string.IsNullOrWhiteSpace(reasoningEffort) ? null : reasoningEffort,
            ChatTemplateKwargs = disableThinking ? new ChatTemplateKwargs { EnableThinking = false } : chatTemplateKwargs
        };

        string reqJson = JsonSerializer.Serialize(payload, ServeJsonContext.Default.BounceChatPayload);
        using var req = new HttpRequestMessage(HttpMethod.Post, $"{endpoint}/v1/chat/completions")
        {
            Content = new StringContent(reqJson, Encoding.UTF8, "application/json")
        };

        using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        if (timeout.HasValue) cts.CancelAfter(timeout.Value);

        using var resp = await _http.SendAsync(req, cts.Token).ConfigureAwait(false);
        string body = await resp.Content.ReadAsStringAsync(cts.Token).ConfigureAwait(false);
        resp.EnsureSuccessStatusCode();

        var completion = JsonSerializer.Deserialize(body, ServeJsonContext.Default.ChatCompletionResponse);
        string content = "";
        string? reasoningContent = null;
        string finish = "stop";
        int pTok = 0, cTok = 0;

        if (completion?.Choices is { Count: > 0 })
        {
            var ch = completion.Choices[0];
            content = ch.Message?.Content ?? "";
            reasoningContent = string.IsNullOrEmpty(ch.Message?.ReasoningContent) ? null : ch.Message!.ReasoningContent;
            finish = string.IsNullOrEmpty(ch.FinishReason) ? "stop" : ch.FinishReason;
        }
        if (completion?.Usage != null)
        {
            pTok = completion.Usage.PromptTokens;
            cTok = completion.Usage.CompletionTokens;
        }

        return new EndpointCallResult(content, reasoningContent, finish, pTok, cTok, completion?.Timings);
    }
}
