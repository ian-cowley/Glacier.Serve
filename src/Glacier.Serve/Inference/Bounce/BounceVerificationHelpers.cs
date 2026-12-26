namespace Glacier.Serve.Inference.Bounce;

using System;
using System.Collections.Generic;
using System.Text;
using System.Text.RegularExpressions;

/// <summary>
/// Pure-C# Native-AOT-compatible verification helpers for C# hygiene, HTML structure, CSS syntax,
/// inline JS event handler extraction, static DOM ID cross-referencing, and sandboxed Python runtime testing.
/// </summary>
internal static partial class BounceVerificationHelpers
{
    [GeneratedRegex(@"<!--.*?-->", RegexOptions.Singleline)]
    private static partial Regex HtmlCommentRegex();

    [GeneratedRegex(@"<script\b[^>]*>.*?</script\s*>", RegexOptions.Singleline | RegexOptions.IgnoreCase)]
    private static partial Regex HtmlScriptBlockFullRegex();

    [GeneratedRegex(@"<style\b[^>]*>(.*?)</style\s*>", RegexOptions.Singleline | RegexOptions.IgnoreCase)]
    private static partial Regex HtmlStyleBlockRegex();

    [GeneratedRegex(@"<(/?)(head|body|style|script)\b[^>]*>", RegexOptions.IgnoreCase)]
    private static partial Regex StructuralTagRegex();

    [GeneratedRegex(@"\b(on(?:click|input|change|submit|keydown|keyup|keypress|mousedown|mouseup|mousemove|focus|blur|load|resize|pointerdown|pointerup|wheel|touchstart|touchend))\s*=\s*(?:""([^""]*)""|'([^']*)')", RegexOptions.IgnoreCase)]
    private static partial Regex InlineEventHandlerRegex();

    [GeneratedRegex(@"\bid\s*=\s*(?:""([A-Za-z_][A-Za-z0-9_:\.-]*)""|'([A-Za-z_][A-Za-z0-9_:\.-]*)')", RegexOptions.IgnoreCase)]
    private static partial Regex HtmlIdAttrRegex();

    [GeneratedRegex(@"\bdocument\.getElementById\s*\(\s*(?:""([A-Za-z_][A-Za-z0-9_:\.-]*)""|'([A-Za-z_][A-Za-z0-9_:\.-]*)')\s*\)")]
    private static partial Regex JsGetElementByIdRegex();

    [GeneratedRegex(@"\bdocument\.querySelector\s*\(\s*(?:""#([A-Za-z_][A-Za-z0-9_:\.-]*)""|'#([A-Za-z_][A-Za-z0-9_:\.-]*)')\s*\)")]
    private static partial Regex JsQuerySelectorIdRegex();

    [GeneratedRegex(@"\.id\s*=\s*(?:""([A-Za-z_][A-Za-z0-9_:\.-]*)""|'([A-Za-z_][A-Za-z0-9_:\.-]*)')")]
    private static partial Regex JsLiteralIdAssignRegex();

    [GeneratedRegex(@"\.setAttribute\s*\(\s*(?:""id""|'id')\s*,\s*(?:""([A-Za-z_][A-Za-z0-9_:\.-]*)""|'([A-Za-z_][A-Za-z0-9_:\.-]*)')\s*\)")]
    private static partial Regex JsLiteralSetAttributeIdRegex();

    [GeneratedRegex(@"(?:\.id\s*=\s*(?![""'])|\.setAttribute\s*\(\s*(?:""id""|'id')\s*,\s*(?![""'])|\bid\s*=\s*[""']?[^""'>]*\$\{|\b(?:innerHTML|outerHTML|insertAdjacentHTML)\b)")]
    private static partial Regex JsDynamicDomCreationRegex();

    [GeneratedRegex(@"//[^\r\n]*|/\*.*?\*/", RegexOptions.Singleline)]
    private static partial Regex JsCommentsRegex();

    [GeneratedRegex(@"^---\s+\S+", RegexOptions.Multiline)]
    private static partial Regex UnifiedDiffOldHeaderRegex();

    [GeneratedRegex(@"^\+\+\+\s+\S+", RegexOptions.Multiline)]
    private static partial Regex UnifiedDiffNewHeaderRegex();

    [GeneratedRegex(@"^@@\s+-\d+(?:,\d+)?\s+\+\d+(?:,\d+)?\s+@@", RegexOptions.Multiline)]
    private static partial Regex UnifiedDiffHunkHeaderRegex();

    [GeneratedRegex(@"^(?:pattern|regex|rx|pat|def\s+\w+)\s*(?:=|\()", RegexOptions.IgnoreCase)]
    private static partial Regex RegexCodeWrapperAssignRegex();

    [GeneratedRegex(@"(?:""(?:\\.|[^""\\])*""|@""(?:""""|[^""])*"")")]
    private static partial Regex CSharpStringLiteralRegex();

    [GeneratedRegex(@"\b([A-Za-z0-9_]*(?:ApiKey|Api_Key|Secret|SecretKey|Password|Passwd|AccessToken|AuthToken|BearerToken|PrivateKey|ConnectionString|ConnStr)[A-Za-z0-9_]*)\s*=\s*""([^""]{6,})""", RegexOptions.IgnoreCase)]
    private static partial Regex CSharpHardcodedSecretAssignRegex();

    [GeneratedRegex(@"(?:sk-[A-Za-z0-9]{16,}|sk_live_[A-Za-z0-9]{12,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z\-_]{30,}|xox[baprs]-[0-9A-Za-z\-]{10,}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)")]
    private static partial Regex KnownSecretTokenRegex();

    internal static BounceVerificationResult ValidateCSharpHygiene(string promptText, string code)
    {
        if (string.IsNullOrWhiteSpace(code))
            return new BounceVerificationResult(false, "C# code block is empty.");

        if (code.Contains("```", StringComparison.Ordinal))
            return new BounceVerificationResult(false, "C# code block contains stray markdown backtick fences (` ``` `). Return clean C# source only.");

        bool hasBody = (code.Contains('{', StringComparison.Ordinal) && code.Contains('}', StringComparison.Ordinal)) ||
                       code.Contains("=>", StringComparison.Ordinal);
        if (!hasBody)
            return new BounceVerificationResult(false, "C# code block does not contain a compilable type or method body.");

        if (PromptDemandsNoHardcodedSecrets(promptText))
        {
            foreach (Match sm in CSharpStringLiteralRegex().Matches(code))
            {
                if (KnownSecretTokenRegex().IsMatch(sm.Value))
                {
                    return new BounceVerificationResult(false, "C# security hygiene check failed: detected hardcoded secret/credential literal in source code. Load credentials strictly from environment variables or a secure vault.");
                }
            }

            foreach (Match am in CSharpHardcodedSecretAssignRegex().Matches(code))
            {
                string varName = am.Groups[1].Value;
                string val = am.Groups[2].Value;
                if (IsCredentialMetadataVarName(varName) || LooksLikeEnvVarName(val))
                    continue;
                return new BounceVerificationResult(
                    false,
                    $"C# security hygiene check failed: variable '{varName}' is assigned a hardcoded string literal instead of reading from an environment variable or secure configuration.");
            }
        }

        return new BounceVerificationResult(true, null);
    }

    internal static BounceVerificationResult ValidateUnifiedDiff(string diff)
    {
        if (string.IsNullOrWhiteSpace(diff))
            return new BounceVerificationResult(false, "Unified diff block is empty.");

        if (diff.Contains("```", StringComparison.Ordinal))
            return new BounceVerificationResult(false, "Unified diff block contains stray markdown backtick fences (` ``` `).");

        string normalized = diff.Replace("\r\n", "\n", StringComparison.Ordinal);
        if (!UnifiedDiffOldHeaderRegex().IsMatch(normalized) || !UnifiedDiffNewHeaderRegex().IsMatch(normalized))
            return new BounceVerificationResult(false, "Unified diff must include '--- <old_file>' and '+++ <new_file>' headers.");

        if (!UnifiedDiffHunkHeaderRegex().IsMatch(normalized))
            return new BounceVerificationResult(false, "Unified diff must include at least one numeric hunk header like `@@ -1,5 +1,5 @@`.");

        return new BounceVerificationResult(true, null);
    }

    internal static BounceVerificationResult ValidateRegexBlock(string pattern)
    {
        if (string.IsNullOrWhiteSpace(pattern))
            return new BounceVerificationResult(false, "Regex code block is empty.");

        if (pattern.Contains("```", StringComparison.Ordinal))
            return new BounceVerificationResult(false, "Regex code block contains stray markdown backtick fences (` ``` `).");

        string trimmed = pattern.Trim();
        string[] lines = trimmed.Replace("\r\n", "\n", StringComparison.Ordinal).Split('\n');
        int nonEmptyLines = 0;
        foreach (string ln in lines)
        {
            if (!string.IsNullOrWhiteSpace(ln))
                nonEmptyLines++;
        }
        if (nonEmptyLines != 1)
            return new BounceVerificationResult(false, "The ```regex block must contain a single-line regular expression with no multi-line prose or extra lines.");

        if (trimmed.StartsWith("import ", StringComparison.Ordinal) ||
            trimmed.StartsWith("from ", StringComparison.Ordinal) ||
            trimmed.Contains("re.compile(", StringComparison.Ordinal) ||
            trimmed.Contains("re.fullmatch(", StringComparison.Ordinal) ||
            trimmed.Contains("re.match(", StringComparison.Ordinal) ||
            trimmed.Contains("re.search(", StringComparison.Ordinal) ||
            RegexCodeWrapperAssignRegex().IsMatch(trimmed))
        {
            return new BounceVerificationResult(false, "The ```regex block must contain ONLY the raw regular expression, not Python `import re` or code wrappers.");
        }

        return new BounceVerificationResult(true, null);
    }

    private static readonly string[] CredentialMetadataSuffixes =
    [
        "HeaderName", "HeaderKey", "Header",
        "EnvVarName", "EnvVar", "EnvKey", "Env",
        "ConfigKey", "SettingKey", "OptionKey",
        "Section", "Path", "Prefix", "Scheme",
        "Field", "Param", "Prompt", "Label",
        "Message", "Error", "Name"
    ];

    private static bool IsCredentialMetadataVarName(string varName)
    {
        foreach (string suffix in CredentialMetadataSuffixes)
        {
            if (varName.Length > suffix.Length && varName.EndsWith(suffix, StringComparison.OrdinalIgnoreCase))
                return true;
        }
        return false;
    }

    private static bool PromptDemandsNoHardcodedSecrets(string promptText)
    {
        if (string.IsNullOrWhiteSpace(promptText))
            return false;
        string lower = promptText.ToLowerInvariant();
        bool mentionsPolicy = lower.Contains("hardcode", StringComparison.Ordinal) ||
                              lower.Contains("zero secret", StringComparison.Ordinal) ||
                              lower.Contains("zero-secret", StringComparison.Ordinal) ||
                              lower.Contains("no secret", StringComparison.Ordinal) ||
                              lower.Contains("never embed", StringComparison.Ordinal) ||
                              lower.Contains("forbid", StringComparison.Ordinal);
        bool mentionsCredential = lower.Contains("secret", StringComparison.Ordinal) ||
                                  lower.Contains("api key", StringComparison.Ordinal) ||
                                  lower.Contains("apikey", StringComparison.Ordinal) ||
                                  lower.Contains("credential", StringComparison.Ordinal) ||
                                  lower.Contains("password", StringComparison.Ordinal) ||
                                  lower.Contains("token", StringComparison.Ordinal) ||
                                  lower.Contains("connection string", StringComparison.Ordinal);
        return mentionsPolicy && mentionsCredential;
    }

    private static bool LooksLikeEnvVarName(string value)
    {
        if (value.Length == 0 || value.Length > 64)
            return false;
        foreach (char c in value)
        {
            if (!(c is (>= 'A' and <= 'Z') or (>= '0' and <= '9') or '_'))
                return false;
        }
        return value.Contains('_', StringComparison.Ordinal);
    }

    internal static BounceVerificationResult ValidateHtmlStructure(string html)
    {
        if (!html.Contains("<!DOCTYPE html", StringComparison.OrdinalIgnoreCase) &&
            !html.Contains("<html", StringComparison.OrdinalIgnoreCase))
        {
            return new BounceVerificationResult(false, "HTML document is missing <!DOCTYPE html> or <html> root tag.");
        }

        if (!html.Contains("</html>", StringComparison.OrdinalIgnoreCase))
        {
            return new BounceVerificationResult(false, "HTML output appears truncated (missing closing </html> tag). Make the implementation more concise so it finishes completely.");
        }

        // Strip comments first, then verify every opened <style> and <script> tag is closed before removing their contents
        string noComments = HtmlCommentRegex().Replace(html, string.Empty);

        // Remove properly closed <script>...</script> and <style>...</style> bodies so JS/CSS strings don't confuse tag balance
        string strippedScripts = HtmlScriptBlockFullRegex().Replace(noComments, "<script></script>");
        string strippedBoth = HtmlStyleBlockRegex().Replace(strippedScripts, "<style></style>");

        int headOpen = 0, headClose = 0;
        int bodyOpen = 0, bodyClose = 0;
        int styleOpen = 0, styleClose = 0;
        int scriptOpen = 0, scriptClose = 0;

        foreach (Match m in StructuralTagRegex().Matches(strippedBoth))
        {
            bool isClose = m.Groups[1].Value == "/";
            string tag = m.Groups[2].Value.ToLowerInvariant();
            switch (tag)
            {
                case "head": if (isClose) headClose++; else headOpen++; break;
                case "body": if (isClose) bodyClose++; else bodyOpen++; break;
                case "style": if (isClose) styleClose++; else styleOpen++; break;
                case "script": if (isClose) scriptClose++; else scriptOpen++; break;
            }
        }

        if (styleOpen != styleClose)
            return new BounceVerificationResult(false, $"HTML structure error: unbalanced <style> tags (opened {styleOpen}, closed {styleClose}).");
        if (scriptOpen != scriptClose)
            return new BounceVerificationResult(false, $"HTML structure error: unbalanced <script> tags (opened {scriptOpen}, closed {scriptClose}).");
        if (headOpen != headClose)
            return new BounceVerificationResult(false, $"HTML structure error: unbalanced <head> tags (opened {headOpen}, closed {headClose}).");
        if (bodyOpen != bodyClose)
            return new BounceVerificationResult(false, $"HTML structure error: unbalanced <body> tags (opened {bodyOpen}, closed {bodyClose}).");

        return new BounceVerificationResult(true, null);
    }

    internal static BounceVerificationResult ValidateCssBlocks(string html)
    {
        string noComments = HtmlCommentRegex().Replace(html, string.Empty);
        int blockIdx = 0;
        foreach (Match m in HtmlStyleBlockRegex().Matches(noComments))
        {
            blockIdx++;
            string css = m.Groups[1].Value;
            var res = ValidateSingleCssBlock(css, blockIdx);
            if (!res.Success)
                return res;
        }
        return new BounceVerificationResult(true, null);
    }

    internal static BounceVerificationResult ValidateSingleCssBlock(string css, int blockIndex = 1)
    {
        if (string.IsNullOrWhiteSpace(css))
            return new BounceVerificationResult(true, null);

        var braceLines = new Stack<int>();
        var parenLines = new Stack<int>();
        var bracketLines = new Stack<int>();
        bool inComment = false;
        int commentStartLine = 0;
        char quote = '\0';
        int quoteStartLine = 0;
        int line = 1;

        var currentStmt = new StringBuilder();
        bool inAtRulePrelude = false;

        for (int i = 0; i < css.Length; i++)
        {
            char c = css[i];
            if (c == '\n') line++;

            if (inComment)
            {
                if (c == '*' && i + 1 < css.Length && css[i + 1] == '/')
                {
                    inComment = false;
                    i++;
                }
                continue;
            }

            if (quote != '\0')
            {
                if (c == '\\' && i + 1 < css.Length)
                {
                    if (css[i + 1] == '\n') line++;
                    i++;
                    continue;
                }
                if (c == '\n' || c == '\r')
                {
                    return new BounceVerificationResult(false, $"CSS syntax error in <style> block #{blockIndex} at line {quoteStartLine}: unterminated string literal.");
                }
                if (c == quote)
                {
                    quote = '\0';
                }
                currentStmt.Append(c);
                continue;
            }

            if (c == '/' && i + 1 < css.Length && css[i + 1] == '*')
            {
                inComment = true;
                commentStartLine = line;
                i++;
                continue;
            }

            if (c == '"' || c == '\'')
            {
                quote = c;
                quoteStartLine = line;
                currentStmt.Append(c);
                continue;
            }

            if (c == '(')
            {
                parenLines.Push(line);
                currentStmt.Append(c);
                continue;
            }
            if (c == ')')
            {
                if (parenLines.Count == 0)
                    return new BounceVerificationResult(false, $"CSS syntax error in <style> block #{blockIndex} at line {line}: unmatched ')'.");
                parenLines.Pop();
                currentStmt.Append(c);
                continue;
            }
            if (c == '[')
            {
                bracketLines.Push(line);
                currentStmt.Append(c);
                continue;
            }
            if (c == ']')
            {
                if (bracketLines.Count == 0)
                    return new BounceVerificationResult(false, $"CSS syntax error in <style> block #{blockIndex} at line {line}: unmatched ']'.");
                bracketLines.Pop();
                currentStmt.Append(c);
                continue;
            }

            if (c == '{')
            {
                if (parenLines.Count > 0)
                    return new BounceVerificationResult(false, $"CSS syntax error in <style> block #{blockIndex} at line {parenLines.Peek()}: unclosed '(' before '{{'.");
                if (bracketLines.Count > 0)
                    return new BounceVerificationResult(false, $"CSS syntax error in <style> block #{blockIndex} at line {bracketLines.Peek()}: unclosed '[' before '{{'.");
                braceLines.Push(line);
                currentStmt.Clear();
                inAtRulePrelude = false;
                continue;
            }

            if (c == '}')
            {
                if (braceLines.Count == 0)
                    return new BounceVerificationResult(false, $"CSS syntax error in <style> block #{blockIndex} at line {line}: unexpected closing '}}'.");
                var declCheck = ValidateCssDeclaration(currentStmt.ToString(), blockIndex, line);
                if (!declCheck.Success)
                    return declCheck;
                braceLines.Pop();
                currentStmt.Clear();
                inAtRulePrelude = false;
                continue;
            }

            if (c == ';' && parenLines.Count == 0 && bracketLines.Count == 0)
            {
                if (braceLines.Count > 0 && !inAtRulePrelude)
                {
                    var declCheck = ValidateCssDeclaration(currentStmt.ToString(), blockIndex, line);
                    if (!declCheck.Success)
                        return declCheck;
                }
                currentStmt.Clear();
                inAtRulePrelude = false;
                continue;
            }

            if (c == '@' && currentStmt.Length == 0)
            {
                inAtRulePrelude = true;
            }

            currentStmt.Append(c);
        }

        if (inComment)
            return new BounceVerificationResult(false, $"CSS syntax error in <style> block #{blockIndex} at line {commentStartLine}: unterminated /* comment.");
        if (quote != '\0')
            return new BounceVerificationResult(false, $"CSS syntax error in <style> block #{blockIndex} at line {quoteStartLine}: unterminated string literal.");
        if (parenLines.Count > 0)
            return new BounceVerificationResult(false, $"CSS syntax error in <style> block #{blockIndex} at line {parenLines.Peek()}: unclosed '('.");
        if (bracketLines.Count > 0)
            return new BounceVerificationResult(false, $"CSS syntax error in <style> block #{blockIndex} at line {bracketLines.Peek()}: unclosed '['.");
        if (braceLines.Count > 0)
            return new BounceVerificationResult(false, $"CSS syntax error in <style> block #{blockIndex} at line {braceLines.Peek()}: unclosed '{{'.");

        return new BounceVerificationResult(true, null);
    }

    private static BounceVerificationResult ValidateCssDeclaration(string rawStmt, int blockIndex, int line)
    {
        string stmt = rawStmt.Trim();
        if (stmt.Length == 0 || stmt.StartsWith('@'))
            return new BounceVerificationResult(true, null);

        int colonIdx = stmt.IndexOf(':');
        if (colonIdx <= 0)
        {
            return new BounceVerificationResult(false, $"CSS syntax error in <style> block #{blockIndex} near line {line}: malformed declaration '{Truncate(stmt, 60)}' (missing 'property: value').");
        }

        string prop = stmt[..colonIdx].Trim();
        string val = stmt[(colonIdx + 1)..].Trim();
        if (prop.Length == 0 || prop.Contains(' ', StringComparison.Ordinal) || prop.Contains('\t', StringComparison.Ordinal))
        {
            return new BounceVerificationResult(false, $"CSS syntax error in <style> block #{blockIndex} near line {line}: invalid property name '{Truncate(prop, 40)}'.");
        }
        if (val.Length == 0)
        {
            return new BounceVerificationResult(false, $"CSS syntax error in <style> block #{blockIndex} near line {line}: property '{prop}' is missing a value.");
        }

        return new BounceVerificationResult(true, null);
    }

    internal static string ExtractInlineEventHandlersAsJs(string html)
    {
        string markup = StripNonMarkup(html);
        var sb = new StringBuilder();
        int idx = 0;
        foreach (Match m in InlineEventHandlerRegex().Matches(markup))
        {
            string rawCode = m.Groups[2].Success ? m.Groups[2].Value : m.Groups[3].Value;
            if (string.IsNullOrWhiteSpace(rawCode))
                continue;
            string unescaped = UnescapeHtmlEntities(rawCode);
            sb.Append("function __glacier_inline_handler_").Append(idx++).AppendLine("(event) {");
            sb.AppendLine(unescaped);
            sb.AppendLine("}");
        }
        return sb.ToString();
    }

    internal static BounceVerificationResult ValidateDomIdReferences(string html, string combinedJs)
    {
        if (string.IsNullOrWhiteSpace(combinedJs))
            return new BounceVerificationResult(true, null);

        string markup = StripNonMarkup(html);
        var definedIds = new HashSet<string>(StringComparer.Ordinal);
        foreach (Match m in HtmlIdAttrRegex().Matches(markup))
        {
            string id = m.Groups[1].Success ? m.Groups[1].Value : m.Groups[2].Value;
            if (!string.IsNullOrEmpty(id))
                definedIds.Add(id);
        }

        string jsNoComments = JsCommentsRegex().Replace(combinedJs, " ");

        // Also capture IDs assigned literally in JS (e.g. el.id = 'foo', setAttribute('id', 'foo'), or id="foo" inside HTML strings)
        foreach (Match m in JsLiteralIdAssignRegex().Matches(jsNoComments))
        {
            string id = m.Groups[1].Success ? m.Groups[1].Value : m.Groups[2].Value;
            if (!string.IsNullOrEmpty(id)) definedIds.Add(id);
        }
        foreach (Match m in JsLiteralSetAttributeIdRegex().Matches(jsNoComments))
        {
            string id = m.Groups[1].Success ? m.Groups[1].Value : m.Groups[2].Value;
            if (!string.IsNullOrEmpty(id)) definedIds.Add(id);
        }
        foreach (Match m in HtmlIdAttrRegex().Matches(jsNoComments))
        {
            string id = m.Groups[1].Success ? m.Groups[1].Value : m.Groups[2].Value;
            if (!string.IsNullOrEmpty(id)) definedIds.Add(id);
        }

        // If JS dynamically generates DOM elements/IDs via innerHTML / template strings / variable .id assignment,
        // skip strict static missing-ID rejection to guarantee zero false positives.
        if (JsDynamicDomCreationRegex().IsMatch(jsNoComments))
            return new BounceVerificationResult(true, null);

        var missingIds = new List<string>();
        var seenMissing = new HashSet<string>(StringComparer.Ordinal);

        void CheckMatches(MatchCollection matches)
        {
            foreach (Match m in matches)
            {
                string id = m.Groups[1].Success ? m.Groups[1].Value : m.Groups[2].Value;
                if (!string.IsNullOrEmpty(id) && !definedIds.Contains(id) && seenMissing.Add(id))
                {
                    missingIds.Add(id);
                }
            }
        }

        CheckMatches(JsGetElementByIdRegex().Matches(jsNoComments));
        CheckMatches(JsQuerySelectorIdRegex().Matches(jsNoComments));

        if (missingIds.Count > 0)
        {
            string missingList = string.Join(", ", missingIds.ConvertAll(id => $"#{id}"));
            string definedSummary = definedIds.Count == 0
                ? "(none)"
                : string.Join(", ", TakeFirst(definedIds, 12));
            return new BounceVerificationResult(
                false,
                $"HTML/JS DOM ID mismatch: JavaScript queries missing element ID(s) [{missingList}] not defined in HTML (defined IDs: {definedSummary}).");
        }

        return new BounceVerificationResult(true, null);
    }

    private static string StripNonMarkup(string html)
    {
        string s = HtmlCommentRegex().Replace(html, string.Empty);
        s = HtmlScriptBlockFullRegex().Replace(s, string.Empty);
        s = HtmlStyleBlockRegex().Replace(s, string.Empty);
        return s;
    }

    private static string UnescapeHtmlEntities(string s)
    {
        return s.Replace("&quot;", "\"", StringComparison.Ordinal)
                .Replace("&#34;", "\"", StringComparison.Ordinal)
                .Replace("&apos;", "'", StringComparison.Ordinal)
                .Replace("&#39;", "'", StringComparison.Ordinal)
                .Replace("&lt;", "<", StringComparison.Ordinal)
                .Replace("&gt;", ">", StringComparison.Ordinal)
                .Replace("&amp;", "&", StringComparison.Ordinal);
    }

    private static List<string> TakeFirst(IEnumerable<string> items, int max)
    {
        var list = new List<string>(max);
        foreach (string item in items)
        {
            if (list.Count >= max) break;
            list.Add(item);
        }
        return list;
    }

    private static string Truncate(string s, int maxLen) => s.Length <= maxLen ? s : s[..maxLen] + "...";

    /// <summary>
    /// Generic, benchmark-agnostic Python runtime &amp; example verifier executed strictly inside
    /// <see cref="Glacier.Agent.Sandbox.OsProcessSandbox"/> (no network, tight timeout and memory limit).
    /// </summary>
    internal const string PythonRuntimeVerifierScript = """
import ast
import doctest
import importlib.util
import io
import re
import sys
import traceback
import types

SKIP_MODULES = {
    "bpy", "bmesh", "mathutils", "bl_operators", "bpy_extras",
    "tkinter", "_tkinter", "turtle", "pygame", "pyglet", "arcade", "curses",
    "subprocess", "socket", "ssl", "http", "urllib", "urllib3", "ftplib", "smtplib",
    "requests", "httpx", "aiohttp", "flask", "fastapi", "django", "uvicorn", "grpc",
    "ctypes", "cffi", "shutil", "multiprocessing", "webbrowser", "pty", "fcntl",
    "winreg", "msvcrt", "readline", "signal", "sqlite3", "venv", "ensurepip", "pip",
    "asyncio", "concurrent", "threading", "selectors", "select"
}

FORBIDDEN_CALL_NAMES = {"input", "open", "exec", "eval", "__import__", "compile"}
FORBIDDEN_ATTR_CALLS = {
    ("os", "system"), ("os", "popen"), ("os", "remove"), ("os", "unlink"),
    ("os", "rmdir"), ("os", "makedirs"), ("os", "mkdir"), ("os", "rename"),
    ("os", "replace"), ("os", "kill"), ("os", "fork"), ("os", "spawnl"),
    ("os", "execv"), ("os", "execl"), ("os", "execvp"), ("os", "startfile"),
}

def should_skip_runtime(tree):
    stdlib = getattr(sys, "stdlib_module_names", set())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in SKIP_MODULES:
                    return True
                if stdlib and root not in stdlib:
                    if importlib.util.find_spec(root) is None:
                        return True
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                return True
            if node.module:
                root = node.module.split(".")[0]
                if root in SKIP_MODULES:
                    return True
                if stdlib and root not in stdlib:
                    if importlib.util.find_spec(root) is None:
                        return True
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in FORBIDDEN_CALL_NAMES:
                return True
            if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
                if (fn.value.id, fn.attr) in FORBIDDEN_ATTR_CALLS:
                    return True
                if fn.attr in ("write_text", "write_bytes", "unlink", "rmdir", "mkdir"):
                    return True
    return False

def is_safe_expr(expr_node):
    for node in ast.walk(expr_node):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return False
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALL_NAMES:
                return False
            if isinstance(node.func, ast.Attribute) and node.func.attr.startswith("__"):
                return False
    return True

def extract_prompt_checks(prompt_text, mod_dict):
    checks = []
    if not prompt_text:
        return checks

    defined_callables = {k for k, v in mod_dict.items() if callable(v) and not k.startswith("_")}
    if not defined_callables:
        return checks

    lines = prompt_text.replace("\r\n", "\n").split("\n")
    i = 0
    while i < len(lines):
        raw = lines[i].strip()
        # 1. Explicit assert statements in prompt
        if raw.startswith("assert "):
            try:
                stmt_tree = ast.parse(raw, mode="exec")
                if len(stmt_tree.body) == 1 and isinstance(stmt_tree.body[0], ast.Assert) and is_safe_expr(stmt_tree):
                    names = {n.id for n in ast.walk(stmt_tree) if isinstance(n, ast.Name)}
                    if names & defined_callables:
                        checks.append(("assert", raw, None))
            except SyntaxError:
                pass
            i += 1
            continue

        # 2. Doctest pairs >>> call / expected in prompt
        if raw.startswith(">>> "):
            expr = raw[4:].strip()
            if i + 1 < len(lines):
                nxt = lines[i + 1].strip()
                if nxt and not nxt.startswith((">>>", "...", "```")):
                    try:
                        lhs_ast = ast.parse(expr, mode="eval")
                        rhs_val = ast.literal_eval(nxt)
                        if isinstance(lhs_ast.body, ast.Call) and isinstance(lhs_ast.body.func, ast.Name):
                            if lhs_ast.body.func.id in defined_callables and is_safe_expr(lhs_ast):
                                checks.append(("eq", expr, rhs_val))
                                i += 2
                                continue
                    except Exception:
                        pass
            i += 1
            continue

        # 3. Unambiguous example equality: func(...) == literal  OR  func(...) -> literal
        m = re.match(r"^(?:[-*]\s*|(?:example|e\.g\.|test)\s*:\s*)?`?([A-Za-z_][A-Za-z0-9_]*\([^`\n]*\))`?\s*(?:==|->|=>)\s*`?([^`\n]+?)`?\s*$", raw, re.IGNORECASE)
        if m:
            lhs_src = m.group(1).strip()
            rhs_src = m.group(2).strip().rstrip(".,;")
            try:
                lhs_ast = ast.parse(lhs_src, mode="eval")
                rhs_val = ast.literal_eval(rhs_src)
                if isinstance(lhs_ast.body, ast.Call) and isinstance(lhs_ast.body.func, ast.Name):
                    if lhs_ast.body.func.id in defined_callables and is_safe_expr(lhs_ast):
                        checks.append(("eq", lhs_src, rhs_val))
            except Exception:
                pass
        i += 1

    return checks[:20]

def main():
    code_path = sys.argv[1]
    prompt_path = sys.argv[2] if len(sys.argv) > 2 else None

    with open(code_path, "r", encoding="utf-8-sig") as f:
        src = f.read()

    tree = ast.parse(src, filename=code_path)
    if should_skip_runtime(tree):
        sys.exit(0)

    mod = types.ModuleType("solution")
    mod.__file__ = code_path
    try:
        exec(compile(tree, "solution.py", "exec"), mod.__dict__)
        if "TYPE_CHECKING" not in src:
            for obj in list(mod.__dict__.values()):
                if getattr(obj, "__module__", None) == "solution":
                    if callable(obj) or isinstance(obj, type):
                        _ = getattr(obj, "__annotations__", None)
                    if isinstance(obj, type):
                        for attr in vars(obj).values():
                            if callable(attr):
                                _ = getattr(attr, "__annotations__", None)
    except Exception:
        tb = traceback.format_exc(limit=4)
        sys.stderr.write(f"Python runtime error while loading module:\n{tb}")
        sys.exit(1)

    if ">>>" in src:
        buf = io.StringIO()
        finder = doctest.DocTestFinder()
        runner = doctest.DocTestRunner(verbose=False)
        for test in finder.find(mod, "solution"):
            runner.run(test, out=buf.write)
        if runner.failures > 0:
            sys.stderr.write(f"Python doctest failed ({runner.failures} failure(s)):\n{buf.getvalue()[:800]}")
            sys.exit(1)

    prompt_text = ""
    if prompt_path:
        try:
            with open(prompt_path, "r", encoding="utf-8-sig") as pf:
                prompt_text = pf.read()
        except OSError:
            prompt_text = ""

    for kind, expr, expected in extract_prompt_checks(prompt_text, mod.__dict__):
        try:
            if kind == "assert":
                exec(compile(expr, "<prompt_assert>", "exec"), mod.__dict__)
            else:
                actual = eval(compile(expr, "<prompt_example>", "eval"), mod.__dict__)
                if actual != expected:
                    sys.stderr.write(f"Python prompt example check failed: {expr} returned {actual!r}, expected {expected!r}\n")
                    sys.exit(1)
        except AssertionError as ae:
            msg = str(ae)
            sys.stderr.write(f"Python assertion failed: {expr}" + (f" ({msg})" if msg else "") + "\n")
            sys.exit(1)
        except Exception:
            tb = traceback.format_exc(limit=3)
            sys.stderr.write(f"Python runtime check raised exception on `{expr}`:\n{tb}")
            sys.exit(1)

    sys.exit(0)

if __name__ == "__main__":
    main()
""";
}
