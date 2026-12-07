using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace Glacier.MemEx.Gateway;

public sealed record SymbolicVerifierOptions(
    bool Enabled = false,
    string? PythonExecutable = null,
    int TimeoutMs = 3000,
    int MaxSolverRetries = 1,
    int CheckerMaxTokens = 1024,
    int SolverMaxTokens = 1536,
    int FinalizeMaxTokens = 3072);

public sealed record SymbolicVerifierStatusSnapshot(
    bool Enabled,
    string PythonExecutable,
    int TimeoutMs,
    long Triggered,
    long CheckerPass,
    long VerifiedOverrides,
    long FailOpenReverts);

public sealed record UpstreamCompletionResult(
    string Content,
    string? FinishReason,
    int PromptTokens = 0,
    int CachedTokens = 0,
    int CompletionTokens = 0);

public sealed record SymbolicVerificationResult(
    bool Triggered,
    bool Overridden,
    bool Reverted,
    SymbolicTriggerMode Mode,
    string TriggerReason,
    string Outcome,
    string FinalContent);

/// <summary>
/// Pattern B+ Cache-Preserving Fenced-Python Fail-Open Symbolic Verification Middleware.
/// Leaves Turn 1 completely untouched (`tools` omitted on ALL follow-up turns to preserve 100%
/// of Turn-1 GPU KV prefix cache), fires only on structural symbolic triggers, verifies via
/// <see cref="PythonSandboxRunner"/>, routes clean counterexamples directly into a Python solver
/// (with up to 1 syntax/runtime retry), and strictly fails open to Turn 1 on any pass/error.
/// </summary>
public sealed partial class SymbolicVerifierMiddleware
{
    public const string VerifiedCorrectionPrefix = "\n\n> **[Verified Correction]**\n";

    public const string CheckerTurn2Prompt =
        "POST-HOC CHECK: Write ONLY a concise (<= 25 lines) ```python``` script with `assert`s " +
        "checking your Turn-1 candidate values against every rule/equation/SQL query in the prompt " +
        "(do NOT solve from scratch; use `sqlite3.connect(':memory:')` for SQL, exact Python `float` for IEEE-754). " +
        "Print `ALL_CHECKS_PASSED` if all assertions hold. Pure-CPU stdlib only.";

    public const string SolverTurn2Prompt =
        "SANDBOXED PYTHON VERIFICATION SOLVER:\n" +
        "Turn 1 either hit the token limit or concluded no valid solution exists. " +
        "Write ONLY a concise (<= 35 lines) fenced ```python ... ``` script (pure-CPU stdlib: " +
        "`math`, `itertools`, `fractions`, `collections`, `heapq`, `sqlite3` ':memory:', etc.; " +
        "no OS/file/network access, must run in < 2 seconds) that programmatically finds and `assert`-verifies " +
        "the exact solution to the problem above, then `print()`s the verified solution cleanly " +
        "(or prints `CONFIRMED_UNSAT` only if exhaustive search proves zero solutions exist). " +
        "Output ONLY the ```python``` block.";

    private static readonly JsonSerializerOptions CompactJsonOpts = new()
    {
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        WriteIndented = false
    };

    [GeneratedRegex(@"```python\s*\r?\n([\s\S]*?)```", RegexOptions.IgnoreCase, matchTimeoutMilliseconds: 500)]
    private static partial Regex PythonFenceRegex();

    [GeneratedRegex(@"```([a-zA-Z0-9_-]*)\s*\r?\n([\s\S]*?)```", RegexOptions.None, matchTimeoutMilliseconds: 500)]
    private static partial Regex GenericFenceRegex();

    [GeneratedRegex(@"(```json|\bvalid\s+json\s+object\b|\bjson\s+object\b|\breturn\s+json\b|\boutput\s+only\s+json\b)", RegexOptions.IgnoreCase, matchTimeoutMilliseconds: 500)]
    private static partial Regex JsonOutputHintRegex();

    private static readonly HashSet<string> NonPythonFenceLangs = new(StringComparer.OrdinalIgnoreCase)
    {
        "json", "sql", "csharp", "cs", "cpp", "c++", "text", "txt", "markdown", "md", "xml", "html", "yaml", "yml"
    };

    private readonly SymbolicVerifierOptions _options;
    private readonly PythonSandboxRunner _sandbox;
    private readonly Func<JsonObject, string?, CancellationToken, Task<UpstreamCompletionResult>> _upstreamCaller;

    private long _triggered;
    private long _checkerPass;
    private long _verifiedOverrides;
    private long _failOpenReverts;

    public bool Enabled => _options.Enabled;

    public SymbolicVerifierMiddleware(
        SymbolicVerifierOptions options,
        PythonSandboxRunner sandbox,
        HttpClient upstreamClient,
        string upstreamBaseUrl)
        : this(
            options,
            sandbox,
            (payload, authHeader, ct) => CallUpstreamHttpAsync(upstreamClient, upstreamBaseUrl, payload, authHeader, ct))
    {
    }

    public SymbolicVerifierMiddleware(
        SymbolicVerifierOptions options,
        PythonSandboxRunner sandbox,
        Func<JsonObject, string?, CancellationToken, Task<UpstreamCompletionResult>> upstreamCaller)
    {
        _options = options ?? throw new ArgumentNullException(nameof(options));
        _sandbox = sandbox ?? throw new ArgumentNullException(nameof(sandbox));
        _upstreamCaller = upstreamCaller ?? throw new ArgumentNullException(nameof(upstreamCaller));
    }

    public SymbolicVerifierStatusSnapshot GetStatusSnapshot() => new(
        Enabled: _options.Enabled,
        PythonExecutable: _sandbox.PythonExecutable,
        TimeoutMs: _sandbox.DefaultTimeoutMs,
        Triggered: Interlocked.Read(ref _triggered),
        CheckerPass: Interlocked.Read(ref _checkerPass),
        VerifiedOverrides: Interlocked.Read(ref _verifiedOverrides),
        FailOpenReverts: Interlocked.Read(ref _failOpenReverts));

    public JsonObject GetStatusJsonObject()
    {
        SymbolicVerifierStatusSnapshot snap = GetStatusSnapshot();
        return new JsonObject
        {
            ["enabled"] = snap.Enabled,
            ["python_executable"] = snap.PythonExecutable,
            ["timeout_ms"] = snap.TimeoutMs,
            ["triggered"] = snap.Triggered,
            ["checker_pass"] = snap.CheckerPass,
            ["verified_overrides"] = snap.VerifiedOverrides,
            ["fail_open_reverts"] = snap.FailOpenReverts
        };
    }

    public async Task<SymbolicVerificationResult> VerifyAsync(
        JsonObject requestRoot,
        string turn1RawContent,
        string? turn1FinishReason,
        string? authorizationHeader = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(requestRoot);
        turn1RawContent ??= string.Empty;

        if (!_options.Enabled)
        {
            return new SymbolicVerificationResult(
                Triggered: false,
                Overridden: false,
                Reverted: false,
                Mode: SymbolicTriggerMode.Skip,
                TriggerReason: "disabled",
                Outcome: "disabled",
                FinalContent: turn1RawContent);
        }

        SymbolicTriggerDecision decision = new(SymbolicTriggerMode.Skip, "uninitialized");
        try
        {
            decision = SymbolicTrigger.Evaluate(requestRoot, turn1RawContent, turn1FinishReason);
            if (decision.Mode == SymbolicTriggerMode.Skip)
            {
                return new SymbolicVerificationResult(
                    Triggered: false,
                    Overridden: false,
                    Reverted: false,
                    Mode: SymbolicTriggerMode.Skip,
                    TriggerReason: decision.Reason,
                    Outcome: "skipped_untouched_y0",
                    FinalContent: turn1RawContent);
            }

            Interlocked.Increment(ref _triggered);

            bool requireJson = RequiresJsonOutput(requestRoot);
            JsonArray conv = CloneBaseMessages(requestRoot);
            conv.Add(new JsonObject
            {
                ["role"] = "assistant",
                ["content"] = turn1RawContent
            });

            if (decision.Mode == SymbolicTriggerMode.Checker)
            {
                conv.Add(new JsonObject
                {
                    ["role"] = "user",
                    ["content"] = CheckerTurn2Prompt
                });

                JsonObject t2Payload = BuildFollowUpPayload(requestRoot, conv, _options.CheckerMaxTokens, preserveResponseFormat: false);
                UpstreamCompletionResult t2 = await _upstreamCaller(t2Payload, authorizationHeader, cancellationToken).ConfigureAwait(false);

                string? pyCode = ExtractPythonBlock(t2.Content);
                if (string.IsNullOrWhiteSpace(pyCode))
                {
                    Interlocked.Increment(ref _failOpenReverts);
                    return FailOpen(decision, turn1RawContent, reverted: false, "no_code_fail_open");
                }

                SandboxResult chkRes = await _sandbox.ExecuteAsync(pyCode, cancellationToken).ConfigureAwait(false);
                if (!chkRes.IsCleanCounterexample)
                {
                    if (chkRes.Ok)
                    {
                        Interlocked.Increment(ref _checkerPass);
                        return FailOpen(decision, turn1RawContent, reverted: false, "checker_pass_keep_y0");
                    }

                    Interlocked.Increment(ref _failOpenReverts);
                    return FailOpen(decision, turn1RawContent, reverted: false, $"checker_crash_fail_open({chkRes.ErrorType})");
                }

                // Clean AssertionError / VIOLATION -> route directly into unified Python solver
                conv.Add(new JsonObject
                {
                    ["role"] = "assistant",
                    ["content"] = t2.Content
                });

                return await RunSolverAndFinalizeAsync(
                    requestRoot,
                    conv,
                    decision,
                    turn1RawContent,
                    BuildPostCatchSolverPrompt(chkRes),
                    overrideOutcome: "checker_caught_and_solver_verified",
                    requireJson: requireJson,
                    authorizationHeader: authorizationHeader,
                    cancellationToken: cancellationToken).ConfigureAwait(false);
            }

            // Mode == SolverFallback
            return await RunSolverAndFinalizeAsync(
                requestRoot,
                conv,
                decision,
                turn1RawContent,
                SolverTurn2Prompt,
                overrideOutcome: "solver_verified_override",
                requireJson: requireJson,
                authorizationHeader: authorizationHeader,
                cancellationToken: cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception ex)
        {
            if (decision.Mode != SymbolicTriggerMode.Skip)
                Interlocked.Increment(ref _failOpenReverts);
            return new SymbolicVerificationResult(
                Triggered: decision.Mode != SymbolicTriggerMode.Skip,
                Overridden: false,
                Reverted: decision.Mode != SymbolicTriggerMode.Skip,
                Mode: decision.Mode,
                TriggerReason: decision.Reason,
                Outcome: $"verifier_error_fail_open({ex.GetType().Name})",
                FinalContent: turn1RawContent);
        }
    }

    private async Task<SymbolicVerificationResult> RunSolverAndFinalizeAsync(
        JsonObject requestRoot,
        JsonArray conv,
        SymbolicTriggerDecision decision,
        string turn1RawContent,
        string initialSolverPrompt,
        string overrideOutcome,
        bool requireJson,
        string? authorizationHeader,
        CancellationToken cancellationToken)
    {
        int maxAttempts = 1 + Math.Clamp(_options.MaxSolverRetries, 0, 2);
        string currentPrompt = initialSolverPrompt;
        SandboxResult? verifiedSolRes = null;
        string? verifiedSolAssistantContent = null;

        for (int attempt = 0; attempt < maxAttempts; attempt++)
        {
            conv.Add(new JsonObject
            {
                ["role"] = "user",
                ["content"] = currentPrompt
            });

            JsonObject solPayload = BuildFollowUpPayload(requestRoot, conv, _options.SolverMaxTokens, preserveResponseFormat: false);
            UpstreamCompletionResult solReply = await _upstreamCaller(solPayload, authorizationHeader, cancellationToken).ConfigureAwait(false);

            string? solCode = ExtractPythonBlock(solReply.Content);
            if (string.IsNullOrWhiteSpace(solCode))
            {
                Interlocked.Increment(ref _failOpenReverts);
                return FailOpen(decision, turn1RawContent, reverted: true, "solver_no_code_reverted_to_y0");
            }

            SandboxResult solRes = await _sandbox.ExecuteAsync(solCode, cancellationToken).ConfigureAwait(false);
            string solOut = solRes.Stdout.Trim();

            bool solValid = solRes.Ok &&
                            solOut.Length > 0 &&
                            !solOut.Contains("CONFIRMED_UNSAT", StringComparison.Ordinal) &&
                            !solOut.Contains("VIOLATION:", StringComparison.Ordinal);

            if (solValid)
            {
                verifiedSolRes = solRes;
                verifiedSolAssistantContent = solReply.Content;
                break;
            }

            bool canRetry = attempt + 1 < maxAttempts &&
                            !solRes.Blocked &&
                            !solRes.TimedOut &&
                            !solOut.Contains("CONFIRMED_UNSAT", StringComparison.Ordinal);

            if (!canRetry)
            {
                string tag = !string.IsNullOrEmpty(solRes.ErrorType) ? solRes.ErrorType : "unsat_or_empty";
                Interlocked.Increment(ref _failOpenReverts);
                return FailOpen(decision, turn1RawContent, reverted: true, $"solver_fail_or_unsat_reverted_to_y0({tag})");
            }

            // One fail-open retry on solver runtime/syntax error (e.g., KeyError / IndexError)
            conv.Add(new JsonObject
            {
                ["role"] = "assistant",
                ["content"] = solReply.Content
            });
            currentPrompt = BuildSolverRetryPrompt(solRes);
        }

        if (verifiedSolRes == null || verifiedSolAssistantContent == null)
        {
            Interlocked.Increment(ref _failOpenReverts);
            return FailOpen(decision, turn1RawContent, reverted: true, "solver_no_verified_result_reverted_to_y0");
        }

        // Finalize turn: format verified Python stdout into exact requested output format
        conv.Add(new JsonObject
        {
            ["role"] = "assistant",
            ["content"] = verifiedSolAssistantContent
        });
        conv.Add(new JsonObject
        {
            ["role"] = "user",
            ["content"] = BuildFinalizeSolverPrompt(verifiedSolRes, requireJson)
        });

        int finalizeMaxTok = ResolveFinalizeMaxTokens(requestRoot);
        JsonObject finPayload = BuildFollowUpPayload(requestRoot, conv, finalizeMaxTok, preserveResponseFormat: true);
        UpstreamCompletionResult finReply = await _upstreamCaller(finPayload, authorizationHeader, cancellationToken).ConfigureAwait(false);

        if (string.IsNullOrWhiteSpace(finReply.Content))
        {
            Interlocked.Increment(ref _failOpenReverts);
            return FailOpen(decision, turn1RawContent, reverted: true, "finalize_empty_reverted_to_y0");
        }

        if (requireJson && !ContainsValidJsonObject(finReply.Content))
        {
            Interlocked.Increment(ref _failOpenReverts);
            return FailOpen(decision, turn1RawContent, reverted: true, "finalize_json_parse_fail_reverted_to_y0");
        }

        Interlocked.Increment(ref _verifiedOverrides);
        return new SymbolicVerificationResult(
            Triggered: true,
            Overridden: true,
            Reverted: false,
            Mode: decision.Mode,
            TriggerReason: decision.Reason,
            Outcome: overrideOutcome,
            FinalContent: finReply.Content);
    }

    private int ResolveFinalizeMaxTokens(JsonObject requestRoot)
    {
        if (requestRoot["max_completion_tokens"] is JsonValue mcv && mcv.TryGetValue<int>(out int reqMaxComp) && reqMaxComp > 0)
            return Math.Clamp(reqMaxComp, 256, 8192);
        if (requestRoot["max_tokens"] is JsonValue mv && mv.TryGetValue<int>(out int reqMax) && reqMax > 0)
            return Math.Clamp(reqMax, 256, 8192);
        return _options.FinalizeMaxTokens;
    }

    private static SymbolicVerificationResult FailOpen(
        SymbolicTriggerDecision decision,
        string turn1RawContent,
        bool reverted,
        string outcome) => new(
        Triggered: true,
        Overridden: false,
        Reverted: reverted,
        Mode: decision.Mode,
        TriggerReason: decision.Reason,
        Outcome: outcome,
        FinalContent: turn1RawContent);

    public static string BuildPostCatchSolverPrompt(SandboxResult checkerRes)
    {
        string stdoutSnippet = checkerRes.Stdout.Length > 800 ? checkerRes.Stdout[..800] : checkerRes.Stdout;
        return
            "POST-HOC PYTHON CHECKER CAUGHT A FAILURE IN TURN 1:\n" +
            $"- Sandbox error: `{checkerRes.Error}`\n" +
            $"- Sandbox stdout: `{stdoutSnippet}`\n\n" +
            "Do NOT guess or re-solve in prose. Write ONLY a concise (<= 35 lines) fenced ```python ... ``` " +
            "script (pure-CPU stdlib: `math`, `itertools`, `fractions`, `collections`, `heapq`, `sqlite3` ':memory:', etc.; " +
            "no OS/file/network access, must run in < 2 seconds) that programmatically computes/finds and " +
            "`assert`-verifies the exact correct solution to every rule/equation/query in the original prompt, " +
            "then `print()`s the verified result cleanly (or prints `CONFIRMED_UNSAT` only if exhaustive search " +
            "proves zero solutions exist). Output ONLY the ```python``` block.";
    }

    public static string BuildSolverRetryPrompt(SandboxResult failedSolRes)
    {
        string errDesc = !string.IsNullOrWhiteSpace(failedSolRes.Error)
            ? failedSolRes.Error
            : "Script produced empty stdout.";
        if (errDesc.Length > 500) errDesc = errDesc[..500];
        return
            $"Your previous Python solver script failed with: `{errDesc}`\n" +
            "Fix that bug and output ONLY a corrected concise (<= 35 lines) fenced ```python ... ``` script " +
            "(pure-CPU stdlib, < 2 seconds) that computes, `assert`-verifies, and `print()`s the exact solution " +
            "(or prints `CONFIRMED_UNSAT` only if exhaustive search proves zero solutions exist).";
    }

    public static string BuildFinalizeSolverPrompt(SandboxResult solverRes, bool requireJson = true)
    {
        string outSnippet = solverRes.Stdout.Length > 1500 ? solverRes.Stdout[..1500] : solverRes.Stdout;
        if (requireJson)
        {
            return
                "VERIFIED PYTHON SOLVER OUTPUT:\n" +
                $"```text\n{outSnippet}\n```\n\n" +
                "Using the exact machine-verified result above, now output ONLY the final response in the exact " +
                "format/schema requested by the original prompt (keep `\"analysis\"` concise: 3-5 sentences with " +
                "strictly valid JSON escaping and no raw LaTeX backslashes).";
        }

        return
            "VERIFIED PYTHON SOLVER OUTPUT:\n" +
            $"```text\n{outSnippet}\n```\n\n" +
            "Using the exact machine-verified result above, now output ONLY the final response in the exact " +
            "format requested by the original prompt.";
    }

    /// <summary>
    /// Builds a zero-`# Tools`, `stream=false` follow-up request preserving the byte-identical
    /// Turn-1 prompt prefix so GPU KV prefix cache remains 100% intact.
    /// Strips sampling/grammar constraints (`response_format`, `stop`, `n`, `max_completion_tokens`,
    /// `logprobs`, `top_logprobs`) on Checker/Solver turns so fenced Python emission is never blocked;
    /// optionally preserves `response_format` on the Finalize turn.
    /// </summary>
    public static JsonObject BuildFollowUpPayload(
        JsonObject baseRequest,
        JsonArray conversation,
        int maxTokens,
        bool preserveResponseFormat = false)
    {
        var payload = new JsonObject();
        foreach (KeyValuePair<string, JsonNode?> kv in baseRequest)
        {
            if (kv.Key is "messages" or "stream" or "stream_options" or "tools" or "tool_choice"
                or "functions" or "function_call" or "max_tokens" or "max_completion_tokens"
                or "temperature" or "stop" or "n" or "logprobs" or "top_logprobs")
            {
                continue;
            }
            if (!preserveResponseFormat && kv.Key == "response_format")
            {
                continue;
            }
            payload[kv.Key] = kv.Value?.DeepClone();
        }

        payload["messages"] = conversation.DeepClone();
        payload["temperature"] = 0.0;
        payload["max_tokens"] = maxTokens;
        payload["stream"] = false;
        return payload;
    }

    private static JsonArray CloneBaseMessages(JsonObject requestRoot)
    {
        var clone = new JsonArray();
        if (requestRoot["messages"] is JsonArray arr)
        {
            foreach (JsonNode? item in arr)
            {
                if (item != null)
                    clone.Add(item.DeepClone());
            }
        }
        return clone;
    }

    public static string? ExtractPythonBlock(string text)
    {
        if (string.IsNullOrWhiteSpace(text))
            return null;

        string cleaned = StreamingToolCallSanitizer.StripThinkBlocks(text);
        try
        {
            MatchCollection pyMatches = PythonFenceRegex().Matches(cleaned);
            if (pyMatches.Count > 0)
            {
                string body = pyMatches[^1].Groups[1].Value.Trim();
                if (!string.IsNullOrEmpty(body))
                    return body;
            }

            MatchCollection anyMatches = GenericFenceRegex().Matches(cleaned);
            for (int i = anyMatches.Count - 1; i >= 0; i--)
            {
                string lang = anyMatches[i].Groups[1].Value.Trim();
                string body = anyMatches[i].Groups[2].Value.Trim();
                if (!NonPythonFenceLangs.Contains(lang) && !string.IsNullOrEmpty(body))
                    return body;
            }
        }
        catch (RegexMatchTimeoutException)
        {
            return null;
        }

        return null;
    }

    public static bool RequiresJsonOutput(JsonObject requestRoot)
    {
        if (requestRoot["response_format"] is JsonObject rfObj &&
            SymbolicTrigger.TryGetString(rfObj["type"], out string rfType) &&
            rfType.StartsWith("json", StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }

        if (requestRoot["messages"] is not JsonArray messages)
            return false;

        var promptSb = new StringBuilder();
        foreach (JsonNode? node in messages)
        {
            if (node is not JsonObject msgObj) continue;
            if (!SymbolicTrigger.TryGetString(msgObj["role"], out string role)) continue;
            if (role.Equals("system", StringComparison.OrdinalIgnoreCase) ||
                role.Equals("developer", StringComparison.OrdinalIgnoreCase) ||
                role.Equals("user", StringComparison.OrdinalIgnoreCase))
            {
                string txt = SymbolicTrigger.ExtractMessageContentText(msgObj["content"]);
                if (!string.IsNullOrEmpty(txt))
                {
                    if (promptSb.Length > 0) promptSb.Append('\n');
                    promptSb.Append(txt);
                }
            }
        }

        try
        {
            return JsonOutputHintRegex().IsMatch(promptSb.ToString());
        }
        catch (RegexMatchTimeoutException)
        {
            return false;
        }
    }

    public static bool ContainsValidJsonObject(string text)
    {
        if (string.IsNullOrWhiteSpace(text))
            return false;

        string cleaned = StreamingToolCallSanitizer.StripThinkBlocks(text);

        // Scan balanced {...} spans from right to left and validate via JsonDocument
        int n = cleaned.Length;
        var validSpans = new List<(int Start, int End)>();
        for (int start = 0; start < n; start++)
        {
            if (cleaned[start] != '{') continue;
            int depth = 0;
            bool inStr = false;
            bool esc = false;
            for (int end = start; end < n; end++)
            {
                char ch = cleaned[end];
                if (inStr)
                {
                    if (esc) esc = false;
                    else if (ch == '\\') esc = true;
                    else if (ch == '"') inStr = false;
                }
                else
                {
                    if (ch == '"') inStr = true;
                    else if (ch == '{') depth++;
                    else if (ch == '}')
                    {
                        depth--;
                        if (depth == 0)
                        {
                            string candidate = cleaned.Substring(start, end - start + 1);
                            try
                            {
                                using JsonDocument doc = JsonDocument.Parse(candidate);
                                if (doc.RootElement.ValueKind == JsonValueKind.Object)
                                {
                                    validSpans.Add((start, end));
                                    return true;
                                }
                            }
                            catch (JsonException)
                            {
                            }
                            break;
                        }
                    }
                }
            }
        }
        return validSpans.Count > 0;
    }

    /// <summary>
    /// Replaces <c>choices[0].message.content</c> inside a non-streaming OpenAI chat completion JSON payload.
    /// </summary>
    public static byte[] RewriteNonStreamingResponse(byte[] originalRespBytes, string newContent)
    {
        try
        {
            JsonNode? root = JsonNode.Parse(originalRespBytes);
            if (root is JsonObject obj &&
                obj["choices"] is JsonArray choices &&
                choices.Count > 0 &&
                choices[0] is JsonObject choice0 &&
                choice0["message"] is JsonObject msg0)
            {
                msg0["content"] = newContent;
                if (SymbolicTrigger.TryGetString(choice0["finish_reason"], out string fr) &&
                    string.Equals(fr, "length", StringComparison.OrdinalIgnoreCase))
                {
                    choice0["finish_reason"] = "stop";
                }
                return Encoding.UTF8.GetBytes(obj.ToJsonString(CompactJsonOpts));
            }
        }
        catch (JsonException)
        {
        }
        return originalRespBytes;
    }

    /// <summary>
    /// Formats a standard OpenAI SSE <c>chat.completion.chunk</c> carrying the verified correction addendum.
    /// </summary>
    public static byte[] BuildSseVerifiedCorrectionChunk(string? streamId, string? model, string correctedContent)
    {
        var chunk = new JsonObject
        {
            ["id"] = string.IsNullOrWhiteSpace(streamId) ? "chatcmpl-glacier-verified" : streamId,
            ["object"] = "chat.completion.chunk",
            ["created"] = DateTimeOffset.UtcNow.ToUnixTimeSeconds(),
            ["model"] = string.IsNullOrWhiteSpace(model) ? "glacier" : model,
            ["choices"] = new JsonArray
            {
                new JsonObject
                {
                    ["index"] = 0,
                    ["delta"] = new JsonObject
                    {
                        ["content"] = VerifiedCorrectionPrefix + correctedContent
                    },
                    ["finish_reason"] = null
                }
            }
        };

        return Encoding.UTF8.GetBytes("data: " + chunk.ToJsonString(CompactJsonOpts) + "\n\n");
    }

    private static async Task<UpstreamCompletionResult> CallUpstreamHttpAsync(
        HttpClient client,
        string upstreamBaseUrl,
        JsonObject payload,
        string? authorizationHeader,
        CancellationToken cancellationToken)
    {
        byte[] bodyBytes = Encoding.UTF8.GetBytes(payload.ToJsonString(CompactJsonOpts));
        using var req = new HttpRequestMessage(HttpMethod.Post, upstreamBaseUrl.TrimEnd('/') + "/v1/chat/completions")
        {
            Content = new ByteArrayContent(bodyBytes)
        };
        req.Content.Headers.ContentType = new System.Net.Http.Headers.MediaTypeHeaderValue("application/json")
        {
            CharSet = "utf-8"
        };
        if (!string.IsNullOrWhiteSpace(authorizationHeader))
            req.Headers.TryAddWithoutValidation("Authorization", authorizationHeader);

        using HttpResponseMessage resp = await client.SendAsync(req, HttpCompletionOption.ResponseContentRead, cancellationToken).ConfigureAwait(false);
        resp.EnsureSuccessStatusCode();

        byte[] respBytes = await resp.Content.ReadAsByteArrayAsync(cancellationToken).ConfigureAwait(false);
        using JsonDocument doc = JsonDocument.Parse(respBytes);
        JsonElement root = doc.RootElement;

        string content = string.Empty;
        string? finishReason = null;
        if (root.TryGetProperty("choices", out JsonElement choices) &&
            choices.ValueKind == JsonValueKind.Array &&
            choices.GetArrayLength() > 0)
        {
            JsonElement c0 = choices[0];
            if (c0.TryGetProperty("finish_reason", out JsonElement frEl) && frEl.ValueKind == JsonValueKind.String)
                finishReason = frEl.GetString();
            if (c0.TryGetProperty("message", out JsonElement msgEl) &&
                msgEl.TryGetProperty("content", out JsonElement contentEl) &&
                contentEl.ValueKind == JsonValueKind.String)
            {
                content = contentEl.GetString() ?? string.Empty;
            }
        }

        int promptTokens = 0;
        int cachedTokens = 0;
        int completionTokens = 0;
        if (root.TryGetProperty("usage", out JsonElement usage) && usage.ValueKind == JsonValueKind.Object)
        {
            if (usage.TryGetProperty("prompt_tokens", out JsonElement pt) && pt.TryGetInt32(out int ptVal))
                promptTokens = ptVal;
            if (usage.TryGetProperty("completion_tokens", out JsonElement ct) && ct.TryGetInt32(out int ctVal))
                completionTokens = ctVal;
            if (usage.TryGetProperty("prompt_tokens_details", out JsonElement ptd) &&
                ptd.ValueKind == JsonValueKind.Object &&
                ptd.TryGetProperty("cached_tokens", out JsonElement ctd) &&
                ctd.TryGetInt32(out int ctdVal))
            {
                cachedTokens = ctdVal;
            }
        }
        if (cachedTokens == 0 &&
            root.TryGetProperty("timings", out JsonElement timings) &&
            timings.ValueKind == JsonValueKind.Object &&
            timings.TryGetProperty("cache_n", out JsonElement cn) &&
            cn.TryGetInt32(out int cnVal))
        {
            cachedTokens = cnVal;
        }

        return new UpstreamCompletionResult(content, finishReason, promptTokens, cachedTokens, completionTokens);
    }
}

/// <summary>
/// Line-framed SSE relay helper that streams every Turn-1 chunk immediately to the client
/// at full upstream speed while holding ONLY the terminal <c>data: [DONE]</c> marker until
/// optional Pattern B+ verification finishes.
/// </summary>
public sealed class SseDoneHoldRelay
{
    private const int MaxCapturedChars = 131_072;

    private readonly MemoryStream _lineBuf = new(1024);
    private readonly StringBuilder _rawTurn1Content = new(2048);
    private bool _suppressFollowingBlankLine;

    public bool SawDoneMarker { get; private set; }
    public string? FinishReason { get; private set; }
    public string? StreamId { get; private set; }
    public string? StreamModel { get; private set; }
    public string RawTurn1Content => _rawTurn1Content.ToString();

    public async Task FeedAndForwardAsync(
        ReadOnlyMemory<byte> chunk,
        Stream downstream,
        Action<ReadOnlySpan<byte>>? onForwardedBytes,
        CancellationToken cancellationToken)
    {
        byte[] arr = chunk.ToArray();
        int lineStart = 0;
        for (int i = 0; i < arr.Length; i++)
        {
            if (arr[i] == (byte)'\n')
            {
                int segLen = i - lineStart + 1;
                if (_lineBuf.Length == 0)
                {
                    await HandleCompleteLineAsync(arr.AsMemory(lineStart, segLen), downstream, onForwardedBytes, cancellationToken).ConfigureAwait(false);
                }
                else
                {
                    _lineBuf.Write(arr, lineStart, segLen);
                    byte[] fullLine = _lineBuf.ToArray();
                    _lineBuf.SetLength(0);
                    await HandleCompleteLineAsync(fullLine, downstream, onForwardedBytes, cancellationToken).ConfigureAwait(false);
                }
                lineStart = i + 1;
            }
        }

        if (lineStart < arr.Length)
        {
            _lineBuf.Write(arr, lineStart, arr.Length - lineStart);
        }
    }

    public async Task FlushTrailingAsync(
        Stream downstream,
        Action<ReadOnlySpan<byte>>? onForwardedBytes,
        CancellationToken cancellationToken)
    {
        if (_lineBuf.Length == 0)
            return;

        byte[] leftover = _lineBuf.ToArray();
        _lineBuf.SetLength(0);
        await HandleCompleteLineAsync(leftover, downstream, onForwardedBytes, cancellationToken).ConfigureAwait(false);
    }

    private async Task HandleCompleteLineAsync(
        ReadOnlyMemory<byte> lineBytes,
        Stream downstream,
        Action<ReadOnlySpan<byte>>? onForwardedBytes,
        CancellationToken cancellationToken)
    {
        string lineText = Encoding.UTF8.GetString(lineBytes.Span);
        string trimmed = lineText.Trim();

        if (_suppressFollowingBlankLine && trimmed.Length == 0)
        {
            _suppressFollowingBlankLine = false;
            return;
        }

        if (IsDoneLine(trimmed))
        {
            SawDoneMarker = true;
            _suppressFollowingBlankLine = true;
            return;
        }

        _suppressFollowingBlankLine = false;
        InspectDataLine(trimmed);

        await downstream.WriteAsync(lineBytes, cancellationToken).ConfigureAwait(false);
        await downstream.FlushAsync(cancellationToken).ConfigureAwait(false);
        onForwardedBytes?.Invoke(lineBytes.Span);
    }

    private static bool IsDoneLine(string trimmedLine)
    {
        if (!trimmedLine.StartsWith("data:", StringComparison.Ordinal))
            return false;
        return string.Equals(trimmedLine[5..].Trim(), "[DONE]", StringComparison.Ordinal);
    }

    private void InspectDataLine(string trimmedLine)
    {
        if (!trimmedLine.StartsWith("data:", StringComparison.Ordinal))
            return;
        string payload = trimmedLine[5..].Trim();
        if (payload.Length == 0 || payload == "[DONE]")
            return;

        try
        {
            using JsonDocument doc = JsonDocument.Parse(StreamingToolCallSanitizer.SanitizeLoneSurrogates(payload));
            JsonElement root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object)
                return;

            if (StreamId == null && root.TryGetProperty("id", out JsonElement idEl) && idEl.ValueKind == JsonValueKind.String)
                StreamId = idEl.GetString();
            if (StreamModel == null && root.TryGetProperty("model", out JsonElement modEl) && modEl.ValueKind == JsonValueKind.String)
                StreamModel = modEl.GetString();

            if (!root.TryGetProperty("choices", out JsonElement choices) ||
                choices.ValueKind != JsonValueKind.Array ||
                choices.GetArrayLength() == 0)
            {
                return;
            }

            JsonElement c0 = choices[0];
            if (c0.TryGetProperty("finish_reason", out JsonElement frEl) && frEl.ValueKind == JsonValueKind.String)
            {
                string? fr = frEl.GetString();
                if (!string.IsNullOrEmpty(fr))
                    FinishReason = fr;
            }

            if (c0.TryGetProperty("delta", out JsonElement delta) &&
                delta.ValueKind == JsonValueKind.Object &&
                delta.TryGetProperty("content", out JsonElement contentEl) &&
                contentEl.ValueKind == JsonValueKind.String)
            {
                string? piece = contentEl.GetString();
                if (!string.IsNullOrEmpty(piece) && _rawTurn1Content.Length < MaxCapturedChars)
                {
                    int take = Math.Min(piece.Length, MaxCapturedChars - _rawTurn1Content.Length);
                    _rawTurn1Content.Append(piece, 0, take);
                }
            }
        }
        catch (JsonException)
        {
        }
    }
}
