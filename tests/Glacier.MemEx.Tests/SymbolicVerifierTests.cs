using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Glacier.MemEx.Gateway;
using Xunit;

namespace Glacier.MemEx.Tests;

public sealed class SymbolicVerifierTests
{
    private readonly PythonSandboxRunner _sandbox = new(defaultTimeoutMs: 3000);

    // =========================================================================
    // 1. Structural Trigger Tests (`SymbolicTrigger`)
    // =========================================================================

    [Fact]
    public void Trigger_SkipsQualitativeProse()
    {
        var req = BuildChatRequest(
            "Explain the trade-offs between Raft consensus and Paxos in distributed databases.");
        SymbolicTriggerDecision d = SymbolicTrigger.Evaluate(req, "Raft separates leader election...", "stop");

        Assert.Equal(SymbolicTriggerMode.Skip, d.Mode);
        Assert.Equal("non_symbolic_or_qualitative", d.Reason);
    }

    [Fact]
    public void Trigger_AlwaysSkipsWhenClientSuppliesTools()
    {
        var req = BuildChatRequest("Compute the exact integer value of 2**53 + 7 modulo 97.");
        req["tools"] = new JsonArray
        {
            new JsonObject
            {
                ["type"] = "function",
                ["function"] = new JsonObject { ["name"] = "read_file" }
            }
        };

        SymbolicTriggerDecision d = SymbolicTrigger.Evaluate(req, "42", "stop");
        Assert.Equal(SymbolicTriggerMode.Skip, d.Mode);
        Assert.Equal("client_tools_present", d.Reason);
    }

    [Fact]
    public void Trigger_SkipsAssistantToolCalls()
    {
        var req = BuildChatRequest("Compute the exact integer value of 2**53 + 7 modulo 97.");
        SymbolicTriggerDecision d = SymbolicTrigger.Evaluate(req, "", "tool_calls");

        Assert.Equal(SymbolicTriggerMode.Skip, d.Mode);
        Assert.Equal("assistant_tool_calls", d.Reason);
    }

    [Fact]
    public void Trigger_FiresCheckerOnExactNumericAndSqlAndCsp()
    {
        var numericReq = BuildChatRequest("Compute the exact integer value of float(2**53 + 2) in IEEE-754.");
        SymbolicTriggerDecision dNum = SymbolicTrigger.Evaluate(numericReq, "{\"answer\": 1}", "stop");
        Assert.Equal(SymbolicTriggerMode.Checker, dNum.Mode);
        Assert.Equal("exact_numeric_computation", dNum.Reason);

        var sqlReq = BuildChatRequest("Given CREATE TABLE t(id INT, v INT); SELECT SUM(v) FROM t;");
        SymbolicTriggerDecision dSql = SymbolicTrigger.Evaluate(sqlReq, "{\"answer\": 10}", "stop");
        Assert.Equal(SymbolicTriggerMode.Checker, dSql.Mode);
        Assert.Equal("executable_sql_query", dSql.Reason);

        var cspReq = BuildChatRequest("Assign 6 services to 3 racks satisfying all constraints C1, C2, C3.");
        SymbolicTriggerDecision dCsp = SymbolicTrigger.Evaluate(cspReq, "{\"assignment\": {}}", "stop");
        Assert.Equal(SymbolicTriggerMode.Checker, dCsp.Mode);
        Assert.Equal("formal_constraint_synthesis", dCsp.Reason);
    }

    [Fact]
    public void Trigger_FiresSolverFallbackOnLengthAndFormalUnsat()
    {
        var cspReq = BuildChatRequest("Assign 6 services to 3 racks satisfying all constraints.");

        SymbolicTriggerDecision dUnsat = SymbolicTrigger.Evaluate(
            cspReq,
            "After checking all cases, this system is unsatisfiable and no valid assignment exists.",
            "stop");
        Assert.Equal(SymbolicTriggerMode.SolverFallback, dUnsat.Mode);
        Assert.Equal("formal_csp_unsat_claim", dUnsat.Reason);

        SymbolicTriggerDecision dLen = SymbolicTrigger.Evaluate(cspReq, "Partial answer...", "length");
        Assert.Equal(SymbolicTriggerMode.SolverFallback, dLen.Mode);
        Assert.Equal("truncated_finish_length", dLen.Reason);
    }

    [Fact]
    public void Trigger_SkipsTruncatedQualitativePromptOnFinishLength()
    {
        var proseReq = BuildChatRequest("Write a comprehensive historical essay summarizing the fall of the Roman Republic.");
        SymbolicTriggerDecision d = SymbolicTrigger.Evaluate(proseReq, "The Roman Republic...", "length");

        Assert.Equal(SymbolicTriggerMode.Skip, d.Mode);
        Assert.Equal("truncated_non_symbolic", d.Reason);
    }

    [Fact]
    public void Trigger_HandlesMalformedJsonTypesWithoutThrowing()
    {
        var malformed = new JsonObject
        {
            ["model"] = "qwen4",
            ["response_format"] = "json_object",
            ["messages"] = new JsonArray
            {
                new JsonObject { ["role"] = 123, ["content"] = "hello" },
                new JsonObject { ["role"] = "user", ["content"] = 456 }
            }
        };

        SymbolicTriggerDecision d = SymbolicTrigger.Evaluate(malformed, "ok", "stop");
        Assert.Equal(SymbolicTriggerMode.Skip, d.Mode);
        Assert.False(SymbolicVerifierMiddleware.RequiresJsonOutput(malformed));
    }

    [Fact]
    public void Trigger_NormalizesUnicodeMathOperators()
    {
        string normalized = SymbolicTrigger.NormalizeText("x \u2212 y \u00d7 2 \u2264 10 \u2260 0");
        Assert.Equal("x - y * 2 <= 10 != 0", normalized);
    }

    // =========================================================================
    // 2. Hardened Pure-CPU Python Sandbox Tests (`PythonSandboxRunner`)
    // =========================================================================

    [Fact]
    public async Task Sandbox_AllowsValidMathSqliteClassHashlibAndReplAutoEcho()
    {
        // REPL last-expression auto-echo (IEEE-754 exact accumulation)
        SandboxResult rEcho = await _sandbox.ExecuteAsync("x = float(2**53 + 2)\nfor _ in range(5): x += 1.0\nint(x)");
        Assert.True(rEcho.Ok, rEcho.Error);
        Assert.Equal("9007199254740996", rEcho.Stdout.Trim());

        // In-memory SQLite + hashlib + user class with private self._x
        string complexCode = """
import hashlib, sqlite3
class Counter:
    def __init__(self, start):
        self._n = start
    def bump(self):
        self._n += 1
        return self._n

c = Counter(41)
con = sqlite3.connect(':memory:')
con.execute('CREATE TABLE t(v INT)')
con.execute('INSERT INTO t VALUES (?), (?)', (c.bump(), 8))
total = con.execute('SELECT SUM(v) FROM t').fetchone()[0]
digest = hashlib.sha256(str(total).encode()).hexdigest()[:8]
assert total == 50
print(f"OK:{total}:{digest}")
""";
        SandboxResult rComplex = await _sandbox.ExecuteAsync(complexCode);
        Assert.True(rComplex.Ok, rComplex.Error);
        Assert.StartsWith("OK:50:", rComplex.Stdout.Trim(), StringComparison.Ordinal);
    }

    [Fact]
    public async Task Sandbox_DistinguishesCleanAssertionErrorFromFailOpenCrash()
    {
        SandboxResult rAssert = await _sandbox.ExecuteAsync("assert 2 + 2 == 5, 'mismatch'");
        Assert.False(rAssert.Ok);
        Assert.Equal("AssertionError", rAssert.ErrorType);
        Assert.True(rAssert.IsCleanCounterexample);

        SandboxResult rCrash = await _sandbox.ExecuteAsync("1 / 0");
        Assert.False(rCrash.Ok);
        Assert.Equal("ZeroDivisionError", rCrash.ErrorType);
        Assert.False(rCrash.IsCleanCounterexample);
    }

    [Theory]
    [InlineData("import os\nos.listdir('.')")]
    [InlineData("open('escape.txt', 'w').write('x')")]
    [InlineData("().__class__.__bases__[0].__subclasses__()")]
    [InlineData("import random\nself = random\nself._os")]
    [InlineData("import sqlite3\nsqlite3.connect('evil.db')")]
    [InlineData("'{0.__class__}'.format(())")]
    [InlineData("class Bad(metaclass=int):\n    pass")]
    [InlineData("exec('import os')")]
    [InlineData("eval('1+1')")]
    [InlineData("import subprocess\nsubprocess.run(['echo', 'hi'])")]
    [InlineData("import operator, random\ng = operator.attrgetter('__globals__')(random.randint)\nprint(g)")]
    [InlineData("import operator\noperator.methodcaller('__subclasses__')(object)")]
    [InlineData("import functools, random\nclass Trap:\n    def __setattr__(self, k, v): print(k, v)\nfunctools.update_wrapper(Trap(), random.randint, assigned=('__globals__',), updated=())")]
    [InlineData("import sqlite3\ncon = sqlite3.connect(':memory:')\ncon.execute(\"ATTACH DATABASE 'evil.db' AS e\")")]
    [InlineData("import sqlite3\ncon = sqlite3.connect(':memory:')\ncon.enable_load_extension(True)")]
    [InlineData("import sqlite3\ncon = sqlite3.connect(':memory:')\ncur = con.cursor()\ncur.connection.enable_load_extension(True)")]
    [InlineData("import sqlite3\ncon = sqlite3.connect(':memory:')\ncon.execute('PRAGMA writable_schema = ON')")]
    [InlineData("from operator import *\nprint(add(1, 2))")]
    [InlineData("class X:\n    def __getattribute__(self, name): return None")]
    [InlineData("import random\ndef steal(self):\n    return self._os\nsteal(random)")]
    [InlineData("class C:\n    def leak(self):\n        return self._os\nimport random\nC.leak(random)")]
    [InlineData("class C:\n    @staticmethod\n    def leak(self):\n        return self._os\nimport random\nC.leak(random)")]
    [InlineData("class C:\n    def f(self):\n        self = 1\n        return self._x")]
    public async Task Sandbox_BlocksSecurityEscapeAttempts(string attackCode)
    {
        SandboxResult res = await _sandbox.ExecuteAsync(attackCode);
        Assert.False(res.Ok);
        Assert.False(res.IsCleanCounterexample);
        Assert.NotEmpty(res.Error);
    }

    [Fact]
    public async Task Sandbox_EnforcesTimeoutAndKillsProcessTree()
    {
        SandboxResult res = await _sandbox.ExecuteAsync("while True:\n    pass", timeoutMs: 500);
        Assert.False(res.Ok);
        Assert.True(res.TimedOut);
        Assert.Equal("TimeoutExpired", res.ErrorType);
        Assert.False(res.IsCleanCounterexample);
    }

    [Fact]
    public async Task Sandbox_RejectsOversizedCodeImmediately()
    {
        string huge = new('a', PythonSandboxRunner.MaxCodeChars + 10);
        SandboxResult res = await _sandbox.ExecuteAsync(huge);
        Assert.False(res.Ok);
        Assert.True(res.Blocked);
        Assert.Equal("SandboxAuditError", res.ErrorType);
    }

    [Fact]
    public async Task Sandbox_EnforcesBoundedStdoutHardLimit()
    {
        SandboxResult res = await _sandbox.ExecuteAsync("print('A' * 300000)");
        Assert.False(res.Ok);
        Assert.Equal("MemoryError", res.ErrorType);
        Assert.False(res.IsCleanCounterexample);
    }

    [Fact]
    public async Task Sandbox_EnforcesMemoryCapWithoutCrashingHost()
    {
        SandboxResult res = await _sandbox.ExecuteAsync("buf = bytearray(600 * 1024 * 1024)", timeoutMs: 5000);
        Assert.False(res.Ok);
        Assert.False(res.IsCleanCounterexample);
        Assert.NotEmpty(res.Error);
    }

    // =========================================================================
    // 3. Middleware Fail-Open & Verified Override Flows (`SymbolicVerifierMiddleware`)
    // =========================================================================

    [Fact]
    public async Task Middleware_CheckerPass_KeepsTurn1AndOmitsToolsOnFollowUp()
    {
        List<JsonObject> capturedPayloads = [];
        var middleware = CreateMockMiddleware(
            [
                new UpstreamCompletionResult("```python\nassert 10 == 10\nprint('ALL_CHECKS_PASSED')\n```", "stop")
            ],
            capturedPayloads);

        JsonObject req = BuildChatRequest("Compute the exact integer value of 2**4 mod 100. Return a ```json``` object.");
        string y0 = "```json\n{\"analysis\": \"ok\", \"answer\": 16, \"confidence\": 0.95}\n```";

        SymbolicVerificationResult res = await middleware.VerifyAsync(req, y0, "stop");

        Assert.True(res.Triggered);
        Assert.False(res.Overridden);
        Assert.Equal("checker_pass_keep_y0", res.Outcome);
        Assert.Equal(y0, res.FinalContent);
        Assert.Single(capturedPayloads);
        Assert.Null(capturedPayloads[0]["tools"]);
        Assert.False(capturedPayloads[0]["stream"]!.GetValue<bool>());

        SymbolicVerifierStatusSnapshot status = middleware.GetStatusSnapshot();
        Assert.Equal(1, status.Triggered);
        Assert.Equal(1, status.CheckerPass);
        Assert.Equal(0, status.VerifiedOverrides);
        Assert.Equal(0, status.FailOpenReverts);
    }

    [Fact]
    public async Task Middleware_CheckerCatchesError_RoutesToSolverAndVerifiesOverride()
    {
        List<JsonObject> capturedPayloads = [];
        string expectedY1 = "```json\n{\"analysis\": \"Python verified IEEE-754 rounding.\", \"answer\": 9007199254740996, \"confidence\": 0.99}\n```";

        var middleware = CreateMockMiddleware(
            [
                // Turn 2: checker raises clean AssertionError
                new UpstreamCompletionResult("```python\nx = float(2**53 + 2)\nfor _ in range(5): x += 1.0\nassert int(x) == 9007199254740999\n```", "stop"),
                // Turn 3: unified post-catch Python solver computes exact verified result
                new UpstreamCompletionResult("```python\nx = float(2**53 + 2)\nfor _ in range(5): x += 1.0\nassert int(x) == 9007199254740996\nprint(int(x))\n```", "stop"),
                // Turn 4: finalize JSON formatting
                new UpstreamCompletionResult(expectedY1, "stop")
            ],
            capturedPayloads);

        JsonObject req = BuildChatRequest("Compute the exact integer value of float(2**53 + 2) after adding 1.0 five times. Return a ```json``` object.");
        string y0 = "```json\n{\"analysis\": \"wrong\", \"answer\": 9007199254740999, \"confidence\": 0.9}\n```";

        SymbolicVerificationResult res = await middleware.VerifyAsync(req, y0, "stop");

        Assert.True(res.Triggered);
        Assert.True(res.Overridden);
        Assert.False(res.Reverted);
        Assert.Equal("checker_caught_and_solver_verified", res.Outcome);
        Assert.Equal(expectedY1, res.FinalContent);
        Assert.Equal(3, capturedPayloads.Count);
        foreach (JsonObject p in capturedPayloads)
            Assert.Null(p["tools"]);

        SymbolicVerifierStatusSnapshot status = middleware.GetStatusSnapshot();
        Assert.Equal(1, status.VerifiedOverrides);
        Assert.Equal(0, status.FailOpenReverts);
    }

    [Fact]
    public async Task Middleware_StripsResponseFormatStopAndSamplingOnCheckerSolver_PreservesOnFinalize()
    {
        List<JsonObject> capturedPayloads = [];
        var middleware = CreateMockMiddleware(
            [
                new UpstreamCompletionResult("```python\nassert 1 == 2\n```", "stop"),
                new UpstreamCompletionResult("```python\nprint(42)\n```", "stop"),
                new UpstreamCompletionResult("{\"analysis\": \"verified\", \"answer\": 42}", "stop")
            ],
            capturedPayloads);

        JsonObject req = BuildChatRequest("Compute the exact integer value of 2**5 + 10 modulo 100.");
        req["response_format"] = new JsonObject { ["type"] = "json_object" };
        req["stop"] = new JsonArray { "```" };
        req["n"] = 2;
        req["max_completion_tokens"] = 768;
        req["logprobs"] = true;
        req["top_logprobs"] = 3;

        SymbolicVerificationResult res = await middleware.VerifyAsync(req, "{\"answer\": 99}", "stop");

        Assert.True(res.Overridden);
        Assert.Equal(3, capturedPayloads.Count);

        // Checker (0) and Solver (1) MUST strip response_format, stop, n, max_completion_tokens, logprobs, top_logprobs
        for (int i = 0; i < 2; i++)
        {
            Assert.Null(capturedPayloads[i]["response_format"]);
            Assert.Null(capturedPayloads[i]["stop"]);
            Assert.Null(capturedPayloads[i]["n"]);
            Assert.Null(capturedPayloads[i]["max_completion_tokens"]);
            Assert.Null(capturedPayloads[i]["logprobs"]);
            Assert.Null(capturedPayloads[i]["top_logprobs"]);
        }

        // Finalize (2) MUST preserve response_format and honor max_completion_tokens (768)
        Assert.NotNull(capturedPayloads[2]["response_format"]);
        Assert.Equal(768, capturedPayloads[2]["max_tokens"]!.GetValue<int>());
        Assert.Null(capturedPayloads[2]["stop"]);
        Assert.Null(capturedPayloads[2]["n"]);

        // Plain-text finalize prompt omits JSON-specific analysis instructions
        var dummySol = new SandboxResult(true, false, false, "", "42", "", 1.0, 2.0);
        string plainFinPrompt = SymbolicVerifierMiddleware.BuildFinalizeSolverPrompt(dummySol, requireJson: false);
        Assert.DoesNotContain("JSON escaping", plainFinPrompt, StringComparison.Ordinal);
        string jsonFinPrompt = SymbolicVerifierMiddleware.BuildFinalizeSolverPrompt(dummySol, requireJson: true);
        Assert.Contains("JSON escaping", jsonFinPrompt, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Middleware_PostCatchSolver_RetriesOnceOnRuntimeErrorThenSucceeds()
    {
        var middleware = CreateMockMiddleware(
            [
                // Turn 2: checker catches bug
                new UpstreamCompletionResult("```python\nassert 1 == 2\n```", "stop"),
                // Turn 3 attempt 1: solver throws KeyError (simulates v3_logic_sat KeyError: '0')
                new UpstreamCompletionResult("```python\nd = {'1': 42}\nprint(d['0'])\n```", "stop"),
                // Turn 3 attempt 2 (1-retry): fixed solver succeeds!
                new UpstreamCompletionResult("```python\nd = {'1': 42}\nassert d['1'] == 42\nprint(d['1'])\n```", "stop"),
                // Turn 4: finalize
                new UpstreamCompletionResult("The verified exact answer is 42.", "stop")
            ]);

        JsonObject req = BuildChatRequest("Compute the exact integer value of 2**5 + 10 modulo 100.");
        SymbolicVerificationResult res = await middleware.VerifyAsync(req, "Wrong answer 99", "stop");

        Assert.True(res.Overridden);
        Assert.Equal("checker_caught_and_solver_verified", res.Outcome);
        Assert.Equal("The verified exact answer is 42.", res.FinalContent);
    }

    [Fact]
    public async Task Middleware_FailsOpenToTurn1_OnCheckerCrashSolverUnsatOrBadJsonFinalize()
    {
        JsonObject req = BuildChatRequest("Compute the exact integer value of 2**5 modulo 10. Return a ```json``` object.");
        string y0 = "```json\n{\"analysis\": \"orig\", \"answer\": 2, \"confidence\": 0.9}\n```";

        // (a) Checker runtime crash -> fail-open
        var mwCrash = CreateMockMiddleware([new UpstreamCompletionResult("```python\n1 / 0\n```", "stop")]);
        SymbolicVerificationResult rCrash = await mwCrash.VerifyAsync(req, y0, "stop");
        Assert.False(rCrash.Overridden);
        Assert.Equal(y0, rCrash.FinalContent);
        Assert.StartsWith("checker_crash_fail_open", rCrash.Outcome, StringComparison.Ordinal);

        // (b) Solver prints CONFIRMED_UNSAT -> fail-open revert
        var mwUnsat = CreateMockMiddleware(
            [
                new UpstreamCompletionResult("```python\nassert 1 == 2\n```", "stop"),
                new UpstreamCompletionResult("```python\nprint('CONFIRMED_UNSAT')\n```", "stop")
            ]);
        SymbolicVerificationResult rUnsat = await mwUnsat.VerifyAsync(req, y0, "stop");
        Assert.False(rUnsat.Overridden);
        Assert.True(rUnsat.Reverted);
        Assert.Equal(y0, rUnsat.FinalContent);

        // (c) Finalize returns non-JSON when JSON is required -> fail-open revert
        var mwBadJson = CreateMockMiddleware(
            [
                new UpstreamCompletionResult("```python\nassert 1 == 2\n```", "stop"),
                new UpstreamCompletionResult("```python\nprint(2)\n```", "stop"),
                new UpstreamCompletionResult("Sorry, here is plain text with no JSON.", "stop")
            ]);
        SymbolicVerificationResult rBadJson = await mwBadJson.VerifyAsync(req, y0, "stop");
        Assert.False(rBadJson.Overridden);
        Assert.True(rBadJson.Reverted);
        Assert.Equal(y0, rBadJson.FinalContent);
        Assert.Equal("finalize_json_parse_fail_reverted_to_y0", rBadJson.Outcome);
    }

    [Fact]
    public async Task Middleware_SolverFallback_FixesTruncatedResponseAndRewritesNonStreamingJson()
    {
        var middleware = CreateMockMiddleware(
            [
                new UpstreamCompletionResult("```python\npath = ['A', 'B', 'C']\nassert len(path) == 3\nprint('cost=7 path=A->B->C')\n```", "stop"),
                new UpstreamCompletionResult("Minimum cost is 7 via A->B->C.", "stop")
            ]);

        JsonObject req = BuildChatRequest("Find the minimum-cost simple path from A to C satisfying all constraints.");
        SymbolicVerificationResult res = await middleware.VerifyAsync(req, "Truncated draft...", "length");

        Assert.True(res.Overridden);
        Assert.Equal("solver_verified_override", res.Outcome);
        Assert.Equal("Minimum cost is 7 via A->B->C.", res.FinalContent);

        // Verify non-streaming JSON rewrite helper updates content and normalizes finish_reason from "length" -> "stop"
        byte[] origBytes = Encoding.UTF8.GetBytes("""{"id":"c1","choices":[{"index":0,"message":{"role":"assistant","content":"Truncated draft..."},"finish_reason":"length"}]}""");
        byte[] rewritten = SymbolicVerifierMiddleware.RewriteNonStreamingResponse(origBytes, res.FinalContent);
        using JsonDocument doc = JsonDocument.Parse(rewritten);
        JsonElement c0 = doc.RootElement.GetProperty("choices")[0];
        Assert.Equal("Minimum cost is 7 via A->B->C.", c0.GetProperty("message").GetProperty("content").GetString());
        Assert.Equal("stop", c0.GetProperty("finish_reason").GetString());
    }

    // =========================================================================
    // 4. Streaming SSE `[DONE]` Hold + Verified Correction Addendum Tests
    // =========================================================================

    [Fact]
    public async Task SseDoneHoldRelay_StreamsTurn1ImmediatelyHoldsDoneAndAppendsVerifiedCorrection()
    {
        var relay = new SseDoneHoldRelay();
        using var downstream = new MemoryStream();

        // Simulate arbitrary TCP chunk splitting right inside `data: [DONE]`
        string[] chunks =
        [
            "data: {\"id\":\"cmpl-1\",\"model\":\"qwen4\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Answer: \"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"cmpl-1\",\"model\":\"qwen4\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"999\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DO",
            "NE]\n\n"
        ];

        foreach (string c in chunks)
        {
            byte[] b = Encoding.UTF8.GetBytes(c);
            await relay.FeedAndForwardAsync(b, downstream, null, CancellationToken.None);
        }
        await relay.FlushTrailingAsync(downstream, null, CancellationToken.None);

        // Turn-1 content streamed immediately, `[DONE]` held back!
        string beforeDone = Encoding.UTF8.GetString(downstream.ToArray());
        Assert.Contains("\"Answer: \"", beforeDone, StringComparison.Ordinal);
        Assert.Contains("\"999\"", beforeDone, StringComparison.Ordinal);
        Assert.DoesNotContain("[DONE]", beforeDone, StringComparison.Ordinal);
        Assert.True(relay.SawDoneMarker);
        Assert.Equal("Answer: 999", relay.RawTurn1Content);
        Assert.Equal("stop", relay.FinishReason);
        Assert.Equal("cmpl-1", relay.StreamId);
        Assert.Equal("qwen4", relay.StreamModel);

        // Append verified correction chunk, then release terminal `[DONE]`
        byte[] corrChunk = SymbolicVerifierMiddleware.BuildSseVerifiedCorrectionChunk(
            relay.StreamId, relay.StreamModel, "Exact verified answer: 42");
        await downstream.WriteAsync(corrChunk);
        await downstream.WriteAsync("data: [DONE]\n\n"u8.ToArray());

        string fullStream = Encoding.UTF8.GetString(downstream.ToArray());
        int corrIdx = fullStream.IndexOf("> **[Verified Correction]**", StringComparison.Ordinal);
        int doneIdx = fullStream.IndexOf("data: [DONE]", StringComparison.Ordinal);
        Assert.True(corrIdx > 0, "Expected verified correction SSE addendum.");
        Assert.True(doneIdx > corrIdx, "Terminal data: [DONE] must come strictly AFTER verified correction.");
    }

    [Fact]
    public async Task SseDoneHoldRelay_And_SseResponseTee_HandleOver20KbLineWithMultiByteUtf8()
    {
        var relay = new SseDoneHoldRelay();
        var tee = new SseResponseTee();
        using var downstream = new MemoryStream();

        // Build > 22 KB single SSE line with raw multi-byte UTF-8 characters straddling 4096-byte slice boundaries
        var sb = new StringBuilder(24_000);
        for (int i = 0; i < 4000; i++)
            sb.Append('a');
        sb.Append("🚀✨"); // 4-byte + 3-byte UTF-8 straddling 4096-byte boundary
        for (int i = 0; i < 4100; i++)
            sb.Append('b');
        sb.Append("🧪");
        for (int i = 0; i < 14_000; i++)
            sb.Append('c');

        string hugeLine =
            "data: {\"id\":\"cmpl-big-1\",\"model\":\"qwen4\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"write\",\"arguments\":\"" +
            sb.ToString() +
            "\"}}]},\"finish_reason\":null}]}\n\n";
        byte[] hugeBytes = Encoding.UTF8.GetBytes(hugeLine);
        Assert.True(hugeBytes.Length > 20_000);

        byte[] finishBytes = Encoding.UTF8.GetBytes(
            "data: {\"id\":\"cmpl-big-1\",\"model\":\"qwen4\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n" +
            "data: [DONE]\n\n");

        await relay.FeedAndForwardAsync(hugeBytes, downstream, span => tee.Feed(span), CancellationToken.None);
        await relay.FeedAndForwardAsync(finishBytes, downstream, span => tee.Feed(span), CancellationToken.None);
        await relay.FlushTrailingAsync(downstream, span => tee.Feed(span), CancellationToken.None);
        tee.FlushPending();

        Assert.True(relay.SawDoneMarker);
        Assert.Equal("tool_calls", relay.FinishReason);
        Assert.Equal("cmpl-big-1", relay.StreamId);
        string forwarded = Encoding.UTF8.GetString(downstream.ToArray());
        Assert.Contains("🚀✨", forwarded, StringComparison.Ordinal);
        Assert.Contains("🧪", forwarded, StringComparison.Ordinal);
        Assert.Contains("\"finish_reason\":\"tool_calls\"", forwarded, StringComparison.Ordinal);
        Assert.DoesNotContain("[DONE]", forwarded, StringComparison.Ordinal);
    }

    [Fact]
    public void Trigger_HasClientTools_DetectsOpenCodeToolsAndFunctions()
    {
        JsonObject plain = BuildChatRequest("Hello");
        Assert.False(SymbolicTrigger.HasClientTools(plain));

        JsonObject withTools = BuildChatRequest("Hello");
        withTools["tools"] = new JsonArray
        {
            new JsonObject
            {
                ["type"] = "function",
                ["function"] = new JsonObject { ["name"] = "write", ["description"] = "Write file" }
            }
        };
        Assert.True(SymbolicTrigger.HasClientTools(withTools));

        JsonObject withFunctions = BuildChatRequest("Hello");
        withFunctions["functions"] = new JsonArray { new JsonObject { ["name"] = "shell" } };
        Assert.True(SymbolicTrigger.HasClientTools(withFunctions));
    }

    // =========================================================================
    // Helpers
    // =========================================================================

    private SymbolicVerifierMiddleware CreateMockMiddleware(
        IEnumerable<UpstreamCompletionResult> scriptedReplies,
        List<JsonObject>? capturedPayloads = null)
    {
        var queue = new Queue<UpstreamCompletionResult>(scriptedReplies);
        return new SymbolicVerifierMiddleware(
            new SymbolicVerifierOptions(Enabled: true, TimeoutMs: 3000, MaxSolverRetries: 1),
            _sandbox,
            (payload, _, _) =>
            {
                capturedPayloads?.Add(payload);
                if (queue.Count == 0)
                    throw new InvalidOperationException("Mock upstream ran out of scripted replies.");
                return Task.FromResult(queue.Dequeue());
            });
    }

    private static JsonObject BuildChatRequest(string userPrompt) => new()
    {
        ["model"] = "qwen4",
        ["stream"] = false,
        ["messages"] = new JsonArray
        {
            new JsonObject { ["role"] = "system", ["content"] = "You are a helpful assistant." },
            new JsonObject { ["role"] = "user", ["content"] = userPrompt }
        }
    };
}
