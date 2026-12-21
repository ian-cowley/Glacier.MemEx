using System.Text.Json;
using System.Text.Json.Nodes;
using Glacier.MemEx.Gateway;
using Xunit;

namespace Glacier.MemEx.Tests;

public sealed class InfiniteHorizonGatewayTests : IDisposable
{
    private readonly string _tempDir;
    private readonly string _storePath;

    public InfiniteHorizonGatewayTests()
    {
        _tempDir = Path.Combine(Path.GetTempPath(), $"glacier_memex_ih_{Guid.NewGuid():N}");
        Directory.CreateDirectory(_tempDir);
        _storePath = Path.Combine(_tempDir, "memex_store.jsonl");
    }

    public void Dispose()
    {
        try
        {
            if (Directory.Exists(_tempDir))
            {
                Directory.Delete(_tempDir, recursive: true);
            }
        }
        catch
        {
            // Best-effort temp cleanup
        }
    }

    // =========================================================================
    // 1. Prefix-Cache Byte-Invariance & Safe Compaction Epoch Linking
    // =========================================================================

    [Fact]
    public async Task SessionMemoryCache_LinksCompactionEpoch_AndReusesByteIdenticalFrozenRecall()
    {
        var cache = new SessionMemoryCache(capacity: 16, epochLinkWindow: TimeSpan.FromMinutes(30));
        int recallInvocations = 0;

        Task<RecallPayload> RecallFactory(string firstUser, CancellationToken ct)
        {
            int call = Interlocked.Increment(ref recallInvocations);
            string ctx = $"[MEMEX_RECALL call={call}] Frozen rule for: {firstUser[..Math.Min(24, firstUser.Length)]}";
            return Task.FromResult(new RecallPayload(ctx, [$"mem-{call}"], ["archive", "mcp"], 32));
        }

        const string systemPrompt = "You are OpenCode on Glacier.Engine. Follow AGENTS.md strictly.";
        DateTimeOffset t0 = new(2026, 12, 7, 20, 0, 0, TimeSpan.Zero);

        // Epoch 1 Turn 1
        JsonArray ep1Turn1 = BuildMessages(systemPrompt, ("user", "Implement infinite-horizon session archiving."));
        ExtractedSessionInfo info1 = SessionMemoryCache.ExtractSessionInfo(ep1Turn1);
        Assert.False(info1.HasCompactionMarker);
        Assert.False(string.IsNullOrEmpty(info1.SystemHash));

        FrozenRecallResult res1 = await cache.GetOrFreezeRecallAsync(info1, RecallFactory, nowUtc: t0);
        Assert.False(res1.CacheHit);
        Assert.False(res1.EpochLinked);
        Assert.Equal(1, res1.Epoch);
        Assert.Equal(info1.SessionKey, res1.RootSessionKey);
        Assert.Equal(1, recallInvocations);

        // Epoch 1 Turn 2 (same prefix -> cache hit, identical frozen recall)
        JsonArray ep1Turn2 = BuildMessages(
            systemPrompt,
            ("user", "Implement infinite-horizon session archiving."),
            ("assistant", "Reading Program.cs now."),
            ("user", "Add MCP endpoint too."));
        ExtractedSessionInfo info1T2 = SessionMemoryCache.ExtractSessionInfo(ep1Turn2);
        FrozenRecallResult res1T2 = await cache.GetOrFreezeRecallAsync(info1T2, RecallFactory, nowUtc: t0.AddMinutes(2));
        Assert.True(res1T2.CacheHit);
        Assert.Equal(1, res1T2.Epoch);
        Assert.Equal(res1.RootSessionKey, res1T2.RootSessionKey);
        Assert.Equal(res1.FrozenContext, res1T2.FrozenContext);
        Assert.Equal(1, recallInvocations);

        // Epoch 2 (OpenCode v2.4.5 compaction checkpoint replaces firstUser!)
        JsonArray ep2Turn1 = BuildMessages(
            systemPrompt,
            ("user", "<conversation-checkpoint>\n<summary>\nGoal: Infinite-horizon archive + MCP.\n</summary>\n</conversation-checkpoint>\nContinue."));
        ExtractedSessionInfo info2 = SessionMemoryCache.ExtractSessionInfo(ep2Turn1);
        Assert.True(info2.HasCompactionMarker);
        Assert.NotEqual(info1.SessionKey, info2.SessionKey);
        Assert.Equal(info1.SystemHash, info2.SystemHash);

        FrozenRecallResult res2 = await cache.GetOrFreezeRecallAsync(info2, RecallFactory, nowUtc: t0.AddMinutes(5));
        Assert.True(res2.CacheHit);
        Assert.True(res2.EpochLinked);
        Assert.Equal(2, res2.Epoch);
        Assert.Equal(res1.RootSessionKey, res2.RootSessionKey);
        Assert.Equal(res1.FrozenContext, res2.FrozenContext); // Zero system-prompt drift!
        Assert.Equal(1, recallInvocations); // Recall NOT re-queried!
        Assert.Equal(1, cache.LinkedEpochsCount);

        // Verify injected system message is byte-identical between Epoch 1 and Epoch 2
        JsonArray ep1Inject = BuildMessages(systemPrompt, ("user", "Implement infinite-horizon session archiving."));
        JsonArray ep2Inject = BuildMessages(systemPrompt, ("user", "<conversation-checkpoint>continue</conversation-checkpoint>"));
        Assert.True(SessionMemoryCache.InjectFrozenMemory(ep1Inject, res1.FrozenContext));
        Assert.True(SessionMemoryCache.InjectFrozenMemory(ep2Inject, res2.FrozenContext));
        Assert.Equal(ep1Inject[0]!["content"]!.GetValue<string>(), ep2Inject[0]!["content"]!.GetValue<string>());

        // Epoch 3 (second compaction chains cleanly to same RootSessionKey)
        JsonArray ep3Turn1 = BuildMessages(
            systemPrompt,
            ("user", "<summary>\nUpdated checkpoint after MCP tests.\n</summary>\nResume verification."));
        ExtractedSessionInfo info3 = SessionMemoryCache.ExtractSessionInfo(ep3Turn1);
        Assert.True(info3.HasCompactionMarker);

        FrozenRecallResult res3 = await cache.GetOrFreezeRecallAsync(info3, RecallFactory, nowUtc: t0.AddMinutes(10));
        Assert.True(res3.EpochLinked);
        Assert.Equal(3, res3.Epoch);
        Assert.Equal(res1.RootSessionKey, res3.RootSessionKey);
        Assert.Equal(res1.FrozenContext, res3.FrozenContext);
        Assert.Equal(1, recallInvocations);
        Assert.Equal(2, cache.LinkedEpochsCount);
    }

    [Fact]
    public async Task SessionMemoryCache_DoesNotFalseMerge_FreshSession_CSharpXmlDoc_OrExpiredParent()
    {
        var cache = new SessionMemoryCache(capacity: 16, epochLinkWindow: TimeSpan.FromMinutes(30));
        int recallCalls = 0;

        Task<RecallPayload> RecallFactory(string firstUser, CancellationToken ct)
        {
            int call = Interlocked.Increment(ref recallCalls);
            return Task.FromResult(new RecallPayload($"[RECALL-{call}]", [$"id-{call}"], ["rule"], 12));
        }

        const string systemPrompt = "Shared workspace system prompt for PolarsPlus.";
        DateTimeOffset t0 = new(2026, 12, 7, 20, 0, 0, TimeSpan.Zero);

        // Session A starts
        ExtractedSessionInfo sessA = SessionMemoryCache.ExtractSessionInfo(
            BuildMessages(systemPrompt, ("user", "Fix trading risk engine drawdown pause.")));
        FrozenRecallResult resA = await cache.GetOrFreezeRecallAsync(sessA, RecallFactory, nowUtc: t0);
        Assert.Equal(1, resA.Epoch);
        Assert.Equal(1, recallCalls);

        // Unrelated fresh Session B with SAME system prompt (no compaction tag) -> MUST NOT merge!
        ExtractedSessionInfo sessB = SessionMemoryCache.ExtractSessionInfo(
            BuildMessages(systemPrompt, ("user", "Write unit tests for Parquet writer.")));
        Assert.False(sessB.HasCompactionMarker);
        FrozenRecallResult resB = await cache.GetOrFreezeRecallAsync(sessB, RecallFactory, nowUtc: t0.AddMinutes(1));
        Assert.False(resB.EpochLinked);
        Assert.Equal(1, resB.Epoch);
        Assert.NotEqual(resA.RootSessionKey, resB.RootSessionKey);
        Assert.Equal(2, recallCalls);

        // Fresh user prompt containing C# XML doc comment `/// <summary>` -> MUST NOT falsely trigger compaction!
        ExtractedSessionInfo sessXmlDoc = SessionMemoryCache.ExtractSessionInfo(
            BuildMessages(systemPrompt, ("user", "Please refactor this method:\n/// <summary>\n/// Computes PnL.\n/// </summary>\npublic decimal Calc() => 0m;")));
        Assert.False(sessXmlDoc.HasCompactionMarker);
        FrozenRecallResult resXmlDoc = await cache.GetOrFreezeRecallAsync(sessXmlDoc, RecallFactory, nowUtc: t0.AddMinutes(2));
        Assert.False(resXmlDoc.EpochLinked);
        Assert.Equal(1, resXmlDoc.Epoch);
        Assert.NotEqual(resA.RootSessionKey, resXmlDoc.RootSessionKey);
        Assert.Equal(3, recallCalls);

        // Compaction marker arriving AFTER the 30-min link window -> MUST NOT link stale session!
        ExtractedSessionInfo sessExpired = SessionMemoryCache.ExtractSessionInfo(
            BuildMessages(systemPrompt, ("user", "<conversation-checkpoint>\nOld checkpoint\n</conversation-checkpoint>")));
        Assert.True(sessExpired.HasCompactionMarker);
        FrozenRecallResult resExpired = await cache.GetOrFreezeRecallAsync(sessExpired, RecallFactory, nowUtc: t0.AddMinutes(45));
        Assert.False(resExpired.EpochLinked);
        Assert.Equal(1, resExpired.Epoch);
        Assert.Equal(sessExpired.SessionKey, resExpired.RootSessionKey);
        Assert.Equal(4, recallCalls);
        Assert.Equal(0, cache.LinkedEpochsCount);
    }

    // =========================================================================
    // 2. Lossless Archive: Zero Mutation, Delta-Dedup, 64 KB Cap, Persistence, Path Safety
    // =========================================================================

    [Fact]
    public void SessionArchiveStore_DoesNotMutateMessages_DedupesDeltas_Bounds64KB_AndReloadsFromDisk()
    {
        var archive = new SessionArchiveStore(_storePath);
        const string rootKey = "a1b2c3d4e5f6999988887777";

        string hugeToolOutput = "HEADER_START_" + new string('X', 90_000) + "_TAIL_MARKER_999";
        JsonArray reqTurn1 = new()
        {
            new JsonObject { ["role"] = "system", ["content"] = "System instructions" },
            new JsonObject { ["role"] = "user", ["content"] = "Check build error in src/Engine.cs" },
            new JsonObject
            {
                ["role"] = "tool",
                ["name"] = "bash",
                ["tool_call_id"] = "call_001",
                ["content"] = hugeToolOutput
            }
        };

        string snapshotBefore = reqTurn1.ToJsonString();
        int appended1 = archive.ArchiveExchange(
            rootSessionKey: rootKey,
            epochSessionKey: rootKey,
            epoch: 1,
            requestMessages: reqTurn1,
            assistantText: "Found CS0103 in src/Engine.cs.",
            assistantToolNames: ["read"],
            assistantToolArgs: "{\"path\":\"src/Engine.cs\"}");
        string snapshotAfter = reqTurn1.ToJsonString();

        // Zero mutation of active request messages (KV prefix cache invariant!)
        Assert.Equal(snapshotBefore, snapshotAfter);
        Assert.Equal(3, appended1); // user + tool + assistant (system skipped)

        // Turn 2 echoes Turn 1 messages + previous assistant + adds 1 new tool output
        JsonArray reqTurn2 = new()
        {
            new JsonObject { ["role"] = "system", ["content"] = "System instructions" },
            new JsonObject { ["role"] = "user", ["content"] = "Check build error in src/Engine.cs" },
            new JsonObject
            {
                ["role"] = "tool",
                ["name"] = "bash",
                ["tool_call_id"] = "call_001",
                ["content"] = hugeToolOutput
            },
            new JsonObject
            {
                ["role"] = "assistant",
                ["content"] = "Found CS0103 in src/Engine.cs.",
                ["tool_calls"] = new JsonArray
                {
                    new JsonObject
                    {
                        ["id"] = "call_002",
                        ["type"] = "function",
                        ["function"] = new JsonObject
                        {
                            ["name"] = "read",
                            ["arguments"] = "{\"path\":\"src/Engine.cs\"}"
                        }
                    }
                }
            },
            new JsonObject
            {
                ["role"] = "tool",
                ["name"] = "read",
                ["tool_call_id"] = "call_002",
                ["content"] = "line 42: return ComputeDelta();"
            }
        };

        int appended2 = archive.ArchiveExchange(
            rootSessionKey: rootKey,
            epochSessionKey: rootKey,
            epoch: 1,
            requestMessages: reqTurn2,
            assistantText: "Patching src/Engine.cs now.",
            assistantToolNames: ["edit"],
            assistantToolArgs: "{\"file\":\"src/Engine.cs\"}");

        // Only the new tool result + new assistant response are appended (delta-deduped!)
        Assert.Equal(2, appended2);
        Assert.Equal(5, archive.TurnsArchived);

        // Verify persisted JSONL file bounds the 90 KB tool message to <= 64 KB while preserving head + tail
        string jsonlPath = Path.Combine(archive.SessionsDirectory, "a1b2c3d4e5f6.jsonl");
        Assert.True(File.Exists(jsonlPath));
        string[] lines = File.ReadAllLines(jsonlPath);
        Assert.Equal(5, lines.Length);

        ArchivedTurnRecord? toolRec = JsonSerializer.Deserialize<ArchivedTurnRecord>(lines[1]);
        Assert.NotNull(toolRec);
        Assert.True(toolRec.Content.Length <= SessionArchiveStore.MaxMessageChars);
        Assert.StartsWith("HEADER_START_", toolRec.Content, StringComparison.Ordinal);
        Assert.EndsWith("_TAIL_MARKER_999", toolRec.Content, StringComparison.Ordinal);
        Assert.Contains("truncated", toolRec.Content, StringComparison.OrdinalIgnoreCase);

        // Verify fresh instance reloads sessions & turns cleanly from disk
        var reloaded = new SessionArchiveStore(_storePath);
        Assert.Equal(1, reloaded.SessionsArchived);
        Assert.Equal(5, reloaded.TurnsArchived);
        string turn2Out = reloaded.GetTurn(2, "a1b2c3d4e5f6");
        Assert.Contains("HEADER_START_", turn2Out);
        Assert.Contains("_TAIL_MARKER_999", turn2Out);
    }

    [Theory]
    [InlineData("")]
    [InlineData("   ")]
    [InlineData("abc")]
    [InlineData("../etc/passwd")]
    [InlineData("..\\windows\\win.ini")]
    [InlineData("a1b2c3d4/evil")]
    [InlineData("a1b2c3d4\\evil")]
    [InlineData("a1b2c3d4.jsonl")]
    [InlineData("a1b2c3d4..ef")]
    [InlineData("a1b2c3 d4e5f6")]
    public void SessionArchiveStore_RejectsPathTraversalAndMalformedSessionIds(string maliciousId)
    {
        Assert.False(SessionArchiveStore.TryValidateSessionId(maliciousId, out _));

        var archive = new SessionArchiveStore(_storePath);
        if (!string.IsNullOrWhiteSpace(maliciousId))
        {
            Assert.Throws<ArgumentException>(() => archive.SearchHistory("error", sessionId: maliciousId));
            Assert.Throws<ArgumentException>(() => archive.GetTurn(1, sessionId: maliciousId));
            Assert.Throws<ArgumentException>(() => archive.GetSessionSummary(sessionId: maliciousId));
        }
    }

    // =========================================================================
    // 3. Cross-Epoch Hybrid Search, Summary, Listing & Hard 4,000-Char Output Cap
    // =========================================================================

    [Fact]
    public void SessionArchiveStore_CrossEpochSearch_Summary_Listing_AndStrict4000CharCap()
    {
        var archive = new SessionArchiveStore(_storePath);
        const string rootA = "aaaa111122223333";
        const string ep2Key = "bbbb444455556666";
        const string rootB = "cccc777788889999";

        // Epoch 1 of Session A: records a build error in OrderBook.cs
        archive.ArchiveExchange(
            rootSessionKey: rootA,
            epochSessionKey: rootA,
            epoch: 1,
            requestMessages: new JsonArray
            {
                new JsonObject { ["role"] = "user", ["content"] = "Debug OrderBook.cs crossed bid bug" },
                new JsonObject
                {
                    ["role"] = "tool",
                    ["name"] = "bash",
                    ["tool_call_id"] = "tc_err",
                    ["content"] = "ERROR: src/OrderBook.cs(118): error CS8602: Dereference of null reference in PruneCrossedLevels; exit code 1"
                }
            },
            assistantText: "Identified null guard gap in PruneCrossedLevels.",
            assistantToolNames: ["edit"],
            assistantToolArgs: "{\"file\":\"src/OrderBook.cs\"}");

        // Epoch 2 of Session A (post-compaction linked to rootA!)
        archive.ArchiveExchange(
            rootSessionKey: rootA,
            epochSessionKey: ep2Key,
            epoch: 2,
            requestMessages: new JsonArray
            {
                new JsonObject { ["role"] = "user", ["content"] = "<conversation-checkpoint><summary>Fixing OrderBook.cs</summary></conversation-checkpoint>" }
            },
            assistantText: "Continuing verification in epoch 2.",
            assistantToolNames: ["read"],
            assistantToolArgs: "{\"file\":\"src/OrderBook.cs\"}");

        // Populate 20 large turns in Session B to stress the 4,000-char output cap across all tools
        for (int i = 1; i <= 20; i++)
        {
            string blob = $"Turn {i} error CS0246 in src/Module{i}.cs " + new string((char)('a' + (i % 26)), 3500);
            archive.ArchiveExchange(
                rootSessionKey: rootB,
                epochSessionKey: rootB,
                epoch: 1,
                requestMessages: new JsonArray
                {
                    new JsonObject { ["role"] = "user", ["content"] = $"Inspect module {i} error CS0246 in src/Module{i}.cs" },
                    new JsonObject { ["role"] = "tool", ["name"] = "bash", ["tool_call_id"] = $"tc_{i}", ["content"] = blob }
                },
                assistantText: $"Reviewed src/Module{i}.cs ({new string('z', 1000)})",
                assistantToolNames: ["bash"],
                assistantToolArgs: null);
        }

        // Cross-epoch hybrid search on Session A finds Epoch 1 CS8602 error & respects tool_filter
        string searchHit = archive.SearchHistory("PruneCrossedLevels CS8602 OrderBook.cs", sessionId: "aaaa11112222", topK: 5, toolFilter: "bash");
        Assert.Contains("CS8602", searchHit);
        Assert.Contains("OrderBook.cs", searchHit);
        Assert.Contains("Ep 1", searchHit);
        Assert.True(searchHit.Length <= SessionArchiveStore.MaxOutputChars);

        // Summary reflects 2 epochs, compaction count, files touched, and error record
        string summaryA = archive.GetSessionSummary("aaaa11112222");
        Assert.Contains("Epochs: 2 (compactions: 1)", summaryA);
        Assert.Contains("Errors: 1", summaryA);
        Assert.Contains("src/OrderBook.cs", summaryA);
        Assert.True(summaryA.Length <= SessionArchiveStore.MaxOutputChars);

        // ListSessions shows both sessions
        string listed = archive.ListSessions(limit: 10);
        Assert.Contains("aaaa11112222", listed);
        Assert.Contains("cccc77778888", listed);
        Assert.True(listed.Length <= SessionArchiveStore.MaxOutputChars);

        // Stress cap check on Session B (most recent default session when sessionId omitted)
        string bigSearch = archive.SearchHistory("CS0246 Module", sessionId: null, topK: 15);
        string bigTurn = archive.GetTurn(2, sessionId: null, maxChars: 99_999);
        string bigSummary = archive.GetSessionSummary(sessionId: null);
        Assert.True(bigSearch.Length <= SessionArchiveStore.MaxOutputChars);
        Assert.True(bigTurn.Length <= SessionArchiveStore.MaxOutputChars);
        Assert.True(bigSummary.Length <= SessionArchiveStore.MaxOutputChars);
    }

    // =========================================================================
    // 4. JSON-RPC 2.0 Streamable-HTTP MCP Endpoint Protocol Compliance
    // =========================================================================

    [Fact]
    public void McpEndpointHandler_HandlesFullLifecycle_Tools_Cap_AndErrors()
    {
        var archive = new SessionArchiveStore(_storePath);
        archive.ArchiveExchange(
            rootSessionKey: "deadbeef12345678",
            epochSessionKey: "deadbeef12345678",
            epoch: 1,
            requestMessages: new JsonArray
            {
                new JsonObject { ["role"] = "user", ["content"] = "Investigate Vulkan RADV TDR timeout in src/vk_runtime.cpp" },
                new JsonObject
                {
                    ["role"] = "tool",
                    ["name"] = "bash",
                    ["tool_call_id"] = "tc_vk",
                    ["content"] = "ERROR: amdgpu GPU reset detected in src/vk_runtime.cpp during B=1024 prefill; " + new string('W', 6000)
                }
            },
            assistantText: "Confirmed 10-layer multi-CB splitting resolves the RADV TDR.",
            assistantToolNames: ["read"],
            assistantToolArgs: null);

        var mcp = new McpEndpointHandler(archive);

        // 1. initialize (protocolVersion negotiation)
        McpHttpResult initRes = mcp.HandlePostJson("""
            {"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"opencode","version":"2.4.5"}}}
            """);
        Assert.Equal(200, initRes.StatusCode);
        Assert.Equal("2025-03-26", initRes.ProtocolVersion);
        JsonObject initJson = JsonNode.Parse(initRes.JsonBody!)!.AsObject();
        Assert.Equal("glacier-memex", initJson["result"]!["serverInfo"]!["name"]!.GetValue<string>());
        Assert.Equal("1.5.0", initJson["result"]!["serverInfo"]!["version"]!.GetValue<string>());

        // 2. notifications/initialized -> 202 Accepted, empty body
        McpHttpResult notifRes = mcp.HandlePostJson("""{"jsonrpc":"2.0","method":"notifications/initialized"}""");
        Assert.Equal(202, notifRes.StatusCode);
        Assert.Null(notifRes.JsonBody);

        // 3. ping -> 200 OK
        McpHttpResult pingRes = mcp.HandlePostJson("""{"jsonrpc":"2.0","id":"p1","method":"ping"}""");
        Assert.Equal(200, pingRes.StatusCode);
        Assert.NotNull(JsonNode.Parse(pingRes.JsonBody!)!["result"]);

        // 4. tools/list -> all 4 pull tools advertised
        McpHttpResult listRes = mcp.HandlePostJson("""{"jsonrpc":"2.0","id":2,"method":"tools/list"}""");
        Assert.Equal(200, listRes.StatusCode);
        JsonArray tools = JsonNode.Parse(listRes.JsonBody!)!["result"]!["tools"]!.AsArray();
        string[] toolNames = tools.Select(t => t!["name"]!.GetValue<string>()).ToArray();
        Assert.Equal(4, toolNames.Length);
        Assert.Contains("search_history", toolNames);
        Assert.Contains("get_turn", toolNames);
        Assert.Contains("get_session_summary", toolNames);
        Assert.Contains("list_sessions", toolNames);

        // 5. tools/call for all 4 tools + <= 4,000-char enforcement
        McpHttpResult callSearch = mcp.HandlePostJson("""
            {"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"search_history","arguments":{"query":"vk_runtime.cpp RADV TDR"}}}
            """);
        Assert.Equal(200, callSearch.StatusCode);
        string searchText = ExtractToolText(callSearch.JsonBody!);
        Assert.Contains("vk_runtime.cpp", searchText);
        Assert.True(searchText.Length <= SessionArchiveStore.MaxOutputChars);

        McpHttpResult callTurn = mcp.HandlePostJson("""
            {"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"get_turn","arguments":{"turn_number":2,"max_chars":9000}}}
            """);
        string turnText = ExtractToolText(callTurn.JsonBody!);
        Assert.Contains("amdgpu GPU reset", turnText);
        Assert.True(turnText.Length <= SessionArchiveStore.MaxOutputChars);

        McpHttpResult callSummary = mcp.HandlePostJson("""
            {"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"get_session_summary","arguments":{}}}
            """);
        string summaryText = ExtractToolText(callSummary.JsonBody!);
        Assert.Contains("deadbeef1234", summaryText);
        Assert.True(summaryText.Length <= SessionArchiveStore.MaxOutputChars);

        McpHttpResult callSessions = mcp.HandlePostJson("""
            {"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"list_sessions","arguments":{"limit":5}}}
            """);
        string sessionsText = ExtractToolText(callSessions.JsonBody!);
        Assert.Contains("deadbeef1234", sessionsText);
        Assert.Equal(4, mcp.TotalCalls);

        // 6. Error handling: parse error (-32700), invalid request (-32600), unknown method (-32601), invalid params / path traversal (-32602)
        McpHttpResult parseErr = mcp.HandlePostJson("{not valid json");
        Assert.Equal(400, parseErr.StatusCode);
        Assert.Equal(-32700, JsonNode.Parse(parseErr.JsonBody!)!["error"]!["code"]!.GetValue<int>());

        McpHttpResult badReq = mcp.HandlePostJson("""{"jsonrpc":"1.0","id":7,"method":"ping"}""");
        Assert.Equal(400, badReq.StatusCode);
        Assert.Equal(-32600, JsonNode.Parse(badReq.JsonBody!)!["error"]!["code"]!.GetValue<int>());

        McpHttpResult unknownMethod = mcp.HandlePostJson("""{"jsonrpc":"2.0","id":8,"method":"resources/list"}""");
        Assert.Equal(200, unknownMethod.StatusCode);
        Assert.Equal(-32601, JsonNode.Parse(unknownMethod.JsonBody!)!["error"]!["code"]!.GetValue<int>());

        McpHttpResult traversalErr = mcp.HandlePostJson("""
            {"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"get_turn","arguments":{"turn_number":1,"session_id":"../../etc/passwd"}}}
            """);
        Assert.Equal(200, traversalErr.StatusCode);
        Assert.Equal(-32602, JsonNode.Parse(traversalErr.JsonBody!)!["error"]!["code"]!.GetValue<int>());

        McpHttpResult badTool = mcp.HandlePostJson("""
            {"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"delete_everything","arguments":{}}}
            """);
        Assert.Equal(200, badTool.StatusCode);
        Assert.Equal(-32602, JsonNode.Parse(badTool.JsonBody!)!["error"]!["code"]!.GetValue<int>());
    }

    [Fact]
    public void SessionArchiveStore_PersistsUtf8JsonlWithoutBom()
    {
        var archive = new SessionArchiveStore(_storePath);
        archive.ArchiveExchange(
            rootSessionKey: "bomtest123456789",
            epochSessionKey: "bomtest123456789",
            epoch: 1,
            requestMessages: new JsonArray
            {
                new JsonObject { ["role"] = "user", ["content"] = "Check UTF-8 BOM handling in JSONL archive." }
            },
            assistantText: "Verified BOM-free UTF-8 JSONL persistence.",
            assistantToolNames: [],
            assistantToolArgs: null);

        string[] files = Directory.GetFiles(archive.SessionsDirectory, "bomtest12345*.jsonl");
        Assert.Single(files);

        byte[] bytes = File.ReadAllBytes(files[0]);
        Assert.True(bytes.Length >= 3);
        Assert.False(bytes[0] == 0xEF && bytes[1] == 0xBB && bytes[2] == 0xBF);
        Assert.Equal((byte)'{', bytes[0]);

        var reloaded = new SessionArchiveStore(_storePath);
        Assert.Equal(2, reloaded.TurnsArchived);
    }

    [Fact]
    public void SessionArchiveStore_ErrorHeuristic_IgnoresZeroFailuresAndDetectsRealErrors()
    {
        var archive = new SessionArchiveStore(_storePath);
        archive.ArchiveExchange(
            rootSessionKey: "errheur123456789",
            epochSessionKey: "errheur123456789",
            epoch: 1,
            requestMessages: new JsonArray
            {
                new JsonObject { ["role"] = "user", ["content"] = "Run dotnet test" },
                new JsonObject
                {
                    ["role"] = "tool",
                    ["name"] = "shell",
                    ["tool_call_id"] = "tc_ok_1",
                    ["content"] = "Passed!  - Failed:     0, Passed:     6, Skipped:     0, Total:     6, Duration: 20 ms"
                },
                new JsonObject
                {
                    ["role"] = "tool",
                    ["name"] = "shell",
                    ["tool_call_id"] = "tc_ok_2",
                    ["content"] = "0 failed, 147 passed in 3.2s"
                }
            },
            assistantText: "All tests passed cleanly.",
            assistantToolNames: [],
            assistantToolArgs: null);

        string cleanSummary = archive.GetSessionSummary("errheur123456789");
        Assert.Contains("Errors: 0", cleanSummary);

        archive.ArchiveExchange(
            rootSessionKey: "errheur123456789",
            epochSessionKey: "errheur123456789",
            epoch: 1,
            requestMessages: new JsonArray
            {
                new JsonObject { ["role"] = "user", ["content"] = "Check failure modes" },
                new JsonObject
                {
                    ["role"] = "tool",
                    ["name"] = "shell",
                    ["tool_call_id"] = "tc_err_1",
                    ["content"] = "Failed!  - Failed:     1, Passed:   146, Skipped:     0, Total:   147"
                },
                new JsonObject
                {
                    ["role"] = "tool",
                    ["name"] = "shell",
                    ["tool_call_id"] = "tc_err_2",
                    ["content"] = "MSBUILD : error MSB1009: Project file does not exist.\nExit code: 1"
                },
                new JsonObject
                {
                    ["role"] = "tool",
                    ["name"] = "shell",
                    ["tool_call_id"] = "tc_err_3",
                    ["content"] = "Invoke-WebRequest: No connection could be made because the target machine actively refused it.\nExit code: 1"
                }
            },
            assistantText: "Captured 3 real errors.",
            assistantToolNames: [],
            assistantToolArgs: null);

        string errSummary = archive.GetSessionSummary("errheur123456789");
        Assert.Contains("Errors: 3", errSummary);
    }

    [Fact]
    public void SessionArchiveStore_ResolvesToolNameFromToolCallId_AcrossTurnsAndReload_AndSupportsToolFilter()
    {
        var archive = new SessionArchiveStore(_storePath);
        const string rootKey = "toolmap123456789";

        // Turn 1: streamed assistant turn invokes 'shell' (OpenCode will echo id=call_sh_1 on Turn 2)
        archive.ArchiveExchange(
            rootSessionKey: rootKey,
            epochSessionKey: rootKey,
            epoch: 1,
            requestMessages: new JsonArray
            {
                new JsonObject { ["role"] = "user", ["content"] = "Run Release build for Glacier.MemEx" }
            },
            assistantText: "Running dotnet build.",
            assistantToolNames: ["shell"],
            assistantToolArgs: "{\"command\":\"dotnet build -c Release\"}");

        // Turn 2: OpenCode echoes assistant tool_calls (skipped by LastAssistantSig) + role:"tool" WITHOUT "name"
        archive.ArchiveExchange(
            rootSessionKey: rootKey,
            epochSessionKey: rootKey,
            epoch: 1,
            requestMessages: new JsonArray
            {
                new JsonObject { ["role"] = "user", ["content"] = "Run Release build for Glacier.MemEx" },
                new JsonObject
                {
                    ["role"] = "assistant",
                    ["content"] = "Running dotnet build.",
                    ["tool_calls"] = new JsonArray
                    {
                        new JsonObject
                        {
                            ["id"] = "call_sh_1",
                            ["type"] = "function",
                            ["function"] = new JsonObject
                            {
                                ["name"] = "shell",
                                ["arguments"] = "{\"command\":\"dotnet build -c Release\"}"
                            }
                        }
                    }
                },
                new JsonObject
                {
                    ["role"] = "tool",
                    ["tool_call_id"] = "call_sh_1",
                    ["content"] = "src/Gateway.cs(42,10): error CS1501: UniqueCompileMarker77\nBuild FAILED.\nExit code: 1"
                }
            },
            assistantText: "Build failed with CS1501.",
            assistantToolNames: [],
            assistantToolArgs: null);

        // Turn 3: Archive an assistant tool_call (not skipped) whose matching tool result arrives ONLY after reload
        archive.ArchiveExchange(
            rootSessionKey: rootKey,
            epochSessionKey: rootKey,
            epoch: 1,
            requestMessages: new JsonArray
            {
                new JsonObject
                {
                    ["role"] = "assistant",
                    ["content"] = "Checking another build target.",
                    ["tool_calls"] = new JsonArray
                    {
                        new JsonObject
                        {
                            ["id"] = "call_sh_after_reload",
                            ["type"] = "function",
                            ["function"] = new JsonObject
                            {
                                ["name"] = "shell",
                                ["arguments"] = "{\"command\":\"dotnet test\"}"
                            }
                        }
                    }
                }
            },
            assistantText: string.Empty,
            assistantToolNames: [],
            assistantToolArgs: null);

        // Search by toolFilter="shell" MUST match the nameless OpenAI role:"tool" turn!
        string liveSearch = archive.SearchHistory("UniqueCompileMarker77", sessionId: rootKey, topK: 5, toolFilter: "shell");
        Assert.Contains("tool/shell [ERR]", liveSearch);
        Assert.Contains("UniqueCompileMarker77", liveSearch);

        // Reload from disk and verify BOTH existing resolved tool_name AND rehydrated tool_call_id map
        var reloaded = new SessionArchiveStore(_storePath);
        string reloadedSearch = reloaded.SearchHistory("UniqueCompileMarker77", sessionId: rootKey, topK: 5, toolFilter: "shell");
        Assert.Contains("tool/shell [ERR]", reloadedSearch);

        reloaded.ArchiveExchange(
            rootSessionKey: rootKey,
            epochSessionKey: rootKey,
            epoch: 1,
            requestMessages: new JsonArray
            {
                new JsonObject
                {
                    ["role"] = "tool",
                    ["tool_call_id"] = "call_sh_after_reload",
                    ["content"] = "Passed! - Failed: 0, Passed: 42, PostReloadShellToken99"
                }
            },
            assistantText: "All tests green.",
            assistantToolNames: [],
            assistantToolArgs: null);

        string postReloadSearch = reloaded.SearchHistory("PostReloadShellToken99", sessionId: rootKey, topK: 5, toolFilter: "shell");
        Assert.Contains("tool/shell", postReloadSearch);
        Assert.DoesNotContain("[ERR]", postReloadSearch);
    }

    [Fact]
    public void SessionArchiveStore_ErrorHeuristic_SkipsReadOnlyCodeInspectionOutputs_AndFlagsRealToolErrors()
    {
        var archive = new SessionArchiveStore(_storePath);
        const string rootKey = "roerr12345678900";

        // 1. Read-only tool outputs containing Exception / ERROR: code keywords MUST NOT flag is_error
        archive.ArchiveExchange(
            rootSessionKey: rootKey,
            epochSessionKey: rootKey,
            epoch: 1,
            requestMessages: new JsonArray
            {
                new JsonObject { ["role"] = "user", ["content"] = "Inspect exception handlers across repo" },
                new JsonObject
                {
                    ["role"] = "assistant",
                    ["content"] = "Reading files.",
                    ["tool_calls"] = new JsonArray
                    {
                        new JsonObject
                        {
                            ["id"] = "tc_read_1",
                            ["type"] = "function",
                            ["function"] = new JsonObject { ["name"] = "read", ["arguments"] = "{\"path\":\"Service.cs\"}" }
                        },
                        new JsonObject
                        {
                            ["id"] = "tc_glob_1",
                            ["type"] = "function",
                            ["function"] = new JsonObject { ["name"] = "glob", ["arguments"] = "{\"pattern\":\"*Exception*.cs\"}" }
                        },
                        new JsonObject
                        {
                            ["id"] = "tc_grep_1",
                            ["type"] = "function",
                            ["function"] = new JsonObject { ["name"] = "grep", ["arguments"] = "{\"pattern\":\"ERROR:\"}" }
                        }
                    }
                },
                new JsonObject
                {
                    ["role"] = "tool",
                    ["tool_call_id"] = "tc_read_1",
                    ["content"] = "Read file Service.cs, lines 1-40\n12: catch (NullReferenceException ex)\n13: { logger.Log(\"ERROR: fallback\"); }"
                },
                new JsonObject
                {
                    ["role"] = "tool",
                    ["tool_call_id"] = "tc_glob_1",
                    ["content"] = "src/Errors/NullReferenceExceptionHelper.cs\nsrc/Errors/FatalErrorHandler.cs"
                },
                new JsonObject
                {
                    ["role"] = "tool",
                    ["tool_call_id"] = "tc_grep_1",
                    ["content"] = "src/Parser.cs:88: // ERROR: malformed header throws InvalidOperationException"
                },
                // Even if tool_name is unknown/unmapped, Read file / <file> prefix must not false-positive
                new JsonObject
                {
                    ["role"] = "tool",
                    ["tool_call_id"] = "tc_unmapped_read",
                    ["content"] = "<file>\n1: throw new Exception(\"ERROR: boom\");\n</file>"
                }
            },
            assistantText: "Finished read-only inspection.",
            assistantToolNames: [],
            assistantToolArgs: null);

        string cleanSummary = archive.GetSessionSummary(rootKey);
        Assert.Contains("Errors: 0", cleanSummary);

        // 2. Real shell, edit, and read-not-found errors MUST flag is_error=true
        archive.ArchiveExchange(
            rootSessionKey: rootKey,
            epochSessionKey: rootKey,
            epoch: 1,
            requestMessages: new JsonArray
            {
                new JsonObject
                {
                    ["role"] = "assistant",
                    ["content"] = "Editing and building.",
                    ["tool_calls"] = new JsonArray
                    {
                        new JsonObject
                        {
                            ["id"] = "tc_shell_err",
                            ["type"] = "function",
                            ["function"] = new JsonObject { ["name"] = "shell", ["arguments"] = "{\"command\":\"dotnet build\"}" }
                        },
                        new JsonObject
                        {
                            ["id"] = "tc_edit_err",
                            ["type"] = "function",
                            ["function"] = new JsonObject { ["name"] = "edit", ["arguments"] = "{\"file\":\"Service.cs\"}" }
                        },
                        new JsonObject
                        {
                            ["id"] = "tc_read_err",
                            ["type"] = "function",
                            ["function"] = new JsonObject { ["name"] = "read", ["arguments"] = "{\"path\":\"Missing.cs\"}" }
                        }
                    }
                },
                new JsonObject
                {
                    ["role"] = "tool",
                    ["tool_call_id"] = "tc_shell_err",
                    ["content"] = "Build FAILED.\nService.cs(10,5): error CS0103: The name 'foo' does not exist\nExit code: 1"
                },
                new JsonObject
                {
                    ["role"] = "tool",
                    ["tool_call_id"] = "tc_edit_err",
                    ["content"] = "Error: oldString not found in file Service.cs"
                },
                new JsonObject
                {
                    ["role"] = "tool",
                    ["tool_call_id"] = "tc_read_err",
                    ["content"] = "Error: File not found: Missing.cs"
                }
            },
            assistantText: "Encountered 3 genuine tool errors.",
            assistantToolNames: [],
            assistantToolArgs: null);

        string errSummary = archive.GetSessionSummary(rootKey);
        Assert.Contains("Errors: 3", errSummary);

        // 3. Regression: numbered first line from explicit non-read-only tool ('shell') MUST still flag is_error=true
        Assert.True(SessionArchiveStore.LooksLikeError("1: Running tests\nBuild FAILED.\nExit code: 1", "shell"));
        Assert.True(SessionArchiveStore.LooksLikeError("1| dotnet test\nFailed! - Failed: 1", "bash"));
        Assert.False(SessionArchiveStore.LooksLikeError("1: catch (NullReferenceException ex) { }", "read"));
        Assert.False(SessionArchiveStore.LooksLikeError("1: catch (NullReferenceException ex) { }", null));
    }

    private static JsonArray BuildMessages(string systemPrompt, params (string Role, string Content)[] turns)
    {
        var arr = new JsonArray
        {
            new JsonObject { ["role"] = "system", ["content"] = systemPrompt }
        };
        foreach (var (role, content) in turns)
        {
            arr.Add(new JsonObject { ["role"] = role, ["content"] = content });
        }
        return arr;
    }

    private static string ExtractToolText(string rawJson)
    {
        JsonObject root = JsonNode.Parse(rawJson)!.AsObject();
        Assert.False(root["result"]!["isError"]!.GetValue<bool>());
        return root["result"]!["content"]!.AsArray()[0]!["text"]!.GetValue<string>();
    }
}
