namespace Glacier.MemEx.Tests;

using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.Http;
using System.Text;
using System.Text.Json.Nodes;
using System.Threading;
using System.Threading.Tasks;
using Glacier.MemEx.Gateway;
using Xunit;

public sealed class GatewayDreamConsolidationTests : IDisposable
{
    private readonly string _tempDir;
    private readonly string _storePath;

    public GatewayDreamConsolidationTests()
    {
        _tempDir = Path.Combine(Path.GetTempPath(), $"glacier_memex_dream_{Guid.NewGuid():N}");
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
        }
    }

    [Fact]
    public async Task CaptureTurnAsync_WithNoveltyGatingEnabled_FiltersRedundantBoilerplateTurns()
    {
        using var store = new MemExStore(
            _storePath,
            defaultMaxRecallTokens: 350,
            embeddingEndpoint: null,
            enableNoveltyGating: true,
            minConsolidationCompressionGain: 0.45);

        Assert.True(store.EnableNoveltyGating);

        // First routine status turn is novel against empty store
        StoredMemoryRecord? first = await store.CaptureTurnAsync(new TurnCaptureData(
            SessionId: "sess-001",
            TurnCount: 1,
            UserText: "Check worker heartbeat health status on Helsinki node",
            AssistantText: "HealthCheck worker-01 status=200 OK cpu=4.2% mem=312MB active_jobs=0",
            ToolNames: ["status"],
            RecentToolSummary: "status=200 OK"));
        Assert.NotNull(first);

        // Near-duplicate boilerplate turn with different turn number must be gated out!
        StoredMemoryRecord? redundant = await store.CaptureTurnAsync(new TurnCaptureData(
            SessionId: "sess-001",
            TurnCount: 2,
            UserText: "Check worker heartbeat health status on Helsinki node",
            AssistantText: "HealthCheck worker-01 status=200 OK cpu=4.2% mem=312MB active_jobs=0",
            ToolNames: ["status"],
            RecentToolSummary: "status=200 OK"));
        Assert.Null(redundant);

        // Genuinely novel architectural rule passes novelty gate
        StoredMemoryRecord? novel = await store.CaptureTurnAsync(new TurnCaptureData(
            SessionId: "sess-001",
            TurnCount: 3,
            UserText: "What is our invariant for DenseOrderBook delta updates?",
            AssistantText: "DenseOrderBook must prune phantom levels on OnBestBidAsk to eliminate crossed-book drift.",
            ToolNames: ["read_file"],
            RecentToolSummary: "verified DenseOrderBook.cs"));
        Assert.NotNull(novel);

        Assert.Equal(2, store.GetCounts().RawTotal);
    }

    [Fact]
    public async Task DreamConsolidator_FiltersRedundantTurnsAndSuppressesExistingDreams()
    {
        using var store = new MemExStore(
            _storePath,
            defaultMaxRecallTokens: 350,
            embeddingEndpoint: null,
            enableNoveltyGating: false,
            minConsolidationCompressionGain: 0.48);

        // 1. Seed an existing consolidated Dream memory
        const string knownRule = "Architectural law: Keep PostOnly Maker cap <= $0.82 to avoid pennies-in-front-of-steamroller skew.";
        await store.RememberAsync(knownRule, entities: ["PostOnly"], breadcrumbs: ["Dream", "Consolidated"], importance: 4.2f, kind: "dream");

        // 2. Seed raw unconsolidated traces:
        //    - Duplicate of the already-known Dream rule
        //    - 6 repetitive boilerplate heartbeat turns
        //    - 2 genuinely novel engineering facts
        await store.RememberAsync(knownRule, entities: ["PostOnly"], importance: 3.0f, kind: "raw");

        for (int i = 0; i < 6; i++)
        {
            await store.RememberAsync(
                $"[Telemetry] Worker heartbeat cycle #{i % 2}: status=200 OK queue_depth=0 latency_ms=1.1",
                entities: ["Telemetry"],
                importance: 2.0f,
                kind: "raw");
        }

        const string novelRule1 = "Bug fix: ClobJsonSpanParser must never skip best_bid/best_ask wire fields during delta updates.";
        const string novelRule2 = "Security policy: Run python scripts/security_check.py before every git commit or NuGet publish.";
        await store.RememberAsync(novelRule1, entities: ["ClobJsonSpanParser"], importance: 3.5f, kind: "raw");
        await store.RememberAsync(novelRule2, entities: ["security_check.py"], importance: 3.5f, kind: "raw");

        // Verify candidate filtering directly:
        // - Both novel rules retained
        // - Duplicate of existing dream suppressed
        // - 6 repetitive heartbeats collapsed to <= 2 representatives
        IReadOnlyList<StoredMemoryRecord> candidates = store.GetUnconsolidatedCandidatesByInformationGain(maxCount: 16);
        Assert.Contains(candidates, c => c.Content.Contains("ClobJsonSpanParser", StringComparison.Ordinal));
        Assert.Contains(candidates, c => c.Content.Contains("security_check.py", StringComparison.Ordinal));
        Assert.DoesNotContain(candidates, c => c.Content.Contains("pennies-in-front-of-steamroller", StringComparison.Ordinal));
        int heartbeatCount = 0;
        foreach (var c in candidates)
        {
            if (c.Content.Contains("Worker heartbeat cycle", StringComparison.Ordinal))
                heartbeatCount++;
        }
        Assert.True(heartbeatCount <= 2, $"Expected repetitive heartbeats collapsed to <= 2, got {heartbeatCount}");

        // 3. Run live DreamConsolidator cycle with mocked upstream LLM and inspect the exact prompt sent
        string? capturedUserPrompt = null;
        var handler = new CapturingMockHandler(body =>
        {
            JsonNode? root = JsonNode.Parse(body);
            capturedUserPrompt = root?["messages"]?[1]?["content"]?.GetValue<string>();
            return """
            {
              "choices": [{
                "message": {
                  "content": "[{\"content\":\"ClobJsonSpanParser must always process best_bid and best_ask wire fields.\",\"entities\":[\"ClobJsonSpanParser\"],\"breadcrumbs\":[\"Engineering\",\"Parsing\"],\"importance\":4.1}]"
                }
              }]
            }
            """;
        });

        using var http = new HttpClient(handler);
        var metrics = new MemExMetrics(_storePath, store);
        var consolidator = new DreamConsolidator(store, metrics, http, "http://mock-upstream", dreamIdleSeconds: 60);

        DreamCycleResult cycle = await consolidator.RunDreamCycleAsync(manualTrigger: true, CancellationToken.None);

        Assert.True(cycle.Ran, $"Expected dream cycle to run, got reason={cycle.Reason}");
        Assert.Equal(1, cycle.DreamsCreated);
        Assert.NotNull(capturedUserPrompt);
        Assert.Contains("ClobJsonSpanParser", capturedUserPrompt);
        Assert.Contains("security_check.py", capturedUserPrompt);
        // Raw section of prompt must NOT re-submit the already-known dream rule!
        int rawIdx = capturedUserPrompt!.IndexOf("Raw episodic traces to consolidate:", StringComparison.Ordinal);
        Assert.True(rawIdx >= 0);
        string rawSection = capturedUserPrompt[rawIdx..];
        Assert.DoesNotContain("pennies-in-front-of-steamroller", rawSection);
    }

    private sealed class CapturingMockHandler : HttpMessageHandler
    {
        private readonly Func<string, string> _responder;

        public CapturingMockHandler(Func<string, string> responder) => _responder = responder;

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            string reqBody = request.Content != null
                ? await request.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false)
                : string.Empty;
            string respJson = _responder(reqBody);
            return new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(respJson, Encoding.UTF8, "application/json")
            };
        }
    }
}
