using Glacier.MemEx;
using Glacier.MemEx.Models;

Console.WriteLine("=== Glacier.MemEx Offline Episodic Memory Demo ===");

using var engine = new MemExEngine(new MemExOptions
{
    MaxPromptTokens = 512,
    CoarseCandidateLimit = 64,
    FoldDeepSubtrees = true,
    EnableNpuEmbeddings = false // Uses offline 384-dim FastHashEmbeddingModel
});

await engine.StoreTraceAsync(new EpisodicTrace
{
    Id = "trace-gateway",
    Content = "ServiceA publishes order events to the Redis stream.",
    Breadcrumbs = ["Architecture", "Messaging"],
    Entities = ["ServiceA", "Redis"],
    BaseImportance = 2.0f
});

await engine.StoreTraceAsync(new EpisodicTrace
{
    Id = "trace-lag",
    Content = "Redis consumer lag triggered downstream checkout timeouts.",
    Breadcrumbs = ["Incidents", "Latency"],
    Entities = ["Redis", "Timeout"],
    BaseImportance = 2.6f
});

await engine.StoreTraceAsync(new EpisodicTrace
{
    Id = "trace-auth",
    Content = "AuthService rotates signing keys every 24 hours.",
    Breadcrumbs = ["Security", "Auth"],
    Entities = ["AuthService", "JWKS"],
    BaseImportance = 1.5f
});

MemoryQueryResult result = await engine.QueryAsync(
    queryText: "investigating latency spikes from ServiceA",
    queryEntities: ["ServiceA"],
    maxTokens: 256);

Console.WriteLine($"[Query] Selected {result.SelectedTraces.Count} traces within 256-token budget ({result.TotalTokens} tokens):");
Console.WriteLine(result.FormattedContext);

IReadOnlyList<EpisodicTrace> candidates = engine.ExportConsolidationCandidates(maxCount: 8, minAccessCount: 1);
int pruned = engine.PruneTraces(["trace-auth"]);
Console.WriteLine($"[Lifecycle] Consolidation candidates={candidates.Count}, pruned={pruned}, remaining={engine.Count}");
