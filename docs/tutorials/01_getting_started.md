# Tutorial 01: Getting Started with Glacier.MemEx

Store episodic agent memories in `.NET 10`, rank them across temporal decay, vector recall, and entity graph activation, and pack the top subset into a strict token budget.

## What You Build

You initialize `MemExEngine` in offline mode (`FastHashEmbeddingModel`), record two linked incident traces, query them under a `256`-token limit, and export or prune memories.

## Step 1: Create the Project

```powershell
dotnet new console -n MemExQuickstart
cd MemExQuickstart
dotnet add package Glacier.MemEx
```

## Step 2: Store, Query, and Prune Episodic Traces

Replace `Program.cs` with the following self-contained example:

```csharp
using Glacier.MemEx;
using Glacier.MemEx.Models;

using var engine = new MemExEngine(new MemExOptions
{
    MaxPromptTokens = 512,
    CoarseCandidateLimit = 64,
    FoldDeepSubtrees = true,
    EnableNpuEmbeddings = false // Offline 384-dim FastHashEmbeddingModel
});

await engine.StoreTraceAsync(new EpisodicTrace
{
    Id = "bridge",
    Content = "ServiceA publishes telemetry events to the Redis stream.",
    Breadcrumbs = ["Architecture", "Messaging"],
    Entities = ["ServiceA", "Redis"],
    BaseImportance = 2.0f
});

await engine.StoreTraceAsync(new EpisodicTrace
{
    Id = "hop2",
    Content = "Redis consumer lag triggered downstream request timeouts.",
    Breadcrumbs = ["Incidents", "Latency"],
    Entities = ["Redis", "Timeout"],
    BaseImportance = 2.5f
});

MemoryQueryResult result = await engine.QueryAsync(
    queryText: "investigating latency spikes",
    queryEntities: ["ServiceA"],
    maxTokens: 256);

Console.WriteLine($"Selected {result.SelectedTraces.Count} traces ({result.TotalTokens} tokens):");
Console.WriteLine(result.FormattedContext);

// Export hot traces for sleep consolidation or prune stale records
IReadOnlyList<EpisodicTrace> candidates = engine.ExportConsolidationCandidates(maxCount: 16, minAccessCount: 1);
int removed = engine.PruneTraces(["bridge"]);
Console.WriteLine($"Consolidation candidates: {candidates.Count}, pruned: {removed}");
```

## Step 3: Run the Program (or Start the Gateway Proxy)

```powershell
dotnet run -c Release
```

To run the built-in offline multi-trace sample directly from the repository:

```powershell
dotnet run --project samples/Glacier.MemEx.Demo/Glacier.MemEx.Demo.csproj -c Release
```

To add Turn-1 frozen memory recall, idle sleep consolidation, and `POST /mcp` session archiving in front of an OpenAI-compatible LLM server, start `Glacier.MemEx.Gateway`:

```powershell
dotnet run --project src/Glacier.MemEx.Gateway/Glacier.MemEx.Gateway.csproj -c Release -- --host 127.0.0.1 --port 8085 --upstream http://127.0.0.1:8086 --store ./memex_store.jsonl
```

## Next Steps

- Read the [User Manual](../manual.md) for all `MemExOptions` defaults, `StreamingToolCallSanitizer`, Gateway flags, and Pattern B+ symbolic verification.
- Read [MCP Server Setup](../mcp.md) to wire `POST /mcp` session archive tools (`search_history`, `get_turn`, `get_session_summary`, `list_sessions`).
- Review [Architecture](../architecture.md) for ACT-R decay math, Hadamard 1-bit + FP32 two-tier recall, and 0/1 knapsack packing.
- Check [Benchmarks](../benchmarks.md) for Release latencies and live `Glacier.MemEx.Gateway` evaluations.
- Inspect the [Sample Demo Source](../../samples/Glacier.MemEx.Demo/Program.cs).
