# Glacier.MemEx

[![NuGet CI](https://github.com/ian-cowley/Glacier.MemEx/actions/workflows/publish-nuget.yml/badge.svg)](https://github.com/ian-cowley/Glacier.MemEx/actions/workflows/publish-nuget.yml)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![.NET 10](https://img.shields.io/badge/.NET-10.0-purple.svg)
![NativeAOT](https://img.shields.io/badge/NativeAOT-Compatible-brightgreen.svg)

`Glacier.MemEx` is an in-process episodic memory engine for .NET 10 AI agents. It stores interaction traces in memory and selects the highest-value context within a strict token budget by combining temporal decay, binary + FP32 vector recall, entity graph spreading activation, and 0/1 knapsack prompt packing.

---

## Install

```bash
dotnet add package Glacier.MemEx
```

Or build and test from source:

```bash
git clone https://github.com/ian-cowley/Glacier.MemEx.git
cd Glacier.MemEx
dotnet test tests/Glacier.MemEx.Tests/Glacier.MemEx.Tests.csproj -c Release
```

Pass `-p:UseLocalProjectReferences=false` when building outside a full Glacier workspace checkout.

---

## Quick Start

```csharp
using Glacier.MemEx;
using Glacier.MemEx.Models;

using var engine = new MemExEngine(new MemExOptions
{
    MaxPromptTokens = 512,
    CoarseCandidateLimit = 64,
    FoldDeepSubtrees = true,
    EnableNpuEmbeddings = false // Uses built-in offline FastHashEmbeddingModel(384)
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

Console.WriteLine(result.FormattedContext);
```

Export candidates for offline consolidation or prune stale memories:

```csharp
IReadOnlyList<EpisodicTrace> hot = engine.ExportConsolidationCandidates(maxCount: 16, minAccessCount: 1);
int removedById = engine.PruneTraces(["old-trace-id"]);
int removedDecayed = engine.PruneDecayedTraces(minRecencyScore: 0.05);
```

---

## What You Can Do

- **Four-Signal Trace Scoring:** Rank memories using ACT-R power-law decay (`PowerLawDecayCalculator`), two-tier vector recall (`TwoTierVectorFilter`), associative entity spreading activation (`HippoRagSpreadingActivation`), and caller-assigned `BaseImportance`.
- **Automatic NPU or Offline Embeddings:** Discover local AMD XDNA 2 NPU sidecars (FastFlowLM / Lemonade) via `Glacier.Inference` when `EnableNpuEmbeddings = true`, or operate completely offline with `FastHashEmbeddingModel`.
- **Token-Budgeted Knapsack Packing:** Pack selected memories and hierarchy headers strictly within `maxTokens` using `KnapsackPromptPacker` and `BreadcrumbTreeFolder`.
- **Lifecycle Maintenance:** Export frequently accessed traces (`ExportConsolidationCandidates`) and prune explicit IDs (`PruneTraces`) or low-recency entries (`PruneDecayedTraces`).

---

## Platform & Compatibility

- **Runtime:** .NET 10 (`net10.0`), Native AOT & trim-analyzer compatible (`IsAotCompatible=true`, `EnableTrimAnalyzer=true`).
- **Ecosystem Dependencies:** Built on `Glacier.Bundle`, `Glacier.Vector`, `Glacier.Graph`, `Glacier.Rag`, and `Glacier.Inference`.
- **Cross-Platform:** Tested on Windows and Linux x64 in GitHub Actions CI.

---

## Documentation

- [User Manual](docs/manual.md) — `MemExEngine`, `MemExOptions`, `EpisodicTrace`, NPU discovery, and pruning APIs
- [Architecture](docs/architecture.md) — ACT-R temporal decay, FWHT 1-bit + FP32 recall, cached CSR PPR, and knapsack packing
- [Changelog](CHANGELOG.md) — Version history

---

## License & Credits

Licensed under the MIT License.

Developed by Ian Cowley, Antigravity (Google DeepMind) and Claude.
