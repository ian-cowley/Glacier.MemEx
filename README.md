![Glacier.MemEx Banner](assets/banner.jpg)

# Glacier.MemEx

[![NuGet CI](https://github.com/ian-cowley/Glacier.MemEx/actions/workflows/publish-nuget.yml/badge.svg)](https://github.com/ian-cowley/Glacier.MemEx/actions/workflows/publish-nuget.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)
[![Glacier Ecosystem](https://img.shields.io/badge/Glacier-Ecosystem-06b6d4.svg)](https://github.com/ian-cowley/Glacier.Ecosystem)

`Glacier.MemEx` is an in-process episodic memory engine and OpenAI-compatible proxy (`Glacier.MemEx.Gateway`) for `.NET 10+` AI agents. It stores interaction traces and selects the highest-value context within a strict token budget—and when placed in front of a local LLM server, adds Turn-1 frozen recall, idle sleep consolidation, session archiving over `POST /mcp`, and opt-in Pattern B+ symbolic verification without breaking KV prefix caches.

Inside `MemExEngine`, every `EpisodicTrace` is scored across four signals: ACT-R power-law temporal decay (`PowerLawDecayCalculator`), two-tier Hadamard 1-bit Hamming + FP32 vector recall (`TwoTierVectorFilter`), associative CSR entity spreading activation (`HippoRagSpreadingActivation`), and caller importance—then packed strictly within `maxTokens` via a 0/1 knapsack (`KnapsackPromptPacker`). The entire library compiles under `<IsAotCompatible>true</IsAotCompatible>` with `StreamingToolCallSanitizer` repairing `<tool_call>` XML and lone UTF-16 surrogates.

![Glacier.MemEx Overview](assets/overview.jpg)

## Quick Start

```bash
dotnet add package Glacier.MemEx
```

Store episodic traces and query them inside a `256`-token budget in-process:

```csharp
using Glacier.MemEx;
using Glacier.MemEx.Models;

using var engine = new MemExEngine(new MemExOptions
{
    MaxPromptTokens = 512,
    CoarseCandidateLimit = 64,
    FoldDeepSubtrees = true,
    EnableNpuEmbeddings = false // Built-in offline FastHashEmbeddingModel(384)
});

await engine.StoreTraceAsync(new EpisodicTrace
{
    Id = "bridge",
    Content = "ServiceA publishes telemetry events to the Redis stream.",
    Breadcrumbs = ["Architecture", "Messaging"],
    Entities = ["ServiceA", "Redis"],
    BaseImportance = 2.0f
});

MemoryQueryResult result = await engine.QueryAsync(
    queryText: "investigating latency spikes",
    queryEntities: ["ServiceA"],
    maxTokens: 256);

Console.WriteLine(result.FormattedContext);
```

Or launch `Glacier.MemEx.Gateway` in front of a local OpenAI-compatible LLM server:

```bash
dotnet run --project src/Glacier.MemEx.Gateway/Glacier.MemEx.Gateway.csproj -c Release -- \
  --host 0.0.0.0 --port 8085 --upstream http://127.0.0.1:8086 --store ./memex_store.jsonl --dream-idle-sec 300
```

## Capabilities & Highlights

- **Four-Signal Ranking & Knapsack Packing:** Combine ACT-R recency, 1-bit + FP32 cosine similarity, CSR Personalized PageRank, and `BaseImportance`, then pack breadcrumbs cleanly under `maxTokens` (`0.413 ms/query` over 120 traces).
- **Automatic NPU or Offline Embeddings:** Probe local AMD XDNA 2 NPU sidecars when `EnableNpuEmbeddings = true`, or run air-gapped with `FastHashEmbeddingModel`.
- **Prefix-Preserving Gateway (`Glacier.MemEx.Gateway`):** Freeze Turn-1 recall per `SHA256(system + first_user)` session (`98.88%` prefix cache hits with OpenCode + `Glacier.Engine`), suppress low-utility or off-domain memories, run idle `DreamConsolidator` cycles, and expose lossless `POST /mcp` session archives (`search_history`, `get_turn`, `get_session_summary`, `list_sessions`).
- **Pattern B+ Symbolic Verification (`--enable-symbolic-verifier`):** Verify symbolic/CSP/SQL turns inside an isolated 4-layer `python -I -S` sandbox while keeping `100.0%` of Turn-1 KV tokens cached (`43/44` = `97.73%` accuracy vs `39/44` baseline on EVO-X1 `Qwen4-35B-A3B`, `0/44` regressions).

## Go Deeper

- [Getting Started Tutorial](docs/tutorials/01_getting_started.md) — First `MemExEngine` store/query and Gateway launch
- [User Manual](docs/manual.md) — `MemExOptions` table, pruning, `StreamingToolCallSanitizer`, Gateway endpoints, and `--enable-symbolic-verifier` flags
- [MCP Server Setup](docs/mcp.md) — Configuring `POST /mcp` Streamable-HTTP session archive tools (`search_history`, `get_turn`, `get_session_summary`, `list_sessions`)
- [Architecture](docs/architecture.md) — ACT-R math, two-tier Hadamard recall, knapsack DP, and 4-layer sandbox invariants
- [Benchmarks](docs/benchmarks.md) — Release sanitizer/recall latencies, sandbox overheads, and EVO-X1 scorecards
- [Sample Demo](samples/Glacier.MemEx.Demo/Program.cs) · [Changelog](CHANGELOG.md)

## Part of the Glacier Ecosystem

`Glacier.MemEx` powers long-horizon agent memory across the **[Glacier Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem)**:

- [Glacier.Agent](https://github.com/ian-cowley/Glacier.Agent) — Autonomous tool loops and swarms consuming `MemExEngine`
- [Glacier.Cli](https://github.com/ian-cowley/Glacier.Cli) — `glacier agent` and `glacier serve` wired to `MemExEngine` and `/v1/sleep/*`
- [Glacier.Bundle](https://github.com/ian-cowley/Glacier.Bundle) — `ITokenEstimator` and `TokenBudget` interfaces shared with `KnapsackPromptPacker`
- [Glacier.Engine](https://github.com/ian-cowley/Glacier.Engine) — AMD Strix Point inference server paired with `Glacier.MemEx.Gateway`

## Credits & Support

Created by **Ian Cowley** — **[Glacier Software](https://glaciersoftware.dev/)** · Developed with Antigravity (Google DeepMind) and Claude · [MIT License](LICENSE)

- **Website & Docs:** [glaciersoftware.dev](https://glaciersoftware.dev/)
- **All Repositories:** [github.com/ian-cowley](https://github.com/ian-cowley)
- **GitHub Sponsors:** [github.com/sponsors/ian-cowley](https://github.com/sponsors/ian-cowley)
- **Buy Me a Coffee:** [buymeacoffee.com/glaciersoftware](https://buymeacoffee.com/glaciersoftware)
