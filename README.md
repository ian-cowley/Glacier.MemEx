![Glacier.MemEx Banner](assets/banner.jpg)

# Glacier.MemEx

[![NuGet CI](https://github.com/ian-cowley/Glacier.MemEx/actions/workflows/publish-nuget.yml/badge.svg)](https://github.com/ian-cowley/Glacier.MemEx/actions/workflows/publish-nuget.yml)
![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)
![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)
![NativeAOT](https://img.shields.io/badge/NativeAOT-Compatible-brightgreen.svg)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)

`Glacier.MemEx` is an in-process episodic memory engine for .NET 10+ AI agents. It stores interaction traces in memory and selects the highest-value context within a strict token budget by combining temporal decay, binary + FP32 vector recall, entity graph spreading activation, and 0/1 knapsack prompt packing.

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
- **Streaming `<tool_call>` & UTF-8/JSON Hardening (`StreamingToolCallSanitizer` & `SseResponseTee`):** `StreamingToolCallSanitizer` strips both closed `<think>...</think>` and prompt-injected `...</think>` prefixes, extracts Qwen4 native XML and Qwen3 JSON `<tool_call>` blocks, and repairs unpaired UTF-16 surrogates while preserving valid RFC 8259 surrogate pairs. In `Glacier.MemEx.Gateway`, `SseResponseTee` decodes incremental UTF-8 SSE frames (flushing trailing bytes at EOF), holds partial `<tool_call>` prefixes across chunks, suppresses raw XML from assistant text, and extracts upstream `timings`.

---

## Glacier.MemEx.Gateway

`src/Glacier.MemEx.Gateway` is a standalone .NET 10 OpenAI-compatible HTTP proxy that drops in front of any local inference server (such as [`Glacier.Strix`](https://github.com/ian-cowley/Glacier.Strix) `strix-serve` or `llama-server`) to add persistent episodic memory and idle Sleep Consolidation ("dreaming") without client-side changes.

### How It Preserves Prefix Caching

Mutating the system prompt between turns invalidates KV/SSM prefix caches and forces multi-second re-prefills. The gateway avoids this by keying each conversation on `SHA256(system_text + "\0" + first_user_text)` inside a 64-session LRU cache. On Turn 1, it queries `MemExEngine` once (within `--max-recall-tokens`, default `350`) and freezes the exact `[Glacier MemEx Recalled Context]` block for that session. Turns 2 through N re-inject that byte-identical block into the first `system`/`developer` message (or prepend it to the first `user` message if no system message exists), handling both string and array-of-parts OpenAI content formats. Streaming SSE responses pass through chunk-by-chunk with `TCP_NODELAY` and disabled response buffering while `SseResponseTee` extracts assistant text, tool calls, and upstream `timings` for capture.

### Domain Filtering, Utility Gating, and Sleep Consolidation

Raw turns are appended to `memex_store.jsonl` after each completed response. When no user request is active for `--dream-idle-sec` (default `300s`) and at least two unconsolidated traces exist, a background `PeriodicTimer` calls `MemExEngine.ExportConsolidationCandidates`, sends the batch to the upstream LLM to distill deduplicated engineering rules and lessons, stores the resulting `Dream` memories (importance `3.5–4.5`), and prunes the consolidated raw traces from volatile memory via `PruneTraces`.

Unconstrained memory injection leaks irrelevant background facts across projects. Turn-1 recall therefore applies two filters after `MemExEngine` ranking:

- **Domain relevance gate:** A candidate memory enters the prompt only if it shares at least one non-generic domain entity (such as `C#`, `.NET`, IP/host identifiers, or project/tool names) or at least two non-stopword terms with cosine similarity `>= 0.05` against the Turn-1 prompt—unless explicitly tagged with `"GlobalPreference"` in `Breadcrumbs`.
- **Utility gate:** Per-session telemetry (`memex_telemetry.jsonl`) tracks `times_injected`, `entity_followthrough_hits`, tool error rates, and prefix cache hit rates. Any memory injected `>= 2` times with `0` follow-through hits (`utility_score < 0.25`) is suppressed from automatic Turn-1 recall and decayed during subsequent idle sleep cycles.

### Run the Gateway

```bash
dotnet run --project src/Glacier.MemEx.Gateway/Glacier.MemEx.Gateway.csproj -c Release -- \
  --host 0.0.0.0 --port 8085 \
  --upstream http://127.0.0.1:8086 \
  --store ./memex_store.jsonl \
  --dream-idle-sec 300 \
  --enable-symbolic-verifier
```

Optional Pattern B+ Symbolic Verification flags (opt-in, disabled by default):

- `--enable-symbolic-verifier` — Enables cache-preserving, fail-open fenced-Python verification on symbolic/CSP/SQL/exact-arithmetic turns while leaving Turn 1 and client-`tools` loops untouched (`tools` omitted on all follow-up turns to preserve `100%` of the Turn-1 KV prefix cache). On `stream=true`, Turn 1 streams immediately at full speed while holding only `[DONE]` to append `\n\n> **[Verified Correction]**` if a sandboxed Python solver verifies a correction.
- `--verifier-python <path>` — Explicit Python 3 executable for the isolated `-I -S` pure-CPU sandbox (default: auto-detects `python3`/`python`).
- `--verifier-timeout-ms <ms>` — Per-execution sandbox timeout with process-tree termination (default: `3000`).

| Endpoint | Purpose |
| :--- | :--- |
| `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` | Transparent OpenAI proxy (SSE + JSON, up to 32 MB request body) |
| `POST /mcp`, `GET /mcp`, `DELETE /mcp` | Streamable-HTTP JSON-RPC 2.0 MCP server exposing read-only session archive pull tools (`search_history`, `get_turn`, `get_session_summary`, `list_sessions`, hard-capped `<= 4,000` chars) |
| `GET /memex/status` | Raw, consolidated, and dream counts; active cached sessions; `session_archive` (`sessions_archived`, `turns_archived`, `linked_epochs`); `mcp_calls`; `symbolic_verifier` telemetry |
| `GET /memex/memories` | List stored raw traces and consolidated dream memories |
| `DELETE /memex/memories/{id}` | Remove a memory by full ID or unique prefix (`>= 6` chars) |
| `GET /memex/metrics` | `with_recall` vs `without_recall` cohorts, dream compression ratio, top/low-utility memories |
| `GET /memex/recall-preview?q=...` | Dry-run Turn-1 recall and domain/utility filtering without calling the LLM |
| `POST /memex/remember` | Store an explicit memory (`content`, `entities`, `breadcrumbs`, `importance`) |
| `POST /memex/dream` | Trigger a Sleep Consolidation cycle immediately |

### Infinite-Horizon Session Archive & Streamable-HTTP MCP (`POST /mcp`)

To prevent post-compaction amnesia without ever mutating active `messages[]` (preserving `Glacier.Strix`'s `99.5%` GPU KV prefix cache), `Glacier.MemEx.Gateway` runs an out-of-band per-session archiver (`SessionArchiveStore`) after each completed response:

- **Lossless Out-of-Band Archive:** Appends delta-deduped user, tool, and assistant turns (up to `64 KB`/msg, preserving file paths, tool names, error flags, and monotonic turn numbers) to `<store_dir>/sessions/<root_id_12>.jsonl`.
- **Safe Compaction Epoch Linking:** When an agent compacts history, `SessionMemoryCache` links the new epoch to the active root session **only** if both `SHA256(system)` matches an active session seen within `30` minutes and the early user/assistant messages contain `<conversation-checkpoint>` or a non-XML-doc `<summary>` tag. Linked epochs reuse the byte-identical frozen Turn-1 recall block (preventing system-prompt drift) and share the same root session archive.
- **Pull-Based Retrieval via `POST /mcp`:** Agent clients (such as OpenCode remote MCP) query `http://<gateway-host>:8085/mcp` on demand using 4 read-only tools (`search_history`, `get_turn`, `get_session_summary`, `list_sessions`) backed by hybrid BM25 + path/symbol boost + `FastHash` vector scoring, strictly capped at `<= 4,000` chars per call so history lookup cannot re-bloat active context.

### Measured Impact (OpenCode + Glacier.Strix)

In multi-turn C# coding runs with OpenCode routed through `Glacier.MemEx.Gateway` into [`Glacier.Strix`](https://github.com/ian-cowley/Glacier.Strix) (`Qwen4-35B-A3B` on AMD Strix Point), frozen Turn-1 recall preserved **`98.88%` prefix cache hits** (`~200 ms` TTFT on cached turns). On the `ConsoleApp06` benchmark run after domain and utility gating, total end-to-end wall time dropped to **`197.7s` (`3m 17s`)** with **`28/28` follow-through hits**, tool errors fell from **`3` to `1`**, and cross-domain server memories stayed out of C# application prompts.

### Pattern B+ Symbolic Verification (`--enable-symbolic-verifier`)

When started with `--enable-symbolic-verifier`, the gateway runs an opt-in, cache-preserving post-hoc Python verifier (`SymbolicTrigger`, `PythonSandboxRunner`, `SymbolicVerifierMiddleware`). Turn 1 runs untouched and client `tools` loops always skip. On structural symbolic prompts (CSP, executable SQL, exact arithmetic/IEEE-754, or symbolic truncation), the gateway tail-appends a plain fenced-Python check without `# Tools` schema injection, keeping `100%` of Turn-1 tokens in the upstream KV cache. Clean assertion failures route directly to a sandboxed Python solver (up to 1 retry) and fail open to Turn 1 on any pass, crash, timeout, or parse error.

Evaluated live against `Glacier.Strix` (`Qwen4-35B-A3B UD-Q4_K_XL` on EVO-X1, 44-item 6-axis limits suite + 2 V3 symbolic failure tasks):

| Metric | Baseline (`effort=off`) | Pattern B+ (`--enable-symbolic-verifier`) | Delta |
| :--- | :---: | :---: | :---: |
| **44-Item Limits Strict Accuracy** | `39/44` (`88.64%`) | **`43/44` (`97.73%`)** | **`+4 W→R` (`5/6` axes `100%`)** |
| **Right → Wrong Regressions** | — | **`0/44` (`0.0%`)** | **Zero regressions** |
| **Balanced Controls** | `7/7` (`100%`) | **`7/7` (`100%`)** | **Unchanged** |
| **Calibration (Brier / ECE-5)** | `0.0922` / `0.0834` | **`0.0202` / `0.0039`** | **`-78.1%` / `-95.4%`** |
| **Live Turn-1 KV Prefix Reuse** | — | **`100.0%`** (`1,160/1,160`, `430/430`) | **Zero prefix bust** |
| **Amortized Wall Overhead** | `1,671.3s` | **`1,932.7s`** (`+261.4s` on `10/44` turns) | **`+15.64%`** |

---

## Platform & Compatibility

- **Runtime:** .NET 10 (`net10.0`), Native AOT & trim-analyzer compatible (`IsAotCompatible=true`, `EnableTrimAnalyzer=true`).
- **Ecosystem Dependencies:** Built on `Glacier.Bundle`, `Glacier.Vector`, `Glacier.Graph`, `Glacier.Rag`, and `Glacier.Inference`.
- **Cross-Platform:** Tested on Windows and Linux x64 in GitHub Actions CI.

---

## Documentation

- [User Manual](docs/manual.md) — `MemExEngine`, `MemExOptions`, `EpisodicTrace`, `StreamingToolCallSanitizer`, `Glacier.MemEx.Gateway`, and pruning APIs
- [Architecture](docs/architecture.md) — ACT-R temporal decay, FWHT 1-bit + FP32 recall, cached CSR PPR, knapsack packing, and Gateway recall/consolidation
- [Benchmarks](docs/benchmarks.md) — Empirical Release latencies for `StreamingToolCallSanitizer`, `SseResponseTee`, and Turn-1 gated recall
- [Changelog](CHANGELOG.md) — Version history (`v1.5.0`)

---

## License & Credits

Licensed under the MIT License.

Developed by Ian Cowley, Antigravity (Google DeepMind) and Claude.
