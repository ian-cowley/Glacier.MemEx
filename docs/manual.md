# Glacier.MemEx User Manual

This manual documents the public API in `Glacier.MemEx` as implemented in `src/Glacier.MemEx`.

---

## 1. Engine Initialization & Embedding Resolution (`MemExEngine`, `MemExOptions`)

`Glacier.MemEx.MemExEngine` manages stored `EpisodicTrace` entries and embedding resolution (`IDisposable`):

```csharp
using Glacier.MemEx;
using Glacier.MemEx.Models;

using var engine = new MemExEngine(new MemExOptions
{
    MaxPromptTokens = 2048,
    CoarseCandidateLimit = 64,
    EnableNpuEmbeddings = true,
    AutoEmbedMissingVectors = true
});

bool usingNpu = await engine.InitializeEmbeddingsAsync();
Console.WriteLine($"Active model: {engine.ActiveEmbeddingModelId}, dims: {engine.ActiveEmbeddingDimensions}, NPU={usingNpu}");
```

### `MemExOptions` Reference

| Option | Default | Description |
| :--- | :--- | :--- |
| `DecayParameterD` | `0.5` | ACT-R power-law decay exponent $d$ |
| `TimeScaleTauSeconds` | `1.0` | Time scale stabilization constant $\tau$ in seconds |
| `WeightDecay` | `0.35f` | Weight applied to temporal recency signal |
| `WeightVector` | `0.35f` | Weight applied to vector similarity signal |
| `WeightGraph` | `0.20f` | Weight applied to HippoRAG entity graph score |
| `WeightImportance` | `0.10f` | Weight applied to normalized `BaseImportance` |
| `CoarseCandidateLimit` | `64` | Top coarse binary candidates re-ranked in exact FP32 |
| `MaxPromptTokens` | `2048` | Default token budget for `Query` / `QueryAsync` |
| `TokenEstimator` | `null` (`HeuristicTokenEstimator`) | Custom `Glacier.Bundle.Budgeting.ITokenEstimator` |
| `FoldDeepSubtrees` | `false` | Enables adaptive breadcrumb subtree folding when over budget |
| `EnableNpuEmbeddings` | `true` | Probes local NPU / OpenAI-compatible sidecar endpoints |
| `AutoEmbedMissingVectors` | `true` | Automatically embeds traces missing `Embedding` on store |
| `EmbeddingEndpoint` / `EmbeddingModelId` / `EmbeddingApiKey` | `null` | Explicit OpenAI-compatible `/v1/embeddings` target |
| `EmbeddingDimensions` | `0` (auto-probe) | Expected vector dimensions for HTTP model |
| `FallbackHashDimensions` | `384` | Dimensions for offline `FastHashEmbeddingModel` (multiple of 8) |
| `EmbeddingModel` | `null` | Caller-supplied `IEmbeddingModel` instance |
| `ProbeTimeout` / `ProbeCacheTtl` / `EmbeddingTimeout` | `null` | Timeout and probe cache controls |

---

## 2. Storing & Querying Traces

### `EpisodicTrace`

Each memory record captures text, breadcrumb hierarchy, extracted entities, importance, and optional precomputed vectors:

```csharp
var trace = new EpisodicTrace
{
    Id = "incident-42",
    Content = "Cache eviction spike occurred after deployment.",
    Breadcrumbs = ["Operations", "Incidents", "Redis"],
    Entities = ["Redis", "CacheEviction"],
    BaseImportance = 2.0f,
    Metadata = new Dictionary<string, string> { ["env"] = "prod" }
};
```

- `engine.StoreTrace(trace)` / `await engine.StoreTraceAsync(trace, cancellationToken)`: Indexes the trace, automatically computing `Embedding` and `BinaryEmbedding` when `AutoEmbedMissingVectors` is enabled.
- `engine.Query(queryText, queryEntities, maxTokens, ...)` / `await engine.QueryAsync(...)`: Returns `MemoryQueryResult` (`SelectedTraces`, `TotalTokens`, `TotalUtility`, `FormattedContext`). Matching traces record an access timestamp (`RecordAccess`) to strengthen future ACT-R activation.

---

## 3. Sleep Consolidation & Pruning

- **`ExportConsolidationCandidates(int maxCount = ..., int minAccessCount = ...)`:** Returns frequently accessed traces ordered for downstream summarization or archival.
- **`PruneTraces(IEnumerable<string> traceIds)`:** Removes specific trace IDs and invalidates the cached entity graph.
- **`PruneDecayedTraces(double minRecencyScore = 0.05, long? currentTimestampUs = null)`:** Drops traces whose ACT-R recency score has fallen below `minRecencyScore`.

---

## 4. Streaming Sanitization & `Glacier.MemEx.Gateway`

### `StreamingToolCallSanitizer`

Static helper in `Glacier.MemEx` for normalizing streamed LLM output before episodic capture:

- `StripThinkBlocks(string text)` — Removes `<think>...</think>` spans and prompt-injected leading `...</think>` reasoning prefixes.
- `ExtractXmlToolCalls(string text, ICollection<string> toolNames, StringBuilder? argsSummary = null, int maxArgsChars = 1024)` — Extracts Qwen4 `<function=...><parameter=...>...</parameter></function>` XML and Qwen3 JSON `<tool_call>` payloads.
- `StripReasoningAndToolCallXml(string text)` — Removes both thinking prefixes and `<tool_call>` XML blocks from prose.
- `PartialTagSuffixLen(string buffer, string tag)` — Returns the trailing suffix length matching a proper prefix of `<tool_call>` so streaming filters hold split tags across chunks.
- `SanitizeLoneSurrogates(string json)` — Preserves valid `\uD800..\uDBFF\uDC00..\uDFFF` RFC 8259 surrogate pairs while replacing unpaired surrogate escapes with `\ufffd`.

### `Glacier.MemEx.Gateway` (`MemExStore`, `SseResponseTee`, `DreamConsolidator`)

Run `src/Glacier.MemEx.Gateway` as an OpenAI-compatible HTTP proxy in front of an upstream LLM server (`--host`, `--port`, `--upstream`, `--store`, `--dream-idle-sec`, `--max-recall-tokens`):

- **Turn-1 Frozen Recall & Gating (`MemExStore.RecallForTurn1Async` / `RecallWithDetailsAsync`):** Queries `MemExEngine` once on Turn 1, filters candidates against `suppressedLowUtilityIds` and domain entity/keyword overlap (`ExtractEntities`, `FindDomainOverlaps`), and caches the frozen `[Glacier MemEx Recalled Context]` block per session SHA-256 key (`SessionMemoryCache`).
- **SSE Tee (`SseResponseTee`):** Feeds raw UTF-8 SSE chunks (`Feed` + `FlushPending`), flushes incomplete multibyte sequences on EOF, strips `<tool_call>` XML via `StreamingToolCallSanitizer`, and captures `timings` (`cache_n`, `prompt_n`, `predicted_per_second`) without blocking downstream bytes.
- **Management Endpoints:** `/memex/status`, `/memex/memories`, `DELETE /memex/memories/{id}`, `/memex/metrics`, `/memex/recall-preview?q=...`, `POST /memex/remember`, and `POST /memex/dream`.
