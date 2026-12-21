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

Run `src/Glacier.MemEx.Gateway` as an OpenAI-compatible HTTP proxy in front of an upstream LLM server (such as `Glacier.Engine` `strix-serve` or `llama-server`) to add persistent episodic memory and idle Sleep Consolidation without client-side changes:

```bash
dotnet run --project src/Glacier.MemEx.Gateway/Glacier.MemEx.Gateway.csproj -c Release -- \
  --host 0.0.0.0 --port 8085 \
  --upstream http://127.0.0.1:8086 \
  --store ./memex_store.jsonl \
  --dream-idle-sec 300 \
  --enable-symbolic-verifier
```

#### Core Gateway Flags & Behavior

| Flag | Default | Purpose |
| :--- | :--- | :--- |
| `--host <addr>` | `127.0.0.1` | Bind address for HTTP proxy and management routes |
| `--port <port>` | `8085` | Listening port |
| `--upstream <url>` | — | Upstream OpenAI-compatible inference server base URL |
| `--store <path>` | `./memex_store.jsonl` | Append-only JSONL trace log and root directory for `sessions/` archive |
| `--max-recall-tokens <n>` | `350` | Token budget for the Turn-1 `[Glacier MemEx Recalled Context]` block |
| `--dream-idle-sec <sec>` | `300` | Idle delay before `DreamConsolidator` distills unconsolidated traces into `Dream` memories |

- **Prefix-Cache Stability (`SessionMemoryCache`):** Keys each conversation by `SHA256(system_text + "\0" + first_user_text)` inside a 64-session LRU cache. Turn 1 queries `MemExEngine` once and freezes the recalled context block; turns 2 through N re-inject that byte-identical block into the first `system`/`developer` message (or prepend it to the first `user` message), handling string and array-of-parts OpenAI formats.
- **Domain Relevance & Utility Gating (`MemExStore.RecallForTurn1Async` / `RecallWithDetailsAsync`):** Candidates pass only when they share at least one non-generic domain entity (such as `C#`, `.NET`, IP/host identifiers, or project/tool names) or at least two non-stopword terms with cosine similarity `>= 0.05` against Turn 1 (unless tagged `"GlobalPreference"` in `Breadcrumbs`). Memories injected `>= 2` times with `0` follow-through hits (`utility_score < 0.25` in `memex_telemetry.jsonl`) are suppressed from automatic Turn-1 recall.
- **SSE Tee (`SseResponseTee`):** Streams raw UTF-8 SSE frames with `TCP_NODELAY` and disabled buffering, flushes incomplete multibyte sequences on EOF, strips `<tool_call>` XML via `StreamingToolCallSanitizer`, and extracts upstream `timings` (`cache_n`, `prompt_n`, `predicted_per_second`).
- **Idle Sleep Consolidation (`DreamConsolidator`):** After `--dream-idle-sec` with no active request and at least two unconsolidated traces, exports candidates via `ExportConsolidationCandidates`, prompts the upstream LLM to distill engineering rules (`Dream` memories with importance `3.5–4.5`), and prunes consolidated raw entries via `PruneTraces`.

#### Infinite-Horizon Session Archive & Streamable-HTTP MCP (`POST /mcp`)

- **Lossless Out-of-Band Archive (`SessionArchiveStore`):** Appends delta-deduped user, tool, and assistant turns (up to `64 KB`/msg) to `<store_dir>/sessions/<root_id_12>.jsonl` without altering active `messages[]`.
- **Safe Compaction Epoch Linking:** Links a compacted epoch to its active root session only when `SHA256(system)` matches a session seen within `30` minutes and early messages contain `<conversation-checkpoint>` or a non-XML-doc `<summary>` tag, preserving the frozen Turn-1 recall block across compactions.
- **Pull-Based Retrieval (`POST /mcp`):** Exposes 4 read-only JSON-RPC 2.0 tools (`search_history`, `get_turn`, `get_session_summary`, `list_sessions`) backed by BM25 + path/symbol boost + `FastHash` scoring, capped at `<= 4,000` chars per call.

#### Gateway Endpoints

| Endpoint | Purpose |
| :--- | :--- |
| `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` | Transparent OpenAI proxy (SSE + JSON, up to 32 MB request body) |
| `POST /mcp`, `GET /mcp`, `DELETE /mcp` | Streamable-HTTP JSON-RPC 2.0 MCP server for read-only session archive tools |
| `GET /memex/status` | Raw, consolidated, and dream counts; active cached sessions; `session_archive`; `mcp_calls`; `symbolic_verifier` telemetry |
| `GET /memex/memories` | List stored raw traces and consolidated dream memories |
| `DELETE /memex/memories/{id}` | Remove a memory by full ID or unique prefix (`>= 6` chars) |
| `GET /memex/metrics` | `with_recall` vs `without_recall` cohorts, dream compression ratio, top/low-utility memories |
| `GET /memex/recall-preview?q=...` | Dry-run Turn-1 recall and domain/utility filtering without calling the LLM |
| `POST /memex/remember` | Store an explicit memory (`content`, `entities`, `breadcrumbs`, `importance`) |
| `POST /memex/dream` | Trigger a Sleep Consolidation cycle immediately |

---

## 5. Pattern B+ Symbolic Verification (`Glacier.MemEx.Gateway`)

Symbolic verification is opt-in and disabled by default. When disabled, the gateway spawns no Python process at startup and executes the unmodified streaming and non-streaming proxy paths.

### CLI Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--enable-symbolic-verifier` | `false` | Enables post-hoc Pattern B+ verification on symbolic turns (`Skip` on prose and client-`tools` requests). |
| `--verifier-python <path>` | Auto (`python` on Windows, `python3` on Linux/macOS) | Sets the Python 3 executable for the isolated `-I -S` sandbox. |
| `--verifier-timeout-ms <ms>` | `3000` | Sets per-execution wall-clock timeout (`200`–`30000` ms) with process-tree termination on expiry. |

### Streaming vs. Non-Streaming Behavior

- **`stream=false` (JSON response):** If verification produces a solver-verified correction, the gateway replaces `choices[0].message.content` (normalizing `finish_reason` from `"length"` to `"stop"` when needed) before returning the JSON payload. Otherwise it returns the exact upstream bytes.
- **`stream=true` (SSE response):** The gateway streams Turn-1 tokens immediately without delaying TTFT and holds only `data: [DONE]`. If verification skips, passes, or fails open, the gateway emits `data: [DONE]\n\n` immediately. On a verified override, it emits one SSE delta chunk starting with `\n\n> **[Verified Correction]**\n` before releasing `data: [DONE]\n\n`.

### `GET /memex/status` Telemetry Schema

`GET /memex/status` includes a nested `symbolic_verifier` object:

```json
{
  "symbolic_verifier": {
    "enabled": true,
    "python_executable": "python",
    "timeout_ms": 3000,
    "triggered": 3,
    "checker_pass": 1,
    "verified_overrides": 2,
    "fail_open_reverts": 0
  }
}
```

| Field | Meaning |
| :--- | :--- |
| `enabled` | Whether `--enable-symbolic-verifier` is active. |
| `python_executable` | Resolved Python 3 binary path used by `PythonSandboxRunner`. |
| `timeout_ms` | Active per-execution timeout limit in milliseconds. |
| `triggered` | Total requests that matched `SymbolicTrigger` (`Checker` or `SolverFallback`). |
| `checker_pass` | Triggered turns whose Turn-2 Python `assert` script passed (`y0` kept). |
| `verified_overrides` | Triggered turns replaced or amended with a sandbox-verified solver result. |
| `fail_open_reverts` | Triggered turns where the checker, solver, or finalize step failed and the gateway kept Turn 1. |

### Sandbox Security Guarantees

- **Zero shell interpolation:** `PythonSandboxRunner` starts Python with `UseShellExecute = false`, `ArgumentList` (`-I`, `-S`, `-c`), and passes untrusted code only through UTF-8 `stdin` (`<= 20,000` characters).
- **Filesystem and process isolation:** Each run uses a cleared environment and a fresh temporary working directory removed in `finally`. Timeouts and cancellations stop the full process tree via `Kill(entireProcessTree: true)`.
- **Pure-CPU stdlib only:** Permits `math`, `fractions`, `decimal`, `itertools`, `functools`, `collections`, `sqlite3` (`:memory:` only, `ATTACH`/`DETACH`/write `PRAGMA` and extension loading denied), `struct`, `re`, `json` (`loads`/`dumps` only), `heapq`, `bisect`, `statistics`, `operator` (without `attrgetter`/`methodcaller`), `hashlib`, `hmac`, `zlib`, `base64`, and `random` (without `SystemRandom`).
- **Runtime enforcement:** CPython `sys.addaudithook` blocks `open`, OS/subprocess/network/ctypes events, frame inspection, and non-memory SQLite connections even if static AST filters were bypassed.
