# Changelog

All notable changes to `Glacier.MemEx` are documented here.

## [1.7.0] - 2026-12-30

- Added `MemoryStorageTier` (`ExactFact` / `ConventionLora`) and `MemoryTierRouter` for Pillar 26 exact-retrieval vs LoRA consolidation routing (`PR #27`).

## [1.6.3] - 2026-12-21

- Updated `Glacier.Strix` references to `Glacier.Engine` in `README.md`, `docs/benchmarks.md`, `docs/manual.md`, `StreamingToolCallSanitizer.cs`, and `InfiniteHorizonGatewayTests.cs`.
- Aligned `Glacier.Inference` (`1.13.1` -> `1.16.0`) and `Glacier.Vector` (`2.0.0` -> `2.1.0`) package dependencies.

## [1.6.2] - 2026-12-15

- Aligned `Glacier.Vector` (`2.0.0`) package dependency.

## [1.6.1] - 2026-12-09

- Aligned `Glacier.Inference` (`1.13.1`) and `Glacier.Rag` (`1.5.1`) package dependencies.

## [1.6.0] - 2026-12-09

- **Surprisal Novelty & Information-Gain Consolidation (`SurprisalNoveltyScorer`, `MemExEngine`):** Added `SurprisalNoveltyScorer` and `MemExEngine.RankConsolidationByInformationGain` using `Glacier.Bundle 1.2.0` (`AdaptiveMarkovSurprisalScorer`).
- **Novelty-Gated Sleep Consolidation (`Glacier.MemEx.Gateway`):** Wired `GetUnconsolidatedCandidatesByInformationGain` into `DreamConsolidator.RunDreamCycleAsync` (passing existing `Dream` traces as background to suppress duplicate rules), plus opt-in `--enable-novelty-gating` and `--dream-min-gain` CLI flags.

## [1.5.1] - 2026-12-07

- **Session Archive `tool_name` Resolution (`SessionArchiveStore`):** Added per-session `ToolCallIdToName` mapping (populated from `assistant.tool_calls` before dedup and persisted/rehydrated cleanly across `.jsonl` reloads) so nameless OpenAI `role:"tool"` turns resolve their real `tool_name`, restoring `search_history(tool_filter=...)`.
- **BOM-Free UTF-8 JSONL & Accurate `is_error` Classification (`SessionArchiveStore`):** Emits BOM-free UTF-8 JSONL lines, avoids false positives on `"Failed: 0"` / `"0 failed"`, detects `"Exit code: 1"`, and suppresses generic code keyword hits (`Exception`, `ERROR:`) inside read-only inspection tool outputs (`read`, `glob`, `grep`, `list`, `webfetch`) while preserving detection of explicit read failures and non-read tool errors (`150/150` Release tests PASS).

## [1.5.0] - 2026-12-07

- Added out-of-band lossless per-session JSONL archiver (`SessionArchiveStore`) to `Glacier.MemEx.Gateway`, saving delta-deduped user/tool/assistant turns (up to `64 KB`/msg with extracted file paths, tool names, error flags, and compaction epochs) under `<store_dir>/sessions/<root_id_12>.jsonl` without mutating active prompts.
- Added safe compaction epoch linking to `SessionMemoryCache`: links compacted epochs to their active root session **only** when both `systemHash` matches within `<= 30 min` and incoming messages carry an explicit `<conversation-checkpoint>` or non-XML-doc `<summary>` tag, reusing the byte-identical frozen Turn-1 recall block so the system prompt stays prefix-cached across compactions.
- Added zero-dependency Streamable-HTTP JSON-RPC 2.0 MCP endpoint (`McpEndpointHandler`, `POST /mcp`, `GET /mcp` 405 status, `DELETE /mcp` 204) exposing 4 read-only pull tools (`search_history`, `get_turn`, `get_session_summary`, `list_sessions`) backed by hybrid BM25 + exact path/symbol boost + `FastHash` vector search and hard-capped at `<= 4,000` chars per response.
- Exposed `session_archive` (`sessions_archived`, `turns_archived`, `linked_epochs`, `archive_dir`) and `mcp_calls` in `GET /memex/status`.

## [1.4.1] - 2026-12-07

- Fixed `ArgumentException` (`The output char buffer is too small`) in `SseResponseTee.Feed` when `SseDoneHoldRelay` passes a complete SSE `data:` line exceeding `8,192` bytes by slicing UTF-8 decoding in `<= 4,096`-byte chunks into `_charBuf`.
- Added zero-line-buffering passthrough fast-path in `Glacier.MemEx.Gateway` when requests supply client `tools`/`functions` (`SymbolicTrigger.HasClientTools`), bypassing `SseDoneHoldRelay` completely for agentic clients such as OpenCode.
- Added regression tests in `SymbolicVerifierTests` covering `> 20,000`-byte SSE lines with multi-byte UTF-8 characters straddling `4,096`-byte slice boundaries and `HasClientTools` gating.

## [1.4.0] - 2026-12-07

- Added opt-in Pattern B+ cache-preserving, fail-open symbolic verification middleware to `Glacier.MemEx.Gateway` (`SymbolicTrigger`, `PythonSandboxRunner`, `SymbolicVerifierMiddleware`, `SseDoneHoldRelay`) behind `--enable-symbolic-verifier`, `--verifier-python`, and `--verifier-timeout-ms` (default `off`, zero startup/runtime overhead when disabled).
- Preserved `100%` of Turn-1 GPU KV prefix cache by omitting `# Tools` schemas on all verification follow-ups and always skipping requests that supply client `tools` or return `tool_calls`.
- Implemented 4-layer pure-CPU Python sandbox isolation (`python -I -S`, `ArgumentList` only, temp-dir cleanup, `Kill(entireProcessTree: true)` on timeout, Linux `RLIMIT_CPU`/`RLIMIT_AS`, static AST audit with dunder-method allowlist, `types.ModuleType` public-only proxies, `sqlite3` `:memory:` + `set_authorizer` + connection/cursor proxies, and closure-armed CPython `sys.addaudithook`).
- Added `SseDoneHoldRelay` for `stream=true` so Turn-1 tokens stream immediately while holding only `data: [DONE]` to append `\n\n> **[Verified Correction]**\n...` strictly on verified solver overrides.
- Exposed `symbolic_verifier` telemetry (`enabled`, `python_executable`, `timeout_ms`, `triggered`, `checker_pass`, `verified_overrides`, `fail_open_reverts`) in `GET /memex/status`.
- Added `38` xUnit tests in `SymbolicVerifierTests` (total suite `129/129` passing in Release) and empirical Release microbenchmarks plus EVO-X1 `UD-Q4_K_XL` Pattern B+ proof results (`43/44 = 97.73%`, `0% R→W`, `-78.1%` Brier, `100%` Turn-1 KV reuse, `+15.64%` amortized overhead).

## v1.3.1

- Aligned `Glacier.Inference` `1.12.0` and `Glacier.Rag` `1.4.6` dependencies.

## v1.3.0

- Added `Glacier.MemEx.Gateway` with frozen Turn-1 recall, idle sleep consolidation, domain/utility gating, and telemetry.
- Added `StreamingToolCallSanitizer` and hardened `SseResponseTee` / `MemExStore` / `Program` with EOF UTF-8 decoder flushing, prompt-injected `...</think>` prefix stripping, split streaming `<tool_call>` XML/JSON extraction and suppression, and RFC 8259 surrogate-pair / lone-surrogate sanitization (preserving `\\uXXXX`).
- Aligned `Glacier.Bundle` (`1.1.2`), `Glacier.Graph` (`1.3.0`), `Glacier.Inference` (`1.11.0`), `Glacier.Rag` (`1.4.5`), and `Glacier.Vector` (`1.4.0`) package dependencies.

## v1.2.3

- Added cached 1-based CSR entity graph construction (`EntityCsrGraph`) for `HippoRagSpreadingActivation` Personalized PageRank with seed-teleport dangling-mass handling.
- Added two-tier FWHT 1-bit + FP32 vector recall with bounded pooled heaps (`BoundedTopKHeaps`) and Charikar angular fallback scoring.
- Enforced full formatted header and content token accounting in `BreadcrumbTreeFolder` and `KnapsackPromptPacker`.
- Pruned unused package dependencies.
