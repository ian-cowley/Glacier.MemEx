# Changelog

All notable changes to `Glacier.MemEx` are documented here.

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
