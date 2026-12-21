# Glacier.MemEx Empirical Benchmarks

All measurements on this page were executed in `Release` mode (`-c Release`, `net10.0`) after warmup iterations using `Stopwatch` and `GC.GetAllocatedBytesForCurrentThread()`.

---

## Reference Workstation

- **CPU:** AMD Ryzen AI 9 HX 370 (12C/24T Zen 5, AVX-512)
- **Discrete GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, `sm_89`)
- **Integrated GPU:** AMD Radeon 890M Graphics (RDNA 3.5)
- **RAM:** 31 GB
- **OS:** Windows 11 (`10.0.26300.0`)
- **Runtime:** `.NET 10.0.15` (`.NET SDK 11.0.100`, Release x64)

---

## Streaming Sanitizer, SSE Tee & Turn-1 Recall (`Release`)

| Subsystem / Method | Workload | Latency | Throughput | Allocations |
| :--- | :--- | ---: | ---: | ---: |
| `StreamingToolCallSanitizer.StripThinkBlocks` | Prompt-injected `...</think>` prefix + XML (`100,000` iters) | `0.485 us/op` | `2,062,834 ops/s` | `568 B/op` |
| `StreamingToolCallSanitizer` (`ExtractXmlToolCalls` + `StripReasoningAndToolCallXml`) | Qwen4 XML tool extraction + clean prose strip (`100,000` iters) | `0.660 us/op` | `1,515,367 ops/s` | `1,168 B/op` |
| `StreamingToolCallSanitizer.SanitizeLoneSurrogates` | Valid `\uD83D\uDE80` preserved + lone `\uD800`/`\uDC00` -> `\ufffd` (`100,000` iters) | `0.348 us/op` | `2,871,690 ops/s` | `320 B/op` |
| `SseResponseTee` (`Feed` + `FlushPending`) | `9` split SSE frames/stream with partial `<tool_call>` suppression (`20,000` streams) | `22.754 us/stream` (`2.528 us/frame`) | `395,536 frames/s` | `39,328 B/stream` |
| `MemExEngine.QueryAsync` | `120` traces (`350`-token budget, offline hash embeddings, `200` iters) | `0.413 ms/query` | `2,420 queries/s` | `13.5 KB/query` |
| `MemExStore.RecallWithDetailsAsync` | `120` traces (`60` C# + `60` Linux, `10` suppressed IDs, domain + utility gate, `200` iters) | `2.630 ms/query` | `380 queries/s` | `1,113.9 KB/query` |

*Correctness checks verified `0` suppressed low-utility IDs and `0` unrelated domain traces passing the Turn-1 gate, plus complete `<tool_call>` suppression in `SseResponseTee.GetAssistantText()`.*

---

## Pattern B+ Symbolic Trigger & Hardened Python Sandbox (`Release`)

Measured in `Release` (`net10.0`, `.NET 10.0.15`) on the reference workstation above after warmup iterations (`50,000` iterations for `SymbolicTrigger.Evaluate`; `20` iterations after `3` warmups for `PythonSandboxRunner.ExecuteAsync` with `python -I -S`).

| Component / Workload | Iterations | Latency | Throughput / Python Exec | Allocations / Notes |
| :--- | ---: | ---: | ---: | :--- |
| `SymbolicTrigger.Evaluate` — Client `tools` present (`Skip`) | `50,000` | `0.025 us/op` | `40,306,328 ops/s` | `32 B/op` (fast guard exit) |
| `SymbolicTrigger.Evaluate` — Qualitative prose (`Skip`) | `50,000` | `1.962 us/op` | `509,657 ops/s` | `1,216 B/op` |
| `SymbolicTrigger.Evaluate` — Formal CSP `UNSAT` (`SolverFallback`) | `50,000` | `2.393 us/op` | `417,900 ops/s` | `1,216 B/op` |
| `SymbolicTrigger.Evaluate` — Exact numeric / IEEE-754 (`Checker`) | `50,000` | `4.044 us/op` | `247,261 ops/s` | `1,056 B/op` |
| `PythonSandboxRunner.ExecuteAsync` — Valid IEEE-754 math + REPL auto-echo | `20` | `60.88 ms` median (`60.43 ms` mean) | `0.097 ms` median Python exec | Full `-I -S` spawn + temp dir cleanup |
| `PythonSandboxRunner.ExecuteAsync` — Valid SQLite `:memory:` query | `20` | `68.03 ms` median (`69.05 ms` mean) | `0.672 ms` median Python exec | `CREATE TABLE`, `INSERT`, `SELECT SUM` |
| `PythonSandboxRunner.ExecuteAsync` — AST-blocked escape (`operator.attrgetter`) | `20` | `58.29 ms` median (`58.40 ms` mean) | `0.000 ms` Python exec | Blocked pre-exec (`SandboxAuditError`) |
| `PythonSandboxRunner.ExecuteAsync` — Runtime-blocked (`sqlite3 ATTACH DATABASE`) | `20` | `71.00 ms` median (`70.84 ms` mean) | `0.462 ms` median Python exec | Denied by `set_authorizer` (`DatabaseError`) |

---

## Live EVO-X1 Pattern B+ Proof Scorecard (`Qwen4-35B-A3B UD-Q4_K_XL`)

Evaluated against live `Glacier.Engine` `strix-serve` (`Qwen4-35B-A3B UD-Q4_K_XL` on GMKtec EVO-X1 64 GB UMA, `effort="off"`, `tools=[]` on every call) across the 44-item 6-axis limits suite plus 2 V3 symbolic failure tasks:

| Metric | Unverified Baseline | Always-On `# Tools` v2 | **Pattern B+ v2 (`Glacier.MemEx.Gateway`)** |
| :--- | :---: | :---: | :---: |
| **44-Item Limits Strict Accuracy** | `39/44` (`88.64%`) | `39/44` (`88.64%`) | **`43/44` (`97.73%`)** (`5/6` axes `100%`) |
| **Wrong → Right Flips (`W→R`)** | — | `+4` | **`+4`** (`A3-02`, `A6-01`, `A6-03`, `A6-06`) |
| **Right → Wrong Regressions (`R→W`)** | — | `4/44` (`2` real) | **`0/44` (`0.0%`)** (`A6-02` saved by fail-open revert) |
| **Balanced Controls** | `7/7` (`100%`) | `6/7` (`85.7%`) | **`7/7` (`100.0%`)** (`parse_ok 44/44`) |
| **Brier Score / ECE-5** | `0.0922` / `0.0834` | `0.0559` / `0.0630` | **`0.0202` (`-78.1%`) / `0.0039` (`-95.4%`)** |
| **Live Turn-1 KV Prefix Reuse** | — | `91.57%` | **`100.0%`** (`1,160/1,160`, `430/430` cached) |
| **Amortized Total Wall Time** | `1,671.3s` | `+6.24%` | **`1,932.7s` (`+15.64%`, `10/44` triggered)** |
| **V3 Symbolic Bonus (`2` tasks)** | `0/2` (`135/180`) | `1/2` | **`1/2` fixed (`v3_quant_math`, `150/180`), `2/2` caught (`< 2 ms`)** |

---

## Live Gateway E2E Smoke Test (`--enable-symbolic-verifier`, 4/4 PASS)

Executed live through `Glacier.MemEx.Gateway --enable-symbolic-verifier --verifier-timeout-ms 3000` proxying to EVO-X1 `UD-Q4_K_XL`:

| Probe | Mode | Outcome | Latency / Telemetry | Result |
| :--- | :---: | :--- | :--- | :---: |
| 1. Qualitative prompt | `stream=true` | `skipped_untouched_y0` | `ttft=0.309s`, `wall=2.84s`, `[DONE]=1`, correction=`false` | **PASS** |
| 2. Sound symbolic (`A3-03` SQLite 3VL) | `stream=false` | `checker_pass_keep_y0` | `wall=44.84s`, `strict=true` (`0%` regression) | **PASS** |
| 3. Known failure (`A6-06` 8-node 3-coloring) | `stream=false` | `solver_verified_override` | `wall=110.01s`, `strict=true` (`violated=[]`, `sums_RGB=[15, 13, 11]`) | **PASS** |
| 4. Known failure (`A3-02` IEEE-754 RNE) | `stream=true` | `checker_caught_and_solver_verified` | `ttft=1.736s`, `wall=94.14s`, held `[DONE]`, appended `> **[Verified Correction]**` (`9007199254740996`) before `[DONE]` | **PASS** |

Final `GET /memex/status` counters after the 4 probes: `triggered=3`, `checker_pass=1`, `verified_overrides=2`, `fail_open_reverts=0`. A separate timeout probe (`A5-03`) confirmed `checker_crash_fail_open(TimeoutExpired)` stopped the child process tree at `3000 ms` and kept the valid Turn-1 answer untouched.
