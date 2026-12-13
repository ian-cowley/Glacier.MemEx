# Glacier.MemEx Architecture

`MemExEngine` scores every stored `EpisodicTrace` across four normalized signals and packs the highest-utility subset into a formatted context window within the target token budget.

---

## Scoring & Packing Pipeline

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {
  'background': '#0f1014',
  'primaryColor': '#181a20',
  'primaryTextColor': '#e5e7eb',
  'primaryBorderColor': '#06b6d4',
  'lineColor': '#8b93a3',
  'secondaryColor': '#131419',
  'tertiaryColor': '#1e2028',
  'fontFamily': 'Inter, Segoe UI, sans-serif'
}}}%%
flowchart LR
    Traces["EpisodicTrace Store"] --> Decay["PowerLawDecayCalculator (ACT-R B_i(t))"]
    Traces --> Vec["TwoTierVectorFilter (FWHT 1-bit Hamming -> FP32 Cosine)"]
    Traces --> Graph["EntityCsrGraph + HippoRagSpreadingActivation (CSR PPR)"]
    Traces --> Imp["BaseImportance Weight"]
    Decay --> Utility["Composite Utility u_i = exp(A_i(t))"]
    Vec --> Utility
    Graph --> Utility
    Imp --> Utility
    Utility --> Pack["KnapsackPromptPacker (0/1 DP or Greedy)"]
    Pack --> Fold["BreadcrumbTreeFolder + TokenBudget"]
```

---

## Subsystems

### 1. Temporal Recency (`PowerLawDecayCalculator`)

Computes ACT-R base-level activation across creation and retrieval access history:

$$B_i(t) = \ln \sum_k (t - t_k + \tau)^{-d}$$

`PowerLawDecayCalculator` maps $B_i(t)$ through a sigmoid into $[0, 1]$, capturing both recency and access frequency.

### 2. Two-Tier Vector Recall (`TwoTierVectorFilter`)

- **Tier 1 (Coarse Binary Filter):** Quantizes embeddings via deterministic randomized Hadamard rotation (`HadamardProjection.RotateAndBinarize`) into packed 64-bit binary codes (`BinaryEmbedding`) and filters candidates with SIMD Hamming distance (`DistanceKernels.HammingDistance`) inside bounded pooled heaps (`BoundedTopKHeaps`).
- **Tier 2 (Exact Re-Ranking & Angular Fallback):** Re-ranks the top `CoarseCandidateLimit` matches using exact FP32 dot product / cosine similarity (`DistanceKernels.DotProduct` with overflow-safe `double` fallback). Valid-dimension traces outside the coarse limit receive Charikar's angular cosine estimate (`HadamardProjection.EstimateCosineFromHamming`), while unembedded or mismatched traces score `0.0`.

### 3. Associative Entity Graph (`EntityCsrGraph` & `HippoRagSpreadingActivation`)

- Builds and caches a 1-based Compressed Sparse Row entity co-occurrence graph (`EntityCsrGraph.Build`) versioned against `_topologyVersion` and invalidated automatically on entity-bearing `StoreTrace`, `PruneTraces`, and `PruneDecayedTraces` mutations.
- Executes contiguous-span `CsrKernels.PersonalizedPageRank` (`Glacier.Graph`), teleporting dangling-node probability mass back to the normalized query seed vector $p_0$.

### 4. Knapsack Prompt Packing (`KnapsackPromptPacker` & `BreadcrumbTreeFolder`)

Combines weighted signals into $u_i = \exp(A_i(t))$ and solves an `ArrayPool`-backed 0/1 dynamic-programming knapsack (falling back to density-greedy vs. best-single approximation above `200,000` DP table cells). `BreadcrumbTreeFolder` formats hierarchical breadcrumb headers while counting formatting overhead via `ITokenEstimator` / `TokenBudget`, optionally applying adaptive `FoldDeepSubtrees` folding to guarantee `TotalTokens <= maxTokens`.

### 5. Gateway Proxy, Domain/Utility Gating & Stream Tee (`Glacier.MemEx.Gateway`)

- **Prefix-Cache Stability (`SessionMemoryCache`):** Keys sessions by `SHA256(system_text + "\0" + first_user_text)` in a 64-entry LRU so Turn-1 recalled context remains byte-identical across turns 2..N.
- **Post-Ranking Gates (`MemExStore`):** Applies utility suppression (`times_injected >= 2`, `followthrough == 0`, `utility < 0.25`) and domain overlap filtering (`>= 1` non-generic domain entity or `>= 2` significant terms with cosine `>= 0.05`, unless `"GlobalPreference"` is in `Breadcrumbs`) before final token packing.
- **Non-Blocking SSE Tee (`SseResponseTee` + `StreamingToolCallSanitizer`):** Tees upstream SSE chunks through a stateful `UTF-8 Decoder` and partial-tag hold buffer (`PartialTagSuffixLen`), extracting tool calls and `timings` while preserving RFC 8259 surrogate pairs.
- **Idle Sleep Consolidation (`DreamConsolidator`):** Triggers after `--dream-idle-sec` of inactivity to distill unconsolidated raw traces into `Dream` memories and prune consolidated raw entries via `PruneTraces`.

---

## 6. Pattern B+ Symbolic Verification (`Glacier.MemEx.Gateway`)

When `--enable-symbolic-verifier` is active, the gateway adds an opt-in neuro-symbolic verification loop after Turn 1 without altering the Turn-1 prompt prefix.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {
  'background': '#0f1014',
  'primaryColor': '#181a20',
  'primaryTextColor': '#e5e7eb',
  'primaryBorderColor': '#06b6d4',
  'lineColor': '#8b93a3',
  'secondaryColor': '#131419',
  'tertiaryColor': '#1e2028',
  'fontFamily': 'Inter, Segoe UI, sans-serif'
}}}%%
flowchart TD
    T1["Turn 1: Upstream LLM (Untouched, tools=[])"] --> Trig["SymbolicTrigger.Evaluate"]
    Trig -->|Skip: prose / client tools| OutOrig["Emit Unmodified Turn 1"]
    Trig -->|Checker: CSP / SQL / Exact Math| T2Chk["Turn 2: Fenced Python assert Checker (tools=[])"]
    Trig -->|SolverFallback: Symbolic UNSAT or length| T3Sol["Python Solver (<= 2 runs, tools=[])"]
    T2Chk --> Box1["PythonSandboxRunner (-I -S, 4-Layer Isolated)"]
    Box1 -->|Pass or Crash/Timeout| OutOrig
    Box1 -->|Clean AssertionError / VIOLATION| T3Sol
    T3Sol --> Box2["PythonSandboxRunner"]
    Box2 -->|Crash / UNSAT / Empty| OutOrig
    Box2 -->|Verified Stdout| T4Fin["Finalize Turn (Format Verified Output)"]
    T4Fin -->|Invalid JSON when JSON required| OutOrig
    T4Fin -->|Valid| OutOverride["Replace (stream=false) or Append Verified Correction before [DONE] (stream=true)"]
```

### Design Invariants

- **Zero-`# Tools` KV-Cache Preservation:** OpenAI tool schemas injected into the system prompt shift token positions near token 12 and bust the GPU prefix cache. `SymbolicVerifierMiddleware.BuildFollowUpPayload` omits `tools`, `functions`, `stop`, `n`, `max_completion_tokens`, and `logprobs` on follow-up turns, and strips `response_format` on checker and solver calls so grammar constraints never block fenced Python emission. Follow-up user prompts append strictly to the tail of the unmodified Turn-1 transcript, preserving `100%` of Turn-1 tokens in the upstream KV cache.
- **NP-Verifier Asymmetry:** Checking a candidate answer with a short `assert` script is simpler and less error-prone than solving from scratch. `SymbolicTrigger` routes candidate symbolic answers to the `Checker` path first (`<= 25` lines of `assert` checks). The gateway invokes the Python solver only when Turn 2 raises a clean `AssertionError` / `VIOLATION:`, or when Turn 1 truncated (`finish_reason == "length"`) or claimed a formal CSP was `UNSAT`.
- **Fail-Open & Symmetric Revert Guards:** Any checker pass, syntax error, runtime crash, sandbox block, or timeout keeps Turn 1 untouched. After a clean counterexample, the solver may retry once on runtime/syntax errors (such as `KeyError`). If the solver fails, prints `CONFIRMED_UNSAT`, or produces invalid JSON on a JSON-required prompt, the middleware reverts to Turn 1.
- **4-Layer Pure-CPU Python Sandbox (`PythonSandboxRunner`):** Untrusted code passes via UTF-8 `stdin` into `python -I -S` using `ArgumentList` only inside a fresh temporary directory removed in `finally`, with a cleared environment and `Kill(entireProcessTree: true)` on timeout. Four layers isolate execution:
  1. **OS resource caps:** Linux `RLIMIT_CPU` (`3s`) and `RLIMIT_AS` (`512 MiB`) plus wall-clock timeout (`--verifier-timeout-ms`, default `3000`).
  2. **Pre-exec static AST audit (`_audit_ast`):** Allows 19 pure-CPU stdlib modules, blocks star imports, relative imports, dotted submodules, private non-`self` attributes, unsafe dunder definitions (`__setattr__`, `__getattribute__`, `__reduce__`), custom metaclasses, and reflection/I/O names.
  3. **Hardened runtime proxies (`_safe_import`, `_make_safe_sqlite3`, `_safe_build_class`):** Wraps whitelisted modules in public-only non-module `types.ModuleType` proxies (stripping `attrgetter`, `methodcaller`, `update_wrapper`, `wraps`, `singledispatch`, `file_digest`, `SystemRandom`, `json.load`/`dump`). Restricts `sqlite3` to `:memory:` (`uri=False`) with `set_authorizer` denying `SQLITE_ATTACH`, `SQLITE_DETACH`, and write `PRAGMA`s, behind `_SafeConnection` and `_SafeCursor` proxies.
  4. **CPython runtime audit hook (`sys.addaudithook`):** Armed immediately before `exec()` via an unreachable closure flag, blocking `open`, `os.*`, `subprocess.*`, `socket.*`, `ctypes.*`, `shutil.*`, `winreg.*`, `sys._getframe`, `sqlite3.enable_load_extension`, and non-memory `sqlite3.connect`.
- **Streaming SSE `[DONE]` Hold (`SseDoneHoldRelay`):** For `stream=true`, Turn-1 bytes flush immediately to the client at full upstream speed. The line-framed relay holds only the terminal `data: [DONE]` marker (handling arbitrary TCP chunk splits). On a verified override, the gateway writes one standard OpenAI SSE chunk prefixed with `\n\n> **[Verified Correction]**\n`, then releases `data: [DONE]\n\n`.
