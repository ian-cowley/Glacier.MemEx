# Glacier.MemEx Architecture

`MemExEngine` scores every stored `EpisodicTrace` across four normalized signals and packs the highest-utility subset into a formatted context window within the target token budget.

---

## Scoring & Packing Pipeline

```mermaid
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
