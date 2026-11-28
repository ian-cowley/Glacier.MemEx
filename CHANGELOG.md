# Changelog

All notable changes to `Glacier.MemEx` are documented here.

## v1.2.3

- Added cached 1-based CSR entity graph construction (`EntityCsrGraph`) for `HippoRagSpreadingActivation` Personalized PageRank with seed-teleport dangling-mass handling.
- Added two-tier FWHT 1-bit + FP32 vector recall with bounded pooled heaps (`BoundedTopKHeaps`) and Charikar angular fallback scoring.
- Enforced full formatted header and content token accounting in `BreadcrumbTreeFolder` and `KnapsackPromptPacker`.
- Pruned unused package dependencies.
