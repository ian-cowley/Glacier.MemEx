# Changelog

All notable changes to `Glacier.MemEx` are documented here.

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
