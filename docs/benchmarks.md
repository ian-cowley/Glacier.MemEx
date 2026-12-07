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
