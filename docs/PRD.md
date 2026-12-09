# PRD - MoeFlux

Version 0.1 | 2026-12-09 | Status: research specification

## Problem

Sparse MoE models reduce compute per token but still require many weights to remain accessible. Conventional fully resident inference is inaccessible to 16 GiB/8 GiB machines, and naive paging cannot supply many small expert transfers at useful speed. Existing runtimes already implement offloading, expert caching and increasingly direct I/O; the project must demonstrate measured incremental value over a current pinned baseline, not market old features as new.

## Users and scope

Primary: developers and researchers with older consumer x86-64 hardware, especially AMD Polaris. Secondary: local agent applications via OpenAI-compatible endpoint, including Praxis; no mandatory dependency on Praxis. Text inference only initially. Linux first; CPU-only reference and Windows portability. Later Qwen-family adapter, additional GPUs, and optional model-specific memory features. Out of scope for v0: training general LLMs, distributed serving, GUI, multimodal input, model behavior modification, remote inference, OS/kernel replacement, unsupported direct SSD-to-GPU DMA assumptions.

## Product objectives

| ID | Requirement | Acceptance evidence |
|---|---|---|
| F01 | Inspect and import single/split GGUF, preserve model/tokenizer/template metadata, index individual expert tensors. | Fixture tests, malformed input rejection, shard hashes, matching tensor bytes. |
| F02 | Native CPU reference implements GPT-OSS 20B and 120B architecture. | Layer and logits parity vs pinned reference for identical quantized weights. |
| F03 | Quantized Vulkan execution on RX 580 with CPU fallback. | GPU parity on MXFP4 GEMV, norm, routing, attention and full tokens; capability report. |
| F04 | Bounded disk-backed expert store with async prefetch, coalescing, checksums and direct I/O fallback. | Full-model execution exceeding combined residency; read trace and memory peaks. |
| F05 | VRAM/RAM/disk adaptive placement, eviction and exact prefetch. | Trace replay; real hit-by-byte and bandwidth improvements; correctness on cache misses. |
| F06 | Streaming one-session generation, Harmony parsing, cancellation and explicit errors. | CLI and API end-to-end tests; no hidden draft counting. |
| F07 | Verified speculative generation optional, memory-budgeted. | Target verification and accepted token counters, same greedy outputs, sampling correctness. |
| F08 | Hardware/benchmark CLI and machine-readable evidence. | Reproducible cold/warm runs, schema validation, raw logs. |
| F09 | Named approximate compression experiments. | Separate artifact/quality report, exact mode unaffected, no hidden substitutions. |
| F10 | Portable backends and text Qwen adapter after core vertical slice. | CPU/Vulkan portability tests; model-specific parity. |

## Nonfunctional requirements

- Local execution: offline inference after authorized model download; API binds loopback by default. Model data never sent to external services. Clear model/template selection.
- Memory: physical 16 GiB host, 8 GiB VRAM. Conservative initial budgets: 12 GiB total workload-attributable host memory and 6.5 GiB GPU allocation/residency, including caches, staging and transients; measure actual limits and retain OS/display reserves. Set stricter budgets where hardware reports lower memory. No OS swap growth or eviction thrash in qualifying tests. Hard cap enforcement via allocator + platform accounting; fail individual requests safely under pressure and adapt context if explicitly allowed.
- Correctness: deterministic greedy tokens under identical inputs for oracle parity; track numerical tolerances, top-k, logits divergence and downstream quality against same checkpoint. No silent fallback to a different model or routing semantics. Stable prompt formats including GPT-OSS Harmony.
- Performance: single-session accepted generation, not prefill or aggregated batch. Profile real 120B model at 4k context capacity / 1024 input / 256 output; stretch 40 tokens/s median over declared warm trials with cold reported. Sustained 2048 output token run and separate 8k/16k context trials. TTFT, p50/p95 inter-token latency, model load, power, memory, disk and PCIe traffic reported. A 20B speed result does not establish 120B success.
- Reliability: malformed inputs handled, bounded queues, timeouts, no deadlocks, cancellation frees resources, no stale KV on model switch. Document supported quantization and capabilities; unknown variants rejected explicitly.
- Usability: model manifest download/import instructions; one CLI invocation for generation; stable JSON output; no Python requirement in production. Documentation in English for agent portability.
- Maintainability: Rust workspace, pinned dependencies, CI, explicit unsafe boundaries, benchmark baselines and versioned on-disk formats. License/SBOM audit and third-party notices before releases.

## Success tiers (not stop gates)

A: full-model load and at least 256 genuine tokens under caps, regardless of speed, with parity evidence. B: sustained 10 tok/s, C: 20, D: 30, E: 40 stretch; each measured using the protocol. Keep pursuing E regardless of earlier tier reached. Exact and approximate results are separate tracks. Approximate results may count toward a labeled research target only with disclosed quality and true full-model execution; cannot claim equivalence to exact MXFP4. No guarantee E is physically feasible on Polaris. Report throughput versus bandwidth bounds, not extrapolations.

## Release definition

A practical first release needs documented install, target model manifest, deterministic CPU reference, verified GPU execution, bounded memory, CLI, reproducible results and accurate known limitations. Do not delay useful partial releases waiting for E. An aspirational milestone never overrides factual reporting.
