# Roadmap / executable backlog

Phases describe dependencies, not human approval gates. Run independent work concurrently. Progress is evidence-based; do not block all work on missing hardware or an unproductive experiment.

| Phase | Work packages / deliverables | Evidence |
|---|---|---|
| P0 | Create Rust workspace, pin toolchain/deps, doctor, model manifest, fixture generator, current llama.cpp baseline scripts. Run R01-R05. | CI, machine inventory, model revision and byte manifests, reference logs or explicit local blocker. |
| P1 | Safe GGUF parser/split files, tensor/expert indexing, scalar quant decode, CPU kernel oracle, tiny synthetic graph. | Parser tests/fuzz, checked bytes, golden numerical fixture. |
| P2 | GPT-OSS 20B CPU vertical slice: exact graph, KV, tokenizer/Harmony, CLI sampling, reference parity. | Real 20B text generation with bounded memory and reference comparison. |
| P3 | Vulkan device init, MXFP4 fused GEMV, attention/router/residual/logits, capability fallbacks, CPU/GPU parity. | RX580 or clearly labeled other GPU kernels and real 20B run; R03/R13-R15. |
| P4 | SSD-backed expert loader, packing, bounded queues/staging, tiered cache, trace replay and cost model. | Synthetic stress and real above-RAM load; R06-R12. |
| P5 | GPT-OSS 120B full model with exact router, no swap, correct token generation, caps; tune placement. | 256+ genuine tokens, raw evidence, tier A; R16. |
| P6 | Optimization loop toward 10/20/30/40 tokens/s: fused pipelines, cache/admission, async overlap, verified speculation and reuse. | Per-change real A/B, quality checks, R17/R18/R21/R22/R24. |
| P7 | Experimental mixed-precision/compression and alternative large sparse models only if useful. Preserve exact mode. | Separate fingerprints, measured quality/speed frontier; R19/R20. |
| P8 | Local API, cancel/stability, install docs, release, Windows portability, Qwen text adapter. Work API/docs in parallel. | E2E tests, target/alternate reports, R23. |
| P9 | Reproduce final benchmark suite on target PC, publish honest results, next bottleneck and reusable tooling. | BENCHMARK qualification, no unsupported claims. |

## Initial detailed tasks

- P0.1 Rust workspace and minimal CI; P0.2 doctor JSON; P0.3 lock model/source manifests; P0.4 baseline build script; P0.5 hardware and IO calibration; P0.6 trace format, simulator and held-out prompts.
- P1.1 GGUF parser; P1.2 split shards + index; P1.3 MXFP4 scalar; P1.4 AVX2 dot; P1.5 malformed fixtures; P1.6 packed-store version/checksums.
- P2.1 model config; P2.2 attention+RoPE+sinks; P2.3 router and expert math; P2.4 KV; P2.5 tokenization/Harmony; P2.6 reference parity and generation.
- P3.1 Vulkan probes; P3.2 buffer allocator; P3.3 fused kernels; P3.4 command/fence reuse; P3.5 transfers and CPU fallback; P3.6 RX580 test lane.
- P4.1 bounded I/O; P4.2 aligned direct reads; P4.3 cache leases; P4.4 eviction/admission; P4.5 exact prefetch; P4.6 trace simulator vs measured.
- P5.1 target import; P5.2 budget enforcement; P5.3 first real full-model tokens; P5.4 long-run test; P5.5 quality validation.
- P6.1 profile critical path; P6.2 placement sweep; P6.3 prefetch experiments; P6.4 verified speculation; P6.5 expert reuse; P6.6 tune and report target tiers.
- P7.1 quant variants; P7.2 quality gates; P7.3 optional compression; P7.4 alternative 100-140B research.
- P8.1 CLI/API; P8.2 SSE cancellation; P8.3 security/packaging; P8.4 Windows; P8.5 Qwen adapter; P8.6 third-party licenses.
- P9.1 held-out suite; P9.2 cold/warm/sustained; P9.3 raw results; P9.4 public documentation with accurate limitations.

Implement small vertical slices and independently benchmark each. If target hardware absent, build `doctor`, scripts, parity tests and replay, run smaller tests where authorized, then provide a single command bundle for real target validation. Never mark P5/P9 complete on CI alone. The target is ambitious; a physically constrained result is valuable evidence, not a reason to fake improvement.
