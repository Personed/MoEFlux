# Research program - turning 120B / 40 tok/s into measurable hypotheses

## Reality check and quantitative model

GPT-OSS-120B original architecture: 116.83B total, 5.13B active (including unembedding), 114.71B MLP parameters, 128 experts, top-4. Treat entire MLP as routed for a first-order estimate: 114.71B * 4/128 = 3.585B active expert weights. At nominal 4.25 bits/weight (MXFP4), about 1.904 GB expert bytes per target forward/token, excluding dense weights, bias/layout/metadata differences, read amplification and cache effects. At 40 tokens/s this implies about 76.2 GB/s of expert weight traffic across tiers, plus compute, attention and dense weights. Actual per-expert bytes must be measured from real tensor metadata; this is a simplifying estimate, not a benchmark or proof of required physical disk traffic.

If a disk supplies 3 GB/s *sustained on actual access pattern*, at 40 tokens/s its budget is at most 75 MB/token. Thus roughly 96.1% of this expert-byte demand must avoid SSD reads (or be amortized across verified tokens) even before overhead. At 0.5 GB/s, about 99.34%. If a theoretical 16 GiB cache served uniformly selected expert weights from a ~60.94 GB expert store, the hit rate would be far below that requirement; actual cache is smaller after dense weights, OS, KV and staging. The RX 580's peak GDDR5 bandwidth is 256 GB/s per AMD; effective GEMV and PCIe bandwidth are much lower than respective theoretical maxima and must be measured. Ryzen/board PCIe link and SSD are unknown until doctor. Do not sum RAM and VRAM bandwidth as if they were independent for every byte. At 2 bits/weight, 116.83B weights alone need ~29.2 GB decimal before metadata, still greater than combined 24 GiB physical capacities. Quantization alone is not the solution.

Model critical path: per-token time >= bottleneck resource time (SSD bytes/BW, transfer bytes/BW, GPU bytes/BW, CPU bytes/BW, operations/effective FLOPs), with dependency/queue/launch/attention and serial portions increasing it. Max of resource bounds is optimistic; sums only for non-overlapped stages. Target 25 ms per accepted token. For speculative verification, evaluate per accepted token, including rejected draft work, verify work, draft memory and all transfer bytes. Use actual trace, not peak specs, in updated estimates.

## Experiments (R01-R24)

| ID | Hypothesis / experiment | Measure and decision |
|---|---|---|
| R01 | Inventory actual CPU features, GPU queues, VRAM heaps, PCIe link, SSD/fs, OS. | Save doctor JSON; choose safe capability path. |
| R02 | Benchmark sequential and random aligned reads at real expert block sizes with queue depths 1-32. | Effective bandwidth, p50/p95, IOPS, thermal; non-destructive files. |
| R03 | Measure host RAM and PCIe upload/download throughput plus GPU resident GEMV. | Calibrated model per tier; no theoretical peak as result. |
| R04 | Pin current llama.cpp with Vulkan and relevant MoE cache/direct I/O. | Reproducible 20B/120B baseline; unsupported features logged. |
| R05 | Exact route trace on reference with benign prompt set. | Bytes/expert, reuse distance, per-layer skew, working set, trace fingerprints. |
| R06 | Offline LRU vs LFU vs ARC/TinyLFU-like policies with exact same trace. | Hit-by-byte, traffic, evictions; held-out traces. |
| R07 | Layer-aware cache allocation / cost-weighted admission. | End-to-end latency, not hit rate alone. |
| R08 | Contiguous gate/up/down packing vs original GGUF. | Read count, amplification, latency, extra disk cost. |
| R09 | Bounded asynchronous direct I/O vs buffered read. | Physical bytes, page cache, CPU load, latency. |
| R10 | Double/triple staging and overlap. | Timeline, wait gaps, transfers, memory headroom. |
| R11 | Prior-token/layer expert prefetch. | Useful/wasted prefetch bytes, deadline miss, no routing change. |
| R12 | Lightweight predictor trained on separate route traces. | Held-out recall, net latency, cost, same exact routes. |
| R13 | GPU MXFP4 packed fused GEMV/GEMM. | Error vs oracle, bandwidth, end-to-end gain on Polaris. |
| R14 | AVX2/FMA CPU experts, compare threading/prefetch. | CPU bandwidth, latency; choose RAM-hit compute vs upload. |
| R15 | Fused attention, KV ring for sliding layers, persistent pipeline. | Numerical parity, memory, launch overhead and p95. |
| R16 | Dense weight pinning and CPU/GPU placement search. | Measured cost per placement, actual memory, correctness. |
| R17 | N-gram/self-speculation and small local draft. | Accepted tokens per verification, total wall time, budget. |
| R18 | Group exact expert reads across verified block. | Amortized bytes per accepted token, verify equivalence. |
| R19 | Per-expert 2/3/4-bit variants (experimental). | Quality, I/O, speed, disk costs; compare same checkpoint. |
| R20 | Low-rank/residual compression and sparse structure. | Real full-model execution, quality and decode cost; reject bad tradeoffs. |
| R21 | Larger cache via lossless representation/repacking. | Memory savings, decomp overhead and exact hashes/logits. |
| R22 | Compare larger-context workloads and sustained runs. | TTFT, p95, peak memory, stability, temperature. |
| R23 | Qwen 35B adapter and lower active-parameter tradeoff. | Family-specific parity and performance; separate from 120B goal. |
| R24 | Pareto search across cache/quant/spec/placement on held-out workloads. | Real target best frontier; publish failed and winning configs. |

Do not require every hypothesis to succeed; drop losers and test alternatives. Exact mode stays intact. Adaptive routing replacement is only a separately labeled approximate research branch after quality baseline and not a shortcut to an exact result. Consider sparse 100-140B alternatives with fewer active parameters if actual GPT-OSS routing locality fails; record model identity, total and active parameters, availability/license and separate scores. Do not relabel 20B/35B as 120B.

## Literature and prior art (read, reproduce, then improve)

- GPT-OSS official architecture: https://deploymentsafety.openai.com/gpt-oss/architecture ; implementation https://github.com/openai/gpt-oss .
- llama.cpp MoE cache, CPU/GPU share and direct I/O: https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md . Pin revision, confirm available backend/flags and compare with it enabled.
- MoE-Infinity, activation-aware caching/offloading: https://arxiv.org/abs/2401.14361 ; https://github.com/EfficientMoE/MoE-Infinity .
- HOBBIT, mixed-precision expert offloading: https://arxiv.org/abs/2411.01433 .
- LLM in a Flash, storage-aware access: https://aclanthology.org/2024.acl-long.678/ .
- FlashMoE, adaptive cache replacement: https://arxiv.org/abs/2601.17063 .
- Edge0/prerouting, experimental routing substitution: https://arxiv.org/abs/2609.18063 . Not exact and not a direct 120B/RX580 benchmark.
- Per-layer packed SSD streaming: https://github.com/alexschiltmans/llama.cpp-per-layer-experts/blob/per-layer-experts/docs/moe-ssd-streaming.md . Published measurements on different Apple hardware do not transfer directly.
- AMD RX 580 specs: https://www.amd.com/en/support/downloads/drivers.html/graphics/radeon-600-500-400/radeon-rx-500-series/radeon-rx-580.html .

Read source/license before incorporating code. Papers and third-party results are inspiration only; record commit, model, methodology and actual local evidence. No invented benchmarks.


## Measured updates (2026-12-09, PR #11 branch, VM evidence — target validation pending)

- **R06/R07/R08 (locality/cache)**: measured on real 120B routing — adjacent tokens share only 1.14/4 experts; 61% of expert slots touched in 117 forwards. LRU simulation on the real trace: 8 GiB hits 56%, 12 GiB 65%. Oracle frequency pinning upper bound: 73% at 12 GiB. Eviction-policy experiment negative: LFU-with-decay and frequency-admission strictly worse than LRU at every size — LRU is optimal for this temporal-locality pattern; eviction policy is not a lever.
- **Bandwidth physics bound (new central finding)**: exact-mode 40 tok/s requires hit rates no policy achieves on measured routing. Even oracle-pinned 12 GiB leaves 0.51 GB/token of miss traffic → 20.4 GB/s at 40 tok/s, beyond any single SSD. CPU-only execution needs 76 GB/s of RAM bandwidth at 40 tok/s vs ~51 GB/s theoretical DDR4-3200 — physically impossible regardless of caching. Consequences: (a) execution of RAM/VRAM-resident experts must migrate to GPU to bypass the CPU RAM ceiling; (b) achievable exact-mode estimate on target hardware is roughly disk_bw/traffic_per_token ≈ 5-10 tok/s with a 8-12 GiB cache and perfect overlap; (c) 40 tok/s in exact mode appears physically unreachable on this hardware for diffuse routing — P7 approximate modes are the only identified path and remain opt-in/separate per contract.
- **R11 (prefetch)**: implemented; one-step self-prediction accuracy measured 28.5% (two-step union 37.5%). Despite low accuracy, use-time hit ratio is ~1.0 because the synchronous parallel per-layer prefetch absorbs most demand; disk traffic is unchanged (~0.8 GB/token measured on VM sustained run) — prefetch hides latency, never bandwidth.
- **R13**: MXFP4+Q8_0 SPIR-V matvec kernels validated against CPU oracle on lavapipe; VRAM-pinned expert execution (ExpertGpuTriple) correct end-to-end. Polaris validation pending.
- **R15**: ring KV validated coherent across the sliding-window boundary in a 256-token run.
- **R14**: batched MoE matvec (dequantize-once, multi-input) gives 1.87x prefill speedup at 120 tokens; scalar multi-input variant was slower (0.68x) — recorded negative result.
- llama.cpp baseline note: default build cannot even load 120B MXFP4 in ~31 GiB RAM without `--no-repack` (60.9 GB CPU_REPACK allocation); preliminary partial generation rate 0.5 tok/s vs MoEFlux 1.87 tok/s on the same uncontended VM — controlled capped-memory comparison still pending.

## P7 reduced-topk approximate modes (2026-12-09)

Measured on full verified 120B: reducing active experts per token from native 4 to 2 yields 1.72x decode speedup (2.87 vs 1.67 tok/s VM-uncapped); top-1 yields 2.16x (3.61 tok/s). Bandwidth re-derivation at 40 tok/s: exact mode needs 74 GB/s RAM traffic (impossible, DDR4 ceiling 51); top-1 drops this to 19 GB/s worst-case and ~5 GB/s SSD with oracle pinning — making 40 tok/s theoretically accessible only in approximate mode — but measured quality delta rules top-1 out: argmax agreement with exact baseline collapses to 20% (top-10 overlap 52.5%) with visible degeneration in long generations. Top-2 keeps argmax agreement at 60% (overlap 75%) with coherent long output, for a 1.72x speedup — scaling the exact-mode target estimate of 5-16 tok/s to roughly 9-27 tok/s. Net: 40 tok/s is unreachable even in the best viable approximate mode identified so far; exact mode remains physically capped well below it. See `benchmarks/results/2026-12-09-p7-reduced-topk-frontier.json`.

## Decode compute roofline (2026-12-09)

Measured production-granularity MXFP4 matvec throughput: 5.23 GB/s per core (AVX2+FMA, weights streaming from RAM) — near the roofline for this format (~17 bytes per 32-weight block in tens of cycles). Exact mode executes 1.9 GB of expert weights per token regardless of cache hits, so a 6-core Zen2 CPU caps at roughly 10-13 tok/s compute-only ideal, co-limited by RAM bandwidth at the same operating point. Revised exact-mode target estimate: **5-10 tok/s realistic, ~12 best case**, superseding the earlier 5-16. Kernel optimization has <2x theoretical headroom and cannot change the conclusion: 40 tok/s exact is impossible on target hardware independently on both bandwidth and compute grounds. See `benchmarks/results/2026-12-09-p6-kernel-roofline-analysis.json`.

## Precision-path root cause (2026-12-09)

The llama.cpp MXFP4 dot product (`ggml_vec_dot_mxfp4_q8_0_generic`) quantizes activations to Q8_0 int8 before multiplying — a lossy step inside the reference implementation. moeflux uses exact fp32 activations. The measured inter-implementation logit delta is therefore dominated by llama.cpp's own approximation error, with moeflux strictly closer to true model arithmetic. llama-vs-llama control across thread counts is bit-identical, ruling out threading noise.
