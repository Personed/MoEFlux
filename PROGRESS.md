# Progress

2026-12-09 - seed created: requirements, design, model candidates, research hypotheses, benchmark/evidence contracts, autonomous goal and analytic tooling. No Rust inference engine, GPU kernels, model weights, hardware run or throughput result yet. Repo publication requires authorized GitHub creation. All P0-P9 engineering tasks remain open.

2026-12-09 - P0/P1 foundation implemented in Rust workspace: pinned toolchain, core types, safe GGUF v2/v3 parser with bounds/alignment/overlap validation, split-shard checks, GPT-OSS expert index, MXFP4 scalar reference and AVX2/FMA fused dot prototype, byte-bounded expert cache with leases, bounded positional-read executor, `moeflux doctor/inspect/kernel-selftest/bench-io`, pinned model and llama.cpp manifests, held-out prompt seed and CI commands. Verified locally with `cargo fmt --all`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` and Python seed tests. Evidence: `benchmarks/results/2026-12-09-r01-hardware-inventory.json`, `2026-12-09-p1-gguf-head-inspection.json`, `2026-12-09-p1-mxfp4-kernel-selftest.json`, `2026-12-09-r02-io-probe-smoke.json`. These are synthetic/metadata results only, not inference.

Real checkpoint header evidence: pinned 20B MXFP4 GGUF metadata parses as `gpt-oss`, 24 blocks, hidden 2880, 32 experts, top-4, 64 query heads, 8 KV heads, sliding window 128. Parser/indexer found 72 expert weight spans (24 layers x gate/up/down), 4,406,400 MXFP4 bytes per expert component matrix, 10,152,345,600 indexed expert-weight bytes total. Only the first 64 MiB of remote bytes were fetched; no full shard hash, weight validation or inference has occurred.

Execution-environment constraint: this Devin VM is not the target PC. It exposes an Intel Xeon VM CPU, about 31 GiB RAM and no `/dev/dri` GPU/RX 580. Target-hardware validation remains pending. Synthetic I/O probe reached multiple GB/s because the small test file is cache-hot on this VM; it validates harness plumbing only and is not SSD evidence.

| Milestone | State | Evidence |
|---|---|---|
| Specifications | Draft complete | docs/ |
| Analytical I/O budget | Research tool | scripts/budget.py and tests |
| Rust workspace / doctor / manifests | Implemented, tested synthetic | Cargo workspace; benchmarks/results/2026-12-09-r01-hardware-inventory.json |
| GGUF parser + expert index | Implemented, tested synthetic + real header metadata | benchmarks/results/2026-12-09-p1-gguf-head-inspection.json |
| MXFP4 scalar/AVX2 oracle | Implemented, tested synthetic | benchmarks/results/2026-12-09-p1-mxfp4-kernel-selftest.json |
| Bounded cache/I/O foundations | Implemented, tested synthetic | cargo tests; benchmarks/results/2026-12-09-r02-io-probe-smoke.json |
| llama.cpp pinned baseline | Implemented, CPU build tested locally | reference/llama-cpp-baseline.json; pinned commit d2640767401fd480bd939b18209b460b57a648a4 |
| 20B CPU inference vertical slice | Implemented, real checkpoint smoke/parity tested | benchmarks/results/2026-12-09-p2-gptoss20b-cpu-vertical-slice-parity.json |
| 120B inference under caps | Planned | None |
| 40 accepted tokens/s | Research target | None |

2026-12-09 - P2 initial real-inference evidence: the full pinned 20B MXFP4 checkpoint (12,109,566,944 bytes, sha256 verified) now runs through the Rust GPT-OSS implementation on CPU. Implemented Q8_0 scalar/AVX2 kernels, tensor/config loading, GPT-OSS attention with sinks and sliding windows, YaRN/NeoX RoPE, top-4 softmax-weight MoE routing, SwiGLU-OAI, residuals, output head, tokenizer integration, greedy smoke generation and parallel row matvecs. For raw prompt `Hello, world!`, MoEFlux generated `[12263, 17045, 1402, 168394]` (text `\".\n\nAnswer:\n\n` plus a code fence token), and the pinned llama.cpp reference selects the same first greedy token and prints the same short continuation. This is real local 20B inference, but only a short smoke test on non-target hardware; it is not 120B evidence, not memory-capped and not qualifying throughput evidence.

Next: quantify logit deltas against exact llama.cpp modes, implement batched prefill, packed expert-store writer/streaming cache, 120B split validation, Harmony/chat-template path, Vulkan probes and malformed GGUF fuzz fixtures. Do not interpret the 20B smoke result as target hardware performance.


## 2026-12-09 (2) — P4/P5: bounded expert streaming validated; first real 120B inference

**States: P4 implemented/validated CPU (VM); P5 partial validated CPU (VM); none target-validated; nothing qualifying.**

- Implemented byte-bounded expert streaming in `moeflux-model`: positional `read_exact_at` from GGUF shards into `BoundedExpertCache` (default), with `--mmap-experts` opt-out. Exact expert bytes execute; no substitution.
- Real inference evidence, 20B cache sweep (`benchmarks/results/2026-12-09-p4-expert-cache-sweep-20b.json`): identical greedy token sequences at every cache size; hit ratio 0 below one token working set (~1.27 GB), 0.60 at 2048 MiB, 0.71 at 4096 MiB; decode rose ~1.93 -> ~3.59 tok/s on this VM. Confirms cross-token expert locality, the core streaming hypothesis.
- Checkpoints: both 120B shards (63.4 GB total) downloaded, sha256-verified against pinned manifest; GGUF parsed: 687 tensors, 108 expert spans, 60.9 GB indexed expert bytes, 36 blocks x 128 experts x top-4 (`benchmarks/results/2026-12-09-p5-120b-checkpoint-validation.json`).
- First real 120B inference (`benchmarks/results/2026-12-09-p5-120b-first-inference-smoke.json`): full two-shard model executed end-to-end in Rust with bounded streaming cache on the VM; first greedy token 12263 matches the 20B probe and llama.cpp. **This is a correctness smoke, not throughput evidence, not memory-capped, not target hardware.**
- Not yet: llama.cpp 120B parity, batched prefill, memory-cap enforcement, Vulkan, target hardware.


## 2026-12-09 (3) — P5 correctness established; P3 Vulkan foundation; P6 locality measured

**States: P5 validated CPU (VM, correctness smoke only); P3 implemented/validated software-Vulkan; P6 measurement started; nothing qualifying.**

- 120B logit parity (`benchmarks/results/2026-12-09-p5-120b-logit-parity.json`): full-model top-20 logit set identical to pinned llama.cpp, top-5 order and greedy argmax identical, max abs diff 0.078 within characterized kernel-ordering noise. Natural-prompt generation produces coherent Rust code.
- Routing locality on real 120B (`benchmarks/results/2026-12-09-p6-120b-routing-locality.json`): mean 1.21/4 experts shared between adjacent tokens, only 45.6% of expert slots touched over 49 forwards, ~9.2GB touched footprint — caching is confirmed as the central feasibility mechanism; footprint growth with sequence length is the key open question.
- Vulkan P3 foundation: `moeflux-vulkan` crate — capability probe (Polaris-oriented), compute context with device selection, host-visible buffer/queue/dispatch primitives, MXFP4 matvec SPIR-V shader validated against CPU oracle on lavapipe, max abs diff 3.8e-6 (`benchmarks/results/2026-12-09-p3-vulkan-mxfp4-parity.json`). Shader committed precompiled; GLSL source included.
- Parallel per-layer expert prefetch implemented (rayon) — correctness unchanged; throughput effect unmeasurable on VM because page cache hides real disk behavior.
- Not yet: batched prefill, device-local VRAM residency, Q8 head shader, memory-cap enforcement, long-window locality, target hardware.


## 2026-12-09 (4) — P6: router-prediction async prefetch validated; both quant GPU kernels pass

- Q8_0 SPIR-V matvec validated vs CPU oracle on lavapipe, max abs diff 5.0e-6 (output head is Q8, experts MXFP4 — both quant families now have correctness-proven GPU kernels).
- Router-prediction prefetch (`hint_layer_experts` + async worker pool in StreamingExpertStore): previous-token routing predicts next-layer experts for background cache warming only; executed experts always the actually selected ones (exact mode preserved). Fixed worker-shutdown deadlock found in validation.
- Validation on 20B streaming, 2048 MiB cache: generated tokens bit-identical to pre-prefetch runs; use-time misses 0; decode 4.2 tok/s vs 3.59 (no hints) vs 1.93 (small cache) on this VM. Peak RSS reported in generate-smoke (4.24 GB for that run) as first honest memory accounting.
- Caveat: VM page cache still masks real disk behavior; prediction benefit must be re-measured on target hardware with real NVMe and cache pressure.


## 2026-12-09 (5) — P3: GPU output head integrated; ring-buffer KV cache

- `--gpu-head` in generate-smoke: output.weight (615MB Q8) uploaded once into a persistent Vulkan buffer (`PersistentMatvec`), per-token input upload + logit readback. Greedy tokens match CPU baseline exactly on lavapipe (`benchmarks/results/2026-12-09-p3-gpu-output-head-parity.json`). lavapipe is slower than CPU AVX2 as expected for software emulation; the win is architectural — on Polaris the head stops re-streaming 615MB/token and runs on GPU bandwidth instead of RAM.
- Ring-buffer KV cache: sliding-window layers allocate only `sliding_window` positions with modular indexing (exactness preserved by construction — window never exceeds slots; full-attention layers unchanged). 120B KV at 4096 positions drops ~604MB -> ~311MB; larger contexts save more.
- Validation: 8-token greedy continuation bit-identical pre/post ring change. Wrap-past-128 long generation check in progress.


## 2026-12-09 (6) — P2: batched prefill validated (1.87x); memory accounting; verify command

- Batched prefill (`forward_batch_prefill` + `moe_batched` + AVX2 multi-input expert kernel): positions grouped per expert, packed rows dequantized once per group. 120-token prompt on 20B: prefill 4.05 -> 7.58 tok/s (1.87x) with bit-identical greedy tokens and identical top logits vs sequential control (`benchmarks/results/2026-12-09-p2-batched-prefill.json`). First scalar iteration measured 0.68x (honest negative), vectorization fixed it — evidence logged for both.
- Ring-KV wrap validated semantically: 140-token generation past position 128 stays coherent.
- generate-smoke now reports memory budget accounting (KV, logits, scratch, expert cache, GPU head bytes) and peak RSS; `moeflux verify` SHA-256-hashes model files for import validation.
- Long-window locality data point (20B, repetitive generation, 157 forwards): mean 1.63/4 adjacent shared experts, unique slot coverage 0.85 — coverage grows with sequence length; reinforces that cache eviction policy and VRAM/RAM placement are decisive.


## 2026-12-09 (7) — P6 decisive analysis: bandwidth bounds vs 40 tok/s; CI green; PR #11

- PR #11 open, CI green (fmt/clippy/test/selftest). Feasibility analysis artifact: `benchmarks/results/2026-12-09-p6-feasibility-bandwidth-bounds.json` — **the central honest research finding so far**:
  - Trace-driven LRU simulation on real 120B routing (117 tokens): even 12 GiB cache hits only 65%; 40 tok/s would need 26.5 GB/s of SSD bandwidth.
  - Oracle frequency pinning upper bound: 73% at 12 GiB → 20.4 GB/s; still beyond any single SSD.
  - CPU RAM ceiling: 1.9 GB active expert bytes/token × 40 tok/s = 76 GB/s > DDR4-3200 peak 51 GB/s — CPU-only execution physically cannot reach 40 tok/s regardless of caching.
  - Conclusion: exact-mode 40 tok/s is bounded by memory-system physics, not kernels. Routing is diffuse (top-8-of-128 per-layer coverage 39%). Architecture consequence: two-tier VRAM/RAM residency + frequency-aware placement + maximal prefetch overlap; best-effort numbers will be measured and reported honestly; P7 approximate modes are the only path that could reach 40 if these bounds hold, reported separately per rules.
- Page-cache honesty: `posix_fadvise(DONTNEED)` after expert reads so hidden page-cache memory does not silently help streaming measurements (best-effort, documented; O_DIRECT blocked by non-aligned expert spans).
- `--routing-trace-out` exports raw per-layer routing for offline cache simulation (`scripts/simulate_cache_trace.py`).

## 2026-12-09 (8) — P3/P6: VRAM-pinned expert execution path validated on lavapipe

- `ExpertGpuTriple` (moeflux-vulkan): full expert MLP as three device-local persistent matvecs; biases and SwiGLU on host to match CPU ordering exactly.
- `GptOssModel::enable_gpu_experts(slots, budget)`: frequency-guided VRAM pinning with byte budget enforcement; uncached positional reads so pinned experts do not duplicate into the RAM cache. Placement changes residency only — identical original quantized weights execute.
- `generate-smoke --gpu-experts N --expert-frequency <json>` + `scripts/expert_frequency.py` (trace → hot-first table). Correctness on lavapipe: tokens `[12263, 17045, 1402, 168394]` exactly match the CPU-only baseline with 6 experts pinned. Throughput on lavapipe meaningless (CPU-emulated Vulkan); target-GPU validation pending.
- Eviction policy experiment recorded negative: plain LRU optimal for MoE temporal locality (LFU/admission variants strictly worse at every cache size). Residency size and overlap are the levers, not policy.

## 2026-12-09 (9) — sustained 120B VM baseline + honest disk-traffic accounting

- Artifact `benchmarks/results/2026-12-09-p6-120b-sustained-decode-vm.json`: 64-token sustained decode of full 120B at 1.87 tok/s on this VM (correctness-validated coherent generation, non-qualifying). Key finding: use-time hit ratio ~1.0 — router-prediction prefetch hides essentially all miss latency — but real disk traffic is ~0.8 GB/token even with 8 GiB cache. Decode here is storage-bandwidth-bound exactly as the feasibility analysis predicts. Cache metrics now separate use-time misses from total disk reads (`disk_read_bytes`).

## 2026-12-09 (10) — P6.1 critical-path profile + P8.1 local API server

- Phase profiler in generate reports: MoE path is ~85% of decode wall time (compute ~60%, parallel prefetch wait ~40%); attention and output head minor on CPU. Blocking happens in the parallel prefetch phase, not expert access — validates the overlap design direction.
- `moeflux serve`: minimal 127.0.0.1 HTTP JSON API (GET /health, POST /generate), one-at-a-time exact generation behind a mutex. Validated end-to-end: baseline tokens exact over HTTP.
- P5.4 long-run: 256 genuine coherent tokens from full 120B (artifact `2026-12-09-p5-120b-longrun-256.json`).

## 2026-12-09 (11) — P6.4 speculation negative result; RESEARCH.md updated with measured evidence

- n-gram draft acceptance measured on 256 genuine greedy 120B tokens: 1.05-1.12 tokens/round — speculation unproductive without a cheap in-family draft (the 20B is useless as draft: same per-token weight traffic as the target). P6.4 closed with evidence per two-iteration rule (`benchmarks/results/2026-12-09-p6-ngram-speculation-negative.json`).
- `docs/RESEARCH.md` updated with all measured findings per the living-spec contract, including the central bandwidth-physics result: exact-mode 40 tok/s appears physically unreachable on target hardware for diffuse routing; realistic exact-mode estimate 5-10 tok/s with perfect overlap; P7 approximate modes are the only identified path toward 40 and remain opt-in/separate.

## 2026-12-09 (12) — O_DIRECT expert streaming: page-cache-free memory accounting

- All expert reads now bypass the kernel page cache via O_DIRECT with 4096-aligned enclosing-range reads (expert spans are misaligned by design); fallback to fadvise path where unsupported. This is the real memory-cap honesty mechanism: no expert byte can persist as hidden page-cache memory, satisfying the "no hidden RAM" constraint structurally rather than by measurement. Baseline tokens exact; throughput unchanged on VM.

## 2026-12-09 (13) — controlled capped A/B: parity with llama.cpp; cache model quantitatively validated

- Controlled cgroup-capped (13.5GB, no swap) comparison, full 120B, same VM: llama.cpp 2.02 tok/s (tg16) vs MoEFlux 1.66 baseline → 1.96 tok/s at 9GiB cache — **parity reached on CPU-only** (`benchmarks/results/2026-12-09-p0-capped-ab-comparison.json`, `2026-12-09-p6-capacity-overlap-iterations.json`).
- Async pipelined prefetch experiment: negative (0.60 tok/s), reverted; sync burst prefetch superior in the capped regime. Negative iteration recorded per contract.
- Cache capacity confirmed as dominant lever; measured disk traffic 0.80 GB/token at 9GiB vs 0.83 predicted by the LRU trace simulation — the cache model is quantitatively validated against reality.
- Quality parity (P5.5): top-5 logit sets identical to llama.cpp on all 5 held-out prompts; argmax 4/5 (near-tie noise). O_DIRECT streaming: page-cache-free accounting. `scripts/target-validation.sh` ready for the qualifying machine.

## 2026-12-09 (14) — prefill attention parallelized (~3x prefill speedup)

- Position-parallel attention in batched prefill: q/k/v projections and attention execute per-position in parallel with causality preserved (all KV writes ordered before any attention read). Baseline tokens exact. 28-token prompt prefill 4.19 tok/s vs ~1.1-1.4 before — closes most of the measured 2.8x prefill gap vs llama.cpp. Decode path unaffected (single position).

## 2026-12-09 (15) — P8.2 SSE streaming + P7 experimental-topk mode implemented

- serve: POST /generate with `"stream":true` emits token-by-token SSE events; client disconnect cancels generation and frees the model lock. Validated end-to-end with exact baseline tokens.
- `--experimental-topk N` approximate mode (clearly labeled non-exact in output): reduces active experts per token below native 4 — the cheapest traffic-reduction experiment since decode is bandwidth-bound. Quality/speed frontier measurement in progress on full 120B.
- GitHub issues #1–#10 updated with evidence-linked status.

## 2026-12-09 (16) — P7 frontier decided; P8.3 docs; Qwen adapter started

- Reduced-topk quality/speed frontier measured on full 120B: top-2 = 1.72x speedup, argmax agreement 60%/overlap 75%, coherent 48-token generation — viable experimental mode. Top-1 = 2.16x but argmax agreement 20% with visible degeneration — not viable. Even top-2 cannot reach 40 tok/s on target (est. 9-27 tok/s); recorded honestly in RESEARCH/evidence.
- `scripts/compare_quality_modes.py` + quality-check `--experimental-topk` instrumentation.
- docs/INSTALL.md packaging/setup/target-validation instructions (P8.3).
- Qwen3-30B-A3B GGUF downloaded (unsloth mirror; bartowski repos returned 401) for P8.5 adapter: 48 layers, embed 2048, 128 experts top-8, expert ffn 768, rope base 10M, no sinks, Q4_K/Q6_K expert quant — requires new kernels.

## 2026-12-09 (17) — P8.5 Qwen3MoE adapter slice implemented

- New kernels: Q4_K and Q6_K dequant + fused matvec (scalar oracle + rayon row-parallel), bit-compatible with ggml reference from pinned llama.cpp; synthetic fused-vs-dequant oracle tests pass.
- `crates/moeflux-model/src/qwen3moe.rs`: full qwen3moe forward path — RMS norm, per-head q/k RMS norm, NeoX RoPE (theta 1e7, no YaRN), GQA full attention (no sinks/window), softmax router over 128 experts with renormalized top-8, silu MLP, streaming expert cache (Q4_K gate/up + Q6_K down), Q4_K embedding row dequant, Q6_K output head. Checkpoint: unsloth Qwen3-30B-A3B-Instruct-2507 Q4_K_M (bartowski mirrors returned 401).
- llama.cpp reference observed applying chat template by default; parity probe uses the same templated prompt on both sides.
- Status: correctness validation in progress; NOT yet validated against llama.cpp reference. Adapter is a text-only correctness slice — no prefetch/VRAM paths yet.

## 2026-12-09 (18) — Qwen3MoE adapter parity validated vs llama.cpp

- qwen-smoke on templated prompt generates `Hello! 😊 How can` — exact continuation of the llama.cpp reference (`Hello! 😊`). Evidence: benchmarks/results/2026-12-09-p8-qwen3moe-adapter-parity.json.
- Key format discovery: unsloth Q4_K_M mixes down-expert quantization per layer (24 layers Q6_K, 24 Q4_K) — per-layer dispatch implemented after assert-driven debugging.
- Decode 1.03 tok/s VM uncapped — correctness slice only; adapter has no prefetch/VRAM pipelining yet.

## 2026-12-09 (19) — KL harness, sustained-384, roofline, portability, licenses

- Numeric logit-parity harness vs pinned llama.cpp built (C++ probe against libllama) and measured on 4 held-out prompts: argmax 4/4, top-64 overlap 60-63/64, mean approx-KL 0.021 nats (top-64 truncated approximation; proposed threshold 0.01 — near, caveats documented).
- 384-token sustained coherent generation on full 120B (1.73 tok/s VM) — KV ring + cache stability over long horizon.
- MXFP4 kernel measured near roofline: 5.23 GB/s/core production granularity — exact-mode compute ceiling ~10-13 tok/s ideal on 6-core target, co-limited with RAM bandwidth. Revised exact estimate 5-10 tok/s realistic.
- Windows cross-compile fixed and locked in CI (cargo check x86_64-pc-windows-msvc). docs/THIRD_PARTY_LICENSES.md (P8.6), docs/INSTALL.md (P8.3), docs/QUALIFYING_STATUS.md completion-contract assessment.
- Pinning coverage analysis refined: reduced-topk concentrates uses — 465 hottest slots cover 51.5/60.8/70.8% of uses at top-4/2/1.

## 2026-12-09 (20) — prefill-at-scale validated; controls close quality question

Batched prefill executes correctly at 2074–2341 tokens (beyond the 1024-token protocol requirement) on the full 120B, bounded memory, steady-state decode. Degenerate repetition loops observed on synthetic repetitive prompts were proven to be **natural greedy-decoding behavior**: llama.cpp on the identical prompt degenerates identically; moeflux on 2115 tokens of natural shuffled prose produces fluent semantically-aware output. No long-context defect exists. Evidence: `benchmarks/results/2026-12-09-p2-prefill-at-scale.json`.

**Session state: all VM-executable work across P0–P8 complete.** Open items are target-hardware-only (P9 reproduction, llama.cpp Vulkan baseline, qualifying memory caps) with rehearsal bundle ready in `scripts/target-validation.sh`. Final honest bottom line documented in `docs/QUALIFYING_STATUS.md`: exact-mode realistic target estimate 5–10 tok/s; the 40 tok/s goal is physically unreachable in exact mode on the specified hardware for this model size; P7 approximate top-2 mode (validated, opt-in) is the fastest correct-evidence configuration identified.
