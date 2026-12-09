# SDD - System / Software Design Description

Version 0.1 | Proposed architecture; validate all performance assumptions.

## 1. Execution model

```
CLI / local HTTP -> Session / Tokenizer / Harmony -> Graph planner
                   |                                |
            budget + metrics                   exact router
                   |                                |
              CPU executor <-> scheduler <-> Vulkan executor
                   |               |                |
                   +------ bounded ExpertCache -----+
                                 |
                    RAM cache / staging / I/O queue
                                 |
                   verified GGUF / packed expert store (SSD)
```

Text prefill and autoregressive decode are separate scheduling modes. Plan static tensor shapes and command graphs at session creation. For each layer, execute norm/attention/residual, compute exact router scores and selected IDs, fetch required expert blocks, compute gate/up activation/down and weighted reduction, update residual. Use actual architecture order and constants from config/reference rather than generic assumed formula. Keep activations on GPU when possible, overlap read/upload with available compute, and synchronize only dependencies. Next-layer routing normally depends on previous output; predictors only issue speculative I/O in exact mode. Cancellation drains device fences before freeing allocations.

## 2. Workspace map (proposed; create incrementally)

| Crate | Responsibilities |
|---|---|
| moeflux-core | IDs, tensor descriptors, typed errors, runtime/session/budget interfaces, metrics |
| moeflux-format | GGUF/shard parser, safe indexed views, pack format, manifest/validation |
| moeflux-model | tokenizer/template integration, GPT-OSS and Qwen adapters, graph lowering |
| moeflux-kernels | scalar oracle, AVX2/FMA, quantized math and tolerances |
| moeflux-vulkan | Vulkan capability discovery, memory, SPIR-V, command/transfer queues, fences |
| moeflux-store | platform read APIs, aligned buffers, expert packing, async I/O, checksums |
| moeflux-cache | bounded host/device cache, leases, admission/eviction, trace replay |
| moeflux-runtime | planner, scheduler, KV/session, exact/speculative decode, placement |
| moeflux-cli | doctor, inspect, pack, run, trace, bench, replay, compare |
| moeflux-server | local HTTP SSE/streaming, cancellation, request validation, metrics |
| moeflux-bench | deterministic fixtures, quality harness, manifest and report writer |

Use stable Rust; pin toolchain and Cargo.lock when actual workspace exists. Candidate crates: `ash` for explicit Vulkan (evaluate wgpu only if it supports needed allocation control); `memmap2`, `bytemuck` with validated bounds, `serde`, `clap`, `tracing`, `tokenizers`, `axum`/`tokio` for control plane; `io-uring` on Linux after buffered baseline. Check maintenance, license, MSRV and API before adoption. Avoid async runtime overhead in hot tensor loop; use dedicated bounded workers and preallocated buffers. Separate CPU scalar, optimized CPU and GPU paths behind typed interfaces, not one dynamic call per element.

## 3. Contracts

```rust
// Illustrative interfaces, not implemented code.
struct ExpertKey { model: ModelId, layer: u32, expert: u32, quant: QuantId }
struct ExpertSpan { file: FileId, offset: u64, len: u64, layout: LayoutId, digest: Digest }
struct Budget { host_bytes: u64, device_bytes: u64, context_tokens: u32 }
struct Routing { ids: Vec<u32>, weights: Vec<f32> }
trait WeightStore { fn lookup(&self, key: ExpertKey) -> Result<ExpertSpan>; }
trait Backend { fn capabilities(&self) -> Capabilities; /* submit, wait, cancel, alloc */ }
```

Budget reservations are RAII tokens acquired before allocation and released only after ownership/fence ends. Checked arithmetic for shapes, byte sizes and offsets. Expert cache states: Absent -> Reading -> HostReady -> Uploading -> DeviceReady -> Retiring; Failed is recoverable with bounded retry. Deduplicate in-flight fetches by key, use generation IDs against stale completion, immutable weights, leases/pin counts, fence-aware eviction. Separate host and device caches; an expert can exist on both, charged twice where applicable. No unbounded queue, lock held over blocking I/O, or eviction of leased blocks. Backpressure demand above prefetch; reserved slots for demanded experts prevent deadlock.

## 4. Model import / packed storage

GGUF primary import with exact tensor metadata and split-file mapping. Parse version/type; validate tensor shapes, stride, alignment and sizes against file length, expert counts, quant block boundaries, offsets and overlap. Preserve all scales/biases and orientation. Reject unsupported types and invalid split metadata. Hash each source shard and manifest; require immutable revision. Baseline direct reads from original GGUF; optional `.mfx` packed sidecar (versioned little-endian header, checked directory, per-record hash, aligned expert data, model fingerprint). Group gate/up/down for a layer/expert to minimize read calls while preserving bytes. Avoid duplicating full checkpoints by default; make disk headroom explicit before packing. Atomic temp file -> fsync -> rename; restartable import, validate before use. No executable model code. Keep index small in RAM. Measure packed vs original across cold random reads.

## 5. GPT-OSS adapter

Use official config and pinned reference: 120B has 36 layers, 128 experts/layer, top-4, hidden 2880, 64 query heads, 8 KV heads, head dim 64; alternating full and sliding attention (window 128 in config). 20B uses related but distinct dimensions and expert count from metadata. Implement RMSNorm, exact attention (including attention sinks, YaRN/RoPE, causal/sliding semantics), router scoring/top-k/tie handling, exact SwiGLU variant with documented clamp/activation/bias, expert combine, residual, final norm and logits, tokenization/sampling and Harmony roles/channels. Check each tensor shape against actual checkpoint. Reference FP32 dequantized blocks only in small fixtures; never materialize entire model. Test layer outputs before end-to-end generation. Qwen3.6 adapter later: separate hybrid attention/Gated DeltaNet recurrent state, experts/shared experts, text-only path, no fabricated architecture support. Engram lookup only if a future model actually implements Engram; cannot attach arbitrary external table to GPT-OSS and call it equivalent.

## 6. Quantized kernels

MXFP4 expert weights with block scaling (4-bit E2M1 plus shared scale; validate GGUF packing independently). CPU: scalar lookup/dequant F32 accumulate, then AVX2/FMA vectorized block dot and tiling, cache-aware threading (benchmark physical cores vs SMT). GPU: packed u32 loads, unpack via shifts/LUT, F32 accumulation, subgroup capability-gated reductions or shared-memory fallback. RX 580 has no modern matrix cores; FP16/storage capabilities measured not assumed. Use tiled GEMV for decode, GEMM/grouped expert batch for prefill and speculation. Fuse unpack+dot, SwiGLU/gate-up when useful, reduce launch count and unnecessary intermediates; use persistent pipelines, descriptor reuse and timestamp queries. Benchmark workgroup sizes, occupancy, vector alignment, upload path and numerical error. Measure actual allocated vs logical weight bytes. Dense attention/output may use different quantization; do not silently convert them. Use Vulkan validation in debug and real driver tests. If GPU lacks a capability, choose correct alternative and log it.

## 7. I/O and placement

Linux buffered `pread` baseline, bounded worker pool, then `io_uring` and `O_DIRECT` after probing alignment/filesystem support; aligned buffer/offset/length, graceful buffered fallback. Windows later overlapped unbuffered I/O. Never assume GPUDirect Storage works on Polaris; ordinary path SSD -> host staging -> GPU DMA. Coalesce adjacent spans; submit parallel expert reads within layer, use deadline priority and queue depth tuning. Keep double/triple reusable staging slots and separate transfer/compute queues only if measured beneficial. Correct memory barriers and ownership transitions; timeline semaphores optional, fences fallback. Handle short read, EIO, EOF, cancellation, cache pressure, device loss; never use incomplete weights. Avoid redundant mmap page cache plus private copy. Track actual physical disk bytes including read amplification. Benchmark sustained random reads at actual expert record sizes on non-destructive test files.

Pin always-used dense layers/router/output as feasible; measure their exact bytes. Cache hot experts by layer and global weighted cost; use LRU/LFU baselines, then frequency/recency hybrid, reuse-distance and byte-cost weighted admission. Predict next demand from previous tokens/layers or learned light predictor; limit waste bytes and cancel low-confidence prefetch. Exact router demand always overrides predictions. On a RAM hit decide CPU compute vs PCIe upload based on measured cost; never substitute weights. Calibrate model placement and reserve enough transient buffers/KV; adapt on request boundaries or safe scheduling points. Avoid overcommitting host or device. Collect demand vs prefetch hit/miss and actual IO/PCIe traffic.

## 8. Memory budget

Starting profile, GiB (illustrative, adjust from measured allocations):

| Host allocation/residency | GiB | Device allocation/residency | GiB |
|---|---:|---|---:|
| Expert cache | 8.0 | Expert cache | 3.0 |
| Dense/CPU weights | 1.0 | Dense weights | 1.5 |
| I/O + DMA staging | 0.5 | KV + activations | 0.75 |
| KV/scratch/tokenizer | 1.0 | scratch/logits/staging | 0.75 |
| overhead/reserve | 1.5 | overhead/reserve | 0.5 |
| Total workload limit | 12.0 | Total workload limit | 6.5 |

4 GiB host and 1.5 GiB VRAM remain for OS/display outside workload; actual hardware availability may be less. Count host page-cache/file resident deltas, pinned/shared host allocations, RSS/PSS, cgroup memory, and GPU device allocations + measured memory heaps. No double-counting the same host buffer within a tier; duplicated host/GPU weights count in both. Profile baseline OS and global memory usage. Do not use virtual mapping size as proof of physical residency. KV cache budget computed from actual layer types, head count, sequence length and dtype; sliding layers can use ring KV if parity proven, full layers retain history. Context overflow explicit. Prefix cache and draft model charged to same physical caps. Use strict per-allocation reservation and periodic reconciled external telemetry. Prefer no swap; avoid modifying system-wide swap automatically.

## 9. Speculative and experimental execution

Implement normal exact decode first. Draft (small local checkpoint or n-gram/self-speculation) and target verify a block using correct target probabilities; greedy compare/rollback and stochastic acceptance algorithm separately tested. Track proposed, accepted, rejected and target verification tokens/time. Group shared expert reads across verify block when legal; reuse exact KV state with rollback. Count only target-accepted output. If draft memory/quality/acceptance reduces end-to-end performance, disable. Experimental modes: quality-controlled mixed-bit expert packs, low-rank residual compression, learned router/prefetch and model-specific sparse kernels. Exact prefetch does not change router choices; any replacement, lower precision or pruning uses a different mode/model fingerprint and explicit quality budget. Train on separate authorized data, no benchmark leakage; no unverified quality claims.

## 10. CLI / API

Proposed commands: `moeflux doctor --json`, `inspect --model PATH`, `pack --model PATH --out PATH`, `run --model PATH --prompt-file PATH --ctx 4096 --max-new-tokens 256 --ram-mib 12288 --vram-mib 6656 --backend vulkan --mode exact`, `trace`, `replay`, `bench --manifest PATH`, `compare --baseline PATH --candidate PATH`, `serve --host 127.0.0.1 --port 8080`. Document actual flags as implemented; do not advertise nonexistent features. `/health`, `/v1/models`, `/v1/chat/completions` with SSE, explicit max tokens, cancellation and bounded concurrent requests. Local-only bind default; non-loopback requires explicit authentication configuration, not public unauthenticated exposure. No tool execution inside engine. Harmony handling tested; no disclosure of internal reasoning by default. Separate visible output counts and total accepted completion tokens in metrics.

## 11. Telemetry, failure and testing

Monotonic timers: TTFT, prefill, token wall time, router/attention/expert compute, I/O queue/service, upload, wait, cache by tier, prefetch useful/wasted bytes, accepted speculative tokens. Log trace fields in EVIDENCE. Tests: parser fuzzing (limits), corruption/partial read, tiny tensor golden fixtures, scalar-vs-SIMD-vs-GPU parity, cache concurrency and eviction, scheduler deterministic replay, memory pressure/cancel, device loss and API. Reference logits on identical model bytes; no model-wide RAM needed for scalar tests. Offline CI checks actual implemented code and research tools; hardware lane distinct. On resource error reduce optional cache/prefetch safely or return error, never swap to another model silently. All reported results distinguish simulation, CPU, remote development GPU and real target RX580.
