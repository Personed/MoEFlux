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
| llama.cpp pinned baseline script | Implemented locally, build pending | reference/llama-cpp-baseline.json; scripts/build-baseline.sh |
| 20B CPU/GPU inference | Planned | None |
| 120B inference under caps | Planned | None |
| 40 accepted tokens/s | Research target | None |

Next: implement GPT-OSS tensor/config loader, scalar CPU graph layers, tokenizer/Harmony path and packed expert-store writer; build pinned llama.cpp baseline; inspect 120B split headers remotely; expand malformed GGUF fuzz fixtures. Do not interpret any result above as model inference or target hardware performance.
