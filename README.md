# MoeFlux

Rust-first research runtime for local, memory-constrained mixture-of-experts inference.

**Status: research specification / bootstrap, not a functioning LLM engine.** No GPU, model download or 120B inference benchmark has been run in this initial package.

## North star

Run a real approximately 120B-parameter MoE model on a single Ryzen 5 4600G-class PC with 16 GiB physical RAM, Radeon RX 580 8 GiB VRAM and local SSD, approaching 40 accepted generated tokens/s for one session. Preserve model quality, real routing and reproducibility. This is a stretch research target, not a promised result.

The GPU is optional for correctness but primary for performance. Rust owns the scheduler, memory, execution and API; native SIMD and SPIR-V kernels are allowed. No mandatory CUDA, ROCm, Python, PyTorch or llama.cpp dependency in the finished inference path. Reuse compatible open-source components instead of rewriting working primitives without evidence.

## Start here

1. Read [AGENTS.md](AGENTS.md), [PRD](docs/PRD.md), [SDD](docs/SDD.md) and [roadmap](docs/ROADMAP.md).
2. Read [model selection](docs/MODELS.md), [research plan](docs/RESEARCH.md), [benchmark protocol](docs/BENCHMARK.md) and [evidence format](docs/EVIDENCE.md).
3. Run `python3 scripts/budget.py` and `python3 -m unittest discover -s scripts -p 'test_*.py'` for the initial analytical tools. Python is research tooling only.
4. Pin the upstream reference and model revisions. Implement P0 onward; work on independent tasks when a dependency or device is unavailable. Use [DEVIN_GOAL.md](DEVIN_GOAL.md) verbatim or adapt the target hardware path.
5. Record status in [PROGRESS.md](PROGRESS.md). No test result is assumed until measured.

## Reference hardware and operating profiles

- Primary: Linux x86-64, preferably Fedora with Mesa RADV; Ryzen 5 4600G, discrete Polaris RX 580 8 GiB, 16 GiB system RAM; SSD/NVMe (identify actual controller, interface, filesystem and throughput). No assumption that the installed SSD is NVMe.
- Portable: CPU-only AVX2, Vulkan-capable integrated/discrete GPU; Windows support follows primary Linux correctness and performance.
- Default inference profile: one text-only session, 4,096-token context capacity, 1,024 prompt tokens, 256 generated tokens; batch=1 except internally verified speculative decoding. Measure long contexts separately.
- Reserve OS memory and GPU display headroom. Do not rely on swap, remote GPUs, other hosts, precomputed responses or expanded physical memory for qualifying results.

## Models

Primary target: `bartowski/kldzj_gpt-oss-120b-heretic-v2-GGUF` MXFP4_MOE (listed 63.39 GB decimal). Bring-up: `bartowski/p-e-w_gpt-oss-20b-heretic-GGUF` MXFP4_MOE (listed 12.11 GB). Cross-family experiment: `lhca521/Qwen3.6-35B-A3B-Abliterated-Heretic-GGUF` Q4_K_M. Original model checkpoints provide scientific controls; altered model variants are research fixtures, not a reason to optimize refusal behavior. See [MODELS.md](docs/MODELS.md).

## Publish

From this directory with Git and GitHub CLI installed, authenticate (`gh auth login`) and execute `bash scripts/publish.sh private` (or `public` if you explicitly want a public repo). This creates `Personed/MoeFlux` only if it does not exist; it will not overwrite an existing repo. Alternatively use `git init -b main`, commit, and `gh repo create Personed/MoeFlux --private --source=. --remote=origin --push`.

Optional: after successful creation, run `bash scripts/seed-issues.sh` to create ten phase tracking issues. The detailed backlog is already in `docs/ROADMAP.md`. If creation fails after the initial local commit, use `gh repo create` from that directory after fixing the reported issue; do not delete `.git` or overwrite a remote.

No model weights, datasets with redistribution restrictions, credentials or local traces are included. Provisional project license: MIT for the original seed code and documentation (see LICENSE; the repository owner may choose another license before publication). Third-party components and model weights retain their own terms; verify compatibility and preserve notices.
