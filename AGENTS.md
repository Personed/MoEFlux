# AGENTS.md - autonomous engineering contract

Read README, PRD, SDD, ROADMAP, RESEARCH, BENCHMARK, EVIDENCE and PROGRESS at the start of each session. This repository is a research engine, not a wrapper project. Prefer actual implementation and measurements over further planning. Specs are living documents; update them with evidence and explain changes.

## Mission and autonomy

- Implement a Rust-first local MoE engine targeting real 116.83B GPT-OSS 120B-class inference with approximately 40 accepted generated tokens/s, on 16 GiB physical system RAM and 8 GiB dedicated VRAM. Primary target is Ryzen 5 4600G + RX 580, Linux/RADV, one local SSD. No extra device, cloud inference or hidden RAM in qualifying runs.
- Do not wait for intermediate approvals, arbitrary phase gates or human responses. Parallelize independent tasks; keep the highest-value actionable work moving. If the device or checkpoint is unavailable, record the exact constraint, complete portable code, tests, trace simulation and scripts, and continue other experiments. Mark hardware validation pending, never fabricated. Do not make an unavailable resource a global stop condition.
- Iterate: hypothesis -> minimal implementation -> benchmark -> quality comparison -> keep/revert -> next bottleneck. Timebox individual failed hypotheses; after two unproductive iterations, change approach. Do not loop on the same failed command. Reprioritize roadmap when measurements justify it.
- Use Git history and small reviewable commits. Preserve user changes; do not force-push, rewrite history, delete source files indiscriminately, change repo visibility or commit secrets. Avoid unnecessary external services or spending. Use existing authorized tools and local resources. No unsafe firmware/kernel changes or destructive SSD benchmarks.
- Never report planned, simulated, mocked, or CI-only work as real inference. Continue research if the 40 tok/s goal misses; stop claiming success until real evidence qualifies. A bounded, documented engineering session may hand off with next runnable tasks if the execution environment terminates.

## Architecture constraints

- Rust owns runtime, scheduler, memory budget, GGUF loading, I/O, graph planning, API and orchestration. `unsafe` isolated in audited low-level modules with documented invariants, tests and checked safe wrappers. C/C++/assembly is acceptable for proven kernels or reference tooling; use SPIR-V shaders for Vulkan. Do not force Rust syntax over faster correct kernels.
- Vulkan must work on Polaris with capability probes; no required cooperative matrices, modern FP16 arithmetic, vendor tensor cores, CUDA, ROCm, or assumption of subgroup size. Scalar and AVX2 paths must be correct. Avoid GPU roundtrips and per-token allocation.
- No full-model dequantization or loading all 63 GB into RAM. Store complete model on disk. Bound allocations including staging, KV, logits, scratch, pinned host buffers, page cache and device residency. No swap as a performance mechanism.
- Exact mode: original selected experts and weights execute, router prediction may prefetch only, never silently replace experts. Speculative tokens count only when verified by the target. Approximate quantization, router substitution, pruning, distillation and weight adaptation are separate, named, opt-in experimental modes; report deltas and actual parameter count. Do not use a smaller model in place of the 120B target or count draft tokens. Do not modify model behavior as a separate goal.
- Model import must validate metadata, shards, lengths, bounds, layout, endianness, quant blocks and hashes. No executing untrusted model code. Respect licenses; never bundle weights in Git.

## Engineering practices

- Workspace crates and APIs defined in SDD. Start with deterministic scalar oracle and minimal vertical slice before complex optimizations. Baseline pinned llama.cpp must enable its relevant current expert cache/offload and Vulkan paths if supported; compare fairly.
- Run formatter, clippy, unit/integration tests and relevant parity checks for affected components. Use offline deterministic fixtures in CI. GPU tests are optional for CI when hardware absent but mandatory for qualifying performance claims. Quality controls use same checkpoint, tokenizer, chat template, seed and settings.
- Maintain PROGRESS.md and append dated records to `benchmarks/results/` for real experiments. Store machine-readable manifests, raw logs and hashes; large traces stay local or authorized artifact storage. Record unsuccessful experiments too. Keep exact and experimental branches/modes separate; never weaken tests to pass.
- Use issue IDs P0-P9 / R01-R24 and evidence states: planned, implemented, tested synthetic, validated CPU, validated target GPU, validated full-model, failed/blocked locally. A phase is not 'done' solely because CI is green.

## Completion contract

See BENCHMARK.md. A qualifying run needs the full target model, single-session accepted decode, physical memory caps, no remote/swap, cold and warm runs, sustained output, raw timings and quality checks. Achieving 40 tokens/s in prompt prefill, cached replies, multi-user aggregate throughput or draft-only output does not count. If missed, publish actual best numbers and the next measured bottleneck, and keep advancing open work while resources permit.
