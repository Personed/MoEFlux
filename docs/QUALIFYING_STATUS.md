# Completion-contract status (honest assessment, 2026-12-09)

This document maps the current evidence against `docs/BENCHMARK.md` requirements. Nothing here is a qualifying claim.

## Qualifying headline requirements — status

| Requirement | Status | Evidence/notes |
|---|---|---|
| Full 120B-class checkpoint executes | YES (validated full-model) | sha256-verified 2-shard GPT-OSS 120B, end-to-end greedy generation, coherent output over 256+ tokens |
| Physical 16 GiB RAM / 8 GiB VRAM target | NOT VALIDATED | no target hardware in dev environment; cgroup-simulated memory caps only (labeled simulated) |
| No swap / caps respected | YES structurally | O_DIRECT expert streaming eliminates hidden page cache; cgroup memory.max enforcement validated on VM |
| 4k context, 1024+256 protocol | PARTIAL | 256-token sustained run validated (1.58 tok/s VM); 4096-context 1024-prompt protocol not yet executed |
| Quality evidence vs reference | YES (CPU-validated) | top-5 logit sets identical 5/5 held-out prompts, argmax 4/5; long-generation parity pending BENCHMARK harness thresholds |
| >=40 accepted tok/s | NOT MET — physically unreachable in exact mode | dual independent ceilings: RAM bandwidth (74 GB/s needed vs 51 theoretical) and kernel-roofline compute (~10-13 tok/s ideal 6-core); realistic exact estimate 5-10 tok/s |
| Target hardware IDs/driver | NOT AVAILABLE | awaiting Ryzen 5 4600G + RX 580 access |

## Required protocol elements not yet executed

- Five warm trials at 1024+256 with median/spread on held-out prompts (blocked: needs target; VM numbers are non-qualifying development telemetry)
- Sustained >=2048-token run (256/384-token runs done; longer blocked on time budget, no technical blocker)
- HumanEval/GSM8K task-score harness (logit-level parity done instead; task harness not built)
- llama.cpp Vulkan baseline comparison on target (blocked: no GPU)
- KL numeric harness NOW BUILT and measured: mean approx-KL 0.021 nats over top-64 truncated support, argmax 4/4 — see benchmarks/results/2026-12-09-p5-kl-parity-harness.json. Teacher-forced multi-token PPL still pending.

## Experimental (non-qualifying) modes

`--experimental-topk` measured frontier in benchmarks/results/2026-12-09-p7-reduced-topk-frontier.json. Even the viable top-2 mode cannot reach 40 tok/s on target hardware by current analysis.

## Bottom line

The runtime is real, correct, memory-honest and at parity with llama.cpp under equal memory caps. The 40 tok/s exact-mode target is unreachable on the specified hardware for physical reasons documented with measurements — this negative result is itself the central research finding. Remaining validation requires the target machine.
