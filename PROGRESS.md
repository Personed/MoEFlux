# Progress

2026-12-09 - seed created: requirements, design, model candidates, research hypotheses, benchmark/evidence contracts, autonomous goal and analytic tooling. No Rust inference engine, GPU kernels, model weights, hardware run or throughput result yet. Repo publication requires authorized GitHub creation. All P0-P9 engineering tasks remain open.

| Milestone | State | Evidence |
|---|---|---|
| Specifications | Draft complete | docs/ |
| Analytical I/O budget | Research tool | scripts/budget.py and tests |
| 20B CPU/GPU inference | Planned | None |
| 120B inference under caps | Planned | None |
| 40 accepted tokens/s | Research target | None |

Next: P0/P1. Resolve exact model revisions, target device inventory and pinned baseline; implement scalar reference + parser and collect routing traces. Update after each real experiment.
