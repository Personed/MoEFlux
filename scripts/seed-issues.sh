#!/usr/bin/env bash
# Optional: create the ten phase tracking issues in the new repository.
set -euo pipefail
repo=Personed/MoeFlux
command -v gh >/dev/null || { echo 'Install GitHub CLI.' >&2; exit 1; }
gh repo view "$repo" >/dev/null
while IFS='|' read -r id title; do
  issue_title="[$id] $title"
  existing=$(gh issue list --repo "$repo" --state all --limit 100 --json title --jq '.[].title')
  if grep -Fxq "$issue_title" <<< "$existing"; then continue; fi
  gh issue create --repo "$repo" --title "$issue_title" --body "Implement phase $id in docs/ROADMAP.md. Follow AGENTS.md and docs/BENCHMARK.md; attach reproducible evidence, update PROGRESS.md, and keep independent work moving. Phase is not an approval gate."
done <<'PHASES'
P0|Workspace, hardware doctor and reference baseline
P1|GGUF, indexed experts and quantized CPU oracle
P2|GPT-OSS 20B native CPU vertical slice
P3|Vulkan Polaris backend and kernel parity
P4|SSD streaming and tiered expert cache
P5|Real full 120B inference under physical memory caps
P6|Measured optimization toward 40 accepted decode tokens per second
P7|Controlled experimental precision and compression
P8|API, packaging, portability and Qwen adapter
P9|Target hardware reproduction and final evidence
PHASES
