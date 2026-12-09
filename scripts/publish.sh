#!/usr/bin/env bash
# Run from an authenticated local shell, never embeds credentials.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
visibility="${1:-private}"
case "$visibility" in private|public) ;; *) echo 'Usage: bash scripts/publish.sh [private|public]' >&2; exit 2;; esac
command -v gh >/dev/null || { echo 'Install GitHub CLI (gh) and run gh auth login.' >&2; exit 1; }
command -v git >/dev/null || { echo 'Install git.' >&2; exit 1; }
gh auth status
login="$(gh api user --jq .login)"
if [[ "$login" != Personed ]]; then echo "Expected Personed; authenticated as $login. No repository created." >&2; exit 1; fi
if gh repo view Personed/MoeFlux >/dev/null 2>&1; then echo 'Personed/MoeFlux already exists. No changes made to it.' >&2; exit 1; fi
if [[ -e .git ]] || git rev-parse --is-inside-work-tree >/dev/null 2>&1; then echo 'Use a fresh extracted MoeFlux directory outside any existing git checkout.' >&2; exit 1; fi
git init -b main
git add README.md AGENTS.md DEVIN_GOAL.md PROGRESS.md docs config scripts benchmarks .gitignore .github
if [[ -f LICENSE ]]; then git add LICENSE; fi
if [[ -f LICENSE-MIT ]]; then git add LICENSE-MIT; fi
if [[ -f LICENSE-APACHE ]]; then git add LICENSE-APACHE; fi
git diff --cached --stat
if git var GIT_AUTHOR_IDENT >/dev/null 2>&1 && git var GIT_COMMITTER_IDENT >/dev/null 2>&1; then
  git commit -m 'Initialize MoeFlux research specification and tooling'
else
  uid="$(gh api user --jq .id)"
  git -c user.name="$login" -c user.email="${uid}+${login}@users.noreply.github.com" commit -m 'Initialize MoeFlux research specification and tooling'
fi
gh repo create Personed/MoeFlux "--$visibility" --description 'Rust-first memory-constrained MoE inference research runtime' --source=. --remote=origin --push
gh repo view Personed/MoeFlux --json url,visibility,defaultBranchRef
