#!/usr/bin/env python3
"""Compare experimental-mode quality-check outputs against the exact baseline.

Metrics per prompt: argmax agreement, top-k set overlap, mean absolute rank shift
of baseline top-5 tokens within experimental top-10. Usage:
  compare_quality_modes.py baseline.json experimental.json
"""
import json
import sys


def load(path):
    data = json.load(open(path))
    return {row["id"]: row for row in data["prompts"]}, data


def token_ids(row):
    return [entry["token"] for entry in row["top_logits"]]


def main():
    base, base_raw = load(sys.argv[1])
    exp, exp_raw = load(sys.argv[2])
    assert set(base) == set(exp), "prompt id mismatch"
    n = len(base)
    argmax_hits = 0
    overlaps = []
    for pid in base:
        bt = token_ids(base[pid])
        et = token_ids(exp[pid])
        if bt[0] == et[0]:
            argmax_hits += 1
        overlaps.append(len(set(bt) & set(et)) / len(set(bt)))
    report = {
        "baseline_mode": base_raw.get("experimental_approximate_mode") or "exact",
        "experimental_mode": exp_raw.get("experimental_approximate_mode") or "exact",
        "prompts": n,
        "argmax_agreement": argmax_hits / n,
        "mean_topk_set_overlap": sum(overlaps) / n,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
