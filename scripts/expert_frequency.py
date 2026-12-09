#!/usr/bin/env python3
"""Extract per-(layer, expert) frequency table from a routing trace JSON.

Output: JSON list of [layer, expert, count] sorted hottest-first, suitable for
`generate-smoke --expert-frequency`. Placement metadata only — this never changes
which experts execute, only where hot ones reside.
"""
import json
import sys
from collections import Counter

def main():
    trace = json.load(open(sys.argv[1]))
    layers = trace["layers"]
    log = trace["routing_log"]
    freq = Counter()
    for i in range(0, len(log), layers):
        for layer, experts in enumerate(log[i : i + layers]):
            for expert in experts:
                freq[(layer, expert)] += 1
    table = sorted(
        ([layer, expert, count] for (layer, expert), count in freq.items()),
        key=lambda row: -row[2],
    )
    json.dump(table, sys.stdout)
    print()

if __name__ == "__main__":
    main()
