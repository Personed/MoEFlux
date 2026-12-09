#!/usr/bin/env python3
"""Trace-driven expert cache simulation.

Replays a recorded routing trace (per-layer expert selections per token) against
byte-bounded cache models and reports hit ratios and disk traffic per token.
This is a simulation artifact: it does not execute the model and must never be
reported as inference evidence. It exists to size caches and compare eviction
policies before target-hardware experiments.
"""

import argparse
import json
import sys
from collections import OrderedDict


def load_trace(path):
    with open(path) as f:
        trace = json.load(f)
    layers = trace["layers"]
    log = trace["routing_log"]
    if len(log) % layers != 0:
        raise ValueError(f"routing log length {len(log)} not a multiple of {layers}")
    tokens = [log[i : i + layers] for i in range(0, len(log), layers)]
    return layers, tokens


def simulate_lru(tokens, layers, capacity_bytes, bytes_per_object, objects_per_layer=3):
    """Simulate LRU over (layer, expert, component) objects.

    Each selected expert needs gate/up/down matrices, each bytes_per_object bytes.
    Returns (hits, misses, miss_bytes)."""
    capacity_objects = max(1, capacity_bytes // bytes_per_object)
    cache = OrderedDict()
    hits = misses = miss_bytes = 0
    for token_layers in tokens:
        for layer, experts in enumerate(token_layers):
            for expert in experts:
                for component in range(objects_per_layer):
                    key = (layer, expert, component)
                    if key in cache:
                        hits += 1
                        cache.move_to_end(key)
                    else:
                        misses += 1
                        miss_bytes += bytes_per_object
                        cache[key] = True
                        if len(cache) > capacity_objects:
                            cache.popitem(last=False)
    return hits, misses, miss_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace")
    parser.add_argument("--bytes-per-object", type=int, default=4_406_400)
    parser.add_argument(
        "--sizes-mib",
        default="512,1024,2048,3072,4096,6144,8192,12288",
        help="comma separated cache sizes",
    )
    args = parser.parse_args()

    layers, tokens = load_trace(args.trace)
    sizes = [int(x) for x in args.sizes_mib.split(",")]
    total_objects = sum(len(t) for t in tokens) * 3
    result = {
        "schema_version": 1,
        "result_type": "cache_trace_simulation",
        "simulation_not_inference": True,
        "trace": args.trace,
        "layers": layers,
        "tokens": len(tokens),
        "object_bytes": args.bytes_per_object,
        "lru": [],
    }
    for mib in sizes:
        hits, misses, miss_bytes = simulate_lru(
            tokens, layers, mib * 1024 * 1024, args.bytes_per_object
        )
        total = hits + misses
        per_token_miss_gb = miss_bytes / len(tokens) / 1e9
        result["lru"].append(
            {
                "cache_mib": mib,
                "hit_ratio": hits / max(1, total),
                "miss_gb_per_token": round(per_token_miss_gb, 3),
                # disk bandwidth needed for 40 tok/s under this hit ratio
                "gb_per_second_at_40tps": round(per_token_miss_gb * 40, 1),
            }
        )
    json.dump(result, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
