#!/usr/bin/env python3
"""Optimistic routed-weight I/O budget; analytical only, no measured performance."""
import argparse
import json
import math


def estimate(mlp_b=114.71, experts=128, top_k=4, bits=4.25,
             tps=40.0, disk_gbs=3.0, total_b=116.83, cache_gib=16.0):
    vals = [mlp_b, bits, tps, disk_gbs, total_b, cache_gib]
    if not all(math.isfinite(x) for x in vals):
        raise ValueError("all inputs must be finite")
    if not (0 < mlp_b <= total_b and 1 <= top_k <= experts and bits > 0
            and tps > 0 and disk_gbs >= 0 and cache_gib >= 0):
        raise ValueError("invalid parameter/bandwidth/cache configuration")
    expert_store = mlp_b * 1e9 * bits / 8
    active_expert = expert_store * top_k / experts
    disk_bytes = disk_gbs * 1e9 / tps
    miss_fraction = min(1.0, disk_bytes / active_expert)
    return {
        "result_type": "analytical_not_benchmark",
        "active_expert_bytes_per_forward": active_expert,
        "expert_store_bytes": expert_store,
        "expert_weight_traffic_gb_s": active_expert * tps / 1e9,
        "disk_budget_bytes_per_accepted_token": disk_bytes,
        "minimum_disk_avoidance_fraction": 1 - miss_fraction,
        "optimistic_uniform_cache_fraction": min(1.0, cache_gib * 2**30 / expert_store),
        "nominal_total_weight_gb_same_bits": total_b * bits / 8,
        "target_ms_per_accepted_token": 1000 / tps,
        "assumptions": "MLP uniformly quantized and routed; one target forward per accepted token; excludes dense traffic, amplification, compute and dependency latency. Avoidance can come from cache/reuse/verified amortization. Uniform cache is illustrative, not predicted hit rate."
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag, val in [("mlp-b",114.71),("bits",4.25),("tps",40.0),("disk-gbs",3.0),("total-b",116.83),("cache-gib",16.0)]:
        p.add_argument("--"+flag, type=float, default=val)
    p.add_argument("--experts", type=int, default=128)
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    try:
        out = estimate(a.mlp_b, a.experts, a.top_k, a.bits, a.tps,
                       a.disk_gbs, a.total_b, a.cache_gib)
    except ValueError as e:
        p.error(str(e))
    if a.json:
        print(json.dumps(out, indent=2))
    else:
        print("ANALYTICAL BUDGET (not a benchmark)")
        print(f"Expert payload/forward: {out['active_expert_bytes_per_forward']/1e9:.3f} GB")
        print(f"Target expert traffic: {out['expert_weight_traffic_gb_s']:.2f} GB/s")
        print(f"SSD budget/accepted token: {out['disk_budget_bytes_per_accepted_token']/1e6:.2f} MB")
        print(f"Minimum SSD avoidance: {out['minimum_disk_avoidance_fraction']:.2%}")
        print(f"Illustrative uniform cache fraction: {out['optimistic_uniform_cache_fraction']:.2%}")
        print(f"Target latency: {out['target_ms_per_accepted_token']:.2f} ms/token")
        print(out['assumptions'])


if __name__ == "__main__":
    main()
