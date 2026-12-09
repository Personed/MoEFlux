#!/usr/bin/env bash
# MoEFlux target validation bundle — run on the qualifying machine
# (Ryzen 5 4600G + RX 580 8GB, 16GB RAM, Linux/RADV, local SSD).
# Produces raw machine-readable evidence under benchmarks/results/target-<timestamp>/.
# Nothing here fakes hardware presence: every artifact records actual probe results.
set -euo pipefail

OUT="benchmarks/results/target-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$OUT"
echo "target validation output: $OUT"

# 0. environment probe
./target/release/moeflux doctor --json > "$OUT/doctor.json" || true
vulkaninfo --summary > "$OUT/vulkaninfo.txt" 2>&1 || echo "vulkaninfo unavailable" > "$OUT/vulkaninfo.txt"
uname -a > "$OUT/uname.txt"
cpufreq-info > "$OUT/cpufreq.txt" 2>&1 || true

# 1. verify model integrity against the manifest
./target/release/moeflux verify \
  benchmarks/raw/models/kldzj_gpt-oss-120b-heretic-v2-MXFP4_MOE-00001-of-00002.gguf \
  benchmarks/raw/models/kldzj_gpt-oss-120b-heretic-v2-MXFP4_MOE-00002-of-00002.gguf \
  > "$OUT/verify.json" 2>&1 || echo "VERIFY FAILED - do not proceed with qualification" 

# 2. io calibration on the actual SSD (non-destructive positional reads)
./target/release/moeflux bench-io \
  --file benchmarks/raw/models/kldzj_gpt-oss-120b-heretic-v2-MXFP4_MOE-00002-of-00002.gguf \
  > "$OUT/bench-io.json" 2>&1 || true

# 3. memory-capped qualifying-conditions benchmark: cgroup v2, 13.5GiB RAM, swap off.
#    Requires sudo once for cgroup setup. Adjust CACHE_MIB so cache+runtime fits the cap.
CACHE_MIB="${MOEFLUX_CACHE_MIB:-7168}"
VRAM_MIB="${MOEFLUX_GPU_EXPERT_VRAM_MIB:-6144}"
sudo mkdir -p /sys/fs/cgroup/moefluxbench || true
echo 13500000000 | sudo tee /sys/fs/cgroup/moefluxbench/memory.max > /dev/null
echo 0 | sudo tee /sys/fs/cgroup/moefluxbench/memory.swap.max > /dev/null || true

run_capped() {
  echo $$ | sudo tee /sys/fs/cgroup/moefluxbench/cgroup.procs > /dev/null
  exec "$@"
}
export -f run_capped

# 4. cold run (drop caches first), then warm run, 128 genuine decode tokens each
for mode in cold warm; do
  if [ "$mode" = cold ]; then
    sync && echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null
  fi
  bash -c "echo \$\$ | sudo tee /sys/fs/cgroup/moefluxbench/cgroup.procs > /dev/null; exec ./target/release/moeflux generate-smoke \
    --model benchmarks/raw/models/kldzj_gpt-oss-120b-heretic-v2-MXFP4_MOE-00001-of-00002.gguf benchmarks/raw/models/kldzj_gpt-oss-120b-heretic-v2-MXFP4_MOE-00002-of-00002.gguf \
    --tokenizer benchmarks/raw/models/tokenizer-120b.json \
    --prompt 'Write a Rust program that implements a small LRU cache with generic keys and values, then explain its complexity.' \
    --max-new-tokens 128 --expert-cache-mib $CACHE_MIB \
    --gpu-experts 465 --gpu-expert-vram-mib $VRAM_MIB \
    --expert-frequency benchmarks/raw/120b-expert-frequency.json \
    --routing-trace-out $OUT/routing-$mode.json" \
    > "$OUT/generate-$mode.json" 2> "$OUT/generate-$mode.stderr.log" || true
  cat /sys/fs/cgroup/moefluxbench/memory.peak > "$OUT/memory-peak-$mode.txt" 2>/dev/null || true
done

# 5. quality parity on the held-out suite
bash -c "echo \$\$ | sudo tee /sys/fs/cgroup/moefluxbench/cgroup.procs > /dev/null; exec ./target/release/moeflux quality-check \
  --model benchmarks/raw/models/kldzj_gpt-oss-120b-heretic-v2-MXFP4_MOE-00001-of-00002.gguf benchmarks/raw/models/kldzj_gpt-oss-120b-heretic-v2-MXFP4_MOE-00002-of-00002.gguf \
  --tokenizer benchmarks/raw/models/tokenizer-120b.json \
  --prompts reference/heldout-prompts.jsonl --expert-cache-mib $CACHE_MIB" \
  > "$OUT/quality.json" 2>/dev/null || true

echo "done. raw evidence in $OUT — attach all files to the qualifying report; never claim qualification from partial artifacts."
