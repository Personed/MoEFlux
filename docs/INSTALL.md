# MoEFlux installation and target validation

## Supported targets

- Primary: Ryzen 5 4600G-class CPU, 16 GiB RAM, RX 580 8 GiB (Polaris), Linux + RADV, one local SSD.
- Portable fallback: any x86_64 Linux with AVX2; GPU optional (CPU-only exact mode works, slower).
- Windows/macOS: not yet supported (tracking issue P8.4).

## Build from source

Requires Rust 1.85+ (pinned in `rust-toolchain.toml`):

```sh
git clone https://github.com/Personed/MoEFlux
cd MoEFlux
cargo build --release -p moeflux-cli
```

The binary is `target/release/moeflux`. No model weights are distributed with the repository.

## Model checkpoints

Weights are user-supplied GGUF shards validated by SHA-256 against `reference/model-manifest.json` —
never bundled in Git. Verify before any run:

```sh
moeflux verify --model <shard1> <shard2>
```

## Hardware check

```sh
moeflux doctor
```

Reports RAM, cgroup version, AVX2/FMA, Vulkan devices (Polaris probe), SSD calibration hints.

## Running

Single-shot generation smoke (exact mode):

```sh
moeflux generate-smoke \
  --model <120b shard1> <120b shard2> \
  --tokenizer tokenizer.json \
  --prompt "Hello, world!" \
  --max-new-tokens 32 \
  --expert-cache-mib 8192
```

Local HTTP API with SSE streaming:

```sh
moeflux serve --model <shards...> --tokenizer tokenizer.json --port 8080 --expert-cache-mib 8192
curl -N -X POST localhost:8080/generate \
  -d '{"prompt":"Hello, world!","max_new_tokens":32,"stream":true}'
```

GPU expert pinning (Vulkan, frequency-guided; exact mode — pinned experts execute the same weights):

```sh
moeflux generate-smoke ... --gpu-experts 465 --expert-frequency frequency.json --gpu-expert-vram-mib 6144
```

## Target validation bundle

`scripts/target-validation.sh` runs the full reproduction sequence on the target machine:
doctor, hash verification, I/O calibration, cgroup-capped cold/warm 128-token runs with VRAM pinning,
and the held-out quality suite. See `docs/BENCHMARK.md` for what counts as a qualifying run.

## Experimental approximate modes

`--experimental-topk N` reduces active experts per token below the native 4. This is **not exact
inference**; outputs are labeled experimental and must not be cited as qualifying. Quality deltas
are measured with `scripts/compare_quality_modes.py` against exact-baseline quality-check outputs.
