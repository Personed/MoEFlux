# Third-party licenses and attribution

MoEFlux itself is original Rust code. The following third-party components and references are used:

## llama.cpp (MIT License)

Pinned reference baseline at commit d2640767401fd480bd939b18209b460b57a648a4, used for:
- correctness oracle for parity validation (never linked into moeflux binaries)
- format reference for GGUF, MXFP4, Q4_K and Q6_K bit-compatible kernel implementations
- architecture semantics reference for GPT-OSS and Qwen3MoE forward passes

The kernel implementations in `crates/moeflux-kernels` are Rust reimplementations written to be
bit-compatible with ggml quantization formats; format layouts are factual interoperability
specifications, not copied code. llama.cpp is MIT-licensed; see
benchmarks/raw/llama.cpp-baseline/LICENSE when the baseline tree is present.

## Rust crate dependencies

See `Cargo.lock` for the full transitive dependency tree. Notable direct dependencies:
- tokenizers (Apache-2.0) — HF tokenizer runtime
- ash (MIT/Apache-2.0) — Vulkan bindings
- rayon (MIT/Apache-2.0) — data parallelism
- serde/serde_json (MIT/Apache-2.0), clap (MIT/Apache-2.0), memmap2 (MIT/Apache-2.0), sha2 (MIT/Apache-2.0)

## Model weights

Model weights are never distributed with this repository. Users supply their own checkpoints;
license terms belong to the respective model publishers (GPT-OSS: Apache-2.0; Qwen3: Apache-2.0).
