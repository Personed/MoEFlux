# Model registry and reproducibility

Selection dated 2026-12-09. Sizes are publisher-listed decimal GB, not observed memory. All checkpoints must be re-resolved, pinned and verified before use. Do not use mutable `main` in a recorded benchmark. This seed does not download any model.

| Role | Model repository | Quant / size | Why |
|---|---|---|---|
| Bring-up (modified) | https://huggingface.co/bartowski/p-e-w_gpt-oss-20b-heretic-GGUF | MXFP4_MOE, 12.11 GB | Same GPT-OSS family, cheap correctness/compute prototype |
| Target (modified) | https://huggingface.co/bartowski/kldzj_gpt-oss-120b-heretic-v2-GGUF | MXFP4_MOE, 63.39 GB, split | 116.83B original architecture / 5.13B active; significant streaming experiment |
| Control | https://huggingface.co/openai/gpt-oss-20b and https://huggingface.co/openai/gpt-oss-120b | Native MXFP4 | Official architecture and independent control |
| Alternate (modified) | https://huggingface.co/lhca521/Qwen3.6-35B-A3B-Abliterated-Heretic-GGUF | Q4_K_M | 35.95B total, ~3B active, hybrid architecture; second adapter |
| Alternate control | https://huggingface.co/Qwen/Qwen3.6-35B-A3B | Match quantization as closely as possible | Quality control |

Modified checkpoints are supplied by third parties. No independent validation of model quality, upstream revisions, licenses or benchmark numbers has been done here. Verify license terms and actual shard metadata; use official controls for architecture and behavior comparisons. The runtime is neutral with respect to model behavior and will not train or tune refusal-removal methods. Test benign workloads (code, math, summarization, text). Never run untrusted repository code. GPT-OSS requires Harmony response formatting; Qwen requires its corresponding template. Tokenizers and stop IDs must be model-specific.

## Download / lock procedure

1. Install Hugging Face CLI in a research environment (not runtime dependency). `hf download REPO --dry-run --include '*MXFP4_MOE*'` if supported by installed CLI; otherwise inspect file tree first. Confirm matching exact filenames and all split shards. Do not download whole repository with all quants. Check free disk; reserve at least ~80 GB for target model + logs, ~150 GB if generating a duplicate full packed store; calculate actual need for additional variants.
2. Resolve repository revision from Hugging Face API or CLI; store 40-hex commit SHA, selected filenames, SHA-256, byte counts, source URL and license. Use `hf download REPO --revision SHA --include '*MXFP4_MOE*' --local-dir /absolute/model/path` after confirming patterns. Never assume the pattern matches all shards; compare actual listed filenames. Qwen use verified Q4_K_M shard pattern. For base control GGUF, use a compatible pinned conversion or verified GGUF and record quantization tool revision. Do not convert all weights in RAM on target hardware.
3. `sha256sum` each shard, record manifests outside Git if paths are private; commit only sanitized metadata. Model files excluded by .gitignore. Verify shards and tokenizer from model metadata. Do not compare different model variants as if they were same weights.
4. Import with exact quantization, record format/version and packed-store hash. If quality-preserving alternative precision is tested, label and fingerprint it separately.

Official sources: https://deploymentsafety.openai.com/gpt-oss/architecture ; https://huggingface.co/openai/gpt-oss-120b/blob/main/config.json ; https://github.com/openai/gpt-oss . Model cards are external evidence, not measured MoeFlux results.
