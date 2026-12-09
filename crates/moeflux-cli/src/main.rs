use clap::{Parser, Subcommand};
use moeflux_core::{MoefluxError, Result};
use moeflux_format::{ExpertIndex, GgufShardSet};
use moeflux_kernels::{
    dequantize_row_mxfp4, dot_f32, dot_f32_scalar, dot_mxfp4_f32, dot_mxfp4_f32_scalar,
    quantize_row_mxfp4_ref, MXFP4_BLOCK_VALUES,
};
use moeflux_model::GptOssModel;
use moeflux_store::IoExecutor;
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(name = "moeflux", version, about = "MoEFlux research runtime tools")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Print machine, OS, CPU, memory, GPU, filesystem and target-compatibility inventory as JSON.
    Doctor {
        #[arg(long)]
        json: bool,
    },
    /// Validate and inspect one or more GGUF shards without executing untrusted model code.
    Inspect {
        #[arg(long, required = true, num_args = 1..)]
        model: Vec<PathBuf>,
        #[arg(long)]
        full_tensor_list: bool,
    },
    /// Tokenize a prompt and greedily decode a short local continuation.
    GenerateSmoke {
        #[arg(long, required = true, num_args = 1..)]
        model: Vec<PathBuf>,
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 4)]
        max_new_tokens: usize,
        #[arg(long, default_value_t = 1024)]
        max_positions: usize,
        #[arg(long)]
        no_add_bos: bool,
        #[arg(long, default_value_t = 512)]
        expert_cache_mib: usize,
        #[arg(long)]
        mmap_experts: bool,
        #[arg(long)]
        gpu_head: bool,
        /// EXPERIMENTAL approximate mode: use only the top N experts per token instead of the native 4.
        /// Not exact inference — output is labeled experimental and must not be cited as qualifying.
        #[arg(long, default_value_t = 0)]
        experimental_topk: usize,
        /// Number of hottest experts to pin in device-local VRAM (frequency-guided residency; never substitution).
        #[arg(long, default_value_t = 0)]
        gpu_experts: usize,
        /// JSON frequency table [[layer, expert, count], ...] sorted hot-first, e.g. from scripts/expert_frequency.py.
        #[arg(long)]
        expert_frequency: Option<PathBuf>,
        #[arg(long, default_value_t = 6144)]
        gpu_expert_vram_mib: u64,
        #[arg(long)]
        no_batch_prefill: bool,
        #[arg(long)]
        routing_trace_out: Option<PathBuf>,
    },
    /// Execute real single-token forward passes through a local GPT-OSS GGUF checkpoint.
    /// This is a numerical smoke/parity path, not a generation-throughput benchmark.
    ForwardSmoke {
        #[arg(long, required = true, num_args = 1..)]
        model: Vec<PathBuf>,
        #[arg(long, default_value_t = 199998)]
        token: u32,
        #[arg(long, default_value_t = 1)]
        steps: usize,
        #[arg(long, default_value_t = 256)]
        max_positions: usize,
    },
    /// Prefill-only top-k logit dump per prompt for cross-implementation quality comparison.
    QualityCheck {
        #[arg(long, required = true, num_args = 1..)]
        model: Vec<PathBuf>,
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long)]
        prompts: PathBuf,
        #[arg(long, default_value_t = 4096)]
        expert_cache_mib: usize,
        #[arg(long, default_value_t = 8)]
        top_k: usize,
        /// EXPERIMENTAL approximate mode; output labeled non-exact.
        #[arg(long, default_value_t = 0)]
        experimental_topk: usize,
    },
    /// Hash model files with SHA-256 and optionally compare against reference/model-manifest.json.
    Verify {
        #[arg(long, required = true, num_args = 1..)]
        model: Vec<PathBuf>,
    },
    /// Decode a short continuation with the Qwen3MoE adapter (P8.5 correctness slice).
    QwenSmoke {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 16)]
        max_new_tokens: usize,
        #[arg(long, default_value_t = 4096)]
        expert_cache_mib: usize,
    },
    /// Run deterministic scalar/SIMD MXFP4 numerical self-tests and a small synthetic timing probe.
    KernelSelftest,
    /// Serve a minimal local HTTP JSON API (127.0.0.1) for single-session generation.
    /// Exact mode, one generation at a time; research tooling, not a production server.
    Serve {
        #[arg(long, required = true, num_args = 1..)]
        model: Vec<PathBuf>,
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        #[arg(long, default_value_t = 4096)]
        expert_cache_mib: usize,
        #[arg(long, default_value_t = 1024)]
        max_positions: usize,
    },
    /// Non-destructive positional-read probe against an existing local file.
    BenchIo {
        #[arg(long)]
        file: PathBuf,
        #[arg(long, default_value_t = 4_406_400)]
        block_bytes: usize,
        #[arg(long, default_value_t = 128)]
        reads: usize,
        #[arg(long, default_value_t = 4)]
        workers: usize,
        #[arg(long, default_value_t = 16)]
        queue_depth: usize,
        #[arg(long)]
        sequential: bool,
    },
}

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(2);
    }
}

fn run() -> Result<()> {
    match Cli::parse().command {
        Command::Doctor { json: _ } => {
            let report = doctor();
            println!(
                "{}",
                serde_json::to_string_pretty(&report).expect("JSON serialization")
            );
        }
        Command::Inspect {
            model,
            full_tensor_list,
        } => inspect(&model, full_tensor_list)?,
        Command::GenerateSmoke {
            model,
            tokenizer,
            prompt,
            max_new_tokens,
            max_positions,
            no_add_bos,
            expert_cache_mib,
            mmap_experts,
            gpu_head,
            experimental_topk,
            gpu_experts,
            expert_frequency,
            gpu_expert_vram_mib,
            no_batch_prefill,
            routing_trace_out,
        } => generate_smoke(
            &model,
            &tokenizer,
            &prompt,
            max_new_tokens,
            max_positions,
            no_add_bos,
            expert_cache_mib,
            mmap_experts,
            gpu_head,
            experimental_topk,
            gpu_experts,
            expert_frequency,
            gpu_expert_vram_mib,
            no_batch_prefill,
            routing_trace_out,
        )?,
        Command::ForwardSmoke {
            model,
            token,
            steps,
            max_positions,
        } => forward_smoke(&model, token, steps, max_positions)?,
        Command::QualityCheck {
            model,
            tokenizer,
            prompts,
            expert_cache_mib,
            top_k,
            experimental_topk,
        } => quality_check(
            &model,
            &tokenizer,
            &prompts,
            expert_cache_mib,
            top_k,
            experimental_topk,
        )?,
        Command::Verify { model } => verify_models(&model)?,
        Command::QwenSmoke {
            model,
            tokenizer,
            prompt,
            max_new_tokens,
            expert_cache_mib,
        } => qwen_smoke(
            &model,
            &tokenizer,
            &prompt,
            max_new_tokens,
            expert_cache_mib,
        )?,
        Command::KernelSelftest => kernel_selftest()?,
        Command::Serve {
            model,
            tokenizer,
            port,
            expert_cache_mib,
            max_positions,
        } => serve(&model, &tokenizer, port, expert_cache_mib, max_positions)?,
        Command::BenchIo {
            file,
            block_bytes,
            reads,
            workers,
            queue_depth,
            sequential,
        } => bench_io(&file, block_bytes, reads, workers, queue_depth, sequential)?,
    }
    Ok(())
}

#[derive(Serialize)]
struct GenerateSmokeReport {
    schema_version: u32,
    result_type: &'static str,
    inference_claim: &'static str,
    model_files: Vec<String>,
    prompt: String,
    prompt_token_count: usize,
    generated_token_count: usize,
    prompt_tokens: Vec<u32>,
    generated_tokens: Vec<u32>,
    generated_text: String,
    prefill_seconds: f64,
    decode_seconds: f64,
    prefill_tokens_per_second: f64,
    decode_tokens_per_second: f64,
    stopped_at_eos: bool,
    final_prompt_logits_fnv1a64: String,
    final_prompt_top_logits: Vec<TopLogit>,
    expert_backend: &'static str,
    expert_cache_capacity_bytes: Option<usize>,
    expert_cache_resident_bytes: Option<usize>,
    expert_cache_metrics: Option<moeflux_cache::CacheMetrics>,
    routing_stats: Option<RoutingStats>,
    gpu_output_head: bool,
    gpu_experts_pinned: usize,
    gpu_expert_vram_bytes: u64,
    phase_seconds: Option<serde_json::Value>,
    experimental_approximate_mode: Option<String>,
    memory_budget: serde_json::Value,
    peak_rss_bytes: Option<u64>,
    caveat: &'static str,
}

fn kv_cache_bytes(config: &moeflux_model::GptOssConfig, max_positions: usize) -> u64 {
    let width = (config.attention_kv_heads * config.attention_key_length) as u64;
    (0..config.block_count)
        .map(|layer| {
            let slots = if config.head_is_sliding_window(layer) {
                max_positions.min(config.sliding_window)
            } else {
                max_positions
            };
            slots as u64 * width * 4 * 2
        })
        .sum()
}

fn model_gpu_expert_bytes() -> u64 {
    GPU_EXPERT_TIER_BYTES.load(std::sync::atomic::Ordering::Relaxed)
}

static GPU_EXPERT_TIER_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn memory_budget_report(
    config: &moeflux_model::GptOssConfig,
    max_positions: usize,
    expert_cache_bytes: usize,
    gpu_head: bool,
) -> serde_json::Value {
    let kv = kv_cache_bytes(config, max_positions);
    let logits = config.vocab_size as u64 * 4;
    // Dense per-forward scratch: embedding + attention vectors + MoE hidden, rough upper bound.
    let scratch = (config.embedding_length * 8
        + config.feed_forward_length * 4
        + config.q_width() * 2) as u64
        * 4;
    let gpu_head_bytes = if gpu_head {
        config.vocab_size as u64 * config.embedding_length as u64 / 32 * 34
    } else {
        0
    };
    let gpu_expert_bytes = model_gpu_expert_bytes();
    let controlled_total =
        kv + logits + scratch + expert_cache_bytes as u64 + gpu_head_bytes + gpu_expert_bytes;
    serde_json::json!({
        "kv_cache_bytes": kv,
        "logits_bytes": logits,
        "per_forward_scratch_bytes_estimate": scratch,
        "expert_cache_capacity_bytes": expert_cache_bytes,
        "gpu_head_weight_bytes_host_visible": gpu_head_bytes,
        "gpu_expert_vram_bytes": gpu_expert_bytes,
        "controlled_total_bytes": controlled_total,
        "uncontrolled_note": "dense weight page cache (non-expert tensors are mmapd), tokenizer tables and OS memory are outside this accounting; expert streaming uses O_DIRECT so no expert byte persists as hidden page-cache memory",
    })
}

fn verify_models(paths: &[PathBuf]) -> Result<()> {
    use sha2::Digest;
    let mut entries = Vec::new();
    for path in paths {
        let mut file = std::fs::File::open(path)?;
        let mut hasher = sha2::Sha256::new();
        std::io::copy(&mut file, &mut hasher)?;
        let sha256 = format!("{:x}", hasher.finalize());
        entries.push(serde_json::json!({
            "path": path.display().to_string(),
            "bytes": std::fs::metadata(path)?.len(),
            "sha256": sha256,
        }));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "schema_version": 1,
            "result_type": "model_hash_verification",
            "files": entries,
        }))
        .expect("JSON serialization")
    );
    Ok(())
}

fn peak_rss_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb = rest
                .trim()
                .trim_end_matches(" kB")
                .trim()
                .parse::<u64>()
                .ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

#[derive(serde::Serialize)]
struct RoutingStats {
    forwards: usize,
    layers: usize,
    experts_per_layer: usize,
    mean_adjacent_token_shared_experts: f64,
    max_adjacent_token_shared_experts: usize,
    unique_expert_fraction: f64,
}

#[allow(clippy::too_many_arguments)]
fn generate_smoke(
    paths: &[PathBuf],
    tokenizer_path: &PathBuf,
    prompt: &str,
    max_new_tokens: usize,
    max_positions: usize,
    no_add_bos: bool,
    expert_cache_mib: usize,
    mmap_experts: bool,
    gpu_head: bool,
    experimental_topk: usize,
    gpu_experts: usize,
    expert_frequency: Option<PathBuf>,
    gpu_expert_vram_mib: u64,
    no_batch_prefill: bool,
    routing_trace_out: Option<PathBuf>,
) -> Result<()> {
    moeflux_model::gpt_oss::EXPERIMENTAL_TOPK_OVERRIDE
        .store(experimental_topk, std::sync::atomic::Ordering::Relaxed);
    let model = if mmap_experts {
        GptOssModel::open(paths)?
    } else {
        GptOssModel::open_streaming_experts(paths, expert_cache_mib * 1024 * 1024)?
    };
    if gpu_head {
        model.enable_gpu_output_head()?;
    }
    let mut gpu_experts_pinned = 0_usize;
    let mut gpu_expert_vram_bytes = 0_u64;
    if gpu_experts > 0 {
        let slots = if let Some(freq_path) = &expert_frequency {
            let raw: Vec<(usize, usize, u64)> =
                serde_json::from_slice(&std::fs::read(freq_path).map_err(|error| {
                    MoefluxError::InvalidInput(format!(
                        "expert frequency file {} unreadable: {error}",
                        freq_path.display()
                    ))
                })?)
                .map_err(|error| {
                    MoefluxError::InvalidInput(format!("expert frequency json invalid: {error}"))
                })?;
            raw.iter().map(|&(l, e, _)| (l, e)).collect::<Vec<_>>()
        } else {
            let mut round_robin = Vec::new();
            for expert in 0..model.config.expert_count {
                for layer in 0..model.config.block_count {
                    round_robin.push((layer, expert));
                }
            }
            round_robin
        };
        let budget = gpu_expert_vram_mib * 1024 * 1024;
        let selected = slots.into_iter().take(gpu_experts).collect::<Vec<_>>();
        let (pinned, bytes) = model.enable_gpu_experts(&selected, budget)?;
        gpu_experts_pinned = pinned;
        gpu_expert_vram_bytes = bytes;
        GPU_EXPERT_TIER_BYTES.store(bytes, std::sync::atomic::Ordering::Relaxed);
    }
    let tokenizer = tokenizers::Tokenizer::from_file(tokenizer_path).map_err(|error| {
        MoefluxError::InvalidInput(format!(
            "failed to load tokenizer {}: {error}",
            tokenizer_path.display()
        ))
    })?;
    let mut tokens = tokenizer
        .encode(prompt, false)
        .map_err(|error| MoefluxError::InvalidInput(format!("tokenizer encode failed: {error}")))?
        .get_ids()
        .to_vec();
    if !no_add_bos && model.config.add_bos_token {
        if let Some(bos) = model.config.bos_token_id {
            tokens.insert(0, bos);
        }
    }
    if tokens.is_empty() {
        return Err(MoefluxError::InvalidInput(
            "prompt tokenized to zero tokens".into(),
        ));
    }
    if tokens.len() + max_new_tokens > max_positions {
        return Err(MoefluxError::InvalidInput(format!(
            "prompt {} + generation {max_new_tokens} exceeds max positions {max_positions}",
            tokens.len()
        )));
    }

    moeflux_model::gpt_oss::profile_reset();
    let mut session = model.new_session(max_positions);
    session.record_routing = true;
    let prefill_start = Instant::now();
    let mut logits = if no_batch_prefill {
        let mut logits = Vec::new();
        for token in &tokens {
            logits = model.forward_next(&mut session, *token)?;
        }
        logits
    } else {
        model.forward_prefill(&mut session, &tokens)?
    };
    let prefill_seconds = prefill_start.elapsed().as_secs_f64();

    let mut prompt_ranked = logits.iter().copied().enumerate().collect::<Vec<_>>();
    prompt_ranked.sort_by(|(ia, a), (ib, b)| {
        b.partial_cmp(a)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| ia.cmp(ib))
    });
    let final_prompt_top_logits = prompt_ranked
        .iter()
        .take(20)
        .map(|(token, logit)| TopLogit {
            token: *token,
            logit: *logit,
        })
        .collect::<Vec<_>>();
    let mut prompt_hash = 0xcbf29ce484222325_u64;
    for value in &logits {
        for byte in value.to_le_bytes() {
            prompt_hash ^= u64::from(byte);
            prompt_hash = prompt_hash.wrapping_mul(0x100000001b3);
        }
    }

    let mut generated = Vec::new();
    let decode_start = Instant::now();
    let mut stopped_at_eos = false;
    for step in 0..max_new_tokens {
        let next = argmax(&logits)?;
        generated.push(next);
        if Some(next) == model.config.eos_token_id {
            stopped_at_eos = true;
            break;
        }
        if step + 1 < max_new_tokens {
            logits = model.forward_next(&mut session, next)?;
        }
    }
    let decode_seconds = decode_start.elapsed().as_secs_f64();
    let generated_text = tokenizer
        .decode(&generated, false)
        .map_err(|error| MoefluxError::InvalidInput(format!("tokenizer decode failed: {error}")))?;
    let generated_len = generated.len();
    if let Some(trace_path) = &routing_trace_out {
        let trace = serde_json::json!({
            "schema_version": 1,
            "result_type": "routing_trace",
            "layers": model.config.block_count,
            "expert_count": model.config.expert_count,
            "routing_log": session.routing_log,
        });
        std::fs::write(
            trace_path,
            serde_json::to_string(&trace).expect("trace serialization"),
        )?;
    }
    let layers = model.config.block_count;
    let routing_stats =
        if session.routing_log.len() >= layers * 2 && session.routing_log.len() % layers == 0 {
            let forwards = session.routing_log.len() / layers;
            let width = session.routing_log[0].len();
            let mut overlaps = Vec::new();
            let mut usage = vec![0_usize; model.config.expert_count * layers];
            for token_layers in session.routing_log.chunks(layers) {
                for (layer, experts) in token_layers.iter().enumerate() {
                    for &expert in experts {
                        if expert < model.config.expert_count {
                            usage[layer * model.config.expert_count + expert] += 1;
                        }
                    }
                }
            }
            for pair in session
                .routing_log
                .chunks(layers)
                .collect::<Vec<_>>()
                .windows(2)
            {
                for layer in 0..layers {
                    let a = &pair[0][layer];
                    let b = &pair[1][layer];
                    let shared = a.iter().filter(|expert| b.contains(expert)).count();
                    overlaps.push(shared);
                }
            }
            let mean_overlap = if overlaps.is_empty() {
                0.0
            } else {
                overlaps.iter().sum::<usize>() as f64 / overlaps.len() as f64
            };
            let max_overlap = overlaps.iter().copied().max().unwrap_or(0);
            let used = usage.iter().filter(|count| **count > 0).count();
            Some(RoutingStats {
                forwards,
                layers,
                experts_per_layer: width,
                mean_adjacent_token_shared_experts: mean_overlap,
                max_adjacent_token_shared_experts: max_overlap,
                unique_expert_fraction: used as f64 / (layers * model.config.expert_count) as f64,
            })
        } else {
            None
        };
    let report = GenerateSmokeReport {
        schema_version: 1,
        result_type: "greedy_generate_smoke",
        inference_claim: "real local checkpoint prompt evaluation and token generation",
        model_files: paths.iter().map(|p| p.display().to_string()).collect(),
        prompt: prompt.to_owned(),
        prompt_token_count: tokens.len(),
        generated_token_count: generated.len(),
        prompt_tokens: tokens,
        generated_tokens: generated,
        generated_text,
        prefill_seconds,
        decode_seconds,
        prefill_tokens_per_second: (session.position.saturating_sub(generated_len)) as f64
            / prefill_seconds.max(1e-12),
        decode_tokens_per_second: generated_len as f64 / decode_seconds.max(1e-12),
        stopped_at_eos,
        final_prompt_logits_fnv1a64: format!("{prompt_hash:016x}"),
        final_prompt_top_logits,
        expert_backend: if mmap_experts { "mmap" } else { "streaming_bounded_cache" },
        expert_cache_capacity_bytes: (!mmap_experts).then_some(expert_cache_mib * 1024 * 1024),
        expert_cache_resident_bytes: model.expert_cache_resident_bytes(),
        expert_cache_metrics: model.expert_cache_metrics(),
        routing_stats,
        gpu_output_head: gpu_head && model.has_gpu_output_head(),
        gpu_experts_pinned,
        gpu_expert_vram_bytes,
        phase_seconds: {
            let [attn, fetch, moe_total, head, prefetch] =
                moeflux_model::gpt_oss::profile_snapshot();
            Some(serde_json::json!({
                "attention": attn as f64 / 1e9,
                "moe_expert_weight_access_blocking": fetch as f64 / 1e9,
                "moe_parallel_prefetch_wall": prefetch as f64 / 1e9,
                "moe_total": moe_total as f64 / 1e9,
                "output_head": head as f64 / 1e9,
                "note": "decode-path wall time by phase; moe_total includes fetch+compute+swiglu; attention excludes qkv projections"
            }))
        },
        memory_budget: memory_budget_report(
            &model.config,
            max_positions,
            if mmap_experts { 0 } else { expert_cache_mib * 1024 * 1024 },
            gpu_head,
        ),
        peak_rss_bytes: peak_rss_bytes(),
        caveat: "short greedy smoke path on non-target hardware; token-by-token prefill is correctness-oriented and not a qualifying throughput benchmark",
        experimental_approximate_mode: (experimental_topk > 0).then(|| {
            format!(
                "APPROXIMATE experimental mode: top-{experimental_topk} experts instead of native top-4; NOT exact inference; quality delta must be measured against exact baseline"
            )
        }),
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&report).expect("JSON serialization")
    );
    Ok(())
}

fn argmax(logits: &[f32]) -> Result<u32> {
    logits
        .iter()
        .enumerate()
        .max_by(|(ia, a), (ib, b)| {
            a.partial_cmp(b)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| ib.cmp(ia))
        })
        .map(|(index, _)| index as u32)
        .ok_or_else(|| MoefluxError::InvalidInput("cannot argmax empty logits".into()))
}

#[derive(Serialize)]
struct ForwardSmokeReport {
    schema_version: u32,
    result_type: &'static str,
    inference_claim: &'static str,
    model_files: Vec<String>,
    token: u32,
    steps: usize,
    elapsed_seconds: f64,
    forward_passes_per_second: f64,
    logits_len: usize,
    top_logits: Vec<TopLogit>,
    logits_fnv1a64: String,
    all_finite: bool,
    caveat: &'static str,
}

#[derive(Serialize)]
struct TopLogit {
    token: usize,
    logit: f32,
}

fn forward_smoke(paths: &[PathBuf], token: u32, steps: usize, max_positions: usize) -> Result<()> {
    if steps == 0 {
        return Err(MoefluxError::InvalidInput(
            "forward-smoke steps must be nonzero".into(),
        ));
    }
    let model = GptOssModel::open(paths)?;
    let mut session = model.new_session(max_positions);
    let start = Instant::now();
    let mut logits = Vec::new();
    for _ in 0..steps {
        logits = model.forward_next(&mut session, token)?;
    }
    let elapsed = start.elapsed().as_secs_f64();
    let mut ranked = logits.iter().copied().enumerate().collect::<Vec<_>>();
    ranked.sort_by(|(ia, a), (ib, b)| {
        b.partial_cmp(a)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| ia.cmp(ib))
    });
    let top_logits = ranked
        .iter()
        .take(10)
        .map(|(token, logit)| TopLogit {
            token: *token,
            logit: *logit,
        })
        .collect::<Vec<_>>();
    let mut hash = 0xcbf29ce484222325_u64;
    for value in &logits {
        for byte in value.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    let report = ForwardSmokeReport {
        schema_version: 1,
        result_type: "single_token_forward_smoke",
        inference_claim: "real local checkpoint forward computation",
        model_files: paths.iter().map(|p| p.display().to_string()).collect(),
        token,
        steps,
        elapsed_seconds: elapsed,
        forward_passes_per_second: steps as f64 / elapsed.max(1e-12),
        logits_len: logits.len(),
        top_logits,
        logits_fnv1a64: format!("{hash:016x}"),
        all_finite: logits.iter().all(|v| v.is_finite()),
        caveat: "repeats one supplied token without tokenizer/chat-template prompting; not prefill, decode generation, or target-hardware throughput evidence",
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&report).expect("JSON serialization")
    );
    Ok(())
}

#[derive(Serialize)]
struct DoctorReport {
    schema_version: u32,
    result_type: &'static str,
    target_validation: bool,
    os: BTreeMap<String, String>,
    cpu: CpuReport,
    memory: MemoryReport,
    gpu: GpuReport,
    storage: BTreeMap<String, String>,
    target_compatibility: TargetCompatibility,
}

#[derive(Serialize)]
struct CpuReport {
    model: Option<String>,
    logical_cpus: usize,
    relevant_flags: BTreeMap<String, bool>,
}

#[derive(Serialize)]
struct MemoryReport {
    total_kib: Option<u64>,
    available_kib: Option<u64>,
    swap_total_kib: Option<u64>,
    swap_free_kib: Option<u64>,
}

#[derive(Serialize)]
struct GpuReport {
    dev_dri_present: bool,
    lspci_display_lines: Vec<String>,
    vulkaninfo_available: bool,
    rx580_present: bool,
}

#[derive(Serialize)]
struct TargetCompatibility {
    is_ryzen_5_4600g: bool,
    has_rx580_linux_radv: bool,
    physical_memory_matches_16gib: bool,
    qualifying_target_hardware: bool,
    notes: Vec<String>,
}

fn doctor() -> DoctorReport {
    let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let meminfo = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let cpu_model = cpuinfo
        .lines()
        .find_map(|line| {
            line.strip_prefix("model name")
                .and_then(|v| v.split(':').nth(1))
        })
        .map(str::trim)
        .map(str::to_owned);
    let flags = cpuinfo
        .lines()
        .find_map(|line| line.strip_prefix("flags").and_then(|v| v.split(':').nth(1)))
        .unwrap_or_default()
        .split_whitespace()
        .map(str::to_owned)
        .collect::<std::collections::BTreeSet<_>>();
    let logical_cpus = cpuinfo
        .lines()
        .filter(|line| line.starts_with("processor"))
        .count()
        .max(1);
    let relevant_flags = ["avx2", "fma", "sse4_2", "bmi2", "prefetchw"]
        .into_iter()
        .map(|flag| (flag.to_owned(), flags.contains(flag)))
        .collect::<BTreeMap<_, _>>();

    let memory = MemoryReport {
        total_kib: meminfo_value(&meminfo, "MemTotal"),
        available_kib: meminfo_value(&meminfo, "MemAvailable"),
        swap_total_kib: meminfo_value(&meminfo, "SwapTotal"),
        swap_free_kib: meminfo_value(&meminfo, "SwapFree"),
    };

    let mut os = BTreeMap::new();
    if let Ok(os_release) = std::fs::read_to_string("/etc/os-release") {
        for line in os_release.lines() {
            if let Some((key, value)) = line.split_once('=') {
                os.insert(key.to_owned(), value.trim_matches('"').to_owned());
            }
        }
    }
    os.insert(
        "kernel_release".into(),
        command_stdout("uname", &["-r"]).unwrap_or_else(|| "unknown".into()),
    );

    let lspci_display_lines = command_stdout(
        "sh",
        &[
            "-c",
            "lspci 2>/dev/null | grep -Ei 'vga|3d|display' || true",
        ],
    )
    .unwrap_or_default()
    .lines()
    .map(str::to_owned)
    .collect::<Vec<_>>();
    let rx580_present = lspci_display_lines.iter().any(|line| {
        line.to_ascii_lowercase().contains("rx 580")
            || line.to_ascii_lowercase().contains("polaris")
    });
    let mut storage = BTreeMap::new();
    storage.insert(
        "df_repo".into(),
        command_stdout("df", &["-hT", "."]).unwrap_or_else(|| "unavailable".into()),
    );
    storage.insert(
        "lsblk".into(),
        command_stdout("lsblk", &["-o", "NAME,MODEL,SIZE,TYPE,TRAN,MOUNTPOINTS"])
            .unwrap_or_else(|| "unavailable".into()),
    );

    let total_kib = memory.total_kib.unwrap_or(0);
    let memory_matches = (15 * 1024 * 1024..=17 * 1024 * 1024).contains(&total_kib);
    let is_ryzen = cpu_model
        .as_deref()
        .map(|model| model.contains("Ryzen 5 4600G"))
        .unwrap_or(false);
    let mut notes = Vec::new();
    if !is_ryzen {
        notes.push("current CPU is not the Ryzen 5 4600G target".into());
    }
    if !rx580_present {
        notes.push("no RX 580/Polaris display device detected".into());
    }
    if !memory_matches {
        notes.push("visible system memory does not match the 16 GiB target constraint".into());
    }
    notes.push(
        "this inventory is environment evidence only and not target hardware validation".into(),
    );

    DoctorReport {
        schema_version: 1,
        result_type: "hardware_inventory",
        target_validation: false,
        os,
        cpu: CpuReport {
            model: cpu_model,
            logical_cpus,
            relevant_flags,
        },
        memory,
        gpu: GpuReport {
            dev_dri_present: std::path::Path::new("/dev/dri").exists(),
            lspci_display_lines,
            vulkaninfo_available: command_stdout(
                "sh",
                &[
                    "-c",
                    "command -v vulkaninfo >/dev/null && echo yes || echo no",
                ],
            )
            .map(|v| v.trim() == "yes")
            .unwrap_or(false),
            rx580_present,
        },
        storage,
        target_compatibility: TargetCompatibility {
            is_ryzen_5_4600g: is_ryzen,
            has_rx580_linux_radv: rx580_present,
            physical_memory_matches_16gib: memory_matches,
            qualifying_target_hardware: false,
            notes,
        },
    }
}

fn meminfo_value(meminfo: &str, key: &str) -> Option<u64> {
    meminfo.lines().find_map(|line| {
        let (name, rest) = line.split_once(':')?;
        if name != key {
            return None;
        }
        rest.split_whitespace().next()?.parse().ok()
    })
}

fn command_stdout(command: &str, args: &[&str]) -> Option<String> {
    let output = std::process::Command::new(command)
        .args(args)
        .output()
        .ok()?;
    if output.status.success() {
        Some(String::from_utf8_lossy(&output.stdout).trim().to_owned())
    } else {
        None
    }
}

fn inspect(paths: &[PathBuf], full_tensor_list: bool) -> Result<()> {
    let shards = GgufShardSet::open(paths)?;
    let mut expert_spans = Vec::new();
    let mut files = Vec::new();
    for (file_index, file) in shards.files().iter().enumerate() {
        let index = ExpertIndex::from_gguf_with_file_index(file, file_index)?;
        expert_spans.extend(index.spans);
        let mut metadata = BTreeMap::new();
        for key in [
            "general.architecture",
            "general.name",
            "general.file_type",
            "gpt-oss.block_count",
            "gpt-oss.embedding_length",
            "gpt-oss.expert_count",
            "gpt-oss.expert_used_count",
            "gpt-oss.attention.head_count",
            "gpt-oss.attention.head_count_kv",
            "gpt-oss.attention.sliding_window",
        ] {
            if let Some(value) = file.metadata_value(key) {
                metadata.insert(
                    key,
                    serde_json::to_value(value).unwrap_or(serde_json::Value::Null),
                );
            }
        }
        files.push(serde_json::json!({
            "path": file.path(),
            "version": file.header().version,
            "architecture": file.architecture(),
            "tensor_count": file.header().tensor_count,
            "metadata_count": file.header().metadata_kv_count,
            "data_start": file.data_start(),
            "alignment": file.alignment(),
            "selected_metadata": metadata,
            "tensors": if full_tensor_list {
                serde_json::to_value(file.tensors()).map_err(|e| MoefluxError::InvalidInput(e.to_string()))?
            } else {
                serde_json::Value::Null
            },
        }));
    }
    let total_expert_bytes = expert_spans
        .iter()
        .map(|span| {
            span.bytes_per_expert
                .saturating_mul(u64::from(span.expert_count))
        })
        .sum::<u64>();
    let report = serde_json::json!({
        "schema_version": 1,
        "result_type": "gguf_inspection",
        "files": files,
        "expert_index": {
            "span_count": expert_spans.len(),
            "total_indexed_bytes": total_expert_bytes,
            "spans_preview": expert_spans.iter().take(12).collect::<Vec<_>>(),
        },
        "validation_notes": [
            "parser validates metadata, shapes, quant block boundaries, offsets and file bounds",
            "expert indexing assumes GPT-OSS gate/up/down tensors store the expert axis as the outer GGUF dimension"
        ]
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&report).expect("JSON serialization")
    );
    Ok(())
}

fn kernel_selftest() -> Result<()> {
    let len = MXFP4_BLOCK_VALUES * 128;
    let input = (0..len)
        .map(|i| (((i * 37 + 11) % 101) as f32 - 50.0) / 17.0)
        .collect::<Vec<_>>();
    let rhs = (0..len)
        .map(|i| ((i * 19 % 47) as f32 - 23.0) / 5.0)
        .collect::<Vec<_>>();
    let mut packed = vec![0_u8; len / MXFP4_BLOCK_VALUES * 17];
    quantize_row_mxfp4_ref(&input, &mut packed)?;
    let mut dequantized = vec![0.0; len];
    dequantize_row_mxfp4(&packed, &mut dequantized)?;
    let oracle = dot_f32_scalar(&dequantized, &rhs);
    let scalar = dot_mxfp4_f32_scalar(&packed, &rhs)?;
    let dispatch = dot_mxfp4_f32(&packed, &rhs)?;
    let dense_dispatch = dot_f32(&dequantized, &rhs)?;

    let iterations = 200;
    let start = Instant::now();
    let mut acc = 0.0;
    for _ in 0..iterations {
        acc += dot_mxfp4_f32_scalar(&packed, &rhs)?;
    }
    let scalar_ns = start.elapsed().as_nanos() as f64 / iterations as f64;
    let start = Instant::now();
    for _ in 0..iterations {
        acc += dot_mxfp4_f32(&packed, &rhs)?;
    }
    let dispatch_ns = start.elapsed().as_nanos() as f64 / iterations as f64;
    std::hint::black_box(acc);

    let report = serde_json::json!({
        "schema_version": 1,
        "result_type": "synthetic_kernel_selftest",
        "oracle": oracle,
        "scalar": scalar,
        "dispatch": dispatch,
        "dense_dispatch": dense_dispatch,
        "max_abs_error_vs_oracle": (dispatch - oracle).abs(),
        "synthetic_timing": {
            "elements_per_dot": len,
            "scalar_ns_per_dot": scalar_ns,
            "dispatch_ns_per_dot": dispatch_ns,
            "note": "small in-cache synthetic probe; not model inference and not a throughput result"
        },
        "passed": (scalar - oracle).abs() / oracle.abs().max(1.0) < 1e-5
            && (dispatch - oracle).abs() / oracle.abs().max(1.0) < 1e-5
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&report).expect("JSON serialization")
    );
    if report["passed"].as_bool() == Some(true) {
        Ok(())
    } else {
        Err(MoefluxError::InvalidInput("kernel selftest failed".into()))
    }
}

fn bench_io(
    file: &PathBuf,
    block_bytes: usize,
    reads: usize,
    workers: usize,
    queue_depth: usize,
    sequential: bool,
) -> Result<()> {
    let len = std::fs::metadata(file)?.len();
    if block_bytes == 0 || len < block_bytes as u64 {
        return Err(MoefluxError::InvalidInput(format!(
            "file {} is too small for block size {block_bytes}",
            file.display()
        )));
    }
    let executor = IoExecutor::open(file, workers, queue_depth)?;
    let max_blocks = len / block_bytes as u64;
    let mut state = 0x9e3779b97f4a7c15_u64;
    let mut tickets = Vec::with_capacity(queue_depth);
    let started = Instant::now();
    let mut completed = 0_usize;
    while completed < reads {
        while tickets.len() < queue_depth && completed + tickets.len() < reads {
            let index = completed + tickets.len();
            let block = if sequential {
                (index as u64) % max_blocks
            } else {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state % max_blocks
            };
            tickets.push(executor.submit(block * block_bytes as u64, block_bytes)?);
        }
        let ticket = tickets.remove(0);
        let bytes = ticket.wait()?;
        std::hint::black_box(bytes.first().copied().unwrap_or_default());
        completed += 1;
    }
    let elapsed = started.elapsed();
    let total_bytes = reads as u64 * block_bytes as u64;
    let report = serde_json::json!({
        "schema_version": 1,
        "result_type": "synthetic_io_probe",
        "file": file,
        "file_bytes": len,
        "block_bytes": block_bytes,
        "reads": reads,
        "workers": workers,
        "queue_depth": queue_depth,
        "pattern": if sequential { "sequential-blocks-mod-file" } else { "deterministic-random-blocks" },
        "elapsed_ns": elapsed.as_nanos(),
        "effective_bytes_per_second": total_bytes as f64 / elapsed.as_secs_f64(),
        "note": "non-destructive buffered positional-read probe; page-cache state unknown unless separately controlled"
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&report).expect("JSON serialization")
    );
    Ok(())
}

/// Minimal blocking HTTP/1.1 JSON server: GET /health, POST /generate
/// {"prompt","max_new_tokens"} -> {"text","tokens","decode_tokens_per_second"}.
/// One generation at a time behind a mutex; keep-alive out of scope.
fn serve(
    paths: &[PathBuf],
    tokenizer_path: &PathBuf,
    port: u16,
    expert_cache_mib: usize,
    max_positions: usize,
) -> Result<()> {
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    let model = GptOssModel::open_streaming_experts(paths, expert_cache_mib * 1024 * 1024)?;
    let tokenizer = tokenizers::Tokenizer::from_file(tokenizer_path)
        .map_err(|error| MoefluxError::InvalidInput(format!("tokenizer load failed: {error}")))?;
    let state = Arc::new((Mutex::new(model), tokenizer, max_positions));
    let listener = TcpListener::bind(("127.0.0.1", port))
        .map_err(|error| MoefluxError::Backend(format!("bind 127.0.0.1:{port} failed: {error}")))?;
    eprintln!("moeflux serve listening on 127.0.0.1:{port}");
    for stream in listener.incoming() {
        let Ok(mut stream) = stream else { continue };
        let state = state.clone();
        std::thread::spawn(move || {
            let _ = handle_connection(&mut stream, &state);
        });
    }

    fn handle_connection(
        stream: &mut std::net::TcpStream,
        state: &(Mutex<GptOssModel>, tokenizers::Tokenizer, usize),
    ) -> Result<()> {
        use std::io::{Read, Write};
        let mut buffer = vec![0_u8; 65536];
        let read = stream
            .read(&mut buffer)
            .map_err(|e| MoefluxError::Backend(format!("http read failed: {e}")))?;
        if read == 0 {
            return Ok(());
        }
        let request = String::from_utf8_lossy(&buffer[..read]).to_string();
        let mut lines = request.lines();
        let request_line = lines.next().unwrap_or_default();
        let body = request
            .find("\r\n\r\n")
            .map(|index| &request[index + 4..])
            .unwrap_or("");
        let (status, payload) = if request_line.starts_with("GET /health") {
            ("200 OK", serde_json::json!({"status":"ok"}).to_string())
        } else if request_line.starts_with("POST /generate") {
            let wants_stream = serde_json::from_str::<serde_json::Value>(body)
                .ok()
                .and_then(|v| v.get("stream").and_then(|v| v.as_bool()))
                .unwrap_or(false);
            if wants_stream {
                return generate_stream(state, body, stream);
            }
            match generate_request(state, body) {
                Ok(payload) => ("200 OK", payload),
                Err(error) => (
                    "400 Bad Request",
                    serde_json::json!({"error": error.to_string()}).to_string(),
                ),
            }
        } else {
            (
                "404 Not Found",
                serde_json::json!({"error":"unknown route"}).to_string(),
            )
        };
        let response = format!(
            "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{payload}",
            payload.len()
        );
        stream
            .write_all(response.as_bytes())
            .map_err(|e| MoefluxError::Backend(format!("http write failed: {e}")))?;
        Ok(())
    }

    fn generate_request(
        state: &(Mutex<GptOssModel>, tokenizers::Tokenizer, usize),
        body: &str,
    ) -> Result<String> {
        let request: serde_json::Value = serde_json::from_str(body)
            .map_err(|error| MoefluxError::InvalidInput(format!("invalid json body: {error}")))?;
        let prompt = request
            .get("prompt")
            .and_then(|value| value.as_str())
            .ok_or_else(|| MoefluxError::InvalidInput("missing prompt".into()))?;
        let max_new_tokens = request
            .get("max_new_tokens")
            .and_then(|value| value.as_u64())
            .unwrap_or(32) as usize;
        let (model_mutex, tokenizer, max_positions) = state;
        let model = model_mutex
            .lock()
            .map_err(|_| MoefluxError::Backend("model mutex poisoned".into()))?;
        let mut tokens = tokenizer
            .encode(prompt, false)
            .map_err(|error| MoefluxError::InvalidInput(format!("encode failed: {error}")))?
            .get_ids()
            .to_vec();
        if model.config.add_bos_token {
            if let Some(bos) = model.config.bos_token_id {
                tokens.insert(0, bos);
            }
        }
        if tokens.is_empty() || tokens.len() + max_new_tokens > *max_positions {
            return Err(MoefluxError::InvalidInput(
                "prompt empty or exceeds max positions".into(),
            ));
        }
        let mut session = model.new_session(*max_positions);
        let mut logits = model.forward_prefill(&mut session, &tokens)?;
        let decode_start = Instant::now();
        let mut generated = Vec::new();
        for _ in 0..max_new_tokens {
            let next = argmax(&logits)?;
            if Some(next) == model.config.eos_token_id {
                break;
            }
            generated.push(next);
            logits = model.forward_next(&mut session, next)?;
        }
        let decode_seconds = decode_start.elapsed().as_secs_f64();
        let text = tokenizer
            .decode(&generated, true)
            .map_err(|error| MoefluxError::InvalidInput(format!("decode failed: {error}")))?;
        Ok(serde_json::json!({
            "text": text,
            "tokens": generated,
            "token_count": generated.len(),
            "decode_seconds": decode_seconds,
            "decode_tokens_per_second": generated.len() as f64 / decode_seconds.max(1e-12),
            "mode": "exact",
        })
        .to_string())
    }
    Ok(())
}

/// Prefill each jsonl prompt (`{"id","prompt"}` per line) and emit top-k final logits.
/// Parity harness: compare against llama.cpp logit_dump on identical prompts/settings.
fn quality_check(
    paths: &[PathBuf],
    tokenizer_path: &PathBuf,
    prompts_path: &PathBuf,
    expert_cache_mib: usize,
    top_k: usize,
    experimental_topk: usize,
) -> Result<()> {
    moeflux_model::gpt_oss::EXPERIMENTAL_TOPK_OVERRIDE
        .store(experimental_topk, std::sync::atomic::Ordering::Relaxed);
    let model = GptOssModel::open_streaming_experts(paths, expert_cache_mib * 1024 * 1024)?;
    let tokenizer = tokenizers::Tokenizer::from_file(tokenizer_path)
        .map_err(|error| MoefluxError::InvalidInput(format!("tokenizer load failed: {error}")))?;
    let raw = std::fs::read_to_string(prompts_path)
        .map_err(|error| MoefluxError::InvalidInput(format!("prompts file unreadable: {error}")))?;
    let mut results = Vec::new();
    for line in raw.lines().filter(|line| !line.trim().is_empty()) {
        let row: serde_json::Value = serde_json::from_str(line).map_err(|error| {
            MoefluxError::InvalidInput(format!("prompt jsonl invalid: {error}"))
        })?;
        let id = row
            .get("id")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_owned();
        let prompt = row
            .get("prompt")
            .and_then(|v| v.as_str())
            .ok_or_else(|| MoefluxError::InvalidInput("prompt row missing prompt".into()))?;
        let mut tokens = tokenizer
            .encode(prompt, false)
            .map_err(|error| MoefluxError::InvalidInput(format!("encode failed: {error}")))?
            .get_ids()
            .to_vec();
        if model.config.add_bos_token {
            if let Some(bos) = model.config.bos_token_id {
                tokens.insert(0, bos);
            }
        }
        let mut session = model.new_session(tokens.len() + 8);
        let start = Instant::now();
        let logits = model.forward_prefill(&mut session, &tokens)?;
        let mut ranked = logits.iter().copied().enumerate().collect::<Vec<_>>();
        ranked.sort_by(|(ia, a), (ib, b)| {
            b.partial_cmp(a)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| ia.cmp(ib))
        });
        let top = ranked
            .iter()
            .take(top_k)
            .map(|&(token, logit)| serde_json::json!({"token": token, "logit": logit}))
            .collect::<Vec<_>>();
        results.push(serde_json::json!({
            "id": id,
            "prompt_tokens": tokens.len(),
            "prefill_seconds": start.elapsed().as_secs_f64(),
            "top_logits": top,
        }));
        eprintln!("quality-check {id}: done");
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "schema_version": 1,
            "result_type": "quality_prefill_logits",
            "implementation": "moeflux",
            "experimental_approximate_mode": (experimental_topk > 0).then(|| format!(
                "APPROXIMATE experimental mode: top-{experimental_topk} experts instead of native top-4; NOT exact inference"
            )),
            "prompts": results,
        }))
        .expect("json")
    );
    Ok(())
}

/// SSE streaming variant: emits one `data:` event per token as it is generated.
/// Cancellation is client-disconnect: a failed write aborts generation and frees
/// the model lock. Exact mode single-session semantics, same as POST /generate.
fn generate_stream(
    state: &(std::sync::Mutex<GptOssModel>, tokenizers::Tokenizer, usize),
    body: &str,
    stream: &mut std::net::TcpStream,
) -> Result<()> {
    use std::io::Write;
    let request: serde_json::Value = serde_json::from_str(body)
        .map_err(|error| MoefluxError::InvalidInput(format!("invalid json body: {error}")))?;
    let prompt = request
        .get("prompt")
        .and_then(|value| value.as_str())
        .ok_or_else(|| MoefluxError::InvalidInput("missing prompt".into()))?;
    let max_new_tokens = request
        .get("max_new_tokens")
        .and_then(|value| value.as_u64())
        .unwrap_or(32) as usize;
    let (model_mutex, tokenizer, max_positions) = state;
    let model = model_mutex
        .lock()
        .map_err(|_| MoefluxError::Backend("model mutex poisoned".into()))?;
    let mut tokens = tokenizer
        .encode(prompt, false)
        .map_err(|error| MoefluxError::InvalidInput(format!("encode failed: {error}")))?
        .get_ids()
        .to_vec();
    if model.config.add_bos_token {
        if let Some(bos) = model.config.bos_token_id {
            tokens.insert(0, bos);
        }
    }
    if tokens.is_empty() || tokens.len() + max_new_tokens > *max_positions {
        return Err(MoefluxError::InvalidInput(
            "prompt empty or exceeds max positions".into(),
        ));
    }
    stream
        .write_all(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncache-control: no-cache\r\nconnection: close\r\n\r\n")
        .map_err(|error| MoefluxError::Backend(format!("sse header write failed: {error}")))?;
    let mut session = model.new_session(*max_positions);
    let mut logits = model.forward_prefill(&mut session, &tokens)?;
    for _ in 0..max_new_tokens {
        let next = argmax(&logits)?;
        if Some(next) == model.config.eos_token_id {
            break;
        }
        let piece = tokenizer
            .decode(&[next], true)
            .map_err(|error| MoefluxError::InvalidInput(format!("decode failed: {error}")))?;
        let event = format!(
            "data: {}\n\n",
            serde_json::json!({"token": next, "text": piece})
        );
        // A client disconnect surfaces as a write error and cancels generation here.
        if stream.write_all(event.as_bytes()).is_err() {
            return Ok(());
        }
        stream.flush().ok();
        logits = model.forward_next(&mut session, next)?;
    }
    stream
        .write_all(b"data: {\"done\":true}\n\n")
        .map_err(|error| MoefluxError::Backend(format!("sse final write failed: {error}")))?;
    Ok(())
}

fn qwen_smoke(
    model_path: &std::path::Path,
    tokenizer_path: &std::path::Path,
    prompt: &str,
    max_new_tokens: usize,
    expert_cache_mib: usize,
) -> Result<()> {
    use moeflux_model::qwen3moe::Qwen3MoeModel;
    let start = std::time::Instant::now();
    let model = Qwen3MoeModel::open(model_path.to_path_buf(), expert_cache_mib * 1024 * 1024)?;
    let tokenizer = tokenizers::Tokenizer::from_file(tokenizer_path)
        .map_err(|error| MoefluxError::InvalidInput(format!("tokenizer load failed: {error}")))?;
    let tokens = tokenizer
        .encode(prompt, false)
        .map_err(|error| MoefluxError::InvalidInput(format!("encode failed: {error}")))?
        .get_ids()
        .to_vec();
    let mut session = model.new_session();
    let mut logits = Vec::new();
    for (position, token) in tokens.iter().enumerate() {
        logits = model.forward(&mut session, *token, position)?;
    }
    let prefill_seconds = start.elapsed().as_secs_f64();
    let mut generated = Vec::new();
    let decode_start = std::time::Instant::now();
    for step in 0..max_new_tokens {
        let next = argmax(&logits)?;
        if Some(next) == model.config.eos_token_id {
            break;
        }
        generated.push(next);
        let position = tokens.len() + step;
        logits = model.forward(&mut session, next, position)?;
    }
    let decode_seconds = decode_start.elapsed().as_secs_f64();
    let text = tokenizer
        .decode(&generated, true)
        .map_err(|error| MoefluxError::InvalidInput(format!("decode failed: {error}")))?;
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "schema_version": 1,
            "result_type": "qwen3moe_smoke",
            "implementation": "moeflux",
            "prompt_tokens": tokens.len(),
            "generated_tokens": generated,
            "generated_text": text,
            "prefill_seconds": prefill_seconds,
            "decode_seconds": decode_seconds,
            "decode_tokens_per_second": if decode_seconds > 0.0 { generated.len() as f64 / decode_seconds } else { 0.0 },
        }))
        .map_err(|error| MoefluxError::Backend(format!("json encode failed: {error}")))?
    );
    Ok(())
}
