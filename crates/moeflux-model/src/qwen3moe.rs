//! Qwen3MoE (qwen3moe architecture) inference — correctness slice for the P8.5 adapter.
//!
//! Semantics ported from pinned llama.cpp `src/models/qwen3moe.cpp` (d264076):
//! RMS norm -> QKV (no bias) -> per-head RMS q/k norm -> NeoX RoPE (theta 1e7, no scaling)
//! -> full attention (no sinks, no sliding window) scale 1/sqrt(head_dim) -> residual;
//! FFN RMS norm -> softmax router over all experts -> top-8 selection with renormalized
//! weights -> expert MLP silu(gate)*up -> down -> residual; final RMS norm -> output head.
//!
//! Quantization: expert tensors are Q4_K (gate/up) and Q6_K (down); dense tensors are
//! Q4_K or F32. Experts stream through a byte-bounded LRU cache like the GPT-OSS path.
//! This is a correctness-first implementation: decode is synchronous, no prefetch yet.

use std::fs::File;
use std::path::PathBuf;
use std::sync::Arc;

use moeflux_cache::BoundedExpertCache;
use moeflux_core::{ExpertKey, MoefluxError, QuantType, Result};
use moeflux_format::gguf::GgufFile;

use moeflux_kernels::q4k::{dequantize_row_q4k, q4k_matvec_par};
use moeflux_kernels::q6k::q6k_matvec_par;

#[cfg(unix)]
fn read_exact_at_pos(file: &File, bytes: &mut [u8], offset: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, bytes, offset)
}

#[cfg(windows)]
fn read_exact_at_pos(file: &File, bytes: &mut [u8], offset: u64) -> std::io::Result<()> {
    // Windows lacks partial positional reads; emulate with a mutex-free seek+read clone.
    // Correctness-first path: duplicate the handle and seek-read into place.
    use std::os::windows::io::AsHandle;
    let mut cloned = file.try_clone()?;
    use std::io::{Read, Seek, SeekFrom};
    cloned.seek(SeekFrom::Start(offset))?;
    cloned.read_exact(bytes)
}

#[cfg(not(any(unix, windows)))]
fn read_exact_at_pos(file: &File, bytes: &mut [u8], offset: u64) -> std::io::Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    let mut cloned = file.try_clone()?;
    cloned.seek(SeekFrom::Start(offset))?;
    cloned.read_exact(bytes)
}

#[derive(Clone, Debug)]
pub struct Qwen3MoeConfig {
    pub block_count: usize,
    pub embedding_length: usize,
    pub head_count: usize,
    pub head_count_kv: usize,
    pub head_dim: usize,
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub expert_ffn_length: usize,
    pub rope_freq_base: f32,
    pub rms_eps: f64,
    pub eos_token_id: Option<u32>,
    pub vocab_size: usize,
}

impl Qwen3MoeConfig {
    pub fn from_gguf(file: &GgufFile) -> Result<Self> {
        let meta = file.metadata();
        let u64_key = |key: &str| -> Result<u64> {
            meta.get(key)
                .and_then(|value| value.as_u64())
                .ok_or_else(|| MoefluxError::InvalidFormat(format!("missing metadata {key}")))
        };
        let f32_key = |key: &str, default: f32| -> f32 {
            meta.get(key)
                .and_then(|value| value.as_f32())
                .unwrap_or(default)
        };
        let head_count = u64_key("qwen3moe.attention.head_count")? as usize;
        let head_dim = meta
            .get("qwen3moe.attention.key_length")
            .and_then(|value| value.as_u64())
            .unwrap_or(128) as usize;
        Ok(Self {
            block_count: u64_key("qwen3moe.block_count")? as usize,
            embedding_length: u64_key("qwen3moe.embedding_length")? as usize,
            head_count,
            head_count_kv: u64_key("qwen3moe.attention.head_count_kv")? as usize,
            head_dim,
            expert_count: u64_key("qwen3moe.expert_count")? as usize,
            expert_used_count: u64_key("qwen3moe.expert_used_count")? as usize,
            expert_ffn_length: u64_key("qwen3moe.expert_feed_forward_length")? as usize,
            rope_freq_base: f32_key("qwen3moe.rope.freq_base", 10_000_000.0),
            rms_eps: meta
                .get("qwen3moe.attention.layer_norm_rms_epsilon")
                .and_then(|value| value.as_f32())
                .unwrap_or(1e-6) as f64,
            eos_token_id: meta
                .get("tokenizer.ggml.eos_token_id")
                .and_then(|value| value.as_u64())
                .map(|v| v as u32),
            vocab_size: 0, // filled from tensor dimensions at open
        })
    }
}

fn rms_norm(input: &[f32], weight: &[f32], eps: f64) -> Vec<f32> {
    let mean_sq = input.iter().map(|x| x * x).sum::<f32>() as f64 / input.len() as f64;
    let scale = (mean_sq + eps).sqrt().recip() as f32;
    input
        .iter()
        .zip(weight)
        .map(|(x, w)| x * scale * w)
        .collect()
}

fn rope_rotate_half(values: &mut [f32], head_dim: usize, position: usize, freq_base: f32) {
    // NeoX rotate-half pairing: (i, i + head_dim/2), matching ggml rope for qwen3moe.
    let half = head_dim / 2;
    for i in 0..half {
        let exponent = -2.0 * i as f32 / head_dim as f32;
        let theta = position as f32 * freq_base.powf(exponent);
        let (sin, cos) = theta.sin_cos();
        let a = values[i];
        let b = values[i + half];
        values[i] = a * cos - b * sin;
        values[i + half] = a * sin + b * cos;
    }
}

struct DenseMat {
    bytes: Vec<u8>,
    rows: usize,
    cols: usize,
    kind: DenseKind,
}

enum DenseKind {
    Q4K,
    Q6K,
    F32,
}

impl DenseMat {
    fn matvec(&self, input: &[f32]) -> Vec<f32> {
        let mut out = vec![0f32; self.rows];
        match self.kind {
            DenseKind::Q4K => q4k_matvec_par(&self.bytes, self.rows, self.cols, input, &mut out),
            DenseKind::Q6K => q6k_matvec_par(&self.bytes, self.rows, self.cols, input, &mut out),
            DenseKind::F32 => {
                for (row, out_slot) in out.iter_mut().enumerate() {
                    let rb = &self.bytes[row * self.cols * 4..(row + 1) * self.cols * 4];
                    let mut acc = 0f32;
                    for (col, x) in input.iter().enumerate() {
                        let w = f32::from_le_bytes([
                            rb[col * 4],
                            rb[col * 4 + 1],
                            rb[col * 4 + 2],
                            rb[col * 4 + 3],
                        ]);
                        acc += w * x;
                    }
                    *out_slot = acc;
                }
            }
        }
        out
    }
}

pub struct Qwen3MoeModel {
    pub config: Qwen3MoeConfig,
    file: Arc<File>,
    embedding: DenseMat,
    output: DenseMat,
    output_norm: Vec<f32>,
    layers: Vec<Qwen3MoeLayer>,
    cache: BoundedExpertCache,
    expert_spans: Vec<[ExpertSpan; 3]>,
}

struct Qwen3MoeLayer {
    attn_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    wq: DenseMat,
    wk: DenseMat,
    wv: DenseMat,
    wo: DenseMat,
    router: DenseMat,
}

#[derive(Clone, Copy)]
struct ExpertSpan {
    offset: u64,
    bytes: u64,
    rows: usize,
    cols: usize,
    kind: u8, // 0=q4k, 1=q6k
}

pub struct Qwen3MoeSession {
    keys: Vec<Vec<Vec<f32>>>, // [layer][position][kv_head_dim*kv_heads]
    values: Vec<Vec<Vec<f32>>>,
}

impl Qwen3MoeModel {
    pub fn open(path: PathBuf, cache_bytes: usize) -> Result<Self> {
        let gguf = GgufFile::open(&path)?;
        if gguf.architecture() != Some("qwen3moe") {
            return Err(MoefluxError::InvalidFormat(format!(
                "expected qwen3moe architecture, found {:?}",
                gguf.architecture()
            )));
        }
        let mut config = Qwen3MoeConfig::from_gguf(&gguf)?;
        let file = Arc::new(File::open(&path).map_err(MoefluxError::Io)?);
        let mmap_len = 0; // all reads are positional; the mmap is not used for tensors here

        let read_tensor = |name: &str| -> Result<(Vec<u8>, Vec<u64>, u8)> {
            let tensor = gguf
                .tensor(name)
                .ok_or_else(|| MoefluxError::InvalidFormat(format!("missing tensor {name}")))?;
            let mut bytes = vec![0u8; tensor.byte_len as usize];
            read_exact_at_pos(&file, &mut bytes, tensor.data_offset).map_err(MoefluxError::Io)?;
            let kind = match tensor.quant_type {
                QuantType::Q4_K => 0u8,
                QuantType::Q6_K => 1u8,
                QuantType::F32 => 2u8,
                other => {
                    return Err(MoefluxError::InvalidFormat(format!(
                        "unsupported quant type {other:?} for tensor {name}"
                    )))
                }
            };
            Ok((bytes, tensor.dimensions.clone(), kind))
        };

        let dense = |name: &str| -> Result<DenseMat> {
            let (bytes, dims, kind) = read_tensor(name)?;
            let (cols, rows) = (dims[0] as usize, dims[1] as usize);
            Ok(DenseMat {
                bytes,
                rows,
                cols,
                kind: match kind {
                    0 => DenseKind::Q4K,
                    1 => DenseKind::Q6K,
                    _ => DenseKind::F32,
                },
            })
        };
        let vec_f32 = |name: &str| -> Result<Vec<f32>> {
            let (bytes, _, _) = read_tensor(name)?;
            Ok(bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        };

        let embedding = dense("token_embd.weight")?;
        config.vocab_size = embedding.rows;
        let output = dense("output.weight")?;
        let output_norm = vec_f32("output_norm.weight")?;

        let mut layers = Vec::new();
        let mut expert_spans = Vec::new();
        for layer in 0..config.block_count {
            let p = format!("blk.{layer}");
            layers.push(Qwen3MoeLayer {
                attn_norm: vec_f32(&format!("{p}.attn_norm.weight"))?,
                q_norm: vec_f32(&format!("{p}.attn_q_norm.weight"))?,
                k_norm: vec_f32(&format!("{p}.attn_k_norm.weight"))?,
                ffn_norm: vec_f32(&format!("{p}.ffn_norm.weight"))?,
                wq: dense(&format!("{p}.attn_q.weight"))?,
                wk: dense(&format!("{p}.attn_k.weight"))?,
                wv: dense(&format!("{p}.attn_v.weight"))?,
                wo: dense(&format!("{p}.attn_output.weight"))?,
                router: dense(&format!("{p}.ffn_gate_inp.weight"))?,
            });
            let mut spans = Vec::new();
            for suffix in [
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
            ] {
                let name = format!("{p}.{suffix}");
                let tensor = gguf
                    .tensor(&name)
                    .ok_or_else(|| MoefluxError::InvalidFormat(format!("missing tensor {name}")))?;
                // dims: (cols, rows, experts); per-expert contiguous slice
                let cols = tensor.dimensions[0] as usize;
                let rows = tensor.dimensions[1] as usize;
                let experts = tensor.dimensions[2] as usize;
                debug_assert_eq!(experts, config.expert_count);
                let per_expert = tensor.byte_len / experts as u64;
                let kind = match tensor.quant_type {
                    QuantType::Q4_K => 0u8,
                    QuantType::Q6_K => 1u8,
                    other => {
                        return Err(MoefluxError::InvalidFormat(format!(
                            "unsupported expert quant {other:?} in {name}"
                        )))
                    }
                };
                spans.push((
                    ExpertSpan {
                        offset: tensor.data_offset,
                        bytes: per_expert,
                        rows,
                        cols,
                        kind,
                    },
                    experts,
                ));
            }
            expert_spans.push([spans[0].0, spans[1].0, spans[2].0]);
        }
        let _ = mmap_len;
        Ok(Self {
            config,
            file,
            embedding,
            output,
            output_norm,
            layers,
            cache: BoundedExpertCache::new(cache_bytes),
            expert_spans,
        })
    }

    pub fn new_session(&self) -> Qwen3MoeSession {
        Qwen3MoeSession {
            keys: vec![Vec::new(); self.config.block_count],
            values: vec![Vec::new(); self.config.block_count],
        }
    }

    fn load_expert(&self, layer: u32, component: u8, expert: u32) -> Result<Arc<[u8]>> {
        let key = ExpertKey {
            model_fingerprint: "qwen3moe".to_string(),
            layer,
            expert,
            quant: format!("component-{component}"),
        };
        if let Some(hit) = self.cache.get(&key) {
            return Ok(hit);
        }
        let span = self.expert_spans[layer as usize][component as usize];
        let mut bytes = vec![0u8; span.bytes as usize];
        read_exact_at_pos(
            &self.file,
            &mut bytes,
            span.offset + expert as u64 * span.bytes,
        )
        .map_err(MoefluxError::Io)?;
        let arc: Arc<[u8]> = Arc::from(bytes);
        self.cache.insert(key, arc.clone())?;
        Ok(arc)
    }

    fn embed_token(&self, token: u32) -> Result<Vec<f32>> {
        // embedding rows are Q4_K quantized: dequantize one row
        let row = token as usize;
        if row >= self.embedding.rows {
            return Err(MoefluxError::InvalidInput("token id outside vocab".into()));
        }
        let cols = self.embedding.cols;
        let row_bytes = cols / 256 * 144;
        let start = row * row_bytes;
        let slice = &self.embedding.bytes[start..start + row_bytes];
        let mut out = vec![0f32; cols];
        dequantize_row_q4k(slice, &mut out);
        Ok(out)
    }

    fn attention(
        &self,
        session: &mut Qwen3MoeSession,
        layer: usize,
        input: &[f32],
        position: usize,
    ) -> Result<Vec<f32>> {
        let cfg = &self.config;
        let lw = &self.layers[layer];
        let q = lw.wq.matvec(input);
        let k = lw.wk.matvec(input);
        let v = lw.wv.matvec(input);
        // per-head RMS norm on q/k before rope
        let mut qn = Vec::with_capacity(q.len());
        for head in q.chunks_exact(cfg.head_dim) {
            qn.extend(rms_norm(head, &lw.q_norm, cfg.rms_eps));
        }
        let mut kn = Vec::with_capacity(k.len());
        for head in k.chunks_exact(cfg.head_dim) {
            kn.extend(rms_norm(head, &lw.k_norm, cfg.rms_eps));
        }
        // rope per head
        for head in qn.chunks_exact_mut(cfg.head_dim) {
            rope_rotate_half(head, cfg.head_dim, position, cfg.rope_freq_base);
        }
        for head in kn.chunks_exact_mut(cfg.head_dim) {
            rope_rotate_half(head, cfg.head_dim, position, cfg.rope_freq_base);
        }
        session.keys[layer].push(kn);
        session.values[layer].push(v);
        // attention: GQA — q heads share kv heads in groups
        let scale = 1.0 / (cfg.head_dim as f32).sqrt();
        let group = cfg.head_count / cfg.head_count_kv;
        let mut out = vec![0f32; cfg.head_count * cfg.head_dim];
        let positions = session.keys[layer].len();
        for h in 0..cfg.head_count {
            let kvh = h / group;
            let qhead = &qn[h * cfg.head_dim..(h + 1) * cfg.head_dim];
            let mut scores = vec![0f32; positions];
            for (pos, score) in scores.iter_mut().enumerate() {
                let kvec = &session.keys[layer][pos][kvh * cfg.head_dim..(kvh + 1) * cfg.head_dim];
                let mut dot = 0f32;
                for d in 0..cfg.head_dim {
                    dot += qhead[d] * kvec[d];
                }
                *score = dot * scale;
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0f32;
            for s in scores.iter_mut() {
                *s = (*s - max).exp();
                sum += *s;
            }
            for s in scores.iter_mut() {
                *s /= sum;
            }
            let mut acc = vec![0f32; cfg.head_dim];
            for (pos, weight) in scores.iter().enumerate() {
                let vvec =
                    &session.values[layer][pos][kvh * cfg.head_dim..(kvh + 1) * cfg.head_dim];
                for d in 0..cfg.head_dim {
                    acc[d] += weight * vvec[d];
                }
            }
            out[h * cfg.head_dim..(h + 1) * cfg.head_dim].copy_from_slice(&acc);
        }
        Ok(lw.wo.matvec(&out))
    }

    fn moe(&self, input: &[f32], layer: usize) -> Result<Vec<f32>> {
        let cfg = &self.config;
        let lw = &self.layers[layer];
        let logits = lw.router.matvec(input);
        // softmax over all experts
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<f32> = logits.iter().map(|x| (x - max).exp()).collect();
        let sum: f32 = probs.iter().sum();
        for p in probs.iter_mut() {
            *p /= sum;
        }
        // top-k selection
        let mut ranked: Vec<usize> = (0..cfg.expert_count).collect();
        ranked.sort_by(|&a, &b| {
            probs[b]
                .partial_cmp(&probs[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        let selected = &ranked[..cfg.expert_used_count];
        let weight_sum: f32 = selected.iter().map(|&e| probs[e]).sum();
        let mut out = vec![0f32; cfg.embedding_length];
        for &expert in selected {
            let weight = probs[expert] / weight_sum;
            let gate_bytes = self.load_expert(layer as u32, 0, expert as u32)?;
            let up_bytes = self.load_expert(layer as u32, 1, expert as u32)?;
            let down_bytes = self.load_expert(layer as u32, 2, expert as u32)?;
            let span_g = self.expert_spans[layer][0];
            let span_u = self.expert_spans[layer][1];
            let span_d = self.expert_spans[layer][2];
            let mut gate = vec![0f32; span_g.rows];
            let mut up = vec![0f32; span_u.rows];
            for (bytes, span, out) in [
                (&gate_bytes, span_g, &mut gate),
                (&up_bytes, span_u, &mut up),
            ] {
                if span.kind == 1 {
                    q6k_matvec_par(bytes, span.rows, span.cols, input, out);
                } else {
                    q4k_matvec_par(bytes, span.rows, span.cols, input, out);
                }
            }
            let mut hidden = vec![0f32; span_g.rows];
            for i in 0..hidden.len() {
                let g = gate[i];
                hidden[i] = (g / (1.0 + (-g).exp())) * up[i];
            }
            let mut down = vec![0f32; span_d.rows];
            if span_d.kind == 1 {
                q6k_matvec_par(&down_bytes, span_d.rows, span_d.cols, &hidden, &mut down);
            } else {
                q4k_matvec_par(&down_bytes, span_d.rows, span_d.cols, &hidden, &mut down);
            }
            for (o, d) in out.iter_mut().zip(&down) {
                *o += weight * d;
            }
        }
        Ok(out)
    }

    /// Forward a single token at `position`, returning logits over the vocab.
    pub fn forward(
        &self,
        session: &mut Qwen3MoeSession,
        token: u32,
        position: usize,
    ) -> Result<Vec<f32>> {
        let mut x = self.embed_token(token)?;
        for layer in 0..self.config.block_count {
            let lw = &self.layers[layer];
            let normed = rms_norm(&x, &lw.attn_norm, self.config.rms_eps);
            let attn = self.attention(session, layer, &normed, position)?;
            for (a, b) in x.iter_mut().zip(&attn) {
                *a += b;
            }
            let normed = rms_norm(&x, &lw.ffn_norm, self.config.rms_eps);
            let moe = self.moe(&normed, layer)?;
            for (a, b) in x.iter_mut().zip(&moe) {
                *a += b;
            }
        }
        let normed = rms_norm(&x, &self.output_norm, self.config.rms_eps);
        Ok(self.output.matvec(&normed))
    }
}
