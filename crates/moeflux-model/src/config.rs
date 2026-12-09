use moeflux_core::{MoefluxError, Result};
use moeflux_format::{GgufFile, GgufValue};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GptOssConfig {
    pub block_count: usize,
    pub context_length: usize,
    pub embedding_length: usize,
    pub feed_forward_length: usize,
    pub attention_heads: usize,
    pub attention_kv_heads: usize,
    pub attention_key_length: usize,
    pub attention_value_length: usize,
    pub norm_eps: f32,
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub sliding_window: usize,
    pub rope_frequency_base: f32,
    pub rope_scaling_factor: f32,
    pub rope_original_context_length: usize,
    pub vocab_size: usize,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub padding_token_id: Option<u32>,
    pub add_bos_token: bool,
}

impl GptOssConfig {
    pub fn from_gguf(file: &GgufFile) -> Result<Self> {
        let get = |suffix: &str| -> Result<&GgufValue> {
            file.metadata()
                .get(&format!("gpt-oss.{suffix}"))
                .ok_or_else(|| {
                    MoefluxError::InvalidInput(format!("missing metadata gpt-oss.{suffix}"))
                })
        };
        let usize_key = |suffix: &str| -> Result<usize> {
            get(suffix)?.as_u64().map(|v| v as usize).ok_or_else(|| {
                MoefluxError::InvalidInput(format!("metadata gpt-oss.{suffix} is not an integer"))
            })
        };
        let f32_key = |suffix: &str| -> Result<f32> {
            get(suffix)?.as_f32().ok_or_else(|| {
                MoefluxError::InvalidInput(format!("metadata gpt-oss.{suffix} is not numeric"))
            })
        };
        let vocab_size = file
            .metadata()
            .get("tokenizer.ggml.tokens")
            .and_then(GgufValue::as_array)
            .map(<[GgufValue]>::len)
            .ok_or_else(|| MoefluxError::InvalidInput("missing tokenizer.ggml.tokens".into()))?;
        let arch = file
            .metadata()
            .get("general.architecture")
            .and_then(GgufValue::as_str)
            .ok_or_else(|| MoefluxError::InvalidInput("missing general.architecture".into()))?;
        if arch != "gpt-oss" {
            return Err(MoefluxError::InvalidInput(format!(
                "unsupported architecture {arch}; expected gpt-oss"
            )));
        }
        Ok(Self {
            block_count: usize_key("block_count")?,
            context_length: usize_key("context_length")?,
            embedding_length: usize_key("embedding_length")?,
            feed_forward_length: usize_key("feed_forward_length")?,
            attention_heads: usize_key("attention.head_count")?,
            attention_kv_heads: usize_key("attention.head_count_kv")?,
            attention_key_length: usize_key("attention.key_length")?,
            attention_value_length: usize_key("attention.value_length")?,
            norm_eps: f32_key("attention.layer_norm_rms_epsilon")?,
            expert_count: usize_key("expert_count")?,
            expert_used_count: usize_key("expert_used_count")?,
            sliding_window: usize_key("attention.sliding_window")?,
            rope_frequency_base: f32_key("rope.freq_base")?,
            rope_scaling_factor: f32_key("rope.scaling.factor")?,
            rope_original_context_length: usize_key("rope.scaling.original_context_length")?,
            vocab_size,
            bos_token_id: file
                .metadata()
                .get("tokenizer.ggml.bos_token_id")
                .and_then(GgufValue::as_u64)
                .map(|v| v as u32),
            eos_token_id: file
                .metadata()
                .get("tokenizer.ggml.eos_token_id")
                .and_then(GgufValue::as_u64)
                .map(|v| v as u32),
            padding_token_id: file
                .metadata()
                .get("tokenizer.ggml.padding_token_id")
                .and_then(GgufValue::as_u64)
                .map(|v| v as u32),
            add_bos_token: file
                .metadata()
                .get("tokenizer.ggml.add_bos_token")
                .and_then(GgufValue::as_bool)
                .unwrap_or(false),
        })
    }

    pub fn q_width(&self) -> usize {
        self.attention_heads * self.attention_key_length
    }

    pub fn kv_width(&self) -> usize {
        self.attention_kv_heads * self.attention_key_length
    }

    pub fn head_is_sliding_window(&self, layer: usize) -> bool {
        // llama.cpp uses a 2-layer pattern for GPT-OSS: layer 0 sliding, layer 1 full.
        layer % 2 == 0
    }
}
