use serde::{Deserialize, Serialize};
use std::io;
use thiserror::Error;

pub type Result<T> = std::result::Result<T, MoefluxError>;

#[derive(Debug, Error)]
pub enum MoefluxError {
    #[error("invalid format: {0}")]
    InvalidFormat(String),
    #[error("unsupported feature: {0}")]
    Unsupported(String),
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("budget exceeded: {0}")]
    BudgetExceeded(String),
    #[error("checksum mismatch for {object}: expected {expected}, got {actual}")]
    ChecksumMismatch {
        object: String,
        expected: String,
        actual: String,
    },
    #[error("backend error: {0}")]
    Backend(String),
    #[error(transparent)]
    Io(#[from] io::Error),
}

#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum QuantType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_K,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq4Nl,
    Iq3S,
    Iq2S,
    Iq4Xs,
    I8,
    I16,
    I32,
    I64,
    F64,
    Iq1M,
    Bf16,
    Tq1_0,
    Tq2_0,
    Mxfp4,
    Nvfp4,
    Q1_0,
    Q2_0,
    F8E4m3,
}

impl QuantType {
    pub fn from_u32(value: u32) -> Result<Self> {
        Ok(match value {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2_K,
            11 => Self::Q3_K,
            12 => Self::Q4_K,
            13 => Self::Q5_K,
            14 => Self::Q6_K,
            15 => Self::Q8_K,
            16 => Self::Iq2Xxs,
            17 => Self::Iq2Xs,
            18 => Self::Iq3Xxs,
            19 => Self::Iq1S,
            20 => Self::Iq4Nl,
            21 => Self::Iq3S,
            22 => Self::Iq2S,
            23 => Self::Iq4Xs,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            29 => Self::Iq1M,
            30 => Self::Bf16,
            34 => Self::Tq1_0,
            35 => Self::Tq2_0,
            39 => Self::Mxfp4,
            40 => Self::Nvfp4,
            41 => Self::Q1_0,
            42 => Self::Q2_0,
            43 => Self::F8E4m3,
            other => {
                return Err(MoefluxError::Unsupported(format!(
                    "GGUF tensor type {other}"
                )))
            }
        })
    }

    pub fn code(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q8_1 => 9,
            Self::Q2_K => 10,
            Self::Q3_K => 11,
            Self::Q4_K => 12,
            Self::Q5_K => 13,
            Self::Q6_K => 14,
            Self::Q8_K => 15,
            Self::Iq2Xxs => 16,
            Self::Iq2Xs => 17,
            Self::Iq3Xxs => 18,
            Self::Iq1S => 19,
            Self::Iq4Nl => 20,
            Self::Iq3S => 21,
            Self::Iq2S => 22,
            Self::Iq4Xs => 23,
            Self::I8 => 24,
            Self::I16 => 25,
            Self::I32 => 26,
            Self::I64 => 27,
            Self::F64 => 28,
            Self::Iq1M => 29,
            Self::Bf16 => 30,
            Self::Tq1_0 => 34,
            Self::Tq2_0 => 35,
            Self::Mxfp4 => 39,
            Self::Nvfp4 => 40,
            Self::Q1_0 => 41,
            Self::Q2_0 => 42,
            Self::F8E4m3 => 43,
        }
    }

    /// Returns `(block_elements, block_bytes)` as defined by ggml/GGUF.
    pub fn block_layout(self) -> (u64, u64) {
        const K: u64 = 256;
        match self {
            Self::F32 => (1, 4),
            Self::F16 => (1, 2),
            Self::Q4_0 => (32, 2 + 16),
            Self::Q4_1 => (32, 2 + 2 + 16),
            Self::Q5_0 => (32, 2 + 4 + 16),
            Self::Q5_1 => (32, 2 + 2 + 4 + 16),
            Self::Q8_0 => (32, 2 + 32),
            Self::Q8_1 => (32, 2 + 2 + 32),
            Self::Q2_K => (K, 2 + 2 + K / 16 + K / 4),
            Self::Q3_K => (K, 2 + K / 4 + K / 8 + 12),
            Self::Q4_K => (K, 2 + 2 + K / 2 + 12),
            Self::Q5_K => (K, 2 + 2 + K / 2 + K / 8 + 12),
            Self::Q6_K => (K, 2 + K / 2 + K / 4 + K / 16),
            Self::Q8_K => (K, 4 + K + K / 8),
            Self::Iq2Xxs => (K, 2 + K / 4),
            Self::Iq2Xs => (K, 2 + K / 4 + K / 32),
            Self::Iq3Xxs => (K, 2 + K / 4 + K / 8),
            Self::Iq1S => (K, 2 + K / 8 + K / 16),
            Self::Iq4Nl => (32, 2 + 16),
            Self::Iq3S => (K, 2 + K / 4 + K / 8 + K / 32 + 4),
            Self::Iq2S => (K, 2 + K / 4 + K / 16),
            Self::Iq4Xs => (K, 2 + 2 + K / 2 + K / 64),
            Self::I8 => (1, 1),
            Self::I16 => (1, 2),
            Self::I32 => (1, 4),
            Self::I64 => (1, 8),
            Self::F64 => (1, 8),
            Self::Iq1M => (K, K / 8 + K / 16 + K / 32),
            Self::Bf16 => (1, 2),
            Self::Tq1_0 => (K, 2 + 4 * 13),
            Self::Tq2_0 => (K, 2 + 64),
            Self::Mxfp4 => (32, 1 + 16),
            Self::Nvfp4 => (64, 4 + 32),
            Self::Q1_0 => (128, 2 + 16),
            Self::Q2_0 => (64, 2 + 16),
            Self::F8E4m3 => (1, 1),
        }
    }

    pub fn byte_len(self, elements: u64) -> Result<u64> {
        let (block_elements, block_bytes) = self.block_layout();
        if elements % block_elements != 0 {
            return Err(MoefluxError::InvalidFormat(format!(
                "{self:?} tensor has {elements} elements, not a multiple of block size {block_elements}"
            )));
        }
        elements
            .checked_div(block_elements)
            .and_then(|blocks| blocks.checked_mul(block_bytes))
            .ok_or_else(|| MoefluxError::InvalidFormat("tensor byte size overflow".into()))
    }
}

impl std::fmt::Display for QuantType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self)
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct ExpertKey {
    pub model_fingerprint: String,
    pub layer: u32,
    pub expert: u32,
    pub quant: String,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ExpertSpan {
    pub file_index: usize,
    pub offset: u64,
    pub len: u64,
    pub layout: String,
    pub sha256: Option<String>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Budget {
    pub host_bytes: u64,
    pub device_bytes: u64,
    pub context_tokens: u32,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            host_bytes: 12 * 1024 * 1024 * 1024,
            device_bytes: 6656 * 1024 * 1024,
            context_tokens: 4096,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RouteDecision {
    pub layer: u32,
    pub expert_ids: Vec<u32>,
    pub expert_weights: Vec<f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RouteTraceEvent {
    pub run_id: String,
    pub session_id: String,
    pub token_index: u32,
    pub phase: String,
    pub layer: u32,
    pub expert_ids: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub expert_weights: Vec<f32>,
    pub bytes_by_expert: Vec<u64>,
    pub demand_ts_ns: u64,
    pub ready_ts_ns: Option<u64>,
    pub source_tier: String,
    pub useful_prefetch_bytes: u64,
    pub wasted_prefetch_bytes: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mxfp4_layout_matches_ggml() {
        assert_eq!(QuantType::Mxfp4.block_layout(), (32, 17));
        assert_eq!(QuantType::Mxfp4.byte_len(64).unwrap(), 34);
        assert!(QuantType::Mxfp4.byte_len(63).is_err());
    }

    #[test]
    fn default_budget_matches_initial_profile() {
        let budget = Budget::default();
        assert_eq!(budget.host_bytes, 12 * 1024 * 1024 * 1024);
        assert_eq!(budget.device_bytes, 6656 * 1024 * 1024);
        assert_eq!(budget.context_tokens, 4096);
    }
}
