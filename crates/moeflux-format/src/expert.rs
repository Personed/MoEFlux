use crate::gguf::{GgufFile, GgufValue, TensorInfo};
use moeflux_core::{MoefluxError, QuantType, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub enum ExpertComponent {
    Gate,
    Up,
    Down,
}

impl ExpertComponent {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Gate => "gate",
            Self::Up => "up",
            Self::Down => "down",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExpertTensorSpan {
    pub tensor_name: String,
    pub file_index: usize,
    pub layer: u32,
    pub component: ExpertComponent,
    pub expert_count: u32,
    pub quant_type: QuantType,
    pub tensor_offset: u64,
    pub bytes_per_expert: u64,
    pub elements_per_expert: u64,
}

impl ExpertTensorSpan {
    pub fn expert_range(&self, expert: u32) -> Result<(u64, u64)> {
        if expert >= self.expert_count {
            return Err(MoefluxError::InvalidInput(format!(
                "expert {expert} outside count {} for {}",
                self.expert_count, self.tensor_name
            )));
        }
        let offset = self
            .tensor_offset
            .checked_add(
                u64::from(expert)
                    .checked_mul(self.bytes_per_expert)
                    .ok_or_else(|| {
                        MoefluxError::InvalidFormat("expert offset multiplication overflow".into())
                    })?,
            )
            .ok_or_else(|| MoefluxError::InvalidFormat("expert offset overflow".into()))?;
        Ok((offset, self.bytes_per_expert))
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ExpertIndex {
    pub spans: Vec<ExpertTensorSpan>,
}

impl ExpertIndex {
    pub fn from_gguf(file: &GgufFile) -> Result<Self> {
        Self::from_gguf_with_file_index(file, 0)
    }

    pub fn from_gguf_with_file_index(file: &GgufFile, file_index: usize) -> Result<Self> {
        let metadata_expert_count = file
            .metadata_value("gpt-oss.expert_count")
            .and_then(GgufValue::as_u64)
            .and_then(|value| u32::try_from(value).ok());
        let mut spans = Vec::new();
        for tensor in file.tensors() {
            let Some((layer, component)) = parse_expert_tensor_name(&tensor.name) else {
                continue;
            };
            spans.push(span_for_tensor(
                tensor,
                layer,
                component,
                file_index,
                metadata_expert_count,
            )?);
        }
        spans.sort_by_key(|span| (span.layer, span.component, span.tensor_name.clone()));
        Ok(Self { spans })
    }

    pub fn lookup(&self, layer: u32, component: ExpertComponent) -> Option<&ExpertTensorSpan> {
        self.spans
            .iter()
            .find(|span| span.layer == layer && span.component == component)
    }

    pub fn expert_count_for_layer(&self, layer: u32) -> Option<u32> {
        self.spans
            .iter()
            .find(|span| span.layer == layer)
            .map(|span| span.expert_count)
    }

    pub fn total_indexed_bytes(&self) -> u64 {
        self.spans
            .iter()
            .map(|span| {
                span.bytes_per_expert
                    .saturating_mul(u64::from(span.expert_count))
            })
            .sum()
    }
}

fn parse_expert_tensor_name(name: &str) -> Option<(u32, ExpertComponent)> {
    let component = if name.contains("ffn_gate_exps.weight") {
        ExpertComponent::Gate
    } else if name.contains("ffn_up_exps.weight") {
        ExpertComponent::Up
    } else if name.contains("ffn_down_exps.weight") {
        ExpertComponent::Down
    } else {
        return None;
    };
    let mut parts = name.split('.');
    if parts.next()? != "blk" {
        return None;
    }
    let layer = parts.next()?.parse().ok()?;
    Some((layer, component))
}

fn span_for_tensor(
    tensor: &TensorInfo,
    layer: u32,
    component: ExpertComponent,
    file_index: usize,
    metadata_expert_count: Option<u32>,
) -> Result<ExpertTensorSpan> {
    if tensor.dimensions.len() != 3 {
        return Err(MoefluxError::InvalidFormat(format!(
            "{} has {} dimensions; GPT-OSS expert weights must have 3",
            tensor.name,
            tensor.dimensions.len()
        )));
    }
    let expert_count_u64 = *tensor.dimensions.last().expect("length checked");
    let expert_count = u32::try_from(expert_count_u64).map_err(|_| {
        MoefluxError::InvalidFormat(format!("{} expert count does not fit u32", tensor.name))
    })?;
    if expert_count == 0 {
        return Err(MoefluxError::InvalidFormat(format!(
            "{} has zero experts",
            tensor.name
        )));
    }
    if let Some(expected) = metadata_expert_count {
        if expected != expert_count {
            return Err(MoefluxError::InvalidFormat(format!(
                "{} has {expert_count} experts but metadata requires {expected}",
                tensor.name
            )));
        }
    }
    let elements_per_expert = tensor
        .dimensions
        .iter()
        .take(2)
        .try_fold(1_u64, |acc, dim| acc.checked_mul(*dim))
        .ok_or_else(|| {
            MoefluxError::InvalidFormat(format!("{} expert element count overflow", tensor.name))
        })?;
    if elements_per_expert.checked_mul(expert_count_u64) != Some(tensor.element_count) {
        return Err(MoefluxError::InvalidFormat(format!(
            "{} dimensions do not match element count",
            tensor.name
        )));
    }
    let bytes_per_expert = tensor.quant_type.byte_len(elements_per_expert)?;
    if bytes_per_expert.checked_mul(expert_count_u64) != Some(tensor.byte_len) {
        return Err(MoefluxError::InvalidFormat(format!(
            "{} expert byte length does not compose tensor length",
            tensor.name
        )));
    }
    Ok(ExpertTensorSpan {
        tensor_name: tensor.name.clone(),
        file_index,
        layer,
        component,
        expert_count,
        quant_type: tensor.quant_type,
        tensor_offset: tensor.data_offset,
        bytes_per_expert,
        elements_per_expert,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_llama_style_expert_names() {
        assert_eq!(
            parse_expert_tensor_name("blk.17.ffn_gate_exps.weight"),
            Some((17, ExpertComponent::Gate))
        );
        assert_eq!(
            parse_expert_tensor_name("blk.3.ffn_down_exps.weight"),
            Some((3, ExpertComponent::Down))
        );
        assert_eq!(parse_expert_tensor_name("blk.3.ffn_gate_inp.weight"), None);
    }

    #[test]
    fn computes_expert_ranges() {
        let span = ExpertTensorSpan {
            tensor_name: "blk.0.ffn_gate_exps.weight".into(),
            file_index: 0,
            layer: 0,
            component: ExpertComponent::Gate,
            expert_count: 32,
            quant_type: QuantType::Mxfp4,
            tensor_offset: 1024,
            bytes_per_expert: 4_406_400,
            elements_per_expert: 8_294_400,
        };
        assert_eq!(span.expert_range(0).unwrap(), (1024, 4_406_400));
        assert_eq!(
            span.expert_range(2).unwrap(),
            (1024 + 2 * 4_406_400, 4_406_400)
        );
        assert!(span.expert_range(32).is_err());
    }
}
