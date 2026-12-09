use crate::dot_f32_scalar;
use moeflux_core::{MoefluxError, Result};

pub const Q8_0_BLOCK_VALUES: usize = 32;
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// Convert IEEE-754 binary16 bits to f32.
pub fn fp16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x03ff);
    let out = if exponent == 0 {
        if mantissa == 0 {
            sign
        } else {
            // Subnormal half: mantissa * 2^-24. Normalize by multiplying the exact integer.
            sign | (mantissa as f32 * f32::exp2(-24.0)).to_bits()
        }
    } else if exponent == 0x1f {
        sign | 0x7f80_0000 | (mantissa << 13)
    } else {
        sign | ((exponent + 112) << 23) | (mantissa << 13)
    };
    f32::from_bits(out)
}

pub fn dequantize_row_q8_0(packed: &[u8], out: &mut [f32]) -> Result<()> {
    validate_q8(packed, out.len())?;
    for (block_index, block) in packed.chunks_exact(Q8_0_BLOCK_BYTES).enumerate() {
        let scale = fp16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let base = block_index * Q8_0_BLOCK_VALUES;
        for (j, value) in block[2..].iter().enumerate() {
            out[base + j] = (*value as i8) as f32 * scale;
        }
    }
    Ok(())
}

pub fn dot_q8_0_f32_scalar(packed: &[u8], rhs: &[f32]) -> Result<f32> {
    validate_q8(packed, rhs.len())?;
    let mut acc = 0.0_f32;
    for (block_index, block) in packed.chunks_exact(Q8_0_BLOCK_BYTES).enumerate() {
        let scale = fp16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let base = block_index * Q8_0_BLOCK_VALUES;
        for (j, value) in block[2..].iter().enumerate() {
            acc += (*value as i8) as f32 * scale * rhs[base + j];
        }
    }
    Ok(acc)
}

pub fn dot_q8_0_f32(packed: &[u8], rhs: &[f32]) -> Result<f32> {
    validate_q8(packed, rhs.len())?;
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: CPU features detected; lengths validated before the call.
            return Ok(unsafe { dot_q8_0_f32_avx2(packed, rhs) });
        }
    }
    dot_q8_0_f32_scalar(packed, rhs)
}

fn validate_q8(packed: &[u8], values: usize) -> Result<()> {
    if packed.len() % Q8_0_BLOCK_BYTES != 0 {
        return Err(MoefluxError::InvalidInput(format!(
            "Q8_0 packed length {} is not a multiple of {Q8_0_BLOCK_BYTES}",
            packed.len()
        )));
    }
    let expected = packed.len() / Q8_0_BLOCK_BYTES * Q8_0_BLOCK_VALUES;
    if expected != values {
        return Err(MoefluxError::InvalidInput(format!(
            "Q8_0 value count {expected} does not match {values}"
        )));
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_0_f32_avx2(packed: &[u8], rhs: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    for (block_index, block) in packed.chunks_exact(Q8_0_BLOCK_BYTES).enumerate() {
        let scale = _mm256_set1_ps(fp16_bits_to_f32(u16::from_le_bytes([block[0], block[1]])));
        let qbytes = _mm_loadu_si128(block.as_ptr().add(2).cast::<__m128i>());
        let q16bytes = _mm_loadu_si128(block.as_ptr().add(18).cast::<__m128i>());
        let base = block_index * Q8_0_BLOCK_VALUES;

        let q0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qbytes)), scale);
        let q1 = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(qbytes))),
            scale,
        );
        let q2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q16bytes)), scale);
        let q3 = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(q16bytes))),
            scale,
        );
        acc0 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(rhs.as_ptr().add(base)), acc0);
        acc1 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(rhs.as_ptr().add(base + 8)), acc1);
        acc2 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(rhs.as_ptr().add(base + 16)), acc2);
        acc3 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(rhs.as_ptr().add(base + 24)), acc3);
    }

    let acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    let mut lanes = [0.0_f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
    lanes.iter().sum()
}

pub fn dense_row_f32(bytes: &[u8], out: &mut [f32]) -> Result<()> {
    if bytes.len() != out.len() * 4 {
        return Err(MoefluxError::InvalidInput(format!(
            "F32 row byte length {} does not match {} elements",
            bytes.len(),
            out.len()
        )));
    }
    for (dst, src) in out.iter_mut().zip(bytes.chunks_exact(4)) {
        *dst = f32::from_le_bytes(src.try_into().expect("length checked"));
    }
    Ok(())
}

pub fn dot_bytes_f32(bytes: &[u8], rhs: &[f32]) -> Result<f32> {
    if bytes.len() != rhs.len() * 4 {
        return Err(MoefluxError::InvalidInput(format!(
            "F32 dot byte length {} does not match {} elements",
            bytes.len(),
            rhs.len()
        )));
    }
    let mut acc = 0.0_f32;
    for (value, rhs) in bytes.chunks_exact(4).zip(rhs.iter()) {
        acc += f32::from_le_bytes(value.try_into().expect("length checked")) * rhs;
    }
    Ok(acc)
}

pub fn dot_bytes_f32_dispatch(bytes: &[u8], rhs: &[f32]) -> Result<f32> {
    if bytes.len() != rhs.len() * 4 {
        return Err(MoefluxError::InvalidInput(format!(
            "F32 dot byte length {} does not match {} elements",
            bytes.len(),
            rhs.len()
        )));
    }
    // Conversion currently dominates this portable path; use the scalar oracle until a validated
    // unaligned typed-load variant is added.
    dot_bytes_f32(bytes, rhs)
}

#[allow(dead_code)]
fn reference_dense_dot(lhs: &[f32], rhs: &[f32]) -> f32 {
    dot_f32_scalar(lhs, rhs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_q8(blocks: &[(u16, [i8; 32])]) -> Vec<u8> {
        let mut out = Vec::new();
        for (scale, values) in blocks {
            out.extend_from_slice(&scale.to_le_bytes());
            out.extend(values.iter().map(|v| *v as u8));
        }
        out
    }

    #[test]
    fn fp16_conversion_handles_normal_subnormal_and_inf() {
        assert_eq!(fp16_bits_to_f32(0x3c00), 1.0);
        assert_eq!(fp16_bits_to_f32(0xbc00), -1.0);
        assert_eq!(fp16_bits_to_f32(0x0001), f32::exp2(-24.0));
        assert!(fp16_bits_to_f32(0x7c00).is_infinite());
    }

    #[test]
    fn q8_dispatch_matches_dequantized_oracle() {
        let mut values = [0_i8; 32];
        for (i, value) in values.iter_mut().enumerate() {
            *value = (i as i8) - 16;
        }
        let packed = pack_q8(&[(0x3c00, values)]);
        let rhs = (0..32).map(|i| i as f32 * 0.25 - 3.0).collect::<Vec<_>>();
        let mut weights = vec![0.0; 32];
        dequantize_row_q8_0(&packed, &mut weights).unwrap();
        let oracle = dot_f32_scalar(&weights, &rhs);
        let scalar = dot_q8_0_f32_scalar(&packed, &rhs).unwrap();
        let dispatch = dot_q8_0_f32(&packed, &rhs).unwrap();
        let scale = oracle.abs().max(1.0);
        assert!((scalar - oracle).abs() / scale < 1e-6);
        assert!(
            (dispatch - oracle).abs() / scale < 1e-5,
            "oracle={oracle} dispatch={dispatch}"
        );
    }
}
