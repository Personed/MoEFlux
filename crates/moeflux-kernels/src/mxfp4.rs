use crate::dot_f32_scalar;
use moeflux_core::{MoefluxError, Result};

pub const MXFP4_BLOCK_VALUES: usize = 32;
pub const MXFP4_BLOCK_BYTES: usize = 17;

/// Doubled E2M1 values indexed by packed nibble, identical to ggml `kvalues_fp4`.
pub const KVALUES_MXFP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Convert an unsigned E8M0 scale to the half-scaled float used by ggml MXFP4.
pub fn e8m0_to_f32_half(x: u8) -> f32 {
    let bits = if x < 2 {
        0x0020_0000_u32 << x
    } else {
        u32::from(x - 1) << 23
    };
    f32::from_bits(bits)
}

/// Dequantize packed MXFP4 rows into `out` using the ggml block layout.
///
/// Each 17-byte block is one E8M0 scale byte followed by 16 packed nibble bytes.
/// Low nibbles map to output positions `0..16`; high nibbles map to `16..32`.
pub fn dequantize_row_mxfp4(packed: &[u8], out: &mut [f32]) -> Result<()> {
    if out.len() % MXFP4_BLOCK_VALUES != 0 {
        return Err(MoefluxError::InvalidInput(format!(
            "MXFP4 output length {} is not a multiple of {MXFP4_BLOCK_VALUES}",
            out.len()
        )));
    }
    let expected = (out.len() / MXFP4_BLOCK_VALUES) * MXFP4_BLOCK_BYTES;
    if packed.len() != expected {
        return Err(MoefluxError::InvalidInput(format!(
            "MXFP4 packed length {} does not match expected {expected}",
            packed.len()
        )));
    }
    for (block_index, block) in packed.chunks_exact(MXFP4_BLOCK_BYTES).enumerate() {
        let scale = e8m0_to_f32_half(block[0]);
        let base = block_index * MXFP4_BLOCK_VALUES;
        for (j, byte) in block[1..].iter().enumerate() {
            let v0 = KVALUES_MXFP4[(byte & 0x0f) as usize] as f32 * scale;
            let v1 = KVALUES_MXFP4[(byte >> 4) as usize] as f32 * scale;
            out[base + j] = v0;
            out[base + j + MXFP4_BLOCK_VALUES / 2] = v1;
        }
    }
    Ok(())
}

/// Reference quantizer matching llama.cpp `quantize_row_mxfp4_ref` for finite input.
pub fn quantize_row_mxfp4_ref(input: &[f32], packed: &mut [u8]) -> Result<()> {
    if input.len() % MXFP4_BLOCK_VALUES != 0 {
        return Err(MoefluxError::InvalidInput(format!(
            "MXFP4 input length {} is not a multiple of {MXFP4_BLOCK_VALUES}",
            input.len()
        )));
    }
    let expected = (input.len() / MXFP4_BLOCK_VALUES) * MXFP4_BLOCK_BYTES;
    if packed.len() != expected {
        return Err(MoefluxError::InvalidInput(format!(
            "MXFP4 packed output length {} does not match expected {expected}",
            packed.len()
        )));
    }
    for (block_index, source) in input.chunks_exact(MXFP4_BLOCK_VALUES).enumerate() {
        let amax = source
            .iter()
            .fold(0.0_f32, |amax, value| amax.max(value.abs()));
        let e = if amax > 0.0 {
            (amax.log2().floor() as i32 - 2 + 127).clamp(0, 255) as u8
        } else {
            0
        };
        let scale = e8m0_to_f32_half(e);
        let out =
            &mut packed[block_index * MXFP4_BLOCK_BYTES..(block_index + 1) * MXFP4_BLOCK_BYTES];
        out[0] = e;
        for j in 0..MXFP4_BLOCK_VALUES / 2 {
            let x0 = best_index_mxfp4(source[j], scale);
            let x1 = best_index_mxfp4(source[j + MXFP4_BLOCK_VALUES / 2], scale);
            out[1 + j] = x0 | (x1 << 4);
        }
    }
    Ok(())
}

fn best_index_mxfp4(x: f32, scale: f32) -> u8 {
    let mut best_index = 0_u8;
    let mut best_err = (KVALUES_MXFP4[0] as f32 * scale - x).abs();
    for (index, value) in KVALUES_MXFP4.iter().enumerate().skip(1) {
        let err = (*value as f32 * scale - x).abs();
        if err < best_err {
            best_index = index as u8;
            best_err = err;
        }
    }
    best_index
}

pub fn dot_mxfp4_f32_scalar(packed: &[u8], rhs: &[f32]) -> Result<f32> {
    validate_mxfp4_dot(packed, rhs)?;
    let mut acc = 0.0_f32;
    for (block_index, block) in packed.chunks_exact(MXFP4_BLOCK_BYTES).enumerate() {
        let scale = e8m0_to_f32_half(block[0]);
        let base = block_index * MXFP4_BLOCK_VALUES;
        for (j, byte) in block[1..].iter().enumerate() {
            acc += KVALUES_MXFP4[(byte & 0x0f) as usize] as f32 * scale * rhs[base + j];
            acc += KVALUES_MXFP4[(byte >> 4) as usize] as f32
                * scale
                * rhs[base + j + MXFP4_BLOCK_VALUES / 2];
        }
    }
    Ok(acc)
}

pub fn dot_mxfp4_f32(packed: &[u8], rhs: &[f32]) -> Result<f32> {
    validate_mxfp4_dot(packed, rhs)?;
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: CPU features were detected at runtime. Lengths were checked above;
            // every read remains inside `packed` and `rhs`.
            return Ok(unsafe { dot_mxfp4_f32_avx2(packed, rhs) });
        }
    }
    dot_mxfp4_f32_scalar(packed, rhs)
}

fn validate_mxfp4_dot(packed: &[u8], rhs: &[f32]) -> Result<()> {
    if packed.len() % MXFP4_BLOCK_BYTES != 0 {
        return Err(MoefluxError::InvalidInput(format!(
            "MXFP4 packed length {} is not a multiple of {MXFP4_BLOCK_BYTES}",
            packed.len()
        )));
    }
    let values = packed.len() / MXFP4_BLOCK_BYTES * MXFP4_BLOCK_VALUES;
    if values != rhs.len() {
        return Err(MoefluxError::InvalidInput(format!(
            "MXFP4 value count {values} does not match rhs length {}",
            rhs.len()
        )));
    }
    Ok(())
}

pub fn dot_f32(lhs: &[f32], rhs: &[f32]) -> Result<f32> {
    if lhs.len() != rhs.len() {
        return Err(MoefluxError::InvalidInput(format!(
            "dot input lengths differ: {} vs {}",
            lhs.len(),
            rhs.len()
        )));
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was detected at runtime and loads are bounded by the lane loop.
            return Ok(unsafe { dot_f32_avx2(lhs, rhs) });
        }
    }
    Ok(dot_f32_scalar(lhs, rhs))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_f32_avx2(lhs: &[f32], rhs: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let lanes = lhs.len() / 8 * 8;
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i < lanes {
        let a = _mm256_loadu_ps(lhs.as_ptr().add(i));
        let b = _mm256_loadu_ps(rhs.as_ptr().add(i));
        acc = _mm256_add_ps(acc, _mm256_mul_ps(a, b));
        i += 8;
    }
    let mut lane_values = [0.0_f32; 8];
    _mm256_storeu_ps(lane_values.as_mut_ptr(), acc);
    lane_values.iter().sum::<f32>() + dot_f32_scalar(&lhs[lanes..], &rhs[lanes..])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_mxfp4_f32_avx2(packed: &[u8], rhs: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let lut = _mm_loadu_si128(KVALUES_MXFP4.as_ptr().cast::<__m128i>());
    let nibble_mask = _mm_set1_epi8(0x0f);
    let mut acc_lo0 = _mm256_setzero_ps();
    let mut acc_lo1 = _mm256_setzero_ps();
    let mut acc_hi0 = _mm256_setzero_ps();
    let mut acc_hi1 = _mm256_setzero_ps();

    for (block_index, block) in packed.chunks_exact(MXFP4_BLOCK_BYTES).enumerate() {
        let scale = _mm256_set1_ps(e8m0_to_f32_half(block[0]));
        let qs = _mm_loadu_si128(block.as_ptr().add(1).cast::<__m128i>());
        let low_nibbles = _mm_and_si128(qs, nibble_mask);
        let high_shifted = _mm_srli_epi16::<4>(qs);
        let high_nibbles = _mm_and_si128(high_shifted, nibble_mask);
        let low_values = _mm_shuffle_epi8(lut, low_nibbles);
        let high_values = _mm_shuffle_epi8(lut, high_nibbles);
        let base = block_index * MXFP4_BLOCK_VALUES;

        let lo0_i32 = _mm256_cvtepi8_epi32(low_values);
        let lo1_i32 = _mm256_cvtepi8_epi32(_mm_srli_si128::<8>(low_values));
        let hi0_i32 = _mm256_cvtepi8_epi32(high_values);
        let hi1_i32 = _mm256_cvtepi8_epi32(_mm_srli_si128::<8>(high_values));

        let lo0 = _mm256_mul_ps(_mm256_cvtepi32_ps(lo0_i32), scale);
        let lo1 = _mm256_mul_ps(_mm256_cvtepi32_ps(lo1_i32), scale);
        let hi0 = _mm256_mul_ps(_mm256_cvtepi32_ps(hi0_i32), scale);
        let hi1 = _mm256_mul_ps(_mm256_cvtepi32_ps(hi1_i32), scale);

        acc_lo0 = _mm256_fmadd_ps(lo0, _mm256_loadu_ps(rhs.as_ptr().add(base)), acc_lo0);
        acc_lo1 = _mm256_fmadd_ps(lo1, _mm256_loadu_ps(rhs.as_ptr().add(base + 8)), acc_lo1);
        acc_hi0 = _mm256_fmadd_ps(hi0, _mm256_loadu_ps(rhs.as_ptr().add(base + 16)), acc_hi0);
        acc_hi1 = _mm256_fmadd_ps(hi1, _mm256_loadu_ps(rhs.as_ptr().add(base + 24)), acc_hi1);
    }

    let acc = _mm256_add_ps(
        _mm256_add_ps(acc_lo0, acc_lo1),
        _mm256_add_ps(acc_hi0, acc_hi1),
    );
    let mut lane_values = [0.0_f32; 8];
    _mm256_storeu_ps(lane_values.as_mut_ptr(), acc);
    lane_values.iter().sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e8m0_half_matches_reference_values() {
        assert_eq!(e8m0_to_f32_half(127), 0.5);
        assert_eq!(e8m0_to_f32_half(128), 1.0);
        assert_eq!(e8m0_to_f32_half(129), 2.0);
        assert_eq!(e8m0_to_f32_half(0), f32::from_bits(0x0020_0000));
        assert_eq!(e8m0_to_f32_half(1), f32::from_bits(0x0040_0000));
    }

    #[test]
    fn dequantizes_low_and_high_nibbles_in_ggml_order() {
        let mut packed = vec![0_u8; MXFP4_BLOCK_BYTES];
        packed[0] = 127;
        packed[1] = 0x91; // low=+1/2, high=-1/2 at positions 0 and 16
        let mut out = vec![0.0; MXFP4_BLOCK_VALUES];
        dequantize_row_mxfp4(&packed, &mut out).unwrap();
        assert_eq!(out[0], 0.5);
        assert_eq!(out[16], -0.5);
        assert!(out[1..16].iter().all(|value| *value == 0.0));
        assert!(out[17..].iter().all(|value| *value == 0.0));
    }

    #[test]
    fn quantize_dequantize_roundtrip_is_bounded() {
        let input = (0..64)
            .map(|i| (i as f32 - 31.5) / 19.0)
            .collect::<Vec<_>>();
        let mut packed = vec![0_u8; input.len() / MXFP4_BLOCK_VALUES * MXFP4_BLOCK_BYTES];
        quantize_row_mxfp4_ref(&input, &mut packed).unwrap();
        let mut out = vec![0.0; input.len()];
        dequantize_row_mxfp4(&packed, &mut out).unwrap();
        let max_err = input
            .iter()
            .zip(out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err <= 0.25, "max_err={max_err}");
    }

    #[test]
    fn avx2_and_scalar_f32_agree() {
        let a = (0..257).map(|i| i as f32 * 0.125 - 9.0).collect::<Vec<_>>();
        let b = (0..257)
            .map(|i| 3.0 - i as f32 * 0.03125)
            .collect::<Vec<_>>();
        let scalar = dot_f32_scalar(&a, &b);
        let dispatch = dot_f32(&a, &b).unwrap();
        let scale = scalar.abs().max(1.0);
        assert!(
            (dispatch - scalar).abs() / scale < 1e-5,
            "scalar={scalar} dispatch={dispatch}"
        );
    }

    #[test]
    fn mxfp4_dispatch_matches_dequantized_oracle() {
        let input = (0..256)
            .map(|i| ((i * 17 % 61) as f32 - 30.0) / 11.0)
            .collect::<Vec<_>>();
        let mut packed = vec![0_u8; input.len() / MXFP4_BLOCK_VALUES * MXFP4_BLOCK_BYTES];
        quantize_row_mxfp4_ref(&input, &mut packed).unwrap();
        let mut weights = vec![0.0; input.len()];
        dequantize_row_mxfp4(&packed, &mut weights).unwrap();
        let rhs = (0..256).map(|i| (i % 13) as f32 - 5.0).collect::<Vec<_>>();
        let oracle = dot_f32_scalar(&weights, &rhs);
        let scalar = dot_mxfp4_f32_scalar(&packed, &rhs).unwrap();
        let dispatch = dot_mxfp4_f32(&packed, &rhs).unwrap();
        let scale = oracle.abs().max(1.0);
        assert!(
            (scalar - oracle).abs() / scale < 1e-5,
            "oracle={oracle} scalar={scalar}"
        );
        assert!(
            (dispatch - oracle).abs() / scale < 1e-5,
            "oracle={oracle} dispatch={dispatch}"
        );
    }

    #[test]
    fn rejects_malformed_lengths() {
        assert!(dequantize_row_mxfp4(&[0; 16], &mut [0.0; 32]).is_err());
        assert!(dot_mxfp4_f32(&[0; 17], &[0.0; 31]).is_err());
        assert!(dot_f32(&[0.0], &[0.0, 1.0]).is_err());
    }
}
