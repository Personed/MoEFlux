//! Q4_K quantization kernels, bit-compatible with ggml `block_q4_K`.
//!
//! Layout per super-block (256 values, 144 bytes):
//! `d` f16 (2B), `dmin` f16 (2B), scales[12] packed 6-bit scale/min pairs, qs[128].
//! Values dequantize as `d * sc * q - dmin * m` per 32-value sub-block.
//! Reference: ggml-quants.c `dequantize_row_q4_K` (llama.cpp d264076).

pub const QK_K: usize = 256;
pub const Q4K_BLOCK_BYTES: usize = 144;

fn fp16_to_f32(bits: u16) -> f32 {
    f32::from_bits(half_to_fp32_bits(bits))
}

fn half_to_fp32_bits(h: u16) -> u32 {
    let sign = (h as u32 & 0x8000) << 16;
    let exp = (h >> 10) & 0x1f;
    let frac = h as u32 & 0x3ff;
    if exp == 0 {
        if frac == 0 {
            return sign;
        }
        // subnormal: normalize
        let mut e = -1i32;
        let mut f = frac;
        while f & 0x400 == 0 {
            f <<= 1;
            e += 1;
        }
        f &= 0x3ff;
        let exp32 = (127 - 15 - e) as u32;
        return sign | (exp32 << 23) | (f << 13);
    }
    if exp == 31 {
        return sign | 0x7f80_0000 | (frac << 13);
    }
    sign | (((exp as i32 + 112) as u32) << 23) | (frac << 13)
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Dequantize one row of `cols` Q4_K values into `out`, matching the ggml reference exactly.
pub fn dequantize_row_q4k(blocks: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_K, 0);
    assert_eq!(blocks.len(), out.len() / QK_K * Q4K_BLOCK_BYTES);
    let mut yi = 0usize;
    for sb in blocks.chunks_exact(Q4K_BLOCK_BYTES) {
        let d = fp16_to_f32(u16::from_le_bytes([sb[0], sb[1]]));
        let dmin = fp16_to_f32(u16::from_le_bytes([sb[2], sb[3]]));
        let scales = &sb[4..16];
        let q = &sb[16..144];
        let mut is = 0usize;
        for half in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * sc1 as f32;
            let mm1 = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let mm2 = dmin * m2 as f32;
            let qbase = half * 32;
            for l in 0..32 {
                out[yi] = d1 * (q[qbase + l] & 0xF) as f32 - mm1;
                yi += 1;
            }
            for l in 0..32 {
                out[yi] = d2 * (q[qbase + l] >> 4) as f32 - mm2;
                yi += 1;
            }
            is += 2;
        }
    }
}

/// Row-parallel fused Q4_K matvec (rayon). Numerically identical to the scalar path per row.
pub fn q4k_matvec_par(matrix: &[u8], rows: usize, cols: usize, input: &[f32], output: &mut [f32]) {
    use rayon::prelude::*;
    assert_eq!(input.len(), cols);
    assert_eq!(output.len(), rows);
    assert_eq!(cols % QK_K, 0);
    let row_bytes = cols / QK_K * Q4K_BLOCK_BYTES;
    assert_eq!(matrix.len(), rows * row_bytes);
    output.par_iter_mut().enumerate().for_each(|(row, slot)| {
        let mut one = [0f32; 1];
        q4k_matvec(
            &matrix[row * row_bytes..(row + 1) * row_bytes],
            1,
            cols,
            input,
            &mut one,
        );
        *slot = one[0];
    });
}

/// Fused scalar Q4_K matvec: `matrix` is `rows` rows of `cols` quantized values, row-major.
pub fn q4k_matvec(matrix: &[u8], rows: usize, cols: usize, input: &[f32], output: &mut [f32]) {
    assert_eq!(input.len(), cols);
    assert_eq!(output.len(), rows);
    assert_eq!(cols % QK_K, 0);
    let row_bytes = cols / QK_K * Q4K_BLOCK_BYTES;
    assert_eq!(matrix.len(), rows * row_bytes);
    for row in 0..rows {
        let rb = &matrix[row * row_bytes..(row + 1) * row_bytes];
        let mut acc = 0f32;
        let mut xi = 0usize;
        for sb in rb.chunks_exact(Q4K_BLOCK_BYTES) {
            let d = fp16_to_f32(u16::from_le_bytes([sb[0], sb[1]]));
            let dmin = fp16_to_f32(u16::from_le_bytes([sb[2], sb[3]]));
            let scales = &sb[4..16];
            let q = &sb[16..144];
            let mut is = 0usize;
            for half in 0..4 {
                let (sc1, m1) = get_scale_min_k4(is, scales);
                let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                let d1 = d * sc1 as f32;
                let mm1 = dmin * m1 as f32;
                let d2 = d * sc2 as f32;
                let mm2 = dmin * m2 as f32;
                let qbase = half * 32;
                for l in 0..32 {
                    acc += (d1 * (q[qbase + l] & 0xF) as f32 - mm1) * input[xi + l];
                }
                xi += 32;
                for l in 0..32 {
                    acc += (d2 * (q[qbase + l] >> 4) as f32 - mm2) * input[xi + l];
                }
                xi += 32;
                is += 2;
            }
        }
        output[row] = acc;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fp32_to_fp16_bits(x: f32) -> u16 {
        // round-to-nearest-even fp32->fp16 for test vectors
        let b = x.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let exp = ((b >> 23) & 0xff) as i32 - 112;
        if exp <= 0 {
            return sign;
        }
        if exp >= 31 {
            return sign | 0x7c00;
        }
        sign | ((exp as u16) << 10) | (((b >> 13) & 0x3ff) as u16)
    }

    #[test]
    fn fp16_roundtrip() {
        assert_eq!(fp16_to_f32(fp32_to_fp16_bits(1.0)), 1.0);
        assert_eq!(fp16_to_f32(fp32_to_fp16_bits(0.5)), 0.5);
        assert_eq!(fp16_to_f32(0x3c00), 1.0);
        assert_eq!(fp16_to_f32(0xc000), -2.0);
    }

    #[test]
    fn fused_matches_dequant_oracle() {
        // one super-block row, structured nontrivial content
        let mut block = vec![0u8; Q4K_BLOCK_BYTES];
        block[0..2].copy_from_slice(&fp32_to_fp16_bits(0.75).to_le_bytes());
        block[2..4].copy_from_slice(&fp32_to_fp16_bits(0.25).to_le_bytes());
        for i in 0..12 {
            block[4 + i] = (i as u8).wrapping_mul(37).wrapping_add(11);
        }
        for i in 0..128 {
            block[16 + i] = (i as u8).wrapping_mul(53).wrapping_add(7);
        }
        let mut deq = vec![0f32; QK_K];
        dequantize_row_q4k(&block, &mut deq);
        let input: Vec<f32> = (0..QK_K).map(|i| (i as f32 * 0.013) - 1.7).collect();
        let reference: f32 = deq.iter().zip(&input).map(|(a, b)| a * b).sum();
        let mut out = vec![0f32; 1];
        q4k_matvec(&block, 1, QK_K, &input, &mut out);
        assert!(
            (out[0] - reference).abs() < 1e-3,
            "{} vs {}",
            out[0],
            reference
        );
    }

    #[test]
    fn dequant_first_subblock_manual() {
        // zero mins, d=1.0, scale of first sub-block=1 -> values equal raw nibble
        let mut block = vec![0u8; Q4K_BLOCK_BYTES];
        block[0..2].copy_from_slice(&fp32_to_fp16_bits(1.0).to_le_bytes());
        block[4] = 1; // scales[0]=1 -> sc for sub-block 0
        block[16] = 0x21; // first byte: low nibble 1 (elements 0), high nibble 2 (element 32)
        let mut deq = vec![0f32; QK_K];
        dequantize_row_q4k(&block, &mut deq);
        assert_eq!(deq[0], 1.0);
    }
}
