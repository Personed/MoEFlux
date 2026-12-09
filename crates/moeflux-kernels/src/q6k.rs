//! Q6_K quantization kernels, bit-compatible with ggml `block_q6_K`.
//!
//! Layout per super-block (256 values, 210 bytes):
//! ql[128] lower 4 bits, qh[64] upper 2 bits, scales[16] int8, `d` f16 at the end.
//! Weight is `d * sc * q` with q a 6-bit signed value offset by -32.
//! Reference: ggml-quants.c `dequantize_row_q6_K` (llama.cpp d264076).

use crate::q4k::QK_K;

pub const Q6K_BLOCK_BYTES: usize = 210;

fn fp16_to_f32(bits: u16) -> f32 {
    // reuse the q4k conversion logic through a small local copy to avoid exposing internals
    let sign = (bits as u32 & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1f;
    let frac = bits as u32 & 0x3ff;
    let bits32 = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = -1i32;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e += 1;
            }
            f &= 0x3ff;
            sign | (((127 - 15 - e) as u32) << 23) | (f << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | (((exp as i32 + 112) as u32) << 23) | (frac << 13)
    };
    f32::from_bits(bits32)
}

/// Dequantize one row of `cols` Q6_K values into `out`, matching the ggml reference exactly.
pub fn dequantize_row_q6k(blocks: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_K, 0);
    assert_eq!(blocks.len(), out.len() / QK_K * Q6K_BLOCK_BYTES);
    let mut yi = 0usize;
    for sb in blocks.chunks_exact(Q6K_BLOCK_BYTES) {
        let ql = &sb[0..128];
        let qh = &sb[128..192];
        let sc = &sb[192..208];
        let d = fp16_to_f32(u16::from_le_bytes([sb[208], sb[209]]));
        for half in 0..2 {
            let qlb = half * 64;
            let qhb = half * 32;
            let scb = half * 8;
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[qlb + l] & 0xF) | (((qh[qhb + l]) & 3) << 4)) as i32 - 32;
                let q2 = ((ql[qlb + l + 32] & 0xF) | (((qh[qhb + l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[qlb + l] >> 4) | (((qh[qhb + l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[qlb + l + 32] >> 4) | (((qh[qhb + l] >> 6) & 3) << 4)) as i32 - 32;
                out[yi + l] = d * (sc[scb + is] as i8) as f32 * q1 as f32;
                out[yi + l + 32] = d * (sc[scb + is + 2] as i8) as f32 * q2 as f32;
                out[yi + l + 64] = d * (sc[scb + is + 4] as i8) as f32 * q3 as f32;
                out[yi + l + 96] = d * (sc[scb + is + 6] as i8) as f32 * q4 as f32;
            }
            yi += 128;
        }
    }
}

/// Row-parallel fused Q6_K matvec (rayon). Numerically identical to the scalar path per row.
pub fn q6k_matvec_par(matrix: &[u8], rows: usize, cols: usize, input: &[f32], output: &mut [f32]) {
    use rayon::prelude::*;
    assert_eq!(input.len(), cols);
    assert_eq!(output.len(), rows);
    assert_eq!(cols % QK_K, 0);
    let row_bytes = cols / QK_K * Q6K_BLOCK_BYTES;
    assert_eq!(matrix.len(), rows * row_bytes);
    output.par_iter_mut().enumerate().for_each(|(row, slot)| {
        let mut one = [0f32; 1];
        q6k_matvec(
            &matrix[row * row_bytes..(row + 1) * row_bytes],
            1,
            cols,
            input,
            &mut one,
        );
        *slot = one[0];
    });
}

/// Fused scalar Q6_K matvec.
pub fn q6k_matvec(matrix: &[u8], rows: usize, cols: usize, input: &[f32], output: &mut [f32]) {
    assert_eq!(input.len(), cols);
    assert_eq!(output.len(), rows);
    assert_eq!(cols % QK_K, 0);
    let row_bytes = cols / QK_K * Q6K_BLOCK_BYTES;
    assert_eq!(matrix.len(), rows * row_bytes);
    for row in 0..rows {
        let rb = &matrix[row * row_bytes..(row + 1) * row_bytes];
        let mut acc = 0f32;
        let mut xi = 0usize;
        for sb in rb.chunks_exact(Q6K_BLOCK_BYTES) {
            let ql = &sb[0..128];
            let qh = &sb[128..192];
            let sc = &sb[192..208];
            let d = fp16_to_f32(u16::from_le_bytes([sb[208], sb[209]]));
            for half in 0..2 {
                let qlb = half * 64;
                let qhb = half * 32;
                let scb = half * 8;
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = ((ql[qlb + l] & 0xF) | (((qh[qhb + l]) & 3) << 4)) as i32 - 32;
                    let q2 =
                        ((ql[qlb + l + 32] & 0xF) | (((qh[qhb + l] >> 2) & 3) << 4)) as i32 - 32;
                    let q3 = ((ql[qlb + l] >> 4) | (((qh[qhb + l] >> 4) & 3) << 4)) as i32 - 32;
                    let q4 =
                        ((ql[qlb + l + 32] >> 4) | (((qh[qhb + l] >> 6) & 3) << 4)) as i32 - 32;
                    acc += d * (sc[scb + is] as i8) as f32 * q1 as f32 * input[xi + l];
                    acc += d * (sc[scb + is + 2] as i8) as f32 * q2 as f32 * input[xi + l + 32];
                    acc += d * (sc[scb + is + 4] as i8) as f32 * q3 as f32 * input[xi + l + 64];
                    acc += d * (sc[scb + is + 6] as i8) as f32 * q4 as f32 * input[xi + l + 96];
                }
                xi += 128;
            }
        }
        output[row] = acc;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fp32_to_fp16_bits(x: f32) -> u16 {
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
    fn fused_matches_dequant_oracle() {
        let mut block = vec![0u8; Q6K_BLOCK_BYTES];
        for (i, byte) in block.iter_mut().enumerate().take(208) {
            *byte = (i as u8).wrapping_mul(41).wrapping_add(13);
        }
        block[208..210].copy_from_slice(&fp32_to_fp16_bits(0.5).to_le_bytes());
        let mut deq = vec![0f32; QK_K];
        dequantize_row_q6k(&block, &mut deq);
        let input: Vec<f32> = (0..QK_K).map(|i| (i as f32 * 0.007) - 0.9).collect();
        let reference: f32 = deq.iter().zip(&input).map(|(a, b)| a * b).sum();
        let mut out = vec![0f32; 1];
        q6k_matvec(&block, 1, QK_K, &input, &mut out);
        assert!(
            (out[0] - reference).abs() < 1e-2,
            "{} vs {}",
            out[0],
            reference
        );
    }
}
