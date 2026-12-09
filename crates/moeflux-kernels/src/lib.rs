pub mod mxfp4;
pub mod q4k;
pub mod q6k;
pub mod q8_0;

pub use mxfp4::{
    dequantize_row_mxfp4, dot_f32, dot_mxfp4_f32, dot_mxfp4_f32_scalar, e8m0_to_f32_half,
    quantize_row_mxfp4_ref, MXFP4_BLOCK_BYTES, MXFP4_BLOCK_VALUES,
};
pub use q8_0::{
    dense_row_f32, dequantize_row_q8_0, dot_q8_0_f32, dot_q8_0_f32_scalar, fp16_bits_to_f32,
    Q8_0_BLOCK_BYTES, Q8_0_BLOCK_VALUES,
};

/// Scalar IEEE-754 dot product oracle. Iteration order is deliberately simple and deterministic.
pub fn dot_f32_scalar(lhs: &[f32], rhs: &[f32]) -> f32 {
    debug_assert_eq!(lhs.len(), rhs.len());
    lhs.iter()
        .zip(rhs.iter())
        .fold(0.0_f32, |acc, (a, b)| acc + a * b)
}
