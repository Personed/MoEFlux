pub mod mxfp4;

pub use mxfp4::{
    dequantize_row_mxfp4, dot_f32, dot_mxfp4_f32, dot_mxfp4_f32_scalar, e8m0_to_f32_half,
    quantize_row_mxfp4_ref, MXFP4_BLOCK_BYTES, MXFP4_BLOCK_VALUES,
};

/// Scalar IEEE-754 dot product oracle. Iteration order is deliberately simple and deterministic.
pub fn dot_f32_scalar(lhs: &[f32], rhs: &[f32]) -> f32 {
    debug_assert_eq!(lhs.len(), rhs.len());
    lhs.iter()
        .zip(rhs.iter())
        .fold(0.0_f32, |acc, (a, b)| acc + a * b)
}
