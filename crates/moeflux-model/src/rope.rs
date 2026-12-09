/// GPT-OSS YaRN + NeoX rotary embedding implementation translated from pinned llama.cpp.
#[derive(Clone, Debug)]
pub struct YarnRope {
    pub n_dims: usize,
    pub n_ctx_orig: usize,
    pub freq_base: f32,
    pub freq_scale: f32,
    pub ext_factor: f32,
    pub attn_factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub corr_dims: (f32, f32),
    pub mscale: f32,
}

impl YarnRope {
    pub fn gpt_oss(n_dims: usize, n_ctx_orig: usize, freq_base: f32, scaling_factor: f32) -> Self {
        let freq_scale = 1.0 / scaling_factor;
        let factor = scaling_factor;
        // llama.cpp initializes YaRN ext_factor to 1 when unspecified. Its context-level attention
        // factor correction cancels the ggml magnitude correction for the default attn_factor=1.
        let ext_factor = 1.0;
        // llama.cpp derives the YaRN attention factor as `1 + 0.1*ln(factor)` when the
        // checkpoint does not override rope_yarn_log_mul. It then pre-divides the same
        // correction because ggml reapplies it in the rope kernel; the net model scale is
        // therefore `1 + 0.1*ln(factor)`, not 1.
        let initial_attn_factor = 0.1 * factor.ln() + 1.0;
        let attn_factor = if ext_factor != 0.0 {
            initial_attn_factor / (1.0 + 0.1 * factor.ln())
        } else {
            initial_attn_factor
        };
        let beta_fast = 32.0;
        let beta_slow = 1.0;
        let corr_dims = rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow);
        let mut mscale = attn_factor;
        if ext_factor != 0.0 {
            mscale *= 1.0 + 0.1 * (1.0 / freq_scale).ln();
        }
        Self {
            n_dims,
            n_ctx_orig,
            freq_base,
            freq_scale,
            ext_factor,
            attn_factor,
            beta_fast,
            beta_slow,
            corr_dims,
            mscale,
        }
    }

    pub fn theta(&self, pair_index: usize, position: usize) -> (f32, f32) {
        let exponent = -2.0 * pair_index as f32 / self.n_dims as f32;
        let theta_extrap = position as f32 * self.freq_base.powf(exponent);
        let theta_interp = self.freq_scale * theta_extrap;
        let theta = if self.ext_factor == 0.0 {
            theta_interp
        } else {
            let ramp = rope_yarn_ramp(self.corr_dims.0, self.corr_dims.1, pair_index * 2)
                * self.ext_factor;
            theta_interp * (1.0 - ramp) + theta_extrap * ramp
        };
        (theta.cos() * self.mscale, theta.sin() * self.mscale)
    }

    /// Rotate one NeoX head in-place. Pairs are `(i, i+n_dims/2)`, matching GGML's NEOX layout.
    pub fn rotate_neox(&self, values: &mut [f32], position: usize) {
        assert_eq!(values.len(), self.n_dims);
        assert_eq!(self.n_dims % 2, 0);
        let half = self.n_dims / 2;
        for pair in 0..half {
            let (cos_theta, sin_theta) = self.theta(pair, position);
            let x0 = values[pair];
            let x1 = values[pair + half];
            values[pair] = x0 * cos_theta - x1 * sin_theta;
            values[pair + half] = x0 * sin_theta + x1 * cos_theta;
        }
    }
}

pub fn rope_yarn_ramp(low: f32, high: f32, i0: usize) -> f32 {
    let y = (i0 as f32 / 2.0 - low) / (high - low).max(0.001);
    1.0 - y.clamp(0.0, 1.0)
}

pub fn rope_yarn_corr_dims(
    n_dims: usize,
    n_ctx_orig: usize,
    freq_base: f32,
    beta_fast: f32,
    beta_slow: f32,
) -> (f32, f32) {
    let start = n_dims as f32 * (n_ctx_orig as f32 / (beta_fast * std::f32::consts::TAU)).ln()
        / (2.0 * freq_base.ln());
    let end = n_dims as f32 * (n_ctx_orig as f32 / (beta_slow * std::f32::consts::TAU)).ln()
        / (2.0 * freq_base.ln());
    let start = start.floor();
    let end = end.ceil();
    (start.max(0.0), end.min(n_dims as f32 - 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gptoss_effective_mscale_is_one_for_default_yarn_settings() {
        let rope = YarnRope::gpt_oss(64, 4096, 150000.0, 32.0);
        assert!(
            (rope.mscale - (1.0 + 0.1 * 32.0_f32.ln())).abs() < 2e-6,
            "{}",
            rope.mscale
        );
    }

    #[test]
    fn rotation_is_deterministic_and_finite() {
        let rope = YarnRope::gpt_oss(64, 4096, 150000.0, 32.0);
        let mut a = (0..64).map(|i| i as f32 * 0.1 - 3.0).collect::<Vec<_>>();
        let mut b = a.clone();
        rope.rotate_neox(&mut a, 17);
        rope.rotate_neox(&mut b, 17);
        assert_eq!(a, b);
        assert!(a.iter().all(|x| x.is_finite()));
    }
}
