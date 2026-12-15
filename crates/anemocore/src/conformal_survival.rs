#![allow(clippy::needless_range_loop)]
//! Paper 79: Weibull AFT IPCW Conformal Survival Lower Predictive Bound (#![no_std], Zero-Heap).

/// IPCW Conformal Survival calibrator under right censoring.
#[derive(Clone, Copy, Debug)]
pub struct WeibullAftIpcwConformal {
    pub min_censor_surv: f64,
}

impl Default for WeibullAftIpcwConformal {
    fn default() -> Self {
        Self {
            min_censor_surv: 0.05,
        }
    }
}

impl WeibullAftIpcwConformal {
    /// Compute finite-sample IPCW conformal lower bound for log-survival `ln T_pred`.
    /// `cal_residuals[i] = mu_i - ln_t_i` (signed nonconformity), `cal_events[i] = 1` if observed,
    /// `cal_censor_surv[i] = G_hat(C_i) in (0, 1]`. Zero-Heap weighted quantile calculation.
    pub fn lower_predictive_bound(
        &self,
        mu_pred: f64,
        sigma: f64,
        cal_residuals: &[f64],
        cal_events: &[u8],
        cal_censor_surv: &[f64],
        alpha: f64,
    ) -> f64 {
        let n = cal_residuals
            .len()
            .min(cal_events.len())
            .min(cal_censor_surv.len());
        let scale = sigma.max(1e-9);
        let target_q = (1.0 - alpha.clamp(1e-6, 0.999)).clamp(0.0, 1.0);
        if n == 0 {
            return libm::exp(mu_pred);
        }

        let floor_g = self.min_censor_surv.clamp(1e-4, 1.0);
        let mut total_w = 0.0_f64;
        let mut max_w = 0.0_f64;
        for i in 0..n {
            if cal_events[i] != 0 && cal_residuals[i].is_finite() {
                let g = cal_censor_surv[i].clamp(floor_g, 1.0);
                let w = 1.0 / g;
                total_w += w;
                if w > max_w {
                    max_w = w;
                }
            }
        }
        if total_w <= 0.0 {
            return libm::exp(mu_pred);
        }

        // Finite-sample conformal denominator includes upper boundary weight `max_w` (normalized over weighted pool)
        let denom = total_w + max_w;
        let mut best_res = f64::INFINITY;
        for i in 0..n {
            if cal_events[i] == 0 || !cal_residuals[i].is_finite() {
                continue;
            }
            let cand = cal_residuals[i];
            let mut le_w = 0.0_f64;
            for j in 0..n {
                if cal_events[j] != 0 && cal_residuals[j].is_finite() && cal_residuals[j] <= cand {
                    let g = cal_censor_surv[j].clamp(floor_g, 1.0);
                    le_w += 1.0 / g;
                }
            }
            if le_w / denom >= target_q && cand < best_res {
                best_res = cand;
            }
        }
        if !best_res.is_finite() {
            // Fallback to maximum uncensored standardized residual
            let mut max_res = 0.0_f64;
            for i in 0..n {
                if cal_events[i] != 0 && cal_residuals[i] > max_res {
                    max_res = cal_residuals[i];
                }
            }
            best_res = max_res;
        }
        libm::exp(mu_pred - scale * best_res)
    }
}

/// Paper 79: Guaranteed marginal lower coverage bound `1 - alpha - d_TV`.
#[inline]
pub fn coverage_tv_lower_bound(alpha: f64, tv_dist: f64) -> f64 {
    (1.0 - alpha.max(0.0) - tv_dist.max(0.0)).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conformal_survival_respects_tv_coverage_bound() {
        const N_CAL: usize = 256;
        const N_TEST: usize = 1024;
        let mut cal_res = [0.0_f64; N_CAL];
        let mut cal_evt = [1_u8; N_CAL];
        let mut cal_g = [1.0_f64; N_CAL];

        // Deterministic noise sequence (SEED = 42) representing standardized log-survival residuals
        let mut state = 42_u64;
        let mut draw_res = || -> f64 {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let u = (((z ^ (z >> 31)) as f64) / (u64::MAX as f64)).clamp(1e-6, 1.0 - 1e-6);
            -libm::log(-libm::log(u))
        };

        for i in 0..N_CAL {
            cal_res[i] = draw_res();
            // Simulate 20% independent random right censoring with G(C) = 0.8
            if i % 5 == 0 {
                cal_evt[i] = 0;
            } else {
                cal_g[i] = 0.8;
            }
        }

        let cal = WeibullAftIpcwConformal::default();
        let alpha = 0.10;
        let lpb = cal.lower_predictive_bound(5.0, 0.5, &cal_res, &cal_evt, &cal_g, alpha);
        assert!(lpb > 0.0 && lpb.is_finite());

        let mut covered = 0usize;
        for _ in 0..N_TEST {
            let eps = draw_res();
            let true_t = libm::exp(5.0 - 0.5 * eps);
            if true_t >= lpb {
                covered += 1;
            }
        }
        let emp_cov = (covered as f64) / (N_TEST as f64);
        let tv_shift = 0.05;
        assert!(
            emp_cov >= coverage_tv_lower_bound(alpha, tv_shift),
            "coverage {emp_cov} violated TV bound"
        );
    }
}
