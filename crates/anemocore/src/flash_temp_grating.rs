// SPDX-License-Identifier: MIT OR Apache-2.0
//! Optical/Comb N-Fold Noise-Induced Arrhenius Bias Suppression (Paper 94).
//! Pure `#![no_std]` Zero-Heap implementation paired with `diffraction_comb::NSlitRecursiveComb`.

use core_nonparam::thermal_logq::arrhenius_rate;

use crate::diffraction_comb::NSlitRecursiveComb;

/// Convex Arrhenius noise-induced bias `Delta_bias = 0.5 * f''(T_mean) * sigma_T^2`
/// under zero-mean temperature jitter of RMS `sigma_t` (`T_mean < c_act / 2`).
#[inline]
pub fn noise_induced_arrhenius_bias(temp_mean: f64, sigma_t: f64, c_act: f64) -> f64 {
    if temp_mean <= 1e-15 || c_act <= 0.0 || sigma_t < 0.0 {
        return 0.0;
    }
    let t2 = temp_mean * temp_mean;
    let f2 = (c_act * (c_act - 2.0 * temp_mean) / (t2 * t2)) * arrhenius_rate(temp_mean, c_act);
    0.5 * f2.max(0.0) * sigma_t * sigma_t
}

/// Paper 94 N-slit coherent comb-averaged Arrhenius bias suppression bound:
/// `Delta_bias^(N) = Delta_bias / N` (exact `N`-fold variance reduction `sigma^2 -> sigma^2 / N`).
#[inline]
pub fn n_fold_comb_suppressed_bias(
    temp_mean: f64,
    sigma_t: f64,
    c_act: f64,
    n_slits: usize,
) -> f64 {
    if n_slits == 0 {
        return noise_induced_arrhenius_bias(temp_mean, sigma_t, c_act);
    }
    noise_induced_arrhenius_bias(temp_mean, sigma_t, c_act) / (n_slits as f64)
}

/// Stream noisy temperature signal `temp_base + jitter` through `NSlitRecursiveComb<N>` (at DC `omega0 = 0.0`)
/// to obtain coherent N-point boxcar-grating averaged temperatures vs raw jittered Arrhenius mean rate.
/// Returns `(raw_mean_rate, grating_mean_rate, empirical_suppression_ratio)`.
pub fn comb_filter_thermal_stream<const N: usize>(
    temps: &[f64],
    comb: &mut NSlitRecursiveComb<N>,
    c_act: f64,
) -> (f64, f64, f64) {
    if temps.is_empty() || N == 0 {
        return (0.0, 0.0, 1.0);
    }
    let mut sum_t = 0.0;
    let mut raw_sum = 0.0;
    let mut grat_sum = 0.0;
    let mut count = 0usize;

    for (idx, &t) in temps.iter().enumerate() {
        sum_t += t;
        // NSlitRecursiveComb::push_sample computes |mean phasor|^2; for DC omega0=0 positive T -> sqrt(out) = exact mean!
        let sq = comb.push_sample(t.max(0.0));
        if idx + 1 >= N {
            let t_smooth = libm::sqrt(sq.max(0.0));
            raw_sum += arrhenius_rate(t, c_act);
            grat_sum += arrhenius_rate(t_smooth, c_act);
            count += 1;
        }
    }
    if count == 0 {
        return (0.0, 0.0, 1.0);
    }
    let mean_t = sum_t / (temps.len() as f64);
    let base_rate = arrhenius_rate(mean_t, c_act);
    let raw_mean = raw_sum / (count as f64);
    let grat_mean = grat_sum / (count as f64);
    let raw_excess = (raw_mean - base_rate).max(1e-18);
    let grat_excess = libm::fabs(grat_mean - base_rate);
    let ratio = raw_excess / grat_excess.max(1e-18);
    (raw_mean, grat_mean, ratio)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_next(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*state >> 11) as f64) / ((1u64 << 53) as f64)
    }

    #[test]
    fn test_n_fold_noise_arrhenius_bias_suppression() {
        const N_SLITS: usize = 16;
        let c_act = 100.0;
        let t_mean = 15.0;
        let sigma_t = 1.8;

        let bias_raw = noise_induced_arrhenius_bias(t_mean, sigma_t, c_act);
        let bias_n = n_fold_comb_suppressed_bias(t_mean, sigma_t, c_act, N_SLITS);
        assert!(libm::fabs(bias_raw / bias_n - (N_SLITS as f64)) < 1e-12);

        let mut comb = NSlitRecursiveComb::<N_SLITS>::new(0.0, 64);
        let mut seed = 42u64;
        const M: usize = 256;
        let mut stream = [0.0f64; M];
        for slot in stream.iter_mut() {
            // Bounded zero-mean jitter uniform in [-sqrt(3)*sigma_t, +sqrt(3)*sigma_t] -> variance = sigma_t^2
            let u = 2.0 * lcg_next(&mut seed) - 1.0;
            *slot = t_mean + u * 1.732_050_807_568_877_2 * sigma_t;
        }
        let (raw_rate, grat_rate, ratio) = comb_filter_thermal_stream(&stream, &mut comb, c_act);
        let baseline = arrhenius_rate(t_mean, c_act);
        assert!(raw_rate > grat_rate && grat_rate >= baseline * 0.99);
        assert!(
            ratio > 4.0,
            "Expected strong N-fold bias suppression ratio, got {ratio}"
        );
    }
}
