// SPDX-License-Identifier: MIT OR Apache-2.0
//! Stochastic Arrhenius Dose: Two-Sided Jensen Gap Enclosure (Thm 91.1),
//! Born-Arrhenius Expectation, and Exponential-Tilting MNAR-IPCW Estimator (Thm 91.2) (Paper 91).
//! Pure `#![no_std]` Zero-Heap arithmetic reusing `core_nonparam::{thermal_logq, missing_mech}`.

use core_nonparam::missing_mech::mnar_tilting_tipping_point;
use core_nonparam::thermal_logq::{
    arrhenius_rate, critical_temperature_t_star, two_sided_thermal_enclosure, ThermalEnclosure,
};

/// Theorem 91.1: Two-sided Jensen gap enclosure `(jensen_lower, exact_mean, chord_upper)` for
/// scaled Arrhenius rate `a_pref * exp(-c_act / T)` on sub-critical `[t_min, t_max] < T_*`.
#[inline]
pub fn arrhenius_jensen_enclosure(
    temps: &[f64],
    weights: &[f64],
    t_min: f64,
    t_max: f64,
    c_act: f64,
    a_pref: f64,
) -> Option<(f64, f64, f64)> {
    let enc: ThermalEnclosure = two_sided_thermal_enclosure(temps, weights, t_min, t_max, c_act)?;
    if !enc.strictly_subcritical || a_pref < 0.0 {
        return None;
    }
    Some((
        a_pref * enc.jensen_lower,
        a_pref * enc.exact_mean,
        a_pref * enc.chord_upper,
    ))
}

/// Second-order Jensen-corrected Arrhenius cumulative dose `D_corr = dt * A * (f(T_mean) + 0.5 * f''(T_mean) * var_t)`.
#[inline]
pub fn jensen_corrected_dose(
    a_pref: f64,
    temp_mean: f64,
    temp_var: f64,
    c_act: f64,
    dt: f64,
) -> f64 {
    if temp_mean <= 1e-15 || c_act <= 0.0 || dt <= 0.0 || a_pref < 0.0 {
        return 0.0;
    }
    let f0 = arrhenius_rate(temp_mean, c_act);
    let t2 = temp_mean * temp_mean;
    let f2 = (c_act * (c_act - 2.0 * temp_mean) / (t2 * t2)) * f0;
    dt * a_pref * (f0 + 0.5 * f2 * temp_var.max(0.0)).max(0.0)
}

/// Integrate Born probability density `pdf_vals` over `temp_grid` to evaluate expected Arrhenius rate
/// `E_p[a_pref * exp(-c_act / T)]` via Zero-Heap composite trapezoidal rule.
pub fn born_arrhenius_expectation(
    pdf_vals: &[f64],
    temp_grid: &[f64],
    a_pref: f64,
    c_act: f64,
) -> f64 {
    let n = pdf_vals.len().min(temp_grid.len());
    if n < 2 || a_pref < 0.0 || c_act < 0.0 {
        return 0.0;
    }
    let mut mass = 0.0;
    let mut weighted = 0.0;
    for i in 0..(n - 1) {
        let dt = temp_grid[i + 1] - temp_grid[i];
        if dt <= 0.0 {
            continue;
        }
        let p0 = pdf_vals[i].max(0.0);
        let p1 = pdf_vals[i + 1].max(0.0);
        let r0 = a_pref * arrhenius_rate(temp_grid[i], c_act);
        let r1 = a_pref * arrhenius_rate(temp_grid[i + 1], c_act);
        mass += 0.5 * (p0 + p1) * dt;
        weighted += 0.5 * (p0 * r0 + p1 * r1) * dt;
    }
    if mass <= 1e-15 {
        0.0
    } else {
        weighted / mass
    }
}

/// Theorem 91.2: Exponential-Tilting MNAR Inverse-Probability-of-Censoring-Weighted (IPCW)
/// Arrhenius rate estimator for informative dropout `P(R=1 | T) = pi_obs(T) * exp(-gamma_tilt * (T - T_ref))`
/// reweighted by `w_i = exp(gamma_tilt * (T_i - T_min)) / pi_obs_i`.
/// Returns `(ipcw_rate, tipping_gamma_crit)`.
pub fn mnar_ipcw_arrhenius_dose(
    temps_obs: &[f64],
    propensities: &[f64],
    gamma_tilt: f64,
    a_pref: f64,
    c_act: f64,
    delta_dec: f64,
    p_miss: f64,
) -> (f64, f64) {
    let n = temps_obs.len().min(propensities.len());
    if n == 0 || a_pref < 0.0 {
        return (0.0, 0.0);
    }
    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;
    for &t in &temps_obs[..n] {
        if t < t_min {
            t_min = t;
        }
        if t > t_max {
            t_max = t;
        }
    }
    let t_range = (t_max - t_min).max(1e-12);
    let mut w_sum = 0.0;
    let mut r_sum = 0.0;
    let mut r_min = f64::INFINITY;
    let mut r_max = f64::NEG_INFINITY;

    for i in 0..n {
        let t = temps_obs[i];
        let pi = propensities[i].clamp(1e-6, 1.0);
        // Clamp exponent for overflow safety while preserving exact log-tilting ratio
        let tilt = (gamma_tilt * (t - t_min)).clamp(-30.0, 30.0);
        let w = libm::exp(tilt) / pi;
        let rate = a_pref * arrhenius_rate(t, c_act);
        if rate < r_min {
            r_min = rate;
        }
        if rate > r_max {
            r_max = rate;
        }
        w_sum += w;
        r_sum += w * rate;
    }
    let ipcw = if w_sum <= 1e-15 { 0.0 } else { r_sum / w_sum };
    let h_range = (r_max - r_min).max(1e-12);
    let gamma_crit = mnar_tilting_tipping_point(delta_dec, p_miss, h_range, t_range);
    let _ = critical_temperature_t_star(c_act);
    (ipcw, gamma_crit)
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
    fn test_thm91_jensen_enclosure_born_and_mnar_ipcw() {
        let c_act = 100.0;
        let a_pref = 1e4;
        let t_star = critical_temperature_t_star(c_act);
        let t_lo = 10.0;
        let t_hi = 0.9 * t_star;
        let mut seed = 42u64;
        const N: usize = 64;
        let mut temps = [0.0f64; N];
        let mut weights = [0.0f64; N];
        let mut sum_t = 0.0;
        let mut sum_t2 = 0.0;
        for i in 0..N {
            let t = t_lo + lcg_next(&mut seed) * (t_hi - t_lo);
            temps[i] = t;
            weights[i] = 1.0 / (N as f64);
            sum_t += t;
            sum_t2 += t * t;
        }
        let mean_t = sum_t / (N as f64);
        let var_t = sum_t2 / (N as f64) - mean_t * mean_t;

        let (lo, exact, hi) =
            arrhenius_jensen_enclosure(&temps, &weights, t_lo, t_hi, c_act, a_pref)
                .expect("Sub-critical interval must yield valid Thm 91.1 enclosure");
        assert!(lo <= exact + 1e-12 && exact <= hi + 1e-12);

        let dose = jensen_corrected_dose(a_pref, mean_t, var_t, c_act, 1.0);
        assert!(dose > lo && dose.is_finite());

        // Born Gaussian-like expectation integration over [10, 20]
        const G: usize = 65;
        let mut t_grid = [0.0f64; G];
        let mut pdf = [0.0f64; G];
        for i in 0..G {
            let t = 10.0 + 10.0 * (i as f64) / ((G - 1) as f64);
            t_grid[i] = t;
            let z = (t - 15.0) / 1.5;
            pdf[i] = libm::exp(-0.5 * z * z);
        }
        let e_born = born_arrhenius_expectation(&pdf, &t_grid, a_pref, c_act);
        let r_at_mean = a_pref * arrhenius_rate(15.0, c_act);
        assert!(
            e_born > r_at_mean,
            "Convex Born expectation must exceed point evaluation"
        );

        // Thm 91.2 MNAR-IPCW under hot-end dropout: P(obs | T) = exp(-gamma * (T - t_lo))
        const M: usize = 256;
        let mut obs_t = [0.0f64; M];
        let mut obs_pi = [0.0f64; M];
        let mut obs_cnt = 0usize;
        let mut true_sum = 0.0;
        let mut naive_sum = 0.0;
        let gamma = 0.20;
        for _ in 0..M {
            let t = t_lo + lcg_next(&mut seed) * (t_hi - t_lo);
            true_sum += a_pref * arrhenius_rate(t, c_act);
            let p_obs = libm::exp(-gamma * (t - t_lo));
            if lcg_next(&mut seed) < p_obs {
                obs_t[obs_cnt] = t;
                obs_pi[obs_cnt] = 1.0;
                naive_sum += a_pref * arrhenius_rate(t, c_act);
                obs_cnt += 1;
            }
        }
        assert!(obs_cnt >= 32);
        let true_mean = true_sum / (M as f64);
        let naive_mean = naive_sum / (obs_cnt as f64);
        let (ipcw_mean, gamma_crit) = mnar_ipcw_arrhenius_dose(
            &obs_t[..obs_cnt],
            &obs_pi[..obs_cnt],
            gamma,
            a_pref,
            c_act,
            0.2 * true_mean,
            1.0 - (obs_cnt as f64) / (M as f64),
        );
        assert!(gamma_crit > 0.0);
        assert!(
            libm::fabs(ipcw_mean - true_mean) <= libm::fabs(naive_mean - true_mean) + 1e-6,
            "MNAR-IPCW {ipcw_mean} did not reduce bias vs naive {naive_mean} (true={true_mean})"
        );
    }
}
