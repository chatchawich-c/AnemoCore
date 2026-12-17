#![allow(clippy::needless_range_loop)]
//! Order-Domain Semi-Classical Signal Analysis (OD-SCSA, #![no_std], Zero-Heap).

use core_nonparam::tridiag_ops::{tridiag_kth_eigenvalue, tridiag_shifted_solve};

/// Reconstruct positive envelope `y` (`len <= 64`) using negative bound states `lambda_n < -noise_eps`
/// of `H_h = -h^2 D_2 - diag(y)`. Returns `(n_bound_states, ecm_sharpness, reconstructed_energy)`.
pub fn od_scsa_analyze(y: &[f64], d_theta: f64, h_param: f64, noise_eps: f64) -> (usize, f64, f64) {
    let n = y.len().min(64);
    if n < 4 || d_theta <= 0.0 || h_param <= 0.0 {
        return (0, 0.0, 0.0);
    }
    let c = (h_param * h_param) / (d_theta * d_theta);
    let mut diag = [0.0f64; 64];
    let mut off = [0.0f64; 63];
    for i in 0..n {
        diag[i] = 2.0 * c - y[i].max(0.0);
        if i + 1 < n {
            off[i] = -c;
        }
    }

    let max_modes = 8.min(n);
    let mut n_bound = 0usize;
    let mut recon = [0.0f64; 64];
    let mut rhs = [1.0f64; 64];
    let mut psi = [0.0f64; 64];
    let mut c_scr = [0.0f64; 64];
    let mut d_scr = [0.0f64; 64];

    for k in 0..max_modes {
        let lam = tridiag_kth_eigenvalue(&diag[..n], &off[..(n - 1)], k, 1e-7);
        if lam >= -noise_eps {
            break;
        }
        n_bound += 1;
        let kappa = libm::sqrt(-lam);
        for i in 0..n {
            rhs[i] = 1.0 / libm::sqrt(n as f64);
        }
        for _ in 0..3 {
            tridiag_shifted_solve(
                &diag[..n],
                &off[..(n - 1)],
                lam - 1e-6,
                &rhs[..n],
                &mut psi[..n],
                &mut c_scr[..n],
                &mut d_scr[..n],
            );
            let mut norm2 = 0.0;
            for i in 0..n {
                norm2 += psi[i] * psi[i] * d_theta;
            }
            let inv = 1.0 / libm::sqrt(norm2.max(1e-15));
            for i in 0..n {
                rhs[i] = psi[i] * inv;
            }
        }
        for i in 0..n {
            recon[i] += 4.0 * h_param * kappa * rhs[i] * rhs[i];
        }
    }

    let mut sum_sqrt = 0.0;
    let mut total_e = 0.0;
    for i in 0..n {
        let v = recon[i].max(0.0);
        sum_sqrt += libm::sqrt(v);
        total_e += v;
    }
    let ecm = if sum_sqrt > 1e-12 {
        1.0 / (sum_sqrt * sum_sqrt)
    } else {
        0.0
    };
    (n_bound, ecm, total_e)
}

/// Youden's J threshold tuning on validation scores to enforce Healthy FAR <= `max_far`.
pub fn tune_youden_threshold(healthy_scores: &[f64], fault_scores: &[f64], max_far: f64) -> f64 {
    if healthy_scores.is_empty() {
        return 0.5;
    }
    let mut best_thr = 0.5;
    let mut best_j = -1.0;
    for &cand in healthy_scores.iter().chain(fault_scores.iter()) {
        let fp = healthy_scores.iter().filter(|&&s| s >= cand).count() as f64;
        let far = fp / (healthy_scores.len() as f64);
        if far <= max_far {
            let tp = fault_scores.iter().filter(|&&s| s >= cand).count() as f64;
            let tpr = if fault_scores.is_empty() {
                0.0
            } else {
                tp / (fault_scores.len() as f64)
            };
            let j = tpr - far;
            if j > best_j {
                best_j = j;
                best_thr = cand;
            }
        }
    }
    best_thr
}

/// Paper 80a: Adaptive semi-classical quantization parameter upper bound `h_bound`
/// guaranteeing tail localization `<= eps` across characteristic peak width `w_theta > 0`
/// and peak envelope `y_max > 0` (`#![no_std]`, Zero-Heap).
#[inline]
pub fn adaptive_h_bound(w_theta: f64, y_max: f64, eps: f64) -> f64 {
    if !w_theta.is_finite()
        || !y_max.is_finite()
        || !eps.is_finite()
        || w_theta <= 0.0
        || y_max <= 0.0
        || eps <= 0.0
        || eps >= 1.0
    {
        return 0.0;
    }
    let denom = 2.0 * (-libm::log(eps)).max(1e-12);
    (w_theta * libm::sqrt(y_max)) / denom
}

/// Paper 80a / 85 integration: run OD-SCSA directly on a caller-provided pre-focused buffer (`len <= 64`).
#[inline]
pub fn od_scsa_analyze_prefocused(
    prefocused_buf: &[f64],
    d_theta: f64,
    h_param: f64,
    noise_eps: f64,
) -> (usize, f64, f64) {
    od_scsa_analyze(prefocused_buf, d_theta, h_param, noise_eps)
}

/// Filter `raw_signal` through `NSlitRecursiveComb<N>` into `prefocused_buf` (`Zero-Heap`),
/// then execute `od_scsa_analyze` on the pre-focused harmonic envelope (`len <= 64`).
pub fn od_scsa_analyze_from_comb<const N: usize>(
    raw_signal: &[f64],
    comb: &mut crate::diffraction_comb::NSlitRecursiveComb<N>,
    d_theta: f64,
    h_param: f64,
    noise_eps: f64,
    prefocused_buf: &mut [f64],
) -> (usize, f64, f64) {
    let n = raw_signal.len().min(prefocused_buf.len()).min(64);
    if n < 4 {
        return (0, 0.0, 0.0);
    }
    for i in 0..n {
        prefocused_buf[i] = comb.push_sample(raw_signal[i]);
    }
    od_scsa_analyze(&prefocused_buf[..n], d_theta, h_param, noise_eps)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_h_bound_monotonicity_and_domain() {
        let h_loose = adaptive_h_bound(0.5, 4.0, 1e-2);
        let h_tight = adaptive_h_bound(0.5, 4.0, 1e-6);
        assert!(h_loose > 0.0 && h_tight > 0.0);
        assert!(h_tight < h_loose, "stricter eps must tighten h bound");
        assert!(adaptive_h_bound(1.0, 4.0, 1e-4) > adaptive_h_bound(0.5, 4.0, 1e-4));
        assert_eq!(adaptive_h_bound(0.5, 4.0, 1.0), 0.0);
        assert_eq!(adaptive_h_bound(-0.1, 4.0, 1e-3), 0.0);

        let mut comb = crate::diffraction_comb::NSlitRecursiveComb::<8>::new(0.5, 16);
        let mut raw = [0.0f64; 48];
        let mut pre = [0.0f64; 48];
        for (i, slot) in raw.iter_mut().enumerate() {
            *slot = 2.0 * libm::cos(0.5 * (i as f64));
        }
        let (nb, ecm, ene) = od_scsa_analyze_from_comb(&raw, &mut comb, 0.1, 0.35, 1e-3, &mut pre);
        assert!(nb >= 1 && ecm > 0.0 && ene > 0.0);
    }
}
