// SPDX-License-Identifier: MIT OR Apache-2.0
//! Eyring–Vogel-Fulcher-Tammann (VFT) Curved Kinetics, Non-Arrhenius Curvature `kappa_A`,
//! Zero-Heap Theil-Sen Activation Energy `E_a`, and Fleet Sheaf Fusion via GSOR (Paper 92).
//! Pure `#![no_std]` Zero-Heap arithmetic reusing `core_nonparam::theil_sen` and `core_ops::gsor_sheaf`.

use core_nonparam::theil_sen::fast_theil_sen_slice;
use core_ops::gsor_sheaf::SheafPenalty;
use core_ops::sem_pca_sheaf::SheafEdge;
use core_ops::CoreOpsError;

/// Eyring-VFT non-Arrhenius reaction rate `k(T) = a_pref * T * exp(-b_vft / (T - t0_vft))` for `T > t0_vft`.
#[inline]
pub fn eyring_vft_rate(temp: f64, b_vft: f64, t0_vft: f64, a_pref: f64) -> f64 {
    if temp <= t0_vft + 1e-12 || b_vft < 0.0 || a_pref < 0.0 {
        return 0.0;
    }
    a_pref * temp * libm::exp(-b_vft / (temp - t0_vft))
}

/// Non-Arrhenius Arrhenius-plot curvature `kappa_A = d^2(ln k) / d(1/T)^2`:
/// For `ln k(beta) = ln(A) - ln(beta) - b_vft * beta / (1 - t0_vft * beta)` (`beta = 1 / T`),
/// yields exact analytical curvature `T^2 - 2 * b_vft * t0_vft * T^3 / (T - t0_vft)^3`.
#[inline]
pub fn curvature_kappa_a(temp: f64, b_vft: f64, t0_vft: f64) -> f64 {
    let dt = temp - t0_vft;
    if temp <= 0.0 || dt <= 1e-12 {
        return 0.0;
    }
    let t2 = temp * temp;
    t2 - (2.0 * b_vft * t0_vft * t2 * temp) / (dt * dt * dt)
}

/// Robust 29.29%-breakdown Theil-Sen activation energy estimator `(E_a, ln_A)` from Arrhenius pairs
/// `(temps, rates)` via `core_nonparam::theil_sen::fast_theil_sen_slice` (Zero-Heap `#![no_std]`).
/// Requires `scratch.len() >= 3 * n + m*(m-1)/2` (say `>= 4 * n + 2048` or `>= n * (n + 4)` for `n <= 256`).
pub fn theil_sen_activation_energy(
    temps: &[f64],
    rates: &[f64],
    gas_const_r: f64,
    scratch: &mut [f64],
) -> Result<(f64, f64), CoreOpsError> {
    let n = temps.len().min(rates.len());
    if n < 2 || gas_const_r <= 0.0 {
        return Err(CoreOpsError::InvalidDimension);
    }
    if scratch.len() < 3 * n {
        return Err(CoreOpsError::BufferTooSmall);
    }
    let (inv_t, rest) = scratch.split_at_mut(n);
    let (ln_r, ts_scratch) = rest.split_at_mut(n);
    let mut valid = 0usize;
    for i in 0..n {
        if temps[i] > 1e-12 && rates[i] > 1e-30 && temps[i].is_finite() && rates[i].is_finite() {
            inv_t[valid] = 1.0 / temps[i];
            ln_r[valid] = libm::log(rates[i]);
            valid += 1;
        }
    }
    if valid < 2 {
        return Err(CoreOpsError::InvalidConfig);
    }
    let (slope, intercept) = fast_theil_sen_slice(&inv_t[..valid], &ln_r[..valid], ts_scratch);
    Ok((-slope * gas_const_r, intercept))
}

/// Multi-fleet Sheaf Laplacian pooling of heterogeneous unit activation energies `ea_obs`
/// solving `min_x 0.5 * sum_i (x_i - ea_obs[i])^2 + SheafPenalty(edges, lambda)` Zero-Heap
/// using `core_ops::gsor_sheaf::SheafPenalty`.
/// `out_ea` initialized to `ea_obs`; `grad_scratch` must have length `>= ea_obs.len()`.
pub fn sheaf_multi_fleet_ea(
    ea_obs: &[f64],
    edges: &[SheafEdge],
    lambda: f64,
    iters: usize,
    out_ea: &mut [f64],
    grad_scratch: &mut [f64],
) -> Result<f64, CoreOpsError> {
    let p = ea_obs.len();
    if p == 0 || out_ea.len() != p {
        return Err(CoreOpsError::InvalidDimension);
    }
    if grad_scratch.len() < p {
        return Err(CoreOpsError::BufferTooSmall);
    }
    if lambda < 0.0 || !lambda.is_finite() {
        return Err(CoreOpsError::InvalidConfig);
    }
    out_ea.copy_from_slice(ea_obs);
    let penalty = SheafPenalty { edges, lambda };

    // Estimate max weighted degree to set stable explicit step_size < 1 / (1 + 2 * lambda * d_max)
    let mut deg_bound = 0.0f64;
    for e in edges {
        deg_bound += libm::fabs(e.weight);
    }
    let l_smooth = 1.0 + 2.0 * lambda * deg_bound.max(1e-6);
    let step = 0.9 / l_smooth;

    let mut obj = 0.0;
    for _ in 0..iters {
        let sheaf_e = penalty.energy_and_grad(out_ea, &mut grad_scratch[..p])?;
        let mut data_e = 0.0;
        for i in 0..p {
            let diff = out_ea[i] - ea_obs[i];
            data_e += 0.5 * diff * diff;
            out_ea[i] -= step * (diff + grad_scratch[i]);
        }
        obj = data_e + sheaf_e;
    }
    Ok(obj)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_eyring_vft_theil_sen_outliers_and_sheaf_fleet_pooling() {
        // 1) Eyring-VFT rate and super-Arrhenius negative curvature kappa_A < 0 near T0
        let b_vft = 1200.0;
        let t0 = 200.0;
        let temp = 320.0;
        let r_vft = eyring_vft_rate(temp, b_vft, t0, 1.0);
        let kappa = curvature_kappa_a(temp, b_vft, t0);
        assert!(r_vft > 0.0 && r_vft.is_finite());
        assert!(
            kappa < 0.0,
            "Expected super-Arrhenius VFT curvature < 0, got {kappa}"
        );

        // 2) Theil-Sen Ea recovery under 25% gross outliers
        let true_ea = 45_000.0;
        let r_gas = 8.314_462_618;
        let ln_a = 12.0;
        const N: usize = 32;
        let mut ts = [0.0f64; N];
        let mut ks = [0.0f64; N];
        for i in 0..N {
            let t = 280.0 + 3.0 * (i as f64);
            ts[i] = t;
            let mut rate = libm::exp(ln_a - true_ea / (r_gas * t));
            if i % 5 == 0 {
                rate *= 100.0; // 20% < 29.29% gross outlier spike
            }
            ks[i] = rate;
        }
        let mut scratch = [0.0f64; 1024];
        let (est_ea, est_ln_a) =
            theil_sen_activation_energy(&ts, &ks, r_gas, &mut scratch).unwrap();
        assert!(
            libm::fabs(est_ea - true_ea) / true_ea < 1e-3,
            "Theil-Sen Ea corrupted by outliers: {est_ea} vs {true_ea}"
        );
        assert!(libm::fabs(est_ln_a - ln_a) < 0.1);

        // 3) Sheaf Laplacian pooling across 4 wind turbines: pulls outlier turbine #3 smoothly toward cluster
        let obs_ea = [45_000.0, 45_200.0, 44_900.0, 48_000.0];
        let edges = [
            SheafEdge {
                u: 0,
                v: 1,
                weight: 1.0,
            },
            SheafEdge {
                u: 1,
                v: 2,
                weight: 1.0,
            },
            SheafEdge {
                u: 2,
                v: 3,
                weight: 1.0,
            },
            SheafEdge {
                u: 0,
                v: 3,
                weight: 1.0,
            },
        ];
        let mut pooled = [0.0f64; 4];
        let mut grad_sc = [0.0f64; 4];
        let obj =
            sheaf_multi_fleet_ea(&obs_ea, &edges, 2.5, 80, &mut pooled, &mut grad_sc).unwrap();
        assert!(obj.is_finite());
        let spread_raw = obs_ea[3] - obs_ea[0];
        let spread_pooled = pooled[3] - pooled[0];
        assert!(spread_pooled < 0.25 * spread_raw);
    }
}
