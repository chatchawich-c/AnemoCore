// SPDX-License-Identifier: MIT OR Apache-2.0
//! Competing Chain-Scission vs Cross-Linking Bernoulli Polymer Knot Kinetics (Paper 103):
//! critical gelation time `t_gel`, viscosity/modulus inversion time `t_inv`,
//! and finite-density topological knot exit time `t_exit(T, rho_max) -> t_gel(T)` as `rho_max -> inf`.
//! Pure `#![no_std]` Zero-Heap arithmetic.

use core_nonparam::thermal_logq::arrhenius_rate;

/// Parameters for competing Arrhenius chain scission (`c_s`, `a_s`) vs cross-linking (`c_c`, `a_c`).
#[derive(Clone, Copy, Debug)]
pub struct PolymerKineticsParams {
    pub a_scission: f64,
    pub c_scission: f64,
    pub a_crosslink: f64,
    pub c_crosslink: f64,
    pub gel_threshold_x: f64,
    pub inv_threshold_p: f64,
    pub topo_entangle_scale: f64,
}

impl Default for PolymerKineticsParams {
    fn default() -> Self {
        Self {
            a_scission: 1e4,
            c_scission: 4200.0,
            a_crosslink: 4e5,
            c_crosslink: 5200.0,
            gel_threshold_x: 0.35,
            inv_threshold_p: 0.50,
            topo_entangle_scale: 12.0,
        }
    }
}

/// Bernoulli bond survival / scission vs cross-link gelation observables at temperature `T`.
#[derive(Clone, Copy, Debug)]
pub struct PolymerKnotState {
    pub k_scission: f64,
    pub k_crosslink: f64,
    pub bernoulli_scission_prob: f64,
    pub t_gel: f64,
    pub t_inv: f64,
    pub t_exit: f64,
}

/// Evaluate competing Arrhenius scission `k_s(T)`, cross-linking `k_c(T)`,
/// Bernoulli competing event probability `p_s = k_s / (k_s + k_c)`,
/// critical gelation threshold time `t_gel`, topological inversion time `t_inv`,
/// and finite-crosslink-cap knot exit time `t_exit(T, rho_max)` converging to `t_gel(T)` as `rho_max -> inf`.
pub fn evaluate_polymer_knot_kinetics(
    temp_k: f64,
    rho_max: f64,
    params: &PolymerKineticsParams,
) -> PolymerKnotState {
    if temp_k <= 1e-12 {
        return PolymerKnotState {
            k_scission: 0.0,
            k_crosslink: 0.0,
            bernoulli_scission_prob: 0.5,
            t_gel: f64::INFINITY,
            t_inv: f64::INFINITY,
            t_exit: f64::INFINITY,
        };
    }
    let k_s = params.a_scission * arrhenius_rate(temp_k, params.c_scission);
    let k_c = params.a_crosslink * arrhenius_rate(temp_k, params.c_crosslink);
    let k_tot = (k_s + k_c).max(1e-30);
    let p_s = k_s / k_tot;

    // Bernoulli competing growth of intact knot junctions when net bias k_c > k_s:
    // t_gel = -ln(1 - x_gel) / k_net (or infinity when scission dominates over cross-linking)
    let x_g = params.gel_threshold_x.clamp(1e-6, 0.999);
    let p_i = params.inv_threshold_p.clamp(1e-6, 0.999);
    let t_gel = if k_c > 1e-30 {
        -libm::log(1.0 - x_g) / k_c
    } else {
        f64::INFINITY
    };
    let t_inv = if k_s > 1e-30 {
        -libm::log(1.0 - p_i) / k_s
    } else {
        f64::INFINITY
    };

    // Knot exit under finite ceiling density rho_max > c_topo:
    // At equilibrium saturation fraction x_eq = x_gel / (1 - exp(-...)) capped by rho_max,
    // t_exit(T, rho_max) = -(1 / k_c) * ln(1 - x_gel * (1 + c_topo / rho_max)) or shifted hazard -> t_gel as rho_max -> inf
    let t_exit = if !t_gel.is_finite() || rho_max <= params.topo_entangle_scale * x_g / (1.0 - x_g)
    {
        f64::INFINITY
    } else if !rho_max.is_finite() {
        t_gel
    } else {
        let cap_corr = x_g * (1.0 + params.topo_entangle_scale / rho_max);
        if cap_corr >= 1.0 - 1e-15 {
            f64::INFINITY
        } else {
            -libm::log(1.0 - cap_corr) / k_c
        }
    };

    PolymerKnotState {
        k_scission: k_s,
        k_crosslink: k_c,
        bernoulli_scission_prob: p_s,
        t_gel,
        t_inv,
        t_exit,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_competing_scission_crosslink_texit_converges_to_tgel() {
        let params = PolymerKineticsParams::default();
        let temp = 420.0;

        let st_low = evaluate_polymer_knot_kinetics(temp, 50.0, &params);
        let st_mid = evaluate_polymer_knot_kinetics(temp, 1_000.0, &params);
        let st_hi = evaluate_polymer_knot_kinetics(temp, 1e12, &params);
        let st_inf = evaluate_polymer_knot_kinetics(temp, f64::INFINITY, &params);

        assert!(st_hi.t_gel.is_finite() && st_hi.t_inv.is_finite());
        assert!((0.0..=1.0).contains(&st_hi.bernoulli_scission_prob));
        // Finite density ceiling delays knot exit: t_exit(low) > t_exit(mid) > t_exit(hi) >= t_gel
        assert!(st_low.t_exit > st_mid.t_exit);
        assert!(st_mid.t_exit > st_hi.t_exit);
        assert!(st_hi.t_exit >= st_hi.t_gel);
        assert!(libm::fabs(st_inf.t_exit - st_inf.t_gel) < 1e-15);
        assert!(
            libm::fabs(st_hi.t_exit - st_hi.t_gel) / st_hi.t_gel < 1e-9,
            "Expected t_exit -> t_gel as rho_max -> inf: exit={}, gel={}",
            st_hi.t_exit,
            st_hi.t_gel
        );
    }
}
