// SPDX-License-Identifier: MIT OR Apache-2.0
//! 3D LBM-LES Kinetic Helicity `H`, Enstrophy `Z`, Lamb-Vector Suppression,
//! Spatial Thermal-Pocket Arrhenius Excess, and Viscous-Heating Lower Bound (Paper 105).
//! Opt-in behind `#[cfg(feature = "cfd3d")]`.

use core_nonparam::thermal_logq::arrhenius_rate;

use crate::lbm3d::Lbm3dSolver;

/// Fluid-thermal helicity & Arrhenius summary computed directly from read-only `Lbm3dSolver` slices.
#[derive(Clone, Copy, Debug)]
pub struct HelicityArrheniusSummary {
    pub total_helicity: f64,
    pub enstrophy: f64,
    pub lamb_norm2: f64,
    pub lamb_suppression_ratio: f64,
    pub spatial_pocket_excess: f64,
    pub viscous_heating_lower_bound: f64,
}

/// Evaluate Paper 105 helicity `H`, enstrophy `Z`, Lamb vector `u x omega` suppression,
/// spatial thermal-pocket Arrhenius excess `mean(exp(-c/T)) - exp(-c/mean(T))`,
/// and viscous-heating lower bound from read-only slices `(u, omega, temp)`.
pub fn analyze_helicity_arrhenius(
    u_flat: &[f32],
    omega_flat: &[f32],
    temp_field: &[f32],
    c_act: f64,
    nu_kinematic: f64,
) -> HelicityArrheniusSummary {
    let n_cells = temp_field
        .len()
        .min(u_flat.len() / 3)
        .min(omega_flat.len() / 3);
    if n_cells == 0 || c_act <= 0.0 {
        return HelicityArrheniusSummary {
            total_helicity: 0.0,
            enstrophy: 0.0,
            lamb_norm2: 0.0,
            lamb_suppression_ratio: 1.0,
            spatial_pocket_excess: 0.0,
            viscous_heating_lower_bound: 0.0,
        };
    }

    let mut sum_h = 0.0;
    let mut sum_z = 0.0;
    let mut sum_lamb2 = 0.0;
    let mut sum_u2_w2 = 0.0;
    let mut sum_t = 0.0;
    let mut sum_arrh = 0.0;

    for c in 0..n_cells {
        let ux = u_flat[c * 3] as f64;
        let uy = u_flat[c * 3 + 1] as f64;
        let uz = u_flat[c * 3 + 2] as f64;
        let ox = omega_flat[c * 3] as f64;
        let oy = omega_flat[c * 3 + 1] as f64;
        let oz = omega_flat[c * 3 + 2] as f64;

        let u2 = ux * ux + uy * uy + uz * uz;
        let w2 = ox * ox + oy * oy + oz * oz;
        let h_cell = ux * ox + uy * oy + uz * oz;
        let lx = uy * oz - uz * oy;
        let ly = uz * ox - ux * oz;
        let lz = ux * oy - uy * ox;

        sum_h += h_cell;
        sum_z += 0.5 * w2;
        sum_lamb2 += lx * lx + ly * ly + lz * lz;
        sum_u2_w2 += u2 * w2;

        let t = (temp_field[c] as f64).max(1e-6);
        sum_t += t;
        sum_arrh += arrhenius_rate(t, c_act);
    }

    let nf = n_cells as f64;
    let mean_t = sum_t / nf;
    let mean_arrh = sum_arrh / nf;
    let base_arrh = arrhenius_rate(mean_t, c_act);
    let spatial_pocket_excess = mean_arrh - base_arrh;

    let lamb_suppression_ratio = if sum_u2_w2 > 1e-18 {
        sum_lamb2 / sum_u2_w2
    } else {
        1.0
    };

    // Viscous dissipation eps = 2 * nu * Z raises local T -> d(arrhenius)/dT * (2 * nu * mean_Z)
    let mean_z = sum_z / nf;
    let df_dt = (c_act / (mean_t * mean_t)) * base_arrh;
    let viscous_heating_lower_bound = (2.0 * nu_kinematic.max(0.0) * mean_z) * df_dt;

    HelicityArrheniusSummary {
        total_helicity: sum_h,
        enstrophy: sum_z,
        lamb_norm2: sum_lamb2,
        lamb_suppression_ratio,
        spatial_pocket_excess,
        viscous_heating_lower_bound,
    }
}

/// Convenience wrapper inspecting a live `Lbm3dSolver` using its read-only diagnostic slices.
#[inline]
pub fn solver_helicity_arrhenius(solver: &Lbm3dSolver, c_act: f64) -> HelicityArrheniusSummary {
    let nu = (solver.tau0 - 0.5) / 3.0;
    analyze_helicity_arrhenius(
        solver.u_slice(),
        solver.omega_slice(),
        solver.temp_slice(),
        c_act,
        nu,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lbm3d::{ActuatorDisk, BoundaryMode};

    #[test]
    fn test_lbm3d_helicity_lagrange_identity_and_thermal_pocket_excess() {
        let mut solver = Lbm3dSolver::new(
            16,
            12,
            12,
            0.56,
            BoundaryMode::WindFarmOpen {
                u_inlet: 0.08,
                ti_inlet: 0.02,
            },
        );
        solver.add_actuator_disk(ActuatorDisk {
            x: 5.0,
            y: 6.0,
            z: 6.0,
            radius: 2.5,
            ct: 0.85,
            yaw_rad: 0.25,
            eps: 2.0,
        });
        solver.step(15);
        // Scale thermal variance visibly around sub-critical T ~ 300 K with c_act = 2500 K (< T* ~ 528 K)
        solver.refresh_diagnostics(300.0, 2000.0);

        let u = solver.u_slice();
        let w = solver.omega_slice();
        let temp = solver.temp_slice();
        assert_eq!(temp.len(), 16 * 12 * 12);
        assert_eq!(u.len(), 3 * temp.len());
        assert_eq!(w.len(), 3 * temp.len());

        // Verify exact pointwise Lagrange identity: (u . omega)^2 + |u x omega|^2 == |u|^2 |omega|^2
        let mut h2_sum = 0.0;
        let mut l2_sum = 0.0;
        let mut uw2_sum = 0.0;
        for c in 0..temp.len() {
            let (ux, uy, uz) = (u[3 * c] as f64, u[3 * c + 1] as f64, u[3 * c + 2] as f64);
            let (ox, oy, oz) = (w[3 * c] as f64, w[3 * c + 1] as f64, w[3 * c + 2] as f64);
            let dot = ux * ox + uy * oy + uz * oz;
            let lx = uy * oz - uz * oy;
            let ly = uz * ox - ux * oz;
            let lz = ux * oy - uy * ox;
            h2_sum += dot * dot;
            l2_sum += lx * lx + ly * ly + lz * lz;
            uw2_sum += (ux * ux + uy * uy + uz * uz) * (ox * ox + oy * oy + oz * oz);
        }
        assert!(libm::fabs((h2_sum + l2_sum) - uw2_sum) < 1e-10);

        let summary = solver_helicity_arrhenius(&solver, 2500.0);
        assert!(summary.enstrophy > 0.0);
        assert!(
            summary.lamb_suppression_ratio >= 0.0 && summary.lamb_suppression_ratio <= 1.0 + 1e-12
        );
        assert!(summary.spatial_pocket_excess >= 0.0);
        assert!(summary.viscous_heating_lower_bound > 0.0);
    }
}
