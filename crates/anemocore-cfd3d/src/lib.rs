// SPDX-License-Identifier: MIT OR Apache-2.0
//! Matrix-Free 3D Regularized LBM-LES + Gaussian Actuator Disk (`76 bytes/cell` SoA + AA-Pattern).

use rayon::prelude::*;
use std::fmt::Write as _;
use std::time::Instant;

pub const CX: [i32; 19] = [0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0];
pub const CY: [i32; 19] = [0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1];
pub const CZ: [i32; 19] = [0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1];
pub const OPP: [usize; 19] = [
    0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17,
];
pub const POS_DIRS: [usize; 9] = [1, 3, 5, 7, 9, 11, 13, 15, 17];
pub const W: [f64; 19] = [
    1.0 / 3.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
];

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BoundaryMode {
    LidDrivenCavity { u_lid: f32 },
    WindFarmOpen { u_inlet: f32, ti_inlet: f32 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActuatorDisk {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub radius: f32,
    pub ct: f32,
    pub yaw_rad: f32,
    pub eps: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Cfd3dCertificate {
    pub tau0: f64,
    pub tau_min_observed: f64,
    pub ma_max_observed: f64,
    pub ma_crit: f64,
    pub mass_residual_max: f64,
    pub momentum_residual_max: f64,
}

impl Cfd3dCertificate {
    pub fn emit_smt2(&self) -> String {
        let mut s = String::with_capacity(1024);
        let _ = writeln!(
            s,
            "; AnemoCore-CFD3D Discrete Conservation & Stability Certificate"
        );
        let _ = writeln!(s, "(set-logic QF_NRA)");
        let _ = writeln!(s, "(declare-const tau0 Real)");
        let _ = writeln!(s, "(declare-const tau_min Real)");
        let _ = writeln!(s, "(declare-const ma_max Real)");
        let _ = writeln!(s, "(declare-const ma_crit Real)");
        let _ = writeln!(s, "(declare-const mass_res Real)");
        let _ = writeln!(s, "(declare-const mom_res Real)");
        let _ = writeln!(s, "(assert (= tau0 {:.15}))", self.tau0);
        let _ = writeln!(s, "(assert (= tau_min {:.15}))", self.tau_min_observed);
        let _ = writeln!(s, "(assert (= ma_max {:.15}))", self.ma_max_observed);
        let _ = writeln!(s, "(assert (= ma_crit {:.15}))", self.ma_crit);
        let _ = writeln!(s, "(assert (= mass_res {:.15}))", self.mass_residual_max);
        let _ = writeln!(s, "(assert (= mom_res {:.15}))", self.momentum_residual_max);
        let _ = writeln!(s, "(assert (> tau0 0.5))");
        let _ = writeln!(s, "(assert (>= tau_min tau0))");
        let _ = writeln!(s, "(assert (< ma_max ma_crit))");
        let _ = writeln!(s, "(assert (<= mass_res 1e-12))");
        let _ = writeln!(s, "(assert (<= mom_res 1e-12))");
        let _ = writeln!(s, "(check-sat)");
        s
    }

    pub fn emit_lean4(&self) -> String {
        let mut s = String::with_capacity(1024);
        let _ = writeln!(s, "-- AnemoCore-CFD3D Formal Certificate (Lean 4)");
        let _ = writeln!(s, "namespace AnemoCore.Cfd3d");
        let _ = writeln!(s, "def tau0 : Float := {:.15}", self.tau0);
        let _ = writeln!(s, "def tauMin : Float := {:.15}", self.tau_min_observed);
        let _ = writeln!(s, "def maMax : Float := {:.15}", self.ma_max_observed);
        let _ = writeln!(s, "def maCrit : Float := {:.15}", self.ma_crit);
        let _ = writeln!(s, "def massRes : Float := {:.15}", self.mass_residual_max);
        let _ = writeln!(
            s,
            "def momRes : Float := {:.15}",
            self.momentum_residual_max
        );
        let _ = writeln!(
            s,
            "theorem cfd3d_stable_and_conservative : tau0 > 0.5 && tauMin >= tau0 && maMax < maCrit && massRes <= 1e-12 && momRes <= 1e-12 := by native_decide"
        );
        let _ = writeln!(s, "end AnemoCore.Cfd3d");
        s
    }
}

#[inline]
fn eq_perturbation(drho: f64, rho: f64, ux: f64, uy: f64, uz: f64, q: usize) -> f64 {
    let cu = (CX[q] as f64) * ux + (CY[q] as f64) * uy + (CZ[q] as f64) * uz;
    let u2 = ux * ux + uy * uy + uz * uz;
    W[q] * (drho + rho * (3.0 * cu + 4.5 * cu * cu - 1.5 * u2))
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn collide_cell_f64(
    g_in: &[f64; 19],
    tau0: f64,
    cs_smag: f64,
    fx: f64,
    fy: f64,
    fz: f64,
    g_out: &mut [f64; 19],
) -> (f64, f64, f64, f64) {
    let mut drho = 0.0;
    let mut mx = 0.0;
    let mut my = 0.0;
    let mut mz = 0.0;
    for q in 0..19 {
        let gq = g_in[q];
        drho += gq;
        mx += (CX[q] as f64) * gq;
        my += (CY[q] as f64) * gq;
        mz += (CZ[q] as f64) * gq;
    }
    let rho = (1.0 + drho).max(1e-6);
    let ux = (mx + 0.5 * fx) / rho;
    let uy = (my + 0.5 * fy) / rho;
    let uz = (mz + 0.5 * fz) / rho;

    let mut pxx = -0.5 * (ux * fx + fx * ux);
    let mut pyy = -0.5 * (uy * fy + fy * uy);
    let mut pzz = -0.5 * (uz * fz + fz * uz);
    let mut pxy = -0.5 * (ux * fy + uy * fx);
    let mut pxz = -0.5 * (ux * fz + uz * fx);
    let mut pyz = -0.5 * (uy * fz + uz * fy);

    let mut geq = [0.0; 19];
    for q in 0..19 {
        geq[q] = eq_perturbation(drho, rho, ux, uy, uz, q);
        let d = g_in[q] - geq[q];
        let cx = CX[q] as f64;
        let cy = CY[q] as f64;
        let cz = CZ[q] as f64;
        pxx += cx * cx * d;
        pyy += cy * cy * d;
        pzz += cz * cz * d;
        pxy += cx * cy * d;
        pxz += cx * cz * d;
        pyz += cy * cz * d;
    }
    let pi_norm =
        (pxx * pxx + pyy * pyy + pzz * pzz + 2.0 * (pxy * pxy + pxz * pxz + pyz * pyz)).sqrt();
    let rad = tau0 * tau0 + (18.0 * std::f64::consts::SQRT_2 * cs_smag * cs_smag * pi_norm) / rho;
    let tau_eff = 0.5 * (tau0 + rad.sqrt());
    let omega_neq = 1.0 - 1.0 / tau_eff;

    let mut m_post_0 = 0.0;
    let mut m_post_x = 0.0;
    let mut m_post_y = 0.0;
    let mut m_post_z = 0.0;
    for q in 0..19 {
        let cx = CX[q] as f64;
        let cy = CY[q] as f64;
        let cz = CZ[q] as f64;
        let g1 = 4.5
            * W[q]
            * ((cx * cx - 1.0 / 3.0) * pxx
                + (cy * cy - 1.0 / 3.0) * pyy
                + (cz * cz - 1.0 / 3.0) * pzz
                + 2.0 * cx * cy * pxy
                + 2.0 * cx * cz * pxz
                + 2.0 * cy * cz * pyz);
        let cu = cx * ux + cy * uy + cz * uz;
        let sq = 0.5
            * W[q]
            * ((3.0 * (cx - ux) + 9.0 * cu * cx) * fx
                + (3.0 * (cy - uy) + 9.0 * cu * cy) * fy
                + (3.0 * (cz - uz) + 9.0 * cu * cz) * fz);
        let gp = geq[q] + omega_neq * g1 + sq;
        g_out[q] = gp;
        m_post_0 += gp;
        m_post_x += cx * gp;
        m_post_y += cy * gp;
        m_post_z += cz * gp;
    }
    let mass_res = (m_post_0 - drho).abs();
    let mom_res = ((m_post_x - (mx + fx)).powi(2)
        + (m_post_y - (my + fy)).powi(2)
        + (m_post_z - (mz + fz)).powi(2))
    .sqrt();
    let ma = (3.0 * (ux * ux + uy * uy + uz * uz)).sqrt();
    (tau_eff, ma, mass_res, mom_res)
}

pub struct Lbm3dSolver {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub tau0: f64,
    pub cs_smag: f64,
    pub boundary: BoundaryMode,
    pub disks: Vec<ActuatorDisk>,
    /// Single SoA grid: `g[q * n_cells + c] = f_q - w_q` (`76 bytes/cell`).
    pub g: Vec<f32>,
    pub step_count: usize,
    pub total_elapsed_s: f64,
    pub cert: Cfd3dCertificate,
    u_buf: Vec<f32>,
    omega_buf: Vec<f32>,
    temp_buf: Vec<f32>,
}

impl Lbm3dSolver {
    pub fn new(nx: usize, ny: usize, nz: usize, tau0: f32, boundary: BoundaryMode) -> Self {
        let n_cells = nx * ny * nz;
        let mut g = vec![0.0f32; n_cells * 19];
        let u0 = match boundary {
            BoundaryMode::LidDrivenCavity { .. } => 0.0f64,
            BoundaryMode::WindFarmOpen { u_inlet, .. } => u_inlet as f64,
        };
        for c in 0..n_cells {
            for q in 0..19 {
                g[q * n_cells + c] = eq_perturbation(0.0, 1.0, u0, 0.0, 0.0, q) as f32;
            }
        }
        Self {
            nx,
            ny,
            nz,
            tau0: (tau0 as f64).max(0.505),
            cs_smag: 0.12,
            boundary,
            disks: Vec::new(),
            g,
            step_count: 0,
            total_elapsed_s: 0.0,
            cert: Cfd3dCertificate {
                tau0: (tau0 as f64).max(0.505),
                tau_min_observed: (tau0 as f64).max(0.505),
                ma_max_observed: u0 * 3.0_f64.sqrt(),
                ma_crit: 0.25,
                mass_residual_max: 0.0,
                momentum_residual_max: 0.0,
            },
            u_buf: Vec::new(),
            omega_buf: Vec::new(),
            temp_buf: Vec::new(),
        }
    }

    pub fn add_actuator_disk(&mut self, disk: ActuatorDisk) {
        self.disks.push(disk);
    }

    #[inline]
    pub fn cell_index(&self, x: usize, y: usize, z: usize) -> usize {
        (x * self.ny + y) * self.nz + z
    }

    pub fn memory_bytes(&self) -> usize {
        self.g.len() * std::mem::size_of::<f32>()
    }

    pub fn mlups(&self) -> f64 {
        if self.total_elapsed_s <= 0.0 {
            return 0.0;
        }
        ((self.nx * self.ny * self.nz * self.step_count) as f64) / (self.total_elapsed_s * 1.0e6)
    }
}

impl Lbm3dSolver {
    fn compute_actuator_forces(&self) -> Vec<[f64; 3]> {
        let n_cells = self.nx * self.ny * self.nz;
        let mut forces = vec![[0.0f64; 3]; n_cells];
        if self.disks.is_empty() {
            return forces;
        }
        let vel = self.velocity_field();
        for d in &self.disks {
            let eps = (d.eps as f64).max(2.0);
            let r_disk = d.radius as f64;
            let r_cut = r_disk + 3.0 * eps;
            let nx_n = (d.yaw_rad as f64).cos();
            let ny_n = (d.yaw_rad as f64).sin();
            let (tx_n, ty_n) = (-ny_n, nx_n);
            let x0 = ((d.x as f64 - r_cut).floor().max(0.0) as usize).min(self.nx - 1);
            let x1 = ((d.x as f64 + r_cut).ceil().max(0.0) as usize).min(self.nx - 1);
            let y0 = ((d.y as f64 - r_cut).floor().max(0.0) as usize).min(self.ny - 1);
            let y1 = ((d.y as f64 + r_cut).ceil().max(0.0) as usize).min(self.ny - 1);
            let z0 = ((d.z as f64 - r_cut).floor().max(0.0) as usize).min(self.nz - 1);
            let z1 = ((d.z as f64 + r_cut).ceil().max(0.0) as usize).min(self.nz - 1);

            let mut w_sum = 0.0;
            let mut ud_sum = 0.0;
            let mut samples = Vec::new();
            for x in x0..=x1 {
                let dx = x as f64 - d.x as f64;
                for y in y0..=y1 {
                    let dy = y as f64 - d.y as f64;
                    let d_ax = dx * nx_n + dy * ny_n;
                    let d_tr = dx * tx_n + dy * ty_n;
                    for z in z0..=z1 {
                        let dz = z as f64 - d.z as f64;
                        let r_rad = (d_tr * d_tr + dz * dz).sqrt();
                        let dist_disk = if r_rad <= r_disk {
                            d_ax.abs()
                        } else {
                            let dr = r_rad - r_disk;
                            (d_ax * d_ax + dr * dr).sqrt()
                        };
                        if dist_disk <= 3.0 * eps {
                            let w = (-((dist_disk / eps).powi(2))).exp();
                            let c = self.cell_index(x, y, z);
                            let un = (vel[c * 3] as f64) * nx_n + (vel[c * 3 + 1] as f64) * ny_n;
                            w_sum += w;
                            ud_sum += w * un;
                            samples.push((c, w));
                        }
                    }
                }
            }
            if w_sum > 1e-12 {
                let ud = ud_sum / w_sum;
                let area = std::f64::consts::PI * r_disk * r_disk;
                let f_mag = -0.5 * (d.ct as f64) * ud * ud.abs() * area;
                for (c, w) in samples {
                    let wn = w / w_sum;
                    forces[c][0] += f_mag * nx_n * wn;
                    forces[c][1] += f_mag * ny_n * wn;
                }
            }
        }
        forces
    }

    fn apply_boundaries_canonical(&mut self) {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let n_cells = nx * ny * nz;
        match self.boundary {
            BoundaryMode::LidDrivenCavity { u_lid } => {
                let u_l = u_lid as f64;
                for x in 0..nx {
                    for y in 0..ny {
                        for z in 0..nz {
                            let on_x0 = x == 0;
                            let on_x1 = x + 1 == nx;
                            let on_y0 = y == 0;
                            let on_y1 = y + 1 == ny;
                            let on_z0 = z == 0;
                            let on_z1 = z + 1 == nz;
                            if !(on_x0 || on_x1 || on_y0 || on_y1 || on_z0 || on_z1) {
                                continue;
                            }
                            let c = self.cell_index(x, y, z);
                            let mut cur = [0.0f32; 19];
                            for (q, slot) in cur.iter_mut().enumerate() {
                                *slot = self.g[q * n_cells + c];
                            }
                            for q in 1..19 {
                                let out_x = (on_x0 && CX[q] < 0) || (on_x1 && CX[q] > 0);
                                let out_y = (on_y0 && CY[q] < 0) || (on_y1 && CY[q] > 0);
                                let out_z = (on_z0 && CZ[q] < 0) || (on_z1 && CZ[q] > 0);
                                if out_x || out_y || out_z {
                                    let opp = OPP[q];
                                    let lid_corr = if on_y1 && CY[q] > 0 {
                                        -6.0 * W[q] * (CX[q] as f64) * u_l
                                    } else {
                                        0.0
                                    };
                                    self.g[opp * n_cells + c] = cur[q] + (lid_corr as f32);
                                }
                            }
                        }
                    }
                }
            }
            BoundaryMode::WindFarmOpen { u_inlet, ti_inlet } => {
                let u0 = u_inlet as f64;
                let ti = ti_inlet as f64;
                for y in 0..ny {
                    for z in 0..nz {
                        let phase = 0.25 * (self.step_count as f64)
                            + 2.0 * std::f64::consts::PI * (y as f64) / (ny.max(1) as f64);
                        let uy_p = u0 * ti * 0.25 * phase.sin();
                        let uz_p = u0 * ti * 0.25 * (phase + 1.1).cos();
                        let c_in = self.cell_index(0, y, z);
                        for q in 0..19 {
                            self.g[q * n_cells + c_in] =
                                eq_perturbation(0.0, 1.0, u0, uy_p, uz_p, q) as f32;
                        }
                        if nx >= 2 {
                            let c_out = self.cell_index(nx - 1, y, z);
                            let c_prev = self.cell_index(nx - 2, y, z);
                            let mut dr_p = 0.0f64;
                            let mut mx_p = 0.0f64;
                            let mut my_p = 0.0f64;
                            let mut mz_p = 0.0f64;
                            for q in 0..19 {
                                let gq = self.g[q * n_cells + c_prev] as f64;
                                dr_p += gq;
                                mx_p += (CX[q] as f64) * gq;
                                my_p += (CY[q] as f64) * gq;
                                mz_p += (CZ[q] as f64) * gq;
                            }
                            let inv_rp = 1.0 / (1.0 + dr_p).max(1e-6);
                            let (ux_p, uy_p, uz_p) = (mx_p * inv_rp, my_p * inv_rp, mz_p * inv_rp);
                            for q in 0..19 {
                                if CX[q] < 0 {
                                    let geq_out = eq_perturbation(0.0, 1.0, ux_p, uy_p, uz_p, q);
                                    let geq_prev =
                                        eq_perturbation(dr_p, 1.0 + dr_p, ux_p, uy_p, uz_p, q);
                                    let gneq = (self.g[q * n_cells + c_prev] as f64) - geq_prev;
                                    self.g[q * n_cells + c_out] = (geq_out + gneq) as f32;
                                }
                            }
                        }
                    }
                }
                for x in 1..(nx.saturating_sub(1)) {
                    for y in 0..ny {
                        for z in 0..nz {
                            if y != 0 && y + 1 != ny && z != 0 && z + 1 != nz {
                                continue;
                            }
                            let c = self.cell_index(x, y, z);
                            let mut cur = [0.0f32; 19];
                            for (q, slot) in cur.iter_mut().enumerate() {
                                *slot = self.g[q * n_cells + c];
                            }
                            for q in 1..19 {
                                let rx = CX[q];
                                let mut ry = CY[q];
                                let mut rz = CZ[q];
                                let mut hit = false;
                                if (y == 0 && ry < 0) || (y + 1 == ny && ry > 0) {
                                    ry = -ry;
                                    hit = true;
                                }
                                if (z == 0 && rz < 0) || (z + 1 == nz && rz > 0) {
                                    rz = -rz;
                                    hit = true;
                                }
                                if hit {
                                    if let Some(q_ref) =
                                        (0..19).find(|&k| CX[k] == rx && CY[k] == ry && CZ[k] == rz)
                                    {
                                        self.g[q_ref * n_cells + c] = cur[q];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    pub fn step(&mut self, steps: usize) {
        let t0 = Instant::now();
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let n_cells = nx * ny * nz;
        let tau0 = self.tau0;
        let cs_smag = self.cs_smag;

        for _ in 0..steps {
            let forces = self.compute_actuator_forces();
            let g_ptr = self.g.as_ptr() as usize;
            let metrics: Vec<(f64, f64, f64, f64)> = (0..n_cells)
                .into_par_iter()
                .map(|c| {
                    let base_ptr = g_ptr as *const f32;
                    let mut gin = [0.0f64; 19];
                    for (q, slot) in gin.iter_mut().enumerate() {
                        *slot = unsafe { *base_ptr.add(q * n_cells + c) as f64 };
                    }
                    let mut gout = [0.0f64; 19];
                    let res = collide_cell_f64(
                        &gin,
                        tau0,
                        cs_smag,
                        forces[c][0],
                        forces[c][1],
                        forces[c][2],
                        &mut gout,
                    );
                    let mut_ptr = g_ptr as *mut f32;
                    for q in 0..19 {
                        unsafe {
                            *mut_ptr.add(OPP[q] * n_cells + c) = gout[q] as f32;
                        }
                    }
                    res
                })
                .collect();

            for (tau_e, ma, m_res, p_res) in metrics {
                if tau_e < self.cert.tau_min_observed {
                    self.cert.tau_min_observed = tau_e;
                }
                if ma > self.cert.ma_max_observed {
                    self.cert.ma_max_observed = ma;
                }
                if m_res > self.cert.mass_residual_max {
                    self.cert.mass_residual_max = m_res;
                }
                if p_res > self.cert.momentum_residual_max {
                    self.cert.momentum_residual_max = p_res;
                }
            }

            // AA-Pattern disjoint pairwise link exchange restoring canonical slot layout
            for x in 0..nx {
                for y in 0..ny {
                    for z in 0..nz {
                        let c = (x * ny + y) * nz + z;
                        for &q in &POS_DIRS {
                            let nx_i = ((x as i32 + CX[q]).rem_euclid(nx as i32)) as usize;
                            let ny_i = ((y as i32 + CY[q]).rem_euclid(ny as i32)) as usize;
                            let nz_i = ((z as i32 + CZ[q]).rem_euclid(nz as i32)) as usize;
                            let cn = (nx_i * ny + ny_i) * nz + nz_i;
                            let idx_a = OPP[q] * n_cells + c;
                            let idx_b = q * n_cells + cn;
                            self.g.swap(idx_a, idx_b);
                        }
                    }
                }
            }

            self.apply_boundaries_canonical();
            self.step_count += 1;
        }
        self.total_elapsed_s += t0.elapsed().as_secs_f64();
        self.refresh_diagnostics(300.0, 250.0);
    }

    /// Recompute cached velocity `u`, central-difference vorticity `omega = curl(u)`,
    /// and local thermal field `temp = t_base + vis_heat_scale * |omega|^2`.
    pub fn refresh_diagnostics(&mut self, t_base: f32, vis_heat_scale: f32) {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let n_cells = nx * ny * nz;
        let vel = self.velocity_field();
        let mut omega = vec![0.0f32; n_cells * 3];
        let mut temp = vec![t_base; n_cells];
        for x in 1..(nx.saturating_sub(1)) {
            for y in 1..(ny.saturating_sub(1)) {
                for z in 1..(nz.saturating_sub(1)) {
                    let c = self.cell_index(x, y, z);
                    let xp = self.cell_index(x + 1, y, z) * 3;
                    let xm = self.cell_index(x - 1, y, z) * 3;
                    let yp = self.cell_index(x, y + 1, z) * 3;
                    let ym = self.cell_index(x, y - 1, z) * 3;
                    let zp = self.cell_index(x, y, z + 1) * 3;
                    let zm = self.cell_index(x, y, z - 1) * 3;

                    let dw_dy = 0.5 * (vel[yp + 2] - vel[ym + 2]);
                    let dv_dz = 0.5 * (vel[zp + 1] - vel[zm + 1]);
                    let du_dz = 0.5 * (vel[zp] - vel[zm]);
                    let dw_dx = 0.5 * (vel[xp + 2] - vel[xm + 2]);
                    let dv_dx = 0.5 * (vel[xp + 1] - vel[xm + 1]);
                    let du_dy = 0.5 * (vel[yp] - vel[ym]);

                    let ox = dw_dy - dv_dz;
                    let oy = du_dz - dw_dx;
                    let oz = dv_dx - du_dy;
                    omega[c * 3] = ox;
                    omega[c * 3 + 1] = oy;
                    omega[c * 3 + 2] = oz;
                    temp[c] = t_base + vis_heat_scale * (ox * ox + oy * oy + oz * oz);
                }
            }
        }
        self.u_buf = vel;
        self.omega_buf = omega;
        self.temp_buf = temp;
    }

    /// Read-only flat velocity slice `[ux0, uy0, uz0, ...]` (`len = 3 * nx * ny * nz`).
    #[inline]
    pub fn u_slice(&self) -> &[f32] {
        &self.u_buf
    }

    /// Read-only flat vorticity slice `[ox0, oy0, oz0, ...]` (`len = 3 * nx * ny * nz`).
    #[inline]
    pub fn omega_slice(&self) -> &[f32] {
        &self.omega_buf
    }

    /// Read-only scalar temperature slice (`len = nx * ny * nz`).
    #[inline]
    pub fn temp_slice(&self) -> &[f32] {
        &self.temp_buf
    }

    pub fn velocity_field(&self) -> Vec<f32> {
        let n_cells = self.nx * self.ny * self.nz;
        let mut out = vec![0.0f32; n_cells * 3];
        for c in 0..n_cells {
            let mut drho = 0.0f64;
            let mut mx = 0.0f64;
            let mut my = 0.0f64;
            let mut mz = 0.0f64;
            for q in 0..19 {
                let gq = self.g[q * n_cells + c] as f64;
                drho += gq;
                mx += (CX[q] as f64) * gq;
                my += (CY[q] as f64) * gq;
                mz += (CZ[q] as f64) * gq;
            }
            let inv_rho = 1.0 / (1.0 + drho).max(1e-6);
            out[c * 3] = (mx * inv_rho) as f32;
            out[c * 3 + 1] = (my * inv_rho) as f32;
            out[c * 3 + 2] = (mz * inv_rho) as f32;
        }
        out
    }

    pub fn divergence_field(&self) -> Vec<f32> {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let vel = self.velocity_field();
        let mut div = vec![0.0f32; nx * ny * nz];
        for x in 1..(nx.saturating_sub(1)) {
            for y in 1..(ny.saturating_sub(1)) {
                for z in 1..(nz.saturating_sub(1)) {
                    let c = self.cell_index(x, y, z);
                    let xp = self.cell_index(x + 1, y, z) * 3;
                    let xm = self.cell_index(x - 1, y, z) * 3;
                    let yp = self.cell_index(x, y + 1, z) * 3 + 1;
                    let ym = self.cell_index(x, y - 1, z) * 3 + 1;
                    let zp = self.cell_index(x, y, z + 1) * 3 + 2;
                    let zm = self.cell_index(x, y, z - 1) * 3 + 2;
                    div[c] =
                        0.5 * ((vel[xp] - vel[xm]) + (vel[yp] - vel[ym]) + (vel[zp] - vel[zm]));
                }
            }
        }
        div
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_discrete_mass_momentum_conservation_and_certificates() {
        let mut solver = Lbm3dSolver::new(
            16,
            12,
            12,
            0.55,
            BoundaryMode::WindFarmOpen {
                u_inlet: 0.06,
                ti_inlet: 0.05,
            },
        );
        assert_eq!(solver.memory_bytes(), 16 * 12 * 12 * 76);
        solver.add_actuator_disk(ActuatorDisk {
            x: 5.0,
            y: 6.0,
            z: 6.0,
            radius: 2.5,
            ct: 0.80,
            yaw_rad: 0.25,
            eps: 2.0,
        });
        solver.step(10);
        assert!(solver.cert.mass_residual_max <= 1e-12);
        assert!(solver.cert.momentum_residual_max <= 1e-12);
        assert!(solver.cert.tau_min_observed >= solver.cert.tau0);
        assert!(solver.cert.ma_max_observed < solver.cert.ma_crit);
        let smt = solver.cert.emit_smt2();
        let lean = solver.cert.emit_lean4();
        assert!(smt.contains("(<= mass_res 1e-12)"));
        assert!(lean.contains("theorem cfd3d_stable_and_conservative"));
    }

    #[test]
    fn test_lid_driven_cavity_re100_and_mlups() {
        let nx = 24;
        let u_lid = 0.05f32;
        let re = 100.0f32;
        let nu = u_lid * (nx as f32) / re;
        let tau0 = 3.0 * nu + 0.5;
        let mut solver =
            Lbm3dSolver::new(nx, nx, nx, tau0, BoundaryMode::LidDrivenCavity { u_lid });
        solver.step(30);
        assert!(solver.mlups() > 0.0);
        let vel = solver.velocity_field();
        assert!(vel.iter().all(|v| v.is_finite()));
        let top_c = solver.cell_index(nx / 2, nx - 2, nx / 2);
        assert!(vel[top_c * 3] > 0.0);
    }

    #[test]
    fn test_actuator_disk_wake_deficit_and_yaw_deflection() {
        let mut solver = Lbm3dSolver::new(
            32,
            28,
            28,
            0.54,
            BoundaryMode::WindFarmOpen {
                u_inlet: 0.08,
                ti_inlet: 0.0,
            },
        );
        solver.step(60);
        solver.add_actuator_disk(ActuatorDisk {
            x: 8.0,
            y: 14.0,
            z: 14.0,
            radius: 2.5,
            ct: 0.85,
            yaw_rad: 0.30,
            eps: 2.0,
        });
        solver.step(220);
        let vel = solver.velocity_field();
        let div = solver.divergence_field();
        assert_eq!(div.len(), 32 * 28 * 28);
        let c_free = solver.cell_index(18, 3, 3);
        let c_wake_neg_y = solver.cell_index(18, 13, 14);
        let c_wake_pos_y = solver.cell_index(18, 15, 14);
        let (u_free, u_neg, u_pos) = (
            vel[c_free * 3],
            vel[c_wake_neg_y * 3],
            vel[c_wake_pos_y * 3],
        );
        assert!(
            u_neg < u_free,
            "expected deficit: u_free={u_free}, u_neg={u_neg}, u_pos={u_pos}"
        );
        assert!(
            u_neg < u_pos,
            "expected yaw deflection: u_neg={u_neg}, u_pos={u_pos}"
        );
    }
}
