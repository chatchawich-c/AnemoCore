// SPDX-License-Identifier: MIT OR Apache-2.0
//! `#![no_std]` 2D Parabolic Marching Wake & Coupled Aero-Thermal ROM.

use libm::{cos, exp, fmax, fmin, pow, sin, sqrt};

pub const MAX_NY: usize = 128;
pub const MAX_TURBINES: usize = 32;
pub const MAX_STEPS: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParabolicWakeConfig {
    pub u_inf: f64,
    pub i0: f64,
    pub ct0: f64,
    pub rotor_d: f64,
    pub k_w: f64,
    pub k_mix: f64,
    pub ly: f64,
    pub ny: usize,
    pub x_start: f64,
    pub x_end: f64,
    pub nx: usize,
}

impl Default for ParabolicWakeConfig {
    fn default() -> Self {
        Self {
            u_inf: 10.0,
            i0: 0.06,
            ct0: 0.80,
            rotor_d: 120.0,
            k_w: 0.04,
            k_mix: 0.05,
            ly: 600.0,
            ny: 65,
            x_start: 0.0,
            x_end: 2400.0,
            nx: 49,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AeroThermalConfig {
    pub rho_air: f64,
    pub cp0: f64,
    pub p_yaw: f64,
    pub rated_power_w: f64,
    pub eta_mech: f64,
    pub eta_gear: f64,
    pub kappa_turb: f64,
    pub c_b: f64,
    pub c_oil: f64,
    pub r_bo: f64,
    pub a_b: f64,
    pub h0: f64,
    pub h1: f64,
    pub g_cool0: f64,
    pub g_cool1: f64,
    pub t_amb: f64,
    pub t_max: f64,
    pub dt_s: f64,
    pub sub_steps: usize,
}

impl Default for AeroThermalConfig {
    fn default() -> Self {
        Self {
            rho_air: 1.225,
            cp0: 0.48,
            p_yaw: 1.88,
            rated_power_w: 5.0e6,
            eta_mech: 0.035,
            eta_gear: 0.025,
            kappa_turb: 850.0,
            c_b: 4.5e6,
            c_oil: 1.8e7,
            r_bo: 0.0012,
            a_b: 4.0,
            h0: 180.0,
            h1: 65.0,
            g_cool0: 2200.0,
            g_cool1: 550.0,
            t_amb: 25.0,
            t_max: 95.0,
            dt_s: 600.0,
            sub_steps: 10,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AeroThermalState {
    pub t_b: f64,
    pub t_oil: f64,
}

#[inline]
pub fn crespo_hernandez_ieff(
    x: f64,
    xt: &[f64],
    gamma: &[f64],
    derate: &[f64],
    ct0: f64,
    i0: f64,
    d: f64,
) -> (f64, Option<usize>) {
    let mut max_i2 = 0.0;
    let mut win_idx = None;
    let n = xt.len().min(MAX_TURBINES);
    for k in 0..n {
        if x > xt[k] {
            let ct_eff = fmin(
                0.999,
                fmax(0.0, ct0 * (1.0 - derate[k]) * pow(cos(gamma[k]), 3.0)),
            );
            let ak = 0.5 * (1.0 - sqrt(1.0 - ct_eff));
            let xi = fmax((x - xt[k]) / d, 2.0);
            let iw =
                0.73 * pow(fmax(ak, 1e-12), 0.8325) * pow(fmax(i0, 1e-12), 0.0325) * pow(xi, -0.32);
            let iw2 = iw * iw;
            if iw2 > max_i2 {
                max_i2 = iw2;
                win_idx = Some(k);
            }
        }
    }
    (sqrt(i0 * i0 + max_i2), win_idx)
}

#[inline]
pub fn solve_tridiag(n: usize, a: &[f64], b: &[f64], c: &[f64], rhs: &[f64], out: &mut [f64]) {
    if n == 0 {
        return;
    }
    let mut cp = [0.0; MAX_NY];
    let mut dp = [0.0; MAX_NY];
    cp[0] = c[0] / b[0];
    dp[0] = rhs[0] / b[0];
    for i in 1..n {
        let denom = b[i] - a[i] * cp[i - 1];
        cp[i] = if i + 1 < n { c[i] / denom } else { 0.0 };
        dp[i] = (rhs[i] - a[i] * dp[i - 1]) / denom;
    }
    out[n - 1] = dp[n - 1];
    let mut i = n - 1;
    while i > 0 {
        i -= 1;
        out[i] = dp[i] - cp[i] * out[i + 1];
    }
}

#[derive(Clone, Debug)]
pub struct WakeMarchTrace {
    pub u_traj: [[f64; MAX_NY]; MAX_STEPS],
    pub u_eff: [f64; MAX_TURBINES],
    pub i_eff: [f64; MAX_TURBINES],
    pub station_of: [usize; MAX_TURBINES],
    pub ny: usize,
    pub nx: usize,
    pub dy: f64,
    pub dx: f64,
}

fn step_coeffs(
    cfg: &ParabolicWakeConfig,
    x_mid: f64,
    xt: &[f64],
    gamma: &[f64],
    derate: &[f64],
    dy: f64,
    dx: f64,
) -> (f64, f64, f64, f64, f64, f64, f64, f64) {
    let n_t = xt.len().min(MAX_TURBINES);
    let mut c_adv = 0.0;
    let mut x_down_max = 0.0;
    for k in 0..n_t {
        if x_mid > xt[k] {
            let dx_t = x_mid - xt[k];
            if dx_t > x_down_max {
                x_down_max = dx_t;
            }
            let expand = 1.0 + 2.0 * cfg.k_w * (dx_t / cfg.rotor_d);
            let ct_y = cfg.ct0 * (1.0 - derate[k]) * pow(cos(gamma[k]), 2.0) * sin(gamma[k]);
            c_adv += 0.25 * ct_y / (expand * expand);
        }
    }
    let (ieff, _) = crespo_hernandez_ieff(x_mid, xt, gamma, derate, cfg.ct0, cfg.i0, cfg.rotor_d);
    let b_half = 0.5 * cfg.rotor_d + cfg.k_w * x_down_max;
    let alpha = cfg.k_mix * b_half * ieff;
    let eps = 1e-6;
    let sq = sqrt(c_adv * c_adv + eps * eps);
    let cp = 0.5 * (c_adv + sq);
    let cm = 0.5 * (c_adv - sq);
    let dcp = 0.5 * (1.0 + c_adv / sq);
    let dcm = 0.5 * (1.0 - c_adv / sq);
    let l = alpha / (dy * dy) + cp / dy;
    let u = alpha / (dy * dy) - cm / dy;
    let d = -(l + u);
    let half_dx = 0.5 * dx;
    (
        half_dx * l,
        half_dx * d,
        half_dx * u,
        half_dx * (dcp / dy),
        half_dx * (-dcm / dy),
        alpha,
        c_adv,
        ieff,
    )
}

fn dc_adv_dparam(
    cfg: &ParabolicWakeConfig,
    x_mid: f64,
    xt_k: f64,
    g_k: f64,
    d_k: f64,
) -> (f64, f64) {
    if x_mid <= xt_k {
        return (0.0, 0.0);
    }
    let expand = 1.0 + 2.0 * cfg.k_w * ((x_mid - xt_k) / cfg.rotor_d);
    let inv = 0.25 * cfg.ct0 / (expand * expand);
    let cg = cos(g_k);
    let sg = sin(g_k);
    let d_trig = cg * cg * cg - 2.0 * cg * sg * sg;
    (inv * (1.0 - d_k) * d_trig, -inv * cg * cg * sg)
}

#[allow(clippy::too_many_arguments)]
fn dieff_dparam(
    x: f64,
    k: usize,
    xt: &[f64],
    gamma: &[f64],
    derate: &[f64],
    ct0: f64,
    i0: f64,
    d: f64,
) -> (f64, f64) {
    let (ieff, win) = crespo_hernandez_ieff(x, xt, gamma, derate, ct0, i0, d);
    if win != Some(k) || x <= xt[k] {
        return (0.0, 0.0);
    }
    let raw = ct0 * (1.0 - derate[k]) * pow(cos(gamma[k]), 3.0);
    if raw <= 1e-12 || raw >= 0.999 {
        return (0.0, 0.0);
    }
    let s = sqrt(1.0 - raw);
    let ak = 0.5 * (1.0 - s);
    let xi = fmax((x - xt[k]) / d, 2.0);
    let iw = 0.73 * pow(ak, 0.8325) * pow(fmax(i0, 1e-12), 0.0325) * pow(xi, -0.32);
    let diw_da = 0.8325 * iw / ak;
    let da_draw = 0.25 / s;
    let draw_dg = -3.0 * ct0 * (1.0 - derate[k]) * pow(cos(gamma[k]), 2.0) * sin(gamma[k]);
    let draw_dd = -ct0 * pow(cos(gamma[k]), 3.0);
    let scale = (iw / ieff) * diw_da * da_draw;
    (scale * draw_dg, scale * draw_dd)
}

pub fn parabolic_wake_forward(
    cfg: &ParabolicWakeConfig,
    xt: &[f64],
    yt: &[f64],
    gamma: &[f64],
    derate: &[f64],
) -> WakeMarchTrace {
    let ny = cfg.ny.clamp(9, MAX_NY);
    let nx = cfg.nx.clamp(3, MAX_STEPS);
    let n_t = xt.len().min(MAX_TURBINES);
    let dy = 2.0 * cfg.ly / ((ny - 1) as f64);
    let dx = (cfg.x_end - cfg.x_start) / ((nx - 1) as f64);
    let mut tr = WakeMarchTrace {
        u_traj: [[0.0; MAX_NY]; MAX_STEPS],
        u_eff: [cfg.u_inf; MAX_TURBINES],
        i_eff: [cfg.i0; MAX_TURBINES],
        station_of: [0; MAX_TURBINES],
        ny,
        nx,
        dy,
        dx,
    };
    for k in 0..n_t {
        let idx = (((xt[k] - cfg.x_start) / dx) + 0.5) as isize;
        tr.station_of[k] = idx.clamp(0, (nx - 2) as isize) as usize;
    }
    let n_in = ny - 2;
    let r_half = 0.25 * cfg.rotor_d;
    for m in 0..(nx - 1) {
        let mut u_cur = tr.u_traj[m];
        for k in 0..n_t {
            if tr.station_of[k] == m {
                let mut w_sum = 0.0;
                let mut w_arr = [0.0; MAX_NY];
                for (j, w_slot) in w_arr.iter_mut().enumerate().take(ny - 1).skip(1) {
                    let yj = -cfg.ly + (j as f64) * dy;
                    let w = exp(-0.5 * pow((yj - yt[k]) / r_half, 2.0));
                    *w_slot = w;
                    w_sum += w;
                }
                let mut def_avg = 0.0;
                for j in 1..(ny - 1) {
                    def_avg += (w_arr[j] / w_sum) * u_cur[j];
                }
                tr.u_eff[k] = cfg.u_inf * (1.0 - def_avg);
                let (ie, _) =
                    crespo_hernandez_ieff(xt[k], xt, gamma, derate, cfg.ct0, cfg.i0, cfg.rotor_d);
                tr.i_eff[k] = ie;
                let ct_d = fmin(
                    0.999,
                    fmax(0.0, cfg.ct0 * (1.0 - derate[k]) * pow(cos(gamma[k]), 2.0)),
                );
                let add = (1.0 - def_avg) * (1.0 - sqrt(1.0 - ct_d));
                for j in 1..(ny - 1) {
                    u_cur[j] += add * w_arr[j];
                }
            }
        }
        let x_mid = cfg.x_start + ((m as f64) + 0.5) * dx;
        let (hl, hd, hu, _, _, _, _, _) = step_coeffs(cfg, x_mid, xt, gamma, derate, dy, dx);
        let mut a = [0.0; MAX_NY];
        let mut b = [0.0; MAX_NY];
        let mut c = [0.0; MAX_NY];
        let mut rhs = [0.0; MAX_NY];
        for p in 0..n_in {
            let j = p + 1;
            a[p] = -hl;
            b[p] = 1.0 - hd;
            c[p] = -hu;
            rhs[p] = hl * u_cur[j - 1] + (1.0 + hd) * u_cur[j] + hu * u_cur[j + 1];
        }
        let mut sol = [0.0; MAX_NY];
        solve_tridiag(n_in, &a, &b, &c, &rhs, &mut sol);
        tr.u_traj[m + 1][1..(n_in + 1)].copy_from_slice(&sol[..n_in]);
    }
    tr
}

#[allow(clippy::too_many_arguments)]
pub fn parabolic_wake_adjoint(
    cfg: &ParabolicWakeConfig,
    tr: &WakeMarchTrace,
    xt: &[f64],
    yt: &[f64],
    gamma: &[f64],
    derate: &[f64],
    dj_du_eff: &[f64],
    dj_di_eff: &[f64],
    grad_gamma: &mut [f64],
    grad_derate: &mut [f64],
) {
    let n_t = xt.len().min(MAX_TURBINES);
    let n_in = tr.ny - 2;
    let r_half = 0.25 * cfg.rotor_d;
    let mut lam = [0.0; MAX_NY];
    for k in 0..n_t {
        let (dg_i, dd_i) = dieff_dparam(xt[k], k, xt, gamma, derate, cfg.ct0, cfg.i0, cfg.rotor_d);
        for p_idx in 0..n_t {
            let (dg_p, dd_p) = dieff_dparam(
                xt[k],
                p_idx,
                xt,
                gamma,
                derate,
                cfg.ct0,
                cfg.i0,
                cfg.rotor_d,
            );
            grad_gamma[p_idx] += dj_di_eff[k] * dg_p;
            grad_derate[p_idx] += dj_di_eff[k] * dd_p;
        }
        let _ = (dg_i, dd_i);
    }
    let mut m = tr.nx - 1;
    while m > 0 {
        m -= 1;
        let x_mid = cfg.x_start + ((m as f64) + 0.5) * tr.dx;
        let (hl, hd, hu, dhl_dc, dhu_dc, _, _, ieff_mid) =
            step_coeffs(cfg, x_mid, xt, gamma, derate, tr.dy, tr.dx);
        let mut at = [0.0; MAX_NY];
        let mut bt = [0.0; MAX_NY];
        let mut ct = [0.0; MAX_NY];
        let mut rhs = [0.0; MAX_NY];
        for p in 0..n_in {
            at[p] = -hu;
            bt[p] = 1.0 - hd;
            ct[p] = -hl;
            rhs[p] = lam[p + 1];
        }
        let mut psi = [0.0; MAX_NY];
        solve_tridiag(n_in, &at, &bt, &ct, &rhs, &mut psi);

        let mut u_post = tr.u_traj[m];
        for k in 0..n_t {
            if tr.station_of[k] == m {
                let mut w_sum = 0.0;
                let mut w_arr = [0.0; MAX_NY];
                for (j, w_slot) in w_arr.iter_mut().enumerate().take(tr.ny - 1).skip(1) {
                    let yj = -cfg.ly + (j as f64) * tr.dy;
                    let w = exp(-0.5 * pow((yj - yt[k]) / r_half, 2.0));
                    *w_slot = w;
                    w_sum += w;
                }
                let mut def_avg = 0.0;
                for j in 1..(tr.ny - 1) {
                    def_avg += (w_arr[j] / w_sum) * u_post[j];
                }
                let ct_d = fmin(
                    0.999,
                    fmax(0.0, cfg.ct0 * (1.0 - derate[k]) * pow(cos(gamma[k]), 2.0)),
                );
                let add = (1.0 - def_avg) * (1.0 - sqrt(1.0 - ct_d));
                for j in 1..(tr.ny - 1) {
                    u_post[j] += add * w_arr[j];
                }
            }
        }
        let mut x_down_max = 0.0;
        for &xk in xt.iter().take(n_t) {
            if x_mid > xk && (x_mid - xk) > x_down_max {
                x_down_max = x_mid - xk;
            }
        }
        let b_half = 0.5 * cfg.rotor_d + cfg.k_w * x_down_max;
        let dhl_da = 0.5 * tr.dx / (tr.dy * tr.dy);
        for k in 0..n_t {
            let (dc_g, dc_d) = dc_adv_dparam(cfg, x_mid, xt[k], gamma[k], derate[k]);
            let (di_g, di_d) =
                dieff_dparam(x_mid, k, xt, gamma, derate, cfg.ct0, cfg.i0, cfg.rotor_d);
            let da_g = cfg.k_mix * b_half * di_g;
            let da_d = cfg.k_mix * b_half * di_d;
            let _ = ieff_mid;
            let dhl_g = dhl_da * da_g + dhl_dc * dc_g;
            let dhu_g = dhl_da * da_g + dhu_dc * dc_g;
            let dhd_g = -(dhl_g + dhu_g);
            let dhl_dd = dhl_da * da_d + dhl_dc * dc_d;
            let dhu_dd = dhl_da * da_d + dhu_dc * dc_d;
            let dhd_dd = -(dhl_dd + dhu_dd);
            for (p, &psi_p) in psi.iter().enumerate().take(n_in) {
                let j = p + 1;
                let u_sum_p = u_post[j - 1] + tr.u_traj[m + 1][j - 1];
                let u_sum_c = u_post[j] + tr.u_traj[m + 1][j];
                let u_sum_n = u_post[j + 1] + tr.u_traj[m + 1][j + 1];
                grad_gamma[k] += psi_p * (dhl_g * u_sum_p + dhd_g * u_sum_c + dhu_g * u_sum_n);
                grad_derate[k] += psi_p * (dhl_dd * u_sum_p + dhd_dd * u_sum_c + dhu_dd * u_sum_n);
            }
        }
        let mut lam_post = [0.0; MAX_NY];
        for p in 0..n_in {
            let j = p + 1;
            let pm = if p > 0 { psi[p - 1] } else { 0.0 };
            let pp = if p + 1 < n_in { psi[p + 1] } else { 0.0 };
            lam_post[j] = hu * pm + (1.0 + hd) * psi[p] + hl * pp;
        }
        let mut k_rev = n_t;
        while k_rev > 0 {
            k_rev -= 1;
            let k = k_rev;
            if tr.station_of[k] == m {
                let mut w_sum = 0.0;
                let mut w_arr = [0.0; MAX_NY];
                for (j, w_slot) in w_arr.iter_mut().enumerate().take(tr.ny - 1).skip(1) {
                    let yj = -cfg.ly + (j as f64) * tr.dy;
                    let w = exp(-0.5 * pow((yj - yt[k]) / r_half, 2.0));
                    *w_slot = w;
                    w_sum += w;
                }
                let mut phi_lam = 0.0;
                for j in 1..(tr.ny - 1) {
                    phi_lam += w_arr[j] * lam_post[j];
                }
                let def_avg = 1.0 - tr.u_eff[k] / cfg.u_inf;
                let raw = cfg.ct0 * (1.0 - derate[k]) * pow(cos(gamma[k]), 2.0);
                let ct_d = fmin(0.999, fmax(0.0, raw));
                let s = sqrt(1.0 - ct_d);
                let factor = 1.0 - s;
                if raw > 0.0 && raw < 0.999 {
                    let dfac_draw = 0.5 / s;
                    let draw_dg =
                        -2.0 * cfg.ct0 * (1.0 - derate[k]) * cos(gamma[k]) * sin(gamma[k]);
                    let draw_dd = -cfg.ct0 * pow(cos(gamma[k]), 2.0);
                    grad_gamma[k] += phi_lam * (1.0 - def_avg) * dfac_draw * draw_dg;
                    grad_derate[k] += phi_lam * (1.0 - def_avg) * dfac_draw * draw_dd;
                }
                for j in 1..(tr.ny - 1) {
                    let w_norm = w_arr[j] / w_sum;
                    lam_post[j] += -phi_lam * factor * w_norm - cfg.u_inf * dj_du_eff[k] * w_norm;
                }
            }
        }
        lam = lam_post;
    }
}

pub fn aero_thermal_step_with_grad(
    cfg: &AeroThermalConfig,
    st: AeroThermalState,
    u_eff: f64,
    i_eff: f64,
    gamma: f64,
    derate: f64,
) -> (f64, AeroThermalState, [f64; 4], [f64; 4]) {
    let area = 0.25 * core::f64::consts::PI * 120.0 * 120.0;
    let cg = cos(gamma);
    let sg = sin(gamma);
    let p_aero = 0.5 * cfg.rho_air * area * cfg.cp0 * pow(cg, cfg.p_yaw) * pow(u_eff, 3.0);
    let k_s = 20.0 / cfg.rated_power_w;
    let z = k_s * (cfg.rated_power_w - p_aero);
    let p_cap = if z > 30.0 {
        p_aero
    } else if z < -30.0 {
        cfg.rated_power_w
    } else {
        cfg.rated_power_w - libm::log(1.0 + exp(z)) / k_s
    };
    let dp_cap_dp_aero = if z > 30.0 {
        1.0
    } else if z < -30.0 {
        0.0
    } else {
        1.0 / (1.0 + exp(-z))
    };
    let p_out = (1.0 - derate) * p_cap;
    let dp_du = (1.0 - derate) * dp_cap_dp_aero * (3.0 * p_aero / fmax(u_eff, 1e-6));
    let dp_dg = (1.0 - derate) * dp_cap_dp_aero * (-cfg.p_yaw * p_aero * (sg / fmax(cg, 1e-6)));
    let dp_dd = -p_cap;
    let dp = [dp_du, 0.0, dp_dg, dp_dd];

    let q_gen = cfg.eta_mech * p_out + cfg.kappa_turb * i_eff * i_eff * u_eff * u_eff;
    let dq = [
        cfg.eta_mech * dp_du + 2.0 * cfg.kappa_turb * i_eff * i_eff * u_eff,
        2.0 * cfg.kappa_turb * i_eff * u_eff * u_eff,
        cfg.eta_mech * dp_dg,
        cfg.eta_mech * dp_dd,
    ];
    let u08 = pow(fmax(u_eff, 1e-4), 0.8);
    let du08 = 0.8 * pow(fmax(u_eff, 1e-4), -0.2);
    let h_a = (cfg.h0 + cfg.h1 * u08) * cfg.a_b;
    let dh_a = cfg.h1 * du08 * cfg.a_b;
    let g_cool = cfg.g_cool0 + cfg.g_cool1 * u08;
    let dg_cool = cfg.g_cool1 * du08;
    let g_bo = 1.0 / cfg.r_bo;

    let mut tb = st.t_b;
    let mut to = st.t_oil;
    let mut dtb = [0.0; 4];
    let mut dto = [0.0; 4];
    let n_sub = cfg.sub_steps.max(1);
    let h = cfg.dt_s / (n_sub as f64);
    for _ in 0..n_sub {
        let fb = (q_gen - g_bo * (tb - to) - h_a * (tb - cfg.t_amb)) / cfg.c_b;
        let fo = (g_bo * (tb - to) + cfg.eta_gear * p_out - g_cool * (to - cfg.t_amb)) / cfg.c_oil;
        for idx in 0..4 {
            let extra_b = if idx == 0 {
                -dh_a * (tb - cfg.t_amb)
            } else {
                0.0
            };
            let extra_o = if idx == 0 {
                -dg_cool * (to - cfg.t_amb)
            } else {
                0.0
            };
            let dfb = (dq[idx] - g_bo * (dtb[idx] - dto[idx]) - h_a * dtb[idx] + extra_b) / cfg.c_b;
            let dfo = (g_bo * (dtb[idx] - dto[idx]) + cfg.eta_gear * dp[idx] - g_cool * dto[idx]
                + extra_o)
                / cfg.c_oil;
            dtb[idx] += h * dfb;
            dto[idx] += h * dfo;
        }
        tb += h * fb;
        to += h * fo;
    }
    (p_out, AeroThermalState { t_b: tb, t_oil: to }, dp, dtb)
}

#[allow(clippy::too_many_arguments)]
pub fn optimize_yaw_thermal_coupled(
    w_cfg: &ParabolicWakeConfig,
    t_cfg: &AeroThermalConfig,
    xt: &[f64],
    yt: &[f64],
    init_states: &[AeroThermalState],
    gamma: &mut [f64],
    derate: &mut [f64],
    lambda_t: f64,
    gamma_max_rad: f64,
    derate_max: f64,
    iters: usize,
) -> (f64, [f64; MAX_TURBINES]) {
    let n_t = xt.len().min(MAX_TURBINES);
    let mut tb_out = [t_cfg.t_amb; MAX_TURBINES];
    let eval = |g: &[f64],
                d: &[f64],
                tb_buf: &mut [f64; MAX_TURBINES]|
     -> (f64, [f64; MAX_TURBINES], [f64; MAX_TURBINES]) {
        let tr = parabolic_wake_forward(w_cfg, xt, yt, g, d);
        let mut dj_du = [0.0; MAX_TURBINES];
        let mut dj_di = [0.0; MAX_TURBINES];
        let mut gg = [0.0; MAX_TURBINES];
        let mut gd = [0.0; MAX_TURBINES];
        let mut obj = 0.0;
        for k in 0..n_t {
            let (p_k, st_n, dp, dtb) = aero_thermal_step_with_grad(
                t_cfg,
                init_states[k],
                tr.u_eff[k],
                tr.i_eff[k],
                g[k],
                d[k],
            );
            tb_buf[k] = st_n.t_b;
            let excess = fmax(0.0, st_n.t_b - t_cfg.t_max);
            obj += p_k - lambda_t * excess * excess;
            let dpen = -2.0 * lambda_t * excess;
            dj_du[k] = dp[0] + dpen * dtb[0];
            dj_di[k] = dp[1] + dpen * dtb[1];
            gg[k] = dp[2] + dpen * dtb[2];
            gd[k] = dp[3] + dpen * dtb[3];
        }
        parabolic_wake_adjoint(w_cfg, &tr, xt, yt, g, d, &dj_du, &dj_di, &mut gg, &mut gd);
        (obj, gg, gd)
    };
    let (mut cur_obj, mut gg, mut gd) = eval(gamma, derate, &mut tb_out);
    for _ in 0..iters {
        let mut lr_g = 2e-8;
        let mut lr_d = 1e-8;
        let mut accepted = false;
        for _ in 0..12 {
            let mut g_try = [0.0; MAX_TURBINES];
            let mut d_try = [0.0; MAX_TURBINES];
            for k in 0..n_t {
                g_try[k] = (gamma[k] + lr_g * gg[k]).clamp(-gamma_max_rad, gamma_max_rad);
                d_try[k] = (derate[k] + lr_d * gd[k]).clamp(0.0, derate_max);
            }
            let (obj_try, gg_n, gd_n) = eval(&g_try, &d_try, &mut tb_out);
            if obj_try >= cur_obj {
                gamma[..n_t].copy_from_slice(&g_try[..n_t]);
                derate[..n_t].copy_from_slice(&d_try[..n_t]);
                cur_obj = obj_try;
                gg = gg_n;
                gd = gd_n;
                accepted = true;
                break;
            }
            lr_g *= 0.5;
            lr_d *= 0.5;
        }
        if !accepted {
            break;
        }
    }
    let _ = eval(gamma, derate, &mut tb_out);
    (cur_obj, tb_out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use libm::fabs;

    #[test]
    fn test_parabolic_adjoint_matches_finite_difference() {
        let w_cfg = ParabolicWakeConfig {
            ny: 49,
            nx: 33,
            ..ParabolicWakeConfig::default()
        };
        let t_cfg = AeroThermalConfig::default();
        let xt = [200.0, 900.0];
        let yt = [0.0, 15.0];
        let gamma = [0.22, -0.08];
        let derate = [0.05, 0.02];
        let states = [AeroThermalState {
            t_b: 88.0,
            t_oil: 74.0,
        }; 2];
        let lam_t = 2.5e5;

        let eval_obj = |g: &[f64], d: &[f64]| -> f64 {
            let tr = parabolic_wake_forward(&w_cfg, &xt, &yt, g, d);
            let mut tot = 0.0;
            for k in 0..2 {
                let (p_k, st_n, _, _) = aero_thermal_step_with_grad(
                    &t_cfg,
                    states[k],
                    tr.u_eff[k],
                    tr.i_eff[k],
                    g[k],
                    d[k],
                );
                let ex = fmax(0.0, st_n.t_b - t_cfg.t_max);
                tot += p_k - lam_t * ex * ex;
            }
            tot
        };

        let tr = parabolic_wake_forward(&w_cfg, &xt, &yt, &gamma, &derate);
        let mut dj_du = [0.0; MAX_TURBINES];
        let mut dj_di = [0.0; MAX_TURBINES];
        let mut gg = [0.0; MAX_TURBINES];
        let mut gd = [0.0; MAX_TURBINES];
        for k in 0..2 {
            let (_, st_n, dp, dtb) = aero_thermal_step_with_grad(
                &t_cfg,
                states[k],
                tr.u_eff[k],
                tr.i_eff[k],
                gamma[k],
                derate[k],
            );
            let ex = fmax(0.0, st_n.t_b - t_cfg.t_max);
            let dpen = -2.0 * lam_t * ex;
            dj_du[k] = dp[0] + dpen * dtb[0];
            dj_di[k] = dp[1] + dpen * dtb[1];
            gg[k] = dp[2] + dpen * dtb[2];
            gd[k] = dp[3] + dpen * dtb[3];
        }
        parabolic_wake_adjoint(
            &w_cfg, &tr, &xt, &yt, &gamma, &derate, &dj_du, &dj_di, &mut gg, &mut gd,
        );

        let eps = 1e-6;
        for k in 0..2 {
            let mut gp = gamma;
            let mut gm = gamma;
            gp[k] += eps;
            gm[k] -= eps;
            let fd_g = (eval_obj(&gp, &derate) - eval_obj(&gm, &derate)) / (2.0 * eps);
            let rel_g = fabs(gg[k] - fd_g) / fmax(fabs(fd_g), 1.0);
            assert!(
                rel_g < 1e-6,
                "gamma[{k}] adjoint={} fd={} rel={rel_g}",
                gg[k],
                fd_g
            );

            let mut dp_v = derate;
            let mut dm_v = derate;
            dp_v[k] += eps;
            dm_v[k] -= eps;
            let fd_d = (eval_obj(&gamma, &dp_v) - eval_obj(&gamma, &dm_v)) / (2.0 * eps);
            let rel_d = fabs(gd[k] - fd_d) / fmax(fabs(fd_d), 1.0);
            assert!(
                rel_d < 1e-6,
                "derate[{k}] adjoint={} fd={} rel={rel_d}",
                gd[k],
                fd_d
            );
        }
    }

    #[test]
    fn test_joint_yaw_thermal_optimization_improves_objective() {
        let w_cfg = ParabolicWakeConfig {
            u_inf: 11.5,
            ny: 49,
            nx: 33,
            ..ParabolicWakeConfig::default()
        };
        let t_cfg = AeroThermalConfig {
            t_max: 88.0,
            ..AeroThermalConfig::default()
        };
        let xt = [200.0, 920.0];
        let yt = [0.0, 0.0];
        let states = [AeroThermalState {
            t_b: 87.5,
            t_oil: 76.0,
        }; 2];
        let mut gamma = [0.02, 0.0];
        let mut derate = [0.0, 0.0];
        let (obj0, tb0) = optimize_yaw_thermal_coupled(
            &w_cfg,
            &t_cfg,
            &xt,
            &yt,
            &states,
            &mut gamma,
            &mut derate,
            5e5,
            0.45,
            0.5,
            0,
        );
        let (obj1, tb1) = optimize_yaw_thermal_coupled(
            &w_cfg,
            &t_cfg,
            &xt,
            &yt,
            &states,
            &mut gamma,
            &mut derate,
            5e5,
            0.45,
            0.5,
            40,
        );
        assert!(obj1 > obj0);
        assert!(tb1[0] <= tb0[0]);
    }
}
