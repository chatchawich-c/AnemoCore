// SPDX-License-Identifier: MIT OR Apache-2.0
//! Caputo Fractional Arrhenius Integrator (`O(M)` Sum-of-Exponentials, `M <= 24`, Zero-Heap Stack)
//! and Simon-Mainardi Mittag-Leffler Lower Bound (Paper 109).
//! Pure `#![no_std]` Zero-Heap arithmetic via `libm`.

use core_nonparam::thermal_logq::arrhenius_rate;
use core_ops::CoreOpsError;

/// Exact Simon–Mainardi uniform lower bound on completely monotone Mittag-Leffler decay `E_alpha(-x)`
/// for `0 < alpha < 1`, `x >= 0`: `1 / (1 + Gamma(1 - alpha) * x) <= E_alpha(-x)`.
/// For `alpha >= 1.0`, returns `exp(-x)`.
#[inline]
pub fn caputo_mittag_leffler_lower_bound(alpha: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    if alpha >= 1.0 {
        return libm::exp(-x);
    }
    if alpha <= 0.0 {
        return 0.0;
    }
    let g1ma = libm::tgamma(1.0 - alpha);
    1.0 / (1.0 + g1ma * x)
}

/// Companion Simon uniform upper bound `E_alpha(-x) <= 1 / (1 + x / Gamma(1 + alpha))`.
#[inline]
pub fn caputo_mittag_leffler_upper_bound(alpha: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    if alpha >= 1.0 {
        return libm::exp(-x);
    }
    if alpha <= 0.0 {
        return 1.0;
    }
    let g1pa = libm::tgamma(1.0 + alpha);
    1.0 / (1.0 + x / g1pa)
}

/// Fixed-capacity `M <= 24` stack Sum-of-Exponentials (SOE) kernel approximating
/// `K_alpha(t) = t^(-alpha) / Gamma(1 - alpha) ~ sum_{m=0}^{M-1} weights[m] * exp(-poles[m] * t)`
/// via geometric log-midpoint quadrature over `[s_min, s_max]` (`O(M)` step cost, Zero-Heap).
#[derive(Clone, Debug)]
pub struct SoeFractionalIntegrator {
    pub alpha: f64,
    pub m_terms: usize,
    pub poles: [f64; 24],
    pub weights: [f64; 24],
    pub hist: [f64; 24],
    pub damage: f64,
}

impl SoeFractionalIntegrator {
    /// Construct SOE quadrature representation of Caputo fractional kernel `(0 < alpha < 1)`
    /// with `1 <= m_terms <= 24` over frequency poles `[s_min, s_max]`.
    pub fn new(alpha: f64, m_terms: usize, s_min: f64, s_max: f64) -> Result<Self, CoreOpsError> {
        if alpha <= 0.0
            || alpha >= 1.0
            || m_terms == 0
            || m_terms > 24
            || s_min <= 0.0
            || s_max <= s_min
        {
            return Err(CoreOpsError::InvalidConfig);
        }
        let mut poles = [0.0f64; 24];
        let mut weights = [0.0f64; 24];
        let g1ma = libm::tgamma(1.0 - alpha);
        let g_alpha = libm::tgamma(alpha);
        // Laplace transform: t^(-alpha)/Gamma(1-alpha) = (1/(Gamma(alpha)*Gamma(1-alpha))) * int_0^inf s^(alpha-1) e^{-s t} ds
        // Substitute u = ln s, ds = e^u du -> weight * s^alpha * d(ln s)
        let norm = 1.0 / (g_alpha * g1ma);
        let u_lo = libm::log(s_min);
        let u_hi = libm::log(s_max);
        let du = (u_hi - u_lo) / (m_terms as f64);

        for m in 0..m_terms {
            let u = u_lo + ((m as f64) + 0.5) * du;
            let s_m = libm::exp(u);
            poles[m] = s_m;
            weights[m] = norm * libm::pow(s_m, alpha) * du;
        }
        Ok(Self {
            alpha,
            m_terms,
            poles,
            weights,
            hist: [0.0f64; 24],
            damage: 0.0,
        })
    }

    /// Evaluate the SOE approximation to `t^(-alpha) / Gamma(1 - alpha)` at `t > 0`.
    #[inline]
    pub fn eval_kernel(&self, t: f64) -> f64 {
        let mut sum = 0.0;
        for m in 0..self.m_terms {
            sum += self.weights[m] * libm::exp(-self.poles[m] * t);
        }
        sum
    }

    /// Advance one time step `dt` under temperature `temp` with pre-exponential factor `a_pref`
    /// and Arrhenius activation scale `c_act` in `O(M)` operations (`Zero-Heap`).
    /// Updates both internal exponential history states and cumulative fractional Arrhenius damage.
    pub fn step_arrhenius(&mut self, dt: f64, temp: f64, a_pref: f64, c_act: f64) -> f64 {
        if dt <= 0.0 {
            return self.damage;
        }
        let rate = a_pref.max(0.0) * arrhenius_rate(temp, c_act);
        let mut frac_rate = 0.0;
        for m in 0..self.m_terms {
            let s = self.poles[m];
            let dec = libm::exp(-s * dt);
            let trap_w = if s * dt > 1e-6 {
                (1.0 - dec) / s
            } else {
                dt * (1.0 - 0.5 * s * dt)
            };
            self.hist[m] = dec * self.hist[m] + rate * trap_w;
            frac_rate += self.weights[m] * self.hist[m];
        }
        self.damage += frac_rate * dt;
        self.damage
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact cancellation-free evaluation of E_alpha(-x) via Pollard's integral representation.
    fn mittag_leffler_exact(alpha: f64, x: f64) -> f64 {
        if x == 0.0 {
            return 1.0;
        }
        let n = 2000usize;
        let pi_a = core::f64::consts::PI * alpha;
        let cos_pa = libm::cos(pi_a);
        let pre = libm::sin(pi_a) / pi_a;
        let half_pi = core::f64::consts::FRAC_PI_2;
        let h = half_pi / (n as f64);
        let mut sum = 0.0;
        for i in 0..=n {
            let theta = (i as f64) * h;
            let w = if i == 0 || i == n {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            };
            let val = if i == n {
                0.0
            } else {
                let y = libm::tan(theta);
                let u = libm::pow(x * y, 1.0 / alpha);
                let denom = 1.0 + libm::sin(2.0 * theta) * cos_pa;
                libm::exp(-u) / denom
            };
            sum += w * val;
        }
        pre * (h / 3.0) * sum
    }

    #[test]
    fn test_mittag_leffler_bounds_and_soe_om_integrator() {
        // 1) Simon uniform sandwich for E_alpha(-x) across x in [0, 3]
        for alpha in [0.35, 0.65, 0.85] {
            for k in 0..16 {
                let x = 0.2 * (k as f64);
                let exact = mittag_leffler_exact(alpha, x);
                let lb = caputo_mittag_leffler_lower_bound(alpha, x);
                let ub = caputo_mittag_leffler_upper_bound(alpha, x);
                assert!(
                    lb <= exact + 1e-6 && exact <= ub + 1e-6,
                    "Mittag-Leffler bound failed at alpha={alpha}, x={x}: lb={lb}, exact={exact}, ub={ub}"
                );
            }
        }

        // 2) O(M) SOE M <= 24 stack kernel accuracy & monotonic fractional damage accumulation
        let mut soe = SoeFractionalIntegrator::new(0.6, 24, 1e-3, 1e3).unwrap();
        let g1ma = libm::tgamma(1.0 - 0.6);
        for t in [0.05, 0.2, 1.0, 4.0] {
            let k_soe = soe.eval_kernel(t);
            let k_exact = libm::pow(t, -0.6) / g1ma;
            let rel = libm::fabs(k_soe - k_exact) / k_exact;
            assert!(
                rel < 0.08,
                "SOE kernel accuracy drifted at t={t}: soe={k_soe}, exact={k_exact}, rel={rel}"
            );
        }

        let mut prev_dmg = 0.0;
        for step in 0..50 {
            let temp = 15.0 + 0.5 * libm::sin(0.2 * (step as f64));
            let dmg = soe.step_arrhenius(0.1, temp, 1e3, 100.0);
            assert!(dmg >= prev_dmg && dmg.is_finite());
            prev_dmg = dmg;
        }
        assert!(prev_dmg > 0.0);
    }
}
