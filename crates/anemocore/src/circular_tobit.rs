#![allow(clippy::needless_range_loop)]
//! Paper 79: Circular-Harmonic Doubly-Censored Tobit Power Curve Model (#![no_std], Zero-Heap).
//!
//! Uses Olsen's concave reparameterization `(gamma = beta / sigma, tau = 1 / sigma)`
//! with `core_ops::math_special::{inv_mills_ratio, cholesky_small, cholesky_solve_small}`.

use core::f64::consts::{PI, SQRT_2};
use core_ops::math_special::{cholesky_small, cholesky_solve_small, inv_mills_ratio};

const DIM: usize = 5;
const PARAMS: usize = 6; // gamma[0..5], tau

#[inline]
fn norm_cdf(z: f64) -> f64 {
    0.5 * libm::erfc(-z / SQRT_2)
}

#[inline]
fn norm_pdf(z: f64) -> f64 {
    libm::exp(-0.5 * z * z) / libm::sqrt(2.0 * PI)
}

/// Doubly-censored Circular-Harmonic Tobit model bounded strictly in `[lower, upper]`.
#[derive(Clone, Copy, Debug)]
pub struct CircularTobitModel {
    pub gamma: [f64; DIM],
    pub tau: f64,
    pub lower: f64,
    pub upper: f64,
}

impl CircularTobitModel {
    /// Periodic circular Fourier basis `[1, cos(theta), sin(theta), cos(2*theta), sin(2*theta)]`.
    #[inline]
    pub fn circular_basis(theta: f64) -> [f64; DIM] {
        [
            1.0,
            libm::cos(theta),
            libm::sin(theta),
            libm::cos(2.0 * theta),
            libm::sin(2.0 * theta),
        ]
    }

    /// Evaluate latent mean `mu(theta) = x(theta)^T (gamma / tau)`.
    #[inline]
    pub fn latent_mean(&self, theta: f64) -> f64 {
        let x = Self::circular_basis(theta);
        let mut z = 0.0_f64;
        for j in 0..DIM {
            z += x[j] * self.gamma[j];
        }
        z / self.tau.max(1e-12)
    }

    /// Fit via damped Olsen Newton-Raphson maximizing the strictly concave censored likelihood.
    pub fn fit_olsen_nr(
        thetas: &[f64],
        ys: &[f64],
        lower: f64,
        upper: f64,
        max_iter: usize,
    ) -> Self {
        let n = thetas.len().min(ys.len());
        let span = (upper - lower).max(1.0);
        let mid = 0.5 * (lower + upper);
        let mut tau = 2.0 / span;
        let mut gamma = [mid * tau, 0.0, 0.0, 0.0, 0.0];

        if n == 0 || upper <= lower {
            return Self {
                gamma,
                tau,
                lower,
                upper,
            };
        }

        let eval_obj = |g: &[f64; DIM], t: f64| -> f64 {
            let mut ll = 0.0_f64;
            for i in 0..n {
                let x = Self::circular_basis(thetas[i]);
                let mut z = 0.0_f64;
                for j in 0..DIM {
                    z += x[j] * g[j];
                }
                let y = ys[i];
                if y <= lower + 1e-12 {
                    let a = t * lower - z;
                    ll += libm::log(norm_cdf(a).max(1e-300));
                } else if y >= upper - 1e-12 {
                    let b = z - t * upper;
                    ll += libm::log(norm_cdf(b).max(1e-300));
                } else {
                    let r = t * y - z;
                    ll += libm::log(t) - 0.5 * r * r;
                }
            }
            ll
        };

        let mut cur_ll = eval_obj(&gamma, tau);

        for _ in 0..max_iter.max(1) {
            let mut grad = [0.0_f64; PARAMS];
            let mut neg_h = [0.0_f64; PARAMS * PARAMS];

            for i in 0..n {
                let x = Self::circular_basis(thetas[i]);
                let mut z = 0.0_f64;
                for j in 0..DIM {
                    z += x[j] * gamma[j];
                }
                let y = ys[i];
                if y <= lower + 1e-12 {
                    let a = tau * lower - z;
                    let lam = inv_mills_ratio(a);
                    let w = (lam * (a + lam)).clamp(1e-8, 1e6);
                    for j in 0..DIM {
                        grad[j] -= lam * x[j];
                        for k in 0..DIM {
                            neg_h[j * PARAMS + k] += w * x[j] * x[k];
                        }
                        neg_h[j * PARAMS + DIM] -= w * lower * x[j];
                        neg_h[DIM * PARAMS + j] -= w * lower * x[j];
                    }
                    grad[DIM] += lam * lower;
                    neg_h[DIM * PARAMS + DIM] += w * lower * lower;
                } else if y >= upper - 1e-12 {
                    let b = z - tau * upper;
                    let lam = inv_mills_ratio(b);
                    let w = (lam * (b + lam)).clamp(1e-8, 1e6);
                    for j in 0..DIM {
                        grad[j] += lam * x[j];
                        for k in 0..DIM {
                            neg_h[j * PARAMS + k] += w * x[j] * x[k];
                        }
                        neg_h[j * PARAMS + DIM] -= w * upper * x[j];
                        neg_h[DIM * PARAMS + j] -= w * upper * x[j];
                    }
                    grad[DIM] -= lam * upper;
                    neg_h[DIM * PARAMS + DIM] += w * upper * upper;
                } else {
                    let r = tau * y - z;
                    for j in 0..DIM {
                        grad[j] += r * x[j];
                        for k in 0..DIM {
                            neg_h[j * PARAMS + k] += x[j] * x[k];
                        }
                        neg_h[j * PARAMS + DIM] -= y * x[j];
                        neg_h[DIM * PARAMS + j] -= y * x[j];
                    }
                    grad[DIM] += (1.0 / tau) - r * y;
                    neg_h[DIM * PARAMS + DIM] += 1.0 / (tau * tau) + y * y;
                }
            }

            // Ridge damping for conditioning
            for j in 0..PARAMS {
                neg_h[j * PARAMS + j] += 1e-6;
            }
            let mut step = [0.0_f64; PARAMS];
            if cholesky_small(&mut neg_h, PARAMS).is_err()
                || cholesky_solve_small(&neg_h, &grad, &mut step, PARAMS).is_err()
            {
                break;
            }

            let step_norm2: f64 = step.iter().map(|&s| s * s).sum();
            if step_norm2 < 1e-18 {
                break;
            }

            let mut alpha = 1.0_f64;
            let mut accepted = false;
            for _ in 0..16 {
                let cand_tau = tau + alpha * step[DIM];
                if cand_tau > 1e-4 && cand_tau.is_finite() {
                    let mut cand_g = gamma;
                    for j in 0..DIM {
                        cand_g[j] += alpha * step[j];
                    }
                    let cand_ll = eval_obj(&cand_g, cand_tau);
                    if cand_ll.is_finite() && cand_ll >= cur_ll - 1e-12 {
                        gamma = cand_g;
                        tau = cand_tau;
                        cur_ll = cand_ll;
                        accepted = true;
                        break;
                    }
                }
                alpha *= 0.5;
            }
            if !accepted {
                break;
            }
        }

        Self {
            gamma,
            tau,
            lower,
            upper,
        }
    }

    /// Closed-form doubly-censored expected power `E[clip(Y*, L, U) | theta]` guaranteed in `[L, U]`.
    pub fn expected_power_bounded(&self, theta: f64) -> f64 {
        let sigma = 1.0 / self.tau.max(1e-12);
        let mu = self.latent_mean(theta);
        let a = (self.lower - mu) / sigma;
        let b = (self.upper - mu) / sigma;
        let phi_a = norm_cdf(a);
        let phi_b = norm_cdf(b);
        let pdf_a = norm_pdf(a);
        let pdf_b = norm_pdf(b);
        let exp_val = self.lower * phi_a
            + self.upper * (1.0 - phi_b)
            + mu * (phi_b - phi_a)
            + sigma * (pdf_a - pdf_b);
        exp_val.clamp(self.lower, self.upper)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn circular_tobit_zero_boundary_violation_and_2pi_continuity() {
        let lower = 0.0_f64;
        let upper = 1.0_f64;
        let n = 72usize;
        let mut thetas = [0.0_f64; 72];
        let mut ys = [0.0_f64; 72];
        for i in 0..n {
            let th = 2.0 * PI * (i as f64) / (n as f64);
            thetas[i] = th;
            let raw = 0.5 + 0.65 * libm::cos(th - 0.4) + 0.1 * libm::sin(2.0 * th);
            ys[i] = raw.clamp(lower, upper);
        }

        let model = CircularTobitModel::fit_olsen_nr(&thetas, &ys, lower, upper, 25);
        assert!(model.tau > 0.0 && model.tau.is_finite());

        // Check 0.00% boundary violation across dense sweep
        for k in 0..360 {
            let th = 2.0 * PI * (k as f64) / 360.0;
            let p = model.expected_power_bounded(th);
            assert!(
                p >= lower && p <= upper && p.is_finite(),
                "boundary violation at theta={th}: p={p}"
            );
        }

        // Check exact 2*pi periodicity across 0 / 2*pi cut
        let p0 = model.expected_power_bounded(0.0);
        let p2pi = model.expected_power_bounded(2.0 * PI - 1e-12);
        assert!(
            (p0 - p2pi).abs() < 1e-10,
            "2pi discontinuity: p0={p0}, p2pi={p2pi}"
        );
    }
}
