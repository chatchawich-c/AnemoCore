#![allow(clippy::needless_range_loop)]
//! Paper 84b: High-Breakdown Power-Law Chirp RUL Estimator (`#![no_std]` compatible).
//!
//! Models bearing/drivetrain degradation instantaneous frequency progression as
//! `f(t) ~ (T_fail - t)^(-beta)`, transforming `y(t) = f(t)^(-1/beta)` to a linear
//! countdown fit robustly via Theil-Sen (reusing `core_nonparam::theil_sen::fast_theil_sen` under `std`).

/// High-breakdown Chirp Remaining Useful Life estimator.
#[derive(Clone, Copy, Debug)]
pub struct ChirpRulEstimator {
    pub slope: f64,
    pub intercept: f64,
    pub beta: f64,
}

#[cfg(not(feature = "std"))]
fn median_in_place(buf: &mut [f64]) -> f64 {
    let n = buf.len();
    if n == 0 {
        return 0.0;
    }
    for i in 1..n {
        let key = buf[i];
        let mut j = i;
        while j > 0 && buf[j - 1] > key {
            buf[j] = buf[j - 1];
            j -= 1;
        }
        buf[j] = key;
    }
    if n % 2 == 1 {
        buf[n / 2]
    } else {
        0.5 * (buf[n / 2 - 1] + buf[n / 2])
    }
}

#[cfg(not(feature = "std"))]
fn theil_sen_no_std(x: &[f64], y: &[f64]) -> (f64, f64) {
    let n = x.len().min(y.len()).min(32);
    if n < 2 {
        return (0.0, y.first().copied().unwrap_or(0.0));
    }
    let mut slopes = [0.0_f64; 496];
    let mut m = 0usize;
    for i in 0..n {
        for j in (i + 1)..n {
            let dx = x[j] - x[i];
            if libm::fabs(dx) > 1e-12 && m < slopes.len() {
                slopes[m] = (y[j] - y[i]) / dx;
                m += 1;
            }
        }
    }
    let slope = if m == 0 {
        0.0
    } else {
        median_in_place(&mut slopes[..m])
    };
    let mut inter = [0.0_f64; 32];
    for i in 0..n {
        inter[i] = y[i] - slope * x[i];
    }
    let intercept = median_in_place(&mut inter[..n]);
    (slope, intercept)
}

impl ChirpRulEstimator {
    /// Fit robust Theil-Sen chirp trajectory on `(times, freqs)` for power-law exponent `beta > 0`.
    pub fn fit_theil_sen_beta(times: &[f64], freqs: &[f64], beta: f64) -> Self {
        let exp_b = beta.max(1e-6);
        let n = times.len().min(freqs.len());
        if n < 2 {
            return Self {
                slope: 0.0,
                intercept: 0.0,
                beta: exp_b,
            };
        }

        #[cfg(feature = "std")]
        let (slope, intercept) = {
            let mut x_clean = std::vec::Vec::with_capacity(n);
            let mut y_trans = std::vec::Vec::with_capacity(n);
            for i in 0..n {
                if times[i].is_finite() && freqs[i].is_finite() && freqs[i] > 1e-12 {
                    x_clean.push(times[i]);
                    y_trans.push(libm::pow(freqs[i], -1.0 / exp_b));
                }
            }
            core_nonparam::theil_sen::fast_theil_sen(&x_clean, &y_trans)
        };

        #[cfg(not(feature = "std"))]
        let (slope, intercept) = {
            let mut x_buf = [0.0_f64; 32];
            let mut y_buf = [0.0_f64; 32];
            let mut m = 0usize;
            for i in 0..n {
                if m >= 32 {
                    break;
                }
                if times[i].is_finite() && freqs[i].is_finite() && freqs[i] > 1e-12 {
                    x_buf[m] = times[i];
                    y_buf[m] = libm::pow(freqs[i], -1.0 / exp_b);
                    m += 1;
                }
            }
            theil_sen_no_std(&x_buf[..m], &y_buf[..m])
        };

        Self {
            slope,
            intercept,
            beta: exp_b,
        }
    }

    /// Predict remaining useful life at time `t_now`. Returns `0.0` once critical singularity passes.
    #[inline]
    pub fn predict_rul(&self, t_now: f64) -> f64 {
        if !self.slope.is_finite() || !self.intercept.is_finite() || self.slope >= -1e-12 {
            return f64::INFINITY;
        }
        let t_fail = -self.intercept / self.slope;
        (t_fail - t_now).max(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chirp_rul_recovers_singularity_under_outliers() {
        let t_fail = 100.0_f64;
        let beta = 0.5_f64;
        let mut times = [0.0_f64; 20];
        let mut freqs = [0.0_f64; 20];
        for i in 0..20 {
            let t = (i as f64) * 4.0;
            times[i] = t;
            freqs[i] = 10.0 * libm::pow(t_fail - t, -beta);
        }
        // Inject 20% gross outliers
        freqs[3] *= 8.0;
        freqs[11] *= 0.1;

        let est = ChirpRulEstimator::fit_theil_sen_beta(&times, &freqs, beta);
        let rul_at_80 = est.predict_rul(80.0);
        assert!(
            (rul_at_80 - 20.0).abs() < 0.25,
            "expected RUL ~20.0, got {rul_at_80}"
        );
    }
}
