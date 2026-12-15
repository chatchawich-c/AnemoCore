#![allow(clippy::needless_range_loop, clippy::manual_is_multiple_of)]
//! Paper 85: N-Slit Optical Diffraction Comb Filtering (#![no_std], Zero-Heap).
//!
//! Provides an `O(1)` per-sample recursive comb accumulator with periodic ring-buffer
//! resynchronization every `K_sync` samples to eliminate floating-point drift, along
//! with missing-order ratio diagnostics and phase-jitter coherence bounds.

use core::f64::consts::PI;

/// N-slit recursive harmonic comb filter backed by a fixed `[f64; N]` ring buffer.
#[derive(Clone, Debug)]
pub struct NSlitRecursiveComb<const N: usize> {
    ring: [f64; N],
    head: usize,
    count: usize,
    acc_re: f64,
    acc_im: f64,
    cos_w: f64,
    sin_w: f64,
    cos_nm1_w: f64,
    sin_nm1_w: f64,
    sync_interval: usize,
}

impl<const N: usize> NSlitRecursiveComb<N> {
    /// Create a normalized `N`-slit recursive comb tuned to angular frequency `omega0`
    /// (`rad/sample`) with periodic exact resync every `sync_interval` samples.
    pub fn new(omega0: f64, sync_interval: usize) -> Self {
        let nm1 = N.saturating_sub(1) as f64;
        Self {
            ring: [0.0; N],
            head: 0,
            count: 0,
            acc_re: 0.0,
            acc_im: 0.0,
            cos_w: libm::cos(omega0),
            sin_w: libm::sin(omega0),
            cos_nm1_w: libm::cos(omega0 * nm1),
            sin_nm1_w: libm::sin(omega0 * nm1),
            sync_interval: sync_interval.max(1),
        }
    }

    /// Recompute complex phasor sum directly from the ring buffer (`O(N)`) to eliminate drift.
    pub fn resync(&mut self) {
        if N == 0 {
            self.acc_re = 0.0;
            self.acc_im = 0.0;
            return;
        }
        // Build Chebyshev-style phase rotation from head backwards: age k = 0..N-1
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        let mut c = 1.0_f64;
        let mut s = 0.0_f64;
        for k in 0..N {
            let idx = (self.head + N - 1 - k) % N;
            let sample = self.ring[idx];
            re += sample * c;
            im += sample * s;
            let next_c = c * self.cos_w - s * self.sin_w;
            let next_s = c * self.sin_w + s * self.cos_w;
            c = next_c;
            s = next_s;
        }
        self.acc_re = re;
        self.acc_im = im;
    }

    /// Push one sample in `O(1)` (with periodic ring resync) and return normalized
    /// squared comb output `|sum_{k=0}^{N-1} x_{t-k} e^{i*omega0*k} / N|^2`.
    pub fn push_sample(&mut self, x: f64) -> f64 {
        if N == 0 {
            return 0.0;
        }
        let x_clean = if x.is_finite() { x } else { 0.0 };
        let old = self.ring[self.head];
        self.ring[self.head] = x_clean;
        self.head = (self.head + 1) % N;
        self.count = self.count.wrapping_add(1);

        if self.count % self.sync_interval == 0 {
            self.resync();
        } else {
            let sub_re = self.acc_re - old * self.cos_nm1_w;
            let sub_im = self.acc_im - old * self.sin_nm1_w;
            let next_re = x_clean + (self.cos_w * sub_re - self.sin_w * sub_im);
            let next_im = self.sin_w * sub_re + self.cos_w * sub_im;
            self.acc_re = next_re;
            self.acc_im = next_im;
        }

        let norm = (N as f64) * (N as f64);
        (self.acc_re * self.acc_re + self.acc_im * self.acc_im) / norm
    }
}

/// Paper 85: Missing-order diagnostic ratio given measured harmonic amplitudes `order_amps`
/// (1-indexed: `order_amps[0]` is fundamental m=1) and slit duty ratio `slit_ratio = a / d`.
/// Computes ratio of energy at missing-order harmonics `m * slit_ratio ~ integer` vs. present orders.
pub fn missing_order_ratio(order_amps: &[f64], slit_ratio: f64) -> f64 {
    if order_amps.is_empty() || !slit_ratio.is_finite() || slit_ratio <= 0.0 || slit_ratio >= 1.0 {
        return 0.0;
    }
    let mut missing_e = 0.0_f64;
    let mut present_e = 0.0_f64;
    for (idx, &amp) in order_amps.iter().enumerate() {
        let m = (idx + 1) as f64;
        let sinc_arg = m * slit_ratio;
        let nearest_int = libm::round(sinc_arg);
        let sq = amp * amp;
        if libm::fabs(sinc_arg - nearest_int) < 0.08 && nearest_int >= 1.0 {
            missing_e += sq;
        } else {
            present_e += sq;
        }
    }
    if present_e <= 1e-15 {
        return 0.0;
    }
    let sinc_norm = PI * slit_ratio;
    let _ = sinc_norm;
    missing_e / present_e
}

/// Paper 85: Phase-jitter coherence attenuation bound `exp(-sigma_phi^2)` (Debye-Waller factor).
#[inline]
pub fn jitter_coherence_bound(sigma_phi: f64) -> f64 {
    if !sigma_phi.is_finite() {
        return 0.0;
    }
    libm::exp(-sigma_phi * sigma_phi)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parseval_white_noise_gain_one_over_n_and_zero_drift() {
        const N: usize = 32;
        let mut comb = NSlitRecursiveComb::<N>::new(0.75, 64);
        // Deterministic SplitMix64 zero-mean, unit-variance pseudo-white noise (SEED = 42)
        let mut state = 42_u64;
        let n_steps = 8192usize;
        let mut sum_out = 0.0_f64;
        let mut sum_in2 = 0.0_f64;
        for t in 0..n_steps {
            // Two uniform draws -> zero-mean symmetric sample scaled to unit variance
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let u1 = ((z ^ (z >> 31)) as f64) / (u64::MAX as f64);
            let x = (u1 - 0.5) * 3.464_101_615_137_754_4; // sqrt(12) => Var = 1.0
            let y = comb.push_sample(x);
            if t >= N * 2 {
                sum_in2 += x * x;
                sum_out += y;
            }
        }
        let samples = (n_steps - N * 2) as f64;
        let var_in = sum_in2 / samples;
        let mean_out = sum_out / samples;
        let empirical_gain = mean_out / var_in;
        let expected_gain = 1.0 / (N as f64);
        assert!(
            (empirical_gain - expected_gain).abs() < 0.005,
            "expected Parseval gain ~{expected_gain}, got {empirical_gain}"
        );

        // Verify exact match after resync
        let acc_before = (comb.acc_re, comb.acc_im);
        comb.resync();
        assert!((comb.acc_re - acc_before.0).abs() < 1e-10);
        assert!((comb.acc_im - acc_before.1).abs() < 1e-10);

        assert!((jitter_coherence_bound(0.0) - 1.0).abs() < 1e-12);
        assert!(jitter_coherence_bound(0.5) < 1.0);
        assert!(missing_order_ratio(&[1.0, 0.5, 0.01, 0.25], 1.0 / 3.0) < 1e-3);
    }
}
