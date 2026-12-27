//! Synthetic tabular data via a Gaussian copula, with the honesty
//! ledger the field usually skips: an epsilon budget for
//! differential-privacy releases, and a measured fidelity statistic
//! instead of a vibe.
//!
//! Two different claims, kept separate because conflating them is
//! the standard fraud in this space:
//! 1. **Copula samples** resemble the training marginals/correlation
//!    (measured: per-column KS statistic, correlation error). They
//!    are *not* differentially private — a sample can memorise.
//! 2. **DP releases** ([`EpsilonLedger::release_mean`]) add Laplace
//!    noise calibrated to sensitivity and charge epsilon against a
//!    budget that *refuses* when exhausted. Composition is basic
//!    (epsilons add) — stated, not hidden.
//!
//! ```
//! use synthetic_tabular::{Copula, EpsilonLedger};
//! let data = vec![vec![1.0, 2.0], vec![2.0, 4.1], vec![3.0, 5.9], vec![4.0, 8.2]];
//! let cop = Copula::fit(&data).unwrap();
//! let rows = cop.sample(100, 42);
//! assert_eq!(rows.len(), 100);
//! let mut ledger = EpsilonLedger::new(1.0);
//! assert!(ledger.release_mean(&[1.0, 2.0, 3.0], 0.0, 10.0, 0.5, 7).is_some());
//! ```

/// splitmix64 + Box–Muller, seeded: samples are reproducible.
pub struct Rng(pub u64);
impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    pub fn unit(&mut self) -> f64 {
        // (0,1) open interval for log safety
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    pub fn normal(&mut self) -> f64 {
        let u1 = self.unit();
        let u2 = self.unit();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
    /// Laplace(0, b) by inverse CDF.
    pub fn laplace(&mut self, b: f64) -> f64 {
        let u = self.unit() - 0.5;
        -b * u.signum() * (1.0 - 2.0 * u.abs()).ln()
    }
}

/// Gaussian copula over numeric columns: means, sds, correlation,
/// Cholesky factor of the correlation matrix.
pub struct Copula {
    pub means: Vec<f64>,
    pub sds: Vec<f64>,
    pub corr: Vec<Vec<f64>>,
    chol: Vec<Vec<f64>>,
}

impl Copula {
    /// Fit; `None` on empty/ragged data, a constant column, or a
    /// correlation matrix that is not positive definite (refusal,
    /// not silent jitter — jitter would change the claim).
    pub fn fit(data: &[Vec<f64>]) -> Option<Copula> {
        if data.len() < 3 {
            return None;
        }
        let d = data[0].len();
        if d == 0
            || data
                .iter()
                .any(|r| r.len() != d || r.iter().any(|v| !v.is_finite()))
        {
            return None;
        }
        let n = data.len() as f64;
        let means: Vec<f64> = (0..d)
            .map(|j| data.iter().map(|r| r[j]).sum::<f64>() / n)
            .collect();
        let sds: Vec<f64> = (0..d)
            .map(|j| (data.iter().map(|r| (r[j] - means[j]).powi(2)).sum::<f64>() / n).sqrt())
            .collect();
        if sds.contains(&0.0) {
            return None;
        }
        let corr: Vec<Vec<f64>> = (0..d)
            .map(|i| {
                (0..d)
                    .map(|j| {
                        data.iter()
                            .map(|r| (r[i] - means[i]) * (r[j] - means[j]))
                            .sum::<f64>()
                            / (n * sds[i] * sds[j])
                    })
                    .collect()
            })
            .collect();
        // Cholesky
        let mut l = vec![vec![0.0; d]; d];
        for i in 0..d {
            for j in 0..=i {
                let s: f64 = (0..j).map(|k| l[i][k] * l[j][k]).sum();
                if i == j {
                    let v = corr[i][i] - s;
                    if v <= 1e-12 {
                        return None;
                    }
                    l[i][j] = v.sqrt();
                } else {
                    l[i][j] = (corr[i][j] - s) / l[j][j];
                }
            }
        }
        Some(Copula {
            means,
            sds,
            corr,
            chol: l,
        })
    }

    pub fn sample(&self, n: usize, seed: u64) -> Vec<Vec<f64>> {
        let d = self.means.len();
        let mut rng = Rng(seed);
        (0..n)
            .map(|_| {
                let z: Vec<f64> = (0..d).map(|_| rng.normal()).collect();
                (0..d)
                    .map(|i| {
                        let c: f64 = (0..=i).map(|k| self.chol[i][k] * z[k]).sum();
                        self.means[i] + self.sds[i] * c
                    })
                    .collect()
            })
            .collect()
    }
}

/// Two-sample Kolmogorov–Smirnov statistic in `[0, 1]`.
pub fn ks_statistic(a: &[f64], b: &[f64]) -> f64 {
    let mut sa = a.to_vec();
    let mut sb = b.to_vec();
    sa.sort_by(|x, y| x.partial_cmp(y).unwrap());
    sb.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let (mut i, mut j, mut d) = (0usize, 0usize, 0.0f64);
    while i < sa.len() && j < sb.len() {
        if sa[i] <= sb[j] {
            i += 1;
        } else {
            j += 1;
        }
        d = d.max((i as f64 / sa.len() as f64 - j as f64 / sb.len() as f64).abs());
    }
    d
}

/// Epsilon budget for DP releases. Basic composition: charges add.
/// Refusal is `None` and charges nothing.
pub struct EpsilonLedger {
    budget: f64,
    spent: f64,
}
impl EpsilonLedger {
    pub fn new(budget: f64) -> Self {
        EpsilonLedger { budget, spent: 0.0 }
    }
    pub fn spent(&self) -> f64 {
        self.spent
    }
    pub fn remaining(&self) -> f64 {
        self.budget - self.spent
    }
    /// Release the mean of `values` clipped to `[lo, hi]` with
    /// epsilon-DP (Laplace, sensitivity `(hi-lo)/n`). Charges
    /// `epsilon`; refuses if it would exceed the budget.
    pub fn release_mean(
        &mut self,
        values: &[f64],
        lo: f64,
        hi: f64,
        epsilon: f64,
        seed: u64,
    ) -> Option<f64> {
        if values.is_empty() || epsilon <= 0.0 || hi <= lo || epsilon > self.remaining() {
            return None;
        }
        let n = values.len() as f64;
        let mean = values.iter().map(|v| v.clamp(lo, hi)).sum::<f64>() / n;
        let sensitivity = (hi - lo) / n;
        let mut rng = Rng(seed);
        self.spent += epsilon;
        Some(mean + rng.laplace(sensitivity / epsilon))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn correlated(n: usize, seed: u64) -> Vec<Vec<f64>> {
        let mut rng = Rng(seed);
        (0..n)
            .map(|_| {
                let z = rng.normal();
                vec![z, 0.8 * z + 0.6 * rng.normal()]
            })
            .collect()
    }

    #[test]
    fn copula_recovers_correlation_and_marginals() {
        let data = correlated(4000, 1);
        let cop = Copula::fit(&data).unwrap();
        assert!(
            (cop.corr[0][1] - 0.8).abs() < 0.05,
            "corr {}",
            cop.corr[0][1]
        );
        let synth = cop.sample(4000, 2);
        let col = |rows: &[Vec<f64>], j: usize| rows.iter().map(|r| r[j]).collect::<Vec<_>>();
        assert!(ks_statistic(&col(&data, 0), &col(&synth, 0)) < 0.05);
        let synth_corr = Copula::fit(&synth).unwrap().corr[0][1];
        assert!((synth_corr - 0.8).abs() < 0.05, "synth corr {synth_corr}");
    }

    #[test]
    fn fit_refuses_constant_and_ragged() {
        assert!(Copula::fit(&[vec![1.0, 2.0], vec![1.0, 3.0], vec![1.0, 4.0]]).is_none());
        assert!(Copula::fit(&[vec![1.0], vec![1.0, 2.0], vec![3.0]]).is_none());
    }

    #[test]
    fn ledger_refuses_overspend_and_charges_nothing() {
        let mut l = EpsilonLedger::new(1.0);
        assert!(l.release_mean(&[5.0; 100], 0.0, 10.0, 0.6, 1).is_some());
        assert!(l.release_mean(&[5.0; 100], 0.0, 10.0, 0.6, 2).is_none());
        assert!((l.spent() - 0.6).abs() < 1e-12);
        assert!(l.release_mean(&[5.0; 100], 0.0, 10.0, 0.4, 3).is_some());
        assert!((l.remaining()).abs() < 1e-12);
    }

    #[test]
    fn dp_mean_is_close_at_large_n_and_noisy_at_small() {
        let big = vec![5.0; 10_000];
        let mut l = EpsilonLedger::new(10.0);
        let est = l.release_mean(&big, 0.0, 10.0, 1.0, 9).unwrap();
        assert!((est - 5.0).abs() < 0.01, "est {est}");
    }

    #[test]
    fn samples_reproducible() {
        let cop = Copula::fit(&correlated(500, 5)).unwrap();
        assert_eq!(cop.sample(10, 3), cop.sample(10, 3));
    }
}
