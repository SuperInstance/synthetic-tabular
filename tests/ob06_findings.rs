//! Repro tests for the ob-06 findings against synthetic-tabular
//! (FINDINGS.md of the causal-uq-lab builder, 2026-12-29/30).
//!
//! F8 — `Copula::fit` accepted an all-binary matrix as a numeric
//! Gaussian copula with no warning and no binary mode. The marginals
//! come out exact, but the dependence is attenuated after thresholding:
//! the builder measured a median naive contrast of 0.136 in the
//! synthetic cohorts against 0.258 observed ([measured] by that
//! builder). This crate now *reports* the violation
//! (`Copula::fit_diagnostics`) and can refuse it
//! (`Copula::fit_strict`); it does not gain a binary mode.
//!
//! F9 — README and registry metadata; documentation only, no test.

use synthetic_tabular::{Copula, FitError, Rng};

/// All-binary fixture: five columns on `{0, 1}`, driven by a shared
/// latent factor so the column correlation matrix stays well
/// conditioned. Seeded, so the fixture is identical on every run.
fn all_binary_fixture(n: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut rng = Rng(seed);
    let mut draws: Vec<f64> = Vec::with_capacity(6 * n);
    for _ in 0..6 * n {
        draws.push(rng.normal());
    }
    (0..n)
        .map(|i| {
            let latent = draws[i];
            (0..5)
                .map(|j| {
                    let noise = 0.7 * draws[n + j * n + i];
                    let shift = 0.35 * (j as f64 - 2.0);
                    if latent + noise + shift > 0.0 {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect()
        })
        .collect()
}

/// Continuous fixture: two correlated Gaussian columns.
fn continuous_fixture(n: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut rng = Rng(seed);
    (0..n)
        .map(|_| {
            let z = rng.normal();
            vec![10.0 + 2.0 * z, 5.0 + 0.8 * z + 0.6 * rng.normal()]
        })
        .collect()
}

/// Binomialise a column by rank: the top `share` of the values
/// become 1, the rest 0. This is the marginal-preserving threshold
/// the builder used on the synthetic cohorts.
fn binarize_by_rank(rows: &[Vec<f64>], j: usize, share: f64) -> Vec<f64> {
    let col: Vec<f64> = rows.iter().map(|r| r[j]).collect();
    let mut order: Vec<usize> = (0..col.len()).collect();
    order.sort_by(|a, b| col[*a].partial_cmp(&col[*b]).unwrap());
    let k = (share * col.len() as f64).round() as usize;
    let mut out = vec![0.0; col.len()];
    for &i in order.iter().rev().take(k) {
        out[i] = 1.0;
    }
    out
}

/// Pearson correlation of two binary columns.
fn binary_corr(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let ma = a.iter().sum::<f64>() / n;
    let mb = b.iter().sum::<f64>() / n;
    let cov: f64 = a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum();
    let va: f64 = a.iter().map(|x| (x - ma).powi(2)).sum();
    let vb: f64 = b.iter().map(|y| (y - mb).powi(2)).sum();
    cov / (va.sqrt() * vb.sqrt())
}

/// F8: an all-binary dataset is flagged by the new diagnostics, and
/// the permissive fit is left exactly as it was.
#[test]
fn f08_all_binary_columns_are_flagged_by_fit_diagnostics() {
    let data = all_binary_fixture(209, 42);
    let diagnostics = Copula::fit_diagnostics(&data);

    assert_eq!(diagnostics.columns, 5);
    assert!(diagnostics.all_binary_like(), "all columns are binary-like");
    assert!(diagnostics.has_binary_like());
    assert!(!diagnostics.is_clean());
    assert_eq!(
        diagnostics
            .binary_like_columns
            .iter()
            .map(|c| c.column)
            .collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4]
    );
    assert!(diagnostics
        .binary_like_columns
        .iter()
        .all(|c| c.distinct_values == 2));

    // One warning per flagged column plus one dataset-level warning.
    assert_eq!(diagnostics.warnings.len(), 6);
    assert!(diagnostics
        .warnings
        .iter()
        .any(|w| w.contains("all 5 columns are binary-like")));

    // The permissive fit is unchanged: it still accepts binary data.
    assert!(Copula::fit(&data).is_some());

    // The opt-in strict fit refuses it and names the columns.
    match Copula::fit_strict(&data) {
        Err(FitError::BinaryLikeColumns { columns }) => {
            assert_eq!(columns, vec![0, 1, 2, 3, 4]);
        }
        Err(e) => panic!("unexpected refusal: {e}"),
        Ok(_) => panic!("strict fit accepted an all-binary dataset"),
    }
}

/// F8: a single binary column among continuous ones is still
/// reported, and only that column.
#[test]
fn f08_a_single_binary_column_is_flagged_by_its_index() {
    let mut data = continuous_fixture(500, 11);
    for row in data.iter_mut() {
        row.push(if row[0] > 10.0 { 1.0 } else { 0.0 });
    }
    let diagnostics = Copula::fit_diagnostics(&data);
    assert!(!diagnostics.all_binary_like());
    assert!(diagnostics.has_binary_like());
    assert_eq!(
        diagnostics
            .binary_like_columns
            .iter()
            .map(|c| c.column)
            .collect::<Vec<_>>(),
        vec![2]
    );
}

/// F8: continuous data is not flagged, and the strict fit accepts it.
#[test]
fn f08_continuous_columns_are_not_flagged() {
    let data = continuous_fixture(4000, 7);
    let diagnostics = Copula::fit_diagnostics(&data);
    assert!(diagnostics.is_clean());
    assert!(!diagnostics.has_binary_like());
    assert!(!diagnostics.all_binary_like());
    assert!(diagnostics.warnings.is_empty());
    assert!(Copula::fit_strict(&data).is_ok());
}

/// F8: the diagnostics and the samples are deterministic for a given
/// seed.
#[test]
fn f08_diagnostics_and_samples_are_deterministic() {
    let a = all_binary_fixture(209, 42);
    let b = all_binary_fixture(209, 42);
    assert_eq!(a, b);
    assert_eq!(Copula::fit_diagnostics(&a), Copula::fit_diagnostics(&b));
    let cop = Copula::fit(&a).unwrap();
    assert_eq!(cop.sample(64, 20_251_229), cop.sample(64, 20_251_229));
}

/// F8: the attenuation the builder measured, on a fixture this crate
/// can generate. Thresholding a bivariate Gaussian pair with latent
/// correlation `rho` gives binary columns whose correlation is
/// `(2/pi) * asin(rho)`. The copula fitted to those binary columns
/// reports the *attenuated* correlation as if it were the Gaussian
/// copula correlation.
#[test]
fn f08_binary_marginals_attenuate_the_dependence() {
    const N: usize = 20_000;
    const LATENT: f64 = 0.8;

    let mut rng = Rng(3);
    let latent: Vec<Vec<f64>> = (0..N)
        .map(|_| {
            let z = rng.normal();
            let e = rng.normal();
            vec![z, LATENT * z + (1.0 - LATENT * LATENT).sqrt() * e]
        })
        .collect();
    let binary: Vec<Vec<f64>> = latent
        .iter()
        .map(|r| {
            vec![
                if r[0] > 0.0 { 1.0 } else { 0.0 },
                if r[1] > 0.0 { 1.0 } else { 0.0 },
            ]
        })
        .collect();

    let col0: Vec<f64> = binary.iter().map(|r| r[0]).collect();
    let col1: Vec<f64> = binary.iter().map(|r| r[1]).collect();
    let observed = binary_corr(&col0, &col1);
    let expected = 2.0 * LATENT.asin() / std::f64::consts::PI;
    assert!(
        (observed - expected).abs() < 0.03,
        "observed {observed} against expected {expected}"
    );
    assert!(
        observed < LATENT - 0.15,
        "the attenuation of the binary marginals is not visible: {observed}"
    );

    // The copula reports the attenuated binary correlation as if it
    // were the Gaussian copula correlation.
    let cop = Copula::fit(&binary).unwrap();
    assert!(
        (cop.corr[0][1] - observed).abs() < 1e-9,
        "copula correlation {} against observed {observed}",
        cop.corr[0][1]
    );

    // Thresholding the samples back to binaries attenuates again.
    let synth = cop.sample(N, 5);
    let share0 = col0.iter().filter(|v| **v > 0.0).count() as f64 / N as f64;
    let share1 = col1.iter().filter(|v| **v > 0.0).count() as f64 / N as f64;
    let b0 = binarize_by_rank(&synth, 0, share0);
    let b1 = binarize_by_rank(&synth, 1, share1);
    let resampled = binary_corr(&b0, &b1);
    // The synthetic dependence is roughly half the latent one.
    let expected_resampled = 2.0 * observed.asin() / std::f64::consts::PI;
    assert!(
        (resampled - expected_resampled).abs() < 0.03,
        "resampled {resampled} against expected {expected_resampled}"
    );
    assert!(
        resampled < observed - 0.1,
        "the synthetic dependence is not attenuated: {resampled} against {observed}"
    );
}
