# Changelog

## 0.1.1 — 2026-12-29

Patch release fixing two findings from an outside review of the
published crate (`causal-uq-lab` FINDINGS, 2026-12-29/30). Additive
API only: no public signature changed, no dependency added, no
`unsafe`, MIT.

- **F8 (docs + additive guard) — binary columns are now reported.**
  `Copula::fit` accepts an all-binary matrix as a numeric Gaussian
  copula without a word: the copula reproduces the *latent* Gaussian
  dependence, and thresholding the samples back to two values
  attenuates the dependence that is actually observed. The
  `causal-uq-lab` builder measured a median naive contrast of 0.136
  in the synthetic cohorts against 0.258 observed on an all-binary
  five-column fixture (n = 209 complete cases, 32 cohorts, seed 42)
  — [measured] by that builder, [unverified] here. This release adds
  `Copula::fit_diagnostics`, which reports the columns whose support
  holds exactly two distinct values (`FitDiagnostics`,
  `BinaryLikeColumn`), and `Copula::fit_strict`, which refuses such
  data (`FitError::BinaryLikeColumns`) — opt-in, so nothing existing
  changes. `Copula::fit` keeps its old signature and its old
  behaviour: it still accepts binary data, and its rustdoc now says
  what that means. Binary/categorical copula mode remains fix-later.
- **F9 (docs/metadata) — stale registry text and missing docs
  metadata.** The README claimed "Not yet on crates.io at first push"
  while the crate was published; it now carries the `cargo add`
  install line and points at <https://docs.rs/synthetic-tabular>.
  `Cargo.toml` gains `documentation` and `homepage`, so the registry
  shows a docs.rs link instead of `documentation: None`.

## 0.1.0 — 2026-12-27

Initial release. Zero dependencies, MIT.
