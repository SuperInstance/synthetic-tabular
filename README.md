# synthetic-tabular

**Gaussian-copula synthetic data with a DP epsilon ledger.** Zero dependencies, MIT, edition 2021.

## Install

```bash
cargo add synthetic-tabular
```

Three claims kept separate, because conflating them is the standard fraud in this space: (1) copula samples resemble training marginals/correlation — measured with KS statistics, *not* differentially private; (2) `EpsilonLedger::release_mean` is epsilon-DP (Laplace, clipped sensitivity) charged against a budget that refuses when exhausted; (3) the copula assumes *continuous* marginals — binary columns are reported by `Copula::fit_diagnostics` instead of being silently accepted (see below).

API docs: <https://docs.rs/synthetic-tabular>.

## Why this exists (documented absence)

TRENDING-SCOUT #29 (2026-12-27): Python SDV/MostlyAI class; Rust `synthetic-data` top hit 536 downloads alpha. Name `synthetic-tabular` 404 crates.io + GitHub 2026-12-27. The differentiator is the honesty ledger, not another sampler.

## Use

```rust
use synthetic_tabular::{Copula, EpsilonLedger};
let cop = Copula::fit(&data).unwrap();       // None = refusal, not jitter
let rows = cop.sample(1000, 42);             // reproducible, NOT DP
let mut ledger = EpsilonLedger::new(1.0);
let mean = ledger.release_mean(&col, 0.0, 20.0, 0.5, 7); // DP, charged
```

Full API in the crate docs (`cargo doc`); runnable proving ground in
`examples/proving.rs`.

## Binary columns: what the copula does and does not do

`Copula::fit` fits a *numeric Gaussian* copula, so it assumes every column
has a continuous marginal. A column whose support holds two values is a
Bernoulli marginal, and the assumption is violated in a way that changes
the numbers: the copula reproduces the **latent** Gaussian dependence, and
thresholding the samples back to two values **attenuates** the dependence
that is actually observed. The marginals come out exact; the dependence
does not.

Measured by the `causal-uq-lab` builder on an all-binary five-column
fixture (n = 209 complete cases, 32 cohorts, seed 42): the median naive
contrast of the synthetic cohorts was **0.136** against **0.258**
observed — [measured] by that builder, [unverified] here. The same
mechanism is reproduced by this crate's own test
`f08_binary_marginals_attenuate_the_dependence`: a bivariate Gaussian
pair with latent correlation 0.8 gives binary columns with correlation
0.588, and a copula fitted to those binary columns reports 0.588 as its
Gaussian correlation — thresholding its samples a second time lands
near 0.402.

So: do not read a synthetic cohort of binary columns as a bootstrap of
the observed one. There is no binary/categorical mode in this crate yet
(fix-later, not fix-now). For binary columns use a Bernoulli copula or a
latent-threshold model, and measure the dependence you care about rather
than the KS statistic, which is a continuous-data statistic.

### Detecting it

`Copula::fit` still accepts binary data — refusing it there would break
existing callers — but the violation is now reported instead of being
silently absorbed:

```rust
use synthetic_tabular::Copula;
let diagnostics = Copula::fit_diagnostics(&data);
if diagnostics.has_binary_like() {
    for warning in &diagnostics.warnings {
        eprintln!("{warning}");
    }
    // columns whose support holds exactly two values:
    // diagnostics.binary_like_columns
}
```

`Copula::fit_strict(&data)` is the opt-in refusing variant: it returns
`Err(FitError::BinaryLikeColumns { columns })` for binary-like data and
`Err(FitError::NotFit)` for data that cannot be fitted at all.

## Near-miss routing — when this is the wrong crate

- Want privacy for the samples themselves? This crate does not claim it — use DP-SGD/CTGAN research code and read its epsilon accounting critically.
- Want categorical columns? Not yet: numeric Gaussian copula only, stated — and `Copula::fit_diagnostics` will tell you when your binary columns break that assumption.
- Want marginal-only resampling? Bootstrap is simpler and this crate will tell you so via KS.

## What it goes with

`entropy-estimators` (fidelity measurement), `linear-budget`/`escrow-budget` (budget conservation family — epsilon is a budget), `sensitivity-uq`.

## Honest limitations

Gaussian copula = elliptical dependence only; heavy tails and multimodality will be misrepresented (KS will show it). Basic composition only (epsilons add; no advanced/Rényi accounting). Fit refuses constant columns and non-PD correlation instead of adding silent jitter. Continuous marginals only: binary columns are accepted by `fit` but flagged by `Copula::fit_diagnostics`, and their dependence is attenuated by thresholding (0.136 against 0.258 observed — [measured] by the `causal-uq-lab` builder).

## Proving ground (measured, not claimed)

n=4000, true corr 0.8: train_corr=0.8036 synth_corr=0.8109 ks0=0.0182 ks1=0.0115. DP mean at epsilon=0.5: est 9.9581 vs true 9.9606; overspend refused, nothing charged. Identical Thor/ProArt.

Reproduce: `cargo run --release --example proving`. Numbers above are
from that command on Thor (aarch64) and ProArt (x86_64), 2026-12-27;
checksums identical across architectures where printed.

## Help improve it

The limitations list is the roadmap, in order. Issues/PRs welcome —
especially a failing case for the contract in `CONTRACT.md`: a
counterexample is worth more than a feature. If you build on this,
the synergy notes in SuperInstance/synergy-brainstorming record how
it composes with the certificates-and-honesty family.

## License

MIT.
