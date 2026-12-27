# synthetic-tabular

**Gaussian-copula synthetic data with a DP epsilon ledger.** Zero dependencies, MIT, edition 2021.

Two claims kept separate, because conflating them is the standard fraud in this space: (1) copula samples resemble training marginals/correlation — measured with KS statistics, *not* differentially private; (2) `EpsilonLedger::release_mean` is epsilon-DP (Laplace, clipped sensitivity) charged against a budget that refuses when exhausted.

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

## Near-miss routing — when this is the wrong crate

- Want privacy for the samples themselves? This crate does not claim it — use DP-SGD/CTGAN research code and read its epsilon accounting critically.
- Want categorical columns? Not yet: numeric Gaussian copula only, stated.
- Want marginal-only resampling? Bootstrap is simpler and this crate will tell you so via KS.

## What it goes with

`entropy-estimators` (fidelity measurement), `linear-budget`/`escrow-budget` (budget conservation family — epsilon is a budget), `sensitivity-uq`.

## Honest limitations

Gaussian copula = elliptical dependence only; heavy tails and multimodality will be misrepresented (KS will show it). Basic composition only (epsilons add; no advanced/Rényi accounting). Fit refuses constant columns and non-PD correlation instead of adding silent jitter.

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

MIT. Not yet on crates.io at first push; the publish sequencer owns
registry publication and the manifest version will match the
registry when it lands.
