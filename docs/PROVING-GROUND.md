# Proving ground — synthetic-tabular

n=4000, true corr 0.8: train_corr=0.8036 synth_corr=0.8109 ks0=0.0182 ks1=0.0115. DP mean at epsilon=0.5: est 9.9581 vs true 9.9606; overspend refused, nothing charged. Identical Thor/ProArt.

Method: `cargo run --release --example proving` on Thor
(aarch64, cargo 1.100) and ProArt (x86_64), 2026-12-27, plus
`cargo test` (unit + doctest), `cargo clippy --all-targets --
-D warnings`, `cargo fmt --check`. Deterministic seeds throughout;
no wall-clock or network input, so numbers reproduce exactly.
