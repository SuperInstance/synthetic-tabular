use synthetic_tabular::*;
fn main() {
    let mut rng = Rng(1);
    let data: Vec<Vec<f64>> = (0..4000)
        .map(|_| {
            let z = rng.normal();
            vec![10.0 + 2.0 * z, 5.0 + 0.8 * z + 0.6 * rng.normal()]
        })
        .collect();
    let cop = Copula::fit(&data).unwrap();
    let synth = cop.sample(4000, 2);
    let col = |rows: &[Vec<f64>], j: usize| rows.iter().map(|r| r[j]).collect::<Vec<_>>();
    let sc = Copula::fit(&synth).unwrap();
    println!(
        "train_corr={:.4} synth_corr={:.4} ks0={:.4} ks1={:.4}",
        cop.corr[0][1],
        sc.corr[0][1],
        ks_statistic(&col(&data, 0), &col(&synth, 0)),
        ks_statistic(&col(&data, 1), &col(&synth, 1))
    );
    let mut ledger = EpsilonLedger::new(1.0);
    let est = ledger
        .release_mean(&col(&data, 0), 0.0, 20.0, 0.5, 7)
        .unwrap();
    println!(
        "dp_mean_est={est:.4} true_mean={:.4} epsilon_spent={} remaining={}",
        cop.means[0],
        ledger.spent(),
        ledger.remaining()
    );
    println!(
        "overspend_refused={}",
        ledger
            .release_mean(&col(&data, 0), 0.0, 20.0, 0.6, 8)
            .is_none()
    );
}
