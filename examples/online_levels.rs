//! `cargo run --locked --offline --release --example online_levels`
//! Time final AP and ROC AUC together. Both score representations are ready
//! before timing; each counting trial allocates and fills a fresh state.
mod online_profile;
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Labels, Result,
    metrics::native::{DiscreteBinaryRanking, average_precision_score, roc_auc_score},
};
use std::{hint::black_box, time::Instant};

fn compare(actual: &Labels, integer: &Labels, levels: usize) -> Result<()> {
    let scores = integer.mapv(|level| level as f64);
    let run = |count: bool| -> Result<(usize, f64, f64)> {
        let (actual, integer, scores) = black_box((actual, integer, &scores));
        if count {
            let mut state = DiscreteBinaryRanking::new(levels)?;
            for (&label, &level) in actual.iter().zip(integer) {
                state.partial_fit_one(label, level)?;
            }
            Ok((
                state.count(),
                state.average_precision_score()?,
                state.roc_auc_score()?,
            ))
        } else {
            Ok((
                actual.len(),
                average_precision_score(actual, scores)?,
                roc_auc_score(actual, scores)?,
            ))
        }
    };
    let expected = run(false)?;
    assert_eq!(run(true)?, expected);
    let (rows, ap, auc) = expected;
    let positives = actual.sum();
    println!(
        "{levels} levels, {rows} rows, {positives} positives, {} negatives: AP {ap:.12}, ROC AUC {auc:.12}",
        rows - positives
    );
    online_profile::paired("two sorts", "count + scans", |count| {
        let start = Instant::now();
        let result = black_box(run(count)?);
        let elapsed = start.elapsed();
        assert_eq!(result, expected);
        Ok(elapsed.as_secs_f64() * 1e9 / rows as f64)
    })
}

fn main() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(95);
    let actual = Labels::from_shape_fn(65_536, |_| usize::from(rng.random_bool(0.05)));
    println!("seed 95, one checked warm-up per path");
    for levels in [33, 256] {
        // A small signal amid ties: 5% of scores follow the label exactly.
        let integer = actual.mapv(|label| {
            if rng.random_bool(0.05) {
                label * (levels - 1)
            } else {
                rng.random_range(0..levels)
            }
        });
        compare(&actual, &integer, levels)?;
    }
    Ok(())
}
