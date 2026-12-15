//! `cargo run --locked --offline --release --example online_thresholds`
//! Compare complete threshold tables from the same prepared, tied score stream.
mod online_profile;
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Result,
    metrics::native::{BinaryThreshold, DiscreteBinaryRanking},
};
use std::{cmp::Reverse, hint::black_box, time::Instant};

const PASSES: usize = 16;

fn table(rows: &[(usize, usize)], levels: usize, count: bool) -> Result<Vec<BinaryThreshold>> {
    let mut output = Vec::with_capacity(levels);
    if count {
        let mut state = DiscreteBinaryRanking::new(levels)?;
        for &(score, label) in rows {
            state.partial_fit_one(label, score)?;
        }
        output.extend(state.confusion_matrix_at_thresholds());
    } else {
        let mut sorted = rows.to_vec();
        sorted.sort_unstable_by_key(|r| Reverse(r.0));
        let positives = sorted.iter().map(|r| r.1).sum::<usize>();
        let mut tp = 0;
        let mut fp = 0;
        for ties in sorted.chunk_by(|a, b| a.0 == b.0) {
            let changes = ties.iter().map(|r| r.1).sum::<usize>();
            tp += changes;
            fp += ties.len() - changes;
            output.push(BinaryThreshold {
                level: ties[0].0,
                true_negatives: rows.len() - positives - fp,
                false_positives: fp,
                false_negatives: positives - tp,
                true_positives: tp,
            });
        }
    }
    Ok(output)
}

fn main() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(95);
    let labels: Vec<_> = (0..65_536)
        .map(|_| usize::from(rng.random_bool(0.05)))
        .collect();
    println!("seed 95 · {PASSES} fresh tables per clock · one checked warm-up per path");
    for levels in [33, 256] {
        // Replay the same two inputs as online_levels, including RNG order.
        let rows: Vec<_> = labels
            .iter()
            .map(|&y| {
                let level = if rng.random_bool(0.05) {
                    y * (levels - 1)
                } else {
                    rng.random_range(0..levels)
                };
                (level, y)
            })
            .collect();
        let expected = table(&rows, levels, false)?;
        assert_eq!(table(&rows, levels, true)?, expected);
        println!(
            "{levels} levels · {} rows · {} positives · {} thresholds",
            rows.len(),
            labels.iter().sum::<usize>(),
            expected.len()
        );
        online_profile::paired("sort + scan", "count + scan", |count| {
            let mut results = Vec::with_capacity(PASSES);
            let start = Instant::now();
            for _ in 0..PASSES {
                results.push(black_box(table(black_box(&rows), levels, count)?));
            }
            let elapsed = start.elapsed();
            for actual in results {
                assert_eq!(actual, expected);
            }
            Ok(elapsed.as_secs_f64() * 1e9 / (PASSES * rows.len()) as f64)
        })?;
    }
    Ok(())
}
