//! Run `cargo run --locked --release --example online_scores` to compare
//! update throughput on the same ordered stream. Inputs and batches are
//! prepared up front; the singleton path includes constructing two arrays
//! per row. Each trial starts empty and checks exact counts after timing.
mod online_profile;
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{Axis, Labels, Result, array, metrics::native::ClassificationStats};
use std::{hint::black_box, time::Instant};

const BATCH: usize = 256;

fn measure(
    expected: &ClassificationStats,
    update: impl Fn(&mut ClassificationStats) -> Result<()>,
) -> Result<f64> {
    let mut stats = ClassificationStats::default();
    let start = Instant::now();
    update(black_box(&mut stats))?;
    let elapsed = start.elapsed();
    assert_eq!(&stats, expected);
    Ok(elapsed.as_secs_f64() * 1e9 / expected.count() as f64)
}

fn main() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(79);
    let actual = Labels::from_shape_fn(512 * BATCH, |_| match rng.random_range(0..100) {
        0 => 1_000_003,
        1..=9 => 71,
        _ => 3,
    });
    let predicted = actual.mapv(|y| if rng.random_bool(0.9) { y } else { 71 });
    let batches: Vec<_> = actual
        .axis_chunks_iter(Axis(0), BATCH)
        .zip(predicted.axis_chunks_iter(Axis(0), BATCH))
        .map(|(a, p)| (a.to_owned(), p.to_owned()))
        .collect();
    let whole = ClassificationStats::from_batch(&actual, &predicted)?;
    println!(
        "{} rows, batches of {BATCH}, seed 79, one warm-up per path",
        whole.count()
    );
    println!(
        "F1: macro {:.6}, support-weighted {:.6}",
        whole.macro_f1()?,
        whole.weighted_f1()?
    );
    let singleton = |stats: &mut ClassificationStats| {
        for (&a, &p) in actual.iter().zip(&predicted) {
            stats.partial_fit(&array![a], &array![p])?;
        }
        Ok(())
    };
    let scalar = |stats: &mut ClassificationStats| {
        for (&a, &p) in actual.iter().zip(&predicted) {
            stats.partial_fit_one(a, p)?;
        }
        Ok(())
    };
    let batch = |stats: &mut ClassificationStats| {
        for (a, p) in &batches {
            stats.partial_fit(a, p)?;
        }
        Ok(())
    };
    measure(&whole, singleton)?;
    measure(&whole, scalar)?;
    measure(&whole, batch)?;
    online_profile::paired("singleton arrays", "scalar", |one| {
        if one {
            measure(&whole, scalar)
        } else {
            measure(&whole, singleton)
        }
    })?;
    online_profile::paired("scalar", "prebuilt batches", |many| {
        if many {
            measure(&whole, batch)
        } else {
            measure(&whole, scalar)
        }
    })
}
