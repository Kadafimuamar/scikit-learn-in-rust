//! `cargo run --offline --locked --release --example online_ap`
//! Each trial scores one prepared batch, including threshold discovery.
mod online_profile;
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{Labels, Result, Vector, metrics::native::average_precision_score};
use std::{hint::black_box, time::Instant};

fn by_threshold(actual: &Labels, scores: &Vector) -> f64 {
    let positives = actual.sum();
    if positives == 0 {
        return 0.;
    }
    let mut thresholds = scores.to_vec();
    thresholds.sort_unstable_by(|a, b| b.total_cmp(a));
    thresholds.dedup();
    let (mut ap, mut recall) = (0., 0.);
    for threshold in thresholds {
        let (mut hits, mut selected) = (0, 0);
        for (&label, &score) in actual.iter().zip(scores) {
            if score >= threshold {
                hits += label;
                selected += 1;
            }
        }
        let next = hits as f64 / positives as f64;
        ap += (next - recall) * hits as f64 / selected as f64;
        recall = next;
    }
    ap
}

fn compare(name: &str, actual: &Labels, scores: &Vector) -> Result<()> {
    let expected = by_threshold(actual, scores);
    let ap = average_precision_score(actual, scores)?;
    assert!((ap - expected).abs() < 1e-12, "{name}: {ap} vs {expected}");
    println!("{name}: AP {ap:.12}");
    online_profile::paired("per-threshold recount", "native sort + scan", |native| {
        let start = Instant::now();
        let (actual, scores) = black_box((actual, scores));
        let value = if native {
            average_precision_score(actual, scores)?
        } else {
            by_threshold(actual, scores)
        };
        black_box(value);
        Ok(start.elapsed().as_secs_f64() * 1e9 / actual.len() as f64)
    })
}

fn main() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(91);
    let actual = Labels::from_shape_fn(4096, |_| usize::from(rng.random_bool(0.05)));
    let continuous = actual.mapv(|y| rng.random_range(-4.0..2.0) + 2. * y as f64);
    let tied = continuous.mapv(f64::floor);
    println!(
        "{} rows, {} positives, seed 91, one checked warm-up per path",
        actual.len(),
        actual.sum()
    );
    compare("continuous", &actual, &continuous)?;
    compare("eight tied levels", &actual, &tied)
}
