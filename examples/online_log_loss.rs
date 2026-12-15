//! `cargo run --offline --locked --release --example online_log_loss`
//! Compare scalar and prebuilt batch updates on the same rare-event stream.
mod online_profile;
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Axis, Result, Vector,
    metrics::native::{BinaryLogLoss, binary_log_loss},
};
use std::{hint::black_box, time::Instant};

const BATCH: usize = 256;

fn main() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(92);
    let p = Vector::from_shape_fn(512 * BATCH, |_| {
        if rng.random_bool(0.02) {
            rng.random_range(0.6..1.)
        } else {
            rng.random_range(0.0..0.02)
        }
    });
    let y = p.mapv(|v| usize::from(rng.random_bool(v)));
    let batches: Vec<_> = y
        .axis_chunks_iter(Axis(0), BATCH)
        .zip(p.axis_chunks_iter(Axis(0), BATCH))
        .map(|(labels, forecasts)| (labels.to_owned(), forecasts.to_owned()))
        .collect();
    let expected = binary_log_loss(&y, &p)?;
    println!(
        "{} rows ({} positives), batches of {BATCH}, seed 92, one warm-up per path",
        y.len(),
        y.sum()
    );
    println!("Binary log loss: {expected:.9} nats");

    let measure = |many: bool| -> Result<f64> {
        let mut state = BinaryLogLoss::new();
        let start = Instant::now();
        if many {
            for (labels, forecasts) in black_box(&batches) {
                state.partial_fit(labels, forecasts)?;
            }
        } else {
            for (&label, &probability) in black_box(&y).iter().zip(black_box(&p)) {
                state.partial_fit_one(label, probability)?;
            }
        }
        let elapsed = start.elapsed();
        assert_eq!(state.count(), y.len());
        assert_eq!(state.log_loss()?, expected);
        Ok(elapsed.as_secs_f64() * 1e9 / y.len() as f64)
    };
    measure(false)?;
    measure(true)?;
    online_profile::paired("scalar", "prebuilt batches", measure)
}
