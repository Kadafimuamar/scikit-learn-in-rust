//! `RAYON_NUM_THREADS=1 cargo run --offline --locked --release --example online_buffer`
//!
//! Compare owned and reused probability outputs on the same borrowed rows.
//! Training, preparing the rows and buffer, and checking every prediction
//! are outside the timed runs.
mod online_profile;
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Labels, Matrix, Result,
    linear_model::{SGDClassifier, SgdLoss, SgdOptions, SgdRate},
};
use std::{hint::black_box, time::Instant};

const ROWS: usize = 8192;

fn trial(seed: u64, width: usize, classes: usize) -> Result<()> {
    let mut rng = StdRng::seed_from_u64(seed);
    let centers = Matrix::from_shape_fn((classes, width), |_| rng.random_range(-1.0..1.0));
    let mut draw = |n| {
        Matrix::from_shape_fn((n, width), |(i, j)| {
            centers[[i % classes, j]] + rng.random_range(-1.0..1.0)
        })
    };
    let train = draw(512);
    let labels = Labels::from_shape_fn(train.nrows(), |i| i % classes);
    let fit = SGDClassifier {
        loss: SgdLoss::LogLoss,
        options: SgdOptions {
            learning_rate: SgdRate::Constant(0.05),
            average: Some(1),
            shuffle: false,
            max_iter: 1,
            tol: None,
            ..Default::default()
        },
        ..Default::default()
    }
    .fit(&train, &labels)?;

    let queries = draw(ROWS);
    let rows: Vec<_> = queries.rows().into_iter().collect();
    let mut out = vec![f64::NAN; classes];
    for &row in &rows {
        let owned = fit.predict_proba_one(row)?;
        fit.predict_proba_one_into(row, &mut out)?;
        assert_eq!(out, owned.as_slice().unwrap());
    }

    println!("seed {seed}, {classes} classes, {ROWS} × {width}");
    online_profile::paired("predict_proba_one", "predict_proba_one_into", |reuse| {
        let start = Instant::now();
        if reuse {
            for &row in &rows {
                fit.predict_proba_one_into(black_box(row), &mut out)?;
                black_box(out.as_slice());
            }
        } else {
            for &row in &rows {
                let owned = fit.predict_proba_one(black_box(row))?;
                black_box(owned.as_slice().unwrap());
            }
        }
        Ok(start.elapsed().as_secs_f64() * 1e9 / ROWS as f64)
    })
}

fn main() -> Result<()> {
    for seed in [42, 73] {
        for width in [3, 32] {
            for classes in [2, 7] {
                trial(seed, width, classes)?;
            }
        }
    }
    Ok(())
}
