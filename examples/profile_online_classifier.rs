//! `RAYON_NUM_THREADS=1 cargo run --release --locked --example profile_online_classifier`
//!
//! Median time per dense label request, including input validation and output
//! allocation. Both paths read the same prebuilt one-row matrices. Training,
//! input construction and correctness checks are outside the timer. These
//! local measurements cover single requests, not batched throughput or updates.
mod online_profile;
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Axis, Labels, Matrix, Result,
    linear_model::{SGDClassifier, SgdLoss, SgdOptions, SgdRate},
};
use std::{hint::black_box, time::Instant};

const WIDTH: usize = 32;

fn ns_per_row(rows: &[Matrix], predict: impl Fn(&Matrix) -> Result<usize>) -> Result<f64> {
    let start = Instant::now();
    for row in rows {
        black_box(predict(black_box(row))?);
    }
    Ok(start.elapsed().as_secs_f64() * 1e9 / rows.len() as f64)
}

fn trial(seed: u64, classes: usize) -> Result<()> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut draw = |n| Matrix::from_shape_fn((n, WIDTH), |_| rng.random_range(-1.0..1.0));
    let mut train = draw(512);
    let labels = Labels::from_shape_fn(train.nrows(), |i| i % classes);
    for (i, &label) in labels.iter().enumerate() {
        train[[i, label]] += 2.;
    }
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
    let queries = draw(8192);
    let rows: Vec<_> = queries
        .rows()
        .into_iter()
        .map(|row| row.to_owned().insert_axis(Axis(0)))
        .collect();
    let borrowed = |x: &Matrix| fit.predict_one(x.row(0));
    let matrix = |x: &Matrix| Ok(fit.predict(x)?[0]);
    for (row, expected) in rows.iter().zip(fit.predict(&queries)?) {
        assert_eq!(borrowed(row)?, expected);
        assert_eq!(matrix(row)?, expected);
    }

    println!("seed {seed}, {classes} classes, {} × {WIDTH}", rows.len());
    online_profile::paired("predict", "predict_one", |one| {
        if one {
            ns_per_row(&rows, borrowed)
        } else {
            ns_per_row(&rows, matrix)
        }
    })
}

fn main() -> Result<()> {
    for seed in [42, 73] {
        for classes in [2, 7] {
            trial(seed, classes)?;
        }
    }
    Ok(())
}
