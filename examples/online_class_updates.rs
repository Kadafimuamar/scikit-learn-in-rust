//! `RAYON_NUM_THREADS=1 cargo run --locked --release --example online_class_updates`
//!
//! Continuing dense SGD log-loss updates only. Both paths read the same
//! prebuilt singleton matrices and labels. Data generation, initialization,
//! cloning the starting model and checking the final states are untimed.
//! One warm-up pair precedes eight balanced comparisons and eight controls.
mod online_profile;
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Labels, Matrix, Result,
    linear_model::{SGDClassifier, SgdClassifierFit, SgdLoss, SgdOptions, SgdPenalty, SgdRate},
};
use std::{hint::black_box, time::Instant};

const ROWS: usize = 2048;

fn run(
    mut fit: SgdClassifierFit,
    rows: &[(Matrix, Labels)],
    borrowed: bool,
) -> Result<(f64, SgdClassifierFit)> {
    let start = Instant::now();
    if borrowed {
        for (x, y) in rows {
            fit.partial_fit_one(x.row(0), y[0])?;
        }
    } else {
        for (x, y) in rows {
            fit.partial_fit(x, y, None)?;
        }
    }
    black_box(&fit);
    let ns = start.elapsed().as_secs_f64() * 1e9 / rows.len() as f64;
    Ok((ns, fit))
}

fn trial(seed: u64, width: usize, k: usize) -> Result<()> {
    let mut rng = StdRng::seed_from_u64(seed);
    let classes: Vec<_> = (0..k).map(|i| 7 + 3 * i).collect();
    let rows: Vec<_> = (0..=ROWS)
        .map(|_| {
            let class = rng.random_range(0..k);
            let mut x = Matrix::from_shape_fn((1, width), |_| rng.random_range(-1.0..1.0));
            x[[0, class]] += 1.;
            (x, Labels::from_elem(1, classes[class]))
        })
        .collect();
    let ((x, y), stream) = rows.split_first().unwrap();
    let start = SGDClassifier {
        loss: SgdLoss::LogLoss,
        options: SgdOptions {
            learning_rate: SgdRate::Constant(0.05),
            penalty: SgdPenalty::None,
            shuffle: false,
            ..Default::default()
        },
        ..Default::default()
    }
    .partial_fit(x, y, &classes, None)?;
    let (_, general) = run(start.clone(), stream, false)?;
    assert_eq!(general.classes(), classes);
    assert_eq!(general.samples_seen(), ROWS + 1);
    let measure = |borrowed| {
        let (ns, fit) = run(start.clone(), stream, borrowed)?;
        assert_eq!(fit.classes(), general.classes());
        assert_eq!(fit.samples_seen(), general.samples_seen());
        assert_eq!(fit.n_iter(), general.n_iter());
        assert_eq!(fit.stop_reason(), general.stop_reason());
        assert_eq!(fit.weights(), general.weights());
        assert_eq!(fit.intercepts(), general.intercepts());
        Ok(ns)
    };
    measure(true)?;
    println!("seed {seed}, {k} classes, {ROWS} × {width}");
    online_profile::paired("prebuilt", "borrowed", measure)
}

fn main() -> Result<()> {
    for seed in [42, 73] {
        for width in [8, 128] {
            for k in [2, 7] {
                trial(seed, width, k)?;
            }
        }
    }
    Ok(())
}
