//! `RAYON_NUM_THREADS=1 cargo run --locked --release --example online_scaler`
//!
//! Transform with past observations, then learn the raw row. Adapting the
//! scaler also changes the coordinates of a downstream model: freeze the
//! scaler after warm-up or adjust the weights and intercept to the new units.
mod online_profile;
use sklearn_rust::{Matrix, Result, preprocessing::StandardScaler};
use std::{hint::black_box, time::Instant};

const ROWS: usize = 8192;
const WIDTH: usize = 8;

fn replay(
    seed: &StandardScaler,
    stream: &[Matrix],
    borrowed: bool,
    mut observe: impl FnMut(usize, &Matrix),
) -> Result<(f64, StandardScaler)> {
    let mut scaler = seed.clone();
    let mut out = Matrix::zeros((1, WIDTH));
    let start = Instant::now();
    for (i, x) in stream.iter().enumerate() {
        if borrowed {
            let row = x.row(0);
            scaler.transform_one_into(row, out.row_mut(0))?;
            observe(i, &out);
            scaler.partial_fit_one(row)?;
        } else {
            // Reuse output here too, keeping the raw singleton for the update.
            out.assign(x);
            scaler.transform_inplace(&mut out)?;
            observe(i, &out);
            scaler.partial_fit(x)?;
        }
    }
    let ns = start.elapsed().as_secs_f64() * 1e9 / stream.len() as f64;
    Ok((ns, scaler))
}

fn main() -> Result<()> {
    let mut history = StandardScaler::fit_one(&[9.])?;
    history.partial_fit_one(&[11.])?;
    let before = history.transform_one(&[110.])?[0];
    history.partial_fit_one(&[110.])?;
    let after = history.transform_one(&[110.])?[0];
    println!(
        "After 9 and 11, a reading of 110 scores {before:.2}σ, but only {after:.2}σ if learned first."
    );

    let mut seed = StandardScaler::fit_one(&[-1.; WIDTH])?;
    seed.partial_fit_one(&[1.; WIDTH])?;
    let stream: Vec<_> = (0..ROWS)
        .map(|i| {
            let level = if i < ROWS / 2 { -2. } else { 4. };
            Matrix::from_shape_fn((1, WIDTH), |(_, j)| {
                level + ((i * (j + 1)) % 97) as f64 / 97.
            })
        })
        .collect();

    // Warm both paths and check every output outside the measured runs.
    let mut expected = Matrix::zeros((ROWS, WIDTH));
    let (_, reference) = replay(&seed, &stream, false, |i, z| {
        expected.row_mut(i).assign(&z.row(0))
    })?;
    replay(&seed, &stream, true, |i, z| {
        assert_eq!(z.row(0), expected.row(i))
    })?;
    println!(
        "{ROWS} × {WIDTH}, {} Rayon thread(s), transform + update",
        rayon::current_num_threads()
    );
    online_profile::paired("prebuilt singleton", "borrowed", |one| {
        let (ns, state) = replay(&seed, &stream, one, |_, z| {
            black_box(z);
        })?;
        assert_eq!(state.count(), reference.count());
        assert_eq!(state.mean(), reference.mean());
        assert_eq!(state.variance(), reference.variance());
        Ok(ns)
    })
}
