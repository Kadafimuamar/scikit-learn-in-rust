//! Fit and apply a target scaler, then restore independent model outputs.
use anyhow::{Error, Result, ensure};
use clap::Parser;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, measure};
use sklearn_rust::{
    Axis, Matrix, Vector,
    compose::{InverseTransform, StandardTargetScaler},
    pipeline::{FitTransform, Transform},
};
mod paired;

const HOLDOUT: usize = 50_000;
const CENTER: f64 = 67_108_864.; // 2^26; all training sums are exact.

#[derive(Parser)]
#[command(about = "Compare packed and strided targets in fresh Rust workers.")]
struct Args {
    /// Training rows, a multiple of eight from 1,000 to 5,000,000.
    #[arg(long, default_value_t = 200_000)]
    rows: usize,
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Job {
    rows: usize,
    repeats: usize,
    padded: bool,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    fit: Phase,
    transform: Phase,
    inverse: Phase,
    scores_and_predictions_sha256: String,
}

fn column(n: usize, padded: bool, value: impl Fn(usize) -> f64) -> Vector {
    let width = if padded { 2 } else { 1 };
    Matrix::from_shape_fn(
        (n, width),
        |(i, j)| if j == 0 { value(i) } else { f64::NAN },
    )
    .remove_axis(Axis(1))
}

fn worker(job: Job) -> Result<Trial> {
    let Job {
        rows,
        repeats,
        padded,
    } = job;
    let deviation = |i| {
        let d = ((i / 2) % 4 + 1) as f64;
        if i % 2 == 0 { d } else { -d }
    };
    let y = column(rows, padded, |i| CENTER + deviation(i));
    ensure!(y.is_standard_layout() != padded);
    let (fit, scaler) = measure(rows, repeats, || {
        StandardTargetScaler.fit(&y).map_err(Error::msg)
    })?;
    // Each block contains both signs of 1, 2, 3 and 4.
    let scale = 7.5_f64.sqrt();
    ensure!((scaler.mean, scaler.scale) == (CENTER, scale));
    let (transform, scores) = measure(rows, repeats, || scaler.transform(&y).map_err(Error::msg))?;
    ensure!(scores.len() == rows);
    let mut digest = Sha256::new();
    for (i, &value) in scores.iter().enumerate() {
        ensure!(value == deviation(i) / scale);
        digest.update(value.to_le_bytes());
    }
    drop((scores, y));
    let query = column(HOLDOUT, padded, |i| (i as f64 - 25_000.) / 8192.);
    let (inverse, predictions) = measure(HOLDOUT, repeats, || {
        scaler.inverse_transform(&query).map_err(Error::msg)
    })?;
    ensure!(predictions.len() == HOLDOUT);
    for (&z, &value) in query.iter().zip(&predictions) {
        ensure!(value == CENTER + z * scale);
        digest.update(value.to_le_bytes());
    }
    Ok(Trial {
        fit,
        transform,
        inverse,
        scores_and_predictions_sha256: paired::hex(digest),
    })
}

fn main() -> Result<()> {
    if paired::worker(worker)? {
        return Ok(());
    }
    let args = Args::parse();
    ensure!(
        (1_000..=5_000_000).contains(&args.rows) && args.rows.is_multiple_of(8),
        "expected a multiple of eight in 1000–5000000"
    );
    let jobs = [false, true].map(|padded| Job {
        rows: args.rows,
        repeats: args.pairs.repeats.get(),
        padded,
    });
    let mut digest = None;
    args.pairs.run(
        &jobs,
        serde_json::json!({"holdout":HOLDOUT, "center":CENTER, "variance":7.5}),
        |build, round, job, trial: &Trial| {
            let first = digest.get_or_insert_with(|| trial.scores_and_predictions_sha256.clone());
            ensure!(
                *first == trial.scores_and_predictions_sha256,
                "changed target units"
            );
            println!(
                "{build} round {round} padded={} fit {:.4} ms transform {:.4} ms inverse {:.4} ms",
                job.padded, trial.fit.median_ms, trial.transform.median_ms, trial.inverse.median_ms
            );
            Ok(())
        },
    )
}
