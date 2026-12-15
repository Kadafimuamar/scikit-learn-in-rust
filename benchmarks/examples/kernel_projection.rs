//! Measure prediction separately from the solve. Uniform zero weight gives
//! zero duals without a square training matrix. Two edited-dual controls
//! check that prediction uses the public coefficients on every call.
use anyhow::{Error, Result, ensure};
use clap::Parser;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, measure};
use sklearn_rust::{Matrix, kernel_ridge::KernelRidge};
use std::collections::BTreeMap;

mod paired;

const QUERIES: usize = 512;

#[derive(Parser)]
#[command(about = "Predict two targets with a zero fit, one active row or dense coefficients.")]
struct Args {
    /// Number of training rows, between 1,000 and 250,000.
    #[arg(long, default_value_t = 16_384)]
    rows: usize,
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
enum Coefficients {
    Zero,
    LastOnly,
    Dense,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Job {
    rows: usize,
    repeats: usize,
    coefficients: Coefficients,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    prediction: Phase,
    predictions_sha256: String,
}

fn worker(job: Job) -> Result<Trial> {
    let x = Matrix::from_shape_fn((job.rows, 4), |(i, j)| ((17 * i + 5 * j) % 43) as f64 - 21.);
    let y = Matrix::from_shape_fn((job.rows, 2), |(i, j)| (i % 7 + j) as f64 - 3.);
    let q = Matrix::from_shape_fn((QUERIES, 4), |(i, j)| ((13 * i + 7 * j) % 29) as f64 - 14.);
    let mut fit = KernelRidge::default()
        .fit_targets_with_uniform_weight(&x, &y, 0., None)
        .map_err(Error::msg)?;
    ensure!(fit.dual_coef.dim() == y.dim() && fit.dual_coef.iter().all(|&v| v == 0.));
    match job.coefficients {
        Coefficients::Zero => (),
        Coefficients::LastOnly => fit.dual_coef[[job.rows - 1, 1]] = 2.,
        Coefficients::Dense => fit.dual_coef.assign(&y),
    }
    let (prediction, result) = measure(QUERIES, job.repeats, || {
        fit.predict_targets(&q).map_err(Error::msg)
    })?;
    // Reverse the association: these small integer products and partial
    // sums are exact in either order, including at the largest row count.
    ensure!(result == q.dot(&x.t().dot(&fit.dual_coef)));
    let mut digest = Sha256::new();
    for &v in &result {
        digest.update(v.to_le_bytes());
    }
    Ok(Trial {
        prediction,
        predictions_sha256: paired::hex(digest),
    })
}

fn main() -> Result<()> {
    if paired::worker(worker)? {
        return Ok(());
    }
    let args = Args::parse();
    ensure!(
        (1000..=250_000).contains(&args.rows),
        "expected 1000–250000 rows"
    );
    use Coefficients::*;
    let jobs = [Zero, LastOnly, Dense].map(|coefficients| Job {
        rows: args.rows,
        repeats: args.pairs.repeats.get(),
        coefficients,
    });
    let mut digests = BTreeMap::new();
    args.pairs.run(
        &jobs,
        serde_json::json!({"queries": QUERIES}),
        |build, round, job, trial: &Trial| {
            let mode = job.coefficients;
            let first = digests
                .entry(mode)
                .or_insert_with(|| trial.predictions_sha256.clone());
            ensure!(
                *first == trial.predictions_sha256,
                "predictions changed for {mode:?}"
            );
            println!(
                "{build} round {round} {mode:?}: {:.4} ms",
                trial.prediction.median_ms
            );
            Ok(())
        },
    )
}
