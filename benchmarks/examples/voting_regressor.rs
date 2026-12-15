//! Measure VotingRegressor fit and predict latency, phase RSS, and exact
//! prediction parity across `parallel_fits` widths 1, 2, and 4.
//!
//! Run with:
//! `cargo run --release --locked -p sklearn-bench --example voting_regressor`

use anyhow::{Context, Result, ensure};
use clap::Parser;
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use sklearn_bench::measure;
use sklearn_rust::{
    Matrix, Vector,
    ensemble::{GradientBoostingRegressor, RandomForestRegressor, SyncTrainer, VotingRegressor},
    linear_model::Ridge,
};
use std::{env, num::NonZeroUsize, process::Command};

const TRAIN_ROWS: usize = 4_096;
const TEST_ROWS: usize = 1_024;
const FEATURES: usize = 32;
const REPEATS: usize = 5;
const THREADS: usize = 4;
const SEED: u64 = 42;

#[derive(Parser)]
struct Args {
    /// Run a single width in-process and emit JSON for the parent driver.
    #[arg(long)]
    width: Option<usize>,
}

#[derive(Debug, Serialize, Deserialize)]
struct PhaseReport {
    median_ms: f64,
    baseline_mib: f64,
    peak_mib: f64,
    extra_mib: f64,
}

#[derive(Debug, Serialize, Deserialize)]
struct WidthReport {
    width: usize,
    fit: PhaseReport,
    predict: PhaseReport,
    max_diff_vs_serial: f64,
    checksum: u64,
}

fn make_data() -> (Matrix, Vector, Matrix) {
    let mut rng = StdRng::seed_from_u64(SEED);
    let mut x = Matrix::zeros((TRAIN_ROWS, FEATURES));
    let mut y = Vector::zeros(TRAIN_ROWS);
    for i in 0..TRAIN_ROWS {
        let mut signal = 0.0;
        for j in 0..FEATURES {
            let v: f64 = rng.random_range(-1.0..1.0);
            x[[i, j]] = v;
            signal += (j as f64 + 1.0).recip() * v;
        }
        y[i] = signal + 0.25 * (x[[i, 0]] * x[[i, 1]]) + rng.random_range(-0.1..0.1);
    }
    let mut test = Matrix::zeros((TEST_ROWS, FEATURES));
    for i in 0..TEST_ROWS {
        for j in 0..FEATURES {
            test[[i, j]] = rng.random_range(-1.0..1.0);
        }
    }
    (x, y, test)
}

fn make_sync_estimators() -> Vec<SyncTrainer<f64>> {
    let mut out: Vec<SyncTrainer<f64>> = Vec::with_capacity(8);
    for alpha in [0.1, 1.0] {
        out.push(Box::new(move |x, y| {
            let fit = Ridge::new(alpha).fit(x, y)?;
            Ok(Box::new(move |q| fit.predict(q)))
        }));
    }
    for (idx, trees) in [24usize, 32, 40].into_iter().enumerate() {
        let seed = SEED + idx as u64;
        out.push(Box::new(move |x, y| {
            let fit = RandomForestRegressor::new()
                .with_n_estimators(trees)
                .with_max_depth(Some(6))
                .with_random_state(seed)
                .fit(x, y)?;
            Ok(Box::new(move |q| fit.predict(q)))
        }));
    }
    for (idx, iters) in [24usize, 32, 40].into_iter().enumerate() {
        let lr = 0.08 + 0.02 * idx as f64;
        let seed = SEED + idx as u64;
        out.push(Box::new(move |x, y| {
            let fit = GradientBoostingRegressor::new()
                .with_n_estimators(iters)
                .with_learning_rate(lr)
                .with_max_depth(Some(3))
                .with_random_state(seed)
                .fit(x, y)?;
            Ok(Box::new(move |q| fit.predict(q)))
        }));
    }
    out
}

fn fnv1a_f64(values: &[f64]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for v in values {
        for byte in v.to_bits().to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    hash
}

fn run_width(width: usize) -> Result<WidthReport> {
    let (x, y, test) = make_data();
    let estimators = make_sync_estimators();
    let weights = vec![1.0, 0.8, 1.2, 1.5, 1.1, 1.3, 1.4, 0.9];
    let parallel_fits = NonZeroUsize::new(width).context("width must be nonzero")?;

    let (fit_phase, fitted) = measure(TRAIN_ROWS, REPEATS, || {
        VotingRegressor::fit_bounded(&estimators, Some(&weights), parallel_fits, &x, &y)
            .map_err(anyhow::Error::msg)
    })?;

    let (predict_phase, pred) = measure(TEST_ROWS, REPEATS, || {
        fitted.predict(&test).map_err(anyhow::Error::msg)
    })?;

    drop(fitted);
    let serial_pred = {
        let serial_estimators: Vec<_> = make_sync_estimators()
            .into_iter()
            .map(|f| -> sklearn_rust::ensemble::Trainer<f64> { f })
            .collect();
        let fitted = VotingRegressor {
            estimators: serial_estimators,
            weights: Some(weights.clone()),
        }
        .fit(&x, &y)
        .map_err(anyhow::Error::msg)?;
        fitted.predict(&test).map_err(anyhow::Error::msg)?
    };

    ensure!(
        pred.len() == serial_pred.len(),
        "prediction length mismatch"
    );
    let mut max_diff = 0.0_f64;
    for (a, b) in pred.iter().zip(serial_pred.iter()) {
        ensure!(
            a.to_bits() == b.to_bits(),
            "bit mismatch at width {width}: {a} vs {b}"
        );
        max_diff = max_diff.max((a - b).abs());
    }

    Ok(WidthReport {
        width,
        fit: PhaseReport {
            median_ms: fit_phase.median_ms,
            baseline_mib: fit_phase.baseline_mib,
            peak_mib: fit_phase.peak_mib,
            extra_mib: fit_phase.extra_mib,
        },
        predict: PhaseReport {
            median_ms: predict_phase.median_ms,
            baseline_mib: predict_phase.baseline_mib,
            peak_mib: predict_phase.peak_mib,
            extra_mib: predict_phase.extra_mib,
        },
        max_diff_vs_serial: max_diff,
        checksum: fnv1a_f64(pred.as_slice().context("contiguous prediction slice")?),
    })
}

fn main() -> Result<()> {
    let args = Args::parse();
    if let Some(width) = args.width {
        let report = run_width(width)?;
        println!("{}", serde_json::to_string(&report)?);
        return Ok(());
    }

    let exe = env::current_exe()?;
    let mut reports = Vec::new();
    for width in [1usize, 2, 4] {
        let output = Command::new(&exe)
            .env("RAYON_NUM_THREADS", THREADS.to_string())
            .arg("--width")
            .arg(width.to_string())
            .output()
            .with_context(|| format!("spawning width {width} worker"))?;
        ensure!(
            output.status.success(),
            "width {width} worker failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let report: WidthReport =
            serde_json::from_slice(&output.stdout).context("parsing worker report")?;
        reports.push(report);
    }

    let expected_checksum = reports[0].checksum;
    for r in &reports {
        ensure!(
            r.checksum == expected_checksum,
            "checksum mismatch at width {}",
            r.width
        );
    }

    println!(
        "VotingRegressor ({TRAIN_ROWS}x{FEATURES} train, {TEST_ROWS} test, 8 estimators, {THREADS} Rayon threads, {REPEATS} repeats)"
    );
    println!(
        "| Width | Fit median (ms) | Fit base/peak/extra (MiB) | Predict median (ms) | Predict base/peak/extra (MiB) | Max diff vs serial |"
    );
    println!("|---:|---:|---:|---:|---:|---:|");
    for r in &reports {
        println!(
            "| {} | {:.2} | {:.2} / {:.2} / {:.2} | {:.2} | {:.2} / {:.2} / {:.2} | {:.2e} |",
            r.width,
            r.fit.median_ms,
            r.fit.baseline_mib,
            r.fit.peak_mib,
            r.fit.extra_mib,
            r.predict.median_ms,
            r.predict.baseline_mib,
            r.predict.peak_mib,
            r.predict.extra_mib,
            r.max_diff_vs_serial,
        );
    }
    Ok(())
}
