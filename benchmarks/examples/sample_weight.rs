//! Exercise sample-weight policies through public operations. For valid
//! inputs, power-zero deviance and the streaming MSE have the same answer.
use anyhow::{Error, Result, ensure};
use clap::Parser;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, measure};
use sklearn_rust::{
    Axis, Matrix, Vector,
    cluster::DBSCAN,
    kernel_ridge::KernelRidge,
    linear_model::{SGDRegressor, SgdRate},
    metrics::native::{
        RegressionMetric, RegressionStats, mean_tweedie_deviance_with_sample_weight,
    },
};
use std::collections::BTreeMap;

mod paired;

#[derive(Parser)]
#[command(about = "Compare weighted summaries, power-zero deviance and one SGD pass.")]
struct Args {
    /// Number of observations, from 1,000 to 5,000,000.
    #[arg(long, default_value_t = 100_000)]
    rows: usize,
    /// Instead measure an all-zero batch: accepted by streaming summaries,
    /// rejected by KernelRidge and DBSCAN. Requires builds with both checks.
    #[arg(long)]
    zero: bool,
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
enum Weights {
    Mixed,
    LastOnly,
    Zero,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
enum Task {
    Summary,
    Deviance,
    Update,
    RejectKernelRidge,
    RejectDbscan,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Job {
    rows: usize,
    repeats: usize,
    weights: Weights,
    task: Task,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    operation: Phase,
    results_sha256: String,
}

fn worker(job: Job) -> Result<Trial> {
    let Job {
        rows,
        repeats,
        weights,
        task,
    } = job;
    let w = Vector::from_shape_fn(rows, |i| match weights {
        Weights::Mixed => (i % 5) as f64,
        Weights::LastOnly => f64::from(i + 1 == rows),
        Weights::Zero => 0.,
    });
    let y = Matrix::from_shape_fn((rows, 1), |(i, _)| (i % 29) as f64 / 8.);
    let x = Matrix::from_shape_fn((rows, 1), |(i, _)| y[[i, 0]] + (i % 9) as f64 / 8. - 0.5);
    let mut digest = Sha256::new();
    let mut record = |value: f64| digest.update(value.to_le_bytes());
    let expected_mse = || {
        // Integer weights and eighths: products and sums here are exact.
        let sum: f64 = w
            .iter()
            .enumerate()
            .map(|(i, &v)| v * ((i % 9) as f64 - 4.).powi(2))
            .sum();
        sum / (64. * w.sum())
    };
    let operation = match task {
        Task::Summary => {
            let (phase, stats) = measure(rows, repeats, || {
                RegressionStats::from_weighted(&y, &x, &w).map_err(Error::msg)
            })?;
            ensure!(stats.count() == rows && stats.weight_sum() == w.sum());
            record(stats.weight_sum());
            let mse = stats.score(RegressionMetric::Mse);
            if weights == Weights::Zero {
                ensure!(mse.is_err(), "empty mass was scored");
            } else {
                let value = mse.map_err(Error::msg)?;
                ensure!((value - expected_mse()).abs() <= 1e-12);
                record(value);
            }
            phase
        }
        Task::Deviance => {
            let y = y.remove_axis(Axis(1));
            let x = x.remove_axis(Axis(1));
            let (phase, value) = measure(rows, repeats, || {
                mean_tweedie_deviance_with_sample_weight(&y, &x, 0., &w).map_err(Error::msg)
            })?;
            ensure!((value - expected_mse()).abs() <= 1e-10);
            record(value);
            phase
        }
        Task::Update => {
            let y = y.remove_axis(Axis(1));
            let mut reg = SGDRegressor::default();
            reg.options.shuffle = false;
            reg.options.learning_rate = SgdRate::Constant(0.002);
            let (phase, fit) = measure(rows, repeats, || {
                reg.partial_fit(&x, &y, Some(&w)).map_err(Error::msg)
            })?;
            ensure!(fit.samples_seen() == rows && fit.coef.len() == 1);
            ensure!(fit.coef[0].is_finite() && fit.intercept.is_finite());
            record(fit.coef[0]);
            record(fit.intercept);
            phase
        }
        Task::RejectKernelRidge | Task::RejectDbscan => {
            ensure!(weights == Weights::Zero);
            let rejected = |x: &Matrix, y: &Matrix, w: &Vector| match task {
                Task::RejectKernelRidge => KernelRidge::default()
                    .fit_targets(x, y, Some(w), None)
                    .err(),
                _ => DBSCAN::new(1.).fit_with_sample_weight(x, w).err(),
            };
            // Avoid constructing a quadratic kernel on an incompatible build.
            let one = Matrix::ones((1, 1));
            let error = rejected(&one, &one, &Vector::zeros(1));
            ensure!(error.is_some(), "worker accepts all-zero weights");
            let (phase, _) = measure(rows, repeats, || {
                ensure!(rejected(&x, &y, &w) == error, "unexpected rejection");
                Ok(())
            })?;
            digest.update(error.unwrap());
            phase
        }
    };
    Ok(Trial {
        operation,
        results_sha256: paired::hex(digest),
    })
}

fn main() -> Result<()> {
    if paired::worker(worker)? {
        return Ok(());
    }
    let args = Args::parse();
    ensure!(
        (1000..=5_000_000).contains(&args.rows),
        "expected 1000–5000000 rows"
    );
    let mut cases = Vec::new();
    for weights in [Weights::Mixed, Weights::LastOnly, Weights::Zero] {
        if (weights == Weights::Zero) != args.zero {
            continue;
        }
        let tasks = if args.zero {
            [Task::Summary, Task::RejectKernelRidge, Task::RejectDbscan]
        } else {
            [Task::Summary, Task::Deviance, Task::Update]
        };
        for task in tasks {
            cases.push(Job {
                rows: args.rows,
                repeats: args.pairs.repeats.get(),
                weights,
                task,
            });
        }
    }
    let mut digests = BTreeMap::new();
    args.pairs.run(
        &cases,
        serde_json::json!({"zero": args.zero}),
        |build, round, job, trial: &Trial| {
            let key = (job.weights, job.task);
            let first = digests
                .entry(key)
                .or_insert_with(|| trial.results_sha256.clone());
            ensure!(*first == trial.results_sha256, "result changed for {key:?}");
            println!(
                "{build} round {round} {key:?}: {:.3} ms",
                trial.operation.median_ms
            );
            Ok(())
        },
    )
}
