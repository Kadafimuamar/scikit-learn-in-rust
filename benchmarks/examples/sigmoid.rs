//! Fit the same sigmoid one-class problem with a bounded cache and with
//! streamed rows. Check the full support expansion and held-out decisions.
use anyhow::{Error, Result, ensure};
use clap::Parser;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, measure, sigmoid_samples};
use sklearn_rust::svm::{Kernel, OneClassSVM};
use std::collections::BTreeMap;

mod paired;

const QUERIES: usize = 512;
const SEEDS: [u64; 2] = [42, 43];

#[derive(Parser)]
#[command(about = "Compare bounded sigmoid OneClassSVM fits on fixed sensor readings.")]
struct Args {
    /// Training rows. Kernel work grows approximately quadratically.
    #[arg(long, default_value_t = 2048)]
    rows: usize,
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Job {
    rows: usize,
    width: usize,
    cache_bytes: usize,
    repeats: usize,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    fit: Phase,
    decision: Phase,
    steps: usize,
    support: usize,
    outliers: usize,
    model_and_scores_sha256: String,
}

fn worker(job: Job) -> Result<Trial> {
    let x = sigmoid_samples(job.rows, job.width, SEEDS[0]);
    let q = sigmoid_samples(QUERIES, job.width, SEEDS[1]);
    let mut solver = OneClassSVM::default().with_kernel(Kernel::Sigmoid {
        gamma: 1. / job.width as f64,
        coef0: 0.,
    });
    solver.options.cache_bytes = job.cache_bytes;
    let (fit, model) = measure(job.rows, job.repeats, || solver.fit(&x).map_err(Error::msg))?;
    let (decision, scores) = measure(QUERIES, job.repeats, || {
        model.decision_function(&q).map_err(Error::msg)
    })?;
    let m = &model.model;
    ensure!(m.status.converged && m.status.violation < solver.options.tol);
    ensure!(m.dual_coef.iter().all(|v| (0.0..=1.0).contains(v)));
    ensure!((m.dual_coef.sum() - solver.nu * job.rows as f64).abs() < 1e-9);
    ensure!(scores.len() == QUERIES && scores.iter().all(|v| v.is_finite()));
    let mut digest = Sha256::new();
    digest.update((m.status.n_iter as u64).to_le_bytes());
    digest.update(m.intercept.to_le_bytes());
    for (&id, &a) in m.support.iter().zip(&m.dual_coef) {
        digest.update((id as u64).to_le_bytes());
        digest.update(a.to_le_bytes());
    }
    for &v in &scores {
        digest.update(v.to_le_bytes());
    }
    Ok(Trial {
        fit,
        decision,
        steps: m.status.n_iter,
        support: m.support.len(),
        outliers: scores.iter().filter(|&&v| v <= 0.).count(),
        model_and_scores_sha256: paired::hex(digest),
    })
}

fn main() -> Result<()> {
    if paired::worker(worker)? {
        return Ok(());
    }
    let args = Args::parse();
    ensure!(
        (128..=32_768).contains(&args.rows),
        "expected 128–32768 rows"
    );
    let mut jobs = Vec::new();
    for width in [8, 32] {
        for cache_bytes in [0, OneClassSVM::default().options.cache_bytes] {
            jobs.push(Job {
                rows: args.rows,
                width,
                cache_bytes,
                repeats: args.pairs.repeats.get(),
            });
        }
    }
    let mut digests = BTreeMap::new();
    args.pairs.run(
        &jobs,
        serde_json::json!({"queries":QUERIES, "seeds":SEEDS, "nu":0.5, "gamma":"auto"}),
        |build, round, job, trial: &Trial| {
            let first = digests
                .entry(job.width)
                .or_insert_with(|| trial.model_and_scores_sha256.clone());
            ensure!(*first == trial.model_and_scores_sha256, "fit or scores changed");
            println!(
                "{build} round {round}, {} columns, {} MiB: {} steps, {:.2} ms fit, {:.2} ms decision",
                job.width, job.cache_bytes >> 20, trial.steps, trial.fit.median_ms, trial.decision.median_ms,
            );
            Ok(())
        },
    )
}
