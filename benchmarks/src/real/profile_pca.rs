//! Centered PCA on the official Reuters split. The held-out energy check
//! uses orthogonality, so even the validation pass needs no dense documents.
use anyhow::{Error, Result, ensure};
use clap::Parser;
use serde::{Deserialize, Serialize};
use serde_json::json;
use sklearn_bench::{
    Case, Job, Phase, Request,
    builds::{Builds, hash_values, hashes},
    measure,
};
use sklearn_rust::{Matrix, decomposition::PCA};
use std::{
    env,
    fs::File,
    io::{self, Write},
    num::NonZeroUsize,
    process::Command,
};

const RANK: usize = 8;

#[derive(Parser)]
#[command(
    name = "cargo xtask profile-pca",
    about = "Eight centered components on verified Reuters RCV1-v2, all training and test rows."
)]
struct Options {
    #[arg(long, default_value = "4")]
    threads: NonZeroUsize,
    /// Timed calls per phase after a separate RSS pass.
    #[arg(long, default_value = "3")]
    repeats: NonZeroUsize,
    /// Reverse the order of the workers each round.
    #[arg(long, default_value = "2")]
    rounds: NonZeroUsize,
    #[command(flatten)]
    builds: Builds,
}

#[derive(Serialize, Deserialize, PartialEq)]
struct Outcome {
    train_nnz: usize,
    test_nnz: usize,
    model_sha256: String,
    scores_sha256: String,
    explained_variance_ratio: f64,
    held_out_energy_fraction: f64,
    max_orthogonality_error: f64,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    fit: Phase,
    transform: Phase,
    outcome: Outcome,
}

pub fn worker() -> Result<()> {
    let request: Request = serde_json::from_reader(io::stdin().lock())?;
    let job = &request.job;
    let x = request.sparse(true)?;
    let train_nnz = x.nnz();
    let estimator = PCA::new(RANK).with_seed(job.seed);
    let (fit, model) = measure(job.train, job.repeats, || {
        estimator.fit_matrix(&x).map_err(Error::msg)
    })?;
    drop(x);
    let query = request.sparse(false)?;
    let (transform, scores) = measure(job.test, job.repeats, || {
        model.transform(&query).map_err(Error::msg)
    })?;
    let axes = model.components();
    ensure!(axes.dim() == (RANK, job.features) && scores.dim() == (job.test, RANK));
    let max_orthogonality_error = (axes.dot(&axes.t()) - Matrix::eye(RANK))
        .iter()
        .fold(0_f64, |a, v| a.max(v.abs()));
    ensure!(max_orthogonality_error < 1e-10);
    let mean = model.mean();
    // ||x - μ||² = ||μ||² + Σ_stored xⱼ(xⱼ - 2μⱼ).
    let mean_sq = mean.dot(mean);
    let total: f64 = (0..job.test)
        .map(|i| {
            mean_sq
                + query
                    .row(i)
                    .map(|(j, v)| v * (v - 2. * mean[j]))
                    .sum::<f64>()
        })
        .sum();
    let held_out_energy_fraction = scores.iter().map(|v| v * v).sum::<f64>() / total;
    let explained_variance_ratio = model.explained_variance_ratio().sum();
    for ratio in [explained_variance_ratio, held_out_energy_fraction] {
        ensure!(
            ratio > 0. && ratio <= 1.,
            "invalid retained energy: {ratio}"
        );
    }
    let outcome = Outcome {
        train_nnz,
        test_nnz: query.nnz(),
        model_sha256: hash_values(
            mean.iter()
                .chain(axes)
                .chain(model.singular_values())
                .chain(model.explained_variance())
                .chain(model.explained_variance_ratio())
                .copied()
                .chain([model.noise_variance()]),
        ),
        scores_sha256: hash_values(scores),
        explained_variance_ratio,
        held_out_energy_fraction,
        max_orthogonality_error,
    };
    serde_json::to_writer(
        io::stdout().lock(),
        &Trial {
            fit,
            transform,
            outcome,
        },
    )?;
    Ok(())
}

pub fn run() -> Result<()> {
    let args = Options::parse_from(env::args().skip(1));
    let Some(builds) = args.builds.prepare()? else {
        return Ok(());
    };
    let before = hashes(&builds)?;
    if let [a, b] = before.as_slice() {
        ensure!(
            a["sha256"] != b["sha256"],
            "identical workers; rebuild one checkout"
        );
    }
    crate::cache::RCV1.verify()?;
    let (name, _, _, train, test, features) = Case::Rcv1.spec();
    let job = Job {
        case: Case::Rcv1,
        train,
        test,
        features,
        seed: 183,
        threads: args.threads.get(),
        repeats: args.repeats.get(),
        average: None,
        batch_rows: None,
    };
    let data = super::rcv1::prepare(&job)?;
    let request = Request {
        job,
        prepared: Some(data.dir.path().to_owned()),
    };
    let mut reference = None;
    let mut runs = Vec::new();
    let mut order: Vec<_> = builds.iter().collect();
    for round in 1..=args.rounds.get() {
        for (build, path) in &order {
            let trial: Trial = crate::invoke(Command::new(path).arg("__pca"), &request)?;
            if let Some(expected) = &reference {
                ensure!(
                    *expected == trial.outcome,
                    "model or held-out scores changed in {build} round {round}"
                );
            } else {
                reference = Some(trial.outcome);
            }
            println!(
                "{name} {build} round {round}: {:.2} ms fit, {:.2} ms transform",
                trial.fit.median_ms, trial.transform.median_ms
            );
            runs.push(json!({"round": round, "build": build, "fit": trial.fit, "transform": trial.transform}));
        }
        order.reverse();
    }
    ensure!(
        hashes(&builds)? == before,
        "a worker changed during the run"
    );
    let report = json!({"dataset": name, "components": RANK, "job": request.job,
        "builds": before, "results": reference, "runs": runs});
    let text = serde_json::to_string_pretty(&report)?;
    if let Some(path) = args.builds.output {
        writeln!(File::create_new(path)?, "{text}")?;
    } else {
        println!("{text}");
    }
    Ok(())
}
