//! How much does the representation of a validation plan cost?
//! The same five splits are either implicit or supplied as row indices.
use anyhow::{Error, Result, ensure};
use clap::Parser;
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, builds::hash_values, measure};
use sklearn_rust::{
    Matrix, Vector,
    csr::Features,
    linear_model::{AlphaGrid, LassoCV, PathOptions},
    model_selection::Split,
};
use std::collections::BTreeMap;

mod paired;

const SEED: u64 = 156;
const HOLDOUT: usize = 50_000;
const FOLDS: usize = 5;
const COLS: usize = 16;
const ALPHAS: [f64; 3] = [0.3, 0.05, 0.005];

#[derive(Parser)]
#[command(about = "Weighted LassoCV: implicit, explicit and shuffled five-fold training.")]
struct Args {
    #[arg(long, default_value_t = 200_003)]
    rows: usize,
    /// Zero small feature values and fit the resulting 20%-dense design as CSR.
    #[arg(long)]
    sparse: bool,
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum Plan {
    Implicit,
    Explicit,
    Shuffled,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Job {
    plan: Plan,
    sparse: bool,
    rows: usize,
    repeats: usize,
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
struct Outcome {
    input_sha256: String,
    indices_sha256: String,
    scores_sha256: String,
    state_sha256: String,
    prediction_sha256: String,
    alpha: f64,
    holdout_mse: f64,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    index_bytes: usize,
    fit: Phase,
    outcome: Outcome,
}

fn data(rows: usize, seed: u64, sparse: bool) -> (Matrix, Vector, Vector) {
    let mut rng = StdRng::seed_from_u64(seed);
    let x = Matrix::from_shape_fn((rows, COLS), |_| {
        let v = rng.random_range(-1_f64..1.);
        if sparse && v.abs() < 0.8 { 0. } else { v }
    });
    let y = Vector::from_shape_fn(rows, |i| {
        1. + x[[i, 0]] - 0.8 * x[[i, 4]] + 0.3 * x[[i, 13]] + rng.random_range(-0.5..0.5)
    });
    let w = Vector::from_shape_fn(rows, |_| rng.random_range(0.1..2.));
    (x, y, w)
}

fn splits(n: usize, shuffle: bool) -> Vec<Split> {
    let mut ids: Vec<_> = (0..n).collect();
    if shuffle {
        ids.shuffle(&mut StdRng::seed_from_u64(SEED + 2));
    }
    let mut start = 0;
    (0..FOLDS)
        .map(|f| {
            let end = start + n / FOLDS + usize::from(f < n % FOLDS);
            let split = Split {
                train: [&ids[..start], &ids[end..]].concat(),
                test: ids[start..end].to_vec(),
            };
            start = end;
            split
        })
        .collect()
}

fn worker(job: Job) -> Result<Trial> {
    let (x, y, w) = data(job.rows, SEED, job.sparse);
    let input_sha256 = hash_values(x.iter().chain(&y).chain(&w).copied());
    let csr;
    let design = if job.sparse {
        csr = Features::from(&x).to_csr().map_err(Error::msg)?;
        drop(x);
        Features::from(&csr)
    } else {
        Features::from(&x)
    };
    let explicit =
        (job.plan != Plan::Implicit).then(|| splits(job.rows, job.plan == Plan::Shuffled));
    let cfg = LassoCV {
        options: PathOptions {
            alphas: AlphaGrid::Fixed(ALPHAS.to_vec()),
            cv: FOLDS,
            tol: 1e-8,
            parallel_folds: 2,
            ..Default::default()
        },
        ..Default::default()
    };
    let (fit, selected) = measure(job.rows, job.repeats, || {
        match &explicit {
            None => cfg.fit_with_sample_weight(design, &y, &w),
            Some(rows) => cfg.fit_with_splits(design, &y, rows, Some(&w)),
        }
        .map_err(Error::msg)
    })?;
    ensure!(selected.converged, "final refit did not converge");
    let (query, truth, _) = data(HOLDOUT, SEED + 1, job.sparse);
    let predictions = selected.predict(&query).map_err(Error::msg)?;
    let holdout_mse = (&predictions - truth).mapv(|v| v * v).mean().unwrap();
    ensure!(holdout_mse.is_finite(), "invalid holdout loss");
    // Construct the equivalent control indices only after timing and RSS.
    let mut indices = Sha256::new();
    let index_bytes = explicit
        .as_ref()
        .map_or(0, |_| job.rows * FOLDS * size_of::<usize>());
    for split in explicit.unwrap_or_else(|| splits(job.rows, false)) {
        for rows in [split.train, split.test] {
            indices.update(rows.len().to_le_bytes());
            for i in rows {
                indices.update(i.to_le_bytes());
            }
        }
    }
    Ok(Trial {
        index_bytes,
        fit,
        outcome: Outcome {
            input_sha256,
            indices_sha256: paired::hex(indices),
            scores_sha256: hash_values(selected.paths[0].mse.iter().copied()),
            state_sha256: hash_values(selected.coef.iter().copied().chain([selected.intercept])),
            prediction_sha256: hash_values(predictions.iter().copied()),
            alpha: selected.alpha,
            holdout_mse,
        },
    })
}

fn main() -> Result<()> {
    if paired::worker(worker)? {
        return Ok(());
    }
    let args = Args::parse();
    ensure!(
        (1000..=1_000_000).contains(&args.rows),
        "expected 1,000–1,000,000 rows"
    );
    let jobs = [Plan::Implicit, Plan::Explicit, Plan::Shuffled].map(|plan| Job {
        plan,
        sparse: args.sparse,
        rows: args.rows,
        repeats: args.pairs.repeats.get(),
    });
    let mut controls = BTreeMap::new();
    args.pairs.run(
        &jobs,
        serde_json::json!({"seed":SEED, "holdout":HOLDOUT, "folds":FOLDS, "columns":COLS,
                           "alphas":ALPHAS, "parallel_folds":2, "index_construction_timed":false}),
        |build, round, job, trial: &Trial| {
            let first = controls.entry(job.plan == Plan::Shuffled).or_insert_with(|| trial.outcome.clone());
            ensure!(*first == trial.outcome, "input, validation scores, refit or holdout changed");
            println!(
                "{build} round {round} {:?}: {:.2} ms, {:.2} MiB peak, {:.2} MiB extra, holdout MSE {:.6}",
                job.plan, trial.fit.median_ms, trial.fit.peak_mib, trial.fit.extra_mib, trial.outcome.holdout_mse
            );
            Ok(())
        },
    )
}
