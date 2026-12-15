//! End-to-end stratified selection with a small, real classifier. The test
//! split is generated with an independent seed after the fit measurement.
use anyhow::{Error, Result, ensure};
use clap::Parser;
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, measure};
use sklearn_rust::{
    Labels, Matrix,
    feature_selection::{RFECV, SequentialFeatureSelector},
    metrics::native::accuracy_score,
    neighbors::NearestCentroid,
};
use std::collections::BTreeMap;

mod paired;

const HOLDOUT: usize = 50_000;
const SEED: u64 = 155;
const EFFECTS: [f64; 8] = [0.75, 0., -0.55, 0., 0., 0.3, 0., 0.];

#[derive(Parser)]
#[command(about = "Five-fold selection with ordered binary labels and a nearest-centroid model.")]
struct Args {
    /// Training rows per fit, from 1,000 to 1,000,000.
    #[arg(long, default_value_t = 100_000)]
    rows: usize,
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
enum Method {
    Recursive,
    Forward,
    Backward,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Job {
    rows: usize,
    repeats: usize,
    method: Method,
}

#[derive(Clone, Serialize, Deserialize, PartialEq)]
struct Outcome {
    indices: Vec<usize>,
    ranking: Vec<usize>,
    scores: Vec<f64>,
    accuracy: f64,
    predictions_sha256: String,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    fit: Phase,
    outcome: Outcome,
}

fn data(rows: usize, seed: u64) -> (Matrix, Labels) {
    let mut rng = StdRng::seed_from_u64(seed);
    let y = Labels::from_shape_fn(rows, |i| usize::from(i >= rows * 2 / 3));
    let x = Matrix::from_shape_fn((rows, EFFECTS.len()), |(i, j)| {
        rng.random_range(-1.0..1.0) + y[i] as f64 * EFFECTS[j]
    });
    (x, y)
}

fn worker(job: Job) -> Result<Trial> {
    let (x, y) = data(job.rows, SEED);
    let train = NearestCentroid::fit;
    let score = |m: &NearestCentroid, x: &Matrix, y: &Labels| accuracy_score(y, &m.predict(x)?);
    let (fit, selected) = measure(job.rows, job.repeats, || {
        match job.method {
            Method::Recursive => RFECV::default().fit_classification(
                &x,
                &y,
                train,
                |m| Ok(&m.centroids().row(1) - &m.centroids().row(0)),
                score,
            ),
            method => {
                let backward = method == Method::Backward;
                SequentialFeatureSelector {
                    n_features: Some(if backward { EFFECTS.len() - 2 } else { 2 }),
                    backward,
                    folds: 5,
                }
                .fit_classification(&x, &y, train, score)
            }
        }
        .map_err(Error::msg)
    })?;
    let (query, truth) = data(HOLDOUT, SEED + 1);
    let model = train(&selected.transform(&x).map_err(Error::msg)?, &y).map_err(Error::msg)?;
    let predictions = model
        .predict(&selected.transform(&query).map_err(Error::msg)?)
        .map_err(Error::msg)?;
    let accuracy = accuracy_score(&truth, &predictions).map_err(Error::msg)?;
    let mut digest = Sha256::new();
    for &label in &predictions {
        digest.update([label as u8]);
    }
    Ok(Trial {
        fit,
        outcome: Outcome {
            indices: selected.indices,
            ranking: selected.ranking,
            scores: selected.cv_scores,
            accuracy,
            predictions_sha256: paired::hex(digest),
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
        "expected 1000–1000000 rows"
    );
    let jobs = [Method::Recursive, Method::Forward, Method::Backward].map(|method| Job {
        rows: args.rows,
        repeats: args.pairs.repeats.get(),
        method,
    });
    let mut controls = BTreeMap::new();
    args.pairs.run(
        &jobs,
        serde_json::json!({"holdout": HOLDOUT, "seed": SEED, "effects": EFFECTS, "folds": 5}),
        |build, round, job, trial: &Trial| {
            let first = controls
                .entry(job.method)
                .or_insert_with(|| trial.outcome.clone());
            ensure!(*first == trial.outcome, "selection or predictions changed");
            println!(
                "{build} round {round} {:?}: {:.2} ms, {:.2} MiB extra, accuracy {:.5}",
                job.method, trial.fit.median_ms, trial.fit.extra_mib, trial.outcome.accuracy
            );
            Ok(())
        },
    )
}
