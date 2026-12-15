//! Isolate hard-vote aggregation from the cost of learning a base estimator.
//! Each member reads one column of independent, precomputed predictions.
use anyhow::{Error, Result, ensure};
use clap::Parser;
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, measure};
use sklearn_rust::{
    Labels, Matrix,
    ensemble::{Trainer, VotingClassifier},
};
use std::collections::BTreeMap;
mod paired;

const TRAIN: usize = 32_768;
const WEIGHTS: [f64; 5] = [2., 1., 2., 1., 1.];

#[derive(Parser)]
struct Args {
    /// Number of independent queries. The older 128-class table uses 1 KiB per row.
    #[arg(long, default_value_t = 131_072)]
    queries: usize,
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Serialize, Deserialize)]
struct Job {
    queries: usize,
    classes: usize,
    repeats: usize,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    predict: Phase,
    inputs_predictions_sha256: String,
}

fn member(column: usize) -> Trainer<usize> {
    Box::new(move |_, _| Ok(Box::new(move |q| Ok(q.column(column).mapv(|x| x as usize)))))
}

fn worker(job: Job) -> Result<Trial> {
    let label = |code| 7 + 3 * code;
    let draw = |n, seed| {
        let mut rng = StdRng::seed_from_u64(seed);
        Matrix::from_shape_fn((n, WEIGHTS.len()), |_| {
            label(rng.random_range(0..job.classes)) as f64
        })
    };
    let x = draw(TRAIN, 173);
    let y = Labels::from_shape_fn(TRAIN, |i| label(i % job.classes));
    let model = VotingClassifier::new((0..WEIGHTS.len()).map(member).collect())
        .with_weights(WEIGHTS.to_vec())
        .fit(&x, &y)
        .map_err(Error::msg)?;
    let q = draw(job.queries, 174);
    let (predict, labels) = measure(job.queries, job.repeats, || {
        model.predict(&q).map_err(Error::msg)
    })?;
    ensure!(labels.len() == job.queries);
    // Validate every row using a sorted map in original label space.
    let mut digest = Sha256::new();
    for v in x.iter().chain(&q) {
        digest.update(v.to_le_bytes());
    }
    for (row, label) in q.rows().into_iter().zip(&labels) {
        let mut totals = BTreeMap::new();
        for (&v, w) in row.iter().zip(WEIGHTS) {
            *totals.entry(v as usize).or_insert(0.) += w;
        }
        let (&best, _) = totals.iter().min_by(|a, b| b.1.total_cmp(a.1)).unwrap();
        ensure!(*label == best, "incorrect winner {label}, expected {best}");
    }
    for &v in y.iter().chain(&labels) {
        digest.update((v as u64).to_le_bytes());
    }
    Ok(Trial {
        predict,
        inputs_predictions_sha256: paired::hex(digest),
    })
}

fn main() -> Result<()> {
    if paired::worker(worker)? {
        return Ok(());
    }
    let args = Args::parse();
    ensure!(
        (1000..=500_000).contains(&args.queries),
        "expected 1,000–500,000 queries"
    );
    let jobs = [2, 128].map(|classes| Job {
        queries: args.queries,
        classes,
        repeats: args.pairs.repeats.get(),
    });
    let mut controls = BTreeMap::new();
    args.pairs.run(
        &jobs,
        serde_json::json!({"train": TRAIN, "seeds": [173, 174], "weights": WEIGHTS}),
        |build, round, job, trial: &Trial| {
            let first = controls
                .entry(job.classes)
                .or_insert_with(|| trial.inputs_predictions_sha256.clone());
            ensure!(
                *first == trial.inputs_predictions_sha256,
                "changed inputs or predictions"
            );
            println!(
                "{build} round {round}, {} classes: {:.3} ms ({:.3} MiB peak)",
                job.classes, trial.predict.median_ms, trial.predict.peak_mib
            );
            Ok(())
        },
    )
}
