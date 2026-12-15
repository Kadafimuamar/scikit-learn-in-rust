//! Compare histogram training on ordinary and partially weighted labels.
//! Hash the fitted trees, training trace and independent held-out scores.
use anyhow::{Error, Result, ensure};
use clap::Parser;
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, measure};
use sklearn_rust::{
    Labels, Matrix, Vector,
    ensemble::{HistGradientBoostingClassifier, HistNode},
};
use std::collections::BTreeMap;

mod paired;

const WIDTH: usize = 8;
const QUERIES: usize = 32_769;
const SEED: u64 = 160;
const STAGES: usize = 8;
const LEAVES: usize = 12;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value_t = 131_072)]
    rows: usize,
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Serialize, Deserialize)]
struct Job {
    rows: usize,
    masked: bool,
    repeats: usize,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    fit: Phase,
    classes: Vec<usize>,
    loss: Vec<f64>,
    correct: usize,
    inputs_model_predictions_sha256: String,
}

fn samples(n: usize, seed: u64) -> (Matrix, Labels) {
    let mut rng = StdRng::seed_from_u64(seed);
    let x = Matrix::from_shape_fn((n, WIDTH), |(_, j)| {
        if j > 1 && rng.random_ratio(1, 16) {
            f64::NAN
        } else {
            rng.random_range(0..32) as f64
        }
    });
    let y = Labels::from_shape_fn(n, |i| {
        let signal = x[[i, 0]] + x[[i, 1]] + if x[[i, 2]].is_nan() { 10. } else { 0. };
        if signal + rng.random_range(-8.0..8.0) > 31. {
            101
        } else {
            7
        }
    });
    (x, y)
}

fn worker(job: Job) -> Result<Trial> {
    let (x, mut y) = samples(job.rows, SEED);
    let mut weights = Vector::ones(job.rows);
    if job.masked {
        for i in (0..job.rows).step_by(5) {
            y[i] = 29;
            weights[i] = 0.;
        }
    }
    let cfg = HistGradientBoostingClassifier::new()
        .with_random_state(SEED)
        .with_max_iter(STAGES)
        .with_max_leaf_nodes(Some(LEAVES))
        .with_early_stopping(false);
    let (fit, model) = measure(job.rows, job.repeats, || {
        cfg.fit_with_sample_weight(&x, &y, &weights)
            .map_err(Error::msg)
    })?;
    let classes = model.classes().to_vec();
    ensure!(
        classes
            == if job.masked {
                vec![7, 29, 101]
            } else {
                vec![7, 101]
            }
    );
    ensure!(model.n_iter() == STAGES && model.train_loss.len() == STAGES + 1);
    let (q, truth) = samples(QUERIES, SEED + 1);
    let labels = model.predict(&q).map_err(Error::msg)?;
    let probabilities = model.predict_proba(&q).map_err(Error::msg)?;
    ensure!(probabilities.dim() == (QUERIES, classes.len()));
    for (row, &label) in probabilities.rows().into_iter().zip(&labels) {
        ensure!((row.sum() - 1.).abs() < 1e-12 && row.iter().all(|&p| p > 0.));
        ensure!(
            label
                == if row[0] >= row[classes.len() - 1] {
                    7
                } else {
                    101
                }
        );
        if job.masked {
            ensure!(row[1] < 1e-12);
        }
    }
    let correct = labels.iter().zip(&truth).filter(|(a, b)| a == b).count();
    let mut digest = Sha256::new();
    for &id in y.iter().chain(&truth).chain(&labels).chain(&classes) {
        digest.update((id as u64).to_le_bytes());
    }
    for &v in x
        .iter()
        .chain(&weights)
        .chain(&q)
        .chain(&probabilities)
        .chain(model.baseline())
        .chain(&model.train_loss)
        .chain(model.feature_importances())
    {
        digest.update(v.to_le_bytes());
    }
    for cuts in model.bin_thresholds() {
        digest.update((cuts.len() as u64).to_le_bytes());
        for &v in cuts {
            digest.update(v.to_le_bytes());
        }
    }
    for tree in model.trees() {
        digest.update((tree.nodes().len() as u64).to_le_bytes());
        for node in tree.nodes() {
            match *node {
                HistNode::Split {
                    feature,
                    threshold,
                    missing_left,
                    left,
                    gain,
                } => {
                    digest.update([0, u8::from(missing_left)]);
                    digest.update((feature as u64).to_le_bytes());
                    digest.update(threshold.to_le_bytes());
                    digest.update((left as u64).to_le_bytes());
                    digest.update(gain.to_le_bytes());
                }
                HistNode::Leaf { value, count } => {
                    digest.update([1]);
                    digest.update(value.to_le_bytes());
                    digest.update((count as u64).to_le_bytes());
                }
            }
        }
    }
    Ok(Trial {
        fit,
        classes,
        correct,
        loss: model.train_loss.clone(),
        inputs_model_predictions_sha256: paired::hex(digest),
    })
}

fn main() -> Result<()> {
    if paired::worker(worker)? {
        return Ok(());
    }
    let args = Args::parse();
    ensure!(
        (1_000..=1_000_000).contains(&args.rows),
        "expected 1,000–1,000,000 training rows"
    );
    let jobs = [false, true].map(|masked| Job {
        rows: args.rows,
        masked,
        repeats: args.pairs.repeats.get(),
    });
    let mut controls = BTreeMap::new();
    args.pairs.run(
        &jobs,
        serde_json::json!({"seeds": [SEED, SEED+1], "queries": QUERIES, "features": WIDTH,
                           "stages": STAGES, "max_leaf_nodes": LEAVES}),
        |build, round, job, t: &Trial| {
            let hash = &t.inputs_model_predictions_sha256;
            let first = controls.entry(job.masked).or_insert_with(|| hash.clone());
            ensure!(first == hash, "inputs, trees, loss or predictions changed");
            println!(
                "{build} round {round}, masked={}: {:.2} ms ({:.2} MiB peak), {}/{QUERIES} correct",
                job.masked, t.fit.median_ms, t.fit.peak_mib, t.correct
            );
            Ok(())
        },
    )
}
