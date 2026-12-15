//! Fixed binary pixels, a short final batch and fresh held-out images.
use anyhow::{Error, Result, ensure};
use clap::Parser;
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, builds::hash_values, measure};
use sklearn_rust::{
    Matrix,
    neural_network::{BernoulliRBM, RbmOptions},
};
use std::collections::BTreeMap;

mod paired;

const SEED: u32 = 158;
const WIDTH: usize = 256;
const HIDDEN: usize = 48;
const QUERIES: usize = 4097;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value_t = 32_771)]
    rows: usize,
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Serialize, Deserialize)]
struct Job {
    rows: usize,
    batch: usize,
    repeats: usize,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    fit: Phase,
    transform: Phase,
    inputs_sha256: String,
    state_sha256: String,
    activations_sha256: String,
}

fn pixels(rows: usize, seed: u32) -> Matrix {
    let mut rng = StdRng::seed_from_u64(seed.into());
    // A vertical stripe at a different location in each of 16 classes.
    Matrix::from_shape_fn((rows, WIDTH), |(i, j)| {
        f64::from(rng.random_bool(if i % 16 == j % 16 { 0.8 } else { 0.03 }))
    })
}

fn worker(job: Job) -> Result<Trial> {
    let x = pixels(job.rows, SEED);
    let cfg = BernoulliRBM {
        options: RbmOptions {
            n_components: HIDDEN,
            learning_rate: 0.01,
            batch_size: job.batch,
            n_iter: 1,
            seed: SEED,
        },
    };
    let (fit, model) = measure(job.rows, job.repeats, || cfg.fit(&x).map_err(Error::msg))?;
    let q = pixels(QUERIES, SEED + 1);
    let (transform, predictions) = measure(QUERIES, job.repeats, || {
        model.transform(&q).map_err(Error::msg)
    })?;
    let mut inputs = Sha256::new();
    for a in [&x, &q] {
        inputs.update(bytemuck::cast_slice::<_, u8>(a.as_slice().unwrap()));
    }
    let state = model
        .components()
        .iter()
        .chain(model.hidden_bias())
        .chain(model.visible_bias())
        .chain(model.chain());
    Ok(Trial {
        fit,
        transform,
        inputs_sha256: paired::hex(inputs),
        state_sha256: hash_values(state.copied()),
        activations_sha256: hash_values(predictions.iter().copied()),
    })
}

fn main() -> Result<()> {
    if paired::worker(worker)? {
        return Ok(());
    }
    let args = Args::parse();
    ensure!((256..=262_144).contains(&args.rows));
    let jobs = [16, 256].map(|batch| Job {
        rows: args.rows,
        batch,
        repeats: args.pairs.repeats.get(),
    });
    let mut known = BTreeMap::new();
    args.pairs.run(
        &jobs,
        serde_json::json!({"seeds":[SEED,SEED+1], "queries":QUERIES, "hidden":HIDDEN,
            "width":WIDTH, "learning_rate":0.01, "epochs":1}),
        |build, round, job, trial: &Trial| {
            let hashes = (
                trial.inputs_sha256.clone(),
                trial.state_sha256.clone(),
                trial.activations_sha256.clone(),
            );
            ensure!(
                known.entry(job.batch).or_insert_with(|| hashes.clone()) == &hashes,
                "pixels, model, chain or activations changed"
            );
            println!(
                "{build} round {round}, batch {}: {:.2} ms, {:.2} MiB; transform {:.2} ms",
                job.batch, trial.fit.median_ms, trial.fit.peak_mib, trial.transform.median_ms
            );
            Ok(())
        },
    )
}
