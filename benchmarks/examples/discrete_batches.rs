//! Sparse documents in successive batches. Compare the entire stream with
//! one fit on the same counts, then check predictions on fresh documents.
use anyhow::{Error, Result, ensure};
use clap::Parser;
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, builds::hash_values, measure};
use sklearn_rust::{
    Labels,
    csr::CsrMatrix,
    naive_bayes::{BernoulliNB, ComplementNB, MultinomialNB},
};
use std::collections::BTreeMap;

mod paired;

const SEED: u64 = 174;
const TERMS: usize = 8;
const CLASSES: usize = 12;
const BATCHES: usize = 8;
const QUERIES: usize = 16_385;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value_t = 32_768)]
    batch_rows: usize,
    #[arg(long, default_value_t = 65_536)]
    width: usize,
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
enum Method {
    Multinomial,
    Bernoulli,
    Complement,
}

#[derive(Serialize, Deserialize)]
struct Job {
    method: Method,
    batch_rows: usize,
    width: usize,
    repeats: usize,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    fit: Phase,
    inputs_sha256: String,
    state_sha256: String,
    predictions_sha256: String,
}

// One term per non-overlapping range. The first term carries a noisy
// class signal. Integer counts allow exact one-shot checks across batches.
fn batch(rows: usize, width: usize, rng: &mut StdRng) -> Result<(CsrMatrix, Labels)> {
    let mut indices = Vec::with_capacity(rows * TERMS);
    let mut values = Vec::with_capacity(rows * TERMS);
    let y = Labels::from_shape_fn(rows, |_| {
        let label = rng.random_range(0..CLASSES);
        for j in 0..TERMS {
            let id = if j == 0 && rng.random_bool(0.75) {
                label
            } else {
                rng.random_range(j * width / TERMS..(j + 1) * width / TERMS)
            };
            indices.push(id);
            values.push(rng.random_range(1..=4) as f64);
        }
        label
    });
    let offsets = (0..=rows).map(|i| i * TERMS).collect();
    let x = CsrMatrix::new((rows, width), offsets, indices, values).map_err(Error::msg)?;
    Ok((x, y))
}

fn worker(job: Job) -> Result<Trial> {
    let mut rng = StdRng::seed_from_u64(SEED);
    let data = (0..BATCHES)
        .map(|_| batch(job.batch_rows, job.width, &mut rng))
        .collect::<Result<Vec<_>>>()?;
    let rows = BATCHES * job.batch_rows;
    let classes = (0..CLASSES).collect::<Vec<_>>();
    let start = |x: &CsrMatrix, y: &Labels| {
        match job.method {
            Method::Multinomial => MultinomialNB::new(0.75).fit_with_classes(x, y, &classes),
            Method::Bernoulli => BernoulliNB::new(0.75).fit_with_classes(x, y, &classes),
            Method::Complement => ComplementNB::new(0.75).fit_with_classes(x, y, &classes),
        }
        .map_err(Error::msg)
    };
    let (fit, model) = measure(rows, job.repeats, || {
        let mut model = start(&data[0].0, &data[0].1)?;
        for (x, y) in &data[1..] {
            model.partial_fit(x, y).map_err(Error::msg)?;
        }
        Ok(model)
    })?;
    drop(data);
    let (x, y) = batch(rows, job.width, &mut StdRng::seed_from_u64(SEED))?;
    let control = start(&x, &y)?;
    ensure!(model.class_count() == control.class_count());
    ensure!(model.feature_count() == control.feature_count());
    ensure!(model.feature_log_prob() == control.feature_log_prob());
    let (q, _) = batch(QUERIES, job.width, &mut StdRng::seed_from_u64(SEED + 1))?;
    let predictions = model.predict_proba(&q).map_err(Error::msg)?;
    ensure!(predictions == control.predict_proba(&q).map_err(Error::msg)?);
    let mut inputs = Sha256::new();
    for &label in &y {
        inputs.update(label.to_le_bytes());
    }
    for matrix in [x, q] {
        let (offsets, columns, values) = matrix.into_parts();
        inputs.update(bytemuck::cast_slice::<_, u8>(&offsets));
        inputs.update(bytemuck::cast_slice::<_, u8>(&columns));
        inputs.update(bytemuck::cast_slice::<_, u8>(&values));
    }
    let state = model
        .class_count()
        .iter()
        .chain(model.class_log_prior())
        .chain(model.feature_count())
        .chain(model.feature_log_prob());
    Ok(Trial {
        fit,
        inputs_sha256: paired::hex(inputs),
        state_sha256: hash_values(state.copied()),
        predictions_sha256: hash_values(predictions.iter().copied()),
    })
}

fn main() -> Result<()> {
    if paired::worker(worker)? {
        return Ok(());
    }
    let args = Args::parse();
    ensure!((128..=131_072).contains(&args.batch_rows));
    ensure!((CLASSES * TERMS..=262_144).contains(&args.width));
    let jobs = [Method::Multinomial, Method::Bernoulli, Method::Complement].map(|method| Job {
        method,
        batch_rows: args.batch_rows,
        width: args.width,
        repeats: args.pairs.repeats.get(),
    });
    let mut known = BTreeMap::new();
    args.pairs.run(
        &jobs,
        serde_json::json!({"seeds":[SEED, SEED+1], "queries":QUERIES, "classes":CLASSES,
            "batches":BATCHES, "terms_per_row":TERMS, "alpha":0.75}),
        |build, round, job, t: &Trial| {
            let hashes = (
                t.inputs_sha256.clone(),
                t.state_sha256.clone(),
                t.predictions_sha256.clone(),
            );
            ensure!(
                known.entry(job.method).or_insert_with(|| hashes.clone()) == &hashes,
                "input, count, likelihood or prediction changed"
            );
            println!(
                "{build} round {round}, {:?}: {:.2} ms, {:.2} MiB",
                job.method, t.fit.median_ms, t.fit.peak_mib
            );
            Ok(())
        },
    )
}
