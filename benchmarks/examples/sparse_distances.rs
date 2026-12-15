//! Matched ordinary-scale controls for sparse Euclidean scans. All coordinates
//! are dyadic; sums of squared differences fit in 53 bits before the root.
use anyhow::{Error, Result, ensure};
use clap::Parser;
use rand::{Rng, SeedableRng, rngs::StdRng, seq::index};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, measure};
use sklearn_rust::{
    Labels,
    cluster::{AgglomerativeClustering, Linkage},
    csr::{CsrMatrix, Features},
    semi_supervised::{Affinity, LabelSpreading, UNLABELED},
};
use std::collections::BTreeMap;

mod paired;

const SEED: u64 = 169;
const K: usize = 11;
const STORED: usize = 8;
const WIDE: usize = 65_536;
const NARROW: usize = 128;

#[derive(Parser)]
#[command(about = "Single linkage and k-NN label spreading on sparse rows.")]
struct Args {
    /// Training rows. A full scan is quadratic.
    #[arg(long, default_value_t = 4096)]
    rows: usize,
    /// Independent query rows for each graph.
    #[arg(long, default_value_t = 2048)]
    queries: usize,
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
enum Method {
    Single,
    Sparse,
    Mixed,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Job {
    method: Method,
    rows: usize,
    queries: usize,
    repeats: usize,
}

#[derive(Clone, Serialize, Deserialize, PartialEq)]
struct Outcome {
    fit_sha256: String,
    probabilities_sha256: Option<String>,
    correct: Option<usize>,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    fit: Phase,
    inference: Option<Phase>,
    outcome: Outcome,
}

// The first coordinate carries a noisy binary signal. Seven other entries
// occupy random distinct columns, so supports vary even within a class.
fn data(rows: usize, width: usize, seed: u64) -> Result<(CsrMatrix, Labels)> {
    const UNIT: i32 = 1 << 19;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut cols = Vec::with_capacity(rows * STORED);
    let mut values = Vec::with_capacity(rows * STORED);
    let mut labels = Labels::zeros(rows);
    for label in &mut labels {
        *label = usize::from(rng.random::<bool>());
        let signal = if *label == 0 { -UNIT / 2 } else { UNIT / 2 };
        cols.push(0);
        values.push(f64::from(signal + rng.random_range(-UNIT..UNIT)) / f64::from(UNIT));
        let mut noise = index::sample(&mut rng, width - 1, STORED - 1).into_vec();
        noise.sort_unstable();
        for j in noise {
            cols.push(j + 1);
            values.push(f64::from(rng.random_range(-UNIT..UNIT)) / f64::from(UNIT));
        }
    }
    let offsets = (0..=rows).map(|i| i * STORED).collect();
    let x = CsrMatrix::new((rows, width), offsets, cols, values).map_err(Error::msg)?;
    Ok((x, labels))
}

fn worker(job: Job) -> Result<Trial> {
    let width = if job.method == Method::Mixed {
        NARROW
    } else {
        WIDE
    };
    let (x, mut y) = data(job.rows, width, SEED)?;
    let mut digest = Sha256::new();
    if job.method == Method::Single {
        let cfg = AgglomerativeClustering {
            linkage: Linkage::Single,
            ..Default::default()
        };
        let (fit, model) = measure(job.rows, job.repeats, || cfg.fit(&x).map_err(Error::msg))?;
        for &id in model.tree.children().iter().chain(&model.labels) {
            digest.update((id as u64).to_le_bytes());
        }
        for &d in model.tree.distances() {
            digest.update(d.to_le_bytes());
        }
        return Ok(Trial {
            fit,
            inference: None,
            outcome: Outcome {
                fit_sha256: paired::hex(digest),
                probabilities_sha256: None,
                correct: None,
            },
        });
    }
    for (i, v) in y.iter_mut().enumerate() {
        if i % 4 != 0 {
            *v = UNLABELED;
        }
    }
    let cfg = LabelSpreading {
        kernel: Affinity::Knn(K),
        ..Default::default()
    };
    let (fit, model) = measure(job.rows, job.repeats, || {
        cfg.fit(&x, &y).map_err(Error::msg)
    })?;
    ensure!(model.converged && model.classes() == [0, 1]);
    digest.update((model.n_iter as u64).to_le_bytes());
    for &v in model.label_distributions() {
        digest.update(v.to_le_bytes());
    }
    let (q, truth) = data(job.queries, width, SEED + 1)?;
    let dense = (job.method == Method::Mixed).then(|| q.to_dense());
    let query = dense.as_ref().map_or(Features::Sparse(&q), Features::Dense);
    let (inference, probabilities) = measure(job.queries, job.repeats, || {
        model.predict_proba(query).map_err(Error::msg)
    })?;
    let mut predictions = Sha256::new();
    for &v in &probabilities {
        ensure!(v.is_finite(), "no labeled mass for a query");
        predictions.update(v.to_le_bytes());
    }
    let correct = probabilities
        .rows()
        .into_iter()
        .zip(truth)
        .filter(|(p, label)| usize::from(p[1] > p[0]) == *label)
        .count();
    Ok(Trial {
        fit,
        inference: Some(inference),
        outcome: Outcome {
            fit_sha256: paired::hex(digest),
            probabilities_sha256: Some(paired::hex(predictions)),
            correct: Some(correct),
        },
    })
}

fn main() -> Result<()> {
    if paired::worker(worker)? {
        return Ok(());
    }
    let args = Args::parse();
    ensure!((128..=65_536).contains(&args.rows) && (1..=65_536).contains(&args.queries));
    let jobs = [Method::Single, Method::Sparse, Method::Mixed].map(|method| Job {
        method,
        rows: args.rows,
        queries: args.queries,
        repeats: args.pairs.repeats.get(),
    });
    let mut controls = BTreeMap::new();
    args.pairs.run(
        &jobs,
        serde_json::json!({"seeds":[SEED, SEED+1], "k":K, "stored":STORED, "wide":WIDE, "narrow":NARROW}),
        |build, round, job, trial: &Trial| {
            let first = controls.entry(job.method).or_insert_with(|| trial.outcome.clone());
            ensure!(*first == trial.outcome, "tree, distributions or predictions changed");
            let queries = match (&trial.inference, trial.outcome.correct) {
                (Some(p), Some(correct)) => format!(
                    ", predict {:.2} ms ({correct}/{} correct)", p.median_ms, job.queries
                ),
                _ => String::new(),
            };
            println!(
                "{build} round {round} {:?}: fit {:.2} ms, {:.2} MiB extra{queries}",
                job.method, trial.fit.median_ms, trial.fit.extra_mib
            );
            Ok(())
        },
    )
}
