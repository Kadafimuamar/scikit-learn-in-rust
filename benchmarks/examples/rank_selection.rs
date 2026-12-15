//! Measure top-k and percentile selection separately from fitting a score
//! function. Compare every retained index with a stable full sort.
use anyhow::{Error, Result, ensure};
use clap::Parser;
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, measure_passes};
use sklearn_rust::{Vector, feature_selection::GenericUnivariateSelect};
use std::{collections::BTreeMap, time::Instant};

mod paired;

const SEED: u64 = 1702;

#[derive(Parser)]
#[command(about = "Compare serial ranking with continuous and repeated scores.")]
struct Args {
    /// Number of features, a multiple of ten from 1,000 to 5,000,000.
    #[arg(long, default_value_t = 100_000)]
    features: usize,
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Job {
    features: usize,
    repeats: usize,
    ties: bool,
    /// None means SelectPercentile(10).
    k: Option<usize>,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    selection: Phase,
    kept: usize,
    indices_sha256: String,
}

fn worker(job: Job) -> Result<Trial> {
    let mut rng = StdRng::seed_from_u64(SEED);
    let scores = Vector::from_shape_fn(job.features, |i| {
        let u = rng.random::<f64>();
        if i.is_multiple_of(113) {
            f64::NAN
        } else if job.ties {
            (64. * u).floor()
        } else {
            u
        }
    });
    let rule = match job.k {
        Some(k) => GenericUnivariateSelect::KBest(k),
        None => GenericUnivariateSelect::Percentile(10.),
    };
    let (selection, fitted) = measure_passes(job.features, job.repeats, |_| {
        let (s, p) = (scores.clone(), Vector::ones(job.features));
        let start = Instant::now();
        let fit = rule.select(s, p).map_err(Error::msg)?;
        Ok((start.elapsed(), fit))
    })?;

    // With width divisible by ten, the 90th percentile lies between the
    // last dropped score and first kept one. Fill ties from the front for
    // the percentile and from the back for k-best.
    let mut expected: Vec<_> = (0..scores.len()).collect();
    if job.k.is_some() {
        expected.reverse();
    }
    let rank = |i: usize| scores[i].max(f64::MIN);
    expected.sort_by(|&i, &j| rank(j).total_cmp(&rank(i)));
    expected.truncate(job.k.unwrap_or(job.features / 10));
    expected.sort_unstable();
    ensure!(fitted.indices == expected, "incorrect support");
    let mut digest = Sha256::new();
    for i in &expected {
        digest.update((*i as u64).to_le_bytes());
    }
    Ok(Trial {
        selection,
        kept: expected.len(),
        indices_sha256: paired::hex(digest),
    })
}

fn main() -> Result<()> {
    if paired::worker(worker)? {
        return Ok(());
    }
    let args = Args::parse();
    ensure!(
        (1_000..=5_000_000).contains(&args.features) && args.features.is_multiple_of(10),
        "expected a multiple of 10 from 1000 to 5000000"
    );
    let mut jobs = Vec::new();
    for ties in [false, true] {
        for k in [Some(10), Some(args.features / 10), None] {
            jobs.push(Job {
                features: args.features,
                repeats: args.pairs.repeats.get(),
                k,
                ties,
            });
        }
    }
    let mut digests = BTreeMap::new();
    args.pairs.run(
        &jobs,
        serde_json::json!({"seed":SEED, "percentile":10}),
        |build, round, job, result: &Trial| {
            let first = digests
                .entry((job.ties, job.k))
                .or_insert_with(|| result.indices_sha256.clone());
            ensure!(*first == result.indices_sha256, "selected indices changed");
            let rule = job
                .k
                .map_or_else(|| "percentile 10".to_owned(), |k| format!("k={k}"));
            println!(
                "{build} round {round} ties={} {rule} kept {}: {:.3} ms",
                job.ties, result.kept, result.selection.median_ms
            );
            Ok(())
        },
    )
}
