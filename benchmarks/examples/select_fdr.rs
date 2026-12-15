//! Profile the step-up rule on precomputed p-values, independent of scoring.
use anyhow::{Error, Result, ensure};
use clap::Parser;
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, measure_passes};
use sklearn_rust::{Vector, feature_selection::GenericUnivariateSelect};
use std::{collections::BTreeMap, time::Instant};

mod paired;

const ALPHA: f64 = 0.05;
const SEED: u64 = 1701;

#[derive(Parser)]
#[command(about = "Compare serial SelectFdr on wide families with few or many discoveries.")]
struct Args {
    /// Number of precomputed tests per call, from 1,000 to 5,000,000.
    #[arg(long, default_value_t = 100_000)]
    features: usize,
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Job {
    features: usize,
    repeats: usize,
    signal_stride: usize,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    selection: Phase,
    kept: usize,
    indices_sha256: String,
}

fn worker(job: Job) -> Result<Trial> {
    let mut rng = StdRng::seed_from_u64(SEED);
    let p = Vector::from_shape_fn(job.features, |i| {
        let uniform = rng.random::<f64>();
        if i.is_multiple_of(113) {
            f64::NAN
        } else if i.is_multiple_of(job.signal_stride) {
            uniform * 1e-6
        } else {
            uniform
        }
    });
    // The public API takes ownership of both vectors. Prepare each pair
    // before the clock starts and include it in that pass's sampled RSS.
    let (selection, fitted) = measure_passes(job.features, job.repeats, |_| {
        let (scores, values) = (Vector::ones(job.features), p.clone());
        let start = Instant::now();
        let fit = GenericUnivariateSelect::Fdr(ALPHA)
            .select(scores, values)
            .map_err(Error::msg)?;
        Ok((start.elapsed(), fit))
    })?;
    // Independent full sort with the pinned order of arithmetic. Undefined
    // tests stay in the denominator and never contribute a discovery.
    let mut sorted: Vec<_> = p.iter().copied().filter(|v| v.is_finite()).collect();
    sorted.sort_by(f64::total_cmp);
    let step = ALPHA / job.features as f64;
    let mut cutoff = -1.;
    for (i, &value) in sorted.iter().enumerate() {
        if value <= step * (i + 1) as f64 {
            cutoff = value;
        }
    }
    let expected = (0..job.features).filter(|&i| p[i] <= cutoff);
    ensure!(
        fitted.indices.iter().copied().eq(expected),
        "incorrect discoveries"
    );
    let mut digest = Sha256::new();
    for &i in &fitted.indices {
        digest.update((i as u64).to_le_bytes());
    }
    Ok(Trial {
        selection,
        kept: fitted.indices.len(),
        indices_sha256: paired::hex(digest),
    })
}

fn main() -> Result<()> {
    if paired::worker(worker)? {
        return Ok(());
    }
    let args = Args::parse();
    ensure!(
        (1_000..=5_000_000).contains(&args.features),
        "expected 1000–5000000 tests"
    );
    let cases = [128, 2].map(|signal_stride| Job {
        features: args.features,
        repeats: args.pairs.repeats.get(),
        signal_stride,
    });
    let mut digests = BTreeMap::new();
    args.pairs.run(
        &cases,
        serde_json::json!({"seed":SEED, "alpha":ALPHA}),
        |build, round, job, result: &Trial| {
            let first = digests
                .entry(job.signal_stride)
                .or_insert_with(|| result.indices_sha256.clone());
            ensure!(*first == result.indices_sha256, "selected indices changed");
            println!(
                "{build} round {round} stride {} kept {} of {}: {:.3} ms",
                job.signal_stride, result.kept, job.features, result.selection.median_ms
            );
            Ok(())
        },
    )
}
