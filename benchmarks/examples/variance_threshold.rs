//! Compare feature selection on identical packed and padded sensor rows.
//! `cargo run --release --locked -p sklearn-bench --example variance_threshold -- --help`
use anyhow::{Error, Result, ensure};
use clap::Parser;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, measure};
use sklearn_rust::{Axis, Matrix, feature_selection::VarianceThreshold};
mod paired;

const SPREAD: [f64; 16] = [
    0., 0.125, 1., 10., 0., 0.5, 2., 4., 0., 1., 0.25, 16., 0., 0.0625, 1.5, 8.,
];
const HOLDOUT: usize = 50_000;

#[derive(Parser)]
#[command(about = "Profile the zero and positive variance cutoffs in fresh Rust workers.")]
struct Args {
    /// Even number of training rows, from 1,000 to 2,000,000.
    #[arg(long, default_value_t = 200_000)]
    train_rows: usize,
    /// Omit one in 16 training pairs for every third sensor; also test held-out NaNs.
    #[arg(long)]
    missing: bool,
    /// Move the omissions to the last 1/16 of training. Keep the same holdout.
    #[arg(long, conflicts_with = "missing")]
    late_missing: bool,
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Job {
    rows: usize,
    repeats: usize,
    padded: bool,
    threshold: f64,
    #[serde(default)]
    missing: bool,
    #[serde(default)]
    late_missing: bool,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    fit: Phase,
    transform: Phase,
    variances: Vec<f64>,
    indices: Vec<usize>,
    selected_sha256: String,
    // A frozen worker predating this option would silently ignore it.
    #[serde(default)]
    late_missing: bool,
}

fn sensors(job: Job, training: bool) -> Matrix {
    let rows = if training { job.rows } else { HOLDOUT };
    let width = SPREAD.len() + usize::from(job.padded);
    let mut x = Matrix::from_shape_fn((rows, width), |(i, j)| {
        let omit = if !training {
            (i + 7 * j) % 29 == 0
        } else if job.late_missing {
            j % 3 == 0 && i >= rows - 2 * (rows / 32)
        } else {
            j % 3 == 0 && (i / 2 + j) % 16 == 0
        };
        if j == SPREAD.len() || (job.missing && omit) {
            f64::NAN
        } else if training {
            // Opposite deviations in each pair give exact dyadic variances.
            let positive = (i ^ ((i / 2) >> (j % 8))) & 1 == 0;
            j as f64 + if positive { SPREAD[j] } else { -SPREAD[j] }
        } else {
            // Even training constants vary on this independent holdout.
            (17 * i + j) as f64 / 32.
        }
    });
    x.slice_axis_inplace(Axis(1), (..SPREAD.len()).into());
    x
}

fn worker(job: Job) -> Result<Trial> {
    let x = sensors(job, true);
    ensure!(x.is_standard_layout() != job.padded);
    let (fit, mask) = measure(job.rows, job.repeats, || {
        VarianceThreshold(job.threshold).fit(&x).map_err(Error::msg)
    })?;
    drop(x);
    let expected: Vec<_> = (0..SPREAD.len())
        .filter(|&j| SPREAD[j].powi(2) > job.threshold)
        .collect();
    ensure!(mask.indices() == expected, "incorrect training support");
    let query = sensors(job, false);
    let (transform, selected) = measure(HOLDOUT, job.repeats, || {
        mask.transform(&query).map_err(Error::msg)
    })?;
    ensure!(selected.dim() == (HOLDOUT, expected.len()));
    let mut digest = Sha256::new();
    for ((i, j), &value) in selected.indexed_iter() {
        ensure!(value.to_bits() == query[[i, expected[j]]].to_bits());
        digest.update(value.to_le_bytes());
    }
    Ok(Trial {
        fit,
        transform,
        variances: mask.variances().to_vec(),
        indices: expected,
        selected_sha256: paired::hex(digest),
        late_missing: job.late_missing,
    })
}

fn main() -> Result<()> {
    if paired::worker(worker)? {
        return Ok(());
    }
    let args = Args::parse();
    ensure!(
        (1_000..=2_000_000).contains(&args.train_rows) && args.train_rows.is_multiple_of(2),
        "expected an even training size in 1000–2000000"
    );
    let mut jobs = Vec::new();
    for threshold in [0., 1.] {
        for padded in [false, true] {
            jobs.push(Job {
                rows: args.train_rows,
                repeats: args.pairs.repeats.get(),
                padded,
                threshold,
                missing: args.missing || args.late_missing,
                late_missing: args.late_missing,
            });
        }
    }
    let mut digests = [None, None];
    args.pairs.run(
        &jobs, serde_json::json!({"holdout":HOLDOUT, "spreads":SPREAD}),
        |build, round, job, result: &Trial| {
            let Job { threshold, padded, .. } = *job;
            ensure!(result.late_missing == job.late_missing,
                "{build}: use a worker that supports --late-missing");
            let variance = SPREAD.map(|s| s * s);
            let mut statistic = variance;
            for (j, v) in statistic.iter_mut().enumerate() {
                if threshold == 0. && !(job.missing && j % 3 == 0) {
                    *v = v.min(2. * SPREAD[j]);
                }
            }
            // Only a pre-fix baseline may omit the zero-cutoff range cap.
            ensure!(result.variances == statistic || (!job.missing && build == "baseline" && result.variances == variance),
                "{build}: unexpected training statistic");
            let first = digests[threshold as usize].get_or_insert_with(|| result.selected_sha256.clone());
            ensure!(*first == result.selected_sha256, "held-out values changed");
            println!("{build} round {round} padded={padded} threshold={threshold} fit {:.4} ms transform {:.4} ms",
                result.fit.median_ms, result.transform.median_ms);
            Ok(())
        },
    )
}
