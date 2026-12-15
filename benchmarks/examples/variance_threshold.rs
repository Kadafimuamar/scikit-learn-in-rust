//! Compare feature selection on identical packed and padded sensor rows.
//! `cargo run --release --locked -p sklearn-bench --example variance_threshold -- --help`
use anyhow::{Error, Result, ensure};
use clap::Parser;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, measure};
use sklearn_rust::{Axis, Matrix, feature_selection::VarianceThreshold};
use std::{
    env,
    fs::{self, File},
    io::{self, Write},
    num::NonZeroUsize,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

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
    #[arg(long, default_value = "4")]
    threads: NonZeroUsize,
    /// Timed calls after a separate memory pass.
    #[arg(long, default_value = "7")]
    repeats: NonZeroUsize,
    /// Reverse worker order every round.
    #[arg(long, default_value = "2")]
    rounds: NonZeroUsize,
    /// Optional earlier build of this example to run alongside this one.
    #[arg(long)]
    baseline: Option<PathBuf>,
    /// Copy this build to a new file for a future --baseline, then exit.
    #[arg(long, conflicts_with_all = ["baseline", "output"])]
    save_worker: Option<PathBuf>,
    /// Save all measurements to a new JSON file.
    #[arg(long)]
    output: Option<PathBuf>,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Job {
    rows: usize,
    repeats: usize,
    padded: bool,
    threshold: f64,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    fit: Phase,
    transform: Phase,
    variances: Vec<f64>,
    indices: Vec<usize>,
    selected_sha256: String,
}

fn sensors(rows: usize, padded: bool, training: bool) -> Matrix {
    let mut x = Matrix::from_shape_fn((rows, SPREAD.len() + usize::from(padded)), |(i, j)| {
        if j == SPREAD.len() {
            f64::NAN // Any accidental use of the padding should fail validation.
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
    let x = sensors(job.rows, job.padded, true);
    ensure!(x.is_standard_layout() != job.padded);
    let (fit, mask) = measure(job.rows, job.repeats, || {
        VarianceThreshold(job.threshold).fit(&x).map_err(Error::msg)
    })?;
    drop(x);
    let expected: Vec<_> = (0..SPREAD.len())
        .filter(|&j| SPREAD[j].powi(2) > job.threshold)
        .collect();
    ensure!(mask.indices() == expected, "incorrect training support");
    let query = sensors(HOLDOUT, job.padded, false);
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
        selected_sha256: digest
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect(),
    })
}

fn trial(path: &Path, threads: NonZeroUsize, job: Job) -> Result<Trial> {
    let mut child = Command::new(path)
        .arg("__worker")
        .env("RAYON_NUM_THREADS", threads.to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    serde_json::to_writer(child.stdin.take().unwrap(), &job)?;
    let out = child.wait_with_output()?;
    ensure!(out.status.success(), "variance worker: {}", out.status);
    Ok(serde_json::from_slice(&out.stdout)?)
}

fn main() -> Result<()> {
    if env::args().nth(1).as_deref() == Some("__worker") {
        let job = serde_json::from_reader(io::stdin().lock())?;
        serde_json::to_writer(io::stdout().lock(), &worker(job)?)?;
        return Ok(());
    }
    let args = Args::parse();
    if let Some(path) = args.save_worker {
        let mut src = File::open(env::current_exe()?)?;
        let mut dst = File::create_new(path)?;
        io::copy(&mut src, &mut dst)?;
        dst.set_permissions(src.metadata()?.permissions())?;
        return Ok(());
    }
    ensure!(
        (1_000..=2_000_000).contains(&args.train_rows) && args.train_rows.is_multiple_of(2),
        "expected an even training size in 1000–2000000"
    );
    let mut builds = Vec::new();
    if let Some(path) = args.baseline {
        builds.push(("baseline", path.canonicalize()?));
    }
    builds.push(("current", env::current_exe()?));
    let hashes = || -> Result<Vec<_>> {
        builds
            .iter()
            .map(|(name, path)| {
                let sha: String = Sha256::digest(fs::read(path)?)
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect();
                Ok(serde_json::json!({"build":name, "sha256":sha}))
            })
            .collect()
    };
    let before = hashes()?;
    let mut runs = Vec::new();
    for threshold in [0., 1.] {
        let variance = SPREAD.map(|s| s * s);
        let statistic = SPREAD.map(|s| {
            if threshold == 0. {
                (s * s).min(2. * s)
            } else {
                s * s
            }
        });
        let mut expected = None;
        for round in 0..args.rounds.get() {
            let reverse = round % 2 == 1;
            for padded in [reverse, !reverse] {
                let job = Job {
                    rows: args.train_rows,
                    repeats: args.repeats.get(),
                    padded,
                    threshold,
                };
                for i in 0..builds.len() {
                    let (build, path) = &builds[if reverse { builds.len() - 1 - i } else { i }];
                    let result = trial(path, args.threads, job)?;
                    // The old zero-cutoff implementation reported ordinary
                    // variance. Only that baseline may omit the range cap.
                    ensure!(
                        result.variances == statistic
                            || (*build == "baseline" && result.variances == variance),
                        "{build}: unexpected training statistic"
                    );
                    let first = expected.get_or_insert_with(|| result.selected_sha256.clone());
                    ensure!(*first == result.selected_sha256, "held-out values changed");
                    println!(
                        "{build} round {} padded={padded} threshold={threshold} fit {:.4} ms transform {:.4} ms",
                        round + 1,
                        result.fit.median_ms,
                        result.transform.median_ms
                    );
                    runs.push(serde_json::json!({"round":round+1, "build":build, "job":job, "result":result}));
                }
            }
        }
    }
    ensure!(
        before == hashes()?,
        "a worker executable changed during the run"
    );
    if let Some(path) = args.output {
        let report = serde_json::json!({
            "builds":before, "threads":args.threads, "holdout":HOLDOUT, "spreads":SPREAD, "runs":runs
        });
        writeln!(
            File::create_new(path)?,
            "{}",
            serde_json::to_string_pretty(&report)?
        )?;
    }
    Ok(())
}
