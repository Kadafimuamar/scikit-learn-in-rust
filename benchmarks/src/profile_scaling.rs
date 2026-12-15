//! Inverse scaling in fresh processes. Both modes read the same just-reset
//! scores, and only the owned mode allocates another matrix inside the clock.
use anyhow::{Error, Result, ensure};
use clap::Parser;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Case, Job, Phase, measure_passes};
use sklearn_rust::{Matrix, preprocessing::StandardScaler};
use std::{
    env,
    fs::File,
    io::{self, Write},
    num::NonZeroUsize,
    path::PathBuf,
    process::{Command, Stdio},
    time::Instant,
};

#[derive(Parser)]
#[command(
    name = "cargo xtask profile-scaling",
    about = "Compare inverse transforms on the fixed 50,000-row sensor holdout. Outputs JSON."
)]
struct Options {
    /// Training prefix from 1,000 to 2,000,000 rows.
    #[arg(long)]
    train_rows: Option<usize>,
    #[arg(long, default_value = "4")]
    threads: NonZeroUsize,
    /// Timed calls per worker after a separate RSS pass.
    #[arg(long, default_value = "11")]
    repeats: NonZeroUsize,
    /// Pairs of fresh workers, reversing execution order each round.
    #[arg(long, default_value = "2")]
    rounds: NonZeroUsize,
    /// Also save the report to a new file.
    #[arg(long)]
    output: Option<PathBuf>,
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Reconstruction {
    scores_sha256: String,
    restored_sha256: String,
    max_abs_error: f64,
    exact_values: usize,
}

fn digest(x: &Matrix) -> String {
    let mut hash = Sha256::new();
    for v in x {
        hash.update(v.to_le_bytes());
    }
    hash.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn compare(raw: &Matrix, scores: &Matrix, restored: &Matrix) -> Result<Reconstruction> {
    ensure!(raw.dim() == scores.dim() && raw.dim() == restored.dim());
    let mut max_abs_error = 0_f64;
    let mut exact_values = 0;
    for (i, (&a, &b)) in raw.iter().zip(restored).enumerate() {
        let gap = (a - b).abs();
        ensure!(
            a.is_finite() && gap <= 1e-12 * (1. + a.abs()),
            "sensor value {i} failed to round trip: {a} vs {b}"
        );
        max_abs_error = max_abs_error.max(gap);
        exact_values += usize::from(a.to_bits() == b.to_bits());
    }
    Ok(Reconstruction {
        scores_sha256: digest(scores),
        restored_sha256: digest(restored),
        max_abs_error,
        exact_values,
    })
}

pub fn worker() -> Result<()> {
    let (job, in_place): (Job, bool) = serde_json::from_reader(io::stdin().lock())?;
    let scaler = StandardScaler::fit(&job.split(true)?.0).map_err(Error::msg)?;
    let raw = job.split(false)?.0;
    let scores = scaler.transform(&raw).map_err(Error::msg)?;
    let mut input = scores.clone();
    let (phase, owned) = measure_passes(job.test, job.repeats, |_| {
        input.assign(&scores);
        let start = Instant::now();
        let result = if in_place {
            scaler
                .inverse_transform_inplace(&mut input)
                .map_err(Error::msg)?;
            None
        } else {
            Some(scaler.inverse_transform(&input).map_err(Error::msg)?)
        };
        Ok((start.elapsed(), result))
    })?;
    let check = compare(&raw, &scores, owned.as_ref().unwrap_or(&input))?;
    serde_json::to_writer(io::stdout().lock(), &(phase, check))?;
    Ok(())
}

fn trial(job: &Job, in_place: bool) -> Result<(Phase, Reconstruction)> {
    let mut command = Command::new(env::current_exe()?);
    crate::limit_threads(&mut command, job.threads);
    let mut worker = command
        .arg("__scaling")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    serde_json::to_writer(worker.stdin.take().unwrap(), &(job, in_place))?;
    let output = worker.wait_with_output()?;
    ensure!(output.status.success(), "scaling worker: {}", output.status);
    Ok(serde_json::from_slice(&output.stdout)?)
}

pub fn run() -> Result<()> {
    let args = Options::parse_from(env::args().skip(1));
    let (name, _, _, default, test, features) = Case::Scale.spec();
    let train = args.train_rows.unwrap_or(default);
    let limit = Case::Scale.train_limit().unwrap();
    ensure!(
        (1_000..=limit).contains(&train),
        "expected 1000–{limit} training rows"
    );
    let job = Job {
        case: Case::Scale,
        train,
        test,
        features,
        seed: 42,
        threads: args.threads.get(),
        repeats: args.repeats.get(),
        average: None,
        batch_rows: None,
    };
    let mut runs = Vec::new();
    let mut expected = None;
    for round in 0..args.rounds.get() {
        for in_place in [round % 2 == 1, round % 2 == 0] {
            let (phase, check) = trial(&job, in_place)?;
            if let Some(first) = &expected {
                ensure!(first == &check, "workers disagreed on held-out values");
            } else {
                expected = Some(check);
            }
            runs.push(serde_json::json!({
                "round": round + 1, "in_place": in_place, "inverse_transform": phase
            }));
        }
    }
    let report = serde_json::json!({
        "system": crate::report::system()?, "dataset": name, "job": job,
        "values": test * features, "check": expected, "runs": runs
    });
    let text = serde_json::to_string_pretty(&report)?;
    if let Some(path) = args.output {
        writeln!(File::create_new(path)?, "{text}")?;
    }
    println!("{text}");
    Ok(())
}
