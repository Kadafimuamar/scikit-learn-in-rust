//! Compare fits on one immutable artist-disjoint split. Only the coordinator
//! sees the held-out years; timing and RSS sampling run in fresh workers.
use super::Targets;
use anyhow::{Context, Error, Result, ensure};
use clap::Parser;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Case, Job, Phase, Request, measure};
use sklearn_rust::{
    Vector,
    ensemble::{StackingRegressor, Trainer},
    linear_model::Ridge,
    metrics::native::root_mean_squared_error,
};
use std::{
    env,
    fs::File,
    io::{self, Write},
    num::NonZeroUsize,
    path::PathBuf,
    process::{Command, Stdio},
};

const FOLDS: usize = 5;
const PENALTIES: [f64; 4] = [1., 1e5, 1e7, 1e9];

#[derive(Parser)]
#[command(
    name = "cargo xtask profile-stacking",
    about = "Profile five-fold stacking on the verified YearPredictionMSD cache. Outputs JSON."
)]
struct Options {
    /// Select a training prefix (minimum 1,000). The test suffix stays fixed.
    #[arg(long)]
    train_rows: Option<usize>,
    #[arg(long, default_value = "4")]
    threads: NonZeroUsize,
    /// Timed calls per phase, after a separate RSS pass.
    #[arg(long, default_value = "5")]
    repeats: NonZeroUsize,
    /// Also save the full report to a new file.
    #[arg(long)]
    output: Option<PathBuf>,
}

#[derive(Serialize, Deserialize)]
struct Timings {
    fit: Phase,
    predict: Phase,
}

fn ridge(alpha: f64) -> Trainer<f64> {
    Box::new(move |x, y| {
        let fit = Ridge::new(alpha).fit(x, y)?;
        Ok(Box::new(move |q| fit.predict(q)))
    })
}

pub fn worker() -> Result<()> {
    let request: Request = serde_json::from_reader(io::stdin().lock())?;
    let (x, y) = request.split(true)?;
    let (query, _) = request.split(false)?;
    let model = StackingRegressor {
        folds: FOLDS,
        base: PENALTIES.into_iter().map(ridge).collect(),
        final_estimator: ridge(1.),
    };
    let repeats = request.job.repeats;
    let (fit, fitted) = measure(x.nrows(), repeats, || model.fit(&x, &y).map_err(Error::msg))?;
    let (predict, predictions) = measure(query.nrows(), repeats, || {
        fitted.predict(&query).map_err(Error::msg)
    })?;
    serde_json::to_writer(
        io::stdout().lock(),
        &(Timings { fit, predict }, predictions.to_vec()),
    )?;
    Ok(())
}

fn measure_worker(request: &Request) -> Result<(Timings, Vec<f64>)> {
    let mut command = Command::new(env::current_exe()?);
    crate::limit_threads(&mut command, request.job.threads);
    let mut child = command
        .arg("__stacking")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    serde_json::to_writer(child.stdin.take().unwrap(), request)?;
    let output = child.wait_with_output()?;
    ensure!(
        output.status.success(),
        "stacking worker: {}",
        output.status
    );
    Ok(serde_json::from_slice(&output.stdout)?)
}

pub fn run() -> Result<()> {
    let args = Options::parse_from(env::args().skip(1));
    let (name, _, _, train, test, features) = Case::Year.spec();
    let rows = args.train_rows.unwrap_or(train);
    ensure!(
        (1000..=train).contains(&rows),
        "expected 1000–{train} training rows"
    );
    crate::cache::YEAR.verify()?;
    let mut job = Job {
        case: Case::Year,
        train: rows,
        test,
        features,
        seed: 42,
        threads: args.threads.get(),
        repeats: args.repeats.get(),
        average: None,
        batch_rows: None,
    };
    let data = super::prepare(&mut job)?.context("missing Year split")?;
    let Targets::Dense { truth, dummy } = data.targets else {
        anyhow::bail!("expected dense targets");
    };
    let request = Request {
        job,
        prepared: Some(data.dir.path().to_owned()),
    };
    let (timings, predictions) = measure_worker(&request)?;
    let mut digest = Sha256::new();
    for value in &predictions {
        digest.update(value.to_le_bytes());
    }
    let rmse =
        |values| root_mean_squared_error(&truth, &Vector::from_vec(values)).map_err(Error::msg);
    let report = serde_json::json!({
        "dataset": name, "job": request.job, "folds": FOLDS, "alphas": PENALTIES,
        "predictions_sha256": digest.finalize().iter().map(|b| format!("{b:02x}")).collect::<String>(),
        "rmse_years": rmse(predictions)?, "mean_baseline_rmse_years": rmse(dummy)?,
        "serial": timings,
    });
    let text = serde_json::to_string_pretty(&report)?;
    if let Some(path) = args.output {
        writeln!(File::create_new(path)?, "{text}")?;
    }
    println!("{text}");
    Ok(())
}
