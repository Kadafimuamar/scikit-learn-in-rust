//! Compare fits on one immutable artist-disjoint split. Only the coordinator
//! sees the held-out years; timing and RSS sampling run in fresh workers.
use super::Targets;
use anyhow::{Context, Error, Result, ensure};
use clap::Parser;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{
    Case, Job, Phase, Request,
    builds::{Builds, hashes, hex},
    measure,
};
use sklearn_rust::{
    Vector,
    ensemble::{StackingRegressor, SyncTrainer, Trainer},
    linear_model::Ridge,
    metrics::native::root_mean_squared_error,
};
use std::{
    env,
    fs::File,
    io::{self, Write},
    num::NonZeroUsize,
    path::Path,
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
    /// Repeat in alternating worker order (serial, 1, 2, 4 then 4, 2, 1, serial).
    #[arg(long, default_value = "2")]
    rounds: NonZeroUsize,
    #[command(flatten)]
    builds: Builds,
}

#[derive(Serialize)]
struct Run {
    build: &'static str,
    round: usize,
    #[serde(flatten)]
    timings: Timings,
}

#[derive(Serialize, Deserialize)]
struct Timings {
    parallel_fits: Option<NonZeroUsize>,
    parallel_predictions: Option<NonZeroUsize>,
    fit: Phase,
    predict: Phase,
    transform: Phase,
}

#[derive(Serialize, Deserialize)]
struct ResultRows {
    timings: Timings,
    predictions: Vec<f64>,
    columns: Vec<f64>,
}

fn ridge(alpha: f64) -> SyncTrainer<f64> {
    Box::new(move |x, y| {
        let fit = Ridge::new(alpha).fit(x, y)?;
        Ok(Box::new(move |q| fit.predict(q)))
    })
}

pub fn worker() -> Result<()> {
    let (request, parallel_fits): (Request, Option<NonZeroUsize>) =
        serde_json::from_reader(io::stdin().lock())?;
    let (x, y) = request.split(true)?;
    let (query, _) = request.split(false)?;
    let serial = StackingRegressor {
        folds: FOLDS,
        base: PENALTIES
            .into_iter()
            .map(|a| -> Trainer<f64> { ridge(a) })
            .collect(),
        final_estimator: ridge(1.),
    };
    let base = PENALTIES.map(ridge);
    let repeats = request.job.repeats;
    let (fit, fitted) = measure(x.nrows(), repeats, || {
        match parallel_fits {
            None => serial.fit(&x, &y),
            Some(width) => {
                StackingRegressor::fit_bounded(FOLDS, &base, &serial.final_estimator, width, &x, &y)
            }
        }
        .map_err(Error::msg)
    })?;
    let (predict, predictions) = measure(query.nrows(), repeats, || {
        match parallel_fits {
            None => fitted.predict(&query),
            Some(width) => fitted.predict_bounded(&query, width),
        }
        .map_err(Error::msg)
    })?;
    let (transform, columns) = measure(query.nrows(), repeats, || {
        match parallel_fits {
            None => fitted.transform(&query),
            Some(width) => fitted.transform_bounded(&query, width),
        }
        .map_err(Error::msg)
    })?;
    ensure!(columns.dim() == (query.nrows(), PENALTIES.len()));
    let result = ResultRows {
        timings: Timings {
            parallel_fits,
            parallel_predictions: parallel_fits,
            fit,
            predict,
            transform,
        },
        predictions: predictions.to_vec(),
        columns: columns.iter().copied().collect(),
    };
    serde_json::to_writer(io::stdout().lock(), &result)?;
    Ok(())
}

fn measure_worker(
    path: &Path,
    request: &Request,
    width: Option<NonZeroUsize>,
) -> Result<ResultRows> {
    let mut command = Command::new(path);
    crate::limit_threads(&mut command, request.job.threads);
    let mut child = command
        .arg("__stacking")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    serde_json::to_writer(child.stdin.take().unwrap(), &(request, width))?;
    let output = child.wait_with_output()?;
    ensure!(
        output.status.success(),
        "stacking worker: {}",
        output.status
    );
    let rows: ResultRows = serde_json::from_slice(&output.stdout)?;
    ensure!(rows.timings.parallel_fits == width && rows.timings.parallel_predictions == width);
    ensure!(
        rows.predictions.len() == request.job.test
            && rows.columns.len() == request.job.test * PENALTIES.len()
    );
    ensure!(
        rows.predictions
            .iter()
            .chain(&rows.columns)
            .all(|v| v.is_finite())
    );
    Ok(rows)
}

fn sha256(values: &[f64]) -> String {
    let mut digest = Sha256::new();
    for value in values {
        digest.update(value.to_le_bytes());
    }
    hex(digest)
}

fn same(name: &str, serial: &[f64], actual: &[f64]) -> Result<()> {
    ensure!(serial.len() == actual.len());
    for (i, (&a, &b)) in serial.iter().zip(actual).enumerate() {
        ensure!(
            a.to_bits() == b.to_bits(),
            "{name}[{i}] differs: {a} vs {b}"
        );
    }
    Ok(())
}

pub fn run() -> Result<()> {
    let args = Options::parse_from(env::args().skip(1));
    let Some(builds) = args.builds.prepare()? else {
        return Ok(());
    };
    let before = hashes(&builds)?;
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
    let mut reference: Option<(Vec<f64>, Vec<f64>)> = None;
    let mut runs = Vec::new();
    let mut order = [0, 1, 2, 4];
    let mut workers: Vec<_> = builds.iter().collect();
    for round in 1..=args.rounds.get() {
        for &width in &order {
            for (build, path) in &workers {
                let result = measure_worker(path, &request, NonZeroUsize::new(width))?;
                if let Some((predictions, columns)) = &reference {
                    same("prediction", predictions, &result.predictions)?;
                    same("transform", columns, &result.columns)?;
                } else {
                    reference = Some((result.predictions, result.columns));
                }
                runs.push(Run {
                    build,
                    round,
                    timings: result.timings,
                });
            }
        }
        order.reverse();
        workers.reverse();
    }
    ensure!(
        before == hashes(&builds)?,
        "a worker executable changed during the run"
    );
    let (predictions, columns) = reference.context("missing serial result")?;
    let rmse =
        |values| root_mean_squared_error(&truth, &Vector::from_vec(values)).map_err(Error::msg);
    let (refits, _) = columns.as_chunks::<{ PENALTIES.len() }>();
    let member_rmse = (0..PENALTIES.len())
        .map(|j| rmse(refits.iter().map(|row| row[j]).collect()))
        .collect::<Result<Vec<_>>>()?;
    let report = serde_json::json!({
        "dataset": name, "job": request.job, "folds": FOLDS, "alphas": PENALTIES,
        "predictions_sha256": sha256(&predictions), "transform_sha256": sha256(&columns),
        "rmse_years": rmse(predictions)?, "mean_baseline_rmse_years": rmse(dummy)?,
        "member_rmse_years": member_rmse, "runs": runs, "builds": before,
    });
    let text = serde_json::to_string_pretty(&report)?;
    if let Some(path) = args.builds.output {
        writeln!(File::create_new(path)?, "{text}")?;
    }
    println!("{text}");
    Ok(())
}
