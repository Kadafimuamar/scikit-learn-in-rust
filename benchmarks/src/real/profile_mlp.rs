//! Compare loss accounting at fixed work. The curve may change, but the
//! fitted parameters and every held-out probability must agree bit for bit.
use super::Targets;
use anyhow::{Context, Error, Result, ensure};
use clap::Parser;
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use sklearn_bench::{
    Case, Job, Phase, Request,
    builds::{Builds, hashes, hex},
    measure,
};
use std::{
    env,
    fs::File,
    io::{self, Write},
    num::NonZeroUsize,
    process::Command,
};

#[derive(Parser)]
#[command(
    name = "cargo xtask profile-mlp",
    about = "Three ordered SGD epochs on verified MNIST images, one thread."
)]
struct Options {
    /// Use Fashion-MNIST instead of handwritten digits.
    #[arg(long)]
    fashion: bool,
    /// Use a prefix of the training images; the test split stays fixed.
    #[arg(long, default_value = "60000", value_parser = clap::value_parser!(u32).range(1000..=60000))]
    train_rows: u32,
    /// Timed calls per phase after a separate memory pass.
    #[arg(long, default_value = "3")]
    repeats: NonZeroUsize,
    /// Reverse the build order on alternate rounds.
    #[arg(long, default_value = "2")]
    rounds: NonZeroUsize,
    #[command(flatten)]
    builds: Builds,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    fit: Phase,
    predict_proba: Phase,
    losses: Vec<f64>,
    parameters_sha256: String,
    probabilities_sha256: String,
    labels: Vec<usize>,
}

fn sha(values: impl IntoIterator<Item = f64>) -> String {
    let mut h = Sha256::new();
    for v in values {
        h.update(v.to_le_bytes());
    }
    hex(h)
}

pub fn worker() -> Result<()> {
    let request: Request = serde_json::from_reader(io::stdin().lock())?;
    let job = &request.job;
    let (x, y) = request.split(true)?;
    let y = y.mapv_into_any(|v| v as usize);
    let estimator = crate::native::image_mlp(job.seed);
    let (fit, model) = measure(job.train, job.repeats, || {
        estimator.fit(&x, &y).map_err(Error::msg)
    })?;
    drop((x, y));
    let query = request.split(false)?.0;
    let (predict_proba, p) = measure(job.test, job.repeats, || {
        model.predict_proba(&query).map_err(Error::msg)
    })?;
    ensure!(p.dim() == (job.test, 10));
    ensure!(
        p.rows()
            .into_iter()
            .all(|r| r.iter().all(|&v| v >= 0.) && (r.sum() - 1.).abs() < 1e-12)
    );
    let labels = model.predict(&query).map_err(Error::msg)?.to_vec();
    let trial = Trial {
        fit,
        predict_proba,
        losses: model.loss_curve().to_vec(),
        parameters_sha256: sha(model
            .layers()
            .iter()
            .flat_map(|l| l.weights.iter().chain(&l.biases))
            .copied()),
        probabilities_sha256: sha(p),
        labels,
    };
    serde_json::to_writer(io::stdout().lock(), &trial)?;
    Ok(())
}

pub fn run() -> Result<()> {
    let args = Options::parse_from(env::args().skip(1));
    let Some(builds) = args.builds.prepare()? else {
        return Ok(());
    };
    let before = hashes(&builds)?;
    let case = if args.fashion {
        Case::FashionMnistMlp
    } else {
        Case::MnistMlp
    };
    super::source(case).unwrap().verify()?;
    let (name, _, settings, _, test, features) = case.spec();
    let mut job = Job {
        case,
        train: args.train_rows as usize,
        test,
        features,
        seed: 42,
        threads: 1,
        repeats: args.repeats.get(),
        average: None,
        batch_rows: None,
    };
    let data = super::prepare(&mut job)?.context("missing image split")?;
    let Targets::Dense { truth, .. } = data.targets else {
        anyhow::bail!("expected image labels");
    };
    let request = Request {
        job,
        prepared: Some(data.dir.path().to_owned()),
    };
    let mut reference = None;
    let mut runs = Vec::new();
    let mut order: Vec<_> = builds.iter().collect();
    let mut curves = std::collections::BTreeMap::new();
    for round in 1..=args.rounds.get() {
        for (build, path) in &order {
            let trial: Trial = crate::invoke(Command::new(path).arg("__mlp"), &request)?;
            ensure!(trial.labels.len() == test && trial.losses.len() == 3);
            ensure!(
                trial.losses == *curves.entry(*build).or_insert_with(|| trial.losses.clone()),
                "losses changed between {build} rounds"
            );
            let correct = trial
                .labels
                .iter()
                .zip(&truth)
                .filter(|(p, y)| **p as f64 == **y)
                .count();
            let scores = json!({
                "parameters_sha256": trial.parameters_sha256,
                "probabilities_sha256": trial.probabilities_sha256,
                "labels_sha256": sha(trial.labels.iter().map(|&y| y as f64)),
                "correct": correct,
            });
            ensure!(
                scores == *reference.get_or_insert_with(|| scores.clone()),
                "model or predictions changed in {build} round {round}"
            );
            println!(
                "{name} {build} round {round}: {:.2} ms fit, {correct}/{test} correct",
                trial.fit.median_ms
            );
            runs.push(json!({"round": round, "build": build, "fit": trial.fit,
                "predict_proba": trial.predict_proba, "losses": trial.losses}));
        }
        order.reverse();
    }
    ensure!(
        hashes(&builds)? == before,
        "a worker changed during the run"
    );
    let report = json!({"dataset":name, "settings":settings, "job":request.job,
        "builds":before, "results":reference, "runs":runs});
    let text = serde_json::to_string_pretty(&report)?;
    if let Some(path) = args.builds.output {
        writeln!(File::create_new(path)?, "{text}")?;
    } else {
        println!("{text}");
    }
    Ok(())
}
