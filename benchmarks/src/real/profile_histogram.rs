//! Run the ordinary native benchmark workers on the same prepared files.
//! Reverse both dataset and build order, checking every held-out value.
use super::{Prepared, Targets};
use anyhow::{Context, Result, ensure};
use clap::Parser;
use serde_json::json;
use sha2::{Digest, Sha256};
use sklearn_bench::{
    Case, Job, Request, Worker,
    builds::{Builds, hash_values, hashes, hex},
};
use std::{
    env,
    fs::File,
    io::{Read, Write},
    num::NonZeroUsize,
    process::Command,
};

#[derive(Parser)]
#[command(
    name = "cargo xtask profile-histogram",
    about = "One-thread Adult and Bike histogram comparison on verified local data."
)]
struct Options {
    /// Timed calls in each phase after the memory pass.
    #[arg(long, default_value = "3")]
    repeats: NonZeroUsize,
    /// Alternate the order of fresh workers.
    #[arg(long, default_value = "2")]
    rounds: NonZeroUsize,
    #[command(flatten)]
    builds: Builds,
}

struct Table {
    request: Request,
    data: Prepared,
    expected: Option<String>,
}

impl Table {
    fn new(case: Case, repeats: usize) -> Result<Self> {
        super::source(case).context("missing dataset")?.verify()?;
        let (_, _, _, train, test, features) = case.spec();
        let mut job = Job {
            case,
            train,
            test,
            features,
            seed: 42,
            threads: 1,
            repeats,
            average: None,
            batch_rows: None,
        };
        let data = super::prepare(&mut job)?.context("missing split")?;
        let request = Request {
            job,
            prepared: Some(data.dir.path().to_owned()),
        };
        Ok(Self {
            request,
            data,
            expected: None,
        })
    }

    fn inputs(&self) -> Result<String> {
        let mut digest = Sha256::new();
        let mut buf = [0; 32 * 1024];
        for file in ["train", "test"] {
            let mut src = File::open(self.data.dir.path().join(file))?;
            loop {
                let n = src.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                digest.update(&buf[..n]);
            }
        }
        Ok(hex(digest))
    }
}

pub fn run() -> Result<()> {
    let args = Options::parse_from(env::args().skip(1));
    let Some(builds) = args.builds.prepare()? else {
        return Ok(());
    };
    let before = hashes(&builds)?;
    if let [a, b] = before.as_slice() {
        ensure!(
            a["sha256"] != b["sha256"],
            "identical workers; omit --baseline for repeatability"
        );
    }
    let mut tables = [
        Table::new(Case::AdultHist, args.repeats.get())?,
        Table::new(Case::BikeHist, args.repeats.get())?,
    ];
    let inputs = [tables[0].inputs()?, tables[1].inputs()?];
    let mut cases = [0, 1];
    let mut order: Vec<_> = builds.iter().collect();
    let mut runs = Vec::new();
    for round in 1..=args.rounds.get() {
        for i in cases {
            let table = &mut tables[i];
            let job = &table.request.job;
            let Targets::Dense { truth, .. } = &table.data.targets else {
                anyhow::bail!("expected dense targets");
            };
            for (build, path) in &order {
                let trial: Worker =
                    crate::invoke(Command::new(path).arg("__worker"), &table.request)?;
                let scores = crate::quality::score(job, truth, &trial.predictions)?;
                let digest = hash_values(trial.predictions);
                ensure!(
                    digest == *table.expected.get_or_insert_with(|| digest.clone()),
                    "{:?} predictions changed in {build} round {round}",
                    job.case
                );
                println!(
                    "{:?} {build} round {round}: {:.2} ms fit, {:.2} ms predict",
                    job.case, trial.fit.median_ms, trial.inference.median_ms
                );
                runs.push(json!({
                    "round": round, "build": build, "case": job.case, "fit": trial.fit,
                    "inference": trial.inference, "scores": scores, "predictions_sha256": digest
                }));
            }
        }
        order.reverse();
        cases.reverse();
    }
    ensure!(hashes(&builds)? == before, "worker changed during the run");
    let mut jobs = Vec::new();
    for (table, input) in tables.iter().zip(inputs) {
        ensure!(input == table.inputs()?, "prepared data changed");
        let job = &table.request.job;
        jobs.push(json!({"job": job, "settings": job.case.spec().2,
                        "dataset": super::source(job.case), "inputs_sha256": input}));
    }
    let report =
        json!({"system": crate::report::system()?, "builds": before, "jobs": jobs, "runs": runs});
    let text = serde_json::to_string_pretty(&report)?;
    if let Some(path) = args.builds.output {
        writeln!(File::create_new(path)?, "{text}")?;
    } else {
        println!("{text}");
    }
    Ok(())
}
