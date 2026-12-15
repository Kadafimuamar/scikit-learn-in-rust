//! Native matched-build experiments. Each measurement is made by a fresh
//! process; both case order and build order reverse on alternate rounds.
use anyhow::{Result, ensure};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    env,
    fs::{self, File},
    io::{self, Write},
    num::NonZeroUsize,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

#[derive(clap::Args)]
pub struct Options {
    /// Rayon threads per worker.
    #[arg(long, default_value = "4")]
    threads: NonZeroUsize,
    /// Timed calls after a separate memory pass.
    #[arg(long, default_value = "7")]
    pub repeats: NonZeroUsize,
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

pub fn worker<J: DeserializeOwned, T: Serialize>(run: fn(J) -> Result<T>) -> Result<bool> {
    if env::args().nth(1).as_deref() != Some("__worker") {
        return Ok(false);
    }
    let job = serde_json::from_reader(io::stdin().lock())?;
    serde_json::to_writer(io::stdout().lock(), &run(job)?)?;
    Ok(true)
}

fn trial<T: DeserializeOwned>(
    path: &Path,
    threads: NonZeroUsize,
    job: &impl Serialize,
) -> Result<T> {
    let mut child = Command::new(path)
        .arg("__worker")
        .env("RAYON_NUM_THREADS", threads.to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    serde_json::to_writer(child.stdin.take().unwrap(), job)?;
    let out = child.wait_with_output()?;
    ensure!(out.status.success(), "{}: {}", path.display(), out.status);
    Ok(serde_json::from_slice(&out.stdout)?)
}

pub fn hex(digest: Sha256) -> String {
    digest
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn hashes(builds: &[(&str, PathBuf)]) -> Result<Vec<Value>> {
    builds
        .iter()
        .map(|(build, path)| {
            let sha = hex(Sha256::new().chain_update(fs::read(path)?));
            Ok(json!({"build": build, "sha256": sha}))
        })
        .collect()
}

impl Options {
    pub fn run<J: Serialize, T: Serialize + DeserializeOwned>(
        &self,
        jobs: &[J],
        mut report: Value,
        mut check: impl FnMut(&str, usize, &J, &T) -> Result<()>,
    ) -> Result<()> {
        if let Some(path) = &self.save_worker {
            let mut src = File::open(env::current_exe()?)?;
            let mut dst = File::create_new(path)?;
            io::copy(&mut src, &mut dst)?;
            dst.set_permissions(src.metadata()?.permissions())?;
            return Ok(());
        }
        if let Some(path) = &self.output {
            ensure!(
                !path.try_exists()?,
                "choose a new report file: {}",
                path.display()
            );
        }
        let mut builds = Vec::new();
        if let Some(path) = &self.baseline {
            builds.push(("baseline", path.canonicalize()?));
        }
        builds.push(("current", env::current_exe()?));
        let before = hashes(&builds)?;
        let mut runs = Vec::new();
        let mut cases: Vec<_> = jobs.iter().collect();
        let mut order: Vec<_> = builds.iter().collect();
        for round in 1..=self.rounds.get() {
            for &job in &cases {
                for (build, path) in &order {
                    let result = trial(path, self.threads, job)?;
                    check(build, round, job, &result)?;
                    runs.push(json!({"round":round, "build":build, "job":job, "result":result}));
                }
            }
            cases.reverse();
            order.reverse();
        }
        ensure!(
            before == hashes(&builds)?,
            "a worker executable changed during the run"
        );
        if let Some(path) = &self.output {
            report["builds"] = json!(before);
            report["threads"] = json!(self.threads);
            report["runs"] = Value::Array(runs);
            let mut out = File::create_new(path)?;
            serde_json::to_writer_pretty(&mut out, &report)?;
            writeln!(out)?;
        }
        Ok(())
    }
}
