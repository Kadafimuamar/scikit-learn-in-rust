//! One child process at a time. Offer the same 2,000-row groups and keep
//! both the deadline distribution and the model clocks for each trial.
use super::{
    Report, audit, check_windows, load,
    trials::{self, PAIRS, design},
    write_new,
};
use crate::streams::{
    bench::paired::{binaries, digest},
    read_bounded,
};
use anyhow::{Context, Result, ensure};
use clap::Args;
use serde::{Deserialize, Serialize};
use std::{
    env,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

pub(super) const SECONDS: u64 = 60;
pub(super) const RATE: u64 = 100_000;

#[derive(Args)]
pub(in crate::streams) struct Settings {
    /// Release sklearn-bench for A.
    #[arg(long, required_unless_present = "read", conflicts_with = "read")]
    baseline: Option<PathBuf>,
    /// Release sklearn-bench for B and the same-build control (default: this executable).
    #[arg(long, conflicts_with = "read")]
    candidate: Option<PathBuf>,
    /// Measure 32 one-minute trials, saving to a new file.
    #[arg(long, required_unless_present = "read", conflicts_with = "read")]
    output: Option<PathBuf>,
    /// Check and summarize the saved trials without running either binary.
    #[arg(long)]
    read: Option<PathBuf>,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    binary_sha256: String,
    report: Report,
}

#[derive(Serialize, Deserialize)]
struct Pair {
    control: bool,
    baseline_first: bool,
    baseline: Trial,
    candidate: Trial,
}

#[derive(Serialize, Deserialize)]
struct Study {
    baseline_sha256: String,
    candidate_sha256: String,
    pairs: Vec<Pair>,
}

impl Study {
    fn check(&self) -> Result<f64> {
        for hash in [&self.baseline_sha256, &self.candidate_sha256] {
            ensure!(
                hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()),
                "invalid binary digest"
            );
        }
        ensure!(self.pairs.len() == 2 * PAIRS, "incomplete burst study");
        let system = &self.pairs[0].baseline.report.system;
        let mut last = 0;
        let mut windows = vec![];
        for (pair, (control, first)) in self.pairs.iter().zip(design()) {
            let a = if control {
                &self.candidate_sha256
            } else {
                &self.baseline_sha256
            };
            ensure!(
                pair.control == control
                    && pair.baseline_first == first
                    && &pair.baseline.binary_sha256 == a
                    && pair.candidate.binary_sha256 == self.candidate_sha256,
                "wrong burst trial order or executable"
            );
            let mut trials = [&pair.baseline, &pair.candidate];
            if !first {
                trials.reverse();
            }
            for trial in trials {
                let r = &trial.report;
                ensure!(
                    &r.system == system
                        && r.start_ms > last
                        && r.target_rows_per_second == RATE
                        && r.window_seconds == SECONDS
                        && r.total.until_s == SECONDS,
                    "unexpected host, clock or burst schedule"
                );
                last = r.start_ms;
                // A one-window run must reproduce the exact bytes of the
                // JSONL record, including the newline, from its pooled total.
                let mut bytes = serde_json::to_vec(&r.total)?;
                bytes.push(b'\n');
                check_windows(r, &bytes)?;
                windows.push(&r.total);
            }
        }
        audit::check_prefixes(windows)
    }

    fn print(&self) -> Result<()> {
        let gap = self.check()?;
        println!(
            "{PAIRS} pairs each · {SECONDS} s/trial · {RATE} offered rows/s · worst absolute prefix RMSE difference {gap:e}"
        );
        for (control, label) in [(true, "Control B/B"), (false, "Build A/B")] {
            let pairs: Vec<_> = self
                .pairs
                .iter()
                .filter(|p| p.control == control)
                .map(|p| [&p.baseline.report.total, &p.candidate.report.total])
                .collect();
            trials::print(label, &pairs, None);
        }
        Ok(())
    }
}

fn read(path: &Path) -> Result<Study> {
    Ok(serde_json::from_slice(&read_bounded(path, 128 * 1024)?)?)
}

pub(in crate::streams) fn archive(root: &Path) -> Result<()> {
    let study = read(&root.join("bursts.json"))?;
    study.check()?;
    ensure!(
        [study.baseline_sha256, study.candidate_sha256]
            == binaries(&root.join("dense-paired.json"))?,
        "burst executables differ from the measured dense optimization"
    );
    Ok(())
}

fn trial(binary: &Path, hash: &str) -> Result<Trial> {
    let scratch = tempfile::tempdir()?;
    let path = scratch.path().join("burst");
    let status = Command::new(binary)
        .args([
            "streams",
            "soak",
            "--seconds",
            &SECONDS.to_string(),
            "--window-seconds",
            &SECONDS.to_string(),
            "--rate",
            &RATE.to_string(),
            "--output",
        ])
        .arg(&path)
        .env("RAYON_NUM_THREADS", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .status()
        .with_context(|| format!("running {}", binary.display()))?;
    ensure!(status.success(), "burst trial failed: {status}");
    Ok(Trial {
        binary_sha256: hash.to_owned(),
        report: load(&path)?.report,
    })
}

pub(in crate::streams) fn run(settings: Settings) -> Result<()> {
    if let Some(file) = settings.read {
        return read(&file)?.print();
    }
    let file = settings.output.context("choose an output file")?;
    ensure!(!file.try_exists()?, "choose a new output file");
    if let Some(parent) = file.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let a = settings
        .baseline
        .context("missing baseline")?
        .canonicalize()?;
    let b = settings
        .candidate
        .unwrap_or(env::current_exe()?)
        .canonicalize()?;
    let mut study = Study {
        baseline_sha256: digest(&a)?,
        candidate_sha256: digest(&b)?,
        pairs: vec![],
    };
    for (control, baseline_first) in design() {
        let candidate = || trial(&b, &study.candidate_sha256);
        let baseline = || {
            if control {
                candidate()
            } else {
                trial(&a, &study.baseline_sha256)
            }
        };
        let (baseline, candidate) = if baseline_first {
            (baseline()?, candidate()?)
        } else {
            let second = candidate()?;
            (baseline()?, second)
        };
        study.pairs.push(Pair {
            control,
            baseline_first,
            baseline,
            candidate,
        });
    }
    ensure!(
        digest(&a)? == study.baseline_sha256 && digest(&b)? == study.candidate_sha256,
        "binary changed while measuring"
    );
    write_new(&file, &study)?;
    study.print()
}

#[test]
fn swapped_executables_and_edited_trial_totals_fail_offline() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/streams");
    let mut study = read(&root.join("bursts.json"))?;
    let [a, b] = binaries(&root.join("dense-paired.json"))?;
    assert_ne!(a, b);
    assert_eq!(study.baseline_sha256, a);
    assert_eq!(study.candidate_sha256, b);
    let trial = study.pairs.iter().position(|p| !p.control).unwrap();
    study.pairs[trial].baseline.binary_sha256 = b;
    assert!(
        study
            .check()
            .unwrap_err()
            .to_string()
            .contains("executable")
    );
    study.pairs[trial].baseline.binary_sha256 = a;
    study.pairs[trial].baseline.report.total.end_bytes += 1;
    assert!(study.check().unwrap_err().to_string().contains("SHA-256"));
    Ok(())
}
