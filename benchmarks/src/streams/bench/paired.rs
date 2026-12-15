//! Alternate processes, not just trials within a single process. Report
//! within-pair ratios so a slow period affects less than an entire build.
use super::{Report, Workload, read_bounded};
use anyhow::{Context, Result, ensure};
use clap::Args;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    env,
    fs::File,
    io::{BufWriter, Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

#[derive(Args)]
pub(in crate::streams) struct Settings {
    /// Local sklearn-bench executable for A (default: this executable).
    #[arg(long)]
    baseline: Option<PathBuf>,
    /// Local sklearn-bench executable for B (default: this executable).
    #[arg(long)]
    candidate: Option<PathBuf>,
    /// Even number of process pairs, half A-first and half B-first.
    #[arg(long, default_value_t = 6, value_parser = clap::value_parser!(u32).range(2..=20))]
    pairs: u32,
    /// Timed repetitions per workload within each process.
    #[arg(long, default_value_t = 5, value_parser = clap::value_parser!(u32).range(3..=31))]
    repeats: u32,
    /// Optional recording instead of the embedded development sample.
    #[arg(long)]
    capture: Option<PathBuf>,
    /// Save all individual trials and binary digests to a new JSON file.
    #[arg(long)]
    output: Option<PathBuf>,
}

#[derive(Serialize, Deserialize)]
struct Pair {
    baseline_first: bool,
    baseline: Report,
    candidate: Report,
}

#[derive(Serialize, Deserialize)]
struct Study {
    baseline_sha256: String,
    candidate_sha256: String,
    pairs: Vec<Pair>,
}

pub(in crate::streams) fn digest(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut buf = [0; 65536];
    let mut hash = Sha256::new();
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    Ok(hash.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

fn median(sorted: &[f64]) -> f64 {
    (sorted[(sorted.len() - 1) / 2] + sorted[sorted.len() / 2]) / 2.
}

pub(in crate::streams) fn quartiles(mut sample: Vec<f64>) -> [f64; 3] {
    sample.sort_unstable_by(f64::total_cmp);
    let (lower, upper) = sample.split_at(sample.len() / 2);
    [median(lower), median(&sample), median(upper)]
}

impl Study {
    fn load(path: &Path) -> Result<Self> {
        Ok(serde_json::from_slice(&read_bounded(
            path,
            6 * 1024 * 1024,
        )?)?)
    }

    fn check(&self) -> Result<()> {
        let n = self.pairs.len();
        ensure!(
            (2..=20).contains(&n) && n.is_multiple_of(2),
            "need balanced pairs"
        );
        for hash in [&self.baseline_sha256, &self.candidate_sha256] {
            ensure!(
                hash.len() == 64 && hash.bytes().all(|v| v.is_ascii_hexdigit()),
                "bad binary digest"
            );
        }
        let first = &self.pairs[0].baseline;
        let mut last = 0;
        for (index, pair) in self.pairs.iter().enumerate() {
            ensure!(
                pair.baseline_first == index.is_multiple_of(2),
                "unexpected pair order"
            );
            let ordered = if pair.baseline_first {
                [&pair.baseline, &pair.candidate]
            } else {
                [&pair.candidate, &pair.baseline]
            };
            for report in ordered {
                ensure!(report.start_ms > last, "unexpected process start order");
                last = report.start_ms;
                report.validate()?;
                first.compatible(report, report.sensors.trials.len() as u32)?;
                ensure!(
                    first.eta == report.eta
                        && first.quality == report.quality
                        && first.drift == report.drift,
                    "forecast scores, learning rate or drift windows differ in pair {}",
                    index + 1
                );
            }
        }
        Ok(())
    }

    fn print(&self) -> Result<()> {
        self.check()?;
        let n = self.pairs.len();
        println!(
            "{} · {n} alternating pairs · {} trials/process · scores and drift windows identical",
            if self.baseline_sha256 == self.candidate_sha256 {
                "Same-build control"
            } else {
                "Two builds"
            },
            self.pairs[0].baseline.sensors.trials.len()
        );
        println!(
            "Throughput: B/A median [lower, upper quartile]. Latency: median paired change B − A."
        );
        for (name, select) in [
            (
                "Sensor loop",
                (|r: &Report| &r.sensors) as fn(&Report) -> &Workload,
            ),
            ("Seeded load", |r: &Report| &r.generated),
        ] {
            let values = |f: fn(&Workload, &Workload) -> f64| {
                self.pairs
                    .iter()
                    .map(|p| f(select(&p.baseline), select(&p.candidate)))
                    .collect::<Vec<_>>()
            };
            let speeds = values(|a, b| b.speed() / a.speed());
            let wins = speeds.iter().filter(|&&v| v > 1.).count();
            let [q1, mid, q3] = quartiles(speeds);
            let predict = values(|a, b| {
                b.median(|t| t.predict_ns.p99 as f64) - a.median(|t| t.predict_ns.p99 as f64)
            });
            let update = values(|a, b| {
                b.median(|t| t.update_ns.p99 as f64) - a.median(|t| t.update_ns.p99 as f64)
            });
            println!(
                "{name}: {mid:.3}× [{q1:.3}, {q3:.3}] · B faster {wins}/{n} · p99 predict {:+.0} ns · update {:+.0} ns",
                quartiles(predict)[1],
                quartiles(update)[1]
            );
        }
        Ok(())
    }
}

pub(in crate::streams) fn review(path: &Path) -> Result<()> {
    Study::load(path)?.print()
}

pub(in crate::streams) fn binaries(path: &Path) -> Result<[String; 2]> {
    let study = Study::load(path)?;
    Ok([study.baseline_sha256, study.candidate_sha256])
}

// Compare saved measurements only by their inputs and numerical results.
// Rebuilding the binaries or matching old timing values is not a CI check.
pub(in crate::streams) fn archive(root: &Path) -> Result<()> {
    let (hash, minutes, polls) = super::input(None)?;
    let scores = serde_json::to_value(super::scores(minutes, &polls, super::RATE)?)?;
    let drift = serde_json::to_value(super::drift::run()?)?;
    for prefix in ["", "scalar-", "dense-", "borrowed-"] {
        let file = |name: &str| root.join(format!("{prefix}{name}.json"));
        let old = Report::load(&file("before"))?;
        let new = Report::load(&file("after"))?;
        old.compatible(&new, new.sensors.trials.len() as u32)?;
        let control = Study::load(&file("control"))?;
        let paired = Study::load(&file("paired"))?;
        control.check()?;
        paired.check()?;
        ensure!(
            control.baseline_sha256 == control.candidate_sha256
                && control.baseline_sha256 == paired.candidate_sha256
                && paired.baseline_sha256 != paired.candidate_sha256
                && control.pairs.len() == paired.pairs.len(),
            "mismatched same-build control"
        );
        let base = &paired.pairs[0].baseline;
        let same = &control.pairs[0].baseline;
        base.compatible(same, same.sensors.trials.len() as u32)?;
        for r in [&old, &new, base, same] {
            ensure!(
                r.events_sha256 == hash
                    && r.polls_per_pass == polls.len()
                    && r.eta == super::RATE
                    && r.system == old.system
                    && r.quality == old.quality
                    && r.drift == old.drift,
                "different inputs or scores for {prefix}trials"
            );
        }
        ensure!(
            crate::streams::verify::agrees(&scores, &serde_json::to_value(&old.quality)?)
                && crate::streams::verify::agrees(&drift, &serde_json::to_value(&old.drift)?),
            "could not reproduce archived {prefix}scores"
        );
    }
    Ok(())
}

pub(in crate::streams) fn run(settings: Settings) -> Result<()> {
    ensure!(
        settings.pairs.is_multiple_of(2),
        "choose an even number of pairs"
    );
    ensure!(
        settings.output.as_ref().is_none_or(|p| !p.exists()),
        "choose a new output file"
    );
    let executable = env::current_exe()?;
    let a = settings
        .baseline
        .as_ref()
        .unwrap_or(&executable)
        .canonicalize()?;
    let b = settings
        .candidate
        .as_ref()
        .unwrap_or(&executable)
        .canonicalize()?;
    let mut study = Study {
        baseline_sha256: digest(&a)?,
        candidate_sha256: digest(&b)?,
        pairs: vec![],
    };
    let scratch = tempfile::tempdir()?;
    let trial = |bin: &Path, i: u32, label: &str| -> Result<Report> {
        let path = scratch.path().join(format!("{i}-{label}.json"));
        let mut cmd = Command::new(bin);
        cmd.args([
            "streams",
            "bench",
            "--repeats",
            &settings.repeats.to_string(),
            "--output",
        ])
        .arg(&path)
        .env("RAYON_NUM_THREADS", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::null());
        if let Some(capture) = &settings.capture {
            cmd.arg("--capture").arg(capture);
        }
        let status = cmd
            .status()
            .with_context(|| format!("running {}", bin.display()))?;
        ensure!(
            status.success(),
            "{label} failed at pair {}: {status}",
            i + 1
        );
        Report::load(&path)
    };
    for i in 0..settings.pairs {
        let baseline_first = i.is_multiple_of(2);
        let (baseline, candidate) = if baseline_first {
            (trial(&a, i, "A")?, trial(&b, i, "B")?)
        } else {
            let candidate = trial(&b, i, "B")?;
            (trial(&a, i, "A")?, candidate)
        };
        study.pairs.push(Pair {
            baseline_first,
            baseline,
            candidate,
        });
    }
    ensure!(
        digest(&a)? == study.baseline_sha256 && digest(&b)? == study.candidate_sha256,
        "binary changed while measuring"
    );
    study.print()?;
    if let Some(path) = settings.output {
        let mut file = BufWriter::new(File::create_new(path)?);
        serde_json::to_writer(&mut file, &study)?;
        writeln!(file)?;
        file.flush()?;
    }
    Ok(())
}

#[test]
fn matched_trials_keep_one_control_binary_and_reject_wrong_order_or_changed_scores() -> Result<()> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/streams");
    archive(&dir)?;
    let mut paired = Study::load(&dir.join("paired.json"))?;
    let p = &mut paired.pairs[0];
    std::mem::swap(&mut p.baseline, &mut p.candidate);
    assert!(paired.check().is_err());
    let p = &mut paired.pairs[0];
    std::mem::swap(&mut p.baseline, &mut p.candidate);
    p.candidate.drift.recovered_after = Some(1);
    assert!(paired.check().is_err());
    Ok(())
}
