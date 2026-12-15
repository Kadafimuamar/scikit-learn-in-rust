//! One baseline and two copies of the candidate, each with an independent
//! schedule. Name the comparison and control before starting any worker.
use super::{Run, audit, comparison, load, write_new};
use crate::streams::{
    bench::paired::{binaries, digest},
    read_bounded, verify,
};
use anyhow::{Context, Result, ensure};
use clap::Args;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
};

const NAMES: [&str; 3] = ["a", "b", "c"];
const WINDOWS: u64 = 24;
const OFFERED: u64 = 1000;

#[derive(Args)]
pub(in crate::streams) struct Settings {
    /// Record all three workers in a new directory (24 windows per worker).
    #[arg(long, required_unless_present = "read", conflicts_with = "read")]
    record: Option<PathBuf>,
    /// Review a completed recording offline, including a scalar replay of each worker.
    #[arg(long, conflicts_with_all = ["baseline", "candidate", "window_seconds"])]
    read: Option<PathBuf>,
    /// Save the two comparisons to a new file.
    #[arg(long)]
    output: Option<PathBuf>,
    /// Local sklearn-bench executable for A. Defaults to the current executable.
    #[arg(long)]
    baseline: Option<PathBuf>,
    /// Local sklearn-bench executable for B and C. Defaults to the current executable.
    #[arg(long)]
    candidate: Option<PathBuf>,
    /// Require the same binaries as an earlier `streams paired` recording.
    #[arg(long)]
    expect_pair: Option<PathBuf>,
    /// Five seconds gives a two-minute exercise. Use 300 for two hours.
    #[arg(long, default_value_t = 5, value_parser = clap::value_parser!(u64).range(1..=300))]
    window_seconds: u64,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Recording {
    window_seconds: u64,
    binary_sha256: [String; 3],
    report_sha256: [String; 3],
}

// Do not leave a two-hour job behind if another child fails to start.
#[derive(Default)]
struct Workers(Vec<Child>);

impl Drop for Workers {
    fn drop(&mut self) {
        for child in &mut self.0 {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn launch(root: &Path, window: u64, paths: [&Path; 3]) -> Result<()> {
    let mut workers = Workers::default();
    for (path, name) in paths.into_iter().zip(NAMES) {
        let worker = Command::new(path)
            .args([
                "streams",
                "soak",
                "--seconds",
                &(window * WINDOWS).to_string(),
                "--window-seconds",
                &window.to_string(),
                "--rate",
                &OFFERED.to_string(),
                "--output",
            ])
            .arg(root.join(name))
            .env("RAYON_NUM_THREADS", "1")
            .env("OPENBLAS_NUM_THREADS", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .spawn()
            .with_context(|| format!("starting worker {name} at {}", path.display()))?;
        workers.0.push(worker);
    }
    for (worker, name) in workers.0.iter_mut().zip(NAMES) {
        let status = worker.wait()?;
        ensure!(status.success(), "worker {name} failed: {status}");
    }
    workers.0.clear();
    Ok(())
}

fn record(root: &Path, settings: &Settings) -> Result<()> {
    let here = env::current_exe()?;
    let a = settings.baseline.as_ref().unwrap_or(&here).canonicalize()?;
    let b = settings
        .candidate
        .as_ref()
        .unwrap_or(&here)
        .canonicalize()?;
    let hashes = [digest(&a)?, digest(&b)?];
    if let Some(file) = &settings.expect_pair {
        ensure!(
            hashes == binaries(file)?,
            "executables differ from the earlier pair"
        );
    }
    if let Some(parent) = root.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(root).context("choose a new recording directory")?;
    let window = settings.window_seconds;
    println!(
        "A {} · B and C {} · {} seconds each",
        hashes[0],
        hashes[1],
        window * WINDOWS
    );
    launch(root, window, [&a, &b, &b])?;
    ensure!(
        hashes == [digest(&a)?, digest(&b)?],
        "executable changed during run"
    );
    let report = |name: &str| -> Result<String> {
        let path = root.join(name);
        let run = load(&path)?;
        let r = &run.report;
        ensure!(
            r.target_rows_per_second == OFFERED
                && r.window_seconds == window
                && r.total.until_s == window * WINDOWS,
            "unexpected schedule from {name}"
        );
        println!(
            "{name} · start {} · {} completed · {} dropped · {} late",
            r.start_ms, r.total.completed, r.total.dropped, r.total.late
        );
        digest(&path.join("report.json"))
    };
    let [a, b] = hashes;
    let saved = Recording {
        window_seconds: window,
        binary_sha256: [a, b.clone(), b],
        report_sha256: [report("a")?, report("b")?, report("c")?],
    };
    write_new(&root.join("recording.json"), &saved)
}

fn shared_span(starts: [i64; 3], ends: [i64; 3], window: u64) -> Result<u64> {
    let skew = starts
        .iter()
        .max()
        .unwrap()
        .abs_diff(*starts.iter().min().unwrap());
    let duration = (window * WINDOWS * 1000) as i64;
    ensure!(
        skew <= 2000
            && skew < window * 1000
            && starts
                .iter()
                .zip(ends)
                .all(|(&start, end)| end.abs_diff(start + duration) <= 1000),
        "worker clocks do not support simultaneous comparisons"
    );
    Ok(window * 1000 - skew)
}

fn review(root: &Path, pair: Option<&Path>, archived: bool) -> Result<Value> {
    let meta: Recording =
        serde_json::from_slice(&read_bounded(&root.join("recording.json"), 2048)?)?;
    let window = meta.window_seconds;
    ensure!(
        (1..=300).contains(&window) && (!archived || window == 300),
        "unexpected window length"
    );
    let [a, b, c] = &meta.binary_sha256;
    ensure!(
        b == c
            && [a, b]
                .iter()
                .all(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())),
        "invalid binary fingerprints or different control executable"
    );
    if let Some(path) = pair {
        ensure!(
            binaries(path)?.each_ref() == [a, b],
            "executables differ from the earlier pair"
        );
    }
    let worker = |i: usize| -> Result<Run> {
        let name = NAMES[i];
        let dir = root.join(name);
        let run = load(&dir)?;
        ensure!(
            digest(&dir.join("report.json"))? == meta.report_sha256[i],
            "worker {name} report SHA-256 mismatch"
        );
        let r = &run.report;
        ensure!(
            r.target_rows_per_second == OFFERED
                && r.window_seconds == window
                && r.total.until_s == window * WINDOWS,
            "unexpected schedule from {name}"
        );
        Ok(run)
    };
    let runs = [worker(0)?, worker(1)?, worker(2)?];
    ensure!(
        runs.iter()
            .all(|r| r.report.system == runs[0].report.system),
        "different environments"
    );
    let shared = shared_span(
        runs.each_ref().map(|r| r.report.start_ms),
        runs.each_ref().map(|r| r.report.end_ms),
        window,
    )?;
    let processes = runs.each_ref().map(|r| {
        let k = r.windows.len() / 4;
        json!({
            "report": r.report,
            "first_quarter_mib": audit::median_mib(&r.windows[..k]),
            "last_quarter_mib": audit::median_mib(&r.windows[r.windows.len()-k..]),
        })
    });
    let [a, b, c] = &runs;
    let comparison = comparison::interior(a, b);
    let control = comparison::interior(b, c);
    let (widest_window, gap) = control.widest_gap();
    if !archived {
        for (name, run) in NAMES.into_iter().zip(&runs) {
            let (worst, total) = audit::check_errors(&run.windows, &run.report.total)?;
            let k = run.windows.len() / 4;
            println!(
                "{name} · absolute RMSE difference: worst window {worst:e}, total {total:e} · median end RSS {:.3} → {:.3} MiB",
                audit::median_mib(&run.windows[..k]),
                audit::median_mib(&run.windows[3 * k..])
            );
        }
        println!(
            "Windows 2–23 · {shared} ms shared by all three · largest absolute control gap: {gap:+} at window {widest_window}"
        );
        for (label, m) in [("B − A", &comparison), ("C − B", &control)] {
            println!("{label}: missed offers {:+} total", m.total_miss_change());
            comparison::print_matched(m);
        }
    }
    Ok(json!({
        "recording": meta, "workers": processes, "shared_ms_per_window": shared,
        "comparison": comparison, "control": control,
        "misses_b_minus_a": comparison.total_miss_change(),
        "misses_c_minus_b": control.total_miss_change(),
        "widest_control_gap": {"window": widest_window, "misses_c_minus_b": gap}
    }))
}

pub(in crate::streams) fn archive(root: &Path) -> Result<()> {
    let dir = root.join("together");
    let result = review(&dir, Some(&root.join("borrowed-paired.json")), true)?;
    let saved = serde_json::from_slice(&read_bounded(&dir.join("comparison.json"), 128 * 1024)?)?;
    ensure!(
        verify::agrees(&result, &saved),
        "stale simultaneous comparison"
    );
    Ok(())
}

pub(in crate::streams) fn run(settings: Settings) -> Result<()> {
    let root = if let Some(path) = &settings.read {
        path
    } else {
        let root = settings
            .record
            .as_ref()
            .context("missing recording directory")?;
        record(root, &settings)?;
        root
    };
    let result = review(root, settings.expect_pair.as_deref(), false)?;
    if let Some(path) = &settings.output {
        write_new(path, &result)?;
    }
    Ok(())
}

#[test]
fn clock_checks_cover_every_worker_and_require_common_time() -> Result<()> {
    let starts = [10_000, 8_000, 9_000];
    let ends = starts.map(|s| s + 7_200_000);
    assert_eq!(shared_span(starts, ends, 300)?, 298_000);
    for i in 0..3 {
        let mut shifted = ends;
        shifted[i] += 1000;
        assert!(shared_span(starts, shifted, 300).is_ok());
        shifted[i] += 1;
        assert!(shared_span(starts, shifted, 300).is_err());
    }
    assert!(shared_span([10_001, 8_000, 9_000], ends, 300).is_err());
    assert!(shared_span(starts, starts.map(|s| s + 48_000), 2).is_err());
    Ok(())
}
