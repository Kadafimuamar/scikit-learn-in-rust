//! Both workers use these exact split generators, clocks and RSS sampling code.
use anyhow::{Context, Result, ensure};
use memory_stats::memory_stats;
use serde::{Deserialize, Serialize};
use std::{
    hint::black_box,
    path::PathBuf,
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

pub mod builds;
pub mod criteo;
mod data;
pub mod online;
pub mod sparse;
pub use data::{Case, Job, Request, sigmoid_samples};
mod stream;
pub use stream::{BATCH_ROWS, predict_batches, training_batches};

// Cargo's target cache can prune package resources while retaining parts
// of a virtual environment. Keep the reference installation separate.
pub const ENVIRONMENT: &str = "benchmarks/.venv";

pub fn interpreter() -> PathBuf {
    PathBuf::from(ENVIRONMENT).join(if cfg!(windows) {
        "Scripts/python.exe"
    } else {
        "bin/python"
    })
}

pub fn packages() -> PathBuf {
    PathBuf::from(ENVIRONMENT).join(if cfg!(windows) {
        "Lib/site-packages"
    } else {
        "lib/python3.12/site-packages"
    })
}

pub fn digits_path() -> PathBuf {
    packages().join("sklearn/datasets/data/digits.csv.gz")
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Phase {
    pub trials_ms: Vec<f64>,
    pub median_ms: f64,
    pub rows_per_second: f64,
    pub baseline_mib: f64,
    pub peak_mib: f64,
    pub extra_mib: f64,
}

#[derive(Serialize, Deserialize)]
pub struct Worker {
    pub fit: Phase,
    pub inference: Phase,
    pub predictions: Vec<f64>,
    pub versions: Option<String>,
}

fn rss() -> Result<usize> {
    Ok(memory_stats()
        .context("process RSS unavailable on this host")?
        .physical_mem)
}

// Read current RSS, not the process high-water mark: the latter would include
// training allocations in the inference measurement even after they were freed.
pub fn profile<T>(run: impl FnOnce() -> Result<T>) -> Result<(T, usize, usize)> {
    let (started, ready) = mpsc::channel();
    let (stop, done) = mpsc::channel::<()>();
    let monitor = thread::spawn(move || -> Result<usize> {
        let mut peak = rss()?;
        started.send(peak)?;
        while let Err(mpsc::RecvTimeoutError::Timeout) =
            done.recv_timeout(Duration::from_micros(500))
        {
            peak = peak.max(rss()?);
        }
        Ok(peak)
    });
    let baseline = ready.recv().context("RSS sampler could not start")?;
    let output = run();
    let end = rss();
    drop(stop);
    let peak = monitor.join().expect("RSS sampler panicked")?.max(end?);
    Ok((black_box(output?), baseline, peak))
}

/// Profile the first call. Time fresh calls without the sampler, dropping the
/// previous result *before* the next clock starts. Keep only the final result.
pub fn measure<T>(rows: usize, repeats: usize, run: impl Fn() -> Result<T>) -> Result<(Phase, T)> {
    measure_passes(rows, repeats, |_| {
        let start = Instant::now();
        let result = black_box(run()?);
        Ok((start.elapsed(), result))
    })
}

/// Each pass returns the time in estimator calls only. The warm-up samples
/// RSS across the whole pass, including input buffers and any retained state.
/// A caller reusing a mutable buffer must restore its contents before timing.
pub fn measure_passes<T>(
    rows: usize,
    repeats: usize,
    mut pass: impl FnMut(bool) -> Result<(Duration, T)>,
) -> Result<(Phase, T)> {
    ensure!(repeats > 0, "need at least one trial");
    let (_, baseline, peak) = profile(|| pass(false))?;
    let mut trials_ms = Vec::with_capacity(repeats);
    let mut last = None;
    for i in 0..repeats {
        drop(last.take());
        let (duration, result) = pass(i + 1 == repeats)?;
        let elapsed = duration.as_secs_f64() * 1e3;
        ensure!(elapsed > 0., "elapsed time below clock resolution");
        trials_ms.push(elapsed);
        last = Some(result);
    }
    let mut sorted = trials_ms.clone();
    sorted.sort_by(f64::total_cmp);
    let median_ms = (sorted[(repeats - 1) / 2] + sorted[repeats / 2]) / 2.;
    Ok((
        Phase {
            trials_ms,
            median_ms,
            rows_per_second: rows as f64 * 1e3 / median_ms,
            baseline_mib: baseline as f64 / 1048576.,
            peak_mib: peak as f64 / 1048576.,
            extra_mib: (peak - baseline) as f64 / 1048576.,
        },
        last.unwrap(),
    ))
}
