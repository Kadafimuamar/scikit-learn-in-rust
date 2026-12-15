//! Model service times and scheduled response times are different quantities.
//! A late wake-up must not silently move the schedule or erase missed work.
use super::{now_ms, replay, rss, write_new};
use anyhow::{Context, Result, ensure};
use clap::Args;
use serde::{Deserialize, Serialize};
use sklearn_bench::online::{Learner, RATE, SEED, SHIFT, Signal, WARMUP};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    thread,
    time::{Duration, Instant},
};

const TICKS: u64 = 50;
const PERIOD: Duration = Duration::from_millis(1000 / TICKS);

pub(super) mod audit;
pub(super) mod bursts;
pub(super) mod comparison;
mod ranks;
pub(super) mod together;
mod trials;
pub(super) mod waits;

#[derive(Args)]
pub(super) struct Settings {
    /// Duration after warm-up, 1–86400 seconds. Unpaced runs are limited to 60 s.
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..=86400))]
    seconds: u64,
    /// Rows/s in groups every 20 ms. Use a multiple of 50, or 0 for unpaced.
    #[arg(long, default_value_t = 1000, value_parser = clap::value_parser!(u64).range(0..=100000))]
    rate: u64,
    /// Reporting interval. At most 1,440 windows per run.
    #[arg(long, default_value_t = 300, value_parser = clap::value_parser!(u64).range(1..=86400))]
    window_seconds: u64,
    /// New directory for windows.jsonl and report.json.
    #[arg(long)]
    output: PathBuf,
}

// Exact nanoseconds through 63 ns, then 32 equal bins per power of two.
// This covers all u64 values in 1,920 counters, independent of run length.
fn bucket(ns: u64) -> usize {
    let shift = ns.checked_ilog2().unwrap_or(0).saturating_sub(5);
    (ns >> shift) as usize + 32 * shift as usize
}

fn ceiling(index: usize) -> u64 {
    let shift = (index / 32).saturating_sub(1);
    ((index - shift * 32) as u64) << shift | ((1_u64 << shift) - 1)
}

#[derive(Serialize, Deserialize, Debug)]
pub(super) struct Latency {
    pub p50: u64,
    pub p95: u64,
    pub p99: u64,
    pub max: u64,
}

pub(super) struct Histogram {
    bins: Vec<u64>,
    count: u64,
    max: u64,
}

impl Default for Histogram {
    fn default() -> Self {
        Self {
            bins: vec![0; bucket(u64::MAX) + 1],
            count: 0,
            max: 0,
        }
    }
}

impl Histogram {
    pub fn record(&mut self, duration: Duration) {
        let ns = duration.as_nanos() as u64;
        self.bins[bucket(ns)] += 1;
        self.count += 1;
        self.max = self.max.max(ns);
    }

    fn merge(&mut self, other: &Self) {
        for (left, right) in self.bins.iter_mut().zip(&other.bins) {
            *left += right;
        }
        self.count += other.count;
        self.max = self.max.max(other.max);
    }

    pub fn summary(&self) -> Option<Latency> {
        if self.count == 0 {
            return None;
        }
        let percentile = |pct: u64| {
            let rank = (self.count * pct).div_ceil(100);
            let mut sum = 0;
            for (index, n) in self.bins.iter().enumerate() {
                sum += n;
                if sum >= rank {
                    return ceiling(index).min(self.max);
                }
            }
            unreachable!("all recorded samples have a bin")
        };
        Some(Latency {
            p50: percentile(50),
            p95: percentile(95),
            p99: percentile(99),
            max: self.max,
        })
    }
}

#[derive(Default)]
struct Counters {
    predict: Histogram,
    update: Histogram,
    response: Histogram,
    dropped: u64,
    late: u64,
    rss_samples: u64,
    peak: u64,
    end: u64,
    sse: f64,
}

#[derive(Serialize, Deserialize)]
struct Window {
    until_s: u64,
    elapsed_ns: u64,
    completed: u64,
    rows_per_second: f64,
    dropped: u64,
    late: u64,
    predict_ns: Option<Latency>,
    update_ns: Option<Latency>,
    response_ns: Option<Latency>,
    rss_samples: u64,
    peak_bytes: u64,
    end_bytes: u64,
    online_rmse: Option<f64>,
}

impl Counters {
    fn sample(&mut self) -> Result<()> {
        self.end = rss()?;
        self.peak = self.peak.max(self.end);
        self.rss_samples += 1;
        Ok(())
    }

    fn merge(&mut self, other: &Self) {
        self.predict.merge(&other.predict);
        self.update.merge(&other.update);
        self.response.merge(&other.response);
        self.dropped += other.dropped;
        self.late += other.late;
        self.rss_samples += other.rss_samples;
        self.peak = self.peak.max(other.peak);
        self.end = other.end;
        self.sse += other.sse;
    }

    fn summary(&self, until_s: u64, elapsed: Duration) -> Window {
        let completed = self.predict.count;
        Window {
            until_s,
            elapsed_ns: elapsed.as_nanos() as u64,
            completed,
            rows_per_second: completed as f64 / elapsed.as_secs_f64(),
            dropped: self.dropped,
            late: self.late,
            predict_ns: self.predict.summary(),
            update_ns: self.update.summary(),
            response_ns: self.response.summary(),
            rss_samples: self.rss_samples,
            peak_bytes: self.peak,
            end_bytes: self.end,
            online_rmse: (completed > 0).then(|| (self.sse / completed as f64).sqrt()),
        }
    }
}

#[derive(Serialize, Deserialize)]
struct Report {
    system: String,
    start_ms: i64,
    end_ms: i64,
    seed: u64,
    learning_rate: f64,
    flip_every: usize,
    warmup: usize,
    target_rows_per_second: u64,
    period_ms: u64,
    window_seconds: u64,
    baseline_bytes: u64,
    windows_sha256: String,
    total: Window,
}

#[derive(Default)]
struct Experiment {
    stream: Signal,
    learner: Learner,
}

impl Experiment {
    fn process(&mut self, stats: &mut Counters, due: Option<Instant>) -> Result<()> {
        let (x, y) = self.stream.draw();
        let start = Instant::now();
        let prediction = self.learner.predict(&x)?;
        stats.predict.record(start.elapsed());
        stats.sse += (prediction - y).powi(2);
        let start = Instant::now();
        self.learner.learn(&x, y, WARMUP)?;
        let done = Instant::now();
        stats.update.record(done - start);
        if let Some(due) = due {
            let latency = done - due;
            stats.response.record(latency);
            stats.late += u64::from(latency >= PERIOD);
        }
        Ok(())
    }

    fn window(
        &mut self,
        rate: u64,
        start: Instant,
        from: u64,
        until: u64,
        mut wait: impl FnMut(Instant),
    ) -> Result<Counters> {
        let mut stats = Counters::default();
        stats.sample()?;
        let deadline = start + Duration::from_secs(until);
        let mut next_sample = start + Duration::from_secs(from + 1);
        if rate == 0 {
            while Instant::now() < deadline {
                self.process(&mut stats, None)?;
                if Instant::now() >= next_sample {
                    stats.sample()?;
                    next_sample += Duration::from_secs(1);
                }
            }
        } else {
            let group = rate / TICKS;
            for tick in from * TICKS..until * TICKS {
                let due = start + PERIOD * tick as u32;
                wait(due);
                if due.elapsed() >= PERIOD {
                    // Never grow a backlog. Unserved rows count against offered load.
                    stats.dropped += group;
                    continue;
                }
                for _ in 0..group {
                    self.process(&mut stats, Some(due))?;
                }
                if Instant::now() >= next_sample {
                    stats.sample()?;
                    next_sample = Instant::now() + Duration::from_secs(1);
                }
            }
            wait(deadline);
        }
        stats.sample()?;
        Ok(stats)
    }
}

/// Same generator, learner and timing boundaries as the unpaced run, but
/// every build processes exactly the same rows, independent of CPU speed.
pub(super) fn fixed_rows(rate: f64, rows: usize) -> Result<(Duration, Histogram, Histogram)> {
    let mut experiment = Experiment {
        learner: Learner::with_rate(rate),
        ..Default::default()
    };
    let mut warm = Counters::default();
    for _ in 0..WARMUP {
        experiment.process(&mut warm, None)?;
    }
    let mut stats = Counters::default();
    let start = Instant::now();
    for _ in 0..rows {
        experiment.process(&mut stats, None)?;
    }
    let elapsed = start.elapsed();
    ensure!(
        experiment.learner.updates() == rows + WARMUP && stats.sse.is_finite(),
        "invalid stream trial"
    );
    Ok((elapsed, stats.predict, stats.update))
}

fn wait_until(due: Instant) -> bool {
    if let Some(rest) = due.checked_duration_since(Instant::now()) {
        thread::sleep(rest);
        return true;
    }
    false
}

pub(super) fn run(settings: Settings) -> Result<()> {
    let Settings {
        seconds,
        rate,
        window_seconds,
        output,
    } = settings;
    ensure!(
        rate.is_multiple_of(TICKS),
        "--rate must be a multiple of 50"
    );
    ensure!(
        rate > 0 || seconds <= 60,
        "unpaced runs are limited to 60 seconds"
    );
    ensure!(
        seconds.div_ceil(window_seconds) <= 1440,
        "choose a larger window"
    );
    let system = crate::report::system()?;
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(&output).context("choose a new output directory")?;
    let path = output.join("windows.jsonl");
    let mut log = BufWriter::new(File::create_new(&path)?);
    let mut experiment = Experiment::default();
    let mut warm = Counters::default();
    for _ in 0..WARMUP {
        experiment.process(&mut warm, None)?;
    }
    let mut total = Counters::default();
    let baseline_bytes = rss()?;
    let start_ms = now_ms()?;
    let start = Instant::now();
    let mut last = start;
    for from in (0..seconds).step_by(window_seconds as usize) {
        let until = (from + window_seconds).min(seconds);
        let stats = experiment.window(rate, start, from, until, |due| {
            wait_until(due);
        })?;
        let end = Instant::now();
        let window = stats.summary(until, end - last);
        last = end;
        total.merge(&stats);
        serde_json::to_writer(&mut log, &window)?;
        writeln!(log)?;
        log.flush()?;
    }
    let end_ms = now_ms()?;
    let total = total.summary(seconds, last - start);
    ensure!(
        total.completed > 0 && total.completed as usize + WARMUP == experiment.learner.updates(),
        "no samples or inconsistent learning clock"
    );
    ensure!(
        rate == 0 || total.completed + total.dropped == seconds * rate,
        "unaccounted rows"
    );
    let report = Report {
        system,
        start_ms,
        end_ms,
        seed: SEED,
        learning_rate: RATE,
        flip_every: SHIFT,
        warmup: WARMUP,
        target_rows_per_second: rate,
        period_ms: PERIOD.as_millis() as u64,
        window_seconds,
        baseline_bytes,
        windows_sha256: replay::digest(&fs::read(path)?),
        total,
    };
    write_new(&output.join("report.json"), &report)?;
    println!("{}", serde_json::to_string_pretty(&report.total)?);
    Ok(())
}

impl Window {
    fn check(&self, rate: u64, span: u64) -> Result<()> {
        let expected_rate = self.completed as f64 * 1e9 / self.elapsed_ns as f64;
        ensure!(
            self.elapsed_ns > 0
                && (self.rows_per_second - expected_rate).abs() <= 1e-6
                && self.rss_samples > 0
                && self.peak_bytes >= self.end_bytes
                && self.end_bytes > 0
                && self.late <= self.completed
                && self.online_rmse.is_some() == (self.completed > 0)
                && self.online_rmse.is_none_or(|n| n >= 0.),
            "inconsistent throughput, RSS or error at {}s",
            self.until_s
        );
        if rate == 0 {
            ensure!(
                self.dropped == 0 && self.late == 0,
                "unpaced load has no deadlines"
            );
        } else {
            ensure!(
                self.completed.checked_add(self.dropped) == Some(rate * span)
                    && self.dropped.is_multiple_of(rate / TICKS),
                "lost rows at {}s",
                self.until_s
            );
        }
        for (latency, present) in [
            (&self.predict_ns, self.completed > 0),
            (&self.update_ns, self.completed > 0),
            (&self.response_ns, self.completed > 0 && rate > 0),
        ] {
            ensure!(
                latency.is_some() == present,
                "unexpected latency sample count"
            );
            if let Some(q) = latency {
                q.check(self.completed)?;
            }
        }
        if let Some(q) = &self.response_ns {
            let (min, max) = q.through(self.completed, PERIOD.as_nanos() as u64 - 1);
            ensure!(
                (min..=max).contains(&(self.completed - self.late)),
                "deadline count disagrees with response ranks at {}s",
                self.until_s
            );
        }
        Ok(())
    }
}

pub(super) fn preview(bytes: &[u8], rate: u64) -> Result<serde_json::Value> {
    ensure!(
        (TICKS..=100_000).contains(&rate) && rate.is_multiple_of(TICKS),
        "expected a paced rate from 50 to 100000 in multiples of 50"
    );
    let mut windows = vec![];
    let mut until = 0;
    let mut elapsed = 0_u128;
    for line in std::str::from_utf8(bytes)?.lines() {
        let w: Window = serde_json::from_str(line)?;
        ensure!(
            windows.len() < 1440 && w.until_s > until && w.until_s <= 86400,
            "bad window order"
        );
        w.check(rate, w.until_s - until)?;
        until = w.until_s;
        elapsed += u128::from(w.elapsed_ns);
        windows.push(w);
    }
    ensure!(!windows.is_empty(), "no completed load window yet");
    ensure!(
        elapsed >= u128::from(until) * 1_000_000_000,
        "elapsed time shorter than schedule"
    );
    let sum = |f: fn(&Window) -> u64| windows.iter().map(f).sum::<u64>();
    let worst = |f: fn(&Window) -> &Option<Latency>| {
        windows
            .iter()
            .filter_map(|w| f(w).as_ref().map(|t| t.p99))
            .max()
    };
    let completed = sum(|w| w.completed);
    Ok(serde_json::json!({
        "windows": windows.len(), "scheduled_s": until, "elapsed_s": elapsed as f64 / 1e9,
        "offered_per_second": rate, "completed": completed,
        "rows_per_second": completed as f64 * 1e9 / elapsed as f64,
        "late": sum(|w| w.late), "dropped": sum(|w| w.dropped),
        "peak_bytes": windows.iter().map(|w| w.peak_bytes).max(),
        "end_bytes": windows.last().unwrap().end_bytes,
        "worst_window_p99_ns": {
            "predict": worst(|w| &w.predict_ns),
            "update": worst(|w| &w.update_ns),
            "response": worst(|w| &w.response_ns)
        }
    }))
}

// Per-window percentiles cannot be averaged to recover pooled percentiles.
// Check the observed maxima, sums, elapsed time, rates and weighted RMSE.
struct Run {
    report: Report,
    windows: Vec<Window>,
}

fn load(dir: &Path) -> Result<Run> {
    let report: Report =
        serde_json::from_slice(&super::read_bounded(&dir.join("report.json"), 8192)?)?;
    let bytes = super::read_bounded(&dir.join("windows.jsonl"), 2 * 1024 * 1024)?;
    let windows = check_windows(&report, &bytes)?;
    Ok(Run { report, windows })
}

fn check_windows(report: &Report, bytes: &[u8]) -> Result<Vec<Window>> {
    ensure!(
        report.windows_sha256 == replay::digest(bytes),
        "load window SHA-256 mismatch"
    );
    let rate = report.target_rows_per_second;
    let total = &report.total;
    let seconds = total.until_s;
    ensure!(
        rate <= 100_000
            && rate.is_multiple_of(TICKS)
            && (1..=86400).contains(&seconds)
            && (rate > 0 || seconds <= 60)
            && (1..=86400).contains(&report.window_seconds)
            && seconds.div_ceil(report.window_seconds) <= 1440
            && report.period_ms == PERIOD.as_millis() as u64
            && report.warmup == WARMUP
            && report.flip_every == SHIFT
            && report.seed == SEED
            && report.learning_rate == RATE
            && report.baseline_bytes > 0
            && !report.system.is_empty()
            && (1..=4_102_444_800_000).contains(&report.start_ms)
            && report.end_ms > report.start_ms
            && report.end_ms.abs_diff(report.start_ms) >= seconds * 999
            && total.elapsed_ns >= seconds * 1_000_000_000
            && total.completed > 0,
        "invalid streaming load metadata"
    );
    total.check(rate, seconds)?;
    let mut from = 0;
    let mut sums = [0_u128; 5];
    let mut maxima = [0; 4];
    let mut sse = 0.;
    let counts = |w: &Window| [w.elapsed_ns, w.completed, w.dropped, w.late, w.rss_samples];
    let peaks = |w: &Window| {
        [
            w.peak_bytes,
            w.predict_ns.as_ref().map_or(0, |q| q.max),
            w.update_ns.as_ref().map_or(0, |q| q.max),
            w.response_ns.as_ref().map_or(0, |q| q.max),
        ]
    };
    let mut end = 0;
    let mut windows = vec![];
    for line in std::str::from_utf8(bytes)?.lines() {
        let w: Window = serde_json::from_str(line)?;
        ensure!(
            from < seconds && w.until_s == (from + report.window_seconds).min(seconds),
            "missing or duplicate window"
        );
        w.check(rate, w.until_s - from)?;
        for (sum, count) in sums.iter_mut().zip(counts(&w)) {
            *sum += u128::from(count);
        }
        for (high, peak) in maxima.iter_mut().zip(peaks(&w)) {
            *high = (*high).max(peak);
        }
        sse += w.online_rmse.unwrap_or(0.).powi(2) * w.completed as f64;
        end = w.end_bytes;
        from = w.until_s;
        windows.push(w);
    }
    ensure!(
        from == seconds
            && sums == counts(total).map(u128::from)
            && maxima == peaks(total)
            && end == total.end_bytes
            && ((sse / total.completed as f64).sqrt() - total.online_rmse.unwrap()).abs() < 1e-9,
        "load totals disagree with recorded windows"
    );
    ranks::check_pooled(&windows, total)?;
    Ok(windows)
}

pub(super) fn verify_unpaced(dir: &Path) -> Result<()> {
    ensure!(
        load(dir)?.report.target_rows_per_second == 0,
        "expected an unpaced run"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogram_covers_boundaries_and_merged_percentiles_are_weighted_by_sample() {
        for power in 0..64 {
            let top = 1_u64 << power;
            for n in [top - 1, top, top + 1, u64::MAX] {
                let upper = ceiling(bucket(n));
                assert!(upper >= n && upper - n <= n / 32);
            }
        }
        let mut a = Histogram::default();
        let mut b = Histogram::default();
        assert!(a.summary().is_none());
        for i in 1..=100 {
            let h = if i <= 90 { &mut a } else { &mut b };
            h.record(Duration::from_nanos(i));
        }
        a.merge(&b);
        let q = a.summary().unwrap();
        assert_eq!((q.p50, q.p95, q.p99, q.max), (50, 95, 99, 100));
    }
}
