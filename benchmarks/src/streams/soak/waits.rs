//! Hold the release binary, inputs and offered load fixed. Change only
//! whether the worker gets a second chance to sleep before its deadline.
use super::{
    Counters, Experiment, PERIOD, RATE, SEED, SHIFT, TICKS, WARMUP, Window, audit, bursts, now_ms,
    trials::{self, PAIRS, design},
    wait_until, write_new,
};
use crate::streams::read_bounded;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    path::Path,
    time::{Duration, Instant},
};

const SHORT: u64 = 15;
const LONG: u64 = 300;
const ROWS_PER_SECOND: u64 = 1000;
const EARLY_MS: u64 = 2;

// The first, fixed-duration recording predates the long option.
fn original_duration() -> u64 {
    SHORT
}

#[derive(Serialize, Deserialize)]
struct Trial {
    start_ms: i64,
    early_ms: u64,
    sleeps: u64,
    window: Window,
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
    system: String,
    seed: u64,
    learning_rate: f64,
    flip_every: usize,
    warmup: usize,
    rows_per_second: u64,
    period_ms: u64,
    #[serde(default = "original_duration")]
    trial_seconds: u64,
    pairs: Vec<Pair>,
}

fn trial(early_ms: u64, seconds: u64, rate: u64) -> Result<Trial> {
    let mut model = Experiment::default();
    let mut warm = Counters::default();
    for _ in 0..WARMUP {
        model.process(&mut warm, None)?;
    }
    let mut sleeps = 0;
    let advance = Duration::from_millis(early_ms);
    let start_ms = now_ms()?;
    let start = Instant::now();
    let stats = model.window(rate, start, 0, seconds, |due| {
        if early_ms > 0
            && let Some(early) = due.checked_sub(advance)
        {
            sleeps += u64::from(wait_until(early));
        }
        // Overslept? No second sleep, no spin and no change to the drop rule.
        sleeps += u64::from(wait_until(due));
    })?;
    let window = stats.summary(seconds, start.elapsed());
    Ok(Trial {
        start_ms,
        early_ms,
        sleeps,
        window,
    })
}

impl Study {
    fn check(&self) -> Result<f64> {
        let seconds = self.trial_seconds;
        ensure!(
            self.pairs.len() == 2 * PAIRS
                && matches!(
                    (seconds, self.rows_per_second),
                    (SHORT | LONG, ROWS_PER_SECOND) | (bursts::SECONDS, bursts::RATE)
                )
                && !self.system.is_empty()
                && self.seed == SEED
                && self.learning_rate == RATE
                && self.flip_every == SHIFT
                && self.warmup == WARMUP
                && self.period_ms == PERIOD.as_millis() as u64,
            "different scheduler experiment"
        );
        let mut last = 0;
        let mut windows = vec![];
        for (pair, (control, first)) in self.pairs.iter().zip(design()) {
            ensure!(
                pair.control == control
                    && pair.baseline_first == first
                    && pair.baseline.early_ms == 0
                    && pair.candidate.early_ms == if control { 0 } else { EARLY_MS },
                "unexpected wait policy or pair order"
            );
            let mut trials = [&pair.baseline, &pair.candidate];
            if !first {
                trials.reverse();
            }
            for trial in trials {
                let w = &trial.window;
                // Wall time establishes trial order only. Clock corrections
                // can shorten start-to-start gaps; time trials with Instant.
                ensure!(
                    trial.start_ms > last
                        && w.until_s == seconds
                        && w.completed > 0
                        && w.elapsed_ns >= seconds * 1_000_000_000
                        && trial.sleeps <= seconds * TICKS * (1 + u64::from(trial.early_ms > 0)),
                    "invalid scheduler trial"
                );
                last = trial.start_ms;
                w.check(self.rows_per_second, seconds)?;
                windows.push(w);
            }
        }
        audit::check_prefixes(windows)
    }

    fn print(&self) -> Result<()> {
        let gap = self.check()?;
        let seconds = self.trial_seconds;
        println!(
            "{PAIRS} pairs each · {seconds} seconds/trial · {} offered rows/s · worst absolute prefix RMSE difference {gap:e}",
            self.rows_per_second
        );
        for control in [true, false] {
            let pairs: Vec<_> = self.pairs.iter().filter(|p| p.control == control).collect();
            let windows: Vec<_> = pairs
                .iter()
                .map(|p| [&p.baseline.window, &p.candidate.window])
                .collect();
            let sleeps = [
                pairs.iter().map(|p| p.baseline.sleeps).sum(),
                pairs.iter().map(|p| p.candidate.sleeps).sum(),
            ];
            let label = if control {
                "Control A/A"
            } else {
                "Single/split"
            };
            trials::print(label, &windows, Some(sleeps));
        }
        Ok(())
    }
}

fn load(path: &Path) -> Result<Study> {
    Ok(serde_json::from_slice(&read_bounded(path, 128 * 1024)?)?)
}

pub(in crate::streams) fn review(path: &Path) -> Result<()> {
    load(path)?.print()
}

pub(in crate::streams) fn archive(root: &Path) -> Result<()> {
    let short = load(&root.join("waits.json"))?;
    let long = load(&root.join("waits-long.json"))?;
    let burst = load(&root.join("waits-burst.json"))?;
    ensure!(
        short.trial_seconds == SHORT
            && long.trial_seconds == LONG
            && burst.trial_seconds == bursts::SECONDS
            && short.system == long.system
            && short.system == burst.system,
        "expected short, long and burst wait trials on the same host"
    );
    short.check()?;
    long.check()?;
    burst.check()?;
    Ok(())
}

pub(in crate::streams) fn run(output: &Path, long: bool, burst: bool) -> Result<()> {
    ensure!(!output.try_exists()?, "choose a new output file");
    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let (seconds, rate) = if burst {
        (bursts::SECONDS, bursts::RATE)
    } else {
        (if long { LONG } else { SHORT }, ROWS_PER_SECOND)
    };
    let system = crate::report::system()?;
    let mut pairs = Vec::new();
    for (control, baseline_first) in design() {
        let early = if control { 0 } else { EARLY_MS };
        let (baseline, candidate) = if baseline_first {
            (trial(0, seconds, rate)?, trial(early, seconds, rate)?)
        } else {
            let candidate = trial(early, seconds, rate)?;
            (trial(0, seconds, rate)?, candidate)
        };
        pairs.push(Pair {
            control,
            baseline_first,
            baseline,
            candidate,
        });
    }
    let study = Study {
        system,
        seed: SEED,
        learning_rate: RATE,
        flip_every: SHIFT,
        warmup: WARMUP,
        rows_per_second: rate,
        period_ms: PERIOD.as_millis() as u64,
        trial_seconds: seconds,
        pairs,
    };
    // Retain the original measurements even if offline verification fails.
    write_new(output, &study)?;
    study.print()
}

#[test]
fn reject_a_mislabeled_control_or_a_reordered_trial() -> Result<()> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/streams/waits.json");
    let mut study = load(&path)?;
    study.check()?;
    study.rows_per_second = bursts::RATE;
    assert!(study.check().is_err());
    study.trial_seconds = bursts::SECONDS;
    assert!(study.check().is_err());
    study.rows_per_second = ROWS_PER_SECOND;
    study.trial_seconds = LONG;
    assert!(study.check().is_err());
    study.trial_seconds = SHORT;
    let first = &mut study.pairs[0];
    first.candidate.early_ms = EARLY_MS;
    assert!(study.check().is_err());
    let first = &mut study.pairs[0];
    first.candidate.early_ms = 0;
    std::mem::swap(&mut first.baseline, &mut first.candidate);
    assert!(study.check().is_err());
    Ok(())
}
