//! Short iteration loop. The archive supplies observations and issue times,
//! never the performance numbers. Each pass starts with empty learner state.
use super::{
    FEEDS, Feed, Poll, Track, drift, now_ms, read_bounded, replay, rss,
    soak::{self, Histogram, Latency},
    write_new,
};
use anyhow::{Context, Result, ensure};
use clap::Args;
use serde::{Deserialize, Serialize};
use sklearn_bench::online::RATE;
use std::{
    collections::BTreeMap,
    hint::black_box,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

const ROWS: usize = 32_768;
const VERSION: u32 = 1;
pub(super) mod paired;
pub(super) const FIXTURE_SHA256: &str =
    "c318c0d076df2cf08153b3450b7cdf5c965a7afc1154c27ed9858a6d57bbc9d9";

#[derive(Args)]
pub(super) struct Settings {
    /// Use a complete capture or an immutable preview instead of the small fixture.
    #[arg(long)]
    capture: Option<PathBuf>,
    /// Constant SGD learning rate in (0, 0.5]. Applies only to these trials.
    #[arg(long, default_value_t = RATE)]
    eta: f64,
    /// Timed repetitions after one discarded warm-up.
    #[arg(long, default_value_t = 7, value_parser = clap::value_parser!(u32).range(3..=31))]
    repeats: u32,
    /// Save scores and individual trials to a new JSON file.
    #[arg(long)]
    output: Option<PathBuf>,
    /// Compare with a prior run on the same machine, input and trial sizes.
    #[arg(long)]
    compare: Option<PathBuf>,
    /// For optimizations: fail if the forecast scores or drift windows change.
    #[arg(long, requires = "compare")]
    require_equivalent: bool,
}

#[derive(Serialize, Deserialize, PartialEq)]
struct Quality {
    accepted: u32,
    updates: u32,
    scored: usize,
    errors: BTreeMap<String, replay::Errors>,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    elapsed_ns: u64,
    predict_ns: Latency,
    update_ns: Latency,
    rss_end_bytes: u64,
}

impl Trial {
    fn finish((elapsed, predict, update): (Duration, Histogram, Histogram)) -> Result<Self> {
        Ok(Self {
            elapsed_ns: elapsed.as_nanos().try_into()?,
            predict_ns: predict.summary().context("need trained predictions")?,
            update_ns: update.summary().context("need eligible updates")?,
            rss_end_bytes: rss()?,
        })
    }
}

#[derive(Serialize, Deserialize)]
struct Workload {
    rows_per_trial: usize,
    trials: Vec<Trial>,
}

#[derive(Serialize, Deserialize)]
struct Report {
    version: u32,
    system: String,
    start_ms: i64,
    events_sha256: String,
    polls_per_pass: usize,
    passes_per_trial: usize,
    eta: f64,
    quality: BTreeMap<Feed, Quality>,
    drift: drift::Report,
    sensors: Workload,
    generated: Workload,
}

pub(super) fn input(capture: Option<&Path>) -> Result<(String, u32, Vec<Poll>)> {
    if let Some(dir) = capture {
        let input = replay::Snapshot::open(dir)?;
        return Ok((input.hash, input.minutes, input.polls));
    }
    let bytes = include_bytes!("../../fixtures/streams.jsonl");
    ensure!(
        replay::digest(bytes) == FIXTURE_SHA256,
        "development fixture changed"
    );
    let polls = replay::parse(bytes, 1, i64::MAX, 54, 126)?;
    Ok((FIXTURE_SHA256.to_owned(), 54, polls))
}

fn scores(minutes: u32, polls: &[Poll], eta: f64) -> Result<BTreeMap<Feed, Quality>> {
    let mut results = BTreeMap::new();
    for feed in FEEDS {
        // Always check the recorded trajectory before trying another rate.
        let original = replay::evaluate_feed(feed, minutes, polls, RATE)?;
        let result = if eta == RATE {
            original
        } else {
            let tuned = replay::evaluate_feed(feed, minutes, polls, eta)?;
            ensure!(tuned.scored == original.scored, "changed target set");
            tuned
        };
        results.insert(
            feed,
            Quality {
                accepted: result.accepted,
                updates: result.updates,
                scored: result.scored,
                errors: result.errors,
            },
        );
    }
    ensure!(
        results.values().any(|q| q.scored > 0),
        "capture has no shared targets after warm-up"
    );
    Ok(results)
}

fn sensors(polls: &[Poll], passes: usize, eta: f64) -> Result<Trial> {
    let mut predict = Histogram::default();
    let mut update = Histogram::default();
    let start = Instant::now();
    for _ in 0..passes {
        let mut tracks = FEEDS.map(|_| Track::with_rate(eta));
        for poll in polls {
            let step = tracks[poll.feed as usize].observe(
                poll.feed,
                poll.reading,
                poll.received_ms,
                || Ok(poll.forecast.context("missing issue time")?.issued_ms),
            )?;
            black_box(step.scored);
            if let Some(f) = black_box(step.forecast) {
                if let Some(ns) = f.predict_ns {
                    predict.record(Duration::from_nanos(ns));
                }
                if let Some(ns) = f.update_ns {
                    update.record(Duration::from_nanos(ns));
                }
            }
        }
    }
    Trial::finish((start.elapsed(), predict, update))
}

impl Workload {
    fn validate(&self, rows: usize, repeats: u32) -> Result<()> {
        ensure!(
            self.rows_per_trial == rows && self.trials.len() == repeats as usize,
            "different rows or repetitions in baseline"
        );
        for t in &self.trials {
            ensure!(
                t.elapsed_ns > 0 && t.rss_end_bytes > 0,
                "invalid baseline trial"
            );
            for q in [&t.predict_ns, &t.update_ns] {
                ensure!(
                    q.p50 <= q.p95 && q.p95 <= q.p99 && q.p99 <= q.max,
                    "invalid latency distribution"
                );
            }
        }
        Ok(())
    }

    fn median(&self, measure: impl Fn(&Trial) -> f64) -> f64 {
        let mut sorted: Vec<_> = self.trials.iter().map(measure).collect();
        sorted.sort_unstable_by(f64::total_cmp);
        (sorted[(sorted.len() - 1) / 2] + sorted[sorted.len() / 2]) / 2.
    }

    fn speed(&self) -> f64 {
        self.median(|t| self.rows_per_trial as f64 * 1e9 / t.elapsed_ns as f64)
    }

    fn print(&self, title: &str, old: Option<&Self>) {
        let latency = |select: fn(&Trial) -> &Latency| {
            let ns = |q: fn(&Latency) -> u64| self.median(|t| q(select(t)) as f64);
            format!(
                "{:.0}/{:.0}/{:.0}",
                ns(|q| q.p50),
                ns(|q| q.p95),
                ns(|q| q.p99)
            )
        };
        println!(
            "{title:<12} {:>11.0}  {:>18}  {:>18}  {:>8.2}",
            self.speed(),
            latency(|t| &t.predict_ns),
            latency(|t| &t.update_ns),
            self.median(|t| t.rss_end_bytes as f64) / 1048576.
        );
        if let Some(old) = old {
            let change =
                |q: fn(&Trial) -> u64| self.median(|t| q(t) as f64) - old.median(|t| q(t) as f64);
            println!(
                "  vs baseline: {:.2}× rows/s · p99 predict {:+.0} ns · update {:+.0} ns",
                self.speed() / old.speed(),
                change(|t| t.predict_ns.p99),
                change(|t| t.update_ns.p99)
            );
        }
    }
}

impl Report {
    fn load(path: &Path) -> Result<Self> {
        let saved: Self = serde_json::from_slice(&read_bounded(path, 128 * 1024)?)?;
        saved.validate()?;
        Ok(saved)
    }

    fn validate(&self) -> Result<()> {
        let repeats = self.sensors.trials.len() as u32;
        ensure!(
            self.version == VERSION
                && (3..=31).contains(&repeats)
                && (1..=4320).contains(&self.polls_per_pass)
                && self.passes_per_trial == ROWS.div_ceil(self.polls_per_pass)
                && self.events_sha256.len() == 64
                && self.events_sha256.bytes().all(|b| b.is_ascii_hexdigit())
                && self.eta > 0.
                && self.eta <= 0.5,
            "invalid bench settings"
        );
        let mut accepted = 0;
        for feed in FEEDS {
            let q = self.quality.get(&feed).context("missing feed")?;
            ensure!(
                q.scored <= q.updates as usize
                    && q.updates <= q.accepted
                    && q.accepted as usize <= self.polls_per_pass
                    && if q.scored == 0 {
                        q.errors.is_empty()
                    } else {
                        ["online", "frozen", "persistence"].iter().all(|name| {
                            q.errors
                                .get(*name)
                                .is_some_and(|e| e.mae >= 0. && e.rmse >= 0.)
                        })
                    },
                "invalid score coverage for {feed:?}"
            );
            accepted += q.accepted as usize;
        }
        ensure!(
            (1..=self.polls_per_pass).contains(&accepted),
            "invalid accepted count"
        );
        self.sensors
            .validate(accepted * self.passes_per_trial, repeats)?;
        self.generated.validate(ROWS, repeats)?;
        Ok(())
    }

    fn compatible(&self, new: &Self, repeats: u32) -> Result<()> {
        ensure!(
            self.version == new.version
                && self.events_sha256 == new.events_sha256
                && self.polls_per_pass == new.polls_per_pass
                && self.passes_per_trial == new.passes_per_trial
                && self.drift.same_scenario(&new.drift),
            "incompatible workload or observations"
        );
        ensure!(
            self.system == new.system,
            "different host, compiler or build profile"
        );
        ensure!(
            self.sensors.trials.len() == repeats as usize,
            "different repetitions in baseline"
        );
        for (feed, q) in &new.quality {
            let old = self.quality.get(feed).context("baseline missing a feed")?;
            ensure!(
                (q.accepted, q.updates, q.scored) == (old.accepted, old.updates, old.scored)
                    && q.errors.keys().eq(old.errors.keys()),
                "different score coverage for {feed:?}"
            );
        }
        Ok(())
    }

    fn check_change(&self, old: &Self, require_equivalent: bool) -> Result<()> {
        let same = old.quality == self.quality && old.drift == self.drift;
        println!("Identical scores and drift windows: {same}");
        ensure!(same || !require_equivalent, "numerical results changed");
        Ok(())
    }

    fn print(&self, old: Option<&Self>) {
        println!(
            "{} polls/pass · {} passes/trial · {} trials · η={}",
            self.polls_per_pass,
            self.passes_per_trial,
            self.sensors.trials.len(),
            self.eta
        );
        if let Some(old) = old {
            println!(
                "Comparing with η={} · errors are candidate minus baseline",
                old.eta
            );
        }
        println!("Unique targets   n    MAE online    frozen      last   RMSE online");
        for (feed, q) in &self.quality {
            let label = format!("{feed:?}");
            if q.scored == 0 {
                println!(
                    "{label:<13}    —    no shared targets ({} updates)",
                    q.updates
                );
                continue;
            }
            let e = &q.errors["online"];
            println!(
                "{label:<13} {:>4}    {:>10.4} {:>9.4} {:>9.4}    {:>10.4} {}",
                q.scored,
                e.mae,
                q.errors["frozen"].mae,
                q.errors["persistence"].mae,
                e.rmse,
                feed.unit()
            );
            if let Some(old) = old {
                let b = &old.quality[feed].errors["online"];
                println!(
                    "  Δ MAE {:+.6} · Δ RMSE {:+.6}",
                    e.mae - b.mae,
                    e.rmse - b.rmse
                );
            }
        }
        let recovery = |r: &Self| {
            r.drift
                .recovered_after
                .map_or_else(|| "not reached".to_string(), |n| format!("{n} labels"))
        };
        println!(
            "Synthetic drift recovery: {}{}",
            recovery(self),
            old.map_or_else(String::new, |r| format!(" (baseline: {})", recovery(r)))
        );
        println!(
            "Medians           rows/s   predict ns (50/95/99)   update ns (50/95/99)  RSS MiB"
        );
        self.sensors.print("Sensor loop", old.map(|r| &r.sensors));
        self.generated
            .print("Seeded load", old.map(|r| &r.generated));
    }
}

pub(super) fn compare(baseline: &Path, candidate: &Path, require_equivalent: bool) -> Result<()> {
    let old = Report::load(baseline)?;
    let new = Report::load(candidate)?;
    old.compatible(&new, new.sensors.trials.len() as u32)?;
    new.print(Some(&old));
    new.check_change(&old, require_equivalent)
}

pub(super) fn run(settings: Settings) -> Result<()> {
    let Settings {
        capture,
        eta,
        repeats,
        output,
        compare,
        require_equivalent,
    } = settings;
    ensure!(eta > 0. && eta <= 0.5, "--eta must be in (0, 0.5]");
    ensure!(
        output.as_ref().is_none_or(|path| !path.exists()),
        "choose a new output file"
    );
    let (events_sha256, minutes, polls) = input(capture.as_deref())?;
    let quality = scores(minutes, &polls, eta)?;
    let accepted: usize = quality.values().map(|q| q.accepted as usize).sum();
    let passes = ROWS.div_ceil(polls.len());
    let mut report = Report {
        version: VERSION,
        system: crate::report::system()?,
        start_ms: now_ms()?,
        events_sha256,
        polls_per_pass: polls.len(),
        passes_per_trial: passes,
        eta,
        quality,
        drift: drift::with_rate(eta)?,
        sensors: Workload {
            rows_per_trial: passes * accepted,
            trials: vec![],
        },
        generated: Workload {
            rows_per_trial: ROWS,
            trials: vec![],
        },
    };
    let baseline = if let Some(path) = compare {
        let old = Report::load(&path)?;
        old.compatible(&report, repeats)?;
        Some(old)
    } else {
        None
    };
    // Alternate the two workloads so neither always follows the same CPU warm-up.
    for trial in 0..=repeats {
        let sensor = || sensors(&polls, passes, eta);
        let generated = || Trial::finish(soak::fixed_rows(eta, ROWS)?);
        let (a, b) = if trial.is_multiple_of(2) {
            (sensor()?, generated()?)
        } else {
            let b = generated()?;
            (sensor()?, b)
        };
        if trial > 0 {
            report.sensors.trials.push(a);
            report.generated.trials.push(b);
        }
    }
    report.print(baseline.as_ref());
    if let Some(path) = output {
        write_new(&path, &report)?;
    }
    if let Some(old) = baseline {
        report.check_change(&old, require_equivalent)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saved_iterations_use_the_same_records_and_numerical_results() -> Result<()> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/streams");
        let old = Report::load(&root.join("before.json"))?;
        let mut new = Report::load(&root.join("after.json"))?;
        assert_eq!(old.events_sha256, FIXTURE_SHA256);
        let n = new.sensors.trials.len() as u32;
        old.compatible(&new, n)?;
        new.check_change(&old, true)?;
        new.drift = drift::with_rate(0.1)?;
        assert!(new.check_change(&old, true).is_err());
        new.events_sha256 = "0".repeat(64);
        assert!(old.compatible(&new, n).is_err());
        Ok(())
    }

    #[test]
    fn fixture_keeps_the_reference_scores_and_identical_labels_when_tuning() -> Result<()> {
        let (_, minutes, polls) = input(None)?;
        let base = scores(minutes, &polls, RATE)?;
        let tuned = scores(minutes, &polls, 0.1)?;
        assert_eq!(base[&Feed::Weather].updates, 7);
        assert!(base[&Feed::Weather].errors.is_empty());
        // Independently replayed with scikit-learn 1.10.0, before any repeats.
        for (feed, n, expected) in [
            (Feed::Traffic, 23, 18.469445275917888),
            (Feed::Bikes, 41, 0.30866350122338054),
        ] {
            let (a, b) = (&base[&feed], &tuned[&feed]);
            assert_eq!((a.scored, b.scored), (n, n));
            assert!((a.errors["online"].mae - expected).abs() < 1e-9);
            assert!(a.errors["persistence"] == b.errors["persistence"]);
            assert!(a.errors["online"] != b.errors["online"]);
        }
        Ok(())
    }
}
