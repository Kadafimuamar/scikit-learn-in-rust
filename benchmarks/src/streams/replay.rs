//! Verify the capture before fitting. Re-run the original causal path using
//! recorded issue times; never replace observed latencies with replay timings.
use super::{
    FEEDS, Feed, Forecast, MAX_MINUTES, Manifest, Poll, Reading, Track,
    forecast::{Status, WARMUP},
    read_bounded,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::online::RATE;
use std::{
    collections::{BTreeMap, VecDeque},
    path::Path,
};

pub(super) mod changes;
pub(super) mod holdout;
pub(super) mod horizon;
pub(super) mod intervals;
pub(super) mod scorecard;
pub(super) mod sensitivity;
pub(super) mod traffic;

pub(super) fn events(dir: &Path) -> Result<Vec<u8>> {
    read_bounded(&dir.join("events.jsonl"), 4 * 1024 * 1024)
}

pub(super) fn digest(input: &[u8]) -> String {
    Sha256::digest(input)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[derive(Serialize, Debug, PartialEq)]
pub(super) struct Quantiles {
    samples: usize,
    p50: u64,
    p95: u64,
    p99: u64,
    max: u64,
}

pub(super) fn quantiles(mut values: Vec<u64>) -> Option<Quantiles> {
    let samples = values.len();
    if samples == 0 {
        return None;
    }
    values.sort_unstable();
    let rank = |pct: usize| values[(samples * pct).div_ceil(100) - 1];
    Some(Quantiles {
        samples,
        p50: rank(50),
        p95: rank(95),
        p99: rank(99),
        max: rank(100),
    })
}

#[derive(Serialize)]
pub(super) struct Summary {
    feed: Feed,
    source: &'static str,
    unit: &'static str,
    scheduled: u32,
    skipped: u32,
    outcomes: BTreeMap<Status, u32>,
    pub accepted: u32,
    reset_gaps: u32,
    late_targets: u32,
    horizon_readings: usize,
    warmup_updates: usize,
    pub updates: u32,
    pub scored: usize,
    pub errors: BTreeMap<String, Errors>,
    lead_ms: Option<Quantiles>,
    source_age_ms: Option<Quantiles>,
    fetch_us: Option<Quantiles>,
    predict_ns: Option<Quantiles>,
    update_ns: Option<Quantiles>,
    process_peak_bytes_at_polls: u64,
    // Keep the small summary useful without loading every chart point.
    #[serde(skip)]
    pub timeline: Vec<Point>,
}

#[derive(Clone, Copy, Serialize)]
pub(super) struct Point {
    issue_minute: u32,
    event_s: i64,
    issued_ms: i64,
    received_ms: i64,
    observed: f64,
    online: f64,
    frozen: f64,
    persistence: f64,
}

pub(super) fn timeline(reports: &[Summary]) -> BTreeMap<Feed, &[Point]> {
    reports
        .iter()
        .map(|r| (r.feed, r.timeline.as_slice()))
        .collect()
}

#[derive(Serialize, Deserialize, PartialEq)]
pub(super) struct Errors {
    pub mae: f64,
    pub rmse: f64,
}

fn errors<T>(rows: &[T], residual: impl Fn(&T) -> f64) -> Errors {
    let (mut absolute, mut squares) = (0., 0.);
    for row in rows {
        let e = residual(row);
        absolute += e.abs();
        squares += e * e;
    }
    Errors {
        mae: absolute / rows.len() as f64,
        rmse: (squares / rows.len() as f64).sqrt(),
    }
}

fn matches(actual: Option<Forecast>, saved: Option<Forecast>, check_values: bool) -> bool {
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-9;
    match (actual, saved) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            a.predict_ns.is_some() == b.predict_ns.is_some()
                && a.update_ns.is_some() == b.update_ns.is_some()
                && (!check_values || close(a.online, b.online))
                && match (a.frozen, b.frozen) {
                    (Some(x), Some(y)) => !check_values || close(x, y),
                    (None, None) => true,
                    _ => false,
                }
        }
        _ => false,
    }
}

pub(super) fn evaluate_feed(
    feed: Feed,
    minutes: u32,
    polls: &[Poll],
    rate: f64,
) -> Result<Summary> {
    let mut track = Track::with_rate(rate);
    let mut outcomes = BTreeMap::new();
    let (mut gaps, mut late) = (0, 0);
    let (mut lead, mut age, mut fetch) = (vec![], vec![], vec![]);
    let (mut predict, mut update) = (vec![], vec![]);
    let mut timeline = vec![];
    let mut pending = VecDeque::with_capacity(feed.horizon());
    let (mut absolute, mut squares) = ([0.; 3], [0.; 3]);
    let mut peak = 0;
    for poll in polls.iter().filter(|p| p.feed == feed) {
        let step = track.observe(feed, poll.reading, poll.received_ms, || {
            Ok(poll.forecast.context("missing forecast")?.issued_ms)
        })?;
        ensure!(
            matches(step.forecast, poll.forecast, rate == RATE),
            "forecast mismatch for {feed:?} at minute {}",
            poll.minute
        );
        *outcomes.entry(step.status).or_default() += 1;
        peak = peak.max(poll.rss_bytes);
        fetch.push(poll.fetch_us);
        gaps += u32::from(step.reset);
        late += u32::from(step.late);
        if let Some(pred) = poll.forecast {
            age.push((poll.received_ms - poll.reading.unwrap().event_s * 1000) as u64);
            predict.extend(pred.predict_ns);
            update.extend(pred.update_ns);
        }
        // Mirror the live queue, including discarded questions and warm-up
        // labels. Keep only the clocks for the one or three pending issues.
        if step.reset {
            pending.clear();
        }
        if let Some(score) = step.scored {
            let &(minute, issued) = pending.front().context("missing issue minute")?;
            ensure!(
                pending.len() == feed.horizon() && issued == score.issued_ms,
                "wrong issue clock for {feed:?}"
            );
            let reading = poll.reading.unwrap();
            let [online, frozen, persistence] = score.predictions;
            timeline.push(Point {
                issue_minute: minute,
                event_s: reading.event_s,
                issued_ms: score.issued_ms,
                received_ms: poll.received_ms,
                observed: reading.value,
                online,
                frozen,
                persistence,
            });
            lead.push(score.lead_ms);
            for (i, e) in score.errors.into_iter().enumerate() {
                absolute[i] += e.abs();
                squares[i] += e * e;
            }
        }
        if let Some(pred) = step.forecast {
            if pending.len() == feed.horizon() {
                pending.pop_front();
            }
            pending.push_back((poll.minute, pred.issued_ms));
        }
    }
    let scored = lead.len();
    let mut errors = BTreeMap::new();
    if scored > 0 {
        for (i, name) in ["online", "frozen", "persistence"].into_iter().enumerate() {
            errors.insert(
                name.to_owned(),
                Errors {
                    mae: absolute[i] / scored as f64,
                    rmse: (squares[i] / scored as f64).sqrt(),
                },
            );
        }
    }
    let scheduled = (0..minutes).filter(|&m| feed.due(m)).count() as u32;
    Ok(Summary {
        feed,
        source: feed.url(),
        unit: feed.unit(),
        scheduled,
        skipped: scheduled - fetch.len() as u32,
        outcomes,
        accepted: age.len() as u32,
        reset_gaps: gaps,
        late_targets: late,
        horizon_readings: feed.horizon(),
        warmup_updates: WARMUP,
        updates: update.len() as u32,
        scored,
        errors,
        lead_ms: quantiles(lead),
        source_age_ms: quantiles(age),
        fetch_us: quantiles(fetch),
        predict_ns: quantiles(predict),
        update_ns: quantiles(update),
        process_peak_bytes_at_polls: peak,
        timeline,
    })
}

#[derive(Clone, Copy)]
struct Observation {
    minute: u32,
    reading: Reading,
    received_ms: i64,
    issued_ms: i64,
}

// Call after evaluate_feed checks acceptance and the original predictions.
// Replay experiments inherit the observed clocks, never the fitted values.
fn accepted(feed: Feed, polls: &[Poll]) -> impl Iterator<Item = Observation> {
    polls
        .iter()
        .filter(move |p| p.feed == feed)
        .filter_map(|p| {
            Some(Observation {
                issued_ms: p.forecast?.issued_ms,
                received_ms: p.received_ms,
                minute: p.minute,
                reading: p.reading.ok()?,
            })
        })
}

/// A bounded snapshot. No study can see changes to a file between reading
/// the metadata, selecting observations and scoring the original forecasts.
pub(super) struct Snapshot {
    pub events: Vec<u8>,
    pub manifest: Option<Vec<u8>>,
    pub resumed: Option<super::Restart>,
    pub hash: String,
    pub minutes: u32,
    pub polls: Vec<Poll>,
    pub reports: Vec<Summary>,
}

impl Snapshot {
    pub fn open(dir: &Path) -> Result<Self> {
        let events = events(dir)?;
        let path = dir.join("manifest.json");
        let manifest = path
            .try_exists()?
            .then(|| read_bounded(&path, 8192))
            .transpose()?;
        let (hash, minutes, polls, resumed) = match manifest.as_deref() {
            Some(bytes) => {
                let (meta, polls) = load(bytes, &events)?;
                (meta.sha256, meta.minutes, polls, meta.resumed)
            }
            None => {
                let (hash, minutes, polls) = load_preview(dir, &events)?;
                (hash, minutes, polls, None)
            }
        };
        // Check the original acceptance decisions, target clocks and predictions
        // before any alternative model can borrow the accepted observations.
        let reports = summarize(minutes, &polls)?;
        Ok(Self {
            events,
            manifest,
            resumed,
            hash,
            minutes,
            polls,
            reports,
        })
    }

    pub fn complete(dir: &Path) -> Result<Self> {
        let input = Self::open(dir)?;
        ensure!(
            input.manifest.is_some(),
            "a completed capture manifest is required"
        );
        Ok(input)
    }

    fn summary(&self, feed: Feed) -> &Summary {
        self.reports
            .iter()
            .find(|r| r.feed == feed)
            .expect("summarize covers every feed")
    }
}

pub(super) fn evaluate(dir: &Path) -> Result<Vec<Summary>> {
    Ok(Snapshot::complete(dir)?.reports)
}

fn load(metadata: &[u8], bytes: &[u8]) -> Result<(Manifest, Vec<Poll>)> {
    let meta: Manifest = serde_json::from_slice(metadata)?;
    ensure!(
        meta.version == 1
            && (1..=MAX_MINUTES).contains(&meta.minutes)
            && !meta.system.trim().is_empty()
            && (1_500_000_000_000..4_102_444_800_000).contains(&meta.start_ms)
            && meta.end_ms >= meta.start_ms
            && meta.end_ms - meta.start_ms >= i64::from(meta.minutes - 1) * 59_900
            && meta.polls > 0
            && meta.polls <= meta.minutes as usize * FEEDS.len(),
        "invalid stream manifest"
    );
    ensure!(digest(bytes) == meta.sha256, "event log SHA-256 mismatch");
    let polls = parse(bytes, meta.start_ms, meta.end_ms, meta.minutes, meta.polls)?;
    ensure!(polls.len() == meta.polls, "incomplete capture");
    super::recovery::check(&meta, &polls, bytes)?;
    Ok((meta, polls))
}

fn load_preview(dir: &Path, bytes: &[u8]) -> Result<(String, u32, Vec<Poll>)> {
    #[derive(Deserialize)]
    struct Preview {
        partial: bool,
        events_sha256: String,
        polls: usize,
    }
    let meta: Preview = serde_json::from_slice(&read_bounded(&dir.join("preview.json"), 8192)?)?;
    ensure!(
        meta.partial && meta.events_sha256 == digest(bytes),
        "invalid preview or SHA-256 mismatch"
    );
    let polls = parse(
        bytes,
        1,
        i64::MAX,
        MAX_MINUTES,
        MAX_MINUTES as usize * FEEDS.len(),
    )?;
    let last = polls.last().context("empty preview")?;
    ensure!(
        polls.len() == meta.polls && last.feed == Feed::Bikes,
        "incomplete preview"
    );
    Ok((meta.events_sha256, last.minute + 1, polls))
}

pub(super) fn parse(
    bytes: &[u8],
    start: i64,
    end: i64,
    minutes: u32,
    limit: usize,
) -> Result<Vec<Poll>> {
    let mut polls = Vec::new();
    let mut last = None;
    let mut time = start;
    for line in std::str::from_utf8(bytes)?.lines() {
        ensure!(
            polls.len() < limit && line.len() <= 1024,
            "oversized capture"
        );
        let poll: Poll = serde_json::from_str(line)?;
        let key = (poll.minute, poll.feed);
        ensure!(
            last.is_none_or(|k| k < key)
                && poll.minute < minutes
                && poll.feed.due(poll.minute)
                && poll.received_ms >= time
                && poll.received_ms <= end
                && poll
                    .forecast
                    .is_none_or(|f| f.issued_ms >= poll.received_ms)
                && poll.rss_bytes > 0,
            "invalid poll order or metadata"
        );
        last = Some(key);
        time = poll.forecast.map_or(poll.received_ms, |f| f.issued_ms);
        polls.push(poll);
    }
    ensure!(time <= end, "forecast outside collection interval");
    Ok(polls)
}

pub(super) fn summarize(minutes: u32, polls: &[Poll]) -> Result<Vec<Summary>> {
    FEEDS
        .into_iter()
        .map(|f| evaluate_feed(f, minutes, polls, RATE))
        .collect()
}

pub(super) fn preview(bytes: &mut Vec<u8>) -> Result<Vec<Summary>> {
    let mut polls = parse(
        bytes,
        1,
        super::now_ms()?,
        MAX_MINUTES,
        MAX_MINUTES as usize * FEEDS.len(),
    )?;
    // Bikes is the last poll in each minute, including failed requests.
    while polls.last().is_some_and(|p| p.feed != Feed::Bikes) {
        polls.pop();
        bytes.pop();
        super::verify::complete_lines(bytes);
    }
    let minutes = polls
        .last()
        .context("no complete capture minute yet")?
        .minute
        + 1;
    summarize(minutes, &polls)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::streams::Failure;
    use std::fs;

    const START: i64 = 1_800_000_000_000;

    fn save(path: &Path, polls: &[Poll]) -> Result<()> {
        let mut log = vec![];
        for poll in polls {
            serde_json::to_writer(&mut log, poll)?;
            log.push(b'\n');
        }
        let meta = Manifest {
            version: 1,
            system: "test".into(),
            start_ms: START,
            end_ms: START + 20 * 60000,
            minutes: 20,
            polls: polls.len(),
            sha256: digest(&log),
            resumed: None,
        };
        fs::write(path.join("events.jsonl"), log)?;
        fs::write(path.join("manifest.json"), serde_json::to_vec(&meta)?)?;
        Ok(())
    }

    pub(super) fn fixture() -> Result<Vec<Poll>> {
        let mut track = Track::default();
        let mut polls = vec![];
        for minute in 0..19 {
            let feed = Feed::Bikes;
            let at = START + i64::from(minute) * 60000;
            let received_ms = at + 2000;
            let reading = match minute {
                15 => Err(Failure::Network),
                16 => Err(Failure::Invalid),
                _ => Ok(Reading {
                    event_s: at / 1000,
                    value: if minute == 13 { 987. } else { 1000. },
                }),
            };
            let mut forecast = track
                .observe(feed, reading, received_ms, || Ok(at + 2500))?
                .forecast;
            if let Some(f) = &mut forecast {
                f.update_ns = f.update_ns.map(|_| 456);
                f.predict_ns = f.predict_ns.map(|_| 123);
            }
            polls.push(Poll {
                minute,
                feed,
                reading,
                received_ms,
                forecast,
                fetch_us: 900,
                rss_bytes: 8192,
            });
        }
        Ok(polls)
    }

    #[test]
    fn replay_preserves_the_original_clocks_and_shared_labels() -> Result<()> {
        let dir = tempfile::tempdir()?;
        save(dir.path(), &fixture()?)?;
        let result = evaluate(dir.path())?;
        let bikes = &result[2];
        assert_eq!(
            (bikes.skipped, bikes.accepted, bikes.updates, bikes.scored),
            (1, 17, 16, 4)
        );
        assert_eq!(bikes.outcomes[&Status::Invalid], 1);
        assert_eq!(bikes.outcomes[&Status::Network], 1);
        assert_eq!(bikes.predict_ns.as_ref().unwrap().p99, 123);
        assert_eq!(bikes.update_ns.as_ref().unwrap().p50, 456);
        assert_eq!(bikes.lead_ms.as_ref().unwrap().p50, 57500);
        assert_eq!(bikes.errors["persistence"].mae, 6.5);
        assert_eq!(
            bikes
                .timeline
                .iter()
                .map(|p| p.issue_minute)
                .collect::<Vec<_>>(),
            [12, 13, 14, 17]
        );
        let first = &bikes.timeline[0];
        assert_eq!(
            (first.observed, first.frozen, first.online),
            (987., 1000., 1000.)
        );
        assert!(result[0].errors.is_empty() && result[0].lead_ms.is_none());
        Ok(())
    }

    #[test]
    fn reject_changed_bytes_and_inconsistent_rehashed_trajectories() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path();
        let mut polls = fixture()?;
        save(path, &polls)?;
        fs::write(path.join("events.jsonl"), b"")?;
        assert!(
            evaluate(path)
                .err()
                .unwrap()
                .to_string()
                .contains("SHA-256")
        );
        let original = polls[13].forecast;
        polls[13].forecast.as_mut().unwrap().online += 1.;
        save(path, &polls)?;
        assert!(
            evaluate(path)
                .err()
                .unwrap()
                .to_string()
                .contains("forecast mismatch")
        );
        polls[13].forecast = original;
        polls.swap(12, 13);
        save(path, &polls)?;
        assert!(
            evaluate(path)
                .err()
                .unwrap()
                .to_string()
                .contains("poll order")
        );
        Ok(())
    }
}
