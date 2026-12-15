//! A five-minute flow measurement overlaps its neighbors. Test one additional
//! feature using only the source timestamps known when making the forecast.
use super::{Errors, Feed, Point, Poll, RATE, Snapshot, Track, errors};
use crate::streams::{Reading, write_new};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{collections::VecDeque, path::Path};

pub(in crate::streams) const FROM: u32 = 180;
const BLOCK: u32 = 30;
const LAG: i64 = 300;
const TOLERANCE: i64 = 90;

#[derive(Default)]
struct History(VecDeque<Reading>);

impl History {
    fn push(&mut self, current: Reading, reset: bool) -> Option<Reading> {
        if reset {
            self.0.clear();
        }
        let wanted = current.event_s - LAG;
        while self
            .0
            .front()
            .is_some_and(|r| r.event_s < wanted - TOLERANCE)
        {
            self.0.pop_front();
        }
        let past = self
            .0
            .iter()
            .filter(|r| r.event_s <= wanted + TOLERANCE)
            .min_by_key(|r| ((r.event_s - wanted).abs(), r.event_s))
            .copied();
        self.0.push_back(current);
        past
    }
}

#[derive(Serialize)]
struct Matched {
    source_s: i64,
    past: Option<Reading>,
    lookback: f64,
    #[serde(flatten)]
    original: Point,
}

#[derive(Serialize)]
struct Scores {
    online: Errors,
    lookback: Errors,
    frozen: Errors,
    persistence: Errors,
}

#[derive(Serialize)]
struct Block {
    from_minute: u32,
    until_minute: u32,
    targets: usize,
    missing_lookback: usize,
    scores: Option<Scores>,
}

impl Block {
    fn new(from_minute: u32, until_minute: u32, rows: &[Matched]) -> Self {
        Self {
            from_minute,
            until_minute,
            targets: rows.len(),
            missing_lookback: rows.iter().filter(|p| p.past.is_none()).count(),
            scores: (!rows.is_empty()).then(|| Scores {
                online: errors(rows, |r| r.original.online - r.original.observed),
                lookback: errors(rows, |r| r.lookback - r.original.observed),
                frozen: errors(rows, |r| r.original.frozen - r.original.observed),
                persistence: errors(rows, |r| r.original.persistence - r.original.observed),
            }),
        }
    }
}

#[derive(Serialize)]
pub(in crate::streams) struct Report {
    events_sha256: String,
    unit: &'static str,
    eta: f64,
    lag_s: i64,
    tolerance_s: i64,
    total: Block,
    blocks: Vec<Block>,
    forecasts: Vec<Matched>,
}

fn replay(polls: &[Poll], timeline: &[Point], from: u32) -> Result<Vec<Matched>> {
    let feed = Feed::Traffic;
    let mut original = timeline.iter().copied();
    let mut model = Track::<3>::default();
    let mut history = History::default();
    let mut previous = None;
    let mut matched = vec![];
    for poll in polls.iter().filter(|p| p.feed == feed) {
        let mut past = None;
        let step = model.observe_with_features(
            feed,
            poll.reading,
            poll.received_ms,
            || {
                Ok(poll
                    .forecast
                    .context("missing traffic issue time")?
                    .issued_ms)
            },
            |r, change, reset| {
                past = history.push(r, reset);
                let [level, delta] = feed.features(r.value, change);
                let extra = past.map_or(0., |p| ((r.value - p.value) / 120.).clamp(-1., 1.));
                [level, delta, extra]
            },
        )?;
        if step.forecast.is_none() {
            continue;
        }
        let r = poll.reading.unwrap();
        if let Some(score) = step.scored {
            // Traffic has one pending forecast. Use its features and issue
            // minute, never the lookback computed when the label arrived.
            let (source_s, past) = previous.context("missing traffic forecast")?;
            let p = original.next().context("extra lookback target")?;
            ensure!(
                p.issued_ms == score.issued_ms
                    && p.event_s == r.event_s
                    && p.received_ms == poll.received_ms
                    && p.observed == r.value
                    && p.persistence == score.predictions[2],
                "different traffic targets"
            );
            if p.issue_minute >= from {
                matched.push(Matched {
                    source_s,
                    past,
                    lookback: score.predictions[0],
                    original: p,
                });
            }
        }
        previous = Some((r.event_s, past));
    }
    ensure!(original.next().is_none(), "missing lookback targets");
    Ok(matched)
}

pub(super) fn scorecard(input: &Snapshot, card: &mut super::scorecard::Card) -> Result<()> {
    let feed = Feed::Traffic;
    let rows = replay(&input.polls, &input.summary(feed).timeline, FROM)?;
    let total = Block::new(FROM, input.minutes, &rows);
    let losses = total.scores.map(|s| (s.lookback.mae, s.online.mae));
    card.row(
        FROM,
        feed,
        "MAE",
        "Lookback vs original online",
        super::scorecard::Pair::means(total.targets, losses),
    )
}

pub(in crate::streams) fn evaluate(input: &Snapshot, from: u32) -> Result<Report> {
    let minutes = input.minutes;
    ensure!(
        from < minutes,
        "need traffic observations after minute {from}"
    );
    let forecasts = replay(&input.polls, &input.summary(Feed::Traffic).timeline, from)?;
    ensure!(
        !forecasts.is_empty(),
        "no shared traffic targets from minute {from}"
    );
    let mut remaining = forecasts.as_slice();
    let mut blocks = vec![];
    for start in (from..minutes).step_by(BLOCK as usize) {
        let until = (start + BLOCK).min(minutes);
        let count = remaining.partition_point(|r| r.original.issue_minute < until);
        blocks.push(Block::new(start, until, &remaining[..count]));
        remaining = &remaining[count..];
    }
    Ok(Report {
        events_sha256: input.hash.clone(),
        unit: Feed::Traffic.unit(),
        eta: RATE,
        lag_s: LAG,
        tolerance_s: TOLERANCE,
        total: Block::new(from, minutes, &forecasts),
        blocks,
        forecasts,
    })
}

pub(in crate::streams) fn run(directory: &Path, from: u32, output: Option<&Path>) -> Result<()> {
    let report = evaluate(&Snapshot::open(directory)?, from)?;
    println!(
        "Espoo · {} · η={RATE} · original features vs one extra change over {LAG} ± {TOLERANCE} s",
        report.unit
    );
    println!("Issue minutes    n  no lag    online   lookback    frozen      last   Δ MAE");
    for b in &report.blocks {
        print!(
            "{:>4}–{:<4}    {:>4}  {:>6}",
            b.from_minute,
            b.until_minute - 1,
            b.targets,
            b.missing_lookback
        );
        if let Some(s) = &b.scores {
            println!(
                "  {:>8.3}  {:>9.3}  {:>8.3}  {:>8.3}  {:+.3}",
                s.online.mae,
                s.lookback.mae,
                s.frozen.mae,
                s.persistence.mae,
                s.lookback.mae - s.online.mae
            );
        } else {
            println!("  —");
        }
    }
    let s = report.total.scores.as_ref().unwrap();
    println!(
        "{} shared targets · {} without a lookback · negative Δ favors the extra feature",
        report.total.targets, report.total.missing_lookback
    );
    println!("                 MAE      RMSE");
    for (name, v) in [
        ("Original", &s.online),
        ("Lookback", &s.lookback),
        ("Frozen", &s.frozen),
        ("Last reading", &s.persistence),
    ] {
        println!("{name:<12} {:>8.3}  {:>8.3}", v.mae, v.rmse);
    }
    if let Some(path) = output {
        write_new(path, &report)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lag_uses_source_time_with_inclusive_edges_earlier_ties_and_gap_reset() {
        let reading = |event_s| Reading { event_s, value: 1. };
        let mut history = History::default();
        let mut push = |t, reset| history.push(reading(t), reset).map(|p| p.event_s);
        assert_eq!(push(0, false), None);
        assert_eq!(push(60, false), None);
        assert_eq!(push(209, false), None);
        assert_eq!(push(210, false), Some(0));
        assert_eq!(push(330, false), Some(0));
        assert_eq!(push(450, false), Some(209));
        assert_eq!(push(640, true), None);
        assert_eq!(push(790, false), None);
        assert_eq!(push(940, false), Some(640));
        assert_eq!(push(1030, false), Some(790));
        let mut isolated = History::default();
        isolated.push(reading(0), false);
        assert_eq!(isolated.push(reading(390), false).unwrap().event_s, 0);
        assert!(isolated.push(reading(391), false).is_none());
    }

    #[test]
    fn hold_back_by_issue_minute_and_keep_the_forecast_when_the_answer_changes() -> Result<()> {
        let (_, minutes, mut polls) = crate::streams::bench::input(None)?;
        let baseline = super::super::evaluate_feed(Feed::Traffic, minutes, &polls, RATE)?;
        let rows = replay(&polls, &baseline.timeline, 0)?;
        let first = &rows[4];
        let from = first.original.issue_minute + 1;
        let later = replay(&polls, &baseline.timeline, from)?;
        assert_eq!(later.len(), rows.len() - 5);
        assert!(later[0].original.issue_minute >= from);
        // Perturb the final label and regenerate only that poll's recorded
        // forecast. Both predictions being evaluated must already be fixed.
        let last = rows.last().unwrap();
        let mut original = Track::default();
        for p in polls.iter_mut().filter(|p| p.feed == Feed::Traffic) {
            if p.received_ms == last.original.received_ms {
                p.reading.as_mut().unwrap().value += 120.;
            }
            let issued = p.forecast.map_or(p.received_ms, |f| f.issued_ms);
            p.forecast = original
                .observe(p.feed, p.reading, p.received_ms, || Ok(issued))?
                .forecast;
        }
        let updated = super::super::evaluate_feed(Feed::Traffic, minutes, &polls, RATE)?;
        let changed = replay(&polls, &updated.timeline, from)?;
        let after = changed.last().unwrap();
        assert_eq!(after.original.observed, last.original.observed + 120.);
        assert_eq!(after.lookback, last.lookback);
        assert_eq!(after.original.online, last.original.online);
        Ok(())
    }
}
