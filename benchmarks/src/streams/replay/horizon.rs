//! Predict a future measurement explicitly, rather than filtering forecasts
//! for the next reading after observing how much warning they provided.
use super::{Errors, Feed, Observation, RATE, Snapshot, WARMUP, accepted, errors};
use crate::streams::{Reading, write_new};
use anyhow::{Result, ensure};
use serde::Serialize;
use sklearn_bench::online::Learner;
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    path::Path,
};

pub(in crate::streams) const FROM: u32 = 240;
const MIN_MS: i64 = 300_000;
const MAX_MS: i64 = 390_000;

#[derive(Serialize, Clone, Copy, Debug, PartialEq)]
#[serde(tag = "status", rename_all = "snake_case")]
enum Outcome {
    Pending,
    Gap,
    Expired,
    Answered {
        event_s: i64,
        received_ms: i64,
        lead_ms: i64,
        observed: f64,
    },
}

#[derive(Serialize)]
struct Issue {
    issue_minute: u32,
    source_s: i64,
    issued_ms: i64,
    online: f64,
    frozen: Option<f64>,
    persistence: f64,
    #[serde(flatten)]
    outcome: Outcome,
}

#[derive(Default, Serialize)]
struct Counts {
    issued: usize,
    pending: usize,
    gap: usize,
    expired: usize,
    warmup: usize,
    comparable: usize,
}

impl Counts {
    fn of(rows: &[Issue]) -> Self {
        let mut counts = Self::default();
        for row in rows {
            counts.issued += 1;
            match row.outcome {
                Outcome::Pending => counts.pending += 1,
                Outcome::Gap => counts.gap += 1,
                Outcome::Expired => counts.expired += 1,
                Outcome::Answered { .. } if row.frozen.is_none() => counts.warmup += 1,
                Outcome::Answered { .. } => counts.comparable += 1,
            }
        }
        counts
    }
}

#[derive(Serialize)]
struct Scores {
    online: Errors,
    frozen: Errors,
    persistence: Errors,
}

#[derive(Serialize)]
struct Comparison {
    unit: &'static str,
    all: Counts,
    later: Counts,
    distinct_answers: usize,
    scores: Option<Scores>,
    forecasts: Vec<Issue>,
}

#[derive(Serialize)]
pub(in crate::streams) struct Report {
    events_sha256: String,
    minutes: u32,
    from_minute: u32,
    minimum_ms: i64,
    maximum_ms: i64,
    eta: f64,
    warmup_updates: usize,
    feeds: BTreeMap<Feed, Comparison>,
}

fn replay(feed: Feed, input: impl Iterator<Item = Observation>, from: u32) -> Result<Comparison> {
    let mut learner = Learner::with_rate(RATE);
    let mut previous: Option<Reading> = None;
    let mut pending: VecDeque<(usize, [f64; 2])> = VecDeque::new();
    let mut issues: Vec<Issue> = vec![];
    let mut answers = BTreeSet::new();
    let mut residuals = vec![];
    for poll in input {
        let r = poll.reading;
        let change = match previous {
            Some(last) if feed.contiguous(r.event_s - last.event_s) => r.value - last.value,
            _ => {
                for (i, _) in pending.drain(..) {
                    issues[i].outcome = Outcome::Gap;
                }
                0.
            }
        };
        previous = Some(r);
        // Issuance times are ordered. If the oldest forecast is too recent
        // for this measurement, so are all the others. A single arrival can
        // answer several earlier questions, each with its own stored inputs.
        while let Some(&(i, _)) = pending.front() {
            let issue = &mut issues[i];
            let lead_ms = r.event_s * 1000 - issue.issued_ms;
            if lead_ms < MIN_MS {
                break;
            }
            let (_, x) = pending.pop_front().unwrap();
            if lead_ms > MAX_MS {
                issue.outcome = Outcome::Expired;
                continue;
            }
            issue.outcome = Outcome::Answered {
                event_s: r.event_s,
                received_ms: poll.received_ms,
                lead_ms,
                observed: r.value,
            };
            if issue.issue_minute >= from
                && let Some(frozen) = issue.frozen
            {
                answers.insert(r.event_s);
                residuals.push([issue.online, frozen, issue.persistence].map(|p| p - r.value));
            }
            learner.learn(&x, r.value - issue.persistence, WARMUP)?;
        }
        let x = feed.features(r.value, change);
        let issue = Issue {
            issue_minute: poll.minute,
            source_s: r.event_s,
            issued_ms: poll.issued_ms,
            online: r.value + learner.predict(&x)?,
            frozen: learner.frozen(&x)?.map(|p| r.value + p),
            persistence: r.value,
            outcome: Outcome::Pending,
        };
        pending.push_back((issues.len(), x));
        issues.push(issue);
    }
    let all = Counts::of(&issues);
    let forecasts = issues.split_off(issues.partition_point(|p| p.issue_minute < from));
    let later = Counts::of(&forecasts);
    ensure!(
        learner.updates() == all.warmup + all.comparable && residuals.len() == later.comparable,
        "inconsistent delayed-label accounting"
    );
    Ok(Comparison {
        unit: feed.unit(),
        all,
        later,
        distinct_answers: answers.len(),
        scores: (!residuals.is_empty()).then(|| Scores {
            online: errors(&residuals, |r| r[0]),
            frozen: errors(&residuals, |r| r[1]),
            persistence: errors(&residuals, |r| r[2]),
        }),
        forecasts,
    })
}

pub(in crate::streams) fn evaluate(input: &Snapshot, from: u32) -> Result<Report> {
    let minutes = input.minutes;
    ensure!(minutes > from, "need observations after minute {from}");
    let mut feeds = BTreeMap::new();
    for feed in [Feed::Traffic, Feed::Bikes] {
        feeds.insert(feed, replay(feed, accepted(feed, &input.polls), from)?);
    }
    Ok(Report {
        events_sha256: input.hash.clone(),
        minutes,
        from_minute: from,
        minimum_ms: MIN_MS,
        maximum_ms: MAX_MS,
        eta: RATE,
        warmup_updates: WARMUP,
        feeds,
    })
}

impl Report {
    pub(super) fn scorecard(&self, card: &mut super::scorecard::Card) -> Result<()> {
        for (&feed, q) in &self.feeds {
            let losses = q.scores.as_ref().map(|s| (s.online.mae, s.persistence.mae));
            card.row(
                self.from_minute,
                feed,
                "MAE",
                "5 min warning: online vs last",
                super::scorecard::Pair::means(q.later.comparable, losses),
            )?;
        }
        Ok(())
    }
}

pub(in crate::streams) fn run(directory: &Path, from: u32, output: Option<&Path>) -> Result<()> {
    let result = evaluate(&Snapshot::open(directory)?, from)?;
    println!("First measurement 300–390 s after issue · η={RATE} · issues from minute {from}");
    for (feed, q) in &result.feeds {
        let c = &q.later;
        println!(
            "\n{feed:?} · {} · {} forecasts, {} scored on {} distinct answers",
            q.unit, c.issued, c.comparable, q.distinct_answers
        );
        println!(
            "{} warm-up · {} gap · {} expired · {} pending",
            c.warmup, c.gap, c.expired, c.pending
        );
        if let Some(scores) = &q.scores {
            println!("                 MAE      RMSE");
            for (name, e) in [
                ("Online", &scores.online),
                ("Frozen", &scores.frozen),
                ("Last", &scores.persistence),
            ] {
                println!("{name:<11}{:>9.4} {:>9.4}", e.mae, e.rmse);
            }
        } else {
            println!("No comparable forecasts yet.");
        }
    }
    if let Some(path) = output {
        write_new(path, &result)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(minute: u32, source_s: i64, issue_ms: i64) -> Observation {
        Observation {
            minute,
            reading: Reading {
                event_s: source_s,
                value: f64::from(minute),
            },
            received_ms: issue_ms,
            issued_ms: issue_ms,
        }
    }

    #[test]
    fn lead_is_inclusive_and_uses_measurement_even_when_receipt_is_late() -> Result<()> {
        let rows = [
            event(0, 0, 9_999),
            event(1, 10, 10_000),
            event(2, 99, 100_000),
            event(3, 100, 100_001),
            event(4, 250, 402_000),
            event(5, 400, 470_000),
            event(6, 581, 581_000),
        ];
        let q = replay(Feed::Traffic, rows.into_iter(), 0)?;
        let at = |i: usize| q.forecasts[i].outcome;
        assert_eq!(at(0), Outcome::Expired);
        for (i, lead_ms) in [(1, 390_000), (2, 300_000)] {
            assert_eq!(
                at(i),
                Outcome::Answered {
                    event_s: 400,
                    observed: 5.,
                    received_ms: 470_000,
                    lead_ms,
                }
            );
        }
        assert_eq!(at(3), Outcome::Gap);
        assert_eq!((q.all.warmup, q.all.gap, q.all.pending), (2, 3, 1));
        assert!(q.scores.is_none());
        Ok(())
    }

    #[test]
    fn shared_answer_scores_each_issue_and_missing_rows_do_not_replace_it() -> Result<()> {
        // No reading at minute 25. Both issues 20 and 21 reach the required
        // lead at 26; issue 22 must wait for 27 (outside the capture).
        let rows = (0..=26)
            .filter(|&i| i != 25)
            .map(|i| event(i, i64::from(i) * 60, i64::from(i) * 60_000));
        let q = replay(Feed::Bikes, rows, 20)?;
        assert_eq!((q.later.comparable, q.distinct_answers), (2, 1));
        assert_eq!((q.later.issued, q.later.pending), (6, 4));
        let e = &q.scores.unwrap().persistence;
        assert_eq!(e.mae, 5.5);
        assert_eq!(e.rmse, 30.5_f64.sqrt());
        Ok(())
    }

    #[test]
    fn crossing_labels_train_but_only_new_issues_score() -> Result<()> {
        let rows = || (0..30).map(|i| event(i, i64::from(i) * 60, i64::from(i) * 60_000));
        let full = replay(Feed::Bikes, rows(), 0)?;
        let later = replay(Feed::Bikes, rows(), 20)?;
        // Twelve answers arrive by minute 16; four more issues were in
        // flight without a frozen prediction when the snapshot was taken.
        assert_eq!(full.all.warmup, 16);
        assert_eq!((later.later.comparable, later.later.pending), (5, 5));
        assert_eq!(later.distinct_answers, 5);
        assert_eq!(later.scores.unwrap().persistence.mae, 5.);
        assert_eq!(later.forecasts[0].online, full.forecasts[20].online);
        assert_eq!(later.forecasts[0].frozen, full.forecasts[20].frozen);
        let truncated = replay(Feed::Bikes, rows().take(25), 20)?;
        assert_eq!(truncated.forecasts[0].outcome, Outcome::Pending);
        assert_eq!(truncated.forecasts[0].online, later.forecasts[0].online);
        assert!(truncated.scores.is_none());
        Ok(())
    }
}
