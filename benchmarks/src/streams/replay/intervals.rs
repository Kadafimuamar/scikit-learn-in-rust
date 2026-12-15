//! A band is chosen when the question is asked. A previously issued
//! forecast still waiting for its label cannot help us choose the radius.
use super::{Feed, Point, RATE, Snapshot};
use crate::streams::write_new;
use anyhow::{Result, ensure};
use serde::Serialize;
use std::{collections::BTreeMap, path::Path};

pub(in crate::streams) mod endpoints;

pub(in crate::streams) const FROM: u32 = 300;
const HISTORY: usize = 19;
const RANK: usize = 18;

#[derive(Serialize)]
pub(in crate::streams) struct Report {
    events_sha256: String,
    minutes: u32,
    from_minute: u32,
    eta: f64,
    history: usize,
    rank: usize,
    nominal_percent: u32,
    feeds: BTreeMap<Feed, Comparison>,
}

#[derive(Serialize)]
struct Comparison {
    unit: &'static str,
    shared: usize,
    insufficient_history: usize,
    online: Option<Change>,
    persistence: Option<Change>,
    forecasts: Vec<Forecast>,
}

#[derive(Serialize)]
struct Forecast {
    issue_minute: u32,
    issued_ms: i64,
    received_ms: i64,
    available: usize,
    last_answer_ms: i64,
    observed: f64,
    online: Estimate,
    persistence: Estimate,
}

#[derive(Clone, Copy, Serialize)]
struct Estimate {
    center: f64,
    error: f64,
    fixed: f64,
    rolling: f64,
}

#[derive(Serialize)]
struct Change {
    fixed: Metrics,
    rolling: Metrics,
    mean_score_delta: f64,
}

#[derive(Serialize)]
struct Metrics {
    covered: usize,
    mean_width: f64,
    mean_score: f64,
}

fn error(center: f64, y: f64) -> f64 {
    // Ties, including exactly zero error, are meaningful on discrete feeds.
    ((center - y).abs() * 1e6).round() / 1e6
}

fn radius(rows: &[Point], center: fn(&Point) -> f64) -> f64 {
    let mut errors: [f64; HISTORY] =
        std::array::from_fn(|i| error(center(&rows[i]), rows[i].observed));
    *errors.select_nth_unstable_by(RANK - 1, f64::total_cmp).1
}

fn score(error: f64, radius: f64) -> f64 {
    2. * radius + 20. * (error - radius).max(0.)
}

fn compare(rows: &[Forecast], method: fn(&Forecast) -> Estimate) -> Option<Change> {
    if rows.is_empty() {
        return None;
    }
    let n = rows.len() as f64;
    let metrics = |radius: fn(Estimate) -> f64| {
        let (mut covered, mut width, mut total) = (0, 0., 0.);
        for p in rows.iter().map(method) {
            let r = radius(p);
            covered += usize::from(p.error <= r);
            width += 2. * r;
            total += score(p.error, r);
        }
        Metrics {
            covered,
            mean_width: width / n,
            mean_score: total / n,
        }
    };
    Some(Change {
        fixed: metrics(|p| p.fixed),
        rolling: metrics(|p| p.rolling),
        mean_score_delta: rows
            .iter()
            .map(method)
            .map(|p| score(p.error, p.rolling) - score(p.error, p.fixed))
            .sum::<f64>()
            / n,
    })
}

fn assess(feed: Feed, points: &[Point], from: u32) -> Comparison {
    let start = points.partition_point(|p| p.issue_minute < from);
    let shared = points.len() - start;
    let mut forecasts = Vec::with_capacity(shared);
    let mut available = 0;
    for (i, p) in points.iter().enumerate().skip(start) {
        // The original fixed-horizon questions and answers are both ordered.
        // The current poll resolves an answer before issuing its own forecast.
        while available < i && points[available].received_ms <= p.issued_ms {
            available += 1;
        }
        if available < HISTORY {
            continue;
        }
        let past = &points[..available];
        let estimate = |center: fn(&Point) -> f64| Estimate {
            center: center(p),
            error: error(center(p), p.observed),
            fixed: radius(&past[..HISTORY], center),
            rolling: radius(&past[available - HISTORY..], center),
        };
        forecasts.push(Forecast {
            issue_minute: p.issue_minute,
            issued_ms: p.issued_ms,
            received_ms: p.received_ms,
            available,
            last_answer_ms: past[available - 1].received_ms,
            observed: p.observed,
            online: estimate(|p| p.online),
            persistence: estimate(|p| p.persistence),
        });
    }
    Comparison {
        unit: feed.unit(),
        shared,
        insufficient_history: shared - forecasts.len(),
        online: compare(&forecasts, |f| f.online),
        persistence: compare(&forecasts, |f| f.persistence),
        forecasts,
    }
}

pub(in crate::streams) fn evaluate(input: &Snapshot, from: u32) -> Result<Report> {
    let minutes = input.minutes;
    ensure!(minutes > from, "need observations after minute {from}");
    let feeds = input
        .reports
        .iter()
        .map(|s| (s.feed, assess(s.feed, &s.timeline, from)))
        .collect();
    Ok(Report {
        events_sha256: input.hash.clone(),
        minutes,
        from_minute: from,
        eta: RATE,
        history: HISTORY,
        rank: RANK,
        nominal_percent: 90,
        feeds,
    })
}

impl Report {
    pub(super) fn scorecard(&self, card: &mut super::scorecard::Card) -> Result<()> {
        for (&feed, q) in &self.feeds {
            let losses = q
                .online
                .as_ref()
                .map(|s| (s.rolling.mean_score, s.fixed.mean_score, s.mean_score_delta));
            card.row(
                self.from_minute,
                feed,
                "Interval",
                "Online: rolling vs fixed",
                super::scorecard::Pair {
                    count: q.forecasts.len(),
                    losses,
                },
            )?;
        }
        Ok(())
    }
}

pub(in crate::streams) fn run(
    dir: &Path,
    from: u32,
    endpoints: bool,
    output: Option<&Path>,
) -> Result<()> {
    let report = evaluate(&Snapshot::open(dir)?, from)?;
    if endpoints {
        return endpoints::run(&report, output);
    }
    println!("90% target · rank {RANK} of {HISTORY} received errors · issues from minute {from}");
    for (feed, c) in &report.feeds {
        let n = c.forecasts.len();
        println!(
            "\n{feed:?} · {} · {n}/{} shared targets · {} without enough history",
            c.unit, c.shared, c.insufficient_history
        );
        for (label, result) in [("Online", &c.online), ("Last", &c.persistence)] {
            let Some(change) = result else { continue };
            for (mode, m) in [("fixed", &change.fixed), ("rolling", &change.rolling)] {
                println!(
                    "{label:<7} {mode:<7} · {:>3}/{n} covered · mean width {:.4} · mean score {:.4}",
                    m.covered, m.mean_width, m.mean_score
                );
            }
            println!(
                "  Paired score Δ {:+.4} (rolling − fixed)",
                change.mean_score_delta
            );
        }
    }
    if let Some(path) = output {
        write_new(path, &report)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn delayed(i: u32) -> Point {
        Point {
            issue_minute: i,
            issued_ms: i64::from(i) * 1000,
            event_s: i64::from(i) + 1,
            received_ms: (i64::from(i) + 3) * 1000,
            observed: 0.,
            online: f64::from(i + 1),
            frozen: 0.,
            persistence: 0.,
        }
    }

    #[test]
    fn count_only_answers_in_hand_even_when_a_newer_target_is_already_measured() {
        let mut points: Vec<_> = (0..24).map(delayed).collect();
        let early = assess(Feed::Weather, &points[..21], 19);
        assert_eq!((early.shared, early.insufficient_history), (2, 2));
        assert!(early.online.is_none());
        let result = assess(Feed::Weather, &points, 21);
        let first = &result.forecasts[0];
        assert_eq!(
            (first.available, first.last_answer_ms),
            (19, first.issued_ms)
        );
        assert_eq!((first.online.fixed, first.online.rolling), (18., 18.));
        let next = &result.forecasts[1];
        assert_eq!((next.online.fixed, next.online.rolling), (18., 19.));
        let last = result.persistence.unwrap();
        assert_eq!((last.rolling.covered, last.rolling.mean_score), (3, 0.));
        // Change two already issued but unresolved labels and the current
        // answer itself. None was available when the first band was chosen.
        for p in &mut points[19..] {
            p.observed = 999.;
        }
        let changed = assess(Feed::Weather, &points, 21);
        let after = &changed.forecasts[0];
        assert_eq!(after.online.rolling, first.online.rolling);
        assert_eq!(after.persistence.rolling, first.persistence.rolling);
        assert_ne!(after.online.error, first.online.error);
    }

    #[test]
    fn boundary_ties_are_covered_and_width_has_a_cost() {
        assert_eq!(error(0., -0.000_000_5), 0.000_001);
        let mut points: Vec<_> = (0..22).map(delayed).collect();
        points[21].online = 18.000_000_4;
        let at_edge = assess(Feed::Traffic, &points, 21).online.unwrap();
        assert_eq!((at_edge.fixed.covered, at_edge.fixed.mean_score), (1, 36.));
        points[21].online = 19.;
        let missed = assess(Feed::Traffic, &points, 21).online.unwrap();
        assert_eq!((missed.fixed.covered, missed.fixed.mean_score), (0, 56.));
    }
}
