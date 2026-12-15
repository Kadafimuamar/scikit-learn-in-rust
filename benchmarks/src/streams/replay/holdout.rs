//! Select on labels already received at the split. A forecast waiting for
//! its label at that instant may still train the model, but cannot be used
//! to judge the decision we just made.
use super::scorecard::{Card, Pair};
use super::{Errors, FEEDS, Feed, Point, Poll, RATE, Snapshot, errors, evaluate_feed};
use crate::streams::{bench, write_new};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{collections::BTreeMap, path::Path};

const FAST: f64 = 0.1;
pub(in crate::streams) const PREFIX: u32 = 54;

#[derive(Serialize)]
pub(in crate::streams) struct Report {
    events_sha256: String,
    minutes: u32,
    prefix_minutes: u32,
    cutoff_ms: i64,
    feeds: BTreeMap<Feed, ResultByFeed>,
}

#[derive(Serialize)]
struct ResultByFeed {
    unit: &'static str,
    prefix_targets: usize,
    prefix_mae: [Option<f64>; 2],
    rates: [f64; 2],
    selected_eta: f64,
    crossing_targets: usize,
    later_targets: usize,
    later: Option<Scores>,
}

#[derive(Serialize)]
struct Scores {
    online: [Errors; 2],
    frozen: [Errors; 2],
    persistence: Errors,
    unchanged: Group,
    changed: Group,
    warning: [Warning; 3],
}

#[derive(Serialize)]
struct Warning {
    minimum_s: i64,
    targets: usize,
    using_receipt: usize,
    online_mae: Option<f64>,
    frozen_mae: Option<f64>,
    persistence_mae: Option<f64>,
}

#[derive(Serialize)]
struct Group {
    targets: usize,
    online: Cost,
    frozen: Cost,
    persistence: Cost,
}

#[derive(Serialize)]
struct Cost {
    mae: Option<f64>,
    contribution: f64,
}

// For interpretation only: a target's group is unknowable at issue time.
// Sum absolute misses before dividing, so an empty group contributes zero
// without claiming its conditional MAE is zero.
fn group(rows: &[Point], include: impl Fn(&Point) -> bool) -> Group {
    let mut targets = 0;
    let mut absolute = [0.; 3];
    for p in rows.iter().filter(|p| include(p)) {
        targets += 1;
        for (total, prediction) in absolute.iter_mut().zip([p.online, p.frozen, p.persistence]) {
            *total += (prediction - p.observed).abs();
        }
    }
    let [online, frozen, persistence] = absolute.map(|sum| Cost {
        mae: (targets > 0).then(|| sum / targets as f64),
        contribution: sum / rows.len() as f64,
    });
    Group {
        targets,
        online,
        frozen,
        persistence,
    }
}

// A delayed answer can make a forecast look earlier than it was. Keep
// forecasts by measurement time; use arrival only for the counterexample.
fn warning(feed: Feed, rows: &[Point]) -> [Warning; 3] {
    let seconds = match feed {
        Feed::Weather => [300, 600, 900],
        Feed::Traffic | Feed::Bikes => [30, 45, 60],
    };
    seconds.map(|minimum_s| {
        let ms = minimum_s * 1000;
        let kept = group(rows, |p| p.event_s * 1000 - p.issued_ms >= ms);
        Warning {
            minimum_s,
            targets: kept.targets,
            using_receipt: rows
                .iter()
                .filter(|p| p.received_ms - p.issued_ms >= ms)
                .count(),
            online_mae: kept.online.mae,
            frozen_mae: kept.frozen.mae,
            persistence_mae: kept.persistence.mae,
        }
    })
}

fn assess(
    feed: Feed,
    minutes: u32,
    polls: &[Poll],
    prefix_minutes: u32,
    prefix: &[Poll],
    cutoff_ms: i64,
    base: &[Point],
) -> Result<ResultByFeed> {
    // This fit cannot see the later observations, even during selection.
    let prefix_mae = |eta| -> Result<_> {
        let scores = evaluate_feed(feed, prefix_minutes, prefix, eta)?;
        Ok((scores.scored, scores.errors.get("online").map(|e| e.mae)))
    };
    let (prefix_targets, default) = prefix_mae(RATE)?;
    let (n, fast) = prefix_mae(FAST)?;
    ensure!(n == prefix_targets, "different prefix labels");
    let rates = [RATE, FAST];
    let chosen = usize::from(matches!((fast, default), (Some(a), Some(b)) if a < b));

    // Match the original learner's complete timeline, including delayed
    // updates and the frozen snapshot. Only the prefix fits select a rate.
    let faster = evaluate_feed(feed, minutes, polls, FAST)?.timeline;
    let key = |p: &Point| {
        (
            p.issued_ms,
            p.event_s,
            p.received_ms,
            p.observed,
            p.persistence,
        )
    };
    ensure!(
        base.iter().map(key).eq(faster.iter().map(key)),
        "different forecast targets"
    );
    let index = base.partition_point(|p| p.issued_ms <= cutoff_ms);
    let crossing_targets = index.checked_sub(prefix_targets).context("invalid split")?;
    let rows = [&base[index..], &faster[index..]];
    let later_targets = rows[0].len();
    let later = (later_targets > 0).then(|| Scores {
        online: rows.map(|r| errors(r, |p| p.online - p.observed)),
        frozen: rows.map(|r| errors(r, |p| p.frozen - p.observed)),
        persistence: errors(rows[0], |p| p.persistence - p.observed),
        unchanged: group(rows[chosen], |p| p.observed == p.persistence),
        changed: group(rows[chosen], |p| p.observed != p.persistence),
        warning: warning(feed, rows[chosen]),
    });
    Ok(ResultByFeed {
        unit: feed.unit(),
        prefix_targets,
        prefix_mae: [default, fast],
        rates,
        selected_eta: rates[chosen],
        crossing_targets,
        later_targets,
        later,
    })
}

fn split(input: &Snapshot, prefix_minutes: u32) -> Result<Report> {
    let minutes = input.minutes;
    let polls = &input.polls;
    ensure!(
        prefix_minutes < minutes,
        "need observations after the prefix"
    );
    let prefix = &polls[..polls.partition_point(|p| p.minute < prefix_minutes)];
    // If all scheduled polls in the prefix were skipped, every issue is
    // later and the rate falls back to the default. Only the scorecard
    // displays empty studies; the standalone experiment still requires data.
    let cutoff_ms = prefix.last().map_or(0, |last| {
        last.forecast.map_or(last.received_ms, |f| f.issued_ms)
    });
    let mut feeds = BTreeMap::new();
    for feed in FEEDS {
        feeds.insert(
            feed,
            assess(
                feed,
                minutes,
                polls,
                prefix_minutes,
                prefix,
                cutoff_ms,
                &input.summary(feed).timeline,
            )?,
        );
    }
    Ok(Report {
        events_sha256: input.hash.clone(),
        minutes,
        prefix_minutes,
        cutoff_ms,
        feeds,
    })
}

pub(in crate::streams) fn evaluate(input: &Snapshot, prefix_minutes: u32) -> Result<Report> {
    ensure!(
        input
            .polls
            .first()
            .is_some_and(|p| p.minute < prefix_minutes),
        "empty prefix"
    );
    let report = split(input, prefix_minutes)?;
    ensure!(
        report.feeds.values().any(|q| q.later_targets > 0),
        "no shared targets issued after the prefix"
    );
    Ok(report)
}

pub(super) fn scorecard(input: &Snapshot, card: &mut Card) -> Result<()> {
    for (feed, q) in split(input, PREFIX)?.feeds {
        let selected = usize::from(q.selected_eta == FAST);
        let losses = q.later.map(|s| (s.online[selected].mae, s.persistence.mae));
        card.row(
            PREFIX,
            feed,
            "MAE",
            &format!("Online η={:.2} vs last", q.selected_eta),
            Pair::means(q.later_targets, losses),
        )?;
    }
    Ok(())
}

pub(in crate::streams) fn check_archive(input: &Snapshot, result: &Report) -> Result<()> {
    let sample = include_bytes!("../../../fixtures/streams.jsonl");
    ensure!(
        input.events.starts_with(sample) && super::digest(sample) == bench::FIXTURE_SHA256,
        "development sample is not the beginning of the archive"
    );
    ensure!(
        result.prefix_minutes == PREFIX && result.feeds.values().all(|q| q.later_targets > 0),
        "missing later targets"
    );
    Ok(())
}

pub(in crate::streams) fn run(
    directory: &Path,
    prefix_minutes: u32,
    output: Option<&Path>,
) -> Result<()> {
    let report = evaluate(&Snapshot::open(directory)?, prefix_minutes)?;
    println!(
        "Choose the lower MAE over the first {prefix_minutes} minutes. Ties or no scores → η={RATE}."
    );
    println!("Only forecasts issued after the split count below. Both models keep learning.");
    for (feed, q) in &report.feeds {
        println!(
            "\n{feed:?} · {} · {} prefix targets · {} crossing · {} later",
            q.unit, q.prefix_targets, q.crossing_targets, q.later_targets
        );
        if let Some(scores) = &q.later {
            println!("   η     prefix MAE    later MAE   later RMSE  frozen MAE");
            for (i, eta) in q.rates.iter().enumerate() {
                let prefix = q.prefix_mae[i].map_or_else(|| "—".into(), |n| format!("{n:.4}"));
                let selected = if *eta == q.selected_eta {
                    "← selected"
                } else {
                    ""
                };
                println!(
                    "  {eta:.2}   {prefix:>10}   {:>10.4}   {:>10.4}  {:>10.4} {selected}",
                    scores.online[i].mae, scores.online[i].rmse, scores.frozen[i].mae
                );
            }
            println!(
                "  Last reading · MAE {:.4} · RMSE {:.4}",
                scores.persistence.mae, scores.persistence.rmse
            );
            println!("  After scoring only · group MAE (contribution to later MAE)");
            println!("                     selected online       frozen       last reading");
            for (name, g) in [
                ("Unchanged", &scores.unchanged),
                ("Changed", &scores.changed),
            ] {
                let cell = |c: &Cost| {
                    let value = c.mae.map_or("—".to_owned(), |v| format!("{v:.4}"));
                    format!("{value} ({:.4})", c.contribution)
                };
                println!(
                    "  {name:<10} {:>4} {:>18} {:>18} {:>18}",
                    g.targets,
                    cell(&g.online),
                    cell(&g.frozen),
                    cell(&g.persistence)
                );
            }
            println!("  Minimum lead · counts by target time vs receipt · MAE by target time only");
            println!("             target  receipt       online       frozen         last");
            for w in &scores.warning {
                let mae = |v: Option<f64>| v.map_or("—".to_owned(), |v| format!("{v:.4}"));
                println!(
                    "      {:>4}s  {:>6}  {:>7}  {:>11}  {:>11}  {:>11}",
                    w.minimum_s,
                    w.targets,
                    w.using_receipt,
                    mae(w.online_mae),
                    mae(w.frozen_mae),
                    mae(w.persistence_mae)
                );
            }
        } else {
            println!("  No shared targets yet. Selected η={}", q.selected_eta);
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

    #[test]
    fn warning_uses_measurement_time_including_the_boundary() {
        let rows = [29_999, 30_000, 45_000, 59_999].map(|lead| Point {
            issue_minute: 0,
            issued_ms: 100_000 - lead,
            event_s: 100,
            received_ms: 135_000,
            observed: 2.,
            online: if lead < 30_000 { 500. } else { 1. },
            frozen: 5.,
            persistence: 2.,
        });
        let [a, b, c] = warning(Feed::Traffic, &rows);
        assert_eq!((a.targets, b.targets, c.targets), (3, 2, 0));
        assert_eq!(
            (a.using_receipt, b.using_receipt, c.using_receipt),
            (4, 4, 4)
        );
        assert_eq!(a.online_mae, Some(1.));
        assert_eq!(b.frozen_mae, Some(3.));
        assert_eq!(b.persistence_mae, Some(0.));
        assert_eq!(
            (c.online_mae, c.frozen_mae, c.persistence_mae),
            (None, None, None)
        );
    }

    #[test]
    fn late_labels_can_train_but_not_select_or_inflate_evaluation_counts() -> Result<()> {
        let polls = super::super::tests::fixture()?;
        let base = evaluate_feed(Feed::Bikes, 20, &polls, RATE)?;
        let eval = |n: usize| {
            assess(
                Feed::Bikes,
                20,
                &polls,
                n as u32,
                &polls[..n],
                polls[n - 1].forecast.unwrap().issued_ms,
                &base.timeline,
            )
        };
        let warm = eval(13)?;
        assert_eq!(
            (
                warm.prefix_targets,
                warm.crossing_targets,
                warm.later_targets
            ),
            (0, 1, 3)
        );
        assert_eq!(warm.selected_eta, RATE);
        let mixed = warm.later.unwrap();
        assert_eq!((mixed.changed.targets, mixed.unchanged.targets), (1, 2));
        assert_eq!(mixed.changed.persistence.mae, Some(13.));
        assert_eq!(mixed.changed.persistence.contribution, 13. / 3.);
        assert_eq!(mixed.unchanged.persistence.mae, Some(0.));
        assert!(
            (mixed.changed.online.contribution + mixed.unchanged.online.contribution
                - mixed.online[0].mae)
                .abs()
                < 1e-12
        );
        let tie = eval(14)?;
        assert_eq!(tie.prefix_mae, [Some(13.); 2]);
        assert_eq!(tie.selected_eta, RATE);
        assert_eq!((tie.crossing_targets, tie.later_targets), (1, 2));
        let scores = tie.later.unwrap();
        assert_eq!(scores.persistence.mae, 0.);
        assert_ne!(scores.online[0].mae, 0.);
        assert_ne!(scores.online[0].mae, scores.online[1].mae);
        assert_eq!(scores.changed.targets, 0);
        assert_eq!(scores.changed.online.mae, None);
        assert_eq!(scores.changed.online.contribution, 0.);
        assert_eq!(scores.unchanged.online.mae, Some(scores.online[0].mae));
        Ok(())
    }
}
