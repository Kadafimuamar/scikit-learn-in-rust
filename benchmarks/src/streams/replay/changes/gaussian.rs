//! Compare a generative change classifier with the two original predictors.
//! Predict from the same stored features, score, then reveal one label. The
//! reference instead refits on every training prefix from the event log.
use super::{
    Counts, Feed, Issue, RATE, WARMUP,
    paired::{Block, Paired},
};
use crate::streams::write_new;
use anyhow::{Error, Result, ensure};
use serde::Serialize;
use sklearn_rust::{
    metrics::native::{BinaryCalibration, BinaryLogLoss},
    naive_bayes::GaussianNB,
};
use std::{collections::BTreeMap, path::Path};

pub(in crate::streams) const FROM: u32 = 450;
const LOW: f64 = 0.05;

#[derive(Serialize)]
pub(in crate::streams) struct Report {
    events_sha256: String,
    minutes: u32,
    from_minute: u32,
    eta: f64,
    warmup_updates: usize,
    confident_error_threshold: f64,
    feeds: BTreeMap<Feed, Comparison>,
}

#[derive(Serialize)]
struct Comparison {
    later: Counts,
    scores: Option<Scores>,
    blocks: Vec<Block>,
    forecasts: Vec<Question>,
}

#[derive(Serialize)]
struct Question {
    #[serde(flatten)]
    issue: Issue,
    features: [f64; 3],
    gaussian: f64,
    gaussian_loss: Option<f64>,
    scored: bool,
}

#[derive(Serialize)]
struct Scores {
    changes: usize,
    mean_brier_delta: f64,
    gaussian: Metrics,
    frequency: Metrics,
    online: Metrics,
}

#[derive(Serialize)]
struct Metrics {
    brier: f64,
    log_loss: f64,
    confident_errors: usize,
}

fn metrics(questions: &[Question], probability: fn(&Question) -> f64) -> Result<Metrics> {
    let mut summary = BinaryCalibration::new(1).map_err(Error::msg)?;
    let mut log = BinaryLogLoss::new();
    let mut confident_errors = 0;
    for q in questions.iter().filter(|q| q.scored) {
        let (changed, _) = q.issue.answer().unwrap();
        let p = probability(q);
        // Include both endpoints. For p = 0.95 the rounded subtraction
        // 1 - p would be slightly greater than the literal 0.05.
        confident_errors += usize::from(if changed { p <= LOW } else { p >= 1. - LOW });
        let y = usize::from(changed);
        summary.partial_fit_one(y, p).map_err(Error::msg)?;
        log.partial_fit_one(y, p).map_err(Error::msg)?;
    }
    Ok(Metrics {
        brier: summary.brier_score_loss().map_err(Error::msg)?,
        log_loss: log.log_loss().map_err(Error::msg)?,
        confident_errors,
    })
}

fn assess(issues: impl IntoIterator<Item = Issue>, from: u32, minutes: u32) -> Result<Comparison> {
    let mut model: Option<GaussianNB> = None;
    let mut probabilities = [0.; 2];
    let mut paired = Paired::new(from, minutes);
    let mut forecasts = vec![];
    let mut last_answer = None;
    for issue in issues {
        ensure!(
            last_answer.is_none_or(|at| at <= issue.issued_ms)
                && model.as_ref().map_or(0, GaussianNB::count) == issue.answers,
            "Gaussian history differs from the available answer prefix"
        );
        let features = issue.features;
        let gaussian = match &model {
            None => 0.5,
            Some(_) if issue.changes == 0 => 0.,
            Some(_) if issue.changes == issue.answers => 1.,
            Some(m) => {
                m.predict_proba_one_into(&features, &mut probabilities)
                    .map_err(Error::msg)?;
                probabilities[1]
            }
        };
        let answer = issue.answer();
        if issue.issue_minute >= from {
            let (gaussian_loss, scored) = paired.record(&issue, gaussian, issue.frequency);
            forecasts.push(Question {
                issue,
                features,
                gaussian,
                gaussian_loss,
                scored,
            });
        }
        if let Some((changed, received_ms)) = answer {
            let y = usize::from(changed);
            if let Some(m) = &mut model {
                m.partial_fit_one(&features, y).map_err(Error::msg)?;
            } else {
                model = Some(GaussianNB::fit_one(&features, y).map_err(Error::msg)?);
            }
            last_answer = Some(received_ms);
        }
    }
    let (later, all, blocks) = paired.finish();
    let scores = if let Some(mean_brier_delta) = all.mean_brier_delta {
        Some(Scores {
            changes: all.changes,
            mean_brier_delta,
            gaussian: metrics(&forecasts, |q| q.gaussian)?,
            frequency: metrics(&forecasts, |q| q.issue.frequency)?,
            online: metrics(&forecasts, |q| q.issue.online)?,
        })
    } else {
        None
    };
    Ok(Comparison {
        later,
        scores,
        blocks,
        forecasts,
    })
}

impl Report {
    pub(super) fn scorecard(&self, card: &mut super::Card) -> Result<()> {
        for (&feed, q) in &self.feeds {
            let losses = q
                .scores
                .as_ref()
                .map(|s| (s.gaussian.brier, s.frequency.brier, s.mean_brier_delta));
            card.brier(
                self.from_minute,
                feed,
                "GaussianNB vs full",
                q.later.scored,
                losses,
            )?;
        }
        Ok(())
    }

    pub(super) fn predictions(&self, feed: Feed) -> impl ExactSizeIterator<Item = (Issue, f64)> {
        self.feeds[&feed]
            .forecasts
            .iter()
            .map(|q| (q.issue, q.gaussian))
    }
}

pub(in crate::streams) fn evaluate(original: &super::Report, from: u32) -> Result<Report> {
    ensure!(
        original.minutes > from,
        "need observations after minute {from}"
    );
    let mut feeds = BTreeMap::new();
    for (&feed, run) in &original.feeds {
        feeds.insert(feed, assess(run.history(), from, original.minutes)?);
    }
    Ok(Report {
        events_sha256: original.events_sha256.clone(),
        minutes: original.minutes,
        from_minute: from,
        eta: RATE,
        warmup_updates: WARMUP,
        confident_error_threshold: LOW,
        feeds,
    })
}

pub(in crate::streams) fn run(dir: &Path, from: u32, output: Option<&Path>) -> Result<()> {
    let original = super::evaluate(&super::Snapshot::open(dir)?, from)?;
    let report = evaluate(&original, from)?;
    println!(
        "Gaussian change forecasts from minute {from} · confident errors: observed class given ≤5%"
    );
    for (feed, q) in &report.feeds {
        let c = &q.later;
        println!(
            "\n{feed:?} · {}/{} scored · {} warm-up · {} gap · {} nonpositive lead · {} pending",
            c.scored, c.issued, c.warmup, c.gap, c.nonpositive_lead, c.pending
        );
        let Some(s) = &q.scores else {
            println!("No scores yet.");
            continue;
        };
        println!(
            "{} changes · Δ Brier {:+.6} (Gaussian − full history)",
            s.changes, s.mean_brier_delta
        );
        println!("                  Brier    Log loss (nats)    Confident errors");
        for (label, m) in [
            ("Gaussian", &s.gaussian),
            ("Full history", &s.frequency),
            ("Online SGD", &s.online),
        ] {
            println!(
                "{label:<13}{:>10.6}{:>19.6}{:>20}",
                m.brier, m.log_loss, m.confident_errors
            );
        }
        for b in &q.blocks {
            let delta = b
                .mean_brier_delta
                .map_or_else(|| "—".into(), |x| format!("{x:+.6}"));
            println!(
                "Minutes {}–{} · {} scored · Δ Brier {delta}",
                b.from_minute,
                b.until_minute - 1,
                b.scored
            );
        }
    }
    if let Some(file) = output {
        write_new(file, &report)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::streams::{Reading, replay::Observation};

    fn row(minute: u32, value: f64) -> Observation {
        let event_s = i64::from(minute) * 60;
        Observation {
            minute,
            reading: Reading { event_s, value },
            received_ms: event_s * 1000 + 10,
            issued_ms: event_s * 1000 + 11,
        }
    }

    #[test]
    fn the_first_surprise_costs_a_full_brier_point_before_learning_it() -> Result<()> {
        let history = (0..=12).map(|i| row(i, 50.));
        let study = |end: Option<Observation>| {
            let q = super::super::replay(Feed::Bikes, history.clone().chain(end), 0)?;
            assess(q.forecasts, 12, 14)
        };
        let open = study(None)?;
        assert!(open.scores.is_none());
        let same = study(Some(row(13, 50.)))?;
        let changed = study(Some(row(13, 51.)))?;
        for run in [&open, &same, &changed] {
            assert_eq!(run.forecasts[0].gaussian, 0.);
        }
        assert_eq!(same.scores.unwrap().gaussian.brier, 0.);
        let scores = changed.scores.unwrap();
        assert_eq!(scores.gaussian.confident_errors, 1);
        assert_eq!(scores.gaussian.brier, 1.);
        assert_eq!(scores.gaussian.log_loss, -f64::EPSILON.ln());
        assert_eq!(scores.mean_brier_delta, 1. - scores.frequency.brier);
        Ok(())
    }

    #[test]
    fn skip_invalid_targets_even_before_the_cutoff_and_keep_empty_blocks() -> Result<()> {
        let mut rows: Vec<_> = (0..=14).map(|i| row(i, i as f64)).collect();
        rows[13].issued_ms = 14 * 60_000;
        rows.extend([row(80, 8.), row(81, 8.)]);
        let q = super::super::replay(Feed::Traffic, rows.into_iter(), 0)?;
        let run = assess(q.forecasts, 13, 82)?;
        assert_eq!(
            (run.later.nonpositive_lead, run.later.gap, run.later.scored),
            (1, 1, 1)
        );
        assert!(run.blocks[1].mean_brier_delta.is_none());
        let p = &run.forecasts[2];
        assert_eq!(p.issue.answers, 13);
        assert_eq!(p.gaussian, 1.);
        assert_eq!(p.features[1..], [0., 0.]);
        assert_eq!(run.blocks[2].scored, 1);
        assert_eq!(metrics(&run.forecasts, |_| 0.95)?.confident_errors, 1);
        assert_eq!(
            metrics(&run.forecasts, |_| 0.95_f64.next_down())?.confident_errors,
            0
        );
        Ok(())
    }
}
