//! Can we predict a change before seeing the answer? Unlike the retrospective
//! MAE groups, this is a new binary prediction problem with its own learner.
use super::scorecard::Card;
use super::{Feed, Observation, RATE, Snapshot, WARMUP, accepted};
use crate::streams::write_new;
use anyhow::{Error, Result, ensure};
use serde::Serialize;
use sklearn_rust::{
    linear_model::{SGDClassifier, SgdClassifierFit, SgdLoss, SgdOptions, SgdPenalty, SgdRate},
    metrics::native::{BinaryCalibration, ClassificationStats},
};
use std::{collections::BTreeMap, path::Path};

pub(in crate::streams) mod blend;
pub(in crate::streams) mod gaussian;
mod paired;
pub(in crate::streams) mod recent;

pub(in crate::streams) const FROM: u32 = 300;
const BINS: usize = 5;

#[derive(Serialize)]
pub(in crate::streams) struct Report {
    events_sha256: String,
    minutes: u32,
    from_minute: u32,
    eta: f64,
    warmup_updates: usize,
    feeds: BTreeMap<Feed, Comparison>,
}

#[derive(Serialize)]
struct Comparison {
    updates: usize,
    later: Counts,
    scores: Option<Scores>,
    // The alternative classifiers train on this prefix too, but only the
    // later questions belong in the original study's public forecast list.
    #[serde(skip)]
    earlier: Vec<Issue>,
    forecasts: Vec<Issue>,
}

impl Comparison {
    fn history(&self) -> impl Iterator<Item = Issue> + '_ {
        self.earlier.iter().chain(&self.forecasts).copied()
    }
}

#[derive(Default, Serialize)]
struct Counts {
    issued: usize,
    pending: usize,
    gap: usize,
    nonpositive_lead: usize,
    warmup: usize,
    scored: usize,
}

#[derive(Clone, Copy, PartialEq, Serialize)]
struct Issue {
    issue_minute: u32,
    issued_ms: i64,
    current: f64,
    // Reuse the original inputs for alternative classifiers. An answer
    // never supplies features for the question that it resolves.
    #[serde(skip)]
    features: [f64; 3],
    answers: usize,
    changes: usize,
    online: f64,
    frequency: f64,
    #[serde(flatten)]
    outcome: Outcome,
}

#[derive(Clone, Copy, Serialize, PartialEq, Debug)]
#[serde(tag = "status", rename_all = "snake_case")]
enum Outcome {
    Pending,
    Gap,
    NonpositiveLead,
    Answered {
        event_s: i64,
        received_ms: i64,
        observed: f64,
        changed: bool,
        online_loss: f64,
        frequency_loss: f64,
    },
}

impl Issue {
    fn answer(&self) -> Option<(bool, i64)> {
        match self.outcome {
            Outcome::Answered {
                changed,
                received_ms,
                ..
            } => Some((changed, received_ms)),
            _ => None,
        }
    }
}

#[derive(Serialize)]
struct Scores {
    changes: usize,
    prevalence: f64,
    mean_brier_delta: f64,
    online: Metrics,
    frequency: Metrics,
    no_change: Metrics,
}

#[derive(Serialize)]
struct Metrics {
    brier: f64,
    decomposition: Decomposition,
    accuracy: f64,
    predicted_changes: usize,
    true_positives: usize,
    f1: f64,
    bins: Vec<Bin>,
}

#[derive(Serialize)]
struct Decomposition {
    uncertainty: f64,
    resolution: f64,
    reliability: f64,
    grouped_brier: f64,
    within_bin: f64,
}

#[derive(Serialize)]
struct Bin {
    count: usize,
    predicted: Option<f64>,
    observed: Option<f64>,
}

struct Totals {
    labels: ClassificationStats,
    probabilities: BinaryCalibration,
}

impl Totals {
    fn new() -> Result<Self> {
        Ok(Self {
            labels: ClassificationStats::default(),
            probabilities: BinaryCalibration::new(BINS).map_err(Error::msg)?,
        })
    }

    fn record(&mut self, p: f64, y: usize) -> Result<()> {
        self.probabilities
            .partial_fit_one(y, p)
            .map_err(Error::msg)?;
        self.labels
            .partial_fit_one(y, usize::from(p > 0.5))
            .map_err(Error::msg)
    }

    fn metrics(&self) -> Result<Metrics> {
        let parts = self.probabilities.decomposition().map_err(Error::msg)?;
        Ok(Metrics {
            brier: self.probabilities.brier_score_loss().map_err(Error::msg)?,
            decomposition: Decomposition {
                uncertainty: parts.uncertainty,
                resolution: parts.resolution,
                reliability: parts.reliability,
                grouped_brier: parts.grouped_brier,
                within_bin: parts.within_bin,
            },
            accuracy: self.labels.accuracy().map_err(Error::msg)?,
            predicted_changes: self.labels.predicted_count(1),
            true_positives: self.labels.true_positives(1),
            f1: self.labels.f1(1).map_err(Error::msg)?,
            bins: self
                .probabilities
                .bins()
                .map(|bin| Bin {
                    count: bin.count,
                    predicted: bin.mean_prediction,
                    observed: bin.observed_fraction,
                })
                .collect(),
        })
    }
}

fn classifier() -> SGDClassifier {
    SGDClassifier {
        loss: SgdLoss::LogLoss,
        options: SgdOptions {
            penalty: SgdPenalty::None,
            alpha: 0.,
            learning_rate: SgdRate::Constant(RATE),
            shuffle: false,
            tol: None,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn replay(feed: Feed, input: impl Iterator<Item = Observation>, from: u32) -> Result<Comparison> {
    let mut model: Option<SgdClassifierFit> = None;
    let mut pending: Option<(Observation, Issue)> = None;
    let mut earlier = vec![];
    let mut forecasts = vec![];
    let mut later = Counts::default();
    let (mut updates, mut changes) = (0, 0);
    let (mut online, mut frequency, mut no_change) =
        (Totals::new()?, Totals::new()?, Totals::new()?);
    let mut delta = 0.;
    let mut probabilities = [0.; 2];
    for row in input {
        let r = row.reading;
        let mut change = 0.;
        if let Some((prev, mut issue)) = pending.take() {
            let include = issue.issue_minute >= from;
            let contiguous = feed.contiguous(r.event_s - prev.reading.event_s);
            if contiguous {
                change = r.value - prev.reading.value;
            }
            if !contiguous {
                issue.outcome = Outcome::Gap;
                later.gap += usize::from(include);
            } else if r.event_s * 1000 <= issue.issued_ms {
                // We still know both levels when building the next input.
                issue.outcome = Outcome::NonpositiveLead;
                later.nonpositive_lead += usize::from(include);
            } else {
                let changed = r.value != issue.current;
                let y = usize::from(changed);
                let online_loss = (issue.online - y as f64).powi(2);
                let frequency_loss = (issue.frequency - y as f64).powi(2);
                issue.outcome = Outcome::Answered {
                    event_s: r.event_s,
                    received_ms: row.received_ms,
                    observed: r.value,
                    changed,
                    online_loss,
                    frequency_loss,
                };
                if include && issue.answers >= WARMUP {
                    later.scored += 1;
                    delta += online_loss - frequency_loss;
                    online.record(issue.online, y)?;
                    frequency.record(issue.frequency, y)?;
                    no_change.record(0., y)?;
                } else if include {
                    later.warmup += 1;
                }
                // Train even on a question issued before the score cutoff.
                if let Some(fit) = &mut model {
                    fit.partial_fit_one(&issue.features, y)
                        .map_err(Error::msg)?;
                } else {
                    model = Some(
                        classifier()
                            .partial_fit_one(&issue.features, y, &[0, 1])
                            .map_err(Error::msg)?,
                    );
                }
                updates += 1;
                changes += y;
            }
            if include {
                forecasts.push(issue);
            } else {
                earlier.push(issue);
            }
        }
        let [level, step] = feed.features(r.value, change);
        let x = [level, step.abs(), f64::from(change != 0.)];
        let p = match &model {
            None => 0.5,
            Some(fit) => {
                fit.predict_proba_one_into(&x, &mut probabilities)
                    .map_err(Error::msg)?;
                probabilities[1]
            }
        };
        let issue = Issue {
            issue_minute: row.minute,
            issued_ms: row.issued_ms,
            current: r.value,
            features: x,
            answers: updates,
            changes,
            online: p,
            frequency: (changes + 1) as f64 / (updates + 2) as f64,
            outcome: Outcome::Pending,
        };
        pending = Some((row, issue));
    }
    if let Some((_, issue)) = pending {
        if issue.issue_minute >= from {
            later.pending = 1;
            forecasts.push(issue);
        } else {
            earlier.push(issue);
        }
    }
    later.issued = forecasts.len();
    let scores = if later.scored == 0 {
        None
    } else {
        let n = later.scored as f64;
        let changes = online.labels.support(1);
        Some(Scores {
            changes,
            prevalence: changes as f64 / n,
            mean_brier_delta: delta / n,
            online: online.metrics()?,
            frequency: frequency.metrics()?,
            no_change: no_change.metrics()?,
        })
    };
    Ok(Comparison {
        updates,
        later,
        scores,
        earlier,
        forecasts,
    })
}

pub(in crate::streams) fn evaluate(input: &Snapshot, from: u32) -> Result<Report> {
    let minutes = input.minutes;
    ensure!(minutes > from, "need observations after minute {from}");
    let mut feeds = BTreeMap::new();
    for feed in [Feed::Traffic, Feed::Bikes] {
        let original = input.summary(feed);
        let result = replay(feed, accepted(feed, &input.polls), from)?;
        let scored = result.history().filter_map(|p| match p.outcome {
            Outcome::Answered {
                event_s,
                received_ms,
                ..
            } if p.answers >= WARMUP => Some((p.issue_minute, p.issued_ms, event_s, received_ms)),
            _ => None,
        });
        let expected = original
            .timeline
            .iter()
            .map(|p| (p.issue_minute, p.issued_ms, p.event_s, p.received_ms));
        ensure!(
            scored.eq(expected) && result.updates == original.updates as usize,
            "classification and regression have different targets for {feed:?}"
        );
        feeds.insert(feed, result);
    }
    Ok(Report {
        events_sha256: input.hash.clone(),
        minutes,
        from_minute: from,
        eta: RATE,
        warmup_updates: WARMUP,
        feeds,
    })
}

pub(super) fn scorecard(input: &Snapshot, card: &mut Card) -> Result<()> {
    let original = evaluate(input, FROM)?;
    for (&feed, q) in &original.feeds {
        let losses = q
            .scores
            .as_ref()
            .map(|s| (s.online.brier, s.frequency.brier, s.mean_brier_delta));
        card.brier(FROM, feed, "Logistic SGD vs full", q.later.scored, losses)?;
    }
    if input.minutes <= recent::FROM {
        return Ok(());
    }
    let recent = recent::evaluate(&original, recent::FROM)?;
    recent.scorecard(card)?;
    if input.minutes <= gaussian::FROM {
        return Ok(());
    }
    let gaussian = gaussian::evaluate(&original, gaussian::FROM)?;
    gaussian.scorecard(card)?;
    if input.minutes > blend::FROM {
        blend::combine(&original, &recent, &gaussian, blend::FROM)?.scorecard(card)?;
    }
    Ok(())
}

pub(in crate::streams) fn run(dir: &Path, from: u32, output: Option<&Path>) -> Result<()> {
    let report = evaluate(&Snapshot::open(dir)?, from)?;
    println!(
        "Probability of a change · η={RATE} · issues from minute {from} · predict change if p > 0.5"
    );
    for (feed, q) in &report.feeds {
        let c = &q.later;
        println!(
            "\n{feed:?} · {} lifetime updates · {}/{} later questions scored",
            q.updates, c.scored, c.issued
        );
        println!(
            "{} warm-up · {} gap · {} nonpositive lead · {} pending",
            c.warmup, c.gap, c.nonpositive_lead, c.pending
        );
        let Some(s) = &q.scores else {
            println!("No scores yet.");
            continue;
        };
        println!(
            "{} changes ({:.2}%) · paired Brier Δ {:+.6} (online − frequency)",
            s.changes,
            100. * s.prevalence,
            s.mean_brier_delta
        );
        println!("                  Brier   Accuracy   Calls   Hits      F1");
        let methods = [
            ("Online", &s.online),
            ("Frequency", &s.frequency),
            ("No change", &s.no_change),
        ];
        for (label, m) in methods {
            println!(
                "{label:<13}{:>10.6} {:>10.4} {:>7} {:>6} {:>7.4}",
                m.brier, m.accuracy, m.predicted_changes, m.true_positives, m.f1
            );
        }
        println!("\nFive bins · grouped = uncertainty − resolution + reliability");
        println!("              Uncertainty  Resolution  Reliability    Grouped  Raw − grouped");
        for (label, m) in methods {
            let d = &m.decomposition;
            println!(
                "{label:<13}{:>12.6} {:>11.6} {:>12.6} {:>10.6} {:>+14.6}",
                d.uncertainty, d.resolution, d.reliability, d.grouped_brier, d.within_bin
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
    use crate::streams::Reading;

    fn row(minute: u32, value: f64) -> Observation {
        let event_s = i64::from(minute) * 60;
        Observation {
            minute,
            reading: Reading { event_s, value },
            received_ms: event_s * 1000 + 1,
            issued_ms: event_s * 1000 + 2,
        }
    }

    #[test]
    fn later_labels_cannot_change_an_issued_probability_or_its_counts() -> Result<()> {
        let input = |last| (0..=14).map(move |i| row(i, if i == 14 { last } else { 10. }));
        let full = replay(Feed::Bikes, input(11.), 0)?;
        let same = replay(Feed::Bikes, input(10.), 13)?;
        let changed = replay(Feed::Bikes, input(11.), 13)?;
        let open = replay(Feed::Bikes, input(11.).take(14), 13)?;
        assert!(open.scores.is_none());
        assert_eq!((full.later.warmup, full.later.scored), (12, 2));
        for q in [&same, &changed, &open] {
            let issue = &q.forecasts[0];
            assert_eq!((issue.answers, issue.changes), (13, 0));
            assert_eq!(issue.frequency, 1. / 15.);
            assert_eq!(issue.online, full.forecasts[13].online);
        }
        assert_eq!(changed.scores.unwrap().no_change.brier, 1.);
        let s = same.scores.unwrap();
        assert_eq!((s.no_change.accuracy, s.no_change.f1), (1., 0.));
        assert_eq!(s.no_change.bins[0].observed, Some(0.));
        assert_eq!(s.no_change.bins[1].predicted, None);
        Ok(())
    }

    #[test]
    fn skipped_and_late_targets_do_not_train_or_reset_the_prior() -> Result<()> {
        let mut rows = [row(0, 3.), row(1, 4.), row(4, 6.), row(8, 10.), row(9, 10.)];
        rows[1].issued_ms = 240_000; // measured at issue, received later
        let q = replay(Feed::Traffic, rows.into_iter(), 0)?;
        assert_eq!(q.forecasts[1].outcome, Outcome::NonpositiveLead);
        assert_eq!(q.forecasts[2].outcome, Outcome::Gap);
        assert_eq!((q.updates, q.later.warmup, q.later.pending), (2, 2, 1));
        assert_eq!(q.forecasts[3].frequency, 2. / 3.);
        assert_eq!(q.forecasts[4].frequency, 0.5);
        assert!(q.scores.is_none());
        Ok(())
    }
}
