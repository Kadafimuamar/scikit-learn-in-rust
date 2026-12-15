//! Give two already-issued probabilities a common evaluation period.
//! The weight learner uses two running sums. Keep the questions separately
//! for the teaching archive so we can inspect the weight before each answer.
use super::{
    Counts, Feed, Issue, Snapshot, WARMUP, gaussian,
    paired::{Block, Paired},
    recent,
};
use crate::streams::write_new;
use anyhow::{Result, ensure};
use serde::Serialize;
use std::{collections::BTreeMap, path::Path};

pub(in crate::streams) const FROM: u32 = 540;
const TRAIN: u32 = gaussian::FROM;

#[derive(Default)]
struct Weight {
    cross: f64,
    squares: f64,
    updates: usize,
}

impl Weight {
    fn recent(&self) -> f64 {
        // Ridge, alpha = 1, no intercept. Zero coefficient means equal
        // weights. Enforce a convex combination only when predicting.
        (0.5 + self.cross / (1. + self.squares)).clamp(0., 1.)
    }

    fn learn(&mut self, recent: f64, gaussian: f64, changed: bool) {
        let d = recent - gaussian;
        let midpoint = (recent + gaussian) / 2.;
        self.cross += d * (f64::from(changed) - midpoint);
        self.squares += d * d;
        self.updates += 1;
    }
}

#[derive(Serialize)]
pub(in crate::streams) struct Report {
    events_sha256: String,
    minutes: u32,
    train_from_minute: u32,
    from_minute: u32,
    alpha: f64,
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
    prior_updates: usize,
    recent_weight: f64,
    recent: f64,
    gaussian: f64,
    equal: f64,
    adaptive: f64,
    scored: bool,
}

#[derive(Serialize)]
struct Scores {
    changes: usize,
    mean_brier_delta: f64,
    adaptive: f64,
    equal: f64,
    recent: f64,
    gaussian: f64,
}

fn assess(
    recent: impl ExactSizeIterator<Item = (Issue, f64)>,
    gaussian: impl ExactSizeIterator<Item = (Issue, f64)>,
    from: u32,
    minutes: u32,
) -> Result<Comparison> {
    ensure!(recent.len() == gaussian.len(), "unpaired forecast lists");
    let mut fit = Weight::default();
    let mut paired = Paired::new(from, minutes);
    let mut forecasts = vec![];
    for ((issue, r), (other, g)) in recent.zip(gaussian) {
        ensure!(
            issue == other,
            "the two models answered different questions"
        );
        let w = fit.recent();
        if issue.issue_minute >= from {
            let adaptive = w * r + (1. - w) * g;
            let equal = (r + g) / 2.;
            let (_, scored) = paired.record(&issue, adaptive, equal);
            forecasts.push(Question {
                issue,
                prior_updates: fit.updates,
                recent_weight: w,
                recent: r,
                gaussian: g,
                equal,
                adaptive,
                scored,
            });
        }
        // Both source replays check that any answer has arrived before
        // the next issue. Gaps and late measurements supply no label.
        if issue.answers >= WARMUP
            && let Some((changed, _)) = issue.answer()
        {
            fit.learn(r, g, changed);
        }
    }
    let (later, all, blocks) = paired.finish();
    let scores = all.mean_brier_delta.map(|mean_brier_delta| {
        let brier = |p: fn(&Question) -> f64| {
            forecasts
                .iter()
                .filter(|q| q.scored)
                .map(|q| {
                    let (changed, _) = q.issue.answer().unwrap();
                    (p(q) - f64::from(changed)).powi(2)
                })
                .sum::<f64>()
                / all.scored as f64
        };
        Scores {
            changes: all.changes,
            mean_brier_delta,
            adaptive: brier(|q| q.adaptive),
            equal: brier(|q| q.equal),
            recent: brier(|q| q.recent),
            gaussian: brier(|q| q.gaussian),
        }
    });
    Ok(Comparison {
        later,
        scores,
        blocks,
        forecasts,
    })
}

pub(in crate::streams) fn evaluate(input: &Snapshot, from: u32) -> Result<Report> {
    ensure!(
        (TRAIN..input.minutes).contains(&from),
        "score from minute {TRAIN} or later, within the capture"
    );
    let original = super::evaluate(input, TRAIN)?;
    let recent = recent::evaluate(&original, TRAIN)?;
    let gaussian = gaussian::evaluate(&original, TRAIN)?;
    combine(&original, &recent, &gaussian, from)
}

pub(super) fn combine(
    original: &super::Report,
    recent: &recent::Report,
    gaussian: &gaussian::Report,
    from: u32,
) -> Result<Report> {
    let mut feeds = BTreeMap::new();
    for &feed in original.feeds.keys() {
        let result = assess(
            recent.predictions_from(feed, TRAIN),
            gaussian.predictions(feed),
            from,
            original.minutes,
        )?;
        feeds.insert(feed, result);
    }
    Ok(Report {
        events_sha256: original.events_sha256.clone(),
        minutes: original.minutes,
        train_from_minute: TRAIN,
        from_minute: from,
        alpha: 1.,
        feeds,
    })
}

impl Report {
    pub(super) fn scorecard(&self, card: &mut super::Card) -> Result<()> {
        for (&feed, q) in &self.feeds {
            let losses = q
                .scores
                .as_ref()
                .map(|s| (s.adaptive, s.equal, s.mean_brier_delta));
            card.brier(
                self.from_minute,
                feed,
                "Blend: learned vs equal",
                q.later.scored,
                losses,
            )?;
        }
        Ok(())
    }
}

pub(in crate::streams) fn run(dir: &Path, from: u32, output: Option<&Path>) -> Result<()> {
    let report = evaluate(&Snapshot::open(dir)?, from)?;
    println!(
        "Ridge blend · learn from minute {TRAIN} · score from {from} · Δ Brier = adaptive − equal"
    );
    for (feed, q) in &report.feeds {
        let c = &q.later;
        println!(
            "\n{feed:?} · {}/{} scored · {} warm-up · {} gap · {} nonpositive lead · {} pending",
            c.scored, c.issued, c.warmup, c.gap, c.nonpositive_lead, c.pending
        );
        if let Some(s) = &q.scores {
            println!(
                "{} changes · Δ {:+.6} · adaptive {:.6} · equal {:.6} · recent {:.6} · Gaussian {:.6}",
                s.changes, s.mean_brier_delta, s.adaptive, s.equal, s.recent, s.gaussian
            );
        }
        for b in &q.blocks {
            let delta = b
                .mean_brier_delta
                .map_or_else(|| "—".into(), |d| format!("{d:+.6}"));
            println!(
                "Minutes {}–{} · {} scored · Δ {delta}",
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
    use crate::streams::replay::changes::Outcome;

    fn question(minute: u32, answer: Option<bool>) -> Issue {
        Issue {
            issue_minute: minute,
            issued_ms: i64::from(minute) * 60_000,
            current: 0.,
            features: [0.; 3],
            answers: WARMUP,
            changes: 6,
            online: 0.5,
            frequency: 0.5,
            outcome: answer.map_or(Outcome::Pending, |changed| Outcome::Answered {
                changed,
                observed: f64::from(changed),
                event_s: i64::from(minute) * 60 + 1,
                received_ms: i64::from(minute) * 60_000 + 1010,
                online_loss: 0.25,
                frequency_loss: 0.25,
            }),
        }
    }

    #[test]
    fn use_the_old_weight_then_learn_even_across_the_score_boundary() -> Result<()> {
        let mut warm = question(450, Some(false));
        warm.answers = WARMUP - 1;
        let mut gap = question(452, None);
        gap.outcome = Outcome::Gap;
        let rows = [
            warm,
            question(451, Some(true)),
            gap,
            question(456, Some(false)),
            question(457, None),
        ];
        let run = |start| {
            assess(
                rows.iter().map(|&q| (q, 1.)),
                rows.iter().map(|&q| (q, 0.)),
                start,
                458,
            )
        };
        let all = run(450)?;
        assert_eq!(all.later.warmup, 1);
        assert_eq!(all.forecasts[1].adaptive, 0.5);
        let later = run(452)?;
        assert_eq!(
            (later.later.gap, later.later.scored, later.later.pending),
            (1, 1, 1)
        );
        assert_eq!(later.forecasts[1].prior_updates, 1);
        assert_eq!(later.forecasts[1].adaptive, 0.75);
        assert_eq!(later.scores.unwrap().mean_brier_delta, 0.75 * 0.75 - 0.25);
        assert_eq!(later.forecasts[2].adaptive, 0.5);
        assert!(run(457)?.scores.is_none());
        Ok(())
    }

    #[test]
    fn clipping_does_not_throw_away_the_sufficient_statistics() {
        let mut model = Weight::default();
        for _ in 0..12 {
            model.learn(0.25, 0., true);
        }
        assert_eq!(model.recent(), 1.);
        for _ in 0..12 {
            model.learn(0., 0.25, true);
        }
        assert_eq!(model.recent(), 0.5);
        for _ in 0..12 {
            model.learn(0., 0.25, true);
        }
        assert_eq!(model.recent(), 0.);
        let q = question(540, None);
        let later = question(541, None);
        assert!(assess([(q, 1.)].into_iter(), [(later, 0.)].into_iter(), 540, 542).is_err());
    }
}
