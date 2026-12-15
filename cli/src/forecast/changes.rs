//! Classify the next observation, using only answers available at issue.
//! One outstanding question and five probability bins per method suffice.
use super::{Experiment, Observation, Policy, Trace};
use anyhow::{Context, Error, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sklearn_rust::{
    linear_model::{
        SGDClassifier, SgdClassifierFit, SgdLoss, SgdOptions, SgdPenalty, SgdRate, SolverStop,
    },
    metrics::native::{BinaryCalibration, ClassificationStats},
};

const BINS: usize = 5;
const METHODS: [&str; 3] = ["online", "frequency", "no_change"];

mod blend;
mod gaussian;
#[cfg(test)]
mod profile;
mod recent;
use blend::Blend;
use gaussian::Gaussian;
use recent::Recent;

fn probability(model: &SgdClassifierFit, x: &[f64; 3]) -> sklearn_rust::Result<f64> {
    let mut out = [0.; 2];
    model.predict_proba_one_into(x, &mut out)?;
    Ok(out[1])
}

fn classifier(eta: f64) -> SGDClassifier {
    SGDClassifier {
        loss: SgdLoss::LogLoss,
        options: SgdOptions {
            learning_rate: SgdRate::Constant(eta),
            penalty: SgdPenalty::None,
            alpha: 0.,
            shuffle: false,
            tol: None,
            ..Default::default()
        },
        ..Default::default()
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Question {
    obs: Observation,
    features: [f64; 3],
    online: f64,
    frequency: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    gaussian: Option<f64>,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Skips {
    gap: usize,
    nonpositive_lead: usize,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Scores {
    labels: ClassificationStats,
    probabilities: BinaryCalibration,
}

impl Scores {
    fn new() -> Result<Self> {
        Ok(Self {
            labels: ClassificationStats::default(),
            probabilities: BinaryCalibration::new(BINS).map_err(Error::msg)?,
        })
    }

    fn record(&mut self, y: usize, p: f64) -> Result<()> {
        self.labels
            .partial_fit_one(y, usize::from(p > 0.5))
            .map_err(Error::msg)?;
        self.probabilities.partial_fit_one(y, p).map_err(Error::msg)
    }

    fn report(&self) -> Result<Value> {
        let bins: Vec<_> = self.probabilities.bins().map(|b| json!({
            "count": b.count, "predicted": b.mean_prediction, "observed": b.observed_fraction,
        })).collect();
        Ok(json!({
            "brier": self.probabilities.brier_score_loss().map_err(Error::msg)?,
            "accuracy": self.labels.accuracy().map_err(Error::msg)?,
            "predicted_changes": self.labels.predicted_count(1),
            "true_positives": self.labels.true_positives(1),
            "f1": self.labels.f1(1).map_err(Error::msg)?,
            "bins": bins,
        }))
    }

    fn check(&self, n: usize, positives: usize) -> Result<()> {
        let labels = &self.labels;
        let proba = &self.probabilities;
        ensure!(
            labels.count() == n
                && proba.count() == n
                && proba.bins().len() == BINS
                && labels.support(1) == positives
                && labels.support(0) == n - positives
                && labels.predicted_count(0) + labels.predicted_count(1) == n,
            "inconsistent change score counts"
        );
        // The middle bin (0.4, 0.6] straddles the decision threshold.
        // Calls in the two upper bins are certain, those in the middle optional.
        let tp = labels.true_positives(1);
        let calls = [labels.predicted_count(1) - tp, tp];
        for (y, count) in calls.into_iter().enumerate() {
            let (mut high, mut middle, mut observed) = (0, 0, 0);
            for (i, bin) in proba.class_counts().enumerate() {
                observed += bin[y];
                if i > BINS / 2 {
                    high += bin[y];
                } else if i == BINS / 2 {
                    middle = bin[y];
                }
            }
            ensure!(
                (high..=high + middle).contains(&count) && observed == labels.support(y),
                "inconsistent decisions and calibration bins"
            );
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Changes {
    model: Option<SgdClassifierFit>,
    pending: Option<Question>,
    positives: usize,
    skipped: Skips,
    later_skipped: Skips,
    scores: [Scores; 3],
    #[serde(skip_serializing_if = "Option::is_none")]
    recent: Option<Recent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gaussian: Option<Box<Gaussian>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    blend: Option<Blend>,
}

impl Changes {
    fn updates(&self) -> usize {
        self.model
            .as_ref()
            .map_or(0, SgdClassifierFit::samples_seen)
    }

    fn predict(
        &self,
        x: &[f64; 3],
        classify: impl FnOnce(&SgdClassifierFit, &[f64; 3]) -> sklearn_rust::Result<f64>,
    ) -> Result<(f64, f64)> {
        let online = match &self.model {
            Some(m) => classify(m, x).map_err(Error::msg)?,
            None => 0.5,
        };
        let frequency = (self.positives as f64 + 1.) / (self.updates() as f64 + 2.);
        Ok((online, frequency))
    }

    // Neither the recent window nor the weight changes while the one
    // question is open. Use the saved Gaussian probability, even on resume.
    fn blend_at_issue(&self, q: &Question) -> Option<blend::AtIssue> {
        let blend = self.blend.as_ref()?;
        let (_, _, _, recent) = self.recent.as_ref()?.at_issue(self.updates());
        Some(blend.at_issue(recent, q.gaussian?))
    }

    // There are row-1 resolved questions. Of the ones before the cutoff,
    // subtract skipped questions to determine how many actually trained us.
    fn before(&self, cfg: &Policy, row: usize) -> Result<usize> {
        let earlier = ((row - 1) as u64).min(cfg.score_from_row - 1) as usize;
        let a = &self.skipped;
        let b = &self.later_skipped;
        ensure!(
            a.gap >= b.gap && a.nonpositive_lead >= b.nonpositive_lead,
            "inconsistent change skips"
        );
        earlier
            .checked_sub(a.gap - b.gap)
            .and_then(|n| n.checked_sub(a.nonpositive_lead - b.nonpositive_lead))
            .filter(|&n| n <= self.updates())
            .context("inconsistent pre-cutoff answers")
    }

    fn resolve(
        &mut self,
        cfg: &Policy,
        q: Question,
        obs: Observation,
        gap: bool,
        trace: &mut Trace,
    ) -> Result<()> {
        let later = q.obs.row as u64 >= cfg.score_from_row;
        let n = self.updates();
        let ready = n >= cfg.warmup as usize;
        let eligible = later && ready;
        let issued_blend = self.blend_at_issue(&q);
        let status = if gap {
            self.skipped.gap += 1;
            self.later_skipped.gap += usize::from(later);
            "gap"
        } else if obs
            .measured
            .zip(q.obs.issued)
            .is_some_and(|(t, at)| t <= at)
        {
            self.skipped.nonpositive_lead += 1;
            self.later_skipped.nonpositive_lead += usize::from(later);
            "nonpositive_lead"
        } else {
            "answered"
        };
        let changed = (status == "answered").then_some(obs.level != q.obs.level);
        if let Some(writer) = trace {
            let fields = (
                q.obs.row,
                obs.row,
                q.obs.issued,
                obs.measured,
                q.obs.level,
                obs.level,
                n,
                self.positives,
                q.online,
                q.frequency,
                status,
                changed,
                eligible && changed.is_some(),
            );
            // Empty slices contribute no CSV fields, even on skipped rows.
            let recent = self.recent.as_ref().map(|r| r.at_issue(n));
            let blend = issued_blend.map(blend::AtIssue::trace);
            writer.serialize((
                fields,
                recent.as_slice(),
                q.gaussian.as_slice(),
                blend.as_slice(),
            ))?;
        }
        let Some(changed) = changed else {
            return Ok(());
        };
        let y = usize::from(changed);
        if eligible {
            for (scores, p) in self.scores.iter_mut().zip([q.online, q.frequency, 0.]) {
                scores.record(y, p)?;
            }
        }
        if let (Some(blend), Some(from)) = (&mut self.blend, cfg.blend_from_row)
            && ready
            && q.obs.row as u64 >= from
        {
            let at = issued_blend.context("missing blend forecast")?;
            blend.answer(at, changed, eligible);
        }
        if let Some(recent) = &mut self.recent {
            recent.answer(n, y, eligible, q.online, q.frequency)?;
        }
        if let Some(gaussian) = &mut self.gaussian {
            gaussian.answer(&q, y, eligible)?;
        }
        if let Some(model) = &mut self.model {
            model.partial_fit_one(&q.features, y).map_err(Error::msg)?;
        } else {
            self.model = Some(
                classifier(cfg.eta)
                    .partial_fit_one(&q.features, y, &[0, 1])
                    .map_err(Error::msg)?,
            );
        }
        self.positives += y;
        Ok(())
    }

    fn step(
        &mut self,
        cfg: &Policy,
        obs: Observation,
        gap: bool,
        change: f64,
        trace: &mut Trace,
        classify: impl FnOnce(&SgdClassifierFit, &[f64; 3]) -> sklearn_rust::Result<f64>,
    ) -> Result<()> {
        if let Some(q) = self.pending.take() {
            self.resolve(cfg, q, obs, gap, trace)?;
        }
        let features = [
            (obs.level / cfg.level_scale).clamp(-1., 1.),
            (change.abs() / cfg.change_scale).min(1.),
            f64::from(change != 0.),
        ];
        let (online, frequency) = self.predict(&features, classify)?;
        self.pending = Some(Question {
            obs,
            features,
            online,
            frequency,
            gaussian: self
                .gaussian
                .as_mut()
                .map(|g| g.predict(&features))
                .transpose()?,
        });
        Ok(())
    }
}

impl Experiment for Changes {
    fn columns(&self) -> impl Iterator<Item = &'static str> {
        const COLUMNS: &[&str] = &[
            "issue_row",
            "answer_row",
            "issued",
            "measured",
            "current",
            "observed",
            "answers",
            "changes",
            "online",
            "frequency",
            "status",
            "changed",
            "scored",
            "recent_answers",
            "recent_changes",
            "recent_bits",
            "recent",
        ];
        let count = if self.recent.is_some() {
            COLUMNS.len()
        } else {
            13
        };
        COLUMNS[..count]
            .iter()
            .copied()
            .chain(self.gaussian.is_some().then_some("gaussian"))
            .chain(self.blend.iter().flat_map(|_| blend::COLUMNS))
    }

    fn empty(cfg: &Policy) -> Result<Self> {
        Ok(Self {
            model: None,
            pending: None,
            positives: 0,
            skipped: Skips::default(),
            later_skipped: Skips::default(),
            scores: [Scores::new()?, Scores::new()?, Scores::new()?],
            recent: cfg.recent.then(Recent::new).transpose()?,
            gaussian: cfg.gaussian.then(Gaussian::new).transpose()?.map(Box::new),
            blend: cfg.blend_from_row.map(|_| Blend::default()),
        })
    }

    fn latest(&self) -> Option<Observation> {
        self.pending.as_ref().map(|q| q.obs)
    }

    fn observe(
        &mut self,
        cfg: &Policy,
        obs: Observation,
        gap: bool,
        change: f64,
        trace: &mut Trace,
    ) -> Result<()> {
        self.step(cfg, obs, gap, change, trace, probability)
    }

    fn check(&self, cfg: &Policy) -> Result<()> {
        let q = self.pending.as_ref().context("missing change forecast")?;
        // The optional comparison is present even before its first label.
        // Its presence and the pending scalar are both covered by the checksum.
        ensure!(
            self.gaussian.is_some() == cfg.gaussian && q.gaussian.is_some() == cfg.gaussian,
            "inconsistent Gaussian settings"
        );
        let obs = q.obs;
        let n = self.updates();
        ensure!(
            n.checked_add(self.skipped.gap)
                .and_then(|v| v.checked_add(self.skipped.nonpositive_lead))
                .and_then(|v| v.checked_add(1))
                == Some(obs.row)
                && self.positives <= n
                && (cfg.issued.is_some() || self.skipped.nonpositive_lead == 0)
                && (cfg.max_gap.is_some() || cfg.interval.is_some() || self.skipped.gap == 0),
            "inconsistent change history"
        );
        let [level, magnitude, any] = q.features;
        ensure!(
            obs.measured.is_some() == cfg.time.is_some()
                && obs.issued.is_some() == cfg.issued.is_some()
                && obs.issued.zip(obs.measured).is_none_or(|(at, t)| at >= t)
                && level == (obs.level / cfg.level_scale).clamp(-1., 1.)
                && (0.0..=1.).contains(&magnitude)
                && ((any == 0. && magnitude == 0.) || (obs.row > 1 && any == 1.)),
            "inconsistent change forecast input"
        );
        if let Some(m) = &self.model {
            ensure!(
                m.config() == &classifier(cfg.eta)
                    && m.classes() == [0, 1]
                    && m.stop_reason() == SolverStop::PartialFit
                    && m.n_iter() == 1,
                "inconsistent change classifier"
            );
        }
        let (online, frequency) = self.predict(&q.features, probability)?;
        // The sigmoid may differ by a few ulps on another platform.
        ensure!(
            frequency == q.frequency
                && (0.0..=1.).contains(&q.online)
                && (online - q.online).abs() <= 8. * f64::EPSILON,
            "inconsistent pending probabilities"
        );
        let before = self.before(cfg, obs.row)?;
        let scored = n.saturating_sub(before.max(cfg.warmup as usize));
        let positives = self.scores[0].labels.support(1);
        ensure!(
            positives <= scored
                && positives <= self.positives
                && self.positives - positives <= n - scored,
            "inconsistent scored changes"
        );
        for method in &self.scores {
            method.check(scored, positives)?;
        }
        ensure!(
            self.recent.is_some() == cfg.recent,
            "inconsistent recent settings"
        );
        if let Some(recent) = &self.recent {
            recent.check(n, self.positives, scored, positives)?;
        }
        if let Some(gaussian) = &self.gaussian {
            gaussian.check(q, n, self.positives, &self.scores, self.recent.as_ref())?;
        }
        ensure!(
            self.blend.is_some() == cfg.blend_from_row.is_some(),
            "inconsistent blend settings"
        );
        if let Some(blend) = &self.blend {
            blend.check(cfg, self, obs.row)?;
        }
        let zero = &self.scores[2];
        if scored > 0 {
            let bin = zero.probabilities.bins().next().unwrap();
            ensure!(
                zero.labels.predicted_count(1) == 0
                    && bin.count == scored
                    && bin.mean_prediction == Some(0.)
                    && zero.probabilities.brier_score_loss().map_err(Error::msg)?
                        == positives as f64 / scored as f64,
                "inconsistent no-change baseline"
            );
        }
        Ok(())
    }

    fn report(&self, cfg: &Policy) -> Result<Value> {
        let q = self.pending.as_ref().context("CSV has no data rows")?;
        let rows = q.obs.row;
        let n = self.updates();
        let before = self.before(cfg, rows)?;
        let warm = cfg.warmup as usize;
        let scored = self.scores[0].labels.count();
        let positives = self.scores[0].labels.support(1);
        let mut scores = Value::Null;
        if scored > 0 {
            // Both losses use the same denominator, with compensated sums.
            let loss = |i: usize| {
                self.scores[i]
                    .probabilities
                    .brier_score_loss()
                    .map_err(Error::msg)
            };
            scores = json!({
                "changes": positives, "prevalence": positives as f64 / scored as f64,
                "mean_brier_delta": loss(0)? - loss(1)?,
            });
            for (key, method) in METHODS.into_iter().zip(&self.scores) {
                scores[key] = method.report()?;
            }
        }
        let mut report = json!({
            "target": cfg.target, "time": cfg.time, "issued": cfg.issued,
            "max_gap": cfg.max_gap, "interval": cfg.interval, "score_from_row": cfg.score_from_row,
            "level_scale": cfg.level_scale, "change_scale": cfg.change_scale,
            "eta": cfg.eta, "warmup_updates": cfg.warmup, "rows": rows,
            "updates": n, "scored": scored, "pending": 1, "warmup": n.min(warm),
            "training_only": before.saturating_sub(warm), "discarded": self.skipped.gap,
            "nonpositive_lead": self.skipped.nonpositive_lead,
            "later": {
                "issued": (rows as u64).saturating_sub(cfg.score_from_row - 1),
                "pending": usize::from(rows as u64 >= cfg.score_from_row),
                "gap": self.later_skipped.gap, "nonpositive_lead": self.later_skipped.nonpositive_lead,
                "warmup": n.min(warm) - before.min(warm), "scored": scored,
            },
            "scores": scores,
            "latest": {
                "issue_row": rows, "issued": q.obs.issued, "current": q.obs.level,
                "answers": n, "changes": self.positives, "online": q.online, "frequency": q.frequency,
            }
        });
        if let Some(recent) = &self.recent {
            recent.extend_report(n, &mut report)?;
        }
        if let Some(gaussian) = &self.gaussian {
            report["latest"]["gaussian"] = json!(q.gaussian);
            report["gaussian"] = json!({"scores": gaussian.scores(&self.scores)?});
        }
        if let Some(blend) = &self.blend {
            self.blend_at_issue(q)
                .context("missing blend forecast")?
                .extend_latest(&mut report["latest"]);
            report["blend"] = json!({
                "from_row": cfg.blend_from_row, "scores": blend.scores(scored, positives),
            });
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cross_check_pending_forecast_counts_and_clocks_before_publication() -> Result<()> {
        let cfg = Policy {
            target: "x".into(),
            level_scale: 6.,
            change_scale: 1.,
            steps: 1,
            lead: vec![],
            score_from_row: 4,
            warmup: 1,
            eta: 0.05,
            time: Some("t".into()),
            issued: Some("at".into()),
            max_gap: Some(10),
            interval: None,
            bands: false,
            recent: false,
            gaussian: false,
            blend_from_row: None,
        };
        let mut state = Changes::empty(&cfg)?;
        for row in 1..=7 {
            let clock = Some(row as i64);
            let obs = Observation {
                row,
                measured: clock,
                issued: clock,
                level: row as f64,
            };
            state.observe(&cfg, obs, false, f64::from(row > 1), &mut None)?;
        }
        state.check(&cfg)?;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("invalid");
        let saved = serde_json::to_vec(&state)?;
        let edits: [fn(&mut Changes); 9] = [
            |s| s.pending.as_mut().unwrap().features[0] = 0.1,
            |s| s.pending.as_mut().unwrap().obs.issued = Some(2),
            |s| s.pending.as_mut().unwrap().online = 0.1,
            |s| s.pending.as_mut().unwrap().frequency = 0.1,
            |s| s.pending.as_mut().unwrap().obs.row = 0,
            |s| s.skipped.gap = usize::MAX,
            |s| s.later_skipped.nonpositive_lead = 1,
            |s| s.scores.swap(1, 2),
            |s| s.scores[1].labels = Default::default(),
        ];
        for edit in edits {
            let mut s = serde_json::from_slice(&saved)?;
            edit(&mut s);
            let policy = serde_json::from_slice(&serde_json::to_vec(&cfg)?)?;
            // save() computes a fresh checksum before rereading the file.
            assert!(super::super::checkpoint::save(&path, policy, s).is_err());
            assert!(!path.exists());
        }
        Ok(())
    }

    #[test]
    fn matching_marginals_cannot_hide_impossible_hits() -> Result<()> {
        let mut scores = Scores::new()?;
        scores.record(1, 0.95)?;
        scores.record(0, 0.05)?;
        scores.check(2, 1)?;
        // Keep one actual and one predicted change, but move the hit
        // to the low bin: these two decisions cannot match the probabilities.
        scores.labels = ClassificationStats::default();
        scores.labels.partial_fit_one(1, 0).map_err(Error::msg)?;
        scores.labels.partial_fit_one(0, 1).map_err(Error::msg)?;
        assert!(scores.check(2, 1).is_err());
        Ok(())
    }
}
