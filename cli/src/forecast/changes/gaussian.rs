//! Score the prediction saved at issue, then train on that question's features.
use super::{Question, Recent, Scores};
use anyhow::{Context, Error, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sklearn_rust::{
    metrics::native::{BinaryCalibration, BinaryLogLoss},
    naive_bayes::GaussianNB,
};

const LOW: f64 = 0.05;

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Loss {
    log: BinaryLogLoss,
    confident_errors: usize,
}

impl Loss {
    fn record(&mut self, y: usize, p: f64) -> Result<()> {
        self.log.partial_fit_one(y, p).map_err(Error::msg)?;
        // Compare p directly: 1 - 0.95 rounds to slightly more than 0.05.
        self.confident_errors += usize::from(if y == 1 { p <= LOW } else { p >= 1. - LOW });
        Ok(())
    }

    fn check(&self, probabilities: &BinaryCalibration) -> Result<()> {
        let n = probabilities.count();
        // In the five-bin baseline summaries only changes in the first bin
        // and repeats in the last bin can be confident errors. With one
        // Gaussian bin this reduces to the total number of scores.
        let possible_errors = probabilities.class_counts().next().unwrap()[1]
            + probabilities.class_counts().last().unwrap()[0];
        ensure!(
            self.log.count() == n && self.confident_errors <= possible_errors,
            "inconsistent Gaussian comparison counts"
        );
        if n > 0 {
            // Every confident error costs at least the threshold; all other
            // losses cost at most that much. Allow rounding at the endpoints.
            let fraction = self.confident_errors as f64 / n as f64;
            let possible = |mean: f64, threshold: f64, max: f64| {
                let slack = 8. * f64::EPSILON * max;
                mean >= fraction * threshold - slack
                    && mean <= threshold + fraction * (max - threshold) + slack
            };
            ensure!(
                possible(
                    probabilities.brier_score_loss().map_err(Error::msg)?,
                    (1. - LOW).powi(2),
                    1.
                ) && possible(
                    self.log.log_loss().map_err(Error::msg)?,
                    -LOW.ln(),
                    -f64::EPSILON.ln()
                ),
                "inconsistent confident errors"
            );
        }
        Ok(())
    }

    fn report(&self, probabilities: &BinaryCalibration) -> Result<Value> {
        Ok(json!({
            "brier": probabilities.brier_score_loss().map_err(Error::msg)?,
            "log_loss": self.log.log_loss().map_err(Error::msg)?,
            "confident_errors": self.confident_errors,
        }))
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Gaussian {
    model: Option<GaussianNB>,
    #[serde(skip)]
    out: [f64; 2],
    probability: BinaryCalibration,
    losses: [Loss; 3],
    brier_delta: f64,
}

fn predict(model: Option<&GaussianNB>, x: &[f64; 3], out: &mut [f64; 2]) -> Result<f64> {
    let Some(model) = model else { return Ok(0.5) };
    let changes = model.class_count(1);
    if changes == 0 || changes == model.count() {
        return Ok(f64::from(changes > 0));
    }
    model.predict_proba_one_into(x, out).map_err(Error::msg)?;
    Ok(out[1])
}

impl Gaussian {
    pub(super) fn new() -> Result<Self> {
        Ok(Self {
            model: None,
            out: [0.; 2],
            probability: BinaryCalibration::new(1).map_err(Error::msg)?,
            losses: Default::default(),
            brier_delta: 0.,
        })
    }

    pub(super) fn predict(&mut self, x: &[f64; 3]) -> Result<f64> {
        predict(self.model.as_ref(), x, &mut self.out)
    }

    pub(super) fn brier(&self) -> Result<f64> {
        self.probability.brier_score_loss().map_err(Error::msg)
    }

    pub(super) fn answer(&mut self, q: &Question, y: usize, scored: bool) -> Result<()> {
        if scored {
            let p = q.gaussian.context("missing Gaussian probability")?;
            self.probability.partial_fit_one(y, p).map_err(Error::msg)?;
            for (loss, value) in self.losses.iter_mut().zip([p, q.frequency, q.online]) {
                loss.record(y, value)?;
            }
            // Match replay's sum of paired differences, including its rounding order.
            self.brier_delta += (p - y as f64).powi(2) - (q.frequency - y as f64).powi(2);
        }
        if let Some(m) = &mut self.model {
            m.partial_fit_one(&q.features, y).map_err(Error::msg)?;
        } else {
            self.model = Some(GaussianNB::fit_one(&q.features, y).map_err(Error::msg)?);
        }
        Ok(())
    }

    pub(super) fn check(
        &self,
        q: &Question,
        answers: usize,
        changes: usize,
        [online, frequency, _]: &[Scores; 3],
        recent: Option<&Recent>,
    ) -> Result<()> {
        ensure!(
            self.model.as_ref().map_or(0, GaussianNB::count) == answers
                && self.model.as_ref().is_none_or(|m| {
                    m.n_features() == q.features.len()
                        && m.class_count(0) == answers - changes
                        && m.class_count(1) == changes
                }),
            "inconsistent Gaussian classifier"
        );
        let p = q.gaussian.context("missing Gaussian probability")?;
        let expected = predict(self.model.as_ref(), &q.features, &mut [0.; 2])?;
        // Only the two-class likelihood depends on platform math functions.
        let tolerance = if changes > 0 && changes < answers {
            8. * f64::EPSILON
        } else {
            0.
        };
        ensure!(
            (0.0..=1.).contains(&p) && (p - expected).abs() <= tolerance,
            "inconsistent pending Gaussian probability"
        );
        let n = online.labels.count();
        let positives = online.labels.support(1);
        ensure!(
            self.probability.count() == n
                && self
                    .probability
                    .class_counts()
                    .eq([[n - positives, positives]]),
            "inconsistent Gaussian scores"
        );
        let [gaussian, full, sgd] = &self.losses;
        gaussian.check(&self.probability)?;
        full.check(&frequency.probabilities)?;
        sgd.check(&online.probabilities)?;
        if let Some(recent) = recent {
            ensure!(
                recent.baseline_losses() == [full.log, sgd.log],
                "inconsistent shared comparison losses"
            );
        }
        // The paired sum is uncompensated; the two separate Brier sums are
        // compensated. Bound their disagreement by linear rounding error.
        let n = n as f64;
        ensure!(self.brier_delta.abs() <= n, "invalid Gaussian Brier delta");
        if n > 0. {
            let delta = self.brier()?
                - frequency
                    .probabilities
                    .brier_score_loss()
                    .map_err(Error::msg)?;
            ensure!(
                (self.brier_delta / n - delta).abs() <= (n + 4.) * f64::EPSILON,
                "inconsistent Gaussian Brier delta"
            );
        }
        Ok(())
    }

    pub(super) fn scores(&self, [online, frequency, _]: &[Scores; 3]) -> Result<Value> {
        let n = self.probability.count();
        if n == 0 {
            return Ok(Value::Null);
        }
        let [gaussian, full, sgd] = &self.losses;
        Ok(json!({
            "changes": online.labels.support(1),
            "mean_brier_delta": self.brier_delta / n as f64,
            "gaussian": gaussian.report(&self.probability)?,
            "frequency": full.report(&frequency.probabilities)?,
            "online": sgd.report(&online.probabilities)?,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::super::Changes;
    use super::*;
    use crate::forecast::{Experiment, Observation, Policy, checkpoint};

    #[test]
    fn confident_errors_include_both_endpoints_and_exclude_their_neighbors() -> Result<()> {
        let mut loss = Loss::default();
        for (y, p) in [(1, LOW.next_up()), (0, (1. - LOW).next_down())] {
            loss.record(y, p)?;
        }
        assert_eq!(loss.confident_errors, 0);
        loss.record(1, LOW)?;
        loss.record(0, 1. - LOW)?;
        assert_eq!(loss.confident_errors, 2);
        Ok(())
    }

    #[test]
    fn reject_impossible_models_forecasts_and_scores_even_with_a_fresh_checksum() -> Result<()> {
        let policy = || Policy {
            target: "v".into(),
            level_scale: 10.,
            change_scale: 2.,
            steps: 1,
            lead: vec![],
            score_from_row: 1,
            warmup: 1,
            eta: 0.05,
            time: None,
            issued: None,
            max_gap: None,
            interval: None,
            bands: false,
            recent: true,
            gaussian: true,
            blend_from_row: None,
        };
        let cfg = policy();
        let mut state = Changes::empty(&cfg)?;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("bad");
        for row in 1..=4 {
            let level = f64::from(row == 4);
            let obs = Observation {
                row,
                measured: None,
                issued: None,
                level,
            };
            state.observe(&cfg, obs, false, level, &mut None)?;
            state.check(&cfg)?;
            if row == 3 {
                // A single-class shortcut must not hide an invalid feature width.
                let mut wrong: Changes = serde_json::from_slice(&serde_json::to_vec(&state)?)?;
                let mut model = GaussianNB::fit_one(&[0.], 0).unwrap();
                model.partial_fit_one(&[0.], 0).unwrap();
                wrong.gaussian.as_mut().unwrap().model = Some(model);
                assert!(checkpoint::save(&path, policy(), wrong).is_err());
                assert!(!path.exists());
            }
        }
        let saved = serde_json::to_vec(&state)?;
        type Edit = fn(&mut Changes);
        let edits: &[Edit] = &[
            |s| s.gaussian = None,
            |s| s.pending.as_mut().unwrap().gaussian = None,
            |s| s.pending.as_mut().unwrap().gaussian = Some(0.25),
            |s| s.gaussian.as_mut().unwrap().model = None,
            |s| {
                s.gaussian.as_mut().unwrap().model = Some(GaussianNB::fit_one(&[0.; 3], 0).unwrap())
            },
            |s| {
                // Same width, label set and total; reverse the two label counts
                // and supply the prediction of the replacement model.
                let mut m = GaussianNB::fit_one(&[0.; 3], 1).unwrap();
                m.partial_fit_one(&[0.; 3], 1).unwrap();
                m.partial_fit_one(&[0.; 3], 0).unwrap();
                let g = s.gaussian.as_mut().unwrap();
                g.model = Some(m);
                let q = s.pending.as_mut().unwrap();
                q.gaussian = Some(g.predict(&q.features).unwrap());
            },
            |s| s.gaussian.as_mut().unwrap().probability = BinaryCalibration::new(1).unwrap(),
            |s| {
                let mut other = BinaryCalibration::new(1).unwrap();
                other.partial_fit_one(0, 1.).unwrap();
                other.partial_fit_one(0, 0.).unwrap();
                s.gaussian.as_mut().unwrap().probability = other;
            },
            |s| s.gaussian.as_mut().unwrap().losses[0].confident_errors = 0,
            |s| s.gaussian.as_mut().unwrap().losses[1].confident_errors = usize::MAX,
            |s| s.gaussian.as_mut().unwrap().losses[2].log = BinaryLogLoss::new(),
            |s| s.gaussian.as_mut().unwrap().losses.swap(1, 2),
            |s| s.gaussian.as_mut().unwrap().brier_delta += 0.1,
        ];
        for (i, edit) in edits.iter().enumerate() {
            let mut s = serde_json::from_slice(&saved)?;
            edit(&mut s);
            assert!(checkpoint::save(&path, policy(), s).is_err(), "edit {i}");
            assert!(!path.exists());
        }
        Ok(())
    }
}
