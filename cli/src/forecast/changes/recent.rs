//! The one open question and the history have the same clock: neither
//! changes between issuing it and resolving it. Only answers advance it.
use anyhow::{Context, Error, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sklearn_rust::metrics::native::{BinaryCalibration, BinaryLogLoss, DiscreteBinaryRanking};

const WINDOW: usize = u32::BITS as usize;
const FULL: usize = WINDOW + 1;
const MIXED: usize = (WINDOW + 2) * (WINDOW + 2);

// Once the denominator is fixed, k alone determines the rank. Otherwise
// distinct fractions differ by at least 1/(34*34). Integer division at
// that scale preserves every order and tie (Streaming.fraction_level_lt).
fn level(levels: usize, n: usize, k: usize) -> usize {
    if levels == FULL {
        k
    } else {
        MIXED * (k + 1) / (n + 2)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Recent {
    bits: u32,
    probability: BinaryCalibration,
    losses: [BinaryLogLoss; 3],
    ranking: Option<DiscreteBinaryRanking>,
}

impl Recent {
    pub(super) fn new() -> Result<Self> {
        Ok(Self {
            bits: 0,
            probability: BinaryCalibration::new(1).map_err(Error::msg)?,
            losses: Default::default(),
            ranking: None,
        })
    }

    pub(super) fn at_issue(&self, answers: usize) -> (usize, usize, u32, f64) {
        let n = answers.min(WINDOW);
        let k = self.bits.count_ones() as usize;
        (n, k, self.bits, (k + 1) as f64 / (n + 2) as f64)
    }

    pub(super) fn baseline_losses(&self) -> [BinaryLogLoss; 2] {
        let [_, frequency, online] = self.losses;
        [frequency, online]
    }

    pub(super) fn brier(&self) -> Result<f64> {
        self.probability.brier_score_loss().map_err(Error::msg)
    }

    pub(super) fn answer(
        &mut self,
        answers: usize,
        y: usize,
        scored: bool,
        online: f64,
        frequency: f64,
    ) -> Result<()> {
        if scored {
            let (n, k, _, p) = self.at_issue(answers);
            // Keep the same alphabet for the whole scoring period, including
            // after a restart and after the first answers leave the window.
            let ranking = match &mut self.ranking {
                Some(r) => r,
                None => {
                    let size = if n == WINDOW { FULL } else { MIXED };
                    self.ranking
                        .insert(DiscreteBinaryRanking::new(size).map_err(Error::msg)?)
                }
            };
            let index = level(ranking.class_counts().len(), n, k);
            ranking.partial_fit_one(y, index).map_err(Error::msg)?;
            self.probability.partial_fit_one(y, p).map_err(Error::msg)?;
            for (loss, value) in self.losses.iter_mut().zip([p, frequency, online]) {
                loss.partial_fit_one(y, value).map_err(Error::msg)?;
            }
        }
        self.bits = (self.bits << 1) | y as u32;
        Ok(())
    }

    pub(super) fn check(
        &self,
        answers: usize,
        changes: usize,
        scored: usize,
        positives: usize,
    ) -> Result<()> {
        let (n, k, bits, _) = self.at_issue(answers);
        ensure!(
            (n == WINDOW || bits >> n == 0) && k <= changes && changes - k <= answers - n,
            "inconsistent recent answers"
        );
        // The last min(scored, 32) bits also belong to the scored suffix.
        let common = scored.min(WINDOW);
        let mask = u32::MAX.checked_shr((WINDOW - common) as u32).unwrap_or(0);
        let shared = (bits & mask).count_ones() as usize;
        ensure!(
            shared <= positives
                && positives - shared <= scored - common
                && self.probability.count() == scored
                && self
                    .probability
                    .class_counts()
                    .eq([[scored - positives, positives]])
                && self.losses.iter().all(|loss| loss.count() == scored),
            "inconsistent recent scores"
        );
        let Some(ranking) = &self.ranking else {
            ensure!(scored == 0, "missing recent ranking");
            return Ok(());
        };
        // Once the cutoff and warm-up have passed, every eligible answer
        // scores. Thus the first scored question had answers - scored priors.
        let first = answers - scored;
        let levels = if first >= WINDOW { FULL } else { MIXED };
        ensure!(
            scored > 0
                && ranking.count() == scored
                && ranking.class_counts().len() == levels
                && ranking.class_counts().map(|c| c[1]).sum::<usize>() == positives,
            "inconsistent recent ranking"
        );
        if levels == MIXED {
            let mut possible = [false; MIXED];
            for prior in first..=(answers - 1).min(WINDOW) {
                for hits in 0..=prior {
                    possible[level(MIXED, prior, hits)] = true;
                }
            }
            ensure!(
                ranking
                    .class_counts()
                    .zip(possible)
                    .all(|(counts, ok)| ok || counts == [0, 0]),
                "unreachable recent score level"
            );
        }
        Ok(())
    }

    pub(super) fn extend_report(&self, answers: usize, report: &mut Value) -> Result<()> {
        let (n, k, bits, p) = self.at_issue(answers);
        let latest = &mut report["latest"];
        latest["recent_answers"] = json!(n);
        latest["recent_changes"] = json!(k);
        latest["recent_bits"] = json!(bits);
        latest["recent"] = json!(p);
        report["recent"] = json!({"window": WINDOW, "scores": null});
        if let Some(ranking) = &self.ranking {
            let brier = self.brier()?;
            let [recent, frequency, online] =
                self.losses.map(|loss| loss.log_loss().map_err(Error::msg));
            let scores = &report["scores"];
            let ap = (scores["changes"] != 0)
                .then(|| ranking.average_precision_score())
                .transpose()
                .map_err(Error::msg)?;
            let full = scores["frequency"]["brier"]
                .as_f64()
                .context("missing full-history Brier score")?;
            report["recent"]["scores"] = json!({
                "mean_brier_delta": brier - full,
                "recent": {"brier": brier, "log_loss": recent?, "average_precision": ap},
                "frequency": {"brier": full, "log_loss": frequency?},
                "online": {"brier": scores["online"]["brier"], "log_loss": online?},
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_smoothed_fraction_keeps_its_rank_and_ties() {
        let fractions: Vec<_> = (0..=WINDOW)
            .flat_map(|n| (0..=n).map(move |k| (k + 1, n + 2, level(MIXED, n, k))))
            .collect();
        for &(a, b, left) in &fractions {
            assert!(left < MIXED);
            for &(c, d, right) in &fractions {
                assert_eq!((a * d).cmp(&(c * b)), left.cmp(&right));
            }
        }
    }

    #[test]
    fn check_history_and_ranking_even_when_their_individual_counts_are_valid() -> Result<()> {
        let mut state = Recent::new()?;
        state.answer(0, 1, false, 0.5, 0.5)?;
        state.answer(1, 0, true, 0.6, 2. / 3.)?;
        state.check(2, 1, 1, 0)?;
        state.bits = 1; // valid total, but contradicts the one scored repeat
        assert!(state.check(2, 1, 1, 0).is_err());
        state.bits = 4;
        assert!(state.check(2, 1, 1, 0).is_err());
        state.bits = 2;
        let good = state.ranking.take().unwrap();
        assert!(state.check(2, 1, 1, 0).is_err());
        for (size, y, index) in [(FULL, 0, 1), (MIXED, 1, 770), (MIXED, 0, 0)] {
            let mut wrong = DiscreteBinaryRanking::new(size).unwrap();
            wrong.partial_fit_one(y, index).unwrap();
            state.ranking = Some(wrong);
            assert!(state.check(2, 1, 1, 0).is_err());
        }
        state.ranking = Some(good);
        state.losses[1] = BinaryLogLoss::new();
        assert!(state.check(2, 1, 1, 0).is_err());
        Ok(())
    }
}
