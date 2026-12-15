//! Freeze a band when issuing a question. Keep only the first two fixed
//! radii, the latest 19 errors for each predictor, and aggregate scores.
use super::{Forecasts, Issue, Policy};
use anyhow::{Context, Error, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sklearn_rust::metrics::native::RollingErrorRank;

const HISTORY: usize = 19;
const RANK: usize = 18;
const SCALE: f64 = 1e6;

// Match the replay's rounded errors. Store whole millionths so coverage,
// penalty sums and small differences between large totals survive restart.
fn units(error: f64) -> Result<u64> {
    ensure!(
        (0.0..u64::MAX as f64).contains(&error) && error.fract() == 0.,
        "invalid or oversized band error; rescale the series"
    );
    Ok(error as u64)
}

// Order throughout: online, persistence. Fixed radii never change once set.
type Radii = [u64; 2];

#[derive(Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct AtIssue {
    available: usize,
    rolling: Option<Radii>,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Totals {
    covered: usize,
    width: u128,
    score: u128,
}

impl Totals {
    fn add(&mut self, error: u64, radius: u64) -> Result<()> {
        let width = 2 * u128::from(radius);
        let score = width + 20 * u128::from(error.saturating_sub(radius));
        self.score = self
            .score
            .checked_add(score)
            .context("band score overflow")?;
        self.width += width;
        self.covered += usize::from(error <= radius);
        Ok(())
    }

    fn check(&self, n: usize) -> Result<()> {
        let misses = n
            .checked_sub(self.covered)
            .context("invalid band coverage")?;
        let penalty = self
            .score
            .checked_sub(self.width)
            .context("invalid band score")?;
        let max = u128::from(u64::MAX);
        ensure!(
            self.width.is_multiple_of(2)
                && self.width / 2 <= max * n as u128
                && penalty.is_multiple_of(20)
                && (misses as u128..=max * misses as u128).contains(&(penalty / 20)),
            "inconsistent interval score"
        );
        Ok(())
    }

    fn report(&self, divisor: f64) -> Value {
        json!({
            "covered": self.covered,
            "mean_width": self.width as f64 / divisor,
            "mean_score": self.score as f64 / divisor,
        })
    }
}

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Scores {
    fixed: Totals,
    rolling: Totals,
}

impl Scores {
    fn report(&self, n: usize) -> Value {
        if n == 0 {
            return Value::Null;
        }
        let divisor = SCALE * n as f64;
        let (a, b) = (self.fixed.score, self.rolling.score);
        let delta = a.abs_diff(b) as f64 / divisor;
        json!({
            "fixed": self.fixed.report(divisor),
            "rolling": self.rolling.report(divisor),
            "mean_score_delta": if b < a { -delta } else { delta },
        })
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Bands {
    recent: [RollingErrorRank; 2],
    fixed: Option<Radii>,
    scored: usize,
    scores: [Scores; 2],
}

impl Bands {
    pub(super) fn new() -> Result<Self> {
        let history = || RollingErrorRank::new(HISTORY, RANK).map_err(Error::msg);
        Ok(Self {
            recent: [history()?, history()?],
            fixed: None,
            scored: 0,
            scores: Default::default(),
        })
    }

    pub(super) fn snapshot(&self) -> AtIssue {
        let [online, last] = self.recent.each_ref().map(|h| h.value());
        AtIssue {
            available: self.recent[0].count(),
            rolling: online.zip(last).map(|(a, b)| [a as u64, b as u64]),
        }
    }

    pub(super) fn answer(&mut self, issue: &Issue, y: f64, include: bool) -> Result<()> {
        // Only forecasts with a frozen comparison enter the reference
        // timeline. Pre-cutoff answers still calibrate later predictions.
        if issue.frozen.is_none() {
            return Ok(());
        }
        let at = issue.bands.context("missing issued band")?;
        let error = |center: f64| units(((center - y).abs() * SCALE).round());
        let errors = [error(issue.online)?, error(issue.persistence)?];
        if include && let Some(rolling) = at.rolling {
            let fixed = self.fixed.context("missing fixed band")?;
            for (i, s) in self.scores.iter_mut().enumerate() {
                s.fixed.add(errors[i], fixed[i])?;
                s.rolling.add(errors[i], rolling[i])?;
            }
            self.scored += 1;
        }
        for (history, e) in self.recent.iter_mut().zip(errors) {
            history.partial_fit_one(e as f64).map_err(Error::msg)?;
        }
        if self.fixed.is_none() {
            self.fixed = self.snapshot().rolling;
        }
        Ok(())
    }

    pub(super) fn trace(&self, at: AtIssue, include: bool) -> impl Serialize {
        // The fixed radius may have become available while this question
        // was pending. Use neither width unless both were known at issue.
        let width = |i: usize| at.rolling.map(|r| 2. * r[i] as f64 / SCALE);
        let fixed = |i: usize| at.rolling.and(self.fixed).map(|r| 2. * r[i] as f64 / SCALE);
        (
            at.available,
            fixed(0),
            width(0),
            fixed(1),
            width(1),
            include && at.rolling.is_some(),
        )
    }

    pub(super) fn latest(&self) -> Value {
        let at = self.snapshot();
        let widths = |i: usize| {
            self.fixed.zip(at.rolling).map(|(f, r)| {
                json!({
                    "fixed_width": 2. * f[i] as f64 / SCALE,
                    "rolling_width": 2. * r[i] as f64 / SCALE,
                })
            })
        };
        json!({"available": at.available, "online": widths(0), "persistence": widths(1)})
    }

    pub(super) fn report(&self, shared: usize) -> Value {
        json!({
            "history": HISTORY, "rank": RANK, "nominal_percent": 90,
            "shared": shared, "scored": self.scored, "insufficient_history": shared - self.scored,
            "online": self.scores[0].report(self.scored),
            "persistence": self.scores[1].report(self.scored),
        })
    }

    pub(super) fn check(&self, cfg: &Policy, state: &Forecasts) -> Result<()> {
        let shared = state.errors[0].count();
        let total = shared
            .checked_add(state.training_only)
            .context("band count overflow")?;
        let missing = shared
            .checked_sub(self.scored)
            .context("too many scored bands")?;
        // At issue, at most steps-1 earlier questions still lack an answer.
        let unscored = |k: usize| k.saturating_sub(state.training_only).min(shared);
        let initial = HISTORY + cfg.steps as usize - 1;
        let uninterrupted = state.discarded == 0 && state.nonpositive_lead == 0;
        ensure!(
            cfg.lead.is_empty()
                && (unscored(HISTORY)..=unscored(initial)).contains(&missing)
                && (!uninterrupted || missing == unscored(initial))
                && self.fixed.is_some() == (total >= HISTORY),
            "inconsistent band counts"
        );
        for (i, history) in self.recent.iter().enumerate() {
            ensure!(
                history.window() == HISTORY
                    && history.rank() == RANK
                    && history.count() == total
                    && history.errors().all(|v| units(v).is_ok()),
                "invalid band history"
            );
            let scores = &self.scores[i];
            scores.fixed.check(self.scored)?;
            scores.rolling.check(self.scored)?;
            let fixed = self.fixed.map_or(0, |r| r[i]);
            ensure!(
                units(fixed as f64)? == fixed
                    && scores.fixed.width / 2 == u128::from(fixed) * self.scored as u128,
                "inconsistent fixed width"
            );
        }
        let mut prev: Option<AtIssue> = None;
        for p in &state.pending {
            let at = p.bands.context("missing pending band")?;
            // The earliest frozen issue is warmup + steps. Its answer
            // arrives steps rows later; skips can only delay that answer.
            let maximum = p
                .row
                .saturating_sub(cfg.warmup as usize)
                .saturating_sub(2 * cfg.steps as usize - 1);
            ensure!(
                at.available <= total
                    && at.available <= maximum
                    && (!uninterrupted || at.available == maximum)
                    && (at.available == 0 || p.frozen.is_some())
                    && at.rolling.is_some() == (at.available >= HISTORY)
                    && (at.available != HISTORY || at.rolling == self.fixed)
                    && at.rolling.is_none_or(|r| r.into_iter().all(|v| units(v as f64).ok() == Some(v)))
                    && prev.is_none_or(|a| a == at || a.available.checked_add(1) == Some(at.available)),
                "inconsistent pending band"
            );
            prev = Some(at);
        }
        ensure!(prev == Some(self.snapshot()), "incorrect latest band");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forecast::{Experiment, Observation, checkpoint};

    #[test]
    fn inconsistent_histories_and_widths_fail_even_with_a_fresh_checksum() -> Result<()> {
        let policy = || Policy {
            target: "v".into(),
            level_scale: 20.,
            change_scale: 2.,
            steps: 3,
            lead: vec![],
            score_from_row: 1,
            warmup: 1,
            eta: 0.05,
            time: None,
            issued: None,
            interval: None,
            max_gap: None,
            bands: true,
            recent: false,
            gaussian: false,
            blend_from_row: None,
        };
        let cfg = policy();
        let mut state = Forecasts::empty(&cfg)?;
        for row in 1..=40 {
            let obs = Observation {
                row,
                measured: None,
                issued: None,
                level: row as f64,
            };
            state.observe(&cfg, obs, false, f64::from(row > 1), &mut None)?;
        }
        state.check(&cfg)?;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("bad");
        let bytes = serde_json::to_vec(&state)?;
        let edits: [fn(&mut Forecasts); 10] = [
            |s| s.bands = None,
            |s| s.pending[0].bands = None,
            |s| s.pending[1].bands.as_mut().unwrap().available -= 1,
            |s| {
                s.pending[2]
                    .bands
                    .as_mut()
                    .unwrap()
                    .rolling
                    .as_mut()
                    .unwrap()[0] += 1
            },
            |s| {
                s.bands.as_mut().unwrap().recent[1]
                    .partial_fit_one(1.)
                    .unwrap()
            },
            |s| s.bands.as_mut().unwrap().scored += 1,
            |s| s.bands.as_mut().unwrap().fixed.as_mut().unwrap()[1] += 1,
            |s| s.bands.as_mut().unwrap().scores[0].fixed.covered = usize::MAX,
            |s| s.bands.as_mut().unwrap().scores[1].rolling.width += 1,
            |s| s.bands.as_mut().unwrap().scores[1].fixed.score += 1,
        ];
        for edit in edits {
            let mut changed = serde_json::from_slice(&bytes)?;
            edit(&mut changed);
            assert!(checkpoint::save(&path, policy(), changed).is_err());
            assert!(!path.exists());
        }
        Ok(())
    }
}
