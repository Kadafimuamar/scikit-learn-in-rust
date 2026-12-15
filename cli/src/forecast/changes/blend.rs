//! Ridge on recent minus Gaussian, with the equal blend as the baseline.
use super::{Changes, Policy};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub(super) const COLUMNS: [&str; 4] = ["prior_updates", "recent_weight", "adaptive", "equal"];

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Blend {
    cross: f64,
    squares: f64,
    updates: usize,
    // Brier totals on the common scored suffix only.
    adaptive: f64,
    equal: f64,
    brier_delta: f64,
}

#[derive(Clone, Copy)]
pub(super) struct AtIssue {
    prior_updates: usize,
    recent_weight: f64,
    adaptive: f64,
    equal: f64,
    difference: f64,
}

impl AtIssue {
    pub(super) fn trace(self) -> impl Serialize {
        (
            self.prior_updates,
            self.recent_weight,
            self.adaptive,
            self.equal,
        )
    }

    pub(super) fn extend_latest(self, latest: &mut Value) {
        latest["prior_updates"] = json!(self.prior_updates);
        latest["recent_weight"] = json!(self.recent_weight);
        latest["adaptive"] = json!(self.adaptive);
        latest["equal"] = json!(self.equal);
    }
}

impl Blend {
    pub(super) fn at_issue(&self, recent: f64, gaussian: f64) -> AtIssue {
        // Unit penalty, no intercept. Clip only when predicting.
        let w = (0.5 + self.cross / (1. + self.squares)).clamp(0., 1.);
        AtIssue {
            prior_updates: self.updates,
            recent_weight: w,
            adaptive: w * recent + (1. - w) * gaussian,
            equal: (recent + gaussian) / 2.,
            difference: recent - gaussian,
        }
    }

    pub(super) fn answer(&mut self, at: AtIssue, changed: bool, scored: bool) {
        let y = f64::from(changed);
        if scored {
            let adaptive = (at.adaptive - y).powi(2);
            let equal = (at.equal - y).powi(2);
            self.adaptive += adaptive;
            self.equal += equal;
            // Replay sums paired differences before dividing.
            self.brier_delta += adaptive - equal;
        }
        let d = at.difference;
        self.cross += d * (y - at.equal);
        self.squares += d * d;
        self.updates += 1;
    }

    pub(super) fn check(&self, cfg: &Policy, state: &Changes, rows: usize) -> Result<()> {
        let from = cfg.blend_from_row.context("missing blend start")?;
        let recent = state.recent.as_ref().context("missing recent history")?;
        let gaussian = state
            .gaussian
            .as_ref()
            .context("missing Gaussian history")?;
        let answers = state.updates();
        let scored = state.scores[0].labels.count();
        let ready = answers.saturating_sub(cfg.warmup as usize);
        // Every scored answer trains the blend. Extra updates fit between
        // the two cutoffs; any omitted post-warmup answers precede `from`.
        let between = (rows as u64).min(cfg.score_from_row).saturating_sub(from);
        ensure!(
            (1..=cfg.score_from_row).contains(&from)
                && (scored..=ready).contains(&self.updates)
                && (self.updates - scored) as u64 <= between
                && (self.updates == ready || ((answers - self.updates) as u64) < from),
            "inconsistent blend updates"
        );

        let u = self.updates as f64;
        let n = scored as f64;
        // Each cross term is half the difference of the component losses.
        ensure!(
            (0.0..=u).contains(&self.squares)
                && self.cross.abs() <= u / 2.
                && self.cross.abs() <= (u * self.squares).sqrt(),
            "invalid blend statistics"
        );
        // The blend totals are ordinary running sums, unlike the compensated
        // component losses. Allow linear rounding error in their means.
        let slack = |k: f64| 4. * (k + 4.) * k * f64::EPSILON;
        let can_differ = self.updates > 1 && self.squares > 0.;
        ensure!(
            (0.0..=n).contains(&self.adaptive)
                && (0.0..=n).contains(&self.equal)
                && self.brier_delta.abs() <= n
                && (self.brier_delta - (self.adaptive - self.equal)).abs() <= slack(n)
                && (can_differ || (self.adaptive == self.equal && self.brier_delta == 0.)),
            "inconsistent blend scores"
        );
        if scored > 0 {
            let r = recent.brier()? * n;
            let g = gaussian.brier()? * n;
            // On scored rows the three losses recover both sums. Only the
            // training-only prefix can contribute anything beyond these.
            let squares = 2. * (r + g) - 4. * self.equal;
            let extra = (self.updates - scored) as f64;
            ensure!(
                (-slack(n)..=(r + g).min(n) + slack(n)).contains(&squares)
                    && (-slack(u)..=extra + slack(u)).contains(&(self.squares - squares))
                    && (self.cross - (g - r) / 2.).abs() <= extra / 2. + slack(u)
                    && self.adaptive <= r + g + slack(n),
                "inconsistent blend and component losses"
            );
        }
        Ok(())
    }

    pub(super) fn scores(&self, scored: usize, changes: usize) -> Value {
        if scored == 0 {
            return Value::Null;
        }
        let n = scored as f64;
        json!({
            "changes": changes, "adaptive": self.adaptive / n, "equal": self.equal / n,
            "mean_brier_delta": self.brier_delta / n,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forecast::{Experiment, Observation, checkpoint};

    #[test]
    fn clipping_keeps_the_sums_for_a_later_reversal() {
        let mut blend = Blend::default();
        for (r, g, weight) in [(0.25, 0., 1.), (0., 0.25, 0.5), (0., 0.25, 0.)] {
            for _ in 0..12 {
                blend.answer(blend.at_issue(r, g), true, false);
            }
            let at = blend.at_issue(1., 0.);
            assert_eq!(at.recent_weight, weight);
            assert_eq!(at.adaptive, weight);
        }
        assert!(blend.scores(0, 0).is_null());
    }

    #[test]
    fn reject_impossible_blends_even_with_a_fresh_checksum() -> Result<()> {
        let policy = || Policy {
            target: "v".into(),
            level_scale: 10.,
            change_scale: 2.,
            steps: 1,
            lead: vec![],
            score_from_row: 2,
            warmup: 1,
            eta: 0.05,
            time: None,
            issued: None,
            max_gap: None,
            interval: None,
            bands: false,
            recent: true,
            gaussian: true,
            blend_from_row: Some(2),
        };
        let cfg = policy();
        let mut state = Changes::empty(&cfg)?;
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
        }
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("bad");
        let saved = serde_json::to_vec(&state)?;
        let edits: &[fn(&mut Blend)] = &[
            |b| b.updates = usize::MAX,
            |b| b.updates -= 1,
            |b| b.squares = -1.,
            |b| b.cross = 0.,
            |b| b.squares += 0.01,
            |b| b.adaptive = 0.,
            |b| b.brier_delta = 0.,
            |b| {
                b.equal += 0.01;
                b.brier_delta -= 0.01;
            },
        ];
        for (i, edit) in edits.iter().enumerate() {
            let mut s: Changes = serde_json::from_slice(&saved)?;
            edit(s.blend.as_mut().unwrap());
            assert!(checkpoint::save(&path, policy(), s).is_err(), "edit {i}");
            assert!(!path.exists());
        }
        state.blend = None;
        assert!(checkpoint::save(&path, policy(), state).is_err());
        assert!(!path.exists());
        Ok(())
    }
}
