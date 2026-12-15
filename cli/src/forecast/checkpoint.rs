//! A model checkpoint alone would lose the inputs and predictions of
//! outstanding questions. Save the queue and the score summaries with it.
use super::{Experiment, Forecasts, MAX_PENDING, Policy, RegressionMetric, SgdRegressorFit};
use anyhow::{Context, Error, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{Read, Write},
    path::Path,
};
use tempfile::NamedTempFile;

const VERSION: u32 = 1;
const LIMIT: u64 = 4 * 1024 * 1024;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Checkpoint<S> {
    version: u32,
    policy: Policy,
    state: S,
    sha256: String,
}

fn checksum(policy: &Policy, state: &impl Serialize) -> Result<String> {
    let data = serde_json::to_vec(&(VERSION, policy, state))?;
    Ok(Sha256::digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

pub(super) fn check(cfg: &Policy, s: &Forecasts) -> Result<()> {
    let last = s.pending.back().context("missing latest forecast")?;
    let steps = cfg.lead.is_empty();
    let n = s.pending.len();
    let updates = s.updates();
    let scored = s.errors[0].count();
    let warm = cfg.warmup as usize;
    let rows = [updates, n, s.discarded, s.expired, s.nonpositive_lead]
        .into_iter()
        .try_fold(0usize, usize::checked_add);
    ensure!(
        rows == Some(last.row)
            && n <= MAX_PENDING
            && (if steps {
                n <= cfg.steps as usize && s.expired == 0
            } else {
                s.nonpositive_lead == 0
            })
            && (cfg.issued.is_some() || s.nonpositive_lead == 0)
            && (cfg.interval.is_some() || cfg.max_gap.is_some() || s.discarded == 0)
            && scored
                .checked_add(s.training_only)
                .is_some_and(|total| total <= updates.saturating_sub(warm))
            && (s.training_only as u64) < cfg.score_from_row
            && scored as u64 <= (last.row as u64).saturating_sub(cfg.score_from_row - 1)
            && s.distinct_answers <= scored
            && (s.distinct_answers == 0) == (scored == 0)
            && (!steps || s.distinct_answers == scored),
        "inconsistent forecast counts"
    );
    for stats in &s.errors {
        ensure!(
            stats.count() == scored
                && stats.weight_sum() == scored as f64
                && (scored == 0
                    || stats
                        .raw_values(RegressionMetric::Mae, true)
                        .map_err(Error::msg)?
                        .len()
                        == 1),
            "inconsistent forecast scores"
        );
    }
    let valid = |m: &SgdRegressorFit| m.config() == &cfg.learner() && m.coef.len() == 2;
    ensure!(
        s.model.as_ref().is_none_or(valid)
            && s.frozen.is_some() == (updates >= warm)
            && last.frozen.is_some() == s.frozen.is_some()
            && s.frozen
                .as_ref()
                .is_none_or(|m| valid(m) && m.samples_seen() == warm),
        "inconsistent forecast models"
    );
    // Issued rows still waiting are a contiguous suffix. A gap would
    // have cleared all older questions before issuing the new forecast.
    for (i, p) in s.pending.iter().enumerate() {
        ensure!(
            p.row == last.row - (n - 1 - i)
                && p.measured.is_some() == cfg.time.is_some()
                && p.issued.is_some() == cfg.issued.is_some()
                && p.issued.zip(p.measured).is_none_or(|(at, t)| at >= t)
                && p.features[0] == (p.persistence / cfg.level_scale).clamp(-1., 1.)
                && (-1.0..=1.).contains(&p.features[1]),
            "invalid pending forecast"
        );
        if i > 0 {
            let prev = &s.pending[i - 1];
            ensure!(
                p.issued >= prev.issued
                    && p.measured
                        .zip(prev.measured)
                        .is_none_or(|(t, old)| t > old && !cfg.gap(t.abs_diff(old)))
                    && (prev.frozen.is_none() || p.frozen.is_some())
                    && p.features[1]
                        == ((p.persistence - prev.persistence) / cfg.change_scale).clamp(-1., 1.),
                "inconsistent pending history"
            );
        }
        if let Some(min) = cfg.lead.first() {
            let (t, at) = last
                .measured
                .zip(p.issued)
                .context("missing forecast clocks")?;
            let lead = i128::from(t) - i128::from(at);
            ensure!(lead < i128::from(*min), "pending forecast already due");
        }
        let predict = |m: &SgdRegressorFit| -> Result<f64> {
            Ok(p.persistence + m.predict_one(&p.features).map_err(Error::msg)?)
        };
        if let Some(frozen) = p.frozen {
            let model = s.frozen.as_ref().context("unexpected frozen prediction")?;
            ensure!(predict(model)? == frozen, "wrong frozen prediction");
        }
        if p.row == last.row {
            ensure!(
                s.model.as_ref().map_or(Ok(p.persistence), predict)? == p.online,
                "wrong latest forecast"
            );
        }
    }
    ensure!(
        s.bands.is_some() == cfg.bands && s.pending.iter().all(|p| p.bands.is_some() == cfg.bands),
        "inconsistent band settings"
    );
    if let Some(bands) = &s.bands {
        bands.check(cfg, s)?;
    }
    Ok(())
}

pub(super) fn load<S: Experiment>(path: &Path, cfg: &Policy) -> Result<S> {
    let mut bytes = Vec::new();
    File::open(path)?.take(LIMIT + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= LIMIT,
        "forecast checkpoint exceeds 4 MiB"
    );
    let saved: Checkpoint<S> =
        serde_json::from_slice(&bytes).context("invalid forecast checkpoint")?;
    ensure!(
        saved.version == VERSION,
        "unsupported forecast checkpoint version"
    );
    ensure!(
        saved.sha256 == checksum(&saved.policy, &saved.state)?,
        "forecast checkpoint SHA-256 mismatch"
    );
    ensure!(
        &saved.policy == cfg,
        "forecast settings differ from the checkpoint"
    );
    saved.state.check(cfg)?;
    Ok(saved.state)
}

pub(super) fn save<S: Experiment>(path: &Path, policy: Policy, state: S) -> Result<()> {
    let saved = Checkpoint {
        version: VERSION,
        sha256: checksum(&policy, &state)?,
        policy,
        state,
    };
    let mut tmp = NamedTempFile::new_in(path.parent().unwrap_or(Path::new(".")))?;
    tmp.write_all(&serde_json::to_vec(&saved)?)?;
    tmp.as_file().sync_all()?;
    // Check the actual bytes with the reader before making the file visible.
    load::<S>(tmp.path(), &saved.policy)?;
    tmp.persist_noclobber(path)?;
    Ok(())
}

#[test]
fn structurally_invalid_state_fails_even_with_a_fresh_checksum() -> Result<()> {
    let cfg = Policy {
        target: "v".into(),
        level_scale: 10.,
        change_scale: 2.,
        steps: 1,
        lead: vec![3, 4],
        score_from_row: 1,
        warmup: 1,
        eta: 0.05,
        time: Some("t".into()),
        issued: Some("at".into()),
        max_gap: Some(5),
        interval: None,
        bands: false,
        recent: false,
        gaussian: false,
        blend_from_row: None,
    };
    let mut s = Forecasts::default();
    for row in 1..=7 {
        let t = Some(row as i64);
        s.resolve(&cfg, row, t, row as f64, &mut None)?;
        s.issue(&cfg, row, row as f64, f64::from(row > 1), t, t)?;
    }
    check(&cfg, &s)?;
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("bad.json");
    let bytes = serde_json::to_vec(&s)?;
    type Edit = fn(&mut Forecasts);
    let edits: [Edit; 7] = [
        |s| s.discarded = usize::MAX,
        |s| s.pending[1].issued = Some(9),
        |s| s.pending[2].measured = None,
        |s| s.pending[0].row += 1,
        |s| s.pending[0].frozen = Some(-1.),
        |s| s.pending[2].online += 1.,
        |s| s.errors[1] = Default::default(),
    ];
    for edit in edits {
        let mut changed = serde_json::from_slice(&bytes)?;
        edit(&mut changed);
        let policy = serde_json::from_slice(&serde_json::to_vec(&cfg)?)?;
        assert!(save(&path, policy, changed).is_err());
        assert!(!path.exists());
    }
    Ok(())
}
