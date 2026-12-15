//! Time the actual score, learn and issue loop, with CSV decoding and
//! checkpoint I/O outside the timer. Use the same short input as streams bench.
use super::*;
use crate::forecast::checkpoint;
use sha2::{Digest, Sha256};
use std::{fs, hint::black_box, time::Instant};

#[path = "../../../../examples/online_profile/mod.rs"]
mod online_profile;

fn owned(model: &SgdClassifierFit, x: &[f64; 3]) -> sklearn_rust::Result<f64> {
    Ok(model.predict_proba_one(x)?[1])
}

fn pass(
    cfg: &Policy,
    rows: &[Observation],
    classify: impl Fn(&SgdClassifierFit, &[f64; 3]) -> sklearn_rust::Result<f64>,
    mut inspect: impl FnMut(&Question),
) -> Result<Changes> {
    let mut state = Changes::empty(cfg)?;
    for &obs in rows {
        let prev = state.latest();
        let gap =
            prev.is_some_and(|p| cfg.gap(obs.measured.unwrap().abs_diff(p.measured.unwrap())));
        let change = prev.filter(|_| !gap).map_or(0., |p| obs.level - p.level);
        state.step(cfg, obs, gap, change, &mut None, &classify)?;
        inspect(state.pending.as_ref().unwrap());
    }
    Ok(state)
}

#[test]
#[ignore = "opt-in release timing, no performance threshold"]
fn profile_transport_probabilities() -> Result<()> {
    const PASSES: usize = 1024;
    let raw = include_str!("../../../../benchmarks/fixtures/streams.jsonl");
    let hash: String = Sha256::digest(raw)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(
        hash,
        "c318c0d076df2cf08153b3450b7cdf5c965a7afc1154c27ed9858a6d57bbc9d9"
    );
    let polls: Vec<Value> = raw
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    for (feed, level, change, scored) in [("traffic", 6000., 120., 23), ("bikes", 10000., 10., 41)]
    {
        let policy = || Policy {
            target: feed.into(),
            level_scale: level,
            change_scale: change,
            steps: 1,
            lead: vec![],
            score_from_row: 1,
            warmup: 12,
            eta: 0.05,
            time: Some("measured_ms".into()),
            issued: Some("issued_ms".into()),
            max_gap: Some(180000),
            interval: None,
            bands: false,
            recent: false,
            gaussian: false,
            blend_from_row: None,
        };
        let rows: Vec<_> = polls
            .iter()
            .filter(|p| p["feed"] == feed && !p["forecast"].is_null())
            .enumerate()
            .map(|(i, p)| Observation {
                row: i + 1,
                measured: Some(1000 * p["reading"]["Ok"]["event_s"].as_i64().unwrap()),
                issued: Some(p["forecast"]["issued_ms"].as_i64().unwrap()),
                level: p["reading"]["Ok"]["value"].as_f64().unwrap(),
            })
            .collect();
        let cfg = policy();
        let mut predictions = Vec::new();
        let a = pass(&cfg, &rows, owned, |q| predictions.push(q.online))?;
        let b = pass(&cfg, &rows, probability, |q| {
            assert_eq!(q.online, predictions[q.obs.row - 1])
        })?;
        assert_eq!(a.report(&cfg)?, b.report(&cfg)?);
        assert_eq!(b.scores[0].labels.count(), scored);
        let tmp = tempfile::tempdir()?;
        let save = |name: &str, state| -> Result<_> {
            let path = tmp.path().join(name);
            checkpoint::save(&path, policy(), state)?;
            Ok(fs::read(path)?)
        };
        let bytes = save("owned.json", a)?;
        assert_eq!(bytes, save("buffer.json", b)?);
        println!(
            "{feed} · {} accepted · {scored} scored · identical {}-byte checkpoint · {PASSES} passes per trial",
            rows.len(),
            bytes.len()
        );
        online_profile::paired("owned", "buffer", |reuse| {
            let start = Instant::now();
            for _ in 0..PASSES {
                let input = black_box(rows.as_slice());
                let result = if reuse {
                    pass(&cfg, input, probability, |_| {})
                } else {
                    pass(&cfg, input, owned, |_| {})
                };
                black_box(result.unwrap());
            }
            Ok(start.elapsed().as_secs_f64() * 1e9 / (rows.len() * PASSES) as f64)
        })
        .map_err(Error::msg)?;
    }
    Ok(())
}
