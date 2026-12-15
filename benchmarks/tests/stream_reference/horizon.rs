//! Check the SGDRegressor warning experiment by searching forward from each
//! issue instead of advancing the native queue. A future answer may train
//! scikit-learn only at its arrival, before making the next forecast.
use super::{Poll, Reference, close};
use pyo3::prelude::*;
use serde_json::Value;
use sklearn_rust::{Matrix, array};
use std::{collections::BTreeSet, fs, path::Path};

pub(super) fn check(py: Python<'_>, polls: &[Poll], path: &Path, published: bool) -> PyResult<()> {
    let report: Value = serde_json::from_slice(&fs::read(path)?).unwrap();
    let from = report["from_minute"].as_u64().unwrap() as u32;
    if published {
        assert_eq!(from, 240);
        assert_eq!(report["minutes"], 600);
    }
    assert_eq!(report["minimum_ms"], 300_000);
    assert_eq!(report["maximum_ms"], 390_000);
    assert_eq!(report["eta"], 0.05);
    assert_eq!(report["warmup_updates"], 12);
    for (feed, scale, delta) in [("traffic", 6000., 120.), ("bikes", 10000., 10.)] {
        // The enclosing reference test already checked each acceptance.
        let rows: Vec<_> = polls
            .iter()
            .filter(|p| p.feed == feed)
            .filter_map(|p| Some((p, p.reading.as_ref().ok()?, p.forecast.as_ref()?.issued_ms)))
            .collect();
        let saved = &report["feeds"][feed];
        let mut model = Reference::new(py, 0.05)?;
        let mut inputs: Vec<Matrix> = vec![];
        let mut train_at: Vec<Vec<usize>> = vec![vec![]; rows.len()];
        let mut distinct = BTreeSet::new();
        let mut errors = vec![];
        let mut all = [0_usize; 5];
        let mut later = [0_usize; 5];
        let mut recorded = saved["forecasts"].as_array().unwrap().iter();
        for (i, &(poll, r, issued)) in rows.iter().enumerate() {
            for &old in &train_at[i] {
                model.learn(&inputs[old], &array![r.value - rows[old].1.value], 12)?;
            }
            let change = i
                .checked_sub(1)
                .map(|j| rows[j].1)
                .filter(|last| r.event_s - last.event_s <= 180)
                .map_or(0., |last| r.value - last.value);
            let x = array![[
                (r.value / scale).clamp(-1., 1.),
                (change / delta).clamp(-1., 1.)
            ]];
            let (online, frozen) = model.predictions(&x)?;
            inputs.push(x);

            let mut status = "pending";
            let mut answer = None;
            for j in i + 1..rows.len() {
                let (receipt, target, _) = rows[j];
                if target.event_s - rows[j - 1].1.event_s > 180 {
                    status = "gap";
                    break;
                }
                let measured = target.event_s * 1000;
                if measured >= issued + 300_000 {
                    if measured <= issued + 390_000 {
                        status = "answered";
                        train_at[j].push(i);
                        answer = Some((receipt, target));
                    } else {
                        status = "expired";
                    }
                    break;
                }
            }
            let index = match status {
                "pending" => 0,
                "gap" => 1,
                "expired" => 2,
                _ if frozen.is_none() => 3,
                _ => 4,
            };
            all[index] += 1;
            if poll.minute < from {
                continue;
            }
            later[index] += 1;
            let logged = recorded.next().unwrap();
            assert_eq!(logged["issue_minute"], poll.minute);
            assert_eq!(logged["source_s"], r.event_s);
            assert_eq!(logged["issued_ms"], issued);
            assert_eq!(logged["status"], status);
            assert_eq!(logged["persistence"], r.value);
            close(logged["online"].as_f64().unwrap(), r.value + online);
            assert_eq!(logged["frozen"].is_null(), frozen.is_none());
            if let Some(snapshot) = frozen {
                close(logged["frozen"].as_f64().unwrap(), r.value + snapshot);
            }
            if let Some((receipt, t)) = answer {
                assert_eq!(logged["received_ms"], receipt.received_ms);
                assert_eq!(logged["event_s"], t.event_s);
                assert_eq!(logged["lead_ms"], t.event_s * 1000 - issued);
                assert_eq!(logged["observed"], t.value);
                if let Some(snapshot) = frozen {
                    distinct.insert(t.event_s);
                    errors.push([online, snapshot, 0.].map(|v| r.value + v - t.value));
                }
            }
        }
        assert!(recorded.next().is_none());
        assert_eq!(model.count, all[3] + all[4]);
        for (part, counts) in [("all", all), ("later", later)] {
            for (key, n) in ["pending", "gap", "expired", "warmup", "comparable"]
                .into_iter()
                .zip(counts)
            {
                assert_eq!(saved[part][key], n, "{feed}/{part}/{key}");
            }
            assert_eq!(saved[part]["issued"], counts.iter().sum::<usize>());
        }
        assert_eq!(saved["distinct_answers"], distinct.len());
        if errors.is_empty() {
            assert!(saved["scores"].is_null());
            continue;
        }
        for (i, name) in ["online", "frozen", "persistence"].into_iter().enumerate() {
            let score = &saved["scores"][name];
            let n = errors.len() as f64;
            close(
                score["mae"].as_f64().unwrap(),
                errors.iter().map(|r| r[i].abs()).sum::<f64>() / n,
            );
            close(
                score["rmse"].as_f64().unwrap(),
                (errors.iter().map(|r| r[i].powi(2)).sum::<f64>() / n).sqrt(),
            );
        }
    }
    Ok(())
}
