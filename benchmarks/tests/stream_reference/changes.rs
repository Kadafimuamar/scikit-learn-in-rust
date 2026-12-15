//! For each accepted issue, consult scikit-learn before looking forward one
//! observation. No classifier state, features or scores come from the Rust fit.
use super::{Poll, close};
use numpy::{IntoPyArray, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use serde_json::Value;
use sklearn_rust::array;
use std::{fs, path::Path};

#[path = "changes/blend.rs"]
mod blend;
#[path = "changes/compare.rs"]
mod compare;

pub(super) fn check(py: Python<'_>, polls: &[Poll], path: &Path, published: bool) -> PyResult<()> {
    let report: Value = serde_json::from_slice(&fs::read(path)?).unwrap();
    let blend_file = path.with_file_name("blend.json");
    let blend: Option<Value> = if published || blend_file.try_exists()? {
        let study: Value = serde_json::from_slice(&fs::read(blend_file)?).unwrap();
        assert_eq!(study["events_sha256"], report["events_sha256"]);
        assert_eq!(study["minutes"], report["minutes"]);
        assert_eq!(study["train_from_minute"], 450);
        assert_eq!(study["alpha"], 1.);
        if published {
            assert_eq!(study["from_minute"], 540);
        }
        Some(study)
    } else {
        None
    };
    let mut studies = Vec::new();
    for (method, cutoff) in [("recent", 420), ("gaussian", 450)] {
        let file = path.with_file_name(format!("{method}.json"));
        if !published && !file.try_exists()? {
            continue;
        }
        let r: Value = serde_json::from_slice(&fs::read(file)?).unwrap();
        assert_eq!(r["events_sha256"], report["events_sha256"]);
        assert_eq!(r["minutes"], report["minutes"]);
        if method == "recent" {
            assert_eq!(r["window"], 32);
        } else {
            assert_eq!(r["confident_error_threshold"], 0.05);
        }
        assert_eq!(r["eta"], 0.05);
        assert_eq!(r["warmup_updates"], 12);
        if published {
            assert_eq!(r["from_minute"], cutoff);
        }
        studies.push((method, r));
    }
    let from = report["from_minute"].as_u64().unwrap() as u32;
    if published {
        assert_eq!(from, 300);
        assert_eq!(report["minutes"], 600);
    }
    assert_eq!(report["eta"], 0.05);
    assert_eq!(report["warmup_updates"], 12);
    let config = PyDict::new(py);
    config.set_item("loss", "log_loss")?;
    config.set_item("learning_rate", "constant")?;
    config.set_item("eta0", 0.05)?;
    config.set_item("penalty", py.None())?;
    config.set_item("shuffle", false)?;
    config.set_item("random_state", 42)?;
    for (name, scale, speed) in [("traffic", 6000., 120.), ("bikes", 10000., 10.)] {
        let model = py
            .import("sklearn.linear_model")?
            .getattr("SGDClassifier")?
            .call((), Some(&config))?;
        // The enclosing reference independently verified which polls qualified.
        let rows: Vec<_> = polls
            .iter()
            .filter(|p| p.feed == name)
            .filter_map(|p| Some((p, p.reading.as_ref().ok()?, p.forecast.as_ref()?.issued_ms)))
            .collect();
        let result = &report["feeds"][name];
        let mut saved = result["forecasts"].as_array().unwrap().iter();
        let (mut answers, mut changes) = (0_usize, 0_usize);
        let mut counts = [0_usize; 5];
        let mut labels = vec![];
        let mut probs = vec![];
        let mut queries = Vec::new();
        for (i, &(poll, r, issued)) in rows.iter().enumerate() {
            let delta = i
                .checked_sub(1)
                .map(|j| rows[j].1)
                .filter(|prev| r.event_s - prev.event_s <= 180)
                .map_or(0., |prev| (prev.value - r.value).abs());
            let input = array![[
                (r.value / scale).min(1.),
                (delta / speed).min(1.),
                if delta == 0. { 0. } else { 1. }
            ]];
            let features = std::array::from_fn(|j| input[[0, j]]);
            let input = input.into_pyarray(py);
            let online = if answers == 0 {
                0.5
            } else {
                model
                    .call_method1("predict_proba", (&input,))?
                    .get_item((0, 1))?
                    .extract::<f64>()?
            };
            let frequency = (1 + changes) as f64 / (2 + answers) as f64;
            let (status, bucket) = match rows.get(i + 1) {
                None => ("pending", 0),
                Some((_, next, _)) if next.event_s > r.event_s + 180 => ("gap", 1),
                Some((_, next, _)) if next.event_s * 1000 <= issued => ("nonpositive_lead", 2),
                _ if answers < 12 => ("answered", 3),
                _ => ("answered", 4),
            };
            let later = poll.minute >= from;
            queries.push(compare::Query {
                minute: poll.minute,
                issued,
                current: r.value,
                features,
                online,
                status,
                next: rows
                    .get(i + 1)
                    .map(|(p, r, _)| (r.event_s, p.received_ms, r.value)),
            });
            let logged = later.then(|| saved.next().unwrap());
            if let Some(p) = logged {
                counts[bucket] += 1;
                assert_eq!(p["issue_minute"], poll.minute);
                assert_eq!(p["issued_ms"], issued);
                assert_eq!(p["current"], r.value);
                assert_eq!(p["status"], status);
                assert_eq!(p["answers"], answers);
                assert_eq!(p["changes"], changes);
                close(p["frequency"].as_f64().unwrap(), frequency);
                close(p["online"].as_f64().unwrap(), online);
            }
            if status != "answered" {
                continue;
            }
            let (receipt, next, _) = rows[i + 1];
            let y = i64::from(r.value != next.value);
            if let Some(p) = logged {
                assert_eq!(p["changed"], y == 1);
                assert_eq!(p["observed"], next.value);
                assert_eq!(p["event_s"], next.event_s);
                assert_eq!(p["received_ms"], receipt.received_ms);
                close(
                    p["online_loss"].as_f64().unwrap(),
                    (online - y as f64).powi(2),
                );
                close(
                    p["frequency_loss"].as_f64().unwrap(),
                    (frequency - y as f64).powi(2),
                );
                if answers >= 12 {
                    labels.push(y);
                    probs.push([online, frequency, 0.]);
                }
            }
            model.call_method1(
                "partial_fit",
                (&input, array![y].into_pyarray(py), vec![0, 1]),
            )?;
            answers += 1;
            changes += y as usize;
            assert_eq!(model.getattr("t_")?.extract::<f64>()?, (answers + 1) as f64);
        }
        assert!(saved.next().is_none());
        assert_eq!(result["updates"], answers);
        assert_eq!(result["later"]["issued"], counts.iter().sum::<usize>());
        for (k, n) in ["pending", "gap", "nonpositive_lead", "warmup", "scored"]
            .into_iter()
            .zip(counts)
        {
            assert_eq!(result["later"][k], n);
        }
        scores(py, &result["scores"], &labels, &probs)?;
        for (method, study) in &studies {
            compare::check(py, study, name, &queries, method)?;
        }
        if let Some(study) = &blend {
            blend::check(py, study, name, &studies)?;
        }
    }
    Ok(())
}

fn scores(py: Python<'_>, saved: &Value, labels: &[i64], probs: &[[f64; 3]]) -> PyResult<()> {
    if labels.is_empty() {
        assert!(saved.is_null());
        return Ok(());
    }
    let changes: i64 = labels.iter().sum();
    assert_eq!(saved["changes"], changes);
    close(
        saved["prevalence"].as_f64().unwrap(),
        changes as f64 / labels.len() as f64,
    );
    let metrics = py.import("sklearn.metrics")?;
    let y = labels.to_pyarray(py);
    let brier_args = PyDict::new(py);
    brier_args.set_item("pos_label", 1)?;
    let f1_args = PyDict::new(py);
    f1_args.set_item("zero_division", 0)?;
    let mut brier = [0.; 3];
    for (j, name) in ["online", "frequency", "no_change"].into_iter().enumerate() {
        let p = probs.iter().map(|row| row[j]).collect::<Vec<_>>();
        let decisions = p.iter().map(|&v| i64::from(v > 0.5)).collect::<Vec<_>>();
        let hits = labels
            .iter()
            .zip(&decisions)
            .filter(|&(a, b)| *a == 1 && *b == 1)
            .count();
        let r = &saved[name];
        assert_eq!(r["predicted_changes"], decisions.iter().sum::<i64>());
        assert_eq!(r["true_positives"], hits);
        let calls = decisions.to_pyarray(py);
        let accuracy = metrics
            .call_method1("accuracy_score", (&y, &calls))?
            .extract()?;
        let f1 = metrics
            .call_method("f1_score", (&y, &calls), Some(&f1_args))?
            .extract()?;
        brier[j] = metrics
            .call_method(
                "brier_score_loss",
                (&y, p.to_pyarray(py)),
                Some(&brier_args),
            )?
            .extract()?;
        close(r["accuracy"].as_f64().unwrap(), accuracy);
        close(r["f1"].as_f64().unwrap(), f1);
        close(r["brier"].as_f64().unwrap(), brier[j]);
        // Re-group the upstream probabilities, including an empty high end
        // for methods that never forecast an event. Scores use unbinned p.
        let groups = r["bins"].as_array().unwrap();
        assert_eq!(groups.len(), 5);
        let mut rows = vec![];
        for (i, group) in groups.iter().enumerate() {
            let members: Vec<_> = p
                .iter()
                .copied()
                .zip(labels.iter().copied())
                .filter(|&(v, _)| (i == 0 || v > i as f64 * 0.2) && v <= (i + 1) as f64 * 0.2)
                .collect();
            assert_eq!(group["count"], members.len());
            if members.is_empty() {
                assert!(group["predicted"].is_null() && group["observed"].is_null());
            } else {
                let n = members.len() as f64;
                let m = members.iter().map(|v| v.0).sum::<f64>() / n;
                let f = members.iter().map(|v| v.1).sum::<i64>() as f64 / n;
                close(group["predicted"].as_f64().unwrap(), m);
                close(group["observed"].as_f64().unwrap(), f);
                rows.extend(members.into_iter().map(|(p, y)| (p, y, m, f)));
            }
        }
        assert_eq!(rows.len(), labels.len());
        // Keep every raw prediction paired with its answer. Compare the
        // within-bin term to variance minus twice covariance, independently
        // of the difference between the two Brier scores.
        let n = rows.len() as f64;
        let rate = changes as f64 / n;
        let mut sums = [0.; 4];
        let mut grouped = Vec::with_capacity(rows.len());
        let mut outcomes = Vec::with_capacity(rows.len());
        for (p, y, m, f) in rows {
            outcomes.push(y);
            grouped.push(m);
            sums[0] += (y as f64 - rate).powi(2);
            sums[1] += (f - rate).powi(2);
            sums[2] += (m - f).powi(2);
            sums[3] += (p - m).powi(2) - 2. * (p - m) * (y as f64 - f);
        }
        let grouped_loss = metrics
            .call_method(
                "brier_score_loss",
                (outcomes.to_pyarray(py), grouped.to_pyarray(py)),
                Some(&brier_args),
            )?
            .extract::<f64>()?;
        let d = &r["decomposition"];
        for (key, sum) in ["uncertainty", "resolution", "reliability", "within_bin"]
            .into_iter()
            .zip(sums)
        {
            close(d[key].as_f64().unwrap(), sum / n);
        }
        close(d["grouped_brier"].as_f64().unwrap(), grouped_loss);
        close((sums[0] - sums[1] + sums[2]) / n, grouped_loss);
        close(grouped_loss + sums[3] / n, brier[j]);
    }
    close(
        saved["mean_brier_delta"].as_f64().unwrap(),
        brier[0] - brier[1],
    );
    Ok(())
}
