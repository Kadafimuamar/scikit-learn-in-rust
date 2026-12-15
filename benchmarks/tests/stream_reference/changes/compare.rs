//! Compare SGDClassifier with the last 32 answers and with GaussianNB
//! refitted from scratch. No predictor sees the next reading.
use super::{PyDict, PyResult, Python, ToPyArray, Value, close};
use pyo3::prelude::*;
use sklearn_rust::{Matrix, metrics::native::DiscreteBinaryRanking};

pub(super) struct Query {
    pub minute: u32,
    pub issued: i64,
    pub current: f64,
    pub features: [f64; 3],
    pub online: f64,
    pub status: &'static str,
    pub next: Option<(i64, i64, f64)>,
}

fn gaussian(py: Python<'_>, xs: &[[f64; 3]], ys: &[i64], query: &[f64; 3]) -> PyResult<f64> {
    if ys.is_empty() {
        return Ok(0.5);
    }
    // With no variation in the training inputs scikit-learn's smoothing
    // is zero. The Rust variance floor is common to all classes, so the
    // common likelihood cancels and leaves just the empirical prior.
    if xs.iter().all(|x| x == &xs[0]) || ys.iter().all(|y| y == &ys[0]) {
        return Ok(ys.iter().sum::<i64>() as f64 / ys.len() as f64);
    }
    let train = Matrix::from_shape_fn((xs.len(), 3), |(i, j)| xs[i][j]);
    let probe = Matrix::from_shape_fn((1, 3), |(_, j)| query[j]);
    let model = py
        .import("sklearn.naive_bayes")?
        .getattr("GaussianNB")?
        .call0()?;
    model.call_method1("fit", (train.to_pyarray(py), ys.to_pyarray(py)))?;
    model
        .call_method1("predict_proba", (probe.to_pyarray(py),))?
        .get_item((0, 1))?
        .extract()
}

pub(super) fn check(
    py: Python<'_>,
    study: &Value,
    name: &str,
    queries: &[Query],
    method: &str,
) -> PyResult<()> {
    let result = &study["feeds"][name];
    let mut saved = result["forecasts"].as_array().unwrap().iter();
    let from = study["from_minute"].as_u64().unwrap() as u32;
    let minutes = study["minutes"].as_u64().unwrap() as u32;
    let mut counts = [0; 5];
    let mut scored = vec![];
    let mut levels = DiscreteBinaryRanking::new(33).unwrap();
    let recent = method == "recent";
    let mut inputs = vec![];
    let mut past = Vec::<i64>::new();
    let mut last = None;
    for q in queries {
        let answer = if q.status == "answered" { q.next } else { None };
        if q.minute >= from {
            let sample = &past[past.len().saturating_sub(32)..];
            let frequency =
                |ys: &[i64]| (1 + ys.iter().sum::<i64>()) as f64 / (ys.len() + 2) as f64;
            let forecast = if recent {
                frequency(sample)
            } else {
                gaussian(py, &inputs, &past, &q.features)?
            };
            let p = [forecast, frequency(&past), q.online];
            let bucket = match q.status {
                "pending" => 0,
                "gap" => 1,
                "nonpositive_lead" => 2,
                "answered" if past.len() < 12 => 3,
                "answered" => 4,
                _ => unreachable!(),
            };
            counts[bucket] += 1;
            let row = saved.next().unwrap();
            assert_eq!(row["issue_minute"], q.minute);
            assert_eq!(row["issued_ms"], q.issued);
            assert_eq!(row["current"], q.current);
            assert!(last.is_none_or(|at| at <= q.issued));
            assert_eq!(row["answers"], past.len());
            assert_eq!(row["changes"], past.iter().sum::<i64>());
            if recent {
                assert_eq!(row["last_answer_ms"].as_i64(), last);
                assert_eq!(row["recent_answers"], sample.len());
                let bits: u64 = sample
                    .iter()
                    .rev()
                    .enumerate()
                    .map(|(i, &y)| (y as u64) << i)
                    .sum();
                assert_eq!(row["recent_bits"], bits);
                assert_eq!(row["recent_changes"], sample.iter().sum::<i64>());
            } else {
                assert_eq!(row["features"].as_array().unwrap().len(), 3);
                for (j, feature) in q.features.into_iter().enumerate() {
                    close(row["features"][j].as_f64().unwrap(), feature);
                }
            }
            assert_eq!(row["status"], q.status);
            assert_eq!(row["scored"], bucket == 4);
            for (key, probability) in [method, "frequency", "online"].into_iter().zip(p) {
                close(row[key].as_f64().unwrap(), probability);
            }
            if let Some((event_s, receipt, y)) = answer {
                let changed = i64::from(q.current != y);
                assert_eq!(row["event_s"], event_s);
                assert_eq!(row["received_ms"], receipt);
                assert_eq!(row["observed"], y);
                assert_eq!(row["changed"], changed == 1);
                let losses = p.map(|x| (x - changed as f64).powi(2));
                for (key, value) in [method, "frequency", "online"].into_iter().zip(losses) {
                    close(row[format!("{key}_loss")].as_f64().unwrap(), value);
                }
                if bucket == 4 {
                    // The denominator is constant only after 32 answers.
                    // Never round an earlier probability to a nearby level.
                    if recent && sample.len() == 32 {
                        let level = sample.iter().sum::<i64>() as usize;
                        levels.partial_fit_one(changed as usize, level).unwrap();
                    }
                    scored.push((q.minute, changed, p, losses[0] - losses[1]));
                }
            } else {
                assert!(row[format!("{method}_loss")].is_null());
            }
        }
        if let Some((_, receipt, y)) = answer {
            inputs.push(q.features);
            past.push(i64::from(q.current != y));
            last = Some(receipt);
        }
    }
    assert!(saved.next().is_none());
    assert_eq!(result["later"]["issued"], counts.iter().sum::<usize>());
    for (key, n) in ["pending", "gap", "nonpositive_lead", "warmup", "scored"]
        .into_iter()
        .zip(counts)
    {
        assert_eq!(result["later"][key], n);
    }
    let blocks = result["blocks"].as_array().unwrap();
    assert_eq!(blocks.len(), (minutes - from).div_ceil(30) as usize);
    for (i, block) in blocks.iter().enumerate() {
        let start = from + i as u32 * 30;
        assert_eq!(block["from_minute"], start);
        assert_eq!(block["until_minute"], (start + 30).min(minutes));
        let rows: Vec<_> = scored
            .iter()
            .filter(|r| (r.0 - from) / 30 == i as u32)
            .collect();
        assert_eq!(block["scored"], rows.len());
        assert_eq!(block["changes"], rows.iter().map(|r| r.1).sum::<i64>());
        if rows.is_empty() {
            assert!(block["mean_brier_delta"].is_null());
        } else {
            close(
                block["mean_brier_delta"].as_f64().unwrap(),
                rows.iter().map(|r| r.3).sum::<f64>() / rows.len() as f64,
            );
        }
    }
    let scores = &result["scores"];
    if scored.is_empty() {
        assert!(scores.is_null());
        return Ok(());
    }
    let y: Vec<i64> = scored.iter().map(|r| r.1).collect();
    let changes = y.iter().sum::<i64>();
    assert_eq!(scores["changes"], changes);
    let y = y.to_pyarray(py);
    if recent {
        close(
            scores["prevalence"].as_f64().unwrap(),
            y.call_method0("mean")?.extract()?,
        );
    }
    let metrics = py.import("sklearn.metrics")?;
    let labels = PyDict::new(py);
    labels.set_item("labels", vec![0, 1])?;
    let positive = PyDict::new(py);
    positive.set_item("pos_label", 1)?;
    let mut brier = [0.; 3];
    for (i, key) in [method, "frequency", "online"].into_iter().enumerate() {
        let p = scored
            .iter()
            .map(|r| r.2[i])
            .collect::<Vec<_>>()
            .to_pyarray(py);
        let m = &scores[key];
        brier[i] = metrics
            .call_method("brier_score_loss", (&y, &p), Some(&positive))?
            .extract()?;
        let loss = metrics
            .call_method("log_loss", (&y, &p), Some(&labels))?
            .extract()?;
        close(m["brier"].as_f64().unwrap(), brier[i]);
        close(m["log_loss"].as_f64().unwrap(), loss);
        if !recent {
            let mistakes = scored
                .iter()
                .filter(|s| match s.1 {
                    1 => s.2[i] <= 0.05,
                    _ => s.2[i] >= 0.95,
                })
                .count();
            assert_eq!(m["confident_errors"], mistakes);
            continue;
        }
        // Check the histogram against the original, unrounded probabilities.
        // The extra AUC check is a consistency test, not a selection rule.
        if key == "recent" && levels.count() == scored.len() {
            let thresholds = metrics.call_method1("confusion_matrix_at_thresholds", (&y, &p))?;
            let mut native = levels.confusion_matrix_at_thresholds();
            for j in 0..thresholds.get_item(4)?.len()? {
                let row = native.next().unwrap();
                let probability: f64 = thresholds.get_item(4)?.get_item(j)?.extract()?;
                close((row.level + 1) as f64 / 34., probability);
                for (k, value) in [
                    row.true_negatives,
                    row.false_positives,
                    row.false_negatives,
                    row.true_positives,
                ]
                .into_iter()
                .enumerate()
                {
                    assert_eq!(
                        value as f64,
                        thresholds.get_item(k)?.get_item(j)?.extract::<f64>()?
                    );
                }
            }
            assert!(native.next().is_none());
            close(
                levels.average_precision_score().unwrap(),
                m["average_precision"].as_f64().unwrap_or(0.),
            );
            if changes > 0 && changes < scored.len() as i64 {
                let auc = metrics.call_method1("roc_auc_score", (&y, &p))?.extract()?;
                close(levels.roc_auc_score().unwrap(), auc);
            } else {
                assert!(levels.roc_auc_score().is_err());
            }
        }
        if changes == 0 {
            assert!(m["average_precision"].is_null());
        } else {
            let ap = metrics
                .call_method1("average_precision_score", (&y, &p))?
                .extract()?;
            close(m["average_precision"].as_f64().unwrap(), ap);
        }
    }
    close(
        scores["mean_brier_delta"].as_f64().unwrap(),
        brier[0] - brier[1],
    );
    Ok(())
}
