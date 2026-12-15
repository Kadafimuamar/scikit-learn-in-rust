//! Join the checked GaussianNB and recent-frequency forecasts by their
//! recorded issue clock. Refit scikit-learn Ridge for each prediction
//! instead of using the Rust running sums.
use super::{PyDict, Value, close};
use numpy::ToPyArray;
use pyo3::prelude::*;
use sklearn_rust::Matrix;

pub(super) fn check(
    py: Python<'_>,
    study: &Value,
    name: &str,
    components: &[(&str, Value)],
) -> PyResult<()> {
    let forecasts = |key| {
        let (_, data) = components.iter().find(|s| s.0 == key).unwrap();
        assert!(data["from_minute"].as_u64().unwrap() <= 450);
        data["feeds"][name]["forecasts"].as_array().unwrap()
    };
    let recent = forecasts("recent");
    let report = &study["feeds"][name];
    let from = study["from_minute"].as_u64().unwrap();
    let mut saved = report["forecasts"].as_array().unwrap().iter();
    let ridge = py.import("sklearn.linear_model")?.getattr("Ridge")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("fit_intercept", false)?;
    kwargs.set_item("alpha", 1.)?;
    let mut x = Vec::new();
    let mut target = Vec::new();
    let mut scored = vec![];
    let mut counts = [0_usize; 5];
    for q in forecasts("gaussian") {
        let minute = q["issue_minute"].as_u64().unwrap();
        if minute < 450 {
            continue;
        }
        let other = recent
            .iter()
            .find(|p| p["issued_ms"] == q["issued_ms"] && p["issue_minute"] == minute)
            .unwrap();
        for key in ["status", "changed", "scored", "received_ms"] {
            assert_eq!(q[key], other[key]);
        }
        let r = other["recent"].as_f64().unwrap();
        let g = q["gaussian"].as_f64().unwrap();
        let midpoint = (g + r) * 0.5;
        let bucket = match q["status"].as_str().unwrap() {
            "pending" => 0,
            "gap" => 1,
            "nonpositive_lead" => 2,
            "answered" if q["scored"] == false => 3,
            "answered" => 4,
            _ => unreachable!(),
        };
        if minute >= from {
            let row = saved.next().unwrap();
            counts[bucket] += 1;
            for key in [
                "issued_ms",
                "issue_minute",
                "status",
                "changed",
                "scored",
                "received_ms",
            ] {
                assert_eq!(row[key], q[key]);
            }
            assert_eq!(row["prior_updates"], x.len());
            let coefficient: f64 = if x.is_empty() {
                0.
            } else {
                let matrix = Matrix::from_shape_vec((x.len(), 1), x.clone()).unwrap();
                let model = ridge.call((), Some(&kwargs))?;
                model.call_method1("fit", (matrix.to_pyarray(py), target.to_pyarray(py)))?;
                model.getattr("coef_")?.get_item(0)?.extract()?
            };
            let w = (0.5 + coefficient).clamp(0., 1.);
            let p = [g + w * (r - g), midpoint, r, g];
            close(row["recent_weight"].as_f64().unwrap(), w);
            for (key, v) in ["adaptive", "equal", "recent", "gaussian"]
                .into_iter()
                .zip(p)
            {
                close(row[key].as_f64().unwrap(), v);
            }
            if bucket == 4 {
                scored.push((minute, i64::from(q["changed"].as_bool().unwrap()), p));
            }
        }
        if bucket == 4 {
            x.push(r - g);
            target.push(f64::from(q["changed"].as_bool().unwrap()) - midpoint);
        }
    }
    assert!(saved.next().is_none());
    assert_eq!(report["later"]["issued"], counts.iter().sum::<usize>());
    for (k, n) in ["pending", "gap", "nonpositive_lead", "warmup", "scored"]
        .into_iter()
        .zip(counts)
    {
        assert_eq!(report["later"][k], n);
    }
    let minutes = study["minutes"].as_u64().unwrap();
    let blocks = report["blocks"].as_array().unwrap();
    assert_eq!(blocks.len() as u64, (minutes - from).div_ceil(30));
    for (block, start) in blocks.iter().zip((from..minutes).step_by(30)) {
        assert_eq!(block["from_minute"], start);
        assert_eq!(block["until_minute"], (start + 30).min(minutes));
        let rows: Vec<_> = scored
            .iter()
            .filter(|r| (start..start + 30).contains(&r.0))
            .collect();
        assert_eq!(block["scored"], rows.len());
        assert_eq!(block["changes"], rows.iter().map(|r| r.1).sum::<i64>());
        if rows.is_empty() {
            assert!(block["mean_brier_delta"].is_null());
        } else {
            let delta = rows
                .iter()
                .map(|(_, y, p)| (p[0] - p[1]) * (p[0] + p[1] - 2. * *y as f64))
                .sum::<f64>()
                / rows.len() as f64;
            close(block["mean_brier_delta"].as_f64().unwrap(), delta);
        }
    }
    let scores = &report["scores"];
    if scored.is_empty() {
        assert!(scores.is_null());
        return Ok(());
    }
    let y: Vec<_> = scored.iter().map(|r| r.1).collect();
    assert_eq!(scores["changes"], y.iter().sum::<i64>());
    let metrics = py.import("sklearn.metrics")?;
    let opts = PyDict::new(py);
    opts.set_item("pos_label", 1)?;
    let mut brier = [0.; 4];
    for (i, key) in ["adaptive", "equal", "recent", "gaussian"]
        .into_iter()
        .enumerate()
    {
        let probabilities: Vec<_> = scored.iter().map(|r| r.2[i]).collect();
        brier[i] = metrics
            .call_method(
                "brier_score_loss",
                (y.to_pyarray(py), probabilities.to_pyarray(py)),
                Some(&opts),
            )?
            .extract()?;
        close(scores[key].as_f64().unwrap(), brier[i]);
    }
    close(
        scores["mean_brier_delta"].as_f64().unwrap(),
        brier[0] - brier[1],
    );
    Ok(())
}
