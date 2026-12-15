//! Filter the fixed SGDRegressor and persistence forecasts for each omission.
//! Ask scikit-learn for three MAEs without using the benchmark's running sums.
use super::close;
use numpy::ToPyArray;
use pyo3::prelude::*;
use serde_json::Value;

pub(super) struct Row {
    pub issue_minute: u32,
    pub observed: f64,
    pub predictions: [f64; 3],
}

pub(super) fn check(py: Python<'_>, rows: &[Row], study: &Value, minutes: u32) -> PyResult<()> {
    let mae = py
        .import("sklearn.metrics")?
        .getattr("mean_absolute_error")?;
    let names = ["online", "frozen"];
    let scores = |rows: &[&Row], saved: &Value| -> PyResult<Option<[f64; 2]>> {
        assert_eq!(saved["targets"], rows.len());
        if rows.is_empty() {
            assert!(names.iter().all(|&name| saved[name].is_null()));
            return Ok(None);
        }
        let y: Vec<_> = rows.iter().map(|r| r.observed).collect();
        let mut means = [0_f64; 3];
        for (i, m) in means.iter_mut().enumerate() {
            let p: Vec<_> = rows.iter().map(|r| r.predictions[i]).collect();
            *m = mae.call1((y.to_pyarray(py), p.to_pyarray(py)))?.extract()?;
        }
        let delta = [means[0] - means[2], means[1] - means[2]];
        for (name, value) in names.into_iter().zip(delta) {
            close(value, saved[name].as_f64().unwrap());
        }
        Ok(Some(delta))
    };
    let all = scores(&rows.iter().collect::<Vec<_>>(), &study["all"])?;
    let blocks = study["blocks"].as_array().unwrap();
    assert_eq!(blocks.len() as u32, minutes.div_ceil(30));
    let mut kept = vec![];
    for (b, start) in blocks.iter().zip((0..minutes).step_by(30)) {
        assert_eq!(b["from_minute"], start);
        assert_eq!(b["until_minute"], minutes.min(start + 30));
        let (inside, outside): (Vec<_>, Vec<_>) = rows
            .iter()
            .partition(|r| (start..start + 30).contains(&r.issue_minute));
        scores(&inside, &b["alone"])?;
        if let Some(delta) = scores(&outside, &b["without"])?
            && !inside.is_empty()
        {
            kept.push(delta);
        }
    }
    for (i, name) in names.into_iter().enumerate() {
        let range = &study[name];
        if kept.is_empty() {
            assert!(range.is_null());
            continue;
        }
        let mut values: Vec<_> = kept.iter().map(|r| r[i]).collect();
        values.sort_by(f64::total_cmp);
        assert_eq!(range["omissions"], values.len());
        let reversed = values.iter().filter(|&&v| v * all.unwrap()[i] < 0.).count();
        assert_eq!(range["reversals"], reversed);
        close(values[0], range["min"].as_f64().unwrap());
        close(*values.last().unwrap(), range["max"].as_f64().unwrap());
    }
    Ok(())
}
