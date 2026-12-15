//! Extend the SGDRegressor reference with a third feature. Search the whole
//! contiguous segment; the native implementation keeps a short time queue.
use super::{Example, Observation, Reference, close};
use pyo3::prelude::*;
use serde_json::Value;
use sklearn_rust::{Matrix, array};
use std::{fs, path::Path};

struct Forecast {
    x: Matrix,
    past: Option<(i64, f64)>,
    value: f64,
}

pub(super) struct Check<'py> {
    model: Reference<'py>,
    report: Value,
    from: u32,
    pending: Option<Forecast>,
    residuals: Vec<(u32, bool, [f64; 4])>,
}

impl<'py> Check<'py> {
    pub(super) fn new(py: Python<'py>, file: &Path, published: bool) -> PyResult<Self> {
        let report: Value = serde_json::from_slice(&fs::read(file)?).unwrap();
        let from = report["total"]["from_minute"].as_u64().unwrap() as u32;
        if published {
            assert_eq!(from, 180);
            assert_eq!(report["total"]["until_minute"], 600);
        }
        assert_eq!(report["eta"], 0.05);
        assert_eq!(report["lag_s"], 300);
        assert_eq!(report["tolerance_s"], 90);
        Ok(Self {
            model: Reference::new(py, 0.05)?,
            report,
            from,
            pending: None,
            residuals: vec![],
        })
    }

    pub(super) fn observe(
        &mut self,
        segment: &[Example],
        r: &Observation,
        received: i64,
        x: &Matrix,
    ) -> PyResult<()> {
        if let Some(p) = segment.last().filter(|p| p.issued < r.event_s * 1000) {
            let f = self.pending.take().unwrap();
            if let Some(frozen) = p.frozen
                && p.minute >= self.from
            {
                let saved = &self.report["forecasts"][self.residuals.len()];
                assert_eq!(saved["issue_minute"], p.minute);
                assert_eq!(saved["source_s"], p.time);
                assert_eq!(saved["issued_ms"], p.issued);
                assert_eq!(saved["received_ms"], received);
                assert_eq!(saved["event_s"], r.event_s);
                assert_eq!(saved["observed"], r.value);
                if let Some((time, value)) = f.past {
                    assert_eq!(saved["past"]["event_s"], time);
                    assert_eq!(saved["past"]["value"], value);
                } else {
                    assert!(saved["past"].is_null());
                }
                let values = [p.online, f.value, frozen, p.level];
                for (name, expected) in ["online", "lookback", "frozen", "persistence"]
                    .into_iter()
                    .zip(values)
                {
                    close(saved[name].as_f64().unwrap(), expected);
                }
                self.residuals
                    .push((p.minute, f.past.is_none(), values.map(|v| v - r.value)));
            }
            self.model.learn(&f.x, &array![r.value - p.level], 12)?;
        }
        let past = segment
            .iter()
            .filter(|p| (210..=390).contains(&(r.event_s - p.time)))
            .min_by_key(|p| ((r.event_s - p.time).abs_diff(300), p.time))
            .map(|p| (p.time, p.level));
        let delta = r.value - past.map_or(r.value, |(_, value)| value);
        let row = array![[x[[0, 0]], x[[0, 1]], (delta / 120.).clamp(-1., 1.)]];
        let value = r.value + self.model.predictions(&row)?.0;
        self.pending = Some(Forecast {
            x: row,
            past,
            value,
        });
        Ok(())
    }

    pub(super) fn finish(self) {
        let total = &self.report["total"];
        let end = total["until_minute"].as_u64().unwrap() as u32;
        let blocks = self.report["blocks"].as_array().unwrap();
        assert_eq!(blocks.len(), (end - self.from).div_ceil(30) as usize);
        assert_eq!(
            self.report["forecasts"].as_array().unwrap().len(),
            self.residuals.len()
        );
        assert!(!self.residuals.is_empty());
        let check = |block: &Value, from, until| {
            assert_eq!(block["from_minute"], from);
            assert_eq!(block["until_minute"], until);
            let rows: Vec<_> = self
                .residuals
                .iter()
                .filter(|(t, _, _)| (from..until).contains(t))
                .collect();
            assert_eq!(block["targets"], rows.len());
            assert_eq!(
                block["missing_lookback"],
                rows.iter().filter(|r| r.1).count()
            );
            if rows.is_empty() {
                assert!(block["scores"].is_null());
                return;
            }
            for (i, name) in ["online", "lookback", "frozen", "persistence"]
                .into_iter()
                .enumerate()
            {
                let q = &block["scores"][name];
                let n = rows.len() as f64;
                close(
                    q["mae"].as_f64().unwrap(),
                    rows.iter().map(|r| r.2[i].abs()).sum::<f64>() / n,
                );
                close(
                    q["rmse"].as_f64().unwrap(),
                    (rows.iter().map(|r| r.2[i].powi(2)).sum::<f64>() / n).sqrt(),
                );
            }
        };
        check(total, self.from, end);
        for (i, block) in blocks.iter().enumerate() {
            let start = self.from + i as u32 * 30;
            check(block, start, (start + 30).min(end));
        }
    }
}
