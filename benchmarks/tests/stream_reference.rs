#![cfg(feature = "reference")]

//! Check predictions before each update against scikit-learn. SGDRegressor
//! learns after the target arrives. For transport changes, `changes` runs
//! SGDClassifier in arrival order, refits GaussianNB on past answers, then
//! fits a one-column Ridge model to mix the recent frequency with the
//! Gaussian probability. All checks use the original issue clocks.
use numpy::IntoPyArray;
use pyo3::{prelude::*, types::PyDict};
use serde::Deserialize;
use sklearn_bench::online::{Learner, Signal};
use sklearn_rust::{Matrix, Vector, array};
use std::{fs, path::Path};

#[path = "stream_reference/changes.rs"]
mod changes;
#[path = "stream_reference/delivery.rs"]
mod delivery;
#[path = "stream_reference/horizon.rs"]
mod horizon;
#[path = "stream_reference/intervals.rs"]
mod intervals;
#[path = "stream_reference/sensitivity.rs"]
mod sensitivity;
#[path = "stream_reference/sparse.rs"]
mod sparse;
#[path = "stream_reference/traffic.rs"]
mod traffic;

struct Reference<'py> {
    model: Bound<'py, PyAny>,
    frozen: Option<Bound<'py, PyAny>>,
    count: usize,
}

impl<'py> Reference<'py> {
    fn new(py: Python<'py>, eta: f64) -> PyResult<Self> {
        let version: String = py.import("sklearn")?.getattr("__version__")?.extract()?;
        assert_eq!(version, "1.10.0");
        let kwargs = PyDict::new(py);
        kwargs.set_item("penalty", py.None())?;
        kwargs.set_item("alpha", 0.)?;
        kwargs.set_item("learning_rate", "constant")?;
        kwargs.set_item("eta0", eta)?;
        kwargs.set_item("shuffle", false)?;
        kwargs.set_item("random_state", 42)?;
        let model = py
            .import("sklearn.linear_model")?
            .getattr("SGDRegressor")?
            .call((), Some(&kwargs))?;
        Ok(Self {
            model,
            frozen: None,
            count: 0,
        })
    }

    fn learn(&mut self, x: &Matrix, y: &Vector, warmup: usize) -> PyResult<()> {
        let py = self.model.py();
        self.model.call_method1(
            "partial_fit",
            (x.clone().into_pyarray(py), y.clone().into_pyarray(py)),
        )?;
        self.count += 1;
        assert_eq!(
            self.model.getattr("t_")?.extract::<f64>()?,
            (self.count + 1) as f64
        );
        if self.count == warmup {
            self.frozen = Some(
                py.import("copy")?
                    .call_method1("deepcopy", (&self.model,))?,
            );
        }
        Ok(())
    }

    fn predictions(&self, x: &Matrix) -> PyResult<(f64, Option<f64>)> {
        if self.count == 0 {
            return Ok((0., None));
        }
        let input = x.clone().into_pyarray(self.model.py());
        let predict = |m: &Bound<'py, PyAny>| {
            m.call_method1("predict", (&input,))?
                .get_item(0)?
                .extract::<f64>()
        };
        Ok((
            predict(&self.model)?,
            self.frozen.as_ref().map(predict).transpose()?,
        ))
    }
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-9, "forecast {a:e} vs {b:e}");
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn sparse_updates_at_every_batch_boundary() -> PyResult<()> {
    Python::initialize();
    Python::attach(sparse::check)
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn ordered_sgd_forecasts_while_waiting_for_labels() -> PyResult<()> {
    Python::initialize();
    Python::attach(delivery::check)
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn online_and_frozen_forecasts_through_drift() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        for (seed, rate) in [(42, 0.05), (42, 0.10), (73, 0.05), (73, 0.10)] {
            let mut upstream = Reference::new(py, rate)?;
            let mut native = Learner::with_rate(rate);
            let mut signal = Signal::with_seed(seed);
            for i in 0..2048 {
                let (row, target) = signal.draw();
                let x = array![[row[0], row[1]]];
                let (online, frozen) = upstream.predictions(&x)?;
                close(native.predict(&row).unwrap(), online);
                let fixed = native.frozen(&row).unwrap();
                assert_eq!(fixed.is_some(), i >= 512);
                if i >= 512 {
                    close(fixed.unwrap(), frozen.unwrap());
                }
                native.learn(&row, target, 512).unwrap();
                upstream.learn(&x, &array![target], 512)?;
                assert_eq!(native.updates(), upstream.count);
            }
        }
        Ok(())
    })
}

// Read the archived fields directly. This check deliberately does not reuse
// the Rust forecaster, feature builder, delayed-label queue or score code.
#[derive(Deserialize)]
struct Poll {
    minute: u32,
    feed: String,
    received_ms: i64,
    reading: Result<Observation, String>,
    forecast: Option<Prediction>,
}

#[derive(Deserialize)]
struct Observation {
    event_s: i64,
    value: f64,
}

#[derive(Deserialize)]
struct Prediction {
    issued_ms: i64,
    online: f64,
    frozen: Option<f64>,
    update_ns: Option<u64>,
}

struct Example {
    minute: u32,
    time: i64,
    issued: i64,
    x: Matrix,
    level: f64,
    online: f64,
    frozen: Option<f64>,
    faster: f64,
    faster_frozen: Option<f64>,
}

#[derive(Default)]
struct Split {
    prefix: Vec<[f64; 2]>,
    crossing: usize,
    later: Vec<Later>,
}

struct Later {
    issued_ms: i64,
    measured_ms: i64,
    received_ms: i64,
    error: [f64; 5],
}

impl Split {
    fn record(&mut self, issued: &Example, poll: &Poll, target: &Observation) {
        if poll.minute < 54 {
            self.prefix
                .push([issued.online, issued.faster].map(|v| (v - target.value).abs()));
        } else if issued.minute < 54 {
            self.crossing += 1;
        } else {
            self.later.push(Later {
                issued_ms: issued.issued,
                measured_ms: target.event_s * 1000,
                received_ms: poll.received_ms,
                error: [
                    issued.online,
                    issued.faster,
                    issued.frozen.unwrap(),
                    issued.faster_frozen.unwrap(),
                    issued.level,
                ]
                .map(|v| v - target.value),
            });
        }
    }

    fn check(&self, name: &str, feed: &serde_json::Value) {
        assert_eq!(feed["prefix_targets"], self.prefix.len());
        assert_eq!(feed["crossing_targets"], self.crossing);
        assert_eq!(feed["later_targets"], self.later.len());
        let selected = if self.prefix.is_empty() {
            assert_eq!(feed["prefix_mae"], serde_json::json!([null, null]));
            0.05
        } else {
            let mae = [0, 1]
                .map(|i| self.prefix.iter().map(|v| v[i]).sum::<f64>() / self.prefix.len() as f64);
            for (i, expected) in mae.into_iter().enumerate() {
                close(feed["prefix_mae"][i].as_f64().unwrap(), expected);
            }
            if mae[1] < mae[0] { 0.1 } else { 0.05 }
        };
        assert_eq!(feed["selected_eta"], selected);
        let q = &feed["later"];
        if self.later.is_empty() {
            assert!(q.is_null());
            return;
        }
        let n = self.later.len() as f64;
        for (i, scores) in [
            &q["online"][0],
            &q["online"][1],
            &q["frozen"][0],
            &q["frozen"][1],
            &q["persistence"],
        ]
        .into_iter()
        .enumerate()
        {
            let e = self.later.iter().map(|r| r.error[i]);
            close(
                scores["mae"].as_f64().unwrap(),
                e.clone().map(f64::abs).sum::<f64>() / n,
            );
            close(
                scores["rmse"].as_f64().unwrap(),
                (e.map(|v| v * v).sum::<f64>() / n).sqrt(),
            );
        }
        let index = usize::from(selected == 0.1);
        for (name, i) in [("online", index), ("frozen", index + 2), ("persistence", 4)] {
            let mut reconstructed = 0.;
            for (label, unchanged) in [("unchanged", true), ("changed", false)] {
                // The last-reading residual is zero exactly on unchanged values.
                let group = self
                    .later
                    .iter()
                    .filter(|e| (e.error[4] == 0.) == unchanged);
                let count = group.clone().count();
                let total = group.map(|e| e.error[i].abs()).sum::<f64>();
                assert_eq!(q[label]["targets"], count);
                let cost = &q[label][name];
                let contribution = cost["contribution"].as_f64().unwrap();
                close(contribution, total / n);
                reconstructed += contribution;
                if count == 0 {
                    assert!(cost["mae"].is_null());
                } else {
                    close(cost["mae"].as_f64().unwrap(), total / count as f64);
                }
            }
            let overall = if name == "persistence" {
                &q[name]
            } else {
                &q[name][index]
            };
            close(reconstructed, overall["mae"].as_f64().unwrap());
        }
        let bands = q["warning"].as_array().unwrap();
        assert_eq!(bands.len(), 3);
        let limits = if name == "weather" {
            [300, 600, 900]
        } else {
            [30, 45, 60]
        };
        for (band, limit) in bands.iter().zip(limits) {
            let deadline = |r: &Later| r.issued_ms + 1000 * limit;
            let rows: Vec<_> = self
                .later
                .iter()
                .filter(|r| deadline(r) <= r.measured_ms)
                .collect();
            let receipts = self
                .later
                .iter()
                .filter(|r| deadline(r) <= r.received_ms)
                .count();
            assert_eq!(band["minimum_s"], limit);
            assert_eq!(band["targets"], rows.len());
            assert_eq!(band["using_receipt"], receipts);
            assert!(rows.len() <= receipts);
            for (key, i) in [
                ("online_mae", index),
                ("frozen_mae", index + 2),
                ("persistence_mae", 4),
            ] {
                if rows.is_empty() {
                    assert!(band[key].is_null());
                } else {
                    let sum = rows.iter().map(|r| r.error[i].abs()).sum::<f64>();
                    close(band[key].as_f64().unwrap(), sum / rows.len() as f64);
                }
            }
        }
    }
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn recorded_forecasts_and_delayed_updates() -> PyResult<()> {
    let preview = std::env::var_os("SKLEARN_STREAM_PREVIEW");
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let results = root.join(preview.as_deref().unwrap_or("docs/streams".as_ref()));
    // An original preview stores its events beside the studies. A single
    // `reproduce` run uses the archive layout for both preview and full data.
    let capture = if preview.is_some() && results.join("events.jsonl").try_exists()? {
        results.clone()
    } else {
        results.join("capture")
    };
    let raw = fs::read_to_string(capture.join("events.jsonl"))?;
    let polls: Vec<Poll> = raw
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    let reports: Vec<serde_json::Value> =
        serde_json::from_slice(&fs::read(capture.join("report.json"))?).unwrap();
    let split_file = results.join("holdout.json");
    let sensitivity_file = results.join("sensitivity.json");
    let sensitivity: Option<serde_json::Value> =
        if preview.is_none() || sensitivity_file.try_exists()? {
            let study: serde_json::Value =
                serde_json::from_slice(&fs::read(sensitivity_file)?).unwrap();
            assert_eq!(study["minutes"], polls.last().unwrap().minute + 1);
            assert_eq!(study["eta"], 0.05);
            assert_eq!(study["block_minutes"], 30);
            Some(study)
        } else {
            None
        };
    let interval_file = results.join("intervals.json");
    let endpoint_file = results.join("endpoints.json");
    let endpoints: Option<serde_json::Value> = if preview.is_none() || endpoint_file.try_exists()? {
        Some(serde_json::from_slice(&fs::read(endpoint_file)?).unwrap())
    } else {
        None
    };
    let intervals: Option<serde_json::Value> = if preview.is_none() || interval_file.try_exists()? {
        Some(serde_json::from_slice(&fs::read(interval_file)?).unwrap())
    } else {
        None
    };
    let holdout: Option<serde_json::Value> = if preview.is_none() || split_file.try_exists()? {
        let result: serde_json::Value = serde_json::from_slice(&fs::read(split_file)?).unwrap();
        assert_eq!(result["prefix_minutes"], 54);
        let last = polls.iter().rfind(|p| p.minute < 54).unwrap();
        assert_eq!(
            result["cutoff_ms"],
            last.forecast
                .as_ref()
                .map_or(last.received_ms, |p| p.issued_ms)
        );
        Some(result)
    } else {
        None
    };
    Python::initialize();
    Python::attach(|py| {
        let traffic_file = results.join("traffic.json");
        let mut lookback = if preview.is_none() || traffic_file.try_exists()? {
            Some(traffic::Check::new(py, &traffic_file, preview.is_none())?)
        } else {
            None
        };
        for (feed, horizon, age_limit, scale, speed) in [
            ("weather", 3, 1080, 50., 1.),
            ("traffic", 1, 300, 6000., 120.),
            ("bikes", 1, 120, 10000., 10.),
        ] {
            let mut model = Reference::new(py, 0.05)?;
            let mut faster = Reference::new(py, 0.1)?;
            let mut split = Split::default();
            let mut answers = vec![];
            let mut scored = vec![];
            let mut segment: Vec<Example> = vec![];
            let mut accepted = 0;
            let mut compared = 0;
            let mut absolute = [0.; 3];
            let mut squares = [0.; 3];
            for poll in polls.iter().filter(|p| p.feed == feed) {
                let Ok(r) = &poll.reading else {
                    assert!(poll.forecast.is_none());
                    continue;
                };
                let age = poll.received_ms - 1000 * r.event_s;
                let last = segment.last();
                if !(0..=1000 * age_limit).contains(&age)
                    || last.is_some_and(|p| p.time >= r.event_s)
                {
                    assert!(poll.forecast.is_none());
                    continue;
                }
                let recorded = poll.forecast.as_ref().unwrap();
                assert!(poll.received_ms <= recorded.issued_ms);
                accepted += 1;
                if let Some(p) = last {
                    let gap = r.event_s - p.time;
                    if (feed == "weather" && gap != 360) || (feed != "weather" && gap > 180) {
                        segment.clear();
                    }
                }
                let source = segment
                    .len()
                    .checked_sub(horizon)
                    .map(|i| &segment[i])
                    .filter(|p| p.issued < r.event_s * 1000);
                assert_eq!(recorded.update_ns.is_some(), source.is_some());
                if let Some(p) = source {
                    if let Some(fixed) = p.frozen {
                        split.record(p, poll, r);
                        answers.push(intervals::Answer::new(p, poll.received_ms, r.value));
                        scored.push(sensitivity::Row {
                            issue_minute: p.minute,
                            observed: r.value,
                            predictions: [p.online, fixed, p.level],
                        });
                        for (i, v) in [p.online, fixed, p.level].into_iter().enumerate() {
                            absolute[i] += (v - r.value).abs();
                            squares[i] += (v - r.value).powi(2);
                        }
                        compared += 1;
                    }
                    model.learn(&p.x, &array![r.value - p.level], 12)?;
                    faster.learn(&p.x, &array![r.value - p.level], 12)?;
                }
                let change = segment.last().map_or(0., |p| r.value - p.level);
                let x = array![[
                    (r.value / scale).clamp(-1., 1.),
                    (change / speed).clamp(-1., 1.)
                ]];
                let (delta, snapshot) = model.predictions(&x)?;
                let (delta_fast, snapshot_fast) = faster.predictions(&x)?;
                let online = r.value + delta;
                let frozen = snapshot.map(|v| r.value + v);
                close(recorded.online, online);
                assert_eq!(recorded.frozen.is_some(), frozen.is_some());
                if let Some(v) = frozen {
                    close(recorded.frozen.unwrap(), v);
                }
                if feed == "traffic"
                    && let Some(check) = &mut lookback
                {
                    check.observe(&segment, r, poll.received_ms, &x)?;
                }
                segment.push(Example {
                    minute: poll.minute,
                    time: r.event_s,
                    issued: recorded.issued_ms,
                    x,
                    level: r.value,
                    online,
                    frozen,
                    faster: r.value + delta_fast,
                    faster_frozen: snapshot_fast.map(|v| r.value + v),
                });
            }
            let report = reports.iter().find(|r| r["feed"] == feed).unwrap();
            if let Some(saved) = &sensitivity {
                sensitivity::check(
                    py,
                    &scored,
                    &saved["feeds"][feed],
                    polls.last().unwrap().minute + 1,
                )?;
            }
            if let Some(saved) = &intervals {
                intervals::check(
                    py,
                    feed,
                    &answers,
                    saved,
                    endpoints.as_ref(),
                    preview.is_none(),
                )?;
            }
            if let Some(saved) = &holdout {
                split.check(feed, &saved["feeds"][feed]);
            }
            assert!(accepted > 0);
            assert_eq!(report["accepted"], accepted);
            assert_eq!(report["updates"], model.count);
            assert_eq!(report["scored"], compared);
            if compared == 0 && preview.is_some() {
                assert_eq!(report["errors"], serde_json::json!({}));
                continue;
            }
            assert!(compared > 0);
            for (i, method) in ["online", "frozen", "persistence"].iter().enumerate() {
                let errors = &report["errors"][method];
                close(
                    errors["mae"].as_f64().unwrap(),
                    absolute[i] / f64::from(compared),
                );
                close(
                    errors["rmse"].as_f64().unwrap(),
                    (squares[i] / f64::from(compared)).sqrt(),
                );
            }
        }
        if let Some(check) = lookback {
            check.finish();
        }
        let horizon = results.join("horizon.json");
        if preview.is_none() || horizon.try_exists()? {
            horizon::check(py, &polls, &horizon, preview.is_none())?;
        }
        let changes = results.join("changes.json");
        if preview.is_none() || changes.try_exists()? {
            changes::check(py, &polls, &changes, preview.is_none())?;
        }
        Ok(())
    })
}
