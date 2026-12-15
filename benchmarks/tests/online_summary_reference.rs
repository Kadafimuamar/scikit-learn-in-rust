#![cfg(feature = "reference")]
//! Recompute all metrics from the original observations after each Rust
//! checkpoint. Run with `cargo xtask reference online_summary_reference`.
use numpy::ToPyArray;
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::{
    Matrix, Vector,
    metrics::native::{RegressionMetric::*, RegressionStats},
};

fn compare(
    py: Python<'_>,
    state: &RegressionStats,
    y: Matrix,
    p: Matrix,
    w: Option<Vector>,
) -> PyResult<()> {
    assert_eq!(state.count(), y.nrows());
    let args = (y.to_pyarray(py), p.to_pyarray(py));
    let metrics = py.import("sklearn.metrics")?;
    for (metric, name) in [
        (Mae, "mean_absolute_error"),
        (Mse, "mean_squared_error"),
        (Rmse, "root_mean_squared_error"),
        (Mape, "mean_absolute_percentage_error"),
        (R2, "r2_score"),
        (ExplainedVariance, "explained_variance_score"),
        (Pinball(0.9), "mean_pinball_loss"),
    ] {
        let options = PyDict::new(py);
        options.set_item("multioutput", "raw_values")?;
        if let Some(weights) = &w {
            options.set_item("sample_weight", weights.to_pyarray(py))?;
        }
        if let Pinball(q) = metric {
            options.set_item("alpha", q)?;
        }
        let expected: Vec<f64> = metrics
            .call_method(name, (&args.0, &args.1), Some(&options))?
            .call_method0("tolist")?
            .extract()?;
        let native = state.raw_values(metric, true).unwrap();
        assert_eq!(native.len(), expected.len());
        for (&a, b) in native.iter().zip(expected) {
            assert!(
                (a - b).abs() <= 1e-12 * b.abs().max(1.),
                "{name} at {}: {a} vs {b}",
                state.count()
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn traffic_transitions_after_scalar_and_weighted_restarts() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let version: String = py.import("sklearn")?.getattr("__version__")?.extract()?;
        assert_eq!(version, "1.10.0");
        let levels: Vec<f64> =
            csv::Reader::from_reader(include_bytes!("../../cli/examples/traffic.csv").as_slice())
                .deserialize::<(u64, f64)>()
                .map(|record| record.unwrap().1)
                .collect();
        assert_eq!(levels.len(), 36);
        // First output: actual level. Second: signed departure from 120,
        // including exact zeros. Predict both from the preceding reading.
        let data = |start: usize, end: usize, shift: usize, columns: usize| {
            Matrix::from_shape_fn((end - start, columns), |(i, j)| {
                levels[start + i + shift] - 120. * j as f64
            })
        };
        let weights = |start: usize, end: usize| {
            Vector::from_iter((start..end).map(|i| [1., 0.5, 2., 0., 0.][i % 5]))
        };
        let mut single = RegressionStats::default();
        let mut weighted = RegressionStats::default();
        let mut start = 0;
        for end in [3, 5, 11, 23, 35] {
            for pair in levels[start..=end].windows(2) {
                single.partial_fit_one(pair[1], pair[0]).unwrap();
            }
            let shard = RegressionStats::from_weighted(
                &data(start, end, 1, 2),
                &data(start, end, 0, 2),
                &weights(start, end),
            )
            .unwrap();
            weighted.merge(&shard).unwrap();
            for state in [&mut single, &mut weighted] {
                *state = serde_json::from_slice(&serde_json::to_vec(state).unwrap()).unwrap();
            }
            compare(py, &single, data(0, end, 1, 1), data(0, end, 0, 1), None)?;
            compare(
                py,
                &weighted,
                data(0, end, 1, 2),
                data(0, end, 0, 2),
                Some(weights(0, end)),
            )?;
            start = end;
        }
        Ok(())
    })
}
