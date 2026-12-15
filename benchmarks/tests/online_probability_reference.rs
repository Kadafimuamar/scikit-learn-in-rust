#![cfg(feature = "reference")]
//! In the pinned reference environment: `cargo test -p sklearn-bench --features
//! reference --test online_probability_reference -- --ignored --test-threads=1`.

use numpy::{IntoPyArray, ToPyArray};
use pyo3::{
    prelude::*,
    types::{PyDict, PySlice},
};
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Labels, Vector,
    metrics::native::{BinaryCalibration, brier_score_loss},
};

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-12, "{actual} vs {expected}");
}

fn compare<'py>(
    py: Python<'py>,
    edges: &Bound<'py, PyAny>,
    state: &BinaryCalibration,
    actual: &Labels,
    probability: &Vector,
) -> PyResult<()> {
    let y = actual.mapv(|label| label as i64).into_pyarray(py);
    let p = probability.to_pyarray(py);
    let kwargs = PyDict::new(py);
    kwargs.set_item("pos_label", 1)?;
    let loss = py
        .import("sklearn.metrics")?
        .call_method("brier_score_loss", (&y, &p), Some(&kwargs))?
        .extract::<f64>()?;
    assert_eq!(state.count(), actual.len());
    close(brier_score_loss(actual, probability).unwrap(), loss);
    close(state.brier_score_loss().unwrap(), loss);

    let bins = state.bins().len();
    kwargs.set_item("n_bins", bins)?;
    kwargs.set_item("strategy", "uniform")?;
    let curve = py.import("sklearn.calibration")?.call_method(
        "calibration_curve",
        (&y, &p),
        Some(&kwargs),
    )?;
    let observed: Vec<f64> = curve.get_item(0)?.call_method0("tolist")?.extract()?;
    let predicted: Vec<f64> = curve.get_item(1)?.call_method0("tolist")?.extract()?;

    // calibration_curve omits empty bins and doesn't return counts.
    // Ask NumPy for their exact positions, including ties at linspace edges.
    let np = py.import("numpy")?;
    let ids = np.call_method1("searchsorted", (edges, &p))?;
    let counts: Vec<usize> = np
        .call_method1("bincount", (&ids,))?
        .call_method0("tolist")?
        .extract()?;
    assert_eq!(counts.len(), bins); // every prefix includes p = 1
    assert!(counts.contains(&0));
    let positive_counts: Vec<usize> = np
        .call_method1("bincount", (&ids, &y))?
        .call_method0("tolist")?
        .extract::<Vec<f64>>()?
        .into_iter()
        .map(|n| n as usize)
        .collect();
    for ([neg, pos], (&count, expected)) in
        state.class_counts().zip(counts.iter().zip(positive_counts))
    {
        assert_eq!([neg, pos], [count - expected, expected]);
    }
    let mut j = 0;
    let mut means = vec![0.; bins];
    let mut fractions = vec![0.; bins];
    for (i, (bin, count)) in state.bins().zip(counts).enumerate() {
        assert_eq!(bin.count, count);
        if count == 0 {
            assert_eq!(bin.mean_prediction, None);
            assert_eq!(bin.observed_fraction, None);
        } else {
            close(bin.observed_fraction.unwrap(), observed[j]);
            close(bin.mean_prediction.unwrap(), predicted[j]);
            means[i] = predicted[j];
            fractions[i] = observed[j];
            j += 1;
        }
    }
    assert_eq!(j, observed.len());
    assert_eq!(j, predicted.len());

    // Expand sklearn's calibration curve back to the original row order.
    // Edges and assignments come from NumPy, including exact ties.
    let bins: Vec<usize> = ids.call_method0("tolist")?.extract()?;
    let grouped: Vec<f64> = bins.iter().map(|&i| means[i]).collect();
    let pos = PyDict::new(py);
    pos.set_item("pos_label", 1)?;
    let grouped_loss: f64 = py
        .import("sklearn.metrics")?
        .call_method("brier_score_loss", (&y, grouped.to_pyarray(py)), Some(&pos))?
        .extract()?;
    let rate: f64 = y.call_method0("mean")?.extract()?;
    let n = actual.len() as f64;
    let d = state.decomposition().unwrap();
    close(d.uncertainty, rate * (1. - rate));
    close(
        d.resolution,
        bins.iter()
            .map(|&i| (fractions[i] - rate).powi(2))
            .sum::<f64>()
            / n,
    );
    close(
        d.reliability,
        bins.iter()
            .map(|&i| (means[i] - fractions[i]).powi(2))
            .sum::<f64>()
            / n,
    );
    close(d.grouped_brier, grouped_loss);
    close(d.within_bin, loss - grouped_loss);
    close(
        d.uncertainty - d.resolution + d.reliability + d.within_bin,
        loss,
    );
    Ok(())
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn skewed_forecasts_and_uniform_edge_ties_after_restarts() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let version: String = py.import("sklearn")?.getattr("__version__")?.extract()?;
        assert_eq!(version, "1.10.0");
        let np = py.import("numpy")?;
        for (seed, bins, index) in [(83, 10, 3), (421, 7, 5), (71, 49, 19)] {
            let mut rng = StdRng::seed_from_u64(seed);
            let grid = np.call_method1("linspace", (0., 1., bins + 1))?;
            let edge = grid.get_item(index)?.extract::<f64>()?;
            let edges = grid.get_item(PySlice::new(py, 1, bins as isize, 1))?;
            let mut probabilities = vec![0., 1., edge.next_down(), edge, edge, edge.next_up()];
            probabilities.extend((0..497).map(|_| {
                if rng.random_bool(0.08) {
                    rng.random_range(0.96..1.)
                } else {
                    rng.random_range(0.0..0.04)
                }
            }));
            let labels: Vec<_> = probabilities
                .iter()
                .map(|&p| usize::from(rng.random_bool(p)))
                .collect();
            let mut state = BinaryCalibration::new(bins).unwrap();
            let mut start = 0;
            for end in [2, 6, 57, 60, probabilities.len()] {
                let y = Labels::from_vec(labels[start..end].to_vec());
                let p = Vector::from_vec(probabilities[start..end].to_vec());
                if start == 0 {
                    for (&label, &probability) in y.iter().zip(&p) {
                        state.partial_fit_one(label, probability).unwrap();
                    }
                } else if start == 2 {
                    // Assign edge ties using the reconstructed uniform grid.
                    state.partial_fit(&y, &p).unwrap();
                } else {
                    state
                        .merge(&BinaryCalibration::from_batch(&y, &p, bins).unwrap())
                        .unwrap();
                }
                // Check the restored state against scikit-learn on the entire
                // raw prefix, then continue from that state for the next shard.
                let bytes = serde_json::to_vec(&state).unwrap();
                state = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(serde_json::to_vec(&state).unwrap(), bytes);
                compare(
                    py,
                    &edges,
                    &state,
                    &Labels::from_vec(labels[..end].to_vec()),
                    &Vector::from_vec(probabilities[..end].to_vec()),
                )?;
                start = end;
            }
        }
        Ok(())
    })
}
