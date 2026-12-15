#![cfg(feature = "reference")]

//! Compare successive coordinate changes with a frozen scikit-learn predictor.
use numpy::{PyReadonlyArray1, PyReadonlyArray2, ToPyArray};
use pyo3::prelude::*;
use sklearn_rust::{Axis, array, linear_model::LinearRegression, preprocessing::StandardScaler};

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn rebased_snapshots_match_frozen_raw_predictions_through_drift() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let version: String = py.import("sklearn")?.getattr("__version__")?.extract()?;
        assert_eq!(version, "1.10.0");
        let train = array![
            [9., 4., 0.25],
            [11., 9., 0.5],
            [8., 6., 1.25],
            [12., 3., 0.75],
            [10., 8., 1.5],
            [13., 5., 1.]
        ];
        let y = array![4., -1., 3., 9., 6., 7.];
        let probes = array![
            [9.5, 7., 0.4],
            [24., -5., 3.],
            [67., 12., -2.],
            [-6., 2., 0.3]
        ];
        let raw = probes.to_pyarray(py);
        let upstream = py
            .import("sklearn.preprocessing")?
            .getattr("StandardScaler")?
            .call0()?;
        let standardized = upstream.call_method1("fit_transform", (train.to_pyarray(py),))?;
        let regression = py
            .import("sklearn.linear_model")?
            .getattr("LinearRegression")?
            .call0()?
            .call_method1("fit", (standardized, y.to_pyarray(py)))?;
        // Freeze predictions before updating either scaler. The reference does
        // not use the Rust coefficients or repeat the change-of-variables formula.
        let baseline = upstream.call_method1("transform", (&raw,))?;
        let expected = regression
            .call_method1("predict", (baseline,))?
            .extract::<PyReadonlyArray1<'_, f64>>()?;
        let expected = expected.as_slice()?;
        assert_eq!(expected.len(), probes.nrows());

        let mut scaler = StandardScaler::fit(&train).unwrap();
        let mut snapshot = LinearRegression
            .fit(&scaler.transform(&train).unwrap(), &y)
            .unwrap();
        let stream = array![
            [10.5, 5., 0.6],
            [8.5, 7., 1.2],
            [65., -20., 8.],
            [72., -9., 6.],
            [59., -14., 7.],
            [-8., 21., -1.],
            [-3., 18., -0.5],
            [11., 6., 1.5]
        ];
        for (step, row) in stream.rows().into_iter().enumerate() {
            let mut next = scaler.clone();
            next.partial_fit_one(row).unwrap();
            snapshot = scaler.rebase_linear_model(&snapshot, &next).unwrap();
            scaler = next;
            let actual = snapshot
                .predict(&scaler.transform(&probes).unwrap())
                .unwrap();

            // Also evaluate the snapshot on independently updated coordinates.
            upstream.call_method1("partial_fit", (row.insert_axis(Axis(0)).to_pyarray(py),))?;
            let updated = upstream
                .call_method1("transform", (&raw,))?
                .extract::<PyReadonlyArray2<'_, f64>>()?;
            for (i, &target) in expected.iter().enumerate() {
                let independent = snapshot.predict_one(updated.as_array().row(i)).unwrap();
                for prediction in [actual[i], independent] {
                    assert!(
                        (prediction - target).abs() <= 1e-10 * (1. + target.abs()),
                        "step {step}, probe {i}: Rust {prediction} vs scikit-learn {target}"
                    );
                }
            }
        }
        Ok(())
    })
}
