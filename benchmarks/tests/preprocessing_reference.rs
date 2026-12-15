#![cfg(feature = "reference")]

use numpy::{
    PyReadonlyArray1, PyReadonlyArray2, ToPyArray,
    ndarray::{ArrayView, Dimension},
};
use pyo3::prelude::*;
use sklearn_rust::{array, preprocessing::StandardScaler};

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn standard_scaler_constant_column_matches_sklearn() -> PyResult<()> {
    Python::initialize();
    let x = array![
        [1.0, 5.0, -2.0],
        [2.0, 5.0, 0.0],
        [3.0, 5.0, 2.0],
        [6.0, 5.0, 4.0],
    ];
    let held_out = array![[0.0, 5.0, 1.0], [9.0, 8.0, -4.0]];

    let scaler = StandardScaler::fit(&x).unwrap();
    let transformed = scaler.transform(&held_out).unwrap();

    Python::attach(|py| {
        let reference = py
            .import("sklearn.preprocessing")?
            .getattr("StandardScaler")?
            .call0()?;
        reference.call_method1("fit", (x.to_pyarray(py),))?;

        let expected_mean: Vec<f64> = reference
            .getattr("mean_")?
            .call_method0("tolist")?
            .extract()?;
        let expected_scale: Vec<f64> = reference
            .getattr("scale_")?
            .call_method0("tolist")?
            .extract()?;
        let expected_transformed: Vec<Vec<f64>> = reference
            .call_method1("transform", (held_out.to_pyarray(py),))?
            .call_method0("tolist")?
            .extract()?;

        assert_eq!(scaler.mean().len(), expected_mean.len());
        for (a, b) in scaler.mean().iter().zip(expected_mean) {
            assert!((a - b).abs() < 1e-12, "mean: {a} vs {b}");
        }

        assert_eq!(scaler.scale().len(), expected_scale.len());
        for (a, b) in scaler.scale().iter().zip(expected_scale) {
            assert!((a - b).abs() < 1e-12, "scale: {a} vs {b}");
        }

        assert_eq!(transformed.nrows(), expected_transformed.len());
        for (i, row) in expected_transformed.iter().enumerate() {
            assert_eq!(transformed.ncols(), row.len());
            for (j, b) in row.iter().enumerate() {
                let a = transformed[[i, j]];
                assert!((a - b).abs() < 1e-12, "transform[{i}, {j}]: {a} vs {b}");
            }
        }
        Ok(())
    })
}

fn close<D: Dimension>(
    step: usize,
    name: &str,
    actual: ArrayView<'_, f64, D>,
    expected: ArrayView<'_, f64, D>,
) {
    assert_eq!(actual.shape(), expected.shape(), "step {step}, {name}");
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() < 1e-12,
            "step {step}, {name}[{i}]: {a} vs {b}"
        );
    }
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn standard_scaler_constant_to_varying_partial_fit_matches_sklearn() -> PyResult<()> {
    let initial = array![
        [1., 7., -2., 5.],
        [3., 7., 0., 5.],
        [5., 7., 4., 5.],
        [9., 7., 6., 5.]
    ];
    let still_constant = array![[11., 7., 8., 5.], [13., 7., 10., 5.]];
    let starts_varying = array![[15., 9., 12., 5.], [17., 11., 14., 5.]];
    // Reuse both probes at every boundary, including values different from
    // each training constant. The fourth feature stays constant throughout.
    let probes = array![[-1., 7., 2., 5.], [11., 10., -4., 8.]];
    let mut scaler = StandardScaler::fit(&initial).unwrap();

    Python::initialize();
    Python::attach(|py| {
        let version: String = py.import("sklearn")?.getattr("__version__")?.extract()?;
        assert_eq!(version, "1.10.0");
        let reference = py
            .import("sklearn.preprocessing")?
            .getattr("StandardScaler")?
            .call0()?;
        reference.call_method1("fit", (initial.to_pyarray(py),))?;

        for (step, (batch, count)) in [
            (None, 4),
            (Some(&still_constant), 6),
            (Some(&starts_varying), 8),
        ]
        .into_iter()
        .enumerate()
        {
            if let Some(batch) = batch {
                scaler.partial_fit(batch).unwrap();
                reference.call_method1("partial_fit", (batch.to_pyarray(py),))?;
            }
            assert_eq!(scaler.count(), count, "step {step}");
            assert_eq!(
                scaler.count() as f64,
                reference.getattr("n_samples_seen_")?.extract::<f64>()?,
                "step {step}"
            );
            let mean: PyReadonlyArray1<'_, f64> = reference.getattr("mean_")?.extract()?;
            let variance: PyReadonlyArray1<'_, f64> = reference.getattr("var_")?.extract()?;
            let scale: PyReadonlyArray1<'_, f64> = reference.getattr("scale_")?.extract()?;
            close(step, "mean", scaler.mean().view(), mean.as_array());
            close(
                step,
                "variance",
                scaler.variance().view(),
                variance.as_array(),
            );
            close(step, "scale", scaler.scale().view(), scale.as_array());
            let actual = scaler.transform(&probes).unwrap();
            let expected: PyReadonlyArray2<'_, f64> = reference
                .call_method1("transform", (probes.to_pyarray(py),))?
                .extract()?;
            close(step, "transform", actual.view(), expected.as_array());

            assert_eq!(scaler.variance()[3], 0.);
            assert_eq!(scaler.scale()[3], 1.);
            assert_eq!(actual[[0, 3]], 0.);
            assert_eq!(actual[[1, 3]], 3.);
            if step < 2 {
                assert_eq!(scaler.variance()[1], 0.);
                assert_eq!(scaler.scale()[1], 1.);
                assert_eq!(actual[[0, 1]], 0.);
                assert_eq!(actual[[1, 1]], 3.);
            } else {
                assert!(scaler.variance()[1] > 0.);
                assert!((scaler.scale()[1] - scaler.variance()[1].sqrt()).abs() < 1e-12);
            }
        }
        Ok(())
    })
}
