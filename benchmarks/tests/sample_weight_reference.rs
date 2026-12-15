#![cfg(feature = "reference")]

//! An all-zero vector is different from a signed vector with a zero sum.
use anyhow::{Error, Result};
use numpy::ToPyArray;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use sklearn_rust::{Matrix, Vector, array, cluster::DBSCAN, kernel_ridge::KernelRidge};

fn check_zero_error(py: Python<'_>, error: PyErr) {
    assert!(error.is_instance_of::<PyValueError>(py));
    assert!(error.to_string().contains("at least one non-zero"));
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn kernel_ridge_zero_and_single_contributor() -> Result<()> {
    let x = array![[1., 2.], [-1., 4.], [3., -2.]];
    let y = array![[1., -1.], [2., 7.], [-1., 0.]];
    let q = array![[0.5, 1.], [-2., 0.], [2., -3.]];
    let ridge = KernelRidge::default();
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let model = py
            .import("sklearn.kernel_ridge")?
            .getattr("KernelRidge")?
            .call0()?;
        let fit = |w: &Vector| {
            model.call_method1(
                "fit",
                (x.to_pyarray(py), y.to_pyarray(py), w.to_pyarray(py)),
            )
        };
        let w = array![0., -0., 0.];
        check_zero_error(py, fit(&w).unwrap_err());
        assert!(ridge.fit_targets(&x, &y, Some(&w), None).is_err());

        let w = array![0., 1.5, 0.];
        let expected = fit(&w)?;
        let actual = ridge
            .fit_targets(&x, &y, Some(&w), None)
            .map_err(Error::msg)?;
        let close = py.import("numpy.testing")?.getattr("assert_allclose")?;
        let tol = PyDict::new(py);
        tol.set_item("rtol", 0.)?;
        tol.set_item("atol", 1e-12)?;
        close.call(
            (
                actual.dual_coef.to_pyarray(py),
                expected.getattr("dual_coef_")?,
            ),
            Some(&tol),
        )?;
        let predictions = actual.predict_targets(&q).map_err(Error::msg)?;
        close.call(
            (
                predictions.to_pyarray(py),
                expected.call_method1("predict", (q.to_pyarray(py),))?,
            ),
            Some(&tol),
        )?;
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn dbscan_zero_inhibitory_and_cancelling_weights() -> Result<()> {
    // Separate groups, each with a duplicate, an exact-radius boundary
    // and an isolated row. Negative weight can turn a core into a border.
    const OFFSETS: [f64; 5] = [0., 0., 1., 2., 5.];
    let x = Matrix::from_shape_fn((10_000, 1), |(i, _)| (i / 5 * 8) as f64 + OFFSETS[i % 5]);
    let db = DBSCAN::new(1.).with_min_samples(3);
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let opts = PyDict::new(py);
        opts.set_item("eps", db.eps)?;
        opts.set_item("min_samples", db.min_samples)?;
        let model = py
            .import("sklearn.cluster")?
            .getattr("DBSCAN")?
            .call((), Some(&opts))?;
        let features = x.to_pyarray(py);
        let fit = |w: &Vector| model.call_method1("fit", (&features, py.None(), w.to_pyarray(py)));
        let zeros = Vector::zeros(x.nrows());
        check_zero_error(py, fit(&zeros).unwrap_err());
        assert!(db.fit_with_sample_weight(&x, &zeros).is_err());

        let equal = py.import("numpy.testing")?.getattr("assert_array_equal")?;
        for weights in [
            [1., 1., 1., 1., 1.],
            [1., 1., 1., -1., 3.],
            [1., 1., -1., 4., -5.],
            [-1., 0., 0., 0., 0.],
        ] {
            let w = Vector::from_shape_fn(x.nrows(), |i| weights[i % weights.len()]);
            let expected = fit(&w)?;
            let actual = db.fit_with_sample_weight(&x, &w).map_err(Error::msg)?;
            equal.call1((actual.labels.to_pyarray(py), expected.getattr("labels_")?))?;
            equal.call1((
                actual.core_sample_indices,
                expected.getattr("core_sample_indices_")?,
            ))?;
            equal.call1((
                actual.components.to_pyarray(py),
                expected.getattr("components_")?,
            ))?;
        }
        Ok(())
    })
}
