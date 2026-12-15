#![cfg(feature = "reference")]

//! Two adjacent representable readings expose a difference between estimators:
//! only some correct the sum of squares for rounding of the fitted mean.
use numpy::ToPyArray;
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::{
    Matrix, Vector, array, decomposition::IncrementalPCA, feature_selection::VarianceThreshold,
    naive_bayes::GaussianNB, preprocessing::StandardScaler,
};

fn readings() -> [Matrix; 2] {
    let a = 1e15_f64;
    let b = a.next_up();
    assert_eq!(b - a, 0.125);
    [
        array![[a, 0.], [b, 0.125]],
        array![[a, 0.], [a, 0.], [a, 0.], [b, 0.125]],
    ]
}

fn variance(py: Python<'_>, model: &Bound<'_, PyAny>, actual: Vector) -> PyResult<()> {
    let tolerance = PyDict::new(py);
    tolerance.set_item("rtol", 0.)?;
    tolerance.set_item("atol", 1e-18)?;
    py.import("numpy.testing")?.call_method(
        "assert_allclose",
        (actual.to_pyarray(py), model.getattr("var_")?),
        Some(&tolerance),
    )?;
    Ok(())
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn corrected_scaler_scatter_survives_an_unequal_merge() -> PyResult<()> {
    let [first, second] = readings();
    Python::initialize();
    Python::attach(|py| {
        let scaler = py
            .import("sklearn.preprocessing")?
            .getattr("StandardScaler")?;
        let fit = |x: &Matrix| scaler.call0()?.call_method1("fit", (x.to_pyarray(py),));
        let reference = fit(&first)?;
        let mut state = StandardScaler::fit(&first).unwrap();
        let shard = StandardScaler::fit(&second).unwrap();
        variance(py, &reference, state.variance())?;
        variance(py, &fit(&second)?, shard.variance())?;
        assert_eq!(state.scale(), array![1., 0.0625]);
        reference.call_method1("partial_fit", (second.to_pyarray(py),))?;
        let mut merged = state.clone();
        merged.merge(&shard).unwrap();
        state.partial_fit(&second).unwrap();
        assert_eq!(merged.variance(), state.variance());
        assert_eq!(state.count(), 6);
        variance(py, &reference, state.variance())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn incremental_pca_tracks_the_corrected_variance_at_each_boundary() -> PyResult<()> {
    let [first, second] = readings();
    Python::initialize();
    Python::attach(|py| {
        let reference = py
            .import("sklearn.decomposition")?
            .getattr("IncrementalPCA")?
            .call1((1,))?;
        let mut model = IncrementalPCA::new(1).fit_matrix(&first).unwrap();
        reference.call_method1("partial_fit", (first.to_pyarray(py),))?;
        variance(py, &reference, model.var())?;
        model.partial_fit(&second).unwrap();
        reference.call_method1("partial_fit", (second.to_pyarray(py),))?;
        variance(py, &reference, model.var())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn gaussian_likelihoods_use_deviations_from_the_rounded_mean() -> PyResult<()> {
    let a = 1e15_f64;
    let x = array![[a], [a.next_up()], [a + 0.25], [a + 0.5]];
    let y = array![0, 0, 1, 1];
    let queries = array![[a], [a + 0.125], [a + 0.25]];
    let model = GaussianNB::fit(&x, &y).unwrap();
    Python::initialize();
    Python::attach(|py| {
        let reference = py
            .import("sklearn.naive_bayes")?
            .getattr("GaussianNB")?
            .call0()?;
        reference.call_method1("fit", (x.to_pyarray(py), y.to_pyarray(py)))?;
        let expected = reference.call_method1("predict_proba", (queries.to_pyarray(py),))?;
        let actual = model.predict_proba(&queries).unwrap();
        let tolerance = PyDict::new(py);
        tolerance.set_item("rtol", 0.)?;
        tolerance.set_item("atol", 1e-12)?;
        py.import("numpy.testing")?.call_method(
            "assert_allclose",
            (actual.to_pyarray(py), expected),
            Some(&tolerance),
        )?;
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn variance_mask_uses_ordinary_population_variance_at_a_positive_threshold() -> PyResult<()> {
    let [x, _] = readings();
    let mask = VarianceThreshold(0.005).fit(&x).unwrap();
    Python::initialize();
    Python::attach(|py| {
        let reference = py
            .import("sklearn.feature_selection")?
            .getattr("VarianceThreshold")?
            .call1((0.005,))?;
        reference.call_method1("fit", (x.to_pyarray(py),))?;
        let checks = py.import("numpy.testing")?;
        checks.call_method1(
            "assert_array_equal",
            (
                mask.variances().to_pyarray(py),
                reference.getattr("variances_")?,
            ),
        )?;
        checks.call_method1(
            "assert_array_equal",
            (
                mask.transform(&x).unwrap().to_pyarray(py),
                reference.call_method1("transform", (x.to_pyarray(py),))?,
            ),
        )?;
        assert_eq!(mask.indices(), &[0]);
        Ok(())
    })
}
