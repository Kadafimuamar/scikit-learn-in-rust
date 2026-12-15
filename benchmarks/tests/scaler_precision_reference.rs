#![cfg(feature = "reference")]

//! Distinguish a numerically constant feature from an exactly constant one.
use numpy::ToPyArray;
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::{Matrix, Vector, array, preprocessing::StandardScaler};

fn compare(
    py: Python<'_>,
    native: &StandardScaler,
    reference: &Bound<'_, PyAny>,
    probes: &Matrix,
) -> PyResult<()> {
    let checks = py.import("numpy.testing")?;
    // No relative tolerance on a mean of 1e15: even one ULP matters here.
    for (name, actual) in [
        ("mean_", native.mean().clone()),
        ("var_", native.variance()),
        ("scale_", native.scale()),
    ] {
        checks.call_method1(
            "assert_array_equal",
            (actual.to_pyarray(py), reference.getattr(name)?, name),
        )?;
    }
    let expected = reference.call_method1("transform", (probes.to_pyarray(py),))?;
    let actual = native.transform(probes).unwrap();
    let tolerance = PyDict::new(py);
    tolerance.set_item("atol", 1e-14)?;
    tolerance.set_item("rtol", 0.)?;
    checks.call_method(
        "assert_allclose",
        (actual.to_pyarray(py), expected),
        Some(&tolerance),
    )?;
    let mut buf = Vector::zeros(probes.ncols());
    for (probe, batch) in probes.rows().into_iter().zip(actual.rows()) {
        native.transform_one_into(probe, buf.view_mut()).unwrap();
        assert_eq!(buf, batch);
    }
    Ok(())
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn near_constant_scale_changes_without_discarding_variance() -> PyResult<()> {
    let offset = 1e15;
    // Same small spread at zero; same large offset with an obvious spread.
    let batch = |d: f64| {
        array![
            [offset - d, -0.25, -offset - 8.],
            [offset + d, 0.25, -offset + 8.],
            [offset - d, -0.25, -offset - 8.],
            [offset + d, 0.25, -offset + 8.],
        ]
    };
    let first = batch(0.25);
    let second = batch(4.);
    let probes = array![
        [offset + 0.5, 0.5, -offset + 2.],
        [offset - 3., -0.125, -offset - 4.]
    ];
    Python::initialize();
    Python::attach(|py| {
        assert_eq!(
            py.import("sklearn")?
                .getattr("__version__")?
                .extract::<String>()?,
            "1.10.0"
        );
        let reference = py
            .import("sklearn.preprocessing")?
            .getattr("StandardScaler")?
            .call0()?;
        reference.call_method1("fit", (first.to_pyarray(py),))?;
        let mut native = StandardScaler::fit(&first).unwrap();
        compare(py, &native, &reference, &probes)?;
        reference.call_method1("partial_fit", (second.to_pyarray(py),))?;
        native.partial_fit(&second).unwrap();
        compare(py, &native, &reference, &probes)
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn variance_that_rounds_to_zero_uses_unit_scale() -> PyResult<()> {
    let tiny = f64::from_bits(1).sqrt();
    let x = array![[tiny], [0.], [0.], [0.]];
    let native = StandardScaler::fit(&x).unwrap();
    Python::initialize();
    Python::attach(|py| {
        let reference = py
            .import("sklearn.preprocessing")?
            .getattr("StandardScaler")?
            .call0()?;
        reference.call_method1("fit", (x.to_pyarray(py),))?;
        compare(py, &native, &reference, &array![[2.], [-1.]])
    })
}
