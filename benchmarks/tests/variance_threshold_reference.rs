#![cfg(feature = "reference")]

use numpy::ToPyArray;
use pyo3::{exceptions::PyValueError, prelude::*};
use sklearn_rust::{Matrix, array, feature_selection::VarianceThreshold};

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn only_zero_cutoffs_cap_the_statistic_at_the_training_range() -> PyResult<()> {
    let tiny = 2_f64.powi(-510);
    let x = array![[-10., 1., 7., -tiny, 1.], [10., 2., 7., tiny, -1.]];
    let held_out = array![[0., 8., -1., 3., 2.], [0., -3., 42., 2., 0.]];
    Python::initialize();
    Python::attach(|py| {
        let selector = py
            .import("sklearn.feature_selection")?
            .getattr("VarianceThreshold")?;
        let check = py.import("numpy.testing")?.getattr("assert_array_equal")?;
        for cutoff in [0., -0., tiny * tiny, 0.25, 0.5, 1., 20.] {
            let expected = selector
                .call1((cutoff,))?
                .call_method1("fit", (x.to_pyarray(py),))?;
            let mask = VarianceThreshold(cutoff).fit(&x).unwrap();
            check.call1((
                mask.variances().to_pyarray(py),
                expected.getattr("variances_")?,
            ))?;
            check.call1((
                mask.indices(),
                expected.call_method1("get_support", (true,))?,
            ))?;
            check.call1((
                mask.transform(&held_out).unwrap().to_pyarray(py),
                expected.call_method1("transform", (held_out.to_pyarray(py),))?,
            ))?;
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn constant_roundoff_is_guarded_only_at_zero() -> PyResult<()> {
    // Adding 0.1 three times gives a slightly different rounded center.
    let x = array![[0.1, 0.], [0.1, -1.], [0.1, 1.]];
    Python::initialize();
    Python::attach(|py| {
        let selector = py
            .import("sklearn.feature_selection")?
            .getattr("VarianceThreshold")?;
        let check = py.import("numpy.testing")?.getattr("assert_array_equal")?;
        for cutoff in [0., 1e-36] {
            let expected = selector
                .call1((cutoff,))?
                .call_method1("fit", (x.to_pyarray(py),))?;
            let mask = VarianceThreshold(cutoff).fit(&x).unwrap();
            check.call1((
                mask.variances().to_pyarray(py),
                expected.getattr("variances_")?,
            ))?;
            check.call1((
                mask.indices(),
                expected.call_method1("get_support", (true,))?,
            ))?;
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn empty_support_is_a_fit_error() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let selector = py
            .import("sklearn.feature_selection")?
            .getattr("VarianceThreshold")?;
        for (cutoff, x) in [
            (0., Matrix::from_elem((3, 2), 0.1)),
            (0., array![[0., 1.]]),
            (0., array![[0.], [f64::from_bits(1)]]),
            (100., array![[-10., 1.], [10., 2.]]),
        ] {
            let error = selector
                .call1((cutoff,))?
                .call_method1("fit", (x.to_pyarray(py),))
                .unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
            assert_eq!(
                VarianceThreshold(cutoff).fit(&x).err(),
                Some("no features exceed the variance threshold")
            );
        }
        Ok(())
    })
}
