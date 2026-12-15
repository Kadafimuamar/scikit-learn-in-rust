#![cfg(feature = "reference")]

use numpy::ToPyArray;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use sklearn_rust::{
    Matrix, array,
    csr::{CsrMatrix, Features},
    feature_selection::VarianceThreshold,
};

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

fn scipy_csr<'py>(py: Python<'py>, x: &CsrMatrix) -> PyResult<Bound<'py, PyAny>> {
    let (offsets, indices, data) = x.clone().into_parts();
    let kwargs = PyDict::new(py);
    kwargs.set_item("shape", x.shape())?;
    py.import("scipy.sparse")?
        .getattr("csr_matrix")?
        .call(((data, indices, offsets),), Some(&kwargs))
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn sparse_variance_includes_implicit_zeros_and_corrects_rounded_centers() -> PyResult<()> {
    let m = 1e15_f64;
    let train = CsrMatrix::new(
        (4, 7),
        vec![0, 4, 8, 10, 12],
        vec![0, 1, 3, 6, 0, 1, 3, 6, 0, 1, 0, 1],
        vec![
            m,
            50.,
            0.,
            -10.,
            m.next_up(),
            60.,
            2.,
            10.,
            m,
            50.,
            m.next_up(),
            60.,
        ],
    )
    .unwrap();
    let held = CsrMatrix::new(
        (4, 7),
        vec![0, 3, 3, 4, 6],
        vec![0, 1, 4, 2, 3, 6],
        vec![2., -0., 99., 1., -8., 3.],
    )
    .unwrap();
    Python::initialize();
    Python::attach(|py| {
        let selector = py
            .import("sklearn.feature_selection")?
            .getattr("VarianceThreshold")?;
        let equal = py.import("numpy.testing")?.getattr("assert_array_equal")?;
        for cutoff in [0., 0.00390625, 0.75, 25.] {
            let fit = VarianceThreshold(cutoff).fit(&train).unwrap();
            let control = selector
                .call1((cutoff,))?
                .call_method1("fit", (scipy_csr(py, &train)?,))?;
            equal.call1((
                fit.variances().to_pyarray(py),
                control.getattr("variances_")?,
            ))?;
            equal.call1((fit.indices(), control.call_method1("get_support", (true,))?))?;
            let actual = fit.transform_sparse(&held).unwrap();
            let expected = control.call_method1("transform", (scipy_csr(py, &held)?,))?;
            let restored = fit.inverse_transform_sparse(&actual).unwrap();
            let inverse = control.call_method1("inverse_transform", (&expected,))?;
            for (a, b) in [(&actual, &expected), (&restored, &inverse)] {
                let compressed = b.call_method0("tocsr")?;
                let (offsets, columns, values) = a.clone().into_parts();
                assert_eq!(a.shape(), compressed.getattr("shape")?.extract()?);
                for (name, input) in [("indptr", offsets), ("indices", columns)] {
                    equal.call1((input, compressed.getattr(name)?))?;
                }
                equal.call1((values, compressed.getattr("data")?))?;
            }
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn sparse_empty_rows_and_dense_held_out_inverse() -> PyResult<()> {
    let x = Matrix::from_shape_fn((8191, 73), |(i, j)| {
        if i % 7 != 0 && (i * 83 + j * 17) % 149 == 0 {
            (j % 13) as f64 - 6.
        } else {
            0.
        }
    });
    let sparse = Features::from(&x).to_csr().unwrap();
    let held = Matrix::from_shape_fn((513, 73), |(i, j)| (i * 73 + j) as f64);
    Python::initialize();
    Python::attach(|py| {
        let selector = py
            .import("sklearn.feature_selection")?
            .getattr("VarianceThreshold")?;
        let equal = py.import("numpy.testing")?.getattr("assert_array_equal")?;
        for cutoff in [0., 0.05, 0.15] {
            let fit = VarianceThreshold(cutoff).fit(&sparse).unwrap();
            let control = selector
                .call1((cutoff,))?
                .call_method1("fit", (scipy_csr(py, &sparse)?,))?;
            equal.call1((
                fit.variances().to_pyarray(py),
                control.getattr("variances_")?,
            ))?;
            equal.call1((fit.indices(), control.call_method1("get_support", (true,))?))?;
            let z = fit.transform(&held).unwrap();
            let target = control.call_method1("transform", (held.to_pyarray(py),))?;
            equal.call1((z.to_pyarray(py), &target))?;
            equal.call1((
                fit.inverse_transform(&z).unwrap().to_pyarray(py),
                control.call_method1("inverse_transform", (&target,))?,
            ))?;
        }
        Ok(())
    })
}
