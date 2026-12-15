#![cfg(feature = "reference")]

use numpy::ToPyArray;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use sklearn_rust::{
    Axis, Matrix, array,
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
fn dense_variance_follows_reduction_order_across_layouts() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let selector = py
            .import("sklearn.feature_selection")?
            .getattr("VarianceThreshold")?;
        let equal = py.import("numpy.testing")?.getattr("assert_array_equal")?;
        // Four columns put the former 65,536-element block boundary at
        // 16,384 rows. A first NaN in the final row exercises recovery
        // from a saved, nonzero prefix without restarting the sum.
        for rows in [127, 128, 129, 16_383, 16_384, 16_385, 100_000, 100_003] {
            for first_missing in [None, Some(0), Some(rows - 1)] {
                let reading = |i: usize, j| match j {
                    0 if first_missing.is_some() && i + 1 == rows => f64::NAN,
                    1 if first_missing.is_some_and(|k| i >= k && (i - k).is_multiple_of(31)) => {
                        f64::NAN
                    }
                    0 => 0.1,
                    1 => 1e12 + (i % 2) as f64,
                    2 => (i % 37) as f64 / 10.,
                    _ => 2. * (i % 2) as f64,
                };
                for columns_first in [false, true] {
                    let mut x = Matrix::from_shape_fn((rows, 4), |(i, j)| reading(i, j));
                    if columns_first {
                        x = x.t().as_standard_layout().into_owned().reversed_axes();
                    }
                    let data = x.to_pyarray(py);
                    for cutoff in [0., 1e-26, 0.4] {
                        let expected = selector.call1((cutoff,))?.call_method1("fit", (&data,))?;
                        let actual = VarianceThreshold(cutoff).fit(&x).unwrap();
                        let context = format!(
                            "rows={rows} F={columns_first} first_missing={first_missing:?} cutoff={cutoff}"
                        );
                        equal.call1((
                            actual.variances().to_pyarray(py),
                            expected.getattr("variances_")?,
                            &context,
                        ))?;
                        equal.call1((
                            actual.indices(),
                            expected.call_method1("get_support", (true,))?,
                            &context,
                        ))?;
                    }
                }
            }
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn single_column_uses_pairwise_sums_even_in_padded_rows() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let selector = py
            .import("sklearn.feature_selection")?
            .getattr("VarianceThreshold")?;
        let mut x = Matrix::from_shape_fn((100_003, 2), |(i, j)| {
            if j == 1 {
                f64::INFINITY
            } else {
                1e8 + (i % 37) as f64 / 10.
            }
        });
        x.slice_axis_inplace(Axis(1), (..1).into());
        x.invert_axis(Axis(0));
        for missing in [false, true] {
            if missing {
                x[[8192, 0]] = f64::NAN;
            }
            let data = x.to_pyarray(py);
            let expected = selector.call0()?.call_method1("fit", (&data,))?;
            let cutoff: f64 = expected.getattr("variances_")?.get_item(0)?.extract()?;
            let actual = VarianceThreshold(0.).fit(&x).unwrap();
            assert_eq!(actual.variances()[0], cutoff);
            assert!(VarianceThreshold(cutoff).fit(&x).is_err());
            assert!(VarianceThreshold(cutoff.next_down()).fit(&x).is_ok());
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

fn scipy_csr<'py, const ALLOW_NAN: bool>(
    py: Python<'py>,
    x: &CsrMatrix<ALLOW_NAN>,
) -> PyResult<Bound<'py, PyAny>> {
    let (offsets, indices, data) = x.clone().into_parts();
    let kwargs = PyDict::new(py);
    kwargs.set_item("shape", x.shape())?;
    py.import("scipy.sparse")?
        .getattr("csr_matrix")?
        .call(((data, indices, offsets),), Some(&kwargs))
}

fn equal_csr<const ALLOW_NAN: bool>(
    x: &CsrMatrix<ALLOW_NAN>,
    expected: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let equal = expected
        .py()
        .import("numpy.testing")?
        .getattr("assert_array_equal")?;
    let compressed = expected.call_method0("tocsr")?;
    let (offsets, columns, values) = x.clone().into_parts();
    assert_eq!(x.shape(), compressed.getattr("shape")?.extract()?);
    for (name, input) in [("indptr", offsets), ("indices", columns)] {
        equal.call1((input, compressed.getattr(name)?))?;
    }
    equal.call1((values, compressed.getattr("data")?))?;
    Ok(())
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
            equal_csr(&actual, &expected)?;
            equal_csr(&restored, &inverse)?;
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn stored_nans_implicit_zeros_and_sparse_inverse() -> PyResult<()> {
    let m = 1e15_f64;
    let na = f64::NAN;
    // 0 and 2 differ only by a stored zero, 1 has no observations,
    // 3 is missing a range, 4 has a finite range and 5 needs correction.
    let train = CsrMatrix::with_missing(
        (4, 7),
        vec![0, 6, 12, 16, 19],
        vec![0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 1, 2, 3, 5, 1, 3, 5],
        vec![
            na,
            na,
            na,
            -10.,
            -10.,
            m,
            4.,
            na,
            4.,
            10.,
            10.,
            m.next_up(),
            na,
            -0.,
            na,
            na,
            na,
            na,
            na,
        ],
    )
    .unwrap();
    let held = CsrMatrix::with_missing(
        (4, 7),
        vec![0, 3, 3, 5, 8],
        vec![0, 1, 4, 2, 3, 3, 5, 6],
        vec![na, na, -0., 1., na, -8., na, 3.],
    )
    .unwrap();
    Python::initialize();
    Python::attach(|py| {
        let selector = py
            .import("sklearn.feature_selection")?
            .getattr("VarianceThreshold")?;
        let equal = py.import("numpy.testing")?.getattr("assert_array_equal")?;
        for threshold in [0., 0.00390625, 4., 50.] {
            let mask = VarianceThreshold(threshold).fit_sparse(&train).unwrap();
            let model = selector.call1((threshold,))?;
            let data = scipy_csr(py, &train)?;
            let capture = PyDict::new(py);
            capture.set_item("record", true)?;
            let context = py
                .import("warnings")?
                .getattr("catch_warnings")?
                .call((), Some(&capture))?;
            context.call_method0("__enter__")?;
            let result = model.call_method1("fit", (data,));
            context.call_method1("__exit__", (py.None(), py.None(), py.None()))?;
            result?;
            equal.call1((
                mask.variances().to_pyarray(py),
                model.getattr("variances_")?,
            ))?;
            equal.call1((mask.indices(), model.call_method1("get_support", (true,))?))?;
            let z = mask.transform_sparse(&held).unwrap();
            let control = model.call_method1("transform", (scipy_csr(py, &held)?,))?;
            equal_csr(&z, &control)?;
            equal_csr(
                &mask.inverse_transform_sparse(&z).unwrap(),
                &model.call_method1("inverse_transform", (control,))?,
            )?;
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn missing_sparse_columns_with_empty_rows_and_distinct_divisors() -> PyResult<()> {
    let mut offsets = vec![0];
    let mut indices = Vec::new();
    let mut values = Vec::new();
    let rows = 8191;
    let width = 257;
    for i in 0..rows {
        if i % 13 != 0 {
            let j = (i * 37) % width;
            indices.push(j);
            values.push(if (i + j) % (2 + j % 17) == 0 {
                f64::NAN
            } else {
                (i % 31) as f64 - 10.
            });
        }
        offsets.push(values.len());
    }
    let train = CsrMatrix::with_missing((rows, width), offsets, indices, values).unwrap();
    Python::initialize();
    Python::attach(|py| {
        let selector = py
            .import("sklearn.feature_selection")?
            .getattr("VarianceThreshold")?;
        let equal = py.import("numpy.testing")?.getattr("assert_array_equal")?;
        let data = scipy_csr(py, &train)?;
        for threshold in [0., 0.15, 0.35] {
            let mask = VarianceThreshold(threshold).fit_sparse(&train).unwrap();
            let control = selector
                .call1((threshold,))?
                .call_method1("fit", (&data,))?;
            equal.call1((
                mask.variances().to_pyarray(py),
                control.getattr("variances_")?,
            ))?;
            equal.call1((
                mask.indices(),
                control.call_method1("get_support", (true,))?,
            ))?;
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

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn missing_columns_observed_counts_and_held_out_nans() -> PyResult<()> {
    let na = f64::NAN;
    let train = array![
        [-10., -10., na, 1., 0.1, na],
        [10., 10., na, 2., 0.1, 7.],
        [na, -10., na, 3., 0.1, na],
        [na, 10., na, na, na, na]
    ];
    let query = array![[na, 4., na, 2., 3., na], [8., na, 4., na, 1., 0.]];
    Python::initialize();
    Python::attach(|py| {
        let selector = py
            .import("sklearn.feature_selection")?
            .getattr("VarianceThreshold")?;
        let equal = py.import("numpy.testing")?.getattr("assert_array_equal")?;
        let capture = PyDict::new(py);
        capture.set_item("record", true)?;
        capture.set_item("action", "always")?;
        for cutoff in [0., 1e-36, 2. / 3., 20.] {
            let model = selector.call1((cutoff,))?;
            // np.nanvar warns on the deliberately empty third column.
            let context = py
                .import("warnings")?
                .getattr("catch_warnings")?
                .call((), Some(&capture))?;
            let records = context.call_method0("__enter__")?;
            let fitted = model.call_method1("fit", (train.to_pyarray(py),));
            context.call_method1("__exit__", (py.None(), py.None(), py.None()))?;
            fitted?;
            assert!(!records.is_empty()?);
            let fit = VarianceThreshold(cutoff).fit(&train).unwrap();
            equal.call1((fit.variances().to_pyarray(py), model.getattr("variances_")?))?;
            equal.call1((fit.indices(), model.call_method1("get_support", (true,))?))?;
            let z = fit.transform(&query).unwrap();
            let expected = model.call_method1("transform", (query.to_pyarray(py),))?;
            equal.call1((z.to_pyarray(py), &expected))?;
            assert!(fit.inverse_transform(&z).is_err());
            assert!(
                model
                    .call_method1("inverse_transform", (&expected,))
                    .unwrap_err()
                    .is_instance_of::<PyValueError>(py)
            );
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn missing_data_still_rejects_infinite_training_values_and_no_variation() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let selector = py
            .import("sklearn.feature_selection")?
            .getattr("VarianceThreshold")?;
        for value in [f64::INFINITY, f64::NEG_INFINITY, 7.] {
            let x = array![[7., f64::NAN], [value, 2.]];
            assert!(VarianceThreshold(0.).fit(&x).is_err());
            let error = selector
                .call0()?
                .call_method1("fit", (x.to_pyarray(py),))
                .unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        }
        Ok(())
    })
}
