#![cfg(feature = "reference")]

//! Missing is a learned marker per column. Unknown is an inference-time event.
use numpy::{PyReadonlyArray2, ToPyArray};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{Matrix, array, preprocessing::OrdinalEncoder};

fn equal(a: f64, b: f64) {
    assert!(a == b || (a.is_nan() && b.is_nan()), "{a} vs {b}");
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn observed_missing_and_unknown_are_feature_local() -> PyResult<()> {
    let table = |rows, seed, train| {
        let mut rng = StdRng::seed_from_u64(seed);
        Matrix::from_shape_fn((rows, 8), |(_, j)| {
            if (train && j == 7) || ((!train || j % 2 == 0) && rng.random_ratio(1, 8)) {
                return f64::NAN;
            }
            let n = (1 << (j + 1)) + usize::from(!train);
            rng.random_range(0..n) as f64 * 0.25 - 8.
        })
    };
    let x = table(32_768, 164, true);
    let q = table(4_097, 165, false);
    Python::initialize();
    Python::attach(|py| {
        let class = py
            .import("sklearn.preprocessing")?
            .getattr("OrdinalEncoder")?;
        let train = x.to_pyarray(py);
        let query = q.to_pyarray(py);
        let nan = f64::NAN;
        for (missing, unknown) in [
            (nan, -1.),
            (-2., -1.),
            (-2., nan),
            (nan, nan),
            (-1., -1.),
            // Legal unknown code, but also the restored NaN index of column 6.
            (-2., 128.),
        ] {
            let rust = OrdinalEncoder::fit_with_missing(&x, |v| v.is_nan(), missing)
                .unwrap()
                .with_unknown_value(unknown)
                .unwrap();
            let kw = PyDict::new(py);
            kw.set_item("handle_unknown", "use_encoded_value")?;
            for (name, code) in [
                ("unknown_value", unknown),
                ("encoded_missing_value", missing),
            ] {
                if code.is_nan() {
                    kw.set_item(name, nan)?;
                } else {
                    kw.set_item(name, code as i64)?;
                }
            }
            let reference = class.call((), Some(&kw))?.call_method1("fit", (&train,))?;
            let categories: Vec<Vec<f64>> = reference.getattr("categories_")?.extract()?;
            assert_eq!(categories.len(), x.ncols());
            for (actual, expected) in rust.categories().zip(categories) {
                assert_eq!(actual.len(), expected.len());
                for (&a, b) in actual.iter().zip(expected) {
                    equal(a, b);
                }
            }
            let codes = rust.transform(&q).unwrap();
            let encoded = reference.call_method1("transform", (&query,))?;
            {
                let expected: PyReadonlyArray2<'_, f64> = encoded.extract()?;
                assert_eq!(codes.dim(), expected.as_array().dim());
                for (&a, &b) in codes.iter().zip(expected.as_array()) {
                    equal(a, b);
                }
            }
            let decoded = rust.inverse_transform(&codes).unwrap();
            let original: Vec<Vec<Option<f64>>> = reference
                .call_method1("inverse_transform", (encoded,))?
                .call_method0("tolist")?
                .extract()?;
            assert_eq!(original.len(), q.nrows());
            for (actual, expected) in decoded.rows().into_iter().zip(original) {
                assert_eq!(expected.len(), q.ncols());
                for (&a, b) in actual.iter().zip(expected) {
                    match (a, b) {
                        (Some(a), Some(b)) => equal(a, b),
                        _ => assert_eq!(a, b),
                    }
                }
            }
        }
        // Column one saw no missing training values.
        let absent = array![[-8., nan, -8., -8., -8., -8., -8., nan]];
        let fitted = class.call0()?.call_method1("fit", (&train,))?;
        let error = fitted
            .call_method1("transform", (absent.to_pyarray(py),))
            .unwrap_err();
        assert!(error.is_instance_of::<PyValueError>(py));
        let rust = OrdinalEncoder::fit_with_missing(&x, |v| v.is_nan(), nan).unwrap();
        assert!(rust.transform(&absent).is_err());
        Ok(())
    })
}
