#![cfg(feature = "reference")]

use numpy::{IntoPyArray, ToPyArray};
use pyo3::{
    prelude::*,
    types::{PyDict, PyList},
};
use sklearn_rust::{
    Array2, Axis, Matrix, Vector, array,
    compose::{
        Column, ColumnTransformer, InverseTransform, MixedData, Output, StandardTargetScaler,
        TransformedTargetRegressor,
    },
    linear_model::Ridge,
    pipeline::{FeatureUnion, FitTransform, Transform},
};

#[test]
#[ignore]
fn feature_union_matches_sklearn() -> PyResult<()> {
    Python::initialize();
    let x = array![[1.], [3.], [5.]];
    let test = array![[7.], [9.]];
    let branch = |scale| {
        ColumnTransformer::new(
            vec![Column::Numerical {
                columns: vec![0],
                impute: None,
                scale,
            }],
            Output::Dense,
        )
    };
    let train = MixedData {
        numerical: x.clone(),
        categorical: Array2::<u8>::zeros((3, 0)),
    };
    let query = MixedData {
        numerical: test.clone(),
        categorical: Array2::<u8>::zeros((2, 0)),
    };
    let actual = FeatureUnion::new(branch(true), branch(false))
        .fit(&train)
        .unwrap()
        .transform(&query)
        .unwrap();
    Python::attach(|py| {
        let prep = py.import("sklearn.preprocessing")?;
        let scale = prep.getattr("StandardScaler")?.call0()?;
        let identity = prep.getattr("FunctionTransformer")?.call0()?;
        let branches = PyList::new(py, [("scale", scale), ("identity", identity)])?;
        let union = py
            .import("sklearn.pipeline")?
            .getattr("FeatureUnion")?
            .call1((branches,))?;
        union.call_method1("fit", (x.into_pyarray(py),))?;
        let expected: Vec<Vec<f64>> = union
            .call_method1("transform", (test.into_pyarray(py),))?
            .call_method0("tolist")?
            .extract()?;
        for (i, row) in expected.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                assert!((actual[[i, j]] - value).abs() < 1e-10);
            }
        }
        Ok(())
    })
}

#[test]
#[ignore]
fn transformed_target_regressor_matches_sklearn() -> PyResult<()> {
    Python::initialize();
    let x = array![[0.], [1.], [2.], [3.]];
    let y = array![10., 14., 17., 23.];
    let test = array![[4.], [8.]];
    let actual = TransformedTargetRegressor::new(StandardTargetScaler, Ridge::new(1.))
        .fit(&x, &y)
        .unwrap()
        .predict(&test)
        .unwrap();
    Python::attach(|py| {
        let ridge = py
            .import("sklearn.linear_model")?
            .getattr("Ridge")?
            .call0()?;
        let scaler = py
            .import("sklearn.preprocessing")?
            .getattr("StandardScaler")?
            .call0()?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("regressor", ridge)?;
        kwargs.set_item("transformer", scaler)?;
        let model = py
            .import("sklearn.compose")?
            .getattr("TransformedTargetRegressor")?
            .call((), Some(&kwargs))?;
        model.call_method1("fit", (x.into_pyarray(py), y.into_pyarray(py)))?;
        let expected: Vec<f64> = model
            .call_method1("predict", (test.into_pyarray(py),))?
            .call_method0("tolist")?
            .extract()?;
        for (a, b) in actual.iter().zip(expected) {
            assert!((a - b).abs() < 1e-10);
        }
        Ok(())
    })
}

fn compare_units(py: Python<'_>, y: &Vector) -> PyResult<()> {
    // TransformedTargetRegressor passes each response as a column.
    let column = y.view().insert_axis(Axis(1)).to_pyarray(py);
    let fit = py
        .import("sklearn.preprocessing")?
        .call_method0("StandardScaler")?
        .call_method1("fit", (&column,))?;
    let native = StandardTargetScaler.fit(y).unwrap();
    for (name, actual) in [("mean_", native.mean), ("scale_", native.scale)] {
        let expected: f64 = fit.getattr(name)?.get_item(0)?.extract()?;
        assert_eq!(actual, expected, "{name} at {} rows", y.len());
    }
    let scores = native.transform(y).unwrap();
    let expected = fit.call_method1("transform", (column,))?;
    py.import("numpy.testing")?.call_method1(
        "assert_array_equal",
        (scores.view().insert_axis(Axis(1)).to_pyarray(py), expected),
    )?;
    assert_eq!(native.inverse_transform(&scores).unwrap(), *y);
    Ok(())
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn standard_target_scaler_handles_rounding_and_numerical_constants() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let a = 1e15_f64;
        let b = 1e12_f64;
        for y in [
            array![a, a.next_up()],
            array![b, f64::from_bits(b.to_bits() + 9)],
            array![0.1, 0.1, 0.1],
            array![0., 0.125],
        ] {
            compare_units(py, &y)?;
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn target_units_at_column_reduction_boundaries() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        for n in [
            7, 8, 15, 16, 127, 128, 129, 8191, 8192, 8193, 65_537, 100_003,
        ] {
            let mut y = Matrix::from_shape_fn((n, 2), |(i, j)| {
                if j == 0 {
                    1e8 + (i % 37) as f64 / 10.
                } else {
                    f64::NAN
                }
            })
            .remove_axis(Axis(1));
            y.invert_axis(Axis(0));
            compare_units(py, &y)?;
        }
        Ok(())
    })
}
