#![cfg(feature = "reference")]

use numpy::{
    IntoPyArray, PyReadonlyArray1, PyReadonlyArray2,
    ndarray::{ArrayView, Dimension},
};
use pyo3::prelude::*;
use sklearn_rust::{array, preprocessing::StandardScaler};

fn close<D: Dimension>(actual: ArrayView<'_, f64, D>, expected: ArrayView<'_, f64, D>) {
    assert_eq!(actual.shape(), expected.shape());
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert!((a - b).abs() < 1e-12, "entry {i}: {a} vs {b}");
    }
}

#[test]
#[ignore]
fn standard_scaler_constant_column_matches_sklearn() -> PyResult<()> {
    let train = array![[1., 7., -2.], [3., 7., 0.], [5., 7., 4.], [9., 7., 6.]];
    // The constant feature is unchanged in one query and different in the other:
    // unit scale must preserve the latter's centered value rather than zero it.
    let query = array![[-1., 7., 2.], [11., 10., -4.]];
    let fit = StandardScaler::fit(&train).unwrap();
    let actual = fit.transform(&query).unwrap();
    assert_eq!(fit.scale()[1], 1.);
    assert_eq!(actual[[0, 1]], 0.);
    assert_eq!(actual[[1, 1]], 3.);

    Python::initialize();
    Python::attach(|py| {
        let model = py
            .import("sklearn.preprocessing")?
            .getattr("StandardScaler")?
            .call0()?;
        model.call_method1("fit", (train.into_pyarray(py),))?;
        let mean: PyReadonlyArray1<'_, f64> = model.getattr("mean_")?.extract()?;
        let scale: PyReadonlyArray1<'_, f64> = model.getattr("scale_")?.extract()?;
        close(fit.mean().view(), mean.as_array());
        close(fit.scale().view(), scale.as_array());
        let expected: PyReadonlyArray2<'_, f64> = model
            .call_method1("transform", (query.into_pyarray(py),))?
            .extract()?;
        close(actual.view(), expected.as_array());
        Ok(())
    })
}
