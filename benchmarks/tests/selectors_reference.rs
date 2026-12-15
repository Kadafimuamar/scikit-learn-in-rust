#![cfg(feature = "reference")]

use anyhow::Result;
use numpy::{IntoPyArray, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::{
    Matrix, Vector,
    feature_selection::{RFE, RFECV, SelectFromModel, SequentialFeatureSelector},
    linear_model::{LinearModel, LinearRegression},
};

fn compare(kind: &str) -> Result<()> {
    let x = Matrix::from_shape_fn((18, 3), |(i, j)| match j {
        0 => i as f64,
        1 => (i % 3) as f64,
        _ => (i % 2) as f64,
    });
    let y = Vector::from_iter((0..18).map(|i| 3. * x[[i, 0]] + 2. * x[[i, 1]] + 0.1 * x[[i, 2]]));
    let fit = |x: &Matrix, y: &Vector| LinearRegression.fit(x, y);
    let importance = |m: &LinearModel| Ok(m.coef.clone());
    let score = |m: &LinearModel, x: &Matrix, y: &Vector| {
        let predicted = m.predict(x)?;
        let mean = y.sum() / y.len() as f64;
        let residual: f64 = y
            .iter()
            .zip(predicted.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum();
        let total: f64 = y.iter().map(|v| (v - mean).powi(2)).sum();
        Ok(1. - residual / total)
    };
    let native = match kind {
        "RFE" => RFE {
            n_features: Some(1),
            step: 1,
        }
        .fit(&x, &y, fit, importance),
        "RFECV" => RFECV {
            min_features: 1,
            step: 1,
            folds: 3,
        }
        .fit(&x, &y, fit, importance, score),
        "SelectFromModel" => SelectFromModel { threshold: 1. }.fit(&x, &y, fit, importance),
        _ => SequentialFeatureSelector {
            n_features: Some(1),
            backward: false,
            folds: 3,
        }
        .fit(&x, &y, fit, score),
    }
    .map_err(anyhow::Error::msg)?;
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let estimator = py
            .import("sklearn.linear_model")?
            .getattr("LinearRegression")?
            .call0()?;
        let class = py.import("sklearn.feature_selection")?.getattr(kind)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("estimator", estimator)?;
        match kind {
            "RFE" | "SequentialFeatureSelector" => kwargs.set_item("n_features_to_select", 1)?,
            "SelectFromModel" => kwargs.set_item("threshold", 1.)?,
            _ => (),
        }
        if kind == "RFECV" || kind == "SequentialFeatureSelector" {
            kwargs.set_item("cv", 3)?;
        }
        let model = class.call((), Some(&kwargs))?;
        model.call_method1(
            "fit",
            (x.clone().into_pyarray(py), y.clone().into_pyarray(py)),
        )?;
        let support: Vec<bool> = model
            .call_method0("get_support")?
            .call_method0("tolist")?
            .extract()?;
        let selected: Vec<usize> = support
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| v.then_some(i))
            .collect();
        assert_eq!(native.indices, selected);
        // Use enough held-out rows to cross the parallel projection boundary.
        let query = Matrix::from_shape_fn((50_000, 3), |(i, j)| (3 * i + j) as f64 / 16.);
        let actual = native.transform(&query).map_err(anyhow::Error::msg)?;
        let expected = model.call_method1("transform", (query.to_pyarray(py),))?;
        py.import("numpy.testing")?
            .call_method1("assert_array_equal", (actual.to_pyarray(py), expected))?;
        Ok(())
    })
}

#[test]
#[ignore]
fn rfe_reference() -> Result<()> {
    compare("RFE")
}
#[test]
#[ignore]
fn rfecv_reference() -> Result<()> {
    compare("RFECV")
}
#[test]
#[ignore]
fn select_from_model_reference() -> Result<()> {
    compare("SelectFromModel")
}
#[test]
#[ignore]
fn sequential_reference() -> Result<()> {
    compare("SequentialFeatureSelector")
}
