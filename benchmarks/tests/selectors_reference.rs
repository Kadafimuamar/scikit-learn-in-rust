#![cfg(feature = "reference")]

use anyhow::Result;
use numpy::{IntoPyArray, PyReadonlyArray2, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::{
    Labels, Matrix, Vector,
    feature_selection::{RFE, RFECV, SelectFromModel, SequentialFeatureSelector},
    linear_model::{LinearModel, LinearRegression, LogisticModel, LogisticRegression, Ridge},
    metrics::native::{accuracy_score, r2_score},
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

// With the rows in class order, contiguous validation blocks contain a
// single class. The input generation reproduces issue #155.
fn ordered_binary(py: Python<'_>) -> PyResult<(Matrix, Labels)> {
    let draws = py
        .import("numpy.random")?
        .call_method1("RandomState", (3,))?
        .call_method1("standard_normal", ((20, 3),))?;
    let mut x = draws
        .extract::<PyReadonlyArray2<f64>>()?
        .as_array()
        .to_owned();
    let y = Labels::from_shape_fn(20, |i| usize::from(i >= 10));
    for mut row in x.rows_mut().into_iter().skip(10) {
        row[0] += 0.9;
        row[1] += 0.3;
    }
    Ok((x, y))
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn rfecv_ordered_classes() -> Result<()> {
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let (x, y) = ordered_binary(py)?;
        let estimator = py
            .import("sklearn.linear_model")?
            .getattr("LogisticRegression")?
            .call0()?;
        let reference = py
            .import("sklearn.feature_selection")?
            .getattr("RFECV")?
            .call1((estimator,))?
            .call_method1("fit", (x.to_pyarray(py), y.to_pyarray(py)))?;
        let expected: Vec<f64> = reference
            .getattr("cv_results_")?
            .get_item("mean_test_score")?
            .extract()?;
        let native = RFECV::default()
            .fit_classification(
                &x,
                &y,
                |x, y| LogisticRegression::new().fit(x, y),
                |m: &LogisticModel| Ok(m.weight_matrix().row(0).to_owned()),
                |m, x, y| accuracy_score(y, &m.predict(x)?),
            )
            .map_err(anyhow::Error::msg)?;
        // Fold accuracies are discrete; only the final mean can round.
        assert_eq!(native.cv_scores.len(), expected.len());
        assert!(
            native
                .cv_scores
                .iter()
                .zip(&expected)
                .all(|(a, b)| (a - b).abs() < 1e-14),
            "{:?} vs {expected:?}",
            native.cv_scores
        );
        let ranks: Vec<usize> = reference.getattr("ranking_")?.extract()?;
        assert_eq!(native.ranking, ranks);
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn sequential_ordered_classes() -> Result<()> {
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let (x, y) = ordered_binary(py)?;
        let class = py
            .import("sklearn.feature_selection")?
            .getattr("SequentialFeatureSelector")?;
        for (direction, backward) in [("forward", false), ("backward", true)] {
            for n in [1, 2] {
                let kwargs = PyDict::new(py);
                kwargs.set_item("direction", direction)?;
                kwargs.set_item("n_features_to_select", n)?;
                let estimator = py
                    .import("sklearn.linear_model")?
                    .getattr("LogisticRegression")?
                    .call0()?;
                let expected: Vec<usize> = class
                    .call((estimator,), Some(&kwargs))?
                    .call_method1("fit", (x.to_pyarray(py), y.to_pyarray(py)))?
                    .call_method1("get_support", (true,))?
                    .extract()?;
                let native = SequentialFeatureSelector {
                    n_features: Some(n),
                    backward,
                    folds: 5,
                }
                .fit_classification(
                    &x,
                    &y,
                    |x, y| LogisticRegression::new().fit(x, y),
                    |m, x, y| accuracy_score(y, &m.predict(x)?),
                )
                .map_err(anyhow::Error::msg)?;
                assert_eq!(native.indices, expected, "{direction}, {n} features");
            }
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn rfecv_step_paths() -> Result<()> {
    // Each eight-row block contains all sign triples. Sensor C changes
    // polarity between blocks. At step two the winner switches near 2.32.
    let x = Matrix::from_shape_fn((32, 3), |(i, j)| if i & (4 >> j) == 0 { -1. } else { 1. });
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let class = py.import("sklearn.feature_selection")?.getattr("RFECV")?;
        let ridge = py.import("sklearn.linear_model")?.getattr("Ridge")?;
        for d in [1., 2.31, 2.32, 3.] {
            let y = Vector::from_shape_fn(32, |i| {
                let sign = if i / 8 % 2 == 0 { -1. } else { 1. };
                3. * x[[i, 0]] + 2. * x[[i, 1]] + sign * d * x[[i, 2]]
            });
            for step in [1, 2] {
                let options = PyDict::new(py);
                options.set_item("cv", 4)?;
                options.set_item("step", step)?;
                let expected = class
                    .call((ridge.call0()?,), Some(&options))?
                    .call_method1("fit", (x.to_pyarray(py), y.to_pyarray(py)))?;
                let scores: Vec<f64> = expected
                    .getattr("cv_results_")?
                    .get_item("mean_test_score")?
                    .extract()?;
                let ranking: Vec<usize> = expected.getattr("ranking_")?.extract()?;
                let fit = RFECV {
                    folds: 4,
                    step,
                    min_features: 1,
                }
                .fit(
                    &x,
                    &y,
                    |x, y| Ridge::new(1.).fit(x, y),
                    |m| Ok(m.coef.clone()),
                    |m, x, y| r2_score(y, &m.predict(x)?),
                )
                .map_err(anyhow::Error::msg)?;
                assert_eq!(fit.ranking, ranking, "step {step}, d={d}");
                assert_eq!(fit.cv_scores.len(), scores.len());
                for (&actual, target) in fit.cv_scores.iter().zip(scores) {
                    assert!(
                        (actual - target).abs() < 1e-12,
                        "step {step}, d={d}: {actual} vs {target}"
                    );
                }
            }
        }
        Ok(())
    })
}
