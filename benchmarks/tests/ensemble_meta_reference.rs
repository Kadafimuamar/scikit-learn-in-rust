#![cfg(feature = "reference")]

use numpy::{Element, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::{
    Array1, Labels, Matrix, Vector, array,
    dummy::{DummyClassifier, DummyRegressor, Statistic},
    ensemble::{
        AdaBoostClassifier, AdaBoostLoss, AdaBoostRegressor, BaggingClassifier, BaggingRegressor,
        VotingClassifier, VotingRegressor,
    },
    linear_model::Ridge,
    tree::DecisionTreeClassifier,
};

fn fit<'py, T: Element>(
    py: Python<'py>,
    name: &str,
    kwargs: &Bound<'py, PyDict>,
    x: &Matrix,
    y: &Array1<T>,
) -> PyResult<Bound<'py, PyAny>> {
    py.import("sklearn.ensemble")?
        .getattr(name)?
        .call((), Some(kwargs))?
        .call_method1("fit", (x.to_pyarray(py), y.to_pyarray(py)))
}

fn close(actual: &[f64], expected: &Bound<'_, PyAny>) -> PyResult<()> {
    let values: Vec<f64> = expected
        .call_method0("ravel")?
        .call_method0("tolist")?
        .extract()?;
    assert_eq!(actual.len(), values.len());
    for (i, (&a, &b)) in actual.iter().zip(&values).enumerate() {
        assert!(
            (a - b).abs() < 1e-11,
            "index {i}: native {actual:?}, sklearn {values:?}"
        );
    }
    Ok(())
}

fn check_classifier(
    model: &Bound<'_, PyAny>,
    query: &Matrix,
    classes: &[usize],
    labels: Labels,
    probabilities: Option<Matrix>,
) -> PyResult<()> {
    let q = query.to_pyarray(model.py());
    let sorted: Vec<usize> = model
        .getattr("classes_")?
        .call_method0("tolist")?
        .extract()?;
    let expected: Vec<usize> = model
        .call_method1("predict", (&q,))?
        .call_method0("tolist")?
        .extract()?;
    assert_eq!(classes, sorted);
    assert_eq!(labels.to_vec(), expected);
    if let Some(p) = probabilities {
        assert_eq!(p.dim(), (query.nrows(), classes.len()));
        close(
            p.as_slice().unwrap(),
            &model.call_method1("predict_proba", (&q,))?,
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires the pinned scikit-learn environment on PYTHONPATH"]
fn bagging_classifier_bootstraps_rows_and_features() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let x = array![[0., 4.], [1., 2.], [2., 1.], [3., 0.], [4., 3.]];
        let y = array![9, 9, 3, 3, 17];
        let q = array![[0.2, 2.], [2.7, 1.], [4., 3.]];
        let native = BaggingClassifier::new()
            .with_random_state(42)
            .with_n_estimators(7)
            .with_bootstrap_features(true)
            .with_max_features(Some(1))
            .with_max_samples(Some(4))
            .fit(&x, &y)
            .unwrap();
        let kw = PyDict::new(py);
        kw.set_item("random_state", 42)?;
        kw.set_item("n_estimators", 7)?;
        kw.set_item("bootstrap_features", true)?;
        kw.set_item("max_features", 1)?;
        kw.set_item("max_samples", 4)?;
        check_classifier(
            &fit(py, "BaggingClassifier", &kw, &x, &y)?,
            &q,
            native.classes(),
            native.predict(&q).unwrap(),
            Some(native.predict_proba(&q).unwrap()),
        )
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn environment on PYTHONPATH"]
fn bagging_regressor_without_replacement() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let x = array![[0., 1.], [1., 4.], [2., 3.], [3., 0.], [4., 2.]];
        let y = array![-2., 3., 0., 7., 13.];
        let q = array![[0.2, 1.2], [3.1, 2.1], [2.4, 3.]];
        let native = BaggingRegressor::new()
            .with_random_state(7)
            .with_bootstrap(false)
            .with_max_samples(Some(3))
            .with_max_features(Some(1))
            .fit(&x, &y)
            .unwrap();
        let kw = PyDict::new(py);
        kw.set_item("random_state", 7)?;
        kw.set_item("bootstrap", false)?;
        kw.set_item("max_samples", 3)?;
        kw.set_item("max_features", 1)?;
        let model = fit(py, "BaggingRegressor", &kw, &x, &y)?;
        close(
            &native.predict(&q).unwrap().to_vec(),
            &model.call_method1("predict", (q.to_pyarray(py),))?,
        )
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn environment on PYTHONPATH"]
fn adaboost_classifier_multiclass_samme() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let x = Matrix::from_shape_fn((9, 1), |(i, _)| i as f64);
        let y = array![8, 8, 8, 8, 2, 2, 2, 14, 14];
        let q = array![[0.1], [4.3], [7.8]];
        let native = AdaBoostClassifier::new()
            .with_n_estimators(4)
            .with_learning_rate(0.6)
            .with_random_state(11)
            .fit(&x, &y)
            .unwrap();
        let kw = PyDict::new(py);
        kw.set_item("random_state", 11)?;
        kw.set_item("n_estimators", 4)?;
        kw.set_item("learning_rate", 0.6)?;
        let model = fit(py, "AdaBoostClassifier", &kw, &x, &y)?;
        close(
            native.estimator_errors(),
            &model.getattr("estimator_errors_")?,
        )?;
        close(
            native.estimator_weights(),
            &model.getattr("estimator_weights_")?,
        )?;
        check_classifier(
            &model,
            &q,
            native.classes(),
            native.predict(&q).unwrap(),
            Some(native.predict_proba(&q).unwrap()),
        )
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn environment on PYTHONPATH"]
fn adaboost_regressor_weighted_draws_and_medians() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let x = Matrix::from_shape_fn((12, 1), |(i, _)| i as f64);
        let y = array![0., 1., 3., 4., 9., 11., 16., 25., 26., 27., 34., 45.];
        let q = array![[0.1], [3.8], [6.2], [9.3], [11.]];
        for (name, loss) in [
            ("linear", AdaBoostLoss::Linear),
            ("square", AdaBoostLoss::Square),
            ("exponential", AdaBoostLoss::Exponential),
        ] {
            let native = AdaBoostRegressor::new()
                .with_random_state(17)
                .with_n_estimators(4)
                .with_loss(loss)
                .fit(&x, &y)
                .unwrap();
            let kw = PyDict::new(py);
            kw.set_item("random_state", 17)?;
            kw.set_item("n_estimators", 4)?;
            kw.set_item("loss", name)?;
            let model = fit(py, "AdaBoostRegressor", &kw, &x, &y)?;
            let n = model.getattr("estimators_")?.len()?;
            assert!(n > 1);
            assert_eq!(native.estimator_weights().len(), n);
            let retained = pyo3::types::PySlice::new(py, 0, n as isize, 1);
            close(
                native.estimator_weights(),
                &model.getattr("estimator_weights_")?.get_item(&retained)?,
            )?;
            close(
                native.estimator_errors(),
                &model.getattr("estimator_errors_")?.get_item(&retained)?,
            )?;
            close(
                &native.predict(&q).unwrap().to_vec(),
                &model.call_method1("predict", (q.to_pyarray(py),))?,
            )?;
        }
        Ok(())
    })
}

fn check_voters(
    py: Python<'_>,
    x: &Matrix,
    y: &Labels,
    q: &Matrix,
    hard_weights: [f64; 2],
    soft_weights: [f64; 2],
) -> PyResult<()> {
    let tree = DecisionTreeClassifier::new().with_random_state(7);
    let hard = VotingClassifier::new(vec![
        Box::new(move |x, y| {
            let model = tree.fit(x, y)?;
            Ok(Box::new(move |q| model.predict(q)))
        }),
        Box::new(|x, y| {
            let model = DummyClassifier::fit(x, y)?;
            Ok(Box::new(move |q| model.predict(q)))
        }),
    ])
    .with_weights(hard_weights.to_vec())
    .fit(x, y)
    .unwrap();
    let soft = VotingClassifier::soft(vec![
        Box::new(move |x, y| {
            let model = tree.fit(x, y)?;
            Ok(Box::new(move |q| model.predict_proba(q)))
        }),
        Box::new(|x, y| {
            let model = DummyClassifier::fit(x, y)?;
            Ok(Box::new(move |q| model.predict_proba(q)))
        }),
    ])
    .with_weights(soft_weights.to_vec())
    .fit(x, y)
    .unwrap();
    let kw = PyDict::new(py);
    let seed = PyDict::new(py);
    seed.set_item("random_state", 7)?;
    let tree = py
        .import("sklearn.tree")?
        .getattr("DecisionTreeClassifier")?
        .call((), Some(&seed))?;
    let dummy = py
        .import("sklearn.dummy")?
        .getattr("DummyClassifier")?
        .call0()?;
    kw.set_item("estimators", vec![("tree", tree), ("dummy", dummy)])?;
    kw.set_item("weights", hard_weights)?;
    let reference = fit(py, "VotingClassifier", &kw, x, y)?;
    let query = q.to_pyarray(py);
    let features = reference.call_method1("transform", (&query,))?;
    let indices: Vec<usize> = features.call_method0("ravel")?.extract()?;
    let actual = hard.transform_hard(q).unwrap();
    assert_eq!(actual.dim(), features.getattr("shape")?.extract()?);
    assert_eq!(actual.as_slice().unwrap(), indices);
    check_classifier(
        &reference,
        q,
        hard.classes(),
        hard.predict(q).unwrap(),
        None,
    )?;

    kw.set_item("voting", "soft")?;
    kw.set_item("weights", soft_weights)?;
    let reference = fit(py, "VotingClassifier", &kw, x, y)?;
    let features = reference.call_method1("transform", (&query,))?;
    let actual = soft.transform_soft(q).unwrap();
    assert_eq!(actual.dim(), features.getattr("shape")?.extract()?);
    close(actual.as_slice().unwrap(), &features)?;
    if soft_weights.iter().sum::<f64>() == 0. {
        let err = reference
            .call_method1("predict_proba", (&query,))
            .unwrap_err();
        assert!(err.is_instance_of::<pyo3::exceptions::PyZeroDivisionError>(py));
        assert!(soft.predict_proba(q).is_err() && soft.predict(q).is_err());
        return Ok(());
    }
    check_classifier(
        &reference,
        q,
        soft.classes(),
        soft.predict(q).unwrap(),
        Some(soft.predict_proba(q).unwrap()),
    )
}

#[test]
#[ignore = "requires the pinned scikit-learn environment on PYTHONPATH"]
fn voting_classifier_hard_tie_and_weighted_soft() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let x = array![[0.], [1.], [2.], [3.]];
        let y = array![9, 9, 9, 3];
        let q = array![[0.2], [2.9]];
        check_voters(py, &x, &y, &q, [1., 1.], [1., 3.])
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn environment on PYTHONPATH"]
fn signed_voting_transforms_and_row_local_winners() -> PyResult<()> {
    // The prior always selects code 0; the tree selects 0, 1, 2 or 3.
    // With two negative votes the missing code 1 can win [2, 0], but
    // code 2 may never win [1, 0], even with a zero score.
    let x = Matrix::from_shape_fn((32_768, 1), |(i, _)| (i % 8) as f64);
    let y = Labels::from_shape_fn(x.nrows(), |i| [41, 12, 99, 7, 7, 7, 7, 7][i % 8]);
    let q = Matrix::from_shape_fn((4097, 1), |(i, _)| i as f64 * 8. / 4097. + 0.01);
    Python::initialize();
    Python::attach(|py| {
        for weights in [[-1., -2.], [2., -1.], [-2., 1.], [1., -1.], [0., 0.]] {
            check_voters(py, &x, &y, &q, weights, weights)?;
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn environment on PYTHONPATH"]
fn signed_regression_columns_precede_weighting() -> PyResult<()> {
    let x = Matrix::from_shape_fn((32_768, 2), |(i, j)| ((i >> (j * 4)) % 16) as f64);
    let y = Vector::from_shape_fn(x.nrows(), |i| 2. * x[[i, 0]] - x[[i, 1]] + (i % 3) as f64);
    let q = Matrix::from_shape_fn((4097, 2), |(i, j)| (i * (j + 1) % 29) as f64 / 2. + 0.25);
    let model = VotingRegressor {
        estimators: vec![
            Box::new(|x, y| {
                let m = Ridge::new(1.).fit(x, y)?;
                Ok(Box::new(move |q| m.predict(q)))
            }),
            Box::new(|x, y| {
                let m = DummyRegressor::fit(x, y, Statistic::Mean)?;
                Ok(Box::new(move |q| m.predict(q)))
            }),
        ],
        weights: Some(vec![2., -1.]),
    }
    .fit(&x, &y)
    .unwrap();
    Python::initialize();
    Python::attach(|py| {
        let ridge = py
            .import("sklearn.linear_model")?
            .getattr("Ridge")?
            .call0()?;
        let mean = py
            .import("sklearn.dummy")?
            .getattr("DummyRegressor")?
            .call0()?;
        let kw = PyDict::new(py);
        kw.set_item("estimators", vec![("ridge", ridge), ("mean", mean)])?;
        kw.set_item("weights", [2., -1.])?;
        let reference = fit(py, "VotingRegressor", &kw, &x, &y)?;
        let query = q.to_pyarray(py);
        let columns = model.transform(&q).unwrap();
        assert_eq!(columns.dim(), (4097, 2));
        close(
            columns.as_slice().unwrap(),
            &reference.call_method1("transform", (&query,))?,
        )?;
        close(
            model.predict(&q).unwrap().as_slice().unwrap(),
            &reference.call_method1("predict", (&query,))?,
        )
    })
}
