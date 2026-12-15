#![cfg(feature = "reference")]

//! Compare both sides of a stack: the features seen by the final trainer
//! and the features produced by the full-data refits at prediction time.
use numpy::ToPyArray;
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::{
    Labels, Matrix, Vector, array,
    ensemble::{StackingClassifier, StackingRegressor, SyncTrainer, Trainer},
    linear_model::{Ridge, RidgeClassifier},
};
use std::{cell::RefCell, num::NonZeroUsize, rc::Rc};

const WIDTH: NonZeroUsize = NonZeroUsize::new(2).unwrap();

fn features() -> (Matrix, Matrix) {
    let x = array![
        [-2.7, 0.4],
        [-1.3, 1.8],
        [-1.9, -0.9],
        [-0.4, 0.6],
        [0.1, 2.1],
        [0.8, 3.3],
        [1.5, 1.2],
        [-0.6, 1.7],
        [2.3, -1.6],
        [0.5, -0.2],
        [1.7, -0.7],
    ];
    let q = array![
        [-2., 0.7],
        [-0.15, 1.3],
        [1.7, -1.],
        [1.3, 1.5],
        [0.1, -0.4]
    ];
    (x, q)
}

// Spell out the indices independently of the Rust slicing code. Passing a
// number to sklearn would pick its own (different) default splitting rule.
fn splits() -> Vec<(Vec<usize>, Vec<usize>)> {
    vec![
        (vec![1, 2, 4, 5, 7, 8, 10], vec![0, 3, 6, 9]),
        (vec![0, 2, 3, 5, 6, 8, 9], vec![1, 4, 7, 10]),
        (vec![0, 1, 3, 4, 6, 7, 9, 10], vec![2, 5, 8]),
    ]
}

fn reference<'py>(
    py: Python<'py>,
    x: &Matrix,
    y: &Bound<'py, PyAny>,
    classify: bool,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let version: String = py.import("sklearn")?.getattr("__version__")?.extract()?;
    assert_eq!(version, "1.10.0");
    let linear = py.import("sklearn.linear_model")?;
    let ridge = linear.getattr(if classify { "RidgeClassifier" } else { "Ridge" })?;
    let estimators = vec![
        ("light", ridge.call1((0.2,))?),
        ("heavy", ridge.call1((50.,))?),
    ];
    let opts = PyDict::new(py);
    opts.set_item("cv", splits())?;
    let x = x.to_pyarray(py);
    let mut target = y.clone();
    let mut final_estimator = ridge.call0()?;
    if classify {
        // sklearn's StackingClassifier internally encodes the original labels
        // and passes one integer per hard vote. Apply the one-hot conversion
        // explicitly in its final pipeline, even if one class never wins.
        let prep = py.import("sklearn.preprocessing")?;
        target = prep
            .getattr("LabelEncoder")?
            .call0()?
            .call_method1("fit_transform", (y,))?;
        let kw = PyDict::new(py);
        kw.set_item("categories", vec![vec![0, 1, 2]; estimators.len()])?;
        kw.set_item("sparse_output", false)?;
        let encoder = prep.getattr("OneHotEncoder")?.call((), Some(&kw))?;
        final_estimator = py
            .import("sklearn.pipeline")?
            .call_method1("make_pipeline", (encoder, final_estimator))?;
    }
    let cross_val = py
        .import("sklearn.model_selection")?
        .getattr("cross_val_predict")?;
    let mut columns = Vec::new();
    for (_, base) in &estimators {
        columns.push(cross_val.call((base, &x, &target), Some(&opts))?);
    }
    let held_out = py
        .import("numpy")?
        .call_method1("column_stack", (columns,))?;
    if classify {
        opts.set_item("stack_method", "predict")?;
    }
    opts.set_item("final_estimator", final_estimator)?;
    let class = if classify {
        "StackingClassifier"
    } else {
        "StackingRegressor"
    };
    let stack = py
        .import("sklearn.ensemble")?
        .getattr(class)?
        .call((estimators,), Some(&opts))?
        .call_method1("fit", (&x, y))?;
    Ok((stack, held_out))
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn regression_fold_features_refits_and_predictions() -> PyResult<()> {
    let (x, q) = features();
    let y = array![-2.1, 1.8, 3.2, 0.7, 1.1, 5.3, -0.3, 4.4, -1.7, 2.3, 3.1];
    let base = [0.2, 50.].map(|alpha| -> SyncTrainer<f64> {
        Box::new(move |x, y| {
            let fit = Ridge::new(alpha).fit(x, y)?;
            Ok(Box::new(move |q| fit.predict(q)))
        })
    });
    let observed = Rc::new(RefCell::new(Matrix::zeros((0, 0))));
    let capture = observed.clone();
    let meta: Trainer<f64> = Box::new(move |z, y| {
        *capture.borrow_mut() = z.clone();
        let fit = Ridge::new(1.).fit(z, y)?;
        Ok(Box::new(move |q| fit.predict(q)))
    });
    let fit = StackingRegressor::fit_bounded(3, &base, &meta, WIDTH, &x, &y).unwrap();
    Python::initialize();
    Python::attach(|py| {
        let (stack, held_out) = reference(py, &x, y.to_pyarray(py).as_any(), false)?;
        let close = py.import("numpy.testing")?.getattr("assert_allclose")?;
        // Different floating-point solvers, well-conditioned tiny matrices.
        let tolerance = PyDict::new(py);
        tolerance.set_item("rtol", 0.)?;
        tolerance.set_item("atol", 1e-10)?;
        close.call(
            (observed.borrow().to_pyarray(py), held_out),
            Some(&tolerance),
        )?;
        let query = q.to_pyarray(py);
        let columns = stack.call_method1("transform", (&query,))?;
        close.call(
            (
                fit.transform_bounded(&q, WIDTH).unwrap().to_pyarray(py),
                columns,
            ),
            Some(&tolerance),
        )?;
        let predictions = stack.call_method1("predict", (&query,))?;
        let actual: Vector = fit.predict_bounded(&q, WIDTH).unwrap();
        close.call((actual.to_pyarray(py), predictions), Some(&tolerance))?;
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn classification_hard_vote_blocks_refits_and_predictions() -> PyResult<()> {
    let (x, q) = features();
    let y: Labels = array![7, 7, 7, 7, 12, 12, 12, 12, 40, 40, 40];
    let base = [0.2, 50.].map(|alpha| -> SyncTrainer<usize> {
        Box::new(move |x, y| {
            let fit = RidgeClassifier::new(alpha).fit(x, y)?;
            Ok(Box::new(move |q| fit.predict(q)))
        })
    });
    let observed = Rc::new(RefCell::new(Matrix::zeros((0, 0))));
    let capture = observed.clone();
    let meta: Trainer<usize> = Box::new(move |z, y| {
        *capture.borrow_mut() = z.clone();
        let fit = RidgeClassifier::default().fit(z, y)?;
        Ok(Box::new(move |q| fit.predict(q)))
    });
    let fit = StackingClassifier::fit_bounded(3, &base, &meta, WIDTH, &x, &y).unwrap();
    Python::initialize();
    Python::attach(|py| {
        let (stack, held_out) = reference(py, &x, y.to_pyarray(py).as_any(), true)?;
        let equal = py.import("numpy.testing")?.getattr("assert_array_equal")?;
        let encoder = stack.getattr("final_estimator_")?.get_item(0)?;
        let expected = encoder.call_method1("transform", (held_out,))?;
        equal.call1((observed.borrow().to_pyarray(py), expected))?;
        let query = q.to_pyarray(py);
        let votes = stack.call_method1("transform", (&query,))?;
        let expected = encoder.call_method1("transform", (votes,))?;
        equal.call1((
            fit.transform_bounded(&q, WIDTH).unwrap().to_pyarray(py),
            expected,
        ))?;
        let predictions = stack.call_method1("predict", (&query,))?;
        equal.call1((
            fit.predict_bounded(&q, WIDTH).unwrap().to_pyarray(py),
            predictions,
        ))?;
        Ok(())
    })
}
