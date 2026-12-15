#![cfg(feature = "reference")]
//! Small, held-out comparisons against the benchmark environment's scikit-learn.
//! Run `cargo test -p sklearn-bench --features reference --test multi_reference
//! -- --ignored --test-threads=1` with the reference interpreter and site-packages.

use numpy::{PyReadonlyArray2, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Array2, Labels, Matrix, array,
    compose::{StandardTargetScaler, TransformedTargetRegressor},
    dummy::DummyClassifier,
    feature_selection::VarianceThreshold,
    linear_model::{LinearRegression, Ridge, RidgeClassifier},
    multiclass::{OneVsOneClassifier, OneVsRestClassifier, OutputCodeClassifier},
    multioutput::{
        ChainMethod, ChainOrder, ClassifierChain, MultiOutputClassifier, MultiOutputRegressor,
        RegressorChain,
    },
    neighbors::KNeighborsClassifier,
    pipeline::Pipeline,
};

fn reference(test: impl FnOnce(Python<'_>) -> PyResult<()>) -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let version: String = py.import("sklearn")?.getattr("__version__")?.extract()?;
        assert_eq!(version, "1.10.0");
        test(py)
    })
}

fn features() -> (Matrix, Matrix) {
    let train = array![
        [-2.4, -1.1],
        [-2.2, 1.6],
        [0.8, 1.9],
        [1.7, -2.2],
        [-0.9, -0.5],
        [-1.6, 0.4],
        [2.3, 0.7],
        [0.7, -1.4],
        [-1.9, -2.0],
        [-0.6, 2.2],
        [1.5, 1.2],
        [2.6, -0.9],
    ];
    let test = array![
        [-1.73, -1.21],
        [1.27, 0.92],
        [-0.83, 1.39],
        [1.68, -1.05],
        [0.17, 0.13],
        [-0.51, -0.17],
    ];
    (train, test)
}

fn classes() -> Labels {
    array![11, 3, 19, 7, 11, 3, 19, 7, 11, 3, 19, 7]
}

fn indicators() -> Array2<usize> {
    array![
        [0, 0, 1, 0],
        [1, 0, 1, 1],
        [1, 1, 0, 0],
        [0, 1, 0, 1],
        [1, 0, 1, 0],
        [0, 0, 0, 1],
        [1, 1, 0, 0],
        [0, 0, 0, 1],
        [0, 1, 1, 0],
        [1, 0, 1, 1],
        [1, 1, 1, 0],
        [0, 1, 0, 1],
    ]
}

fn fit<'py>(
    module: &str,
    name: &str,
    base: &Bound<'py, PyAny>,
    options: &Bound<'py, PyDict>,
    x: &Matrix,
    y: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = base.py();
    py.import(module)?
        .getattr(name)?
        .call((base,), Some(options))?
        .call_method1("fit", (x.to_pyarray(py), y))
}

fn ridge_classifier(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    py.import("sklearn.linear_model")?
        .getattr("RidgeClassifier")?
        .call0()
}

fn neighbors(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    py.import("sklearn.neighbors")?
        .getattr("KNeighborsClassifier")?
        .call1((3,))
}

fn exact(expected: Bound<'_, PyAny>, actual: &Bound<'_, PyAny>) -> PyResult<()> {
    expected
        .py()
        .import("numpy.testing")?
        .call_method1("assert_array_equal", (actual, expected))?;
    Ok(())
}

fn close(expected: Bound<'_, PyAny>, actual: &Matrix) -> PyResult<()> {
    let expected = expected.extract::<PyReadonlyArray2<'_, f64>>()?;
    let expected = expected.as_array();
    assert_eq!(actual.dim(), expected.dim());
    for (index, &v) in actual.indexed_iter() {
        let reference = expected[index];
        assert!(
            (v - reference).abs() < 1e-10,
            "{index:?}: Rust {v}, sklearn {reference}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the scikit-learn reference environment"]
fn one_vs_rest_and_pairwise_decisions() -> PyResult<()> {
    reference(|py| {
        let (x, q) = features();
        let y = classes();
        let target = y.to_pyarray(py);
        let query = q.to_pyarray(py);
        let ovr = OneVsRestClassifier::new(RidgeClassifier::default())
            .fit(&x, &y)
            .unwrap();
        let ovo = OneVsOneClassifier::new(RidgeClassifier::default())
            .fit(&x, &y)
            .unwrap();
        for (name, predicted, scores) in [
            (
                "OneVsRestClassifier",
                ovr.predict(&q).unwrap(),
                ovr.decision_function(&q).unwrap(),
            ),
            (
                "OneVsOneClassifier",
                ovo.predict(&q).unwrap(),
                ovo.decision_function(&q).unwrap(),
            ),
        ] {
            let model = fit(
                "sklearn.multiclass",
                name,
                &ridge_classifier(py)?,
                &PyDict::new(py),
                &x,
                &target,
            )?;
            exact(
                model.call_method1("predict", (&query,))?,
                &predicted.to_pyarray(py),
            )?;
            close(model.call_method1("decision_function", (&query,))?, &scores)?;
        }

        // A fully tied multiclass response goes to the first maximum,
        // matching scikit-learn's argmax, in labels and probabilities.
        let tied_x = array![[0.], [1.], [2.], [3.]];
        let tied_y = array![7, 9, 1, 2];
        let tied_q = array![[1.]];
        let tied = OneVsRestClassifier::new(DummyClassifier::fit)
            .fit(&tied_x, &tied_y)
            .unwrap();
        let dummy = py
            .import("sklearn.dummy")?
            .getattr("DummyClassifier")?
            .call0()?;
        let model = fit(
            "sklearn.multiclass",
            "OneVsRestClassifier",
            &dummy,
            &PyDict::new(py),
            &tied_x,
            &tied_y.to_pyarray(py),
        )?;
        exact(
            model.call_method1("predict", (tied_q.to_pyarray(py),))?,
            &tied.predict(&tied_q).unwrap().to_pyarray(py),
        )?;
        close(
            model.call_method1("predict_proba", (tied_q.to_pyarray(py),))?,
            &tied.predict_proba(&tied_q).unwrap(),
        )?;

        // Exercise the probability-only path, including the pairwise vote correction.
        let knn = KNeighborsClassifier::new().with_n_neighbors(3);
        let model = fit(
            "sklearn.multiclass",
            "OneVsOneClassifier",
            &neighbors(py)?,
            &PyDict::new(py),
            &x,
            &target,
        )?;
        let pair = OneVsOneClassifier::new(knn).fit(&x, &y).unwrap();
        exact(
            model.call_method1("predict", (&query,))?,
            &pair.predict(&q).unwrap().to_pyarray(py),
        )?;
        close(
            model.call_method1("decision_function", (&query,))?,
            &pair.decision_function(&q).unwrap(),
        )?;
        let y = indicators();
        let multi = OneVsRestClassifier::new(knn)
            .fit_multilabel(&x, &y)
            .unwrap();
        let model = fit(
            "sklearn.multiclass",
            "OneVsRestClassifier",
            &neighbors(py)?,
            &PyDict::new(py),
            &x,
            &y.to_pyarray(py),
        )?;
        exact(
            model.call_method1("predict", (&query,))?,
            &multi.predict(&q).unwrap().to_pyarray(py),
        )?;
        close(
            model.call_method1("predict_proba", (&query,))?,
            &multi.predict_proba(&q).unwrap(),
        )
    })
}

#[test]
#[ignore = "requires the scikit-learn reference environment"]
fn seeded_output_code_alphabets_and_decoding() -> PyResult<()> {
    reference(|py| {
        let (x, q) = features();
        let y = classes();
        let query = q.to_pyarray(py);
        let options = PyDict::new(py);
        options.set_item("random_state", 13)?;
        options.set_item("code_size", 1.5)?;
        let mut signed = OutputCodeClassifier::new(RidgeClassifier::default());
        signed.random_state = 13;
        let signed = signed.fit(&x, &y).unwrap();
        let mut binary = OutputCodeClassifier::new(KNeighborsClassifier::new().with_n_neighbors(3));
        binary.random_state = 13;
        let binary = binary.fit(&x, &y).unwrap();
        for (base, book, predicted, scores, method) in [
            (
                ridge_classifier(py)?,
                signed.code_book(),
                signed.predict(&q).unwrap(),
                signed.code_scores(&q).unwrap(),
                "decision_function",
            ),
            (
                neighbors(py)?,
                binary.code_book(),
                binary.predict(&q).unwrap(),
                binary.code_scores(&q).unwrap(),
                "predict_proba",
            ),
        ] {
            let model = fit(
                "sklearn.multiclass",
                "OutputCodeClassifier",
                &base,
                &options,
                &x,
                &y.to_pyarray(py),
            )?;
            exact(model.getattr("code_book_")?, &book.to_pyarray(py))?;
            exact(
                model.call_method1("predict", (&query,))?,
                &predicted.to_pyarray(py),
            )?;
            // Compare the continuous response for every bit before nearest-word decoding.
            let bits = model.getattr("estimators_")?;
            assert_eq!(bits.len()?, scores.ncols());
            for (j, col) in scores.columns().into_iter().enumerate() {
                let response = bits.get_item(j)?.call_method1(method, (&query,))?;
                let response = response.call_method1("reshape", (q.nrows(), -1))?;
                let response = response.extract::<PyReadonlyArray2<'_, f64>>()?;
                let response = response.as_array();
                let positive = response.column(response.ncols() - 1);
                for (a, b) in col.iter().zip(positive) {
                    assert!((a - b).abs() < 1e-10, "bit {j}: Rust {a}, sklearn {b}");
                }
            }
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the scikit-learn reference environment"]
fn independent_class_spaces_and_probabilities() -> PyResult<()> {
    reference(|py| {
        let (x, q) = features();
        let mut y = Array2::zeros((x.nrows(), 2));
        y.column_mut(0).assign(&classes());
        y.column_mut(1)
            .assign(&indicators().column(0).mapv(|v| 5 + 4 * v));
        let fit_rust = MultiOutputClassifier::new(KNeighborsClassifier::new().with_n_neighbors(3))
            .fit(&x, &y)
            .unwrap();
        let model = fit(
            "sklearn.multioutput",
            "MultiOutputClassifier",
            &neighbors(py)?,
            &PyDict::new(py),
            &x,
            &y.to_pyarray(py),
        )?;
        let query = q.to_pyarray(py);
        exact(
            model.call_method1("predict", (&query,))?,
            &fit_rust.predict(&q).unwrap().to_pyarray(py),
        )?;
        let probabilities = model.call_method1("predict_proba", (&query,))?;
        let classes = model.getattr("classes_")?;
        assert_eq!(probabilities.len()?, y.ncols());
        for (j, p) in fit_rust.predict_proba(&q).unwrap().iter().enumerate() {
            exact(classes.get_item(j)?, &fit_rust.classes()[j].to_pyarray(py))?;
            close(probabilities.get_item(j)?, p)?;
        }
        Ok(())
    })
}

fn shifted_readings(train: usize, queries: usize) -> (Matrix, Matrix) {
    let readings = |n, seed| {
        let mut rng = StdRng::seed_from_u64(seed);
        Matrix::from_shape_fn((n, 4), |_| rng.random_range(-128..128) as f64 / 64.)
    };
    let mut x = readings(train, 42);
    x.column_mut(1).fill(5.);
    let mut q = readings(queries, 43);
    // This channel now varies wildly. The fitted selector must still drop it.
    q.column_mut(1).mapv_inplace(|v| v * 1e6);
    (x, q)
}

#[test]
#[ignore = "requires the scikit-learn reference environment"]
fn classifier_pipeline_preserves_per_output_labels() -> PyResult<()> {
    reference(|py| {
        let (x, q) = shifted_readings(32_768, 4_097);
        let y = Array2::from_shape_fn((x.nrows(), 3), |(i, j)| {
            let [u, v, w] = [x[[i, 0]], x[[i, 2]], x[[i, 3]]];
            match j {
                0 => [7, 42][usize::from(u + v > w)],
                1 => [85, 2, 11][usize::from(w > -0.5) + usize::from(w > 0.5)],
                _ => [19, 17, 3, 9][2 * usize::from(u > 0.) + usize::from(v > 0.)],
            }
        });
        let pipeline = Pipeline::new(VarianceThreshold(0.), RidgeClassifier::default());
        let actual = MultiOutputClassifier::new(pipeline).fit(&x, &y).unwrap();
        let selector = py
            .import("sklearn.feature_selection")?
            .call_method0("VarianceThreshold")?;
        let pipeline = py
            .import("sklearn.pipeline")?
            .call_method1("make_pipeline", (selector, ridge_classifier(py)?))?;
        let model = fit(
            "sklearn.multioutput",
            "MultiOutputClassifier",
            &pipeline,
            &PyDict::new(py),
            &x,
            &y.to_pyarray(py),
        )?;
        for (j, output) in actual.estimators().iter().enumerate() {
            let selector = model.getattr("estimators_")?.get_item(j)?.get_item(0)?;
            let kept: Vec<usize> = selector.call_method1("get_support", (true,))?.extract()?;
            assert_eq!(output.transformer.indices(), kept);
            exact(
                model.getattr("classes_")?.get_item(j)?,
                &actual.classes()[j].to_pyarray(py),
            )?;
        }
        exact(
            model.call_method1("predict", (q.to_pyarray(py),))?,
            &actual.predict(&q).unwrap().to_pyarray(py),
        )
    })
}

#[test]
#[ignore = "requires the scikit-learn reference environment"]
fn target_scaled_pipeline_keeps_training_units_per_output() -> PyResult<()> {
    reference(|py| {
        let (x, q) = shifted_readings(8192, 257);
        let y = Matrix::from_shape_fn((x.nrows(), 3), |(i, j)| {
            let [u, v, w] = [x[[i, 0]], x[[i, 2]], x[[i, 3]]];
            match j {
                0 => 0.25 + u / 8. - v / 16. + v * w / 64.,
                1 => 1000. + 16. * u + 32. * v + 8. * w + u * v,
                _ => 42.,
            }
        });
        let target = TransformedTargetRegressor::new(StandardTargetScaler, LinearRegression);
        let actual = Pipeline::new(VarianceThreshold(0.), MultiOutputRegressor::new(target))
            .fit(&x, &y)
            .unwrap();
        let options = PyDict::new(py);
        options.set_item(
            "regressor",
            py.import("sklearn.linear_model")?
                .call_method0("LinearRegression")?,
        )?;
        options.set_item(
            "transformer",
            py.import("sklearn.preprocessing")?
                .call_method0("StandardScaler")?,
        )?;
        let target = py.import("sklearn.compose")?.call_method(
            "TransformedTargetRegressor",
            (),
            Some(&options),
        )?;
        let outputs = py
            .import("sklearn.multioutput")?
            .call_method1("MultiOutputRegressor", (target,))?;
        let selector = py
            .import("sklearn.feature_selection")?
            .call_method0("VarianceThreshold")?;
        let model = py
            .import("sklearn.pipeline")?
            .call_method1("make_pipeline", (selector, outputs))?
            .call_method1("fit", (x.to_pyarray(py), y.to_pyarray(py)))?;
        let kept: Vec<usize> = model
            .get_item(0)?
            .call_method1("get_support", (true,))?
            .extract()?;
        assert_eq!(actual.transformer.indices(), kept);
        let fitted = model.get_item(1)?.getattr("estimators_")?;
        assert_eq!(actual.estimator.estimators().len(), fitted.len()?);
        // A linear fit can hide the wrong scale when the inverse cancels it.
        for (j, output) in actual.estimator.estimators().iter().enumerate() {
            let transform = fitted.get_item(j)?.getattr("transformer_")?;
            for (name, value) in [
                ("mean_", output.transformer.mean),
                ("scale_", output.transformer.scale),
            ] {
                let expected: f64 = transform.getattr(name)?.get_item(0)?.extract()?;
                assert!((value - expected).abs() < 1e-10, "output {j}: {name}");
            }
        }
        close(
            model.call_method1("predict", (q.to_pyarray(py),))?,
            &actual.predict(&q).unwrap(),
        )
    })
}

#[test]
#[ignore = "requires the scikit-learn reference environment"]
fn independent_regression_and_ordered_regressor_chain() -> PyResult<()> {
    reference(|py| {
        let (x, q) = features();
        let y = array![
            [-2., 0.3, 4.],
            [-1., -1.5, 2.],
            [3., 1., 0.],
            [1., 0.2, -1.],
            [-1., 0.8, 1.],
            [-0.5, -0.4, 1.],
            [2., 3., -1.],
            [1., -2., 1.],
            [-3., -2., 3.],
            [1., 3., 2.],
            [2., 0., 1.],
            [-1., 0.7, -2.],
        ];
        let target = y.to_pyarray(py);
        let query = q.to_pyarray(py);
        let ridge = py
            .import("sklearn.linear_model")?
            .getattr("Ridge")?
            .call0()?;
        let independent = MultiOutputRegressor::new(Ridge::new(1.))
            .fit(&x, &y)
            .unwrap();
        let model = fit(
            "sklearn.multioutput",
            "MultiOutputRegressor",
            &ridge,
            &PyDict::new(py),
            &x,
            &target,
        )?;
        close(
            model.call_method1("predict", (&query,))?,
            &independent.predict(&q).unwrap(),
        )?;
        // A non-self-inverse permutation makes swaps in output restoration visible.
        let mut chain = RegressorChain::new(Ridge::new(1.));
        chain.order = ChainOrder::Explicit(vec![2, 0, 1]);
        for cv in [None, Some(3)] {
            chain.cv = cv;
            let fitted = chain.fit(&x, &y).unwrap();
            let options = PyDict::new(py);
            options.set_item("order", vec![2, 0, 1])?;
            options.set_item("cv", cv)?;
            let model = fit(
                "sklearn.multioutput",
                "RegressorChain",
                &ridge,
                &options,
                &x,
                &target,
            )?;
            exact(model.getattr("order_")?, &fitted.order().to_pyarray(py))?;
            close(
                model.call_method1("predict", (&query,))?,
                &fitted.predict(&q).unwrap(),
            )?;
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the scikit-learn reference environment"]
fn random_classifier_chain_with_hard_and_probability_features() -> PyResult<()> {
    reference(|py| {
        let (x, q) = features();
        let y = indicators();
        let query = q.to_pyarray(py);
        let mut chain = ClassifierChain::new(KNeighborsClassifier::new().with_n_neighbors(3));
        chain.order = ChainOrder::Random(0);
        let options = PyDict::new(py);
        options.set_item("order", "random")?;
        options.set_item("random_state", 0)?;
        for (method, name, cv) in [
            (ChainMethod::Predict, "predict", None),
            (ChainMethod::PredictProba, "predict_proba", Some(3)),
        ] {
            chain.chain_method = method;
            chain.cv = cv;
            let fitted = chain.fit(&x, &y).unwrap();
            options.set_item("chain_method", name)?;
            options.set_item("cv", cv)?;
            let model = fit(
                "sklearn.multioutput",
                "ClassifierChain",
                &neighbors(py)?,
                &options,
                &x,
                &y.to_pyarray(py),
            )?;
            exact(model.getattr("order_")?, &fitted.order().to_pyarray(py))?;
            exact(
                model.call_method1("predict", (&query,))?,
                &fitted.predict(&q).unwrap().to_pyarray(py),
            )?;
            close(
                model.call_method1("predict_proba", (&query,))?,
                &fitted.predict_proba(&q).unwrap(),
            )?;
        }
        Ok(())
    })
}
