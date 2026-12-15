#![cfg(feature = "reference")]

//! Direct checks of the five frozen batch estimators in `--example traffic`.
//! Both libraries get the same chronological split and feature units.
use numpy::{PyReadonlyArray1, PyReadonlyArray2, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use sklearn_bench::online::traffic::{Questions, initial_centers, split};
use sklearn_rust::{
    Labels, Matrix, Vector,
    cluster::{CentroidInit, KMeans},
    ensemble::RandomForestRegressor,
    neighbors::{KNeighborsClassifier, KernelDensity, Weights},
    tree::DecisionTreeClassifier,
};

fn both_cuts(check: impl Fn(Python<'_>, &Questions, &Questions) -> PyResult<()>) -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let version: String = py.import("sklearn")?.getattr("__version__")?.extract()?;
        assert_eq!(version, "1.10.0");
        for n in [12, 24] {
            let (train, test) = split(n);
            assert_eq!(train.next[n - 1], test.level[[0, 0]]);
            assert_eq!(test.features.nrows(), 35 - n);
            check(py, &train, &test)?;
        }
        Ok(())
    })
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-9, "Rust: {a} vs scikit-learn: {b}");
}

fn matrix(a: &Matrix, b: &Bound<'_, PyAny>) -> PyResult<()> {
    let b = b.extract::<PyReadonlyArray2<'_, f64>>()?;
    let b = b.as_array();
    assert_eq!(a.dim(), b.dim());
    for (&actual, &expected) in a.iter().zip(b.iter()) {
        close(actual, expected);
    }
    Ok(())
}

fn vector(a: &Vector, b: &Bound<'_, PyAny>) -> PyResult<()> {
    let b = b.extract::<PyReadonlyArray1<'_, f64>>()?;
    let b = b.as_array();
    assert_eq!(a.len(), b.len());
    for (&actual, &expected) in a.iter().zip(b.iter()) {
        close(actual, expected);
    }
    Ok(())
}

fn labels(a: &[usize], b: &Bound<'_, PyAny>) -> PyResult<()> {
    assert_eq!(a, b.call_method0("tolist")?.extract::<Vec<usize>>()?);
    Ok(())
}

fn votes(
    model: &Bound<'_, PyAny>,
    queries: &Matrix,
    classes: &[usize],
    predictions: Labels,
    probabilities: Matrix,
) -> PyResult<()> {
    let x = queries.to_pyarray(model.py());
    labels(classes, &model.getattr("classes_")?)?;
    labels(
        predictions.as_slice().unwrap(),
        &model.call_method1("predict", (&x,))?,
    )?;
    matrix(&probabilities, &model.call_method1("predict_proba", (x,))?)
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn frozen_lloyd_centers_and_later_distances() -> PyResult<()> {
    both_cuts(|py, train, test| {
        let init = initial_centers(train);
        let fit = KMeans::new(3)
            .fit_with_options(&train.features, None, &init, Some(1), 0.)
            .unwrap();
        let CentroidInit::Centers(start) = init else {
            unreachable!()
        };
        let args = PyDict::new(py);
        args.set_item("n_clusters", 3)?;
        args.set_item("algorithm", "lloyd")?;
        args.set_item("init", start.to_pyarray(py))?;
        args.set_item("n_init", 1)?;
        args.set_item("tol", 0.)?;
        let model = py
            .import("sklearn.cluster")?
            .getattr("KMeans")?
            .call((), Some(&args))?
            .call_method1("fit", (train.features.to_pyarray(py),))?;
        let q = &test.features;
        matrix(&fit.centers, &model.getattr("cluster_centers_")?)?;
        labels(fit.labels.as_slice().unwrap(), &model.getattr("labels_")?)?;
        close(fit.inertia, model.getattr("inertia_")?.extract()?);
        let later = q.to_pyarray(py);
        labels(
            fit.predict(q).unwrap().as_slice().unwrap(),
            &model.call_method1("predict", (&later,))?,
        )?;
        matrix(
            &fit.transform(q).unwrap(),
            &model.call_method1("transform", (&later,))?,
        )?;
        close(
            fit.score(q).unwrap(),
            model.call_method1("score", (later,))?.extract()?,
        );
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn gaussian_log_densities_of_later_readings() -> PyResult<()> {
    both_cuts(|py, train, test| {
        let kde = py.import("sklearn.neighbors")?.getattr("KernelDensity")?;
        for h in [1., 2.] {
            let args = PyDict::new(py);
            args.set_item("bandwidth", h)?;
            args.set_item("kernel", "gaussian")?;
            let model = kde
                .call((), Some(&args))?
                .call_method1("fit", (train.features.to_pyarray(py),))?;
            let fit = KernelDensity::fit(&train.features, h).unwrap();
            vector(
                &fit.score_samples(&test.features).unwrap(),
                &model.call_method1("score_samples", (test.features.to_pyarray(py),))?,
            )?;
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn later_direction_votes_at_three_neighbors() -> PyResult<()> {
    both_cuts(|py, train, test| {
        // An arbitrary choice among equidistant rows at k could change the
        // vote. Check that the 3rd and 4th closest readings are distinct.
        for q in test.features.rows() {
            let mut distances: Vec<f64> = train
                .features
                .rows()
                .into_iter()
                .map(|row| (&q - &row).mapv(|x| x * x).sum())
                .collect();
            distances.sort_by(f64::total_cmp);
            assert!(distances[2] < distances[3]);
        }
        for (weights, name) in [
            (Weights::Uniform, "uniform"),
            (Weights::Distance, "distance"),
        ] {
            let args = PyDict::new(py);
            args.set_item("n_neighbors", 3)?;
            args.set_item("weights", name)?;
            args.set_item("algorithm", "brute")?;
            let model = py
                .import("sklearn.neighbors")?
                .getattr("KNeighborsClassifier")?
                .call((), Some(&args))?
                .call_method1(
                    "fit",
                    (
                        train.features.to_pyarray(py),
                        train.direction.to_pyarray(py),
                    ),
                )?;
            let fit = KNeighborsClassifier::new()
                .with_n_neighbors(3)
                .with_weights(weights)
                .fit(&train.features, &train.direction)
                .unwrap();
            let x = &test.features;
            votes(
                &model,
                x,
                fit.classes(),
                fit.predict(x).unwrap(),
                fit.predict_proba(x).unwrap(),
            )?;
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn depth_two_direction_tree_on_repeated_levels() -> PyResult<()> {
    both_cuts(|py, train, test| {
        let args = PyDict::new(py);
        args.set_item("max_depth", 2)?;
        args.set_item("random_state", 0)?;
        let model = py
            .import("sklearn.tree")?
            .getattr("DecisionTreeClassifier")?
            .call((), Some(&args))?
            .call_method1(
                "fit",
                (train.level.to_pyarray(py), train.direction.to_pyarray(py)),
            )?;
        let fit = DecisionTreeClassifier::new()
            .with_max_depth(Some(2))
            .fit(&train.level, &train.direction)
            .unwrap();
        let x = &test.level;
        labels(
            fit.apply(x).unwrap().as_slice().unwrap(),
            &model.call_method1("apply", (x.to_pyarray(py),))?,
        )?;
        votes(
            &model,
            x,
            fit.classes(),
            fit.predict(x).unwrap(),
            fit.predict_proba(x).unwrap(),
        )
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn later_flow_from_a_nonbootstrap_forest() -> PyResult<()> {
    both_cuts(|py, train, test| {
        let args = PyDict::new(py);
        args.set_item("n_estimators", 5)?;
        args.set_item("bootstrap", false)?;
        args.set_item("max_depth", 2)?;
        args.set_item("max_features", 1.0)?;
        args.set_item("random_state", 0)?;
        args.set_item("n_jobs", 1)?;
        let model = py
            .import("sklearn.ensemble")?
            .getattr("RandomForestRegressor")?
            .call((), Some(&args))?
            .call_method1(
                "fit",
                (train.level.to_pyarray(py), train.next.to_pyarray(py)),
            )?;
        let fit = RandomForestRegressor::new()
            .with_bootstrap(false)
            .with_n_estimators(5)
            .with_max_depth(Some(2))
            .fit(&train.level, &train.next)
            .unwrap();
        let x = &test.level;
        let leaves = fit.apply(x).unwrap();
        let expected = model
            .call_method1("apply", (x.to_pyarray(py),))?
            .call_method0("tolist")?
            .extract::<Vec<Vec<usize>>>()?;
        assert_eq!(leaves.dim(), (expected.len(), 5));
        for (row, reference) in leaves.rows().into_iter().zip(expected) {
            assert_eq!(row.as_slice().unwrap(), reference);
        }
        vector(
            &fit.predict(x).unwrap(),
            &model.call_method1("predict", (x.to_pyarray(py),))?,
        )
    })
}
