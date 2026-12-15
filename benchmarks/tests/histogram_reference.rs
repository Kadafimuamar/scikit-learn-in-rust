#![cfg(feature = "reference")]

use numpy::{PyReadonlyArray2, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Labels, Matrix, Vector, array,
    ensemble::{
        HistBoostingOptions, HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    },
};

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn zero_weight_labels_still_select_the_loss_and_probability_width() -> PyResult<()> {
    // Unknown at fit time vs. encountered at zero weight are different.
    // Make the masked class the *middle* code to catch shifted columns.
    let inputs = |n, seed| {
        let mut rng = StdRng::seed_from_u64(seed);
        Matrix::from_shape_fn((n, 1), |_| rng.random_range(0..8) as f64)
    };
    let x = inputs(32_768, 160);
    let query = inputs(4_097, 161);
    Python::initialize();
    Python::attach(|py| {
        let class = py
            .import("sklearn.ensemble")?
            .getattr("HistGradientBoostingClassifier")?;
        let kw = PyDict::new(py);
        kw.set_item("max_iter", 4)?;
        kw.set_item("max_leaf_nodes", 2)?;
        kw.set_item("early_stopping", false)?;
        kw.set_item("random_state", 160)?;
        let cfg = HistGradientBoostingClassifier::new()
            .with_max_iter(4)
            .with_max_leaf_nodes(Some(2))
            .with_early_stopping(false)
            .with_random_state(160);
        let train = x.to_pyarray(py);
        let q = query.to_pyarray(py);
        let w = Vector::from_shape_fn(x.nrows(), |i| if i % 5 == 0 { 0. } else { 1. });
        for labels in [[7, 29, 101], [7, 29, 7], [101, 29, 101]] {
            let y = Labels::from_shape_fn(x.nrows(), |i| {
                if w[i] == 0. {
                    labels[1]
                } else if (x[[i, 0]] >= 4.) ^ (i % 7 == 0) {
                    labels[2]
                } else {
                    labels[0]
                }
            });
            let fit = class
                .call((), Some(&kw))?
                .call_method1("fit", (&train, y.to_pyarray(py), w.to_pyarray(py)))?;
            let classes: Vec<usize> = fit.getattr("classes_")?.extract()?;
            let width: usize = fit.getattr("n_trees_per_iteration_")?.extract()?;
            let expected: PyReadonlyArray2<'_, f64> =
                fit.call_method1("predict_proba", (&q,))?.extract()?;
            let predicted: Vec<usize> = fit.call_method1("predict", (&q,))?.extract()?;
            let model = cfg.fit_with_sample_weight(&x, &y, &w).unwrap();
            assert_eq!(model.classes(), classes);
            assert_eq!(model.n_trees_per_iteration(), width);
            assert_eq!(model.predict(&query).unwrap().to_vec(), predicted);
            let probs = model.predict_proba(&query).unwrap();
            let reference = expected.as_array();
            assert_eq!(probs.dim(), reference.dim());
            for (&a, &b) in probs.iter().zip(reference) {
                // Relative error also checks the tiny probability of class 29.
                assert!(b > 0. && (a - b).abs() <= b * 1e-7, "{a} vs {b}");
            }
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn zero_weight_rows_count_toward_min_samples_leaf_but_not_bin_cuts() -> PyResult<()> {
    let x = array![[0.], [0.], [1.], [2.]];
    let y = array![0., 0., 9., -1e9];
    let w = array![1., 1., 1., 0.];
    let q = array![[0.5], [0.51], [1.25], [f64::NAN]];
    Python::initialize();
    Python::attach(|py| {
        let kw = PyDict::new(py);
        kw.set_item("max_iter", 1)?;
        kw.set_item("learning_rate", 1.)?;
        kw.set_item("min_samples_leaf", 2)?;
        let clf = py
            .import("sklearn.ensemble")?
            .getattr("HistGradientBoostingRegressor")?;
        let expected: Vec<f64> = clf
            .call((), Some(&kw))?
            .call_method1(
                "fit",
                (x.to_pyarray(py), y.to_pyarray(py), w.to_pyarray(py)),
            )?
            .call_method1("predict", (q.to_pyarray(py),))?
            .extract()?;
        let fit = HistGradientBoostingRegressor::new()
            .with_max_iter(1)
            .with_learning_rate(1.)
            .with_min_samples_leaf(2)
            .fit_with_sample_weight(&x, &y, &w)
            .unwrap();
        assert_eq!(fit.bin_thresholds(), &[vec![0.5]]);
        let actual = fit.predict(&q).unwrap();
        assert_eq!(expected.len(), actual.len());
        assert!(
            actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| (a - b).abs() < 1e-12),
            "native {actual:?} vs reference {expected:?}"
        );
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn missing_bin_on_both_sides_of_a_cut() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let x = array![[1.], [2.], [3.], [4.], [f64::NAN], [f64::NAN]];
        let q = array![[2.5], [2.51], [f64::NAN]];
        let options = HistBoostingOptions {
            max_bins: 2,
            min_samples_leaf: 2,
            max_iter: 1,
            learning_rate: 0.75,
            l2_regularization: 2.,
            early_stopping: Some(false),
            ..Default::default()
        };
        let kwargs = PyDict::new(py);
        kwargs.set_item("max_bins", 2)?;
        kwargs.set_item("min_samples_leaf", 2)?;
        kwargs.set_item("max_iter", 1)?;
        kwargs.set_item("learning_rate", 0.75)?;
        kwargs.set_item("l2_regularization", 2.)?;
        kwargs.set_item("early_stopping", false)?;
        let ensemble = py.import("sklearn.ensemble")?;
        for missing in [0, 1] {
            let labels = array![0_usize, 0, 1, 1, missing, missing];
            let target = labels.mapv(|v| 2. + 6. * v as f64);
            let r = HistGradientBoostingRegressor { options }
                .fit(&x, &target)
                .unwrap();
            let c = HistGradientBoostingClassifier { options }
                .fit(&x, &labels)
                .unwrap();
            for (name, y, method, values) in [
                (
                    "HistGradientBoostingRegressor",
                    target.to_pyarray(py).into_any(),
                    "predict",
                    r.predict(&q).unwrap().to_vec(),
                ),
                (
                    "HistGradientBoostingClassifier",
                    labels.to_pyarray(py).into_any(),
                    "predict_proba",
                    c.predict_proba(&q).unwrap().iter().copied().collect(),
                ),
            ] {
                let reference: Vec<f64> = ensemble
                    .getattr(name)?
                    .call((), Some(&kwargs))?
                    .call_method1("fit", (x.to_pyarray(py), y))?
                    .call_method1(method, (q.to_pyarray(py),))?
                    .call_method0("ravel")?
                    .call_method0("tolist")?
                    .extract()?;
                assert_eq!(values.len(), reference.len());
                for (a, b) in values.iter().zip(reference) {
                    // Upstream histograms use single-precision gradients.
                    assert!((a - b).abs() < 1e-7, "{name}: {a} vs {b}");
                }
            }
        }
        Ok(())
    })
}
