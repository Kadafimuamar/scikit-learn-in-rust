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
fn infinities_are_observed_and_only_missing_splits_use_positive_infinity() -> PyResult<()> {
    let inf = f64::INFINITY;
    let q = array![
        [-inf],
        [-f64::MAX],
        [0.],
        [1e300],
        [1e300_f64.next_up()],
        [inf],
        [f64::NAN]
    ];
    Python::initialize();
    Python::attach(|py| {
        let class = py
            .import("sklearn.ensemble")?
            .getattr("HistGradientBoostingRegressor")?;
        let kw = PyDict::new(py);
        kw.set_item("max_iter", 1)?;
        kw.set_item("min_samples_leaf", 1)?;
        kw.set_item("learning_rate", 1.)?;
        // Only the intentional infinity arithmetic in the reference
        // mapper can emit NumPy's invalid-operation warning here.
        let opts = PyDict::new(py);
        opts.set_item("invalid", "ignore")?;
        let errstate = py.import("numpy")?.getattr("errstate")?;
        let y = array![0., 2., 4., 6.];
        for (values, bins) in [
            ([-inf, 0., inf, f64::NAN], 4),
            ([0., 1e305, 1e306, 1e307], 4),
            ([-inf, -1., 1., inf], 3),
            ([0., 1., inf, inf], 2),
            ([-inf, -inf, 1., 2.], 2),
            ([-inf, inf, -inf, inf], 2),
        ] {
            let x = Matrix::from_shape_fn((4, 1), |(i, _)| values[i]);
            let cfg = HistGradientBoostingRegressor::new()
                .with_max_iter(1)
                .with_min_samples_leaf(1)
                .with_learning_rate(1.)
                .with_max_bins(bins);
            kw.set_item("max_bins", bins)?;
            for weights in [None, Some(Vector::ones(4))] {
                let estimator = class.call((), Some(&kw))?;
                let ctx = errstate.call((), Some(&opts))?;
                ctx.call_method0("__enter__")?;
                let result = estimator.call_method1(
                    "fit",
                    (
                        x.to_pyarray(py),
                        y.to_pyarray(py),
                        weights.as_ref().map(|w| w.to_pyarray(py)),
                    ),
                );
                ctx.call_method1("__exit__", (py.None(), py.None(), py.None()))?;
                let fit = result?;
                let mut cuts: Vec<Vec<f64>> = fit
                    .getattr("_bin_mapper")?
                    .getattr("bin_thresholds_")?
                    .extract()?;
                // A NaN threshold is not an ordered split. Check every
                // usable cut, then test routing independently on both sides.
                cuts[0].retain(|v| !v.is_nan());
                let expected: Vec<f64> = fit
                    .call_method1("predict", (q.to_pyarray(py),))?
                    .extract()?;
                let model = match &weights {
                    None => cfg.fit(&x, &y),
                    Some(w) => cfg.fit_with_sample_weight(&x, &y, w),
                }
                .unwrap();
                assert_eq!(model.bin_thresholds(), cuts, "{values:?} {weights:?}");
                let actual = model.predict(&q).unwrap();
                assert_eq!(actual.len(), expected.len());
                assert!(
                    actual
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| (a - b).abs() < 1e-12),
                    "{values:?} {weights:?}: {actual:?} vs {expected:?}"
                );
            }
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn three_bins_route_queries_between_distinct_training_values() -> PyResult<()> {
    let x = Matrix::from_shape_fn((8, 1), |(i, _)| i as f64);
    let y = array![0., 0., 0., 3., 3., 3., 9., 9.];
    let q = array![[2.], [2_f64.next_up()], [4.75], [5.], [5_f64.next_up()]];
    let cfg = HistGradientBoostingRegressor::new()
        .with_max_bins(3)
        .with_max_iter(1)
        .with_min_samples_leaf(1)
        .with_learning_rate(1.);
    Python::initialize();
    Python::attach(|py| {
        let kw = PyDict::new(py);
        kw.set_item("max_bins", 3)?;
        kw.set_item("max_iter", 1)?;
        kw.set_item("min_samples_leaf", 1)?;
        kw.set_item("learning_rate", 1.)?;
        let class = py
            .import("sklearn.ensemble")?
            .getattr("HistGradientBoostingRegressor")?;
        for weights in [
            None,
            Some(Vector::ones(8)),
            Some(array![0., 1., 1., 2., 1., 1., 1., 80.]),
        ] {
            let fit = class.call((), Some(&kw))?.call_method1(
                "fit",
                (
                    x.to_pyarray(py),
                    y.to_pyarray(py),
                    weights.as_ref().map(|w| w.to_pyarray(py)),
                ),
            )?;
            let cuts: Vec<Vec<f64>> = fit
                .getattr("_bin_mapper")?
                .getattr("bin_thresholds_")?
                .extract()?;
            let expected: Vec<f64> = fit
                .call_method1("predict", (q.to_pyarray(py),))?
                .extract()?;
            let model = match weights {
                Some(w) => cfg.fit_with_sample_weight(&x, &y, &w),
                None => cfg.fit(&x, &y),
            }
            .unwrap();
            let predictions = model.predict(&q).unwrap();
            assert_eq!(
                model.bin_thresholds(),
                cuts,
                "predictions {predictions:?} vs {expected:?}"
            );
            assert_eq!(predictions.len(), expected.len());
            // scikit-learn stores gradients in f32 and guards Newton denominators.
            for (a, b) in predictions.iter().zip(expected) {
                assert!((a - b).abs() < 1e-6, "{a} vs {b}");
            }
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn capped_training_draw_uses_weights_once_and_shares_rows_across_columns() -> PyResult<()> {
    // A constant response isolates the mapper from split selection. Compare
    // with explicit unit weights as well: NumPy uses a different draw then.
    // A 10% validation split leaves 200,001 training rows in the last case.
    let n = 200_001;
    let cfg = HistGradientBoostingRegressor::new()
        .with_random_state(196)
        .with_max_bins(8)
        .with_max_iter(1);
    Python::initialize();
    Python::attach(|py| {
        let kw = PyDict::new(py);
        kw.set_item("max_bins", 8)?;
        kw.set_item("max_iter", 1)?;
        kw.set_item("random_state", 196)?;
        let class = py
            .import("sklearn.ensemble")?
            .getattr("HistGradientBoostingRegressor")?;
        for (rows, weights) in [
            (n, None),
            (n, Some(Vector::ones(n))),
            (n, Some(Vector::from_shape_fn(n, |i| [0., 1., 3.][i % 3]))),
            (
                222_224,
                Some(Vector::from_shape_fn(222_224, |i| {
                    [0., 0.1, 0.7, 1.3][i % 4]
                })),
            ),
        ] {
            let x = Matrix::from_shape_fn((rows, 2), |(i, j)| match j {
                0 => i as f64,
                _ if i % 13 == 0 => f64::NAN,
                _ => ((i * 31) % rows) as f64,
            });
            let y = Vector::zeros(rows);
            let stopping = rows != n;
            kw.set_item("early_stopping", stopping)?;
            let cfg = cfg.with_early_stopping(stopping);
            let fit = class.call((), Some(&kw))?.call_method1(
                "fit",
                (
                    x.to_pyarray(py),
                    y.to_pyarray(py),
                    weights.as_ref().map(|w| w.to_pyarray(py)),
                ),
            )?;
            let cuts: Vec<Vec<f64>> = fit
                .getattr("_bin_mapper")?
                .getattr("bin_thresholds_")?
                .extract()?;
            let model = match weights {
                Some(w) => cfg.fit_with_sample_weight(&x, &y, &w),
                None => cfg.fit(&x, &y),
            }
            .unwrap();
            assert_eq!(model.bin_thresholds(), cuts);
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn stopping_partitions_precede_weighting_and_bin_sampling() -> PyResult<()> {
    // Equal class counts with a leftover place force a randomized quota tie.
    // Unique row IDs reveal which rows entered the training partition.
    let n = 10_005;
    let x = Matrix::from_shape_fn(
        (n, 2),
        |(i, j)| if j == 0 { i as f64 } else { (i % 3) as f64 },
    );
    let labels = Labels::from_shape_fn(n, |i| [101, 7, 29][i % 3]);
    let w = Vector::from_shape_fn(n, |i| {
        if labels[i] == 29 {
            0.
        } else {
            1. + (i % 5) as f64
        }
    });
    let y = labels.mapv(|v| v as f64);
    let options = HistBoostingOptions {
        max_iter: 1,
        max_bins: 64,
        random_state: 196,
        ..Default::default()
    };
    Python::initialize();
    Python::attach(|py| {
        let kw = PyDict::new(py);
        kw.set_item("max_iter", 1)?;
        kw.set_item("max_bins", 64)?;
        kw.set_item("random_state", 196)?;
        let ensemble = py.import("sklearn.ensemble")?;
        for (name, target, model) in [
            (
                "HistGradientBoostingRegressor",
                y.to_pyarray(py).into_any(),
                HistGradientBoostingRegressor { options }
                    .fit_with_sample_weight(&x, &y, &w)
                    .unwrap()
                    .bin_thresholds()
                    .to_vec(),
            ),
            (
                "HistGradientBoostingClassifier",
                labels.to_pyarray(py).into_any(),
                HistGradientBoostingClassifier { options }
                    .fit_with_sample_weight(&x, &labels, &w)
                    .unwrap()
                    .bin_thresholds()
                    .to_vec(),
            ),
        ] {
            let fit = ensemble
                .getattr(name)?
                .call((), Some(&kw))?
                .call_method1("fit", (x.to_pyarray(py), target, w.to_pyarray(py)))?;
            let cuts: Vec<Vec<f64>> = fit
                .getattr("_bin_mapper")?
                .getattr("bin_thresholds_")?
                .extract()?;
            assert_eq!(model, cuts, "{name}");
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn single_observed_label_uses_the_binary_link() -> PyResult<()> {
    let x = array![[0.], [1.], [f64::NAN], [4.]];
    let y = Labels::from_elem(4, 71);
    Python::initialize();
    Python::attach(|py| {
        let kw = PyDict::new(py);
        kw.set_item("max_iter", 2)?;
        kw.set_item("min_samples_leaf", 1)?;
        let fit = py
            .import("sklearn.ensemble")?
            .getattr("HistGradientBoostingClassifier")?
            .call((), Some(&kw))?
            .call_method1("fit", (x.to_pyarray(py), y.to_pyarray(py)))?;
        let classes: Vec<usize> = fit.getattr("classes_")?.extract()?;
        let labels: Vec<usize> = fit
            .call_method1("predict", (x.to_pyarray(py),))?
            .extract()?;
        let expected: PyReadonlyArray2<'_, f64> = fit
            .call_method1("predict_proba", (x.to_pyarray(py),))?
            .extract()?;
        let reference = expected.as_array();
        let model = HistGradientBoostingClassifier::new()
            .with_max_iter(2)
            .with_min_samples_leaf(1)
            .fit(&x, &y)
            .unwrap();
        assert_eq!(model.classes(), classes);
        assert_eq!(model.predict(&x).unwrap().to_vec(), labels);
        let probs = model.predict_proba(&x).unwrap();
        assert_eq!(probs.dim(), reference.dim());
        for (&a, &b) in probs.iter().zip(reference) {
            assert!((a - b).abs() <= b * 1e-12, "{a} vs {b}");
        }
        Ok(())
    })
}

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
