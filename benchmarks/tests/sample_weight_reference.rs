#![cfg(feature = "reference")]

//! An all-zero vector is different from a signed vector with a zero sum.
use anyhow::{Error, Result};
use numpy::{PyReadonlyArray2, ToPyArray};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Axis, Labels, Matrix, Vector, array,
    cluster::DBSCAN,
    csr::Features,
    kernel_ridge::KernelRidge,
    linear_model::{LogisticRegression, RANSACRegressor},
    metrics::native::{
        RegressionMetric, RegressionStats, d2_tweedie_score_with_sample_weight,
        mean_tweedie_deviance_with_sample_weight,
    },
};

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn logistic_zero_mass_class_keeps_its_softmax_column() -> Result<()> {
    // Without an intercept, all three scores at the origin must be zero,
    // including the score for the class with no contributing observations.
    let design = |rows, seed| {
        let mut rng = StdRng::seed_from_u64(seed);
        Matrix::from_shape_fn((rows, 6), |_| rng.random_range(-1.0..1.0))
    };
    let x = design(32_768, 154);
    let y = Labels::from_shape_fn(x.nrows(), |i| {
        if i % 5 == 0 {
            29
        } else if x[[i, 0]] + x[[i, 1]] > 0. {
            103
        } else {
            7
        }
    });
    let w = Vector::from_shape_fn(y.len(), |i| if y[i] == 29 { 0. } else { 1. });
    let mut q = design(4_097, 155);
    q.row_mut(0).fill(0.);
    let opts = LogisticRegression::new()
        .with_alpha(1024.)
        .with_tol(1e-10)
        .with_fit_intercept(false);
    let sparse = Features::from(&x).to_csr().map_err(Error::msg)?;
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let kw = PyDict::new(py);
        kw.set_item("fit_intercept", false)?;
        kw.set_item("alpha", opts.alpha)?;
        kw.set_item("tol", opts.tol)?;
        let model = py
            .import("sklearn.linear_model")?
            .getattr("LogisticRegression")?
            .call((), Some(&kw))?;
        model.call_method1(
            "fit",
            (x.to_pyarray(py), y.to_pyarray(py), w.to_pyarray(py)),
        )?;
        let classes: Vec<usize> = model.getattr("classes_")?.extract()?;
        assert_eq!(classes, [7, 29, 103]);
        let query = q.to_pyarray(py);
        let expected: PyReadonlyArray2<'_, f64> = model
            .call_method1("predict_proba", (&query,))?
            .extract()
            .map_err(PyErr::from)?;
        let labels: Vec<usize> = model.call_method1("predict", (&query,))?.extract()?;
        for input in [Features::from(&x), Features::from(&sparse)] {
            let fit = opts
                .fit_with_sample_weight(input, &y, &w)
                .map_err(Error::msg)?;
            assert_eq!(fit.classes(), classes);
            let p = fit.predict_proba(&q).map_err(Error::msg)?;
            assert_eq!(p.dim(), expected.as_array().dim());
            assert!((p[[0, 1]] - 1. / 3.).abs() < 1e-15);
            for (a, b) in p.iter().zip(expected.as_array()) {
                assert!((a - b).abs() < 1e-7, "{a} vs {b}");
            }
            assert_eq!(fit.predict(&q).map_err(Error::msg)?.to_vec(), labels);
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn ransac_weight_is_checked_on_each_draw_and_on_the_final_consensus() -> Result<()> {
    let n = 16_384;
    let x = Matrix::zeros((n, 1));
    let mut y = Vector::zeros(n);
    let mut w = Vector::zeros(n);
    w[0] = 1.;
    let config = RANSACRegressor::new()
        .with_random_state(0)
        .with_residual_threshold(0.25)
        .with_max_trials(1);
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let data = x.to_pyarray(py);
        let check = |k, y: &Vector, w: &Vector, succeeds: bool| -> Result<()> {
            let kw = PyDict::new(py);
            kw.set_item("min_samples", k)?;
            kw.set_item("random_state", config.seed)?;
            kw.set_item("max_trials", config.max_trials)?;
            kw.set_item("residual_threshold", config.residual_threshold)?;
            let model = py
                .import("sklearn.linear_model")?
                .getattr("RANSACRegressor")?
                .call((), Some(&kw))?;
            let expected = model.call_method1("fit", (&data, y.to_pyarray(py), w.to_pyarray(py)));
            let actual = config.with_min_samples(k).fit_with_sample_weight(&x, y, w);
            if !succeeds {
                check_zero_error(py, expected.unwrap_err());
                assert_eq!(actual.unwrap_err(), "selected rows have zero mass");
            } else {
                let model = expected?;
                let fit = actual.map_err(Error::msg)?;
                assert_eq!(fit.n_skips_invalid_data, 0);
                let mask: Vec<bool> = model
                    .getattr("inlier_mask_")?
                    .call_method0("tolist")?
                    .extract()?;
                assert_eq!(fit.inlier_mask, mask);
                let q = array![[-1.], [0.], [1.]];
                let pred: Vec<f64> = model
                    .call_method1("predict", (q.to_pyarray(py),))?
                    .extract()?;
                assert_eq!(fit.predict(&q).map_err(Error::msg)?.to_vec(), pred);
            }
            Ok(())
        };
        check(2, &y, &w, false)?;
        check(n, &y, &w, true)?;
        // This draw has positive mass. Its two contributors average to zero,
        // but neither lies within the band, leaving only zero-weight inliers.
        w[1] = 1.;
        y[0] = 1.;
        y[1] = -1.;
        check(n, &y, &w, false)
    })
}

fn check_zero_error(py: Python<'_>, error: PyErr) {
    assert!(error.is_instance_of::<PyValueError>(py));
    assert!(error.to_string().contains("at least one non-zero"));
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn weighted_losses_and_zero_mass_shard() -> Result<()> {
    let n = 65_537;
    let y = Vector::from_shape_fn(n, |i| 0.5 + (i % 31) as f64 / 8.);
    let mut p = Vector::from_shape_fn(n, |i| 1. + (i % 13) as f64 / 4.);
    p.invert_axis(Axis(0));
    let mut w = Vector::from_shape_fn(n, |i| (i % 4) as f64 / 2.);
    w.invert_axis(Axis(0));
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let metrics = py.import("sklearn.metrics")?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("sample_weight", w.to_pyarray(py))?;
        let (a, b) = (y.to_pyarray(py), p.to_pyarray(py));
        let compare = |name: &str, actual: f64| -> Result<()> {
            let expected: f64 = metrics
                .call_method(name, (&a, &b), Some(&kwargs))?
                .extract()?;
            assert!(
                (actual - expected).abs() < 1e-11,
                "{name}: {actual} vs {expected}"
            );
            Ok(())
        };
        for power in [-1., 0., 1., 1.5, 2., 3.] {
            kwargs.set_item("power", power)?;
            compare(
                "mean_tweedie_deviance",
                mean_tweedie_deviance_with_sample_weight(&y, &p, power, &w).map_err(Error::msg)?,
            )?;
            compare(
                "d2_tweedie_score",
                d2_tweedie_score_with_sample_weight(&y, &p, power, &w).map_err(Error::msg)?,
            )?;
        }
        kwargs.del_item("power")?;
        // The first zero-weight reading is a complete, unscorable batch.
        // After merging, compare the whole history to a single sklearn call.
        let mut state =
            RegressionStats::from_weighted(&array![[y[0]]], &array![[p[0]]], &array![w[0]])
                .map_err(Error::msg)?;
        assert!(state.score(RegressionMetric::Mse).is_err());
        let rest = |mut v: Vector| {
            v.slice_axis_inplace(Axis(0), (1..).into());
            v
        };
        state
            .partial_fit_with_sample_weight(
                &rest(y).insert_axis(Axis(1)),
                &rest(p).insert_axis(Axis(1)),
                &rest(w),
            )
            .map_err(Error::msg)?;
        assert_eq!(state.count(), n);
        compare(
            "mean_squared_error",
            state.score(RegressionMetric::Mse).map_err(Error::msg)?,
        )?;
        compare(
            "r2_score",
            state.score(RegressionMetric::R2).map_err(Error::msg)?,
        )
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn kernel_ridge_zero_and_single_contributor() -> Result<()> {
    let x = array![[1., 2.], [-1., 4.], [3., -2.]];
    let y = array![[1., -1.], [2., 7.], [-1., 0.]];
    let q = array![[0.5, 1.], [-2., 0.], [2., -3.]];
    let ridge = KernelRidge::default();
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let model = py
            .import("sklearn.kernel_ridge")?
            .getattr("KernelRidge")?
            .call0()?;
        let fit = |w: &Vector| {
            model.call_method1(
                "fit",
                (x.to_pyarray(py), y.to_pyarray(py), w.to_pyarray(py)),
            )
        };
        let w = array![0., -0., 0.];
        check_zero_error(py, fit(&w).unwrap_err());
        assert!(ridge.fit_targets(&x, &y, Some(&w), None).is_err());

        let w = array![0., 1.5, 0.];
        let expected = fit(&w)?;
        let actual = ridge
            .fit_targets(&x, &y, Some(&w), None)
            .map_err(Error::msg)?;
        let close = py.import("numpy.testing")?.getattr("assert_allclose")?;
        let tol = PyDict::new(py);
        tol.set_item("rtol", 0.)?;
        tol.set_item("atol", 1e-12)?;
        close.call(
            (
                actual.dual_coef.to_pyarray(py),
                expected.getattr("dual_coef_")?,
            ),
            Some(&tol),
        )?;
        let predictions = actual.predict_targets(&q).map_err(Error::msg)?;
        close.call(
            (
                predictions.to_pyarray(py),
                expected.call_method1("predict", (q.to_pyarray(py),))?,
            ),
            Some(&tol),
        )?;
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn dbscan_zero_inhibitory_and_cancelling_weights() -> Result<()> {
    // Separate groups, each with a duplicate, an exact-radius boundary
    // and an isolated row. Negative weight can turn a core into a border.
    const OFFSETS: [f64; 5] = [0., 0., 1., 2., 5.];
    let x = Matrix::from_shape_fn((10_000, 1), |(i, _)| (i / 5 * 8) as f64 + OFFSETS[i % 5]);
    let db = DBSCAN::new(1.).with_min_samples(3);
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let opts = PyDict::new(py);
        opts.set_item("eps", db.eps)?;
        opts.set_item("min_samples", db.min_samples)?;
        let model = py
            .import("sklearn.cluster")?
            .getattr("DBSCAN")?
            .call((), Some(&opts))?;
        let features = x.to_pyarray(py);
        let fit = |w: &Vector| model.call_method1("fit", (&features, py.None(), w.to_pyarray(py)));
        let zeros = Vector::zeros(x.nrows());
        check_zero_error(py, fit(&zeros).unwrap_err());
        assert!(db.fit_with_sample_weight(&x, &zeros).is_err());

        let equal = py.import("numpy.testing")?.getattr("assert_array_equal")?;
        for weights in [
            [1., 1., 1., 1., 1.],
            [1., 1., 1., -1., 3.],
            [1., 1., -1., 4., -5.],
            [-1., 0., 0., 0., 0.],
        ] {
            let w = Vector::from_shape_fn(x.nrows(), |i| weights[i % weights.len()]);
            let expected = fit(&w)?;
            let actual = db.fit_with_sample_weight(&x, &w).map_err(Error::msg)?;
            equal.call1((actual.labels.to_pyarray(py), expected.getattr("labels_")?))?;
            equal.call1((
                actual.core_sample_indices,
                expected.getattr("core_sample_indices_")?,
            ))?;
            equal.call1((
                actual.components.to_pyarray(py),
                expected.getattr("components_")?,
            ))?;
        }
        Ok(())
    })
}
