#![cfg(feature = "reference")]

//! Small numerical comparisons against the benchmark environment, without timing.
use numpy::{IntoPyArray, PyReadonlyArrayDyn};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use sklearn_rust::{
    Axis, Matrix, Vector, array,
    csr::Features,
    linear_model::{
        LogisticRegression, Ridge, SGDClassifier, SGDOneClassSVM, SGDRegressor, SgdLoss,
        SgdOptions, SgdPenalty, SgdRate, SolverStop,
    },
};

fn reference(check: impl FnOnce(Python<'_>) -> PyResult<()>) -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let version = py
            .import("sklearn")?
            .getattr("__version__")?
            .extract::<String>()?;
        assert_eq!(version, "1.10.0");
        check(py)
    })
}

// Capture only the category, not the wording of optimizer warnings. Restore
// the warning filters before propagating a fit error or asserting anything.
fn fit<'py>(
    name: &str,
    options: &Bound<'py, PyDict>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    weights: Option<&Vector>,
) -> PyResult<(Bound<'py, PyAny>, bool)> {
    let py = options.py();
    let model = py
        .import("sklearn.linear_model")?
        .getattr(name)?
        .call((), Some(options))?;
    let kwargs = PyDict::new(py);
    if let Some(w) = weights {
        kwargs.set_item("sample_weight", w.clone().into_pyarray(py))?;
    }
    let convergence = py
        .import("sklearn.exceptions")?
        .getattr("ConvergenceWarning")?;
    let capture = PyDict::new(py);
    capture.set_item("record", true)?;
    capture.set_item("action", "always")?;
    let context = py
        .import("warnings")?
        .getattr("catch_warnings")?
        .call((), Some(&capture))?;
    let records = context.call_method0("__enter__")?;
    let result = model.call_method("fit", (x, y), Some(&kwargs));
    context.call_method1("__exit__", (py.None(), py.None(), py.None()))?;
    result?;
    let mut warned = false;
    for record in records.try_iter()? {
        warned |= record?.getattr("category")?.is(&convergence);
    }
    Ok((model, warned))
}

fn values(output: &Bound<'_, PyAny>) -> PyResult<Vector> {
    let a = output.extract::<PyReadonlyArrayDyn<'_, f64>>()?;
    Ok(Vector::from_iter(a.as_array().iter().copied()))
}

fn near(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "{actual:e} vs {expected:e} (tol {tol:e})"
    );
}

#[test]
#[ignore = "requires the pinned scikit-learn benchmark environment"]
fn ridge_duplicate_columns_at_a_large_offset() -> PyResult<()> {
    reference(|py| {
        let t = Vector::from_shape_fn(256, |i| if i % 2 == 0 { -2. } else { 2. });
        let x = Matrix::from_shape_fn((256, 3), |(i, j)| if j < 2 { t[i] } else { 0. });
        let y = 5. + 3. * &t;
        let options = PyDict::new(py);
        options.set_item("alpha", 1024.)?;
        options.set_item("solver", "svd")?;
        let target = y.clone().into_pyarray(py);
        // Compare identical inputs first. At 10^15 + 1 the upstream mean
        // loses precision. Translation changes only the unpenalized intercept.
        for (offset, reference_offset, ulp) in
            [(1e12, 1e12, 2_f64.powi(-12)), (1e15 + 1., 0., 0.25)]
        {
            let shifted = &x + offset;
            let rust = Ridge::new(1024.).fit(&shifted, &y).unwrap();
            let design = (&x + reference_offset).into_pyarray(py);
            let (model, _) = fit("Ridge", &options, &design, &target, None)?;
            let coef = values(&model.getattr("coef_")?)?;
            let prediction = values(&model.call_method1("predict", (&design,))?)?;
            for j in 0..3 {
                near(rust.coef[j], coef[j], 1e-12);
            }
            for (i, &p) in rust.predict(&shifted).unwrap().iter().enumerate() {
                near(p, prediction[i], ulp);
            }
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn benchmark environment"]
fn lsqr_extreme_target_scales_match_svd_predictions() -> PyResult<()> {
    reference(|py| {
        let x = array![[1.]];
        let csr = Features::from(&x).to_csr().unwrap();
        let design = x.into_pyarray(py);
        let options = PyDict::new(py);
        options.set_item("solver", "svd")?;
        options.set_item("alpha", 1.)?;
        options.set_item("fit_intercept", false)?;
        for scale in [1e-200, 1e200] {
            let y = array![scale];
            let (rust, reports) = Ridge::new(1.)
                .solve_lsqr(&csr, y.view().insert_axis(Axis(1)), None, false, 1e-12, 1)
                .unwrap();
            let (model, _) = fit("Ridge", &options, &design, &y.into_pyarray(py), None)?;
            let pred = values(&model.call_method1("predict", (&design,))?)?;
            assert_eq!(reports[0].stop_reason, SolverStop::Converged);
            near(
                rust.predict(&csr).unwrap()[[0, 0]] / scale,
                pred[0] / scale,
                1e-14,
            );
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn benchmark environment"]
fn weighted_lsqr_residuals_before_and_at_convergence() -> PyResult<()> {
    reference(|py| {
        let x = array![[1., 0.], [0., 2.]];
        let y = array![2., 5.];
        let w = array![4., 4.];
        let csr = Features::from(&x).to_csr().unwrap();
        let design = py
            .import("scipy.sparse")?
            .getattr("csr_matrix")?
            .call1((x.clone().into_pyarray(py),))?;
        let target = y.clone().into_pyarray(py);
        let options = PyDict::new(py);
        options.set_item("alpha", 4.)?;
        options.set_item("solver", "lsqr")?;
        options.set_item("fit_intercept", false)?;
        options.set_item("tol", 1e-12)?;
        for limit in [1, 2] {
            options.set_item("max_iter", limit)?;
            let (model, _) = fit("Ridge", &options, &design, &target, Some(&w))?;
            let (rust, reports) = Ridge::new(4.)
                .solve_lsqr(
                    &csr,
                    y.view().insert_axis(Axis(1)),
                    Some(&w),
                    false,
                    1e-12,
                    limit,
                )
                .unwrap();
            let report = reports[0];
            let steps = model.getattr("n_iter_")?.get_item(0)?.extract::<usize>()?;
            assert_eq!(report.n_iter, steps);
            let b = values(&model.getattr("coef_")?)?;
            let pred = values(&model.call_method1("predict", (&design,))?)?;
            let actual = rust.predict(&csr).unwrap();
            for i in 0..2 {
                near(actual[[i, 0]], pred[i], 1e-12);
            }
            // Rust divides the weighted objective by max(w), leaving unit damping.
            let r = &y - pred;
            let g = x.t().dot(&r) - &b;
            near(report.residual_norm, (r.dot(&r) + b.dot(&b)).sqrt(), 1e-12);
            near(report.normal_residual_norm, g.dot(&g).sqrt(), 1e-12);
            if limit == 1 {
                assert!(g.dot(&g) > 1.);
                assert_eq!(report.stop_reason, SolverStop::IterationLimit);
            } else {
                assert!(g.dot(&g) < 1e-24);
                assert_eq!(report.stop_reason, SolverStop::Converged);
            }
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn benchmark environment"]
fn logistic_stationarity_and_extreme_multinomial_tails() -> PyResult<()> {
    reference(|py| {
        let x = array![[-1., -1., 3.], [1., 1., 3.]];
        let labels = array![0_usize, 1];
        let cfg = LogisticRegression::new()
            .with_alpha(1. / 3_f64.ln())
            .with_tol(1e-10);
        let rust = cfg.fit(&x, &labels).unwrap();
        let options = PyDict::new(py);
        options.set_item("solver", "lbfgs")?;
        options.set_item("alpha", cfg.alpha)?;
        options.set_item("tol", cfg.tol)?;
        let design = x.clone().into_pyarray(py);
        let (model, warned) = fit(
            "LogisticRegression",
            &options,
            &design,
            &labels.into_pyarray(py),
            None,
        )?;
        assert!(!warned);
        assert_eq!(rust.stop_reason(), SolverStop::Converged);
        let probabilities = values(&model.call_method1("predict_proba", (&design,))?)?;
        let actual = rust.predict_proba(&x).unwrap();
        for (i, &p) in actual.iter().enumerate() {
            near(p, probabilities[i], 1e-8);
        }

        // At this scale both L-BFGS implementations take a unit first step.
        let x = Matrix::eye(3) * (40. * 2_f64.sqrt());
        let labels = array![0_usize, 1, 2];
        let rust = cfg
            .with_alpha(0.)
            .with_tol(1e-16)
            .with_fit_intercept(false)
            .with_max_iter(1)
            .fit(&x, &labels)
            .unwrap();
        options.set_item("alpha", 0.)?;
        options.set_item("tol", 1e-16)?;
        options.set_item("fit_intercept", false)?;
        options.set_item("max_iter", 1)?;
        let (model, warned) = fit(
            "LogisticRegression",
            &options,
            &x.clone().into_pyarray(py),
            &labels.into_pyarray(py),
            None,
        )?;
        assert!(warned);
        assert_eq!(rust.stop_reason(), SolverStop::IterationLimit);
        assert_eq!(
            rust.n_iter(),
            model.getattr("n_iter_")?.get_item(0)?.extract::<usize>()?
        );
        let p = values(&model.call_method1("predict_proba", (x.clone().into_pyarray(py),))?)?;
        // The winner rounds to one. Recover the loss and gradient from the
        // two losing probabilities instead of subtracting from that winner.
        let tail = p[1] + p[2];
        near(rust.loss / -(-tail).ln_1p(), 1., 1e-12);
        near(rust.gradient_norm / (x[[0, 0]] * tail / 3.), 1., 1e-12);
        let extreme = &x * 25.;
        let scores =
            values(&model.call_method1("decision_function", (extreme.clone().into_pyarray(py),))?)?;
        near(
            rust.predict_log_proba(&extreme).unwrap()[[0, 1]],
            scores[1] - scores[0],
            1e-10,
        );
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn benchmark environment"]
fn weighted_sgd_epochs_and_patience() -> PyResult<()> {
    reference(|py| {
        let x = array![[1., 1., 0.]];
        let y = array![3.];
        let w = array![1.5];
        let design = x.clone().into_pyarray(py);
        let target = y.clone().into_pyarray(py);
        let options = PyDict::new(py);
        options.set_item("alpha", 1.)?;
        options.set_item("fit_intercept", false)?;
        options.set_item("learning_rate", "constant")?;
        options.set_item("eta0", 0.125)?;
        options.set_item("shuffle", false)?;
        options.set_item("n_iter_no_change", 1)?;
        for (limit, tol, reason, warning) in [
            (2, Some(1e-8), SolverStop::IterationLimit, true),
            (2, Some(10.), SolverStop::Converged, true),
            (3, Some(10.), SolverStop::Converged, false),
            (2, None, SolverStop::FixedEpochs, false),
        ] {
            options.set_item("max_iter", limit)?;
            options.set_item("tol", tol)?;
            let (model, warned) = fit("SGDRegressor", &options, &design, &target, Some(&w))?;
            let rust = SGDRegressor {
                options: SgdOptions {
                    alpha: 1.,
                    fit_intercept: false,
                    learning_rate: SgdRate::Constant(0.125),
                    shuffle: false,
                    max_iter: limit,
                    n_iter_no_change: 1,
                    tol,
                    ..Default::default()
                },
                ..Default::default()
            }
            .fit_with_sample_weight(&x, &y, &w)
            .unwrap();
            assert_eq!(warned, warning);
            assert_eq!(rust.stop_reason(), reason);
            assert_eq!(rust.n_iter(), model.getattr("n_iter_")?.extract::<usize>()?);
            let prediction = values(&model.call_method1("predict", (&design,))?)?;
            near(rust.predict(&x).unwrap()[0], prediction[0], 1e-14);
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn benchmark environment"]
fn averaged_regression_after_each_snapshot() -> PyResult<()> {
    use sklearn_rust::linear_model::SgdRegressorFit;
    reference(|py| {
        let rows = array![[0.1, 0.], [0.3, -1.], [0., 1.], [-0.5, 0.8]];
        let labels = array![0.25, -0.5, 0.2, 0.75];
        let config = SGDRegressor {
            options: SgdOptions {
                average: Some(3),
                shuffle: false,
                ..SGDRegressor::default().options
            },
            ..Default::default()
        };
        let kwargs = PyDict::new(py);
        kwargs.set_item("average", 3)?;
        kwargs.set_item("shuffle", false)?;
        let reference = py
            .import("sklearn.linear_model")?
            .getattr("SGDRegressor")?
            .call((), Some(&kwargs))?;
        let queries = rows.clone().into_pyarray(py);
        let mut fit: Option<SgdRegressorFit> = None;
        for step in 0..16 {
            let i = step % rows.nrows();
            let x = rows.row(i);
            reference.call_method1(
                "partial_fit",
                (
                    x.to_owned().insert_axis(Axis(0)).into_pyarray(py),
                    array![labels[i]].into_pyarray(py),
                ),
            )?;
            let next = if let Some(old) = fit.take() {
                let bytes = serde_json::to_vec(&old).unwrap();
                let mut loaded: SgdRegressorFit = serde_json::from_slice(&bytes).unwrap();
                loaded.partial_fit_one(x, labels[i]).unwrap();
                loaded
            } else {
                config.partial_fit_one(x, labels[i]).unwrap()
            };
            let predictions = values(&reference.call_method1("predict", (&queries,))?)?;
            for (&a, &b) in next.predict(&rows).unwrap().iter().zip(&predictions) {
                near(a, b, 1e-12);
            }
            assert_eq!(next.samples_seen(), step + 1);
            assert_eq!(
                reference.getattr("t_")?.extract::<f64>()?,
                (step + 2) as f64
            );
            fit = Some(next);
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn benchmark environment"]
fn sgd_mixed_singletons_and_shuffled_batches() -> PyResult<()> {
    use sklearn_rust::linear_model::{SgdClassifierFit, SgdOutlierFit, SgdRegressorFit};
    reference(|py| {
        let x = array![
            [0.2, -0.5],
            [1., 0.1],
            [-0.4, 0.3],
            [0.3, 1.1],
            [0.9, -0.4],
            [-1.1, -0.8],
            [0.1, 0.6],
            [-0.7, 0.5]
        ];
        let y = array![1., -1., 0.25, 0.5, -0.75, 0., 0.1, 1.2];
        let queries = x.clone().into_pyarray(py);
        let classes = py.import("sklearn.linear_model")?;
        for shuffle in [false, true] {
            let options = SgdOptions {
                shuffle,
                seed: 173,
                learning_rate: SgdRate::Constant(0.125),
                ..Default::default()
            };
            let kwargs = PyDict::new(py);
            kwargs.set_item("shuffle", shuffle)?;
            kwargs.set_item("random_state", 173)?;
            kwargs.set_item("learning_rate", "constant")?;
            kwargs.set_item("eta0", 0.125)?;
            let check = |model: &Bound<'_, PyAny>,
                         method: &str,
                         actual: &[f64],
                         seen: usize|
             -> PyResult<()> {
                let expected = values(&model.call_method1(method, (&queries,))?)?;
                assert_eq!(actual.len(), expected.len());
                assert_eq!(model.getattr("t_")?.extract::<f64>()?, (seen + 1) as f64);
                for (&a, &b) in actual.iter().zip(&expected) {
                    near(a, b, 1e-12);
                }
                Ok(())
            };
            let reg = classes.getattr("SGDRegressor")?.call((), Some(&kwargs))?;
            let svm = classes.getattr("SGDOneClassSVM")?.call((), Some(&kwargs))?;
            let mut native: Option<SgdRegressorFit> = None;
            let mut novelty: Option<SgdOutlierFit> = None;
            let batches: [&[usize]; 3] = [&[0], &[1, 2, 3, 4, 5, 6], &[7]];
            for rows in batches {
                let xb = x.select(Axis(0), rows);
                let yb = y.select(Axis(0), rows);
                let xp = xb.clone().into_pyarray(py);
                reg.call_method1("partial_fit", (&xp, yb.clone().into_pyarray(py)))?;
                svm.call_method1("partial_fit", (&xp,))?;
                if let Some(m) = &mut native {
                    if rows.len() == 1 {
                        m.partial_fit_one(xb.row(0), yb[0]).unwrap();
                    } else {
                        m.partial_fit(&xb, &yb, None).unwrap();
                    }
                } else {
                    native = Some(
                        SGDRegressor {
                            options,
                            ..Default::default()
                        }
                        .partial_fit_one(xb.row(0), yb[0])
                        .unwrap(),
                    );
                }
                if let Some(m) = &mut novelty {
                    m.partial_fit(&xb, None).unwrap();
                } else {
                    novelty = Some(
                        SGDOneClassSVM {
                            options,
                            ..Default::default()
                        }
                        .partial_fit(&xb, None)
                        .unwrap(),
                    );
                }
                let m = native.as_ref().unwrap();
                check(
                    &reg,
                    "predict",
                    &m.predict(&x).unwrap().to_vec(),
                    m.samples_seen(),
                )?;
                let n = novelty.as_ref().unwrap();
                check(
                    &svm,
                    "decision_function",
                    &n.decision_function(&x).unwrap().to_vec(),
                    n.samples_seen(),
                )?;
            }
            kwargs.set_item("loss", "log_loss")?;
            for k in [2, 3] {
                let model = classes.getattr("SGDClassifier")?.call((), Some(&kwargs))?;
                let declared: Vec<usize> = (0..k).collect();
                let mut native: Option<SgdClassifierFit> = None;
                for rows in batches {
                    let xb = x.select(Axis(0), rows);
                    let yb = sklearn_rust::Labels::from_iter(rows.iter().map(|i| i % k));
                    model.call_method1(
                        "partial_fit",
                        (
                            xb.clone().into_pyarray(py),
                            yb.clone().into_pyarray(py),
                            &declared,
                        ),
                    )?;
                    if let Some(m) = &mut native {
                        m.partial_fit(&xb, &yb, None).unwrap();
                    } else {
                        native = Some(
                            SGDClassifier {
                                options,
                                loss: SgdLoss::LogLoss,
                                ..Default::default()
                            }
                            .partial_fit(&xb, &yb, &declared, None)
                            .unwrap(),
                        );
                    }
                    let m = native.as_ref().unwrap();
                    let margins = m.decision_function(&x).unwrap();
                    check(
                        &model,
                        "decision_function",
                        margins.as_slice().unwrap(),
                        m.samples_seen(),
                    )?;
                }
            }
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn benchmark environment"]
fn sgd_binary_probabilities_and_extreme_margins() -> PyResult<()> {
    reference(|py| {
        let x = array![[0.], [1.]];
        let labels = array![0_usize, 1];
        let rust = SGDClassifier {
            loss: SgdLoss::LogLoss,
            options: SgdOptions {
                learning_rate: SgdRate::Constant(2.),
                penalty: SgdPenalty::None,
                fit_intercept: false,
                shuffle: false,
                max_iter: 1,
                tol: None,
                ..Default::default()
            },
            ..Default::default()
        }
        .fit(&x, &labels)
        .unwrap();
        let options = PyDict::new(py);
        options.set_item("loss", "log_loss")?;
        options.set_item("learning_rate", "constant")?;
        options.set_item("eta0", 2.)?;
        options.set_item("penalty", py.None())?;
        options.set_item("fit_intercept", false)?;
        options.set_item("shuffle", false)?;
        options.set_item("max_iter", 1)?;
        options.set_item("tol", py.None())?;
        let (model, _) = fit(
            "SGDClassifier",
            &options,
            &x.into_pyarray(py),
            &labels.into_pyarray(py),
            None,
        )?;
        let query = array![[40.], [-40.], [-710.]];
        let actual = rust.predict_proba(&query).unwrap();
        let query = query.into_pyarray(py);
        let p = values(&model.call_method1("predict_proba", (&query,))?)?;
        let z = values(&model.call_method1("decision_function", (&query,))?)?;
        // Use the reflected positive probability when 1 - sigmoid(40)
        // cancels, and the upstream margin when exp(710) overflows.
        near(actual[[0, 0]] / p[3], 1., 1e-13);
        near(actual[[2, 1]] / z[2].exp(), 1., 1e-13);
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn benchmark environment"]
fn nonfinite_weights_fail_instead_of_returning_an_iterate() -> PyResult<()> {
    reference(|py| {
        let x = array![[-1.], [1.]];
        let y = array![0., 1.];
        let w = array![1., f64::NAN];
        assert!(Ridge::new(1.).fit_with_sample_weight(&x, &y, &w).is_err());
        assert!(
            LogisticRegression::new()
                .fit_with_sample_weight(&x, &array![0, 1], &w)
                .is_err()
        );
        assert!(
            SGDRegressor::default()
                .fit_with_sample_weight(&x, &y, &w)
                .is_err()
        );
        let design = x.into_pyarray(py);
        let target = y.into_pyarray(py);
        for name in ["Ridge", "LogisticRegression", "SGDRegressor"] {
            let error = fit(name, &PyDict::new(py), &design, &target, Some(&w)).unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py), "{name}: {error}");
        }
        Ok(())
    })
}
