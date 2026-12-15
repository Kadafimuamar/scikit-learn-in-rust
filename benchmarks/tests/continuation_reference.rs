#![cfg(feature = "reference")]
//! Change the settings between calls, without replaying the first batch.
//! The unsupervised cases cover Birch, IncrementalPCA, MiniBatchNMF and
//! LatentDirichletAllocation on independent held-out rows.
use numpy::{PyReadonlyArrayDyn, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Labels, Matrix, Vector,
    csr::{CsrMatrix, Features},
    linear_model::{
        SGDClassifier, SGDOneClassSVM, SGDRegressor, SgdBatch, SgdLoss, SgdOptions, SgdPenalty,
        SgdRate, SgdRegressorFit,
    },
    naive_bayes::{BernoulliNB, CategoricalNB, ComplementNB, DiscreteOptions, MultinomialNB},
};

#[path = "continuation_reference/unsupervised.rs"]
mod unsupervised;

#[test]
#[ignore = "requires pinned scikit-learn"]
fn birch_split_settings_follow_the_parent() -> PyResult<()> {
    reference(unsupervised::birch)
}

#[test]
#[ignore = "requires pinned scikit-learn"]
fn incremental_whitening_is_a_readout_choice() -> PyResult<()> {
    reference(unsupervised::whitening)
}

#[test]
#[ignore = "requires pinned scikit-learn"]
fn nmf_retains_discount_when_penalties_change() -> PyResult<()> {
    reference(unsupervised::nmf)
}

#[test]
#[ignore = "requires pinned scikit-learn"]
fn online_topics_keep_priors_and_change_schedule() -> PyResult<()> {
    reference(unsupervised::topics)
}

fn reference(test: impl FnOnce(Python<'_>) -> PyResult<()>) -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        assert_eq!(
            py.import("sklearn")?
                .getattr("__version__")?
                .extract::<String>()?,
            "1.10.0"
        );
        test(py)
    })
}

fn csr<'py>(py: Python<'py>, x: &CsrMatrix) -> PyResult<Bound<'py, PyAny>> {
    let (offsets, indices, values) = x.clone().into_parts();
    let kwargs = PyDict::new(py);
    kwargs.set_item("shape", x.shape())?;
    py.import("scipy.sparse")?
        .getattr("csr_matrix")?
        .call(((values, indices, offsets),), Some(&kwargs))
}

fn close<'a>(
    actual: impl IntoIterator<Item = &'a f64>,
    expected: &Bound<'_, PyAny>,
    tol: f64,
) -> PyResult<()> {
    let expected = expected.extract::<PyReadonlyArrayDyn<f64>>()?;
    let mut actual = actual.into_iter();
    for &b in expected.as_array() {
        let &a = actual.next().unwrap();
        assert!(
            (a - b).abs() <= tol,
            "{a} vs {b} (absolute tolerance {tol})"
        );
    }
    assert!(actual.next().is_none());
    Ok(())
}

// Eight disjoint ranges per row, including one noisy class signal. Quarter
// counts also exercise the uncached branch of the smoothed logarithm.
fn documents(seed: u64, rows: usize) -> (CsrMatrix, Labels) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut cols = Vec::with_capacity(8 * rows);
    let mut data = Vec::with_capacity(8 * rows);
    let y = Labels::from_shape_fn(rows, |_| {
        let label = rng.random_range(0..3);
        for j in 0..8 {
            cols.push(if j == 0 && rng.random_bool(0.6) {
                label
            } else {
                512 * j + rng.random_range(0..512)
            });
            data.push(rng.random_range(1..=16) as f64 / 4.);
        }
        label
    });
    let offsets = (0..=rows).map(|i| i * 8).collect();
    (
        CsrMatrix::new((rows, 4096), offsets, cols, data).unwrap(),
        y,
    )
}

#[test]
#[ignore = "requires pinned scikit-learn"]
fn sparse_counts_survive_new_cutoffs_and_smoothing() -> PyResult<()> {
    let (a, ya) = documents(174, 16_384);
    let (b, yb) = documents(175, 16_384);
    let (q, _) = documents(176, 4_097);
    reference(|py| {
        let nb = py.import("sklearn.naive_bayes")?;
        let (first, later, queries) = (csr(py, &a)?, csr(py, &b)?, csr(py, &q)?);
        let cases: [(&str, DiscreteOptions, DiscreteOptions); 3] = [
            (
                "MultinomialNB",
                MultinomialNB::default().into(),
                MultinomialNB {
                    alpha: 0.25,
                    fit_prior: false,
                }
                .into(),
            ),
            (
                "BernoulliNB",
                BernoulliNB::default().into(),
                BernoulliNB {
                    alpha: 0.25,
                    fit_prior: false,
                    binarize: Some(1.5),
                }
                .into(),
            ),
            (
                "ComplementNB",
                ComplementNB::default().into(),
                ComplementNB {
                    alpha: 0.25,
                    norm: true,
                }
                .into(),
            ),
        ];
        for (name, initial, next) in cases {
            let model = nb.getattr(name)?.call0()?;
            let ids = [2, 0, 1];
            model.call_method1("partial_fit", (&first, ya.to_pyarray(py), ids))?;
            let params = PyDict::new(py);
            params.set_item("alpha", 0.25)?;
            if name == "ComplementNB" {
                params.set_item("norm", true)?;
            } else {
                params.set_item("fit_prior", false)?;
            }
            if name == "BernoulliNB" {
                params.set_item("binarize", 1.5)?;
            }
            model.call_method("set_params", (), Some(&params))?;
            model.call_method1("partial_fit", (&later, yb.to_pyarray(py)))?;
            let mut fit = initial.fit_with_classes(&a, &ya, &ids).unwrap();
            fit.partial_fit_with_config(&b, &yb, next).unwrap();
            close(fit.class_count(), &model.getattr("class_count_")?, 0.)?;
            close(fit.feature_count(), &model.getattr("feature_count_")?, 0.)?;
            close(
                fit.class_log_prior(),
                &model.getattr("class_log_prior_")?,
                1e-12,
            )?;
            close(
                fit.feature_log_prob(),
                &model.getattr("feature_log_prob_")?,
                1e-12,
            )?;
            close(
                &fit.predict_proba(&q).unwrap(),
                &model.call_method1("predict_proba", (&queries,))?,
                1e-10,
            )?;
            let expected: Vec<usize> = model.call_method1("predict", (&queries,))?.extract()?;
            assert_eq!(fit.predict(&q).unwrap().to_vec(), expected, "{name}");
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires pinned scikit-learn"]
fn categorical_widths_keep_earlier_codes() -> PyResult<()> {
    let mut rng = StdRng::seed_from_u64(174);
    let mut batch =
        |rows, upper| Matrix::from_shape_fn((rows, 5), |_| rng.random_range(0..upper) as f64);
    let (a, b, q) = (batch(4096, 24), batch(4096, 7), batch(1025, 24));
    let labels = |x: &Matrix| x.column(0).mapv(|v| v as usize % 3);
    let (ya, yb) = (labels(&a), labels(&b));
    reference(|py| {
        let model = py
            .import("sklearn.naive_bayes")?
            .getattr("CategoricalNB")?
            .call0()?;
        model.call_method1(
            "partial_fit",
            (a.to_pyarray(py), ya.to_pyarray(py), [0, 1, 2]),
        )?;
        let params = PyDict::new(py);
        params.set_item("alpha", 0.125)?;
        params.set_item("min_categories", 10)?;
        model.call_method("set_params", (), Some(&params))?;
        model.call_method1("partial_fit", (b.to_pyarray(py), yb.to_pyarray(py)))?;
        let mut fit = CategoricalNB::default().fit(&a, &ya).unwrap();
        let cfg = CategoricalNB {
            min_categories: vec![10],
            ..CategoricalNB::new(0.125)
        };
        fit.partial_fit_with_config(&b, &yb, cfg).unwrap();
        let widths: Vec<usize> = model.getattr("n_categories_")?.extract()?;
        assert_eq!(fit.batch_categories(), widths);
        assert_eq!(fit.n_categories(), &[24; 5]);
        close(
            &fit.predict_proba(&q).unwrap(),
            &model.call_method1("predict_proba", (q.to_pyarray(py),))?,
            1e-12,
        )
    })
}

#[test]
#[ignore = "requires pinned scikit-learn"]
fn averaged_steps_across_reconfigured_batches_and_restarts() -> PyResult<()> {
    let features = |seed, rows| {
        let mut rng = StdRng::seed_from_u64(seed);
        Matrix::from_shape_fn((rows, 17), |_| {
            if rng.random_bool(0.4) {
                rng.random_range(-1.0..1.)
            } else {
                0.
            }
        })
    };
    let q = features(177, 2049);
    reference(|py| {
        let linear = py.import("sklearn.linear_model")?;
        for sparse in [false, true] {
            let reg = linear.getattr("SGDRegressor")?.call0()?;
            let cls = linear.getattr("SGDClassifier")?.call0()?;
            cls.setattr("loss", "log_loss")?;
            let mut regression: Option<SgdRegressorFit> = None;
            let mut classifier = None;
            let mut rows = 0;
            for (seed, n, ratio, eta, average, intercept) in [
                (174, 17, 1., 0.04, Some(29), true),
                (175, 2011, 0.3, 0.01, Some(29), true),
                (176, 1024, 1., 0.02, Some(13), false),
                (178, 512, 0.5, 0.01, None, true),
                (179, 532, 0.5, 0.01, Some(41), true),
            ] {
                let x = features(seed, n);
                let y = Vector::from_shape_fn(n, |i| x[[i, 0]] - 0.7 * x[[i, 4]] + 0.15);
                let labels = y.mapv(|v| usize::from(v > 0.));
                let compressed = Features::from(&x).to_csr().unwrap();
                let (input, data) = if sparse {
                    (Features::from(&compressed), csr(py, &compressed)?)
                } else {
                    (Features::from(&x), x.to_pyarray(py).into_any())
                };
                let params = PyDict::new(py);
                params.set_item("random_state", seed)?;
                if let Some(start) = average {
                    params.set_item("average", start)?;
                } else {
                    params.set_item("average", false)?;
                }
                params.set_item("fit_intercept", intercept)?;
                params.set_item("alpha", 0.003)?;
                params.set_item("penalty", if ratio == 1. { "l1" } else { "elasticnet" })?;
                params.set_item("l1_ratio", ratio)?;
                params.set_item("learning_rate", "constant")?;
                params.set_item("eta0", eta)?;
                for model in [&reg, &cls] {
                    model.call_method("set_params", (), Some(&params))?;
                }
                reg.call_method1("partial_fit", (&data, y.to_pyarray(py)))?;
                cls.call_method1("partial_fit", (&data, labels.to_pyarray(py), [0, 1]))?;
                let options = SgdOptions {
                    seed: seed as u32,
                    average,
                    fit_intercept: intercept,
                    alpha: 0.003,
                    penalty: SgdPenalty::ReferenceElasticNet(ratio),
                    learning_rate: SgdRate::Constant(eta),
                    ..Default::default()
                };
                let r = SGDRegressor {
                    options,
                    ..Default::default()
                };
                let c = SGDClassifier {
                    loss: SgdLoss::LogLoss,
                    options,
                    ..Default::default()
                };
                let fit = match regression.take() {
                    Some(mut fit) => {
                        fit.partial_fit_with_config(input, &y, None, &r).unwrap();
                        fit
                    }
                    None => r.partial_fit(input, &y, None).unwrap(),
                };
                let batch = classifier
                    .as_ref()
                    .map_or(SgdBatch::First(&[0, 1]), SgdBatch::Next);
                let fitted = c
                    .fit_with_reference_intercept(input, &labels, None, batch)
                    .unwrap();
                rows += n;
                for (native, model) in [(fit.samples_seen(), &reg), (fitted.samples_seen(), &cls)] {
                    assert_eq!(native, rows);
                    assert_eq!(model.getattr("t_")?.extract::<f64>()?, (rows + 1) as f64);
                }
                close(&fit.coef, &reg.getattr("coef_")?, 1e-10)?;
                close(&[fit.intercept], &reg.getattr("intercept_")?, 1e-10)?;
                close(&fitted.weights(), &cls.getattr("coef_")?, 1e-10)?;
                close(&fitted.intercepts(), &cls.getattr("intercept_")?, 1e-10)?;
                close(
                    &fit.predict(&q).unwrap(),
                    &reg.call_method1("predict", (q.to_pyarray(py),))?,
                    1e-10,
                )?;
                close(
                    &fitted.predict_proba(&q).unwrap(),
                    &cls.call_method1("predict_proba", (q.to_pyarray(py),))?,
                    1e-10,
                )?;
                regression =
                    Some(serde_json::from_slice(&serde_json::to_vec(&fit).unwrap()).unwrap());
                classifier =
                    Some(serde_json::from_slice(&serde_json::to_vec(&fitted).unwrap()).unwrap());
            }
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires pinned scikit-learn"]
fn one_class_freezes_offset_then_promotes_average() -> PyResult<()> {
    let mut rng = StdRng::seed_from_u64(205);
    let mut data = |n| Matrix::from_shape_fn((n, 9), |_| rng.random_range(-1.0..1.));
    let (a, b, q) = (data(1024), data(3072), data(1025));
    reference(|py| {
        let cfg = SGDOneClassSVM {
            nu: 0.125,
            options: SgdOptions {
                shuffle: false,
                average: Some(13),
                learning_rate: SgdRate::Constant(0.01),
                ..Default::default()
            },
        };
        let params = PyDict::new(py);
        params.set_item("nu", cfg.nu)?;
        params.set_item("learning_rate", "constant")?;
        params.set_item("eta0", 0.01)?;
        params.set_item("average", 13)?;
        params.set_item("shuffle", false)?;
        let model = py
            .import("sklearn.linear_model")?
            .getattr("SGDOneClassSVM")?
            .call((), Some(&params))?;
        model.call_method1("partial_fit", (a.to_pyarray(py),))?;
        let mut fit = cfg.partial_fit(&a, None).unwrap();
        let offset = fit.offset();
        let mut next = cfg;
        next.nu = 0.25;
        next.options.fit_intercept = false;
        next.options.average = None;
        model.setattr("nu", next.nu)?;
        model.setattr("fit_intercept", false)?;
        model.setattr("average", false)?;
        let sparse = Features::from(&b).to_csr().unwrap();
        model.call_method1("partial_fit", (csr(py, &sparse)?,))?;
        fit.partial_fit_with_config(&sparse, None, &next).unwrap();
        assert_eq!(fit.offset(), offset);
        assert_eq!(fit.samples_seen(), 4096);
        close(&[offset], &model.getattr("offset_")?, 1e-10)?;
        close(fit.coef(), &model.getattr("coef_")?, 1e-10)?;
        close(
            &fit.decision_function(&q).unwrap(),
            &model.call_method1("decision_function", (q.to_pyarray(py),))?,
            1e-10,
        )
    })
}
