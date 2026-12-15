#![cfg(feature = "reference")]

//! Restart only the Rust learner. The scikit-learn model sees each observation once.
use numpy::{IntoPyArray, PyReadonlyArrayDyn};
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::{
    Axis, array,
    linear_model::{
        SGDClassifier, SgdClassWeight, SgdClassifierFit, SgdLoss, SgdOptions, SgdPenalty, SgdRate,
    },
};

#[test]
#[ignore = "requires the pinned scikit-learn benchmark environment"]
fn ordered_predictions_after_each_classifier_restart() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let version: String = py.import("sklearn")?.getattr("__version__")?.extract()?;
        assert_eq!(version, "1.10.0");
        let classifier = py
            .import("sklearn.linear_model")?
            .getattr("SGDClassifier")?;
        let rows = array![
            [0.8, 0.2],
            [0.7, -0.1],
            [0., 0.9],
            [-1., -0.8],
            [-0.2, 0.7],
            [1., 0.1],
            [-0.7, -1.],
            [0.3, 0.4],
        ];
        for classes in [vec![73, 5], vec![73, 5, 19]] {
            let mut sorted = classes.clone();
            sorted.sort_unstable();
            let factors = [0.5, 1.25, 1.75][..classes.len()].to_vec();
            let weights = PyDict::new(py);
            for (&class, &factor) in sorted.iter().zip(&factors) {
                weights.set_item(class, factor)?;
            }
            let cfg = SGDClassifier {
                loss: SgdLoss::LogLoss,
                class_weight: SgdClassWeight::Values(factors),
                options: SgdOptions {
                    penalty: SgdPenalty::None,
                    learning_rate: SgdRate::InvScaling {
                        eta0: 0.1,
                        power: 0.5,
                    },
                    shuffle: false,
                    ..Default::default()
                },
            };
            let options = PyDict::new(py);
            options.set_item("loss", "log_loss")?;
            options.set_item("penalty", py.None())?;
            options.set_item("class_weight", weights)?;
            options.set_item("learning_rate", "invscaling")?;
            options.set_item("eta0", 0.1)?;
            options.set_item("power_t", 0.5)?;
            options.set_item("average", false)?;
            options.set_item("shuffle", false)?;
            options.set_item("random_state", 0)?;
            let model = classifier.call((), Some(&options))?;
            let mut native: Option<SgdClassifierFit> = None;
            for (i, j) in [0, 0, 1, 2, 1, 0, 2, 1].into_iter().enumerate() {
                let label = classes[j % classes.len()];
                model.call_method1(
                    "partial_fit",
                    (
                        rows.select(Axis(0), &[i]).into_pyarray(py),
                        array![label].into_pyarray(py),
                        &classes,
                    ),
                )?;
                let fit = if let Some(mut fit) = native.take() {
                    fit.partial_fit_one(rows.row(i), label).unwrap();
                    fit
                } else {
                    cfg.partial_fit_one(rows.row(i), label, &classes).unwrap()
                };
                let bytes = serde_json::to_vec(&fit).unwrap();
                let loaded: SgdClassifierFit = serde_json::from_slice(&bytes).unwrap();
                let expected_classes: Vec<usize> = model
                    .getattr("classes_")?
                    .call_method0("tolist")?
                    .extract()?;
                assert_eq!(loaded.classes(), expected_classes);
                assert_eq!(loaded.samples_seen(), i + 1);
                assert_eq!(model.getattr("t_")?.extract::<f64>()?, (i + 2) as f64);
                let next = (i + 1) % rows.nrows();
                let query = rows.select(Axis(0), &[next]).into_pyarray(py);
                let row = rows.row(next);
                let prediction: usize = model
                    .call_method1("predict", (&query,))?
                    .call_method0("item")?
                    .extract()?;
                assert_eq!(loaded.predict_one(row).unwrap(), prediction);
                for (method, actual) in [
                    (
                        "decision_function",
                        loaded.decision_function_one(row).unwrap(),
                    ),
                    ("predict_proba", loaded.predict_proba_one(row).unwrap()),
                ] {
                    let values = model
                        .call_method1(method, (&query,))?
                        .extract::<PyReadonlyArrayDyn<f64>>()?;
                    let expected = values.as_array();
                    assert_eq!(actual.len(), expected.len());
                    for (&a, &b) in actual.iter().zip(&expected) {
                        assert!(
                            (a - b).abs() < 1e-12,
                            "{method} at step {i}: {a:e} vs {b:e}"
                        );
                    }
                }
                native = Some(loaded);
            }
        }
        Ok(())
    })
}
