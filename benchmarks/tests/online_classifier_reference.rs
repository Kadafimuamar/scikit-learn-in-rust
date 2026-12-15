#![cfg(feature = "reference")]

//! Compare each pre-update prediction with scikit-learn on the same history.
use numpy::{IntoPyArray, PyReadonlyArrayDyn, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::{
    Axis, Labels, Matrix, Vector, array,
    linear_model::{SGDClassifier, SgdClassifierFit, SgdLoss, SgdOptions, SgdPenalty, SgdRate},
};

fn check_next(model: &Bound<'_, PyAny>, fit: &SgdClassifierFit, next: &Matrix) -> PyResult<()> {
    let query = next.to_pyarray(model.py());
    let row = next.row(0);
    let classes: Vec<usize> = model
        .getattr("classes_")?
        .call_method0("tolist")?
        .extract()?;
    let label: usize = model
        .call_method1("predict", (&query,))?
        .call_method0("item")?
        .extract()?;
    assert_eq!(fit.classes(), classes);
    assert_eq!(fit.predict_one(row).unwrap(), label);
    let mut probabilities = Vector::from_elem(classes.len(), f64::NAN);
    fit.predict_proba_one_into(row, probabilities.as_slice_mut().unwrap())
        .unwrap();
    assert_eq!(probabilities, fit.predict_proba_one(row).unwrap());
    for (method, actual) in [
        ("decision_function", fit.decision_function_one(row).unwrap()),
        ("predict_proba", probabilities),
    ] {
        // The binary decision function is 1-D; all other outputs are 2-D.
        let values = model
            .call_method1(method, (&query,))?
            .extract::<PyReadonlyArrayDyn<'_, f64>>()?;
        let expected = values.as_array();
        assert_eq!(actual.len(), expected.len());
        for (&a, &b) in actual.iter().zip(&expected) {
            assert!(
                (a - b).abs() <= 1e-12,
                "{method} after {} samples: {a:e} vs {b:e}",
                fit.samples_seen()
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the pinned scikit-learn benchmark environment"]
fn averaged_binary_and_multiclass_predictions_before_each_update() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let version: String = py.import("sklearn")?.getattr("__version__")?.extract()?;
        assert_eq!(version, "1.10.0");
        let classifier = py
            .import("sklearn.linear_model")?
            .getattr("SGDClassifier")?;
        let x = array![
            [0.8, -0.3, 0.7],
            [1., 0.2, 0.4],
            [-0.6, 0.5, 0.9],
            [0., -1., -0.9],
            [1.3, -0.8, 1.2],
            [-0.7, 0.3, 0.5],
            [0.5, -1., -1.],
            [-0.8, 0.6, 0.4],
            [1.2, 0.1, -0.3],
        ];
        let ids: Vec<_> = (0..x.nrows()).collect();
        for (loss, name) in [
            (SgdLoss::LogLoss, "log_loss"),
            (SgdLoss::ModifiedHuber, "modified_huber"),
        ] {
            let cfg = SGDClassifier {
                loss,
                options: SgdOptions {
                    learning_rate: SgdRate::Constant(0.08),
                    penalty: SgdPenalty::None,
                    shuffle: false,
                    average: Some(2),
                    ..Default::default()
                },
                ..Default::default()
            };
            let kwargs = PyDict::new(py);
            kwargs.set_item("loss", name)?;
            kwargs.set_item("learning_rate", "constant")?;
            kwargs.set_item("eta0", 0.08)?;
            kwargs.set_item("penalty", py.None())?;
            kwargs.set_item("shuffle", false)?;
            kwargs.set_item("average", 2)?;
            kwargs.set_item("random_state", 0)?;
            for classes in [vec![73, 5], vec![73, 5, 19]] {
                let y = Labels::from_iter(
                    [0, 0, 1, 2, 0, 1, 2, 1, 0].map(|j| classes[j % classes.len()]),
                );
                let prefix = |n| (x.select(Axis(0), &ids[..n]), y.select(Axis(0), &ids[..n]));
                let (warm, labels) = prefix(2);
                let mut fit = cfg.partial_fit(&warm, &labels, &classes, None).unwrap();
                for i in 2..x.nrows() {
                    // With shuffle disabled a fresh ordered prefix gives the same
                    // iterates and avoids 1.10's repeated-fit averaged bias issue.
                    let (train, labels) = prefix(i);
                    let model = classifier.call((), Some(&kwargs))?;
                    model.call_method1(
                        "partial_fit",
                        (train.into_pyarray(py), labels.into_pyarray(py), &classes),
                    )?;
                    let next = x.select(Axis(0), &[i]);
                    assert_eq!(fit.samples_seen(), i);
                    check_next(&model, &fit, &next)?;
                    fit.partial_fit(&next, &array![y[i]], None).unwrap();
                }
            }
        }
        Ok(())
    })
}
