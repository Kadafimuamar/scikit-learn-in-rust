#![cfg(feature = "reference")]

//! Check every update against an independently maintained scikit-learn model.
use numpy::{PyReadonlyArray1, PyReadonlyArray2, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::{
    Axis, Labels, array,
    linear_model::{
        SGDClassifier, SgdClassifierFit, SgdLoss, SgdOptions, SgdPenalty, SgdRate, SolverStop,
    },
};

fn check(fit: &SgdClassifierFit, model: &Bound<'_, PyAny>, seen: usize) -> PyResult<()> {
    let classes: Vec<usize> = model
        .getattr("classes_")?
        .call_method0("tolist")?
        .extract()?;
    assert_eq!(fit.classes(), classes);
    assert_eq!(fit.samples_seen(), seen);
    assert_eq!(model.getattr("t_")?.extract::<f64>()?, (seen + 1) as f64);
    assert_eq!(fit.n_iter(), model.getattr("n_iter_")?.extract::<usize>()?);
    assert_eq!(fit.stop_reason(), SolverStop::PartialFit);

    let coef = model.getattr("coef_")?.extract::<PyReadonlyArray2<f64>>()?;
    let bias = model
        .getattr("intercept_")?
        .extract::<PyReadonlyArray1<f64>>()?;
    let (coef, bias) = (coef.as_array(), bias.as_array());
    let (weights, intercepts) = (fit.weights(), fit.intercepts());
    assert_eq!(weights.dim(), coef.dim());
    assert_eq!(intercepts.len(), bias.len());
    for (&a, &b) in weights
        .iter()
        .chain(&intercepts)
        .zip(coef.iter().chain(&bias))
    {
        assert!(
            (a - b).abs() < 1e-12,
            "after {seen} samples: {a:e} vs {b:e}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the pinned scikit-learn benchmark environment"]
fn borrowed_updates_around_a_weighted_batch() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let version: String = py.import("sklearn")?.getattr("__version__")?.extract()?;
        assert_eq!(version, "1.10.0");
        let classifier = py
            .import("sklearn.linear_model")?
            .getattr("SGDClassifier")?;
        // Native singletons borrow strided columns of the original storage.
        let x = array![
            [0.4, 0.2, -0.7, -0.2, 1.1, 0.3, 0.9, -1., 0.],
            [-0.2, 1., -0.1, 0.5, -0.8, 0.6, -0.5, 0.7, 0.1],
            [0.3, 0., 0.8, -0.5, 0.2, -0.6, 1.2, 0., -1.],
        ]
        .reversed_axes();
        let order = [0, 0, 1, 2, 0, 1, 2, 1, 0];
        let batches: [&[usize]; 7] = [&[0], &[1], &[2], &[3, 4, 5], &[6], &[7], &[8]];
        let weights = array![0.25, 1.75, 1.];
        for (loss, name, fit_intercept) in [
            (SgdLoss::LogLoss, "log_loss", true),
            (SgdLoss::LogLoss, "log_loss", false),
            (SgdLoss::ModifiedHuber, "modified_huber", true),
        ] {
            let cfg = SGDClassifier {
                loss,
                options: SgdOptions {
                    learning_rate: SgdRate::Constant(0.08),
                    penalty: SgdPenalty::None,
                    shuffle: false,
                    fit_intercept,
                    ..Default::default()
                },
                ..Default::default()
            };
            let options = PyDict::new(py);
            options.set_item("loss", name)?;
            options.set_item("learning_rate", "constant")?;
            options.set_item("eta0", 0.08)?;
            options.set_item("penalty", py.None())?;
            options.set_item("shuffle", false)?;
            options.set_item("fit_intercept", fit_intercept)?;
            options.set_item("random_state", 0)?;
            for classes in [vec![73, 5], vec![73, 5, 19]] {
                let model = classifier.call((), Some(&options))?;
                let mut native: Option<SgdClassifierFit> = None;
                let mut seen = 0;
                for ids in batches {
                    let batch = x.select(Axis(0), ids);
                    let labels =
                        Labels::from_iter(ids.iter().map(|&i| classes[order[i] % classes.len()]));
                    let kwargs = PyDict::new(py);
                    if native.is_none() {
                        kwargs.set_item("classes", &classes)?;
                    }
                    if ids.len() > 1 {
                        kwargs.set_item("sample_weight", weights.to_pyarray(py))?;
                    }
                    model.call_method(
                        "partial_fit",
                        (batch.to_pyarray(py), labels.to_pyarray(py)),
                        Some(&kwargs),
                    )?;
                    let row = x.row(ids[0]);
                    if let Some(fit) = &mut native {
                        if ids.len() == 1 {
                            fit.partial_fit_one(row, labels[0]).unwrap();
                        } else {
                            fit.partial_fit(&batch, &labels, Some(&weights)).unwrap();
                        }
                    } else {
                        native = Some(cfg.partial_fit_one(row, labels[0], &classes).unwrap());
                    }
                    seen += ids.len();
                    check(native.as_ref().unwrap(), &model, seen)?;
                }
            }
        }
        Ok(())
    })
}
