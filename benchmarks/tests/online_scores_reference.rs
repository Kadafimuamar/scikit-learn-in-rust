#![cfg(feature = "reference")]
//! Compare every cumulative batch boundary with scikit-learn on the raw rows.
//! In the pinned reference environment, run `cargo test -p sklearn-bench
//! --features reference --test online_scores_reference -- --ignored --test-threads=1`.

use numpy::ToPyArray;
use pyo3::{prelude::*, types::PyDict};
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{Labels, metrics::native::ClassificationStats};

// The last label stays absent. Ask for it explicitly only for per-class scores.
const LABELS: [usize; 5] = [3, 71, 1_000_003, 600_000_007, 11];

fn close(name: &str, native: f64, reference: Bound<'_, PyAny>) -> PyResult<()> {
    let expected = reference.extract::<f64>()?;
    assert!(
        (native - expected).abs() < 1e-12,
        "{name}: {native} vs {expected}"
    );
    Ok(())
}

fn compare(
    py: Python<'_>,
    stats: &ClassificationStats,
    actual: &[i64],
    predicted: &[i64],
) -> PyResult<()> {
    let metrics = py.import("sklearn.metrics")?;
    let y = actual.to_pyarray(py);
    let p = predicted.to_pyarray(py);
    let args = (&y, &p);
    assert_eq!(stats.count(), actual.len());
    close(
        "accuracy",
        stats.accuracy().unwrap(),
        metrics.call_method1("accuracy_score", args)?,
    )?;

    let kwargs = PyDict::new(py);
    kwargs.set_item("zero_division", 0)?;
    for (average, score) in [
        ("macro", stats.macro_f1()),
        ("weighted", stats.weighted_f1()),
    ] {
        kwargs.set_item("average", average)?;
        close(
            average,
            score.unwrap(),
            metrics.call_method("f1_score", args, Some(&kwargs))?,
        )?;
    }

    // Macro recall over true labels avoids scikit-learn's balanced-accuracy
    // warning when a label appears in predictions before its first observation.
    kwargs.set_item("average", "macro")?;
    kwargs.set_item("labels", py.import("numpy")?.call_method1("unique", (&y,))?)?;
    close(
        "balanced accuracy",
        stats.balanced_accuracy().unwrap(),
        metrics.call_method("recall_score", args, Some(&kwargs))?,
    )?;

    kwargs.set_item("average", py.None())?;
    kwargs.set_item("labels", LABELS.to_vec())?;
    let scores = metrics.call_method("precision_recall_fscore_support", args, Some(&kwargs))?;
    let support: Vec<usize> = scores.get_item(3)?.call_method0("tolist")?.extract()?;
    for (i, label) in LABELS.into_iter().enumerate() {
        assert_eq!(stats.support(label), support[i]);
        for (column, name, score) in [
            (0, "precision", stats.precision(label)),
            (1, "recall", stats.recall(label)),
            (2, "F1", stats.f1(label)),
        ] {
            close(name, score.unwrap(), scores.get_item(column)?.get_item(i)?)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn imbalanced_stream_with_changing_sparse_labels() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let version: String = py.import("sklearn")?.getattr("__version__")?.extract()?;
        assert_eq!(version, "1.10.0");
        let [a, b, c, d, _] = LABELS;
        for seed in [79, 421] {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut stream = ClassificationStats::default();
            let mut batched = ClassificationStats::default();
            let (mut truth, mut guesses) = (Vec::new(), Vec::new());
            // Initially b is never predicted and c is never true. Later c
            // and d gain support, and the majority switches from a to d.
            for (rows, majority, rare, surprise, rare_recall) in [
                (137, a, b, c, 0.),
                (43, a, c, d, 0.45),
                (517, d, b, a, 0.75),
            ] {
                let actual = Labels::from_shape_fn(rows, |i| {
                    if i == 0 || rng.random_bool(0.06) {
                        rare
                    } else {
                        majority
                    }
                });
                let predicted = Labels::from_shape_fn(rows, |i| {
                    if i == 0 {
                        surprise
                    } else if actual[i] == rare && rng.random_bool(rare_recall) {
                        rare
                    } else {
                        majority
                    }
                });
                for (&y, &p) in actual.iter().zip(&predicted) {
                    stream.partial_fit_one(y, p).unwrap();
                    truth.push(y as i64);
                    guesses.push(p as i64);
                }
                batched.partial_fit(&actual, &predicted).unwrap();
                stream = serde_json::from_slice(&serde_json::to_vec(&stream).unwrap()).unwrap();
                assert_eq!(stream, batched);
                compare(py, &stream, &truth, &guesses)?;
            }
        }
        Ok(())
    })
}
