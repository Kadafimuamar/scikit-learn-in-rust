#![cfg(feature = "reference")]
//! In the pinned reference environment: `cargo test -p sklearn-bench --features
//! reference --test online_levels_reference -- --ignored --test-threads=1`.

use numpy::ToPyArray;
use pyo3::{prelude::*, types::PyDict};
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::metrics::native::DiscreteBinaryRanking;

fn compare(
    py: Python<'_>,
    state: &DiscreteBinaryRanking,
    actual: &[i64],
    scores: &[i64],
) -> PyResult<()> {
    assert_eq!(state.count(), actual.len());
    let metrics = py.import("sklearn.metrics")?;
    let y = actual.to_pyarray(py);
    let s = scores.to_pyarray(py);
    let matrices = metrics.call_method1("confusion_matrix_at_thresholds", (&y, &s))?;
    let column = |i: usize| {
        matrices
            .get_item(i)?
            .call_method0("tolist")?
            .extract::<Vec<f64>>()
    };
    let (tn, fp, missed, tp, levels) = (column(0)?, column(1)?, column(2)?, column(3)?, column(4)?);
    let mut rows = state.confusion_matrix_at_thresholds();
    for (i, level) in levels.into_iter().enumerate() {
        let row = rows.next().unwrap();
        assert_eq!(
            [
                row.level,
                row.true_negatives,
                row.false_positives,
                row.false_negatives,
                row.true_positives
            ]
            .map(|v| v as f64),
            [level, tn[i], fp[i], missed[i], tp[i]]
        );
    }
    assert!(rows.next().is_none());
    let reference = || -> PyResult<(f64, f64)> {
        let ap = metrics.call_method1("average_precision_score", (&y, &s))?;
        let auc = metrics.call_method1("roc_auc_score", (&y, &s))?;
        Ok((ap.extract()?, auc.extract()?))
    };
    let one_class = actual.iter().all(|&label| label == actual[0]);
    let (ap, auc) = if one_class {
        // Capture the expected no-positive AP and undefined AUC warnings.
        let options = PyDict::new(py);
        options.set_item("record", true)?;
        options.set_item("action", "always")?;
        let context = py
            .import("warnings")?
            .getattr("catch_warnings")?
            .call((), Some(&options))?;
        context.call_method0("__enter__")?;
        let result = reference();
        context.call_method1("__exit__", (py.None(), py.None(), py.None()))?;
        result?
    } else {
        reference()?
    };
    let native = state.average_precision_score().unwrap();
    assert!((native - ap).abs() < 1e-12, "AP: {native} vs {ap}");
    if one_class {
        assert!(auc.is_nan());
        assert!(state.roc_auc_score().is_err());
    } else {
        let native = state.roc_auc_score().unwrap();
        assert!((native - auc).abs() < 1e-12, "AUC: {native} vs {auc}");
    }
    Ok(())
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn tied_and_skewed_prefixes_after_restarts_and_merges() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let version: String = py.import("sklearn")?.getattr("__version__")?.extract()?;
        assert_eq!(version, "1.10.0");
        let mut rng = StdRng::seed_from_u64(95);
        for (levels, first) in [(1, 1), (3, 0), (33, 0), (256, 1)] {
            let mut resumed = DiscreteBinaryRanking::new(levels).unwrap();
            let mut merged = resumed.clone();
            let (mut actual, mut scores) = (Vec::new(), Vec::new());
            for end in [7, 8, 73, 513, 4096] {
                let mut shard = DiscreteBinaryRanking::new(levels).unwrap();
                for i in actual.len()..end {
                    let label = match i {
                        0..=6 => first,
                        7 => 1 - first,
                        _ => usize::from(rng.random_bool(0.03)),
                    };
                    let level = if rng.random_bool(0.2) {
                        label * (levels - 1)
                    } else {
                        rng.random_range(0..levels)
                    };
                    actual.push(label as i64);
                    scores.push(level as i64);
                    resumed.partial_fit_one(label, level).unwrap();
                    shard.partial_fit_one(label, level).unwrap();
                }
                merged.merge(&shard).unwrap();
                resumed = serde_json::from_slice(&serde_json::to_vec(&resumed).unwrap()).unwrap();
                assert_eq!(resumed, merged);
                compare(py, &resumed, &actual, &scores)?;
            }
        }
        Ok(())
    })
}
