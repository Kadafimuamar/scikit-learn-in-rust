#![cfg(feature = "reference")]
//! In the pinned reference environment: `cargo test -p sklearn-bench --features
//! reference --test online_ap_reference -- --ignored --test-threads=1`.

use numpy::{IntoPyArray, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{Labels, Vector, array, metrics::native::average_precision_score};

fn compare(reference: &Bound<'_, PyAny>, actual: &Labels, scores: &Vector) -> PyResult<()> {
    let py = reference.py();
    let y = actual.mapv(|label| label as i64).into_pyarray(py);
    let args = (y, scores.to_pyarray(py));
    let result = if actual.sum() == 0 {
        // Capture sklearn's no-positive warning only for this call.
        let options = PyDict::new(py);
        options.set_item("record", true)?;
        options.set_item("action", "always")?;
        let context = py
            .import("warnings")?
            .getattr("catch_warnings")?
            .call((), Some(&options))?;
        context.call_method0("__enter__")?;
        let result = reference.call1(args);
        context.call_method1("__exit__", (py.None(), py.None(), py.None()))?;
        result
    } else {
        reference.call1(args)
    };
    let expected = result?.extract::<f64>()?;
    let native = average_precision_score(actual, scores).unwrap();
    assert!((native - expected).abs() < 1e-12, "{native} vs {expected}");
    Ok(())
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn imbalanced_rankings_exact_ties_and_single_classes() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let version: String = py.import("sklearn")?.getattr("__version__")?.extract()?;
        assert_eq!(version, "1.10.0");
        let ap = py
            .import("sklearn.metrics")?
            .getattr("average_precision_score")?;
        let edges = array![f64::MIN, -0., 0., 1., 1_f64.next_up(), f64::MAX];
        compare(&ap, &array![0, 0, 1, 0, 1, 1], &edges)?;
        compare(&ap, &Labels::zeros(edges.len()), &edges)?;
        compare(&ap, &Labels::ones(edges.len()), &edges)?;
        for seed in [91, 421] {
            let mut rng = StdRng::seed_from_u64(seed);
            let actual = Labels::from_shape_fn(4096, |_| usize::from(rng.random_bool(0.05)));
            let scores = actual.mapv(|y| rng.random_range(-4.0..2.0) + 2. * y as f64);
            compare(&ap, &actual, &scores)?;
            compare(&ap, &actual, &(-&scores))?;
            compare(&ap, &actual, &scores.mapv(f64::floor))?;
            compare(&ap, &actual, &Vector::from_elem(actual.len(), -7.))?;
        }
        Ok(())
    })
}
