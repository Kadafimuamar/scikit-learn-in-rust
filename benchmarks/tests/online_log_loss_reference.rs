#![cfg(feature = "reference")]
//! In the pinned environment: `cargo test -p sklearn-bench --features reference
//! --test online_log_loss_reference -- --ignored --test-threads=1`.

use numpy::{IntoPyArray, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Labels, Vector,
    metrics::native::{BinaryLogLoss, binary_log_loss},
};

fn compare(
    py: Python<'_>,
    actual: &Labels,
    probability: &Vector,
    states: &[BinaryLogLoss],
) -> PyResult<()> {
    // Give scikit-learn the raw positive-class forecasts for the entire
    // prefix, including exact zeros and ones, without clipping in Rust.
    let y = actual.mapv(|label| label as i64).into_pyarray(py);
    let p = probability.to_pyarray(py);
    let kwargs = PyDict::new(py);
    kwargs.set_item("labels", vec![0_i64, 1])?;
    let expected = py
        .import("sklearn.metrics")?
        .call_method("log_loss", (y, p), Some(&kwargs))?
        .extract::<f64>()?;
    let check = |score: f64| {
        assert!(
            (score - expected).abs() <= 1e-12 * expected,
            "{} rows: {score} vs {expected}",
            actual.len()
        );
    };
    check(binary_log_loss(actual, probability).unwrap());
    for state in states {
        assert_eq!(state.count(), actual.len());
        check(state.log_loss().unwrap());
    }
    Ok(())
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn single_class_prefixes_confident_errors_and_imbalanced_shards() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let version: String = py.import("sklearn")?.getattr("__version__")?.extract()?;
        assert_eq!(version, "1.10.0");
        for (seed, class, near) in [(92, 0, f64::from_bits(1)), (421, 1, 1_f64.next_down())] {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut labels = vec![class, class, class, class, 0, 1, 0, 1];
            let p = class as f64;
            let tiny = 2. * f64::EPSILON;
            let mut forecasts = vec![p, near, 1. - p, 0.5, 1., 0., tiny, 1. - tiny];
            for _ in 0..4096 {
                let p = rng.random_range(0.0..0.05);
                labels.push(usize::from(rng.random_bool(p)));
                forecasts.push(p);
            }

            let mut scalar = BinaryLogLoss::new();
            let mut batched = BinaryLogLoss::new();
            let mut merged = BinaryLogLoss::new();
            let mut start = 0;
            for end in [2, 4, 8, 39, 295, 296, labels.len()] {
                let y = Labels::from_vec(labels[start..end].to_vec());
                let p = Vector::from_vec(forecasts[start..end].to_vec());
                for (&actual, &probability) in y.iter().zip(&p) {
                    scalar.partial_fit_one(actual, probability).unwrap();
                }
                batched.partial_fit(&y, &p).unwrap();
                let mut shard = BinaryLogLoss::new();
                shard.partial_fit(&y, &p).unwrap();
                merged.merge(&shard).unwrap();
                merged = serde_json::from_slice(&serde_json::to_vec(&merged).unwrap()).unwrap();
                compare(
                    py,
                    &Labels::from_vec(labels[..end].to_vec()),
                    &Vector::from_vec(forecasts[..end].to_vec()),
                    &[scalar, batched, merged],
                )?;
                start = end;
            }
        }
        Ok(())
    })
}
