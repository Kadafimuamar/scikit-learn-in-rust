#![cfg(feature = "reference")]

//! Isolate score ranking from floating-point differences in score functions.
use anyhow::{Error, Result};
use numpy::ToPyArray;
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::{Vector, array, feature_selection::GenericUnivariateSelect};

fn compare(scores: Vector, rule: GenericUnivariateSelect) -> Result<()> {
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let module = py.import("sklearn.feature_selection")?;
        let opts = PyDict::new(py);
        let class = match rule {
            GenericUnivariateSelect::KBest(k) => {
                opts.set_item("k", k)?;
                "SelectKBest"
            }
            GenericUnivariateSelect::Percentile(q) => {
                opts.set_item("percentile", q)?;
                "SelectPercentile"
            }
            _ => unreachable!(),
        };
        let reference = module.getattr(class)?.call((), Some(&opts))?;
        reference.setattr("scores_", scores.to_pyarray(py))?;
        // Interpolating infinities can intentionally produce a NaN
        // cutoff. Silence just NumPy's invalid operation in that case.
        let support = if class == "SelectPercentile" && scores.iter().any(|v| v.is_infinite()) {
            let opts = PyDict::new(py);
            opts.set_item("invalid", "ignore")?;
            let ctx = py
                .import("numpy")?
                .getattr("errstate")?
                .call((), Some(&opts))?;
            ctx.call_method0("__enter__")?;
            let result = reference.call_method1("get_support", (true,));
            ctx.call_method1("__exit__", (py.None(), py.None(), py.None()))?;
            result?
        } else {
            reference.call_method1("get_support", (true,))?
        };
        let expected: Vec<usize> = support.call_method0("tolist")?.extract()?;
        let p = Vector::ones(scores.len());
        let fit = rule.select(scores, p).map_err(Error::msg)?;
        assert_eq!(fit.indices, expected, "{rule:?}: {:?}", fit.scores);
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn k_best_preserves_late_ties_including_signed_zeros() -> Result<()> {
    compare(array![0., -0.], GenericUnivariateSelect::KBest(1))
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn missing_scores_are_tied_with_the_smallest_finite_score() -> Result<()> {
    compare(
        array![f64::MIN, f64::NAN],
        GenericUnivariateSelect::KBest(1),
    )
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn percentile_preserves_early_signed_zero_ties() -> Result<()> {
    compare(array![-0., 0.], GenericUnivariateSelect::Percentile(50.))
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn percentile_rounds_an_interpolated_cutoff_onto_an_endpoint() -> Result<()> {
    compare(
        array![1., 1_f64.next_up()],
        GenericUnivariateSelect::Percentile(25.),
    )?;
    compare(
        array![1., 1., 1., 1., 1_f64.next_up()],
        GenericUnivariateSelect::Percentile(15.),
    )
}

fn families() -> Vec<Vector> {
    vec![
        array![2.],
        array![f64::NAN, f64::NAN, f64::NAN],
        array![0., -0., 0., -0., 0., -0.],
        array![f64::NEG_INFINITY, f64::MIN, f64::NAN, 1., f64::INFINITY],
        array![2., 1., f64::INFINITY, f64::INFINITY],
        array![1., 1_f64.next_up(), 1_f64.next_down(), 1., 2.],
        Vector::from_shape_fn(257, |i| ((i * 71) % 29) as f64),
        Vector::from_shape_fn(1025, |i| match i % 31 {
            7 => -0.,
            11 => f64::NAN,
            13 => f64::MIN,
            _ => ((i * 673) % 73) as f64 - 36.,
        }),
    ]
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn stable_top_k_on_repeated_and_nonfinite_scores() -> Result<()> {
    for scores in families() {
        for k in [
            0,
            1,
            10.min(scores.len()),
            scores.len() / 2,
            scores.len() - 1,
            scores.len(),
        ] {
            compare(scores.clone(), GenericUnivariateSelect::KBest(k))?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn top_k_ties_cross_blocks_and_a_short_tail() -> Result<()> {
    // The last value replaces one earlier member of a large tied group.
    // The same data exercise the short list and the blocked score path.
    let scores = Vector::from_shape_fn(163_841, |i| match i {
        163_840 => f64::INFINITY,
        _ if i % 113 == 0 => f64::NAN,
        _ => ((i * 73) % 59) as f64,
    });
    for k in [10, 2560, 2561, 16_384, 80_000] {
        compare(scores.clone(), GenericUnivariateSelect::KBest(k))?;
    }
    Ok(())
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn interpolated_percentiles_on_repeated_and_nonfinite_scores() -> Result<()> {
    for scores in families() {
        for q in [
            0., 1e-5, 1., 12.5, 25., 33.3, 50., 60., 75., 90., 99.9, 100.,
        ] {
            compare(scores.clone(), GenericUnivariateSelect::Percentile(q))?;
        }
    }
    Ok(())
}
