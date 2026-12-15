#![cfg(feature = "reference")]
//! Compare ordinary reductions against scikit-learn and exceptional ones
//! against high-precision decimal arithmetic applied to the exact same f64s.
use numpy::ToPyArray;
use pyo3::prelude::*;
use sklearn_rust::{
    Vector,
    metrics::native::{mean_absolute_error, mean_squared_error, root_mean_squared_error},
};

fn scores(y: &Vector, p: &Vector) -> [sklearn_rust::Result<f64>; 3] {
    [
        mean_absolute_error(y, p),
        mean_squared_error(y, p),
        root_mean_squared_error(y, p),
    ]
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn ordinary_prefixes_match_sklearn() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let version: String = py.import("sklearn")?.getattr("__version__")?.extract()?;
        assert_eq!(version, "1.10.0");
        let metrics = py.import("sklearn.metrics")?;
        let levels: Vec<f64> =
            csv::Reader::from_reader(include_bytes!("../../cli/examples/traffic.csv").as_slice())
                .deserialize::<(u64, f64)>()
                .map(|record| record.unwrap().1)
                .collect();
        assert_eq!(levels.len(), 36);
        for n in [1, 2, 5, 11, 17, 23, 35] {
            for scale in [1., -0.001, 1e75, 1e-75] {
                let y = Vector::from_iter(levels[1..=n].iter().map(|&x| x * scale));
                let p = Vector::from_iter(levels[..n].iter().map(|&x| x * scale));
                let args = (y.to_pyarray(py), p.to_pyarray(py));
                let names = [
                    "mean_absolute_error",
                    "mean_squared_error",
                    "root_mean_squared_error",
                ];
                for (name, native) in names.into_iter().zip(scores(&y, &p)) {
                    let expected: f64 =
                        metrics.call_method1(name, (&args.0, &args.1))?.extract()?;
                    assert!(
                        (native.unwrap() - expected).abs() <= 5e-15 * expected,
                        "{name} at {n}, {scale:e}"
                    );
                }
            }
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned reference environment"]
fn roots_and_means_are_rounded_after_the_reduction() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let decimal = py.import("decimal")?;
        let convert = decimal.getattr("Decimal")?.getattr("from_float")?;
        // More than enough for a full binary64 difference squared, including
        // an opposite-sign pair at opposite ends of the exponent range.
        let ctx = decimal.getattr("Context")?.call1((2500,))?;
        let limit = convert.call1((f64::MAX,))?;
        let check = |left: &[f64], right: &[f64]| -> PyResult<()> {
            let mut absolute = convert.call1((0.,))?;
            let mut squares = convert.call1((0.,))?;
            for (&a, &b) in left.iter().zip(right) {
                let d =
                    ctx.call_method1("subtract", (convert.call1((a,))?, convert.call1((b,))?))?;
                absolute = ctx.call_method1("add", (absolute, ctx.call_method1("abs", (&d,))?))?;
                squares =
                    ctx.call_method1("add", (squares, ctx.call_method1("multiply", (&d, &d))?))?;
            }
            let n = left.len();
            let mae = ctx.call_method1("divide", (absolute, n))?;
            let mse = ctx.call_method1("divide", (squares, n))?;
            let rmse = ctx.call_method1("sqrt", (&mse,))?;
            let actual = scores(&Vector::from(left.to_vec()), &Vector::from(right.to_vec()));
            for (i, (v, answer)) in [mae, mse, rmse].into_iter().zip(actual).enumerate() {
                // A real score just outside the range can round back to MAX.
                // Compare before the final conversion to binary64.
                let overflow = v.gt(&limit)?;
                let expected: f64 = v.call_method0("__float__")?.extract()?;
                let agrees = match answer {
                    Err(error) => overflow && error.contains("overflow"),
                    Ok(x) if expected == 0. => x == 0.,
                    Ok(x) => {
                        !overflow
                            && x.is_finite()
                            && x > 0.
                            && expected.is_finite()
                            && x.to_bits().abs_diff(expected.to_bits()) <= 5
                    }
                };
                assert!(
                    agrees,
                    "metric {i} on {left:?} vs {right:?}: {answer:?}, expected {expected:e}"
                );
            }
            Ok(())
        };
        for x in [
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            2_f64.powi(-1000),
            1e-170,
            2_f64.powi(-537).next_down(),
            2_f64.powi(-537),
            2_f64.powi(-537).next_up(),
            2_f64.powi(-520),
            2_f64.powi(-510),
            1e154,
            2_f64.powi(512).next_down(),
            2_f64.powi(512),
            2_f64.powi(512).next_up(),
            2_f64.powi(1000),
            f64::MAX.next_down(),
            f64::MAX,
        ] {
            check(&[x, -x], &[0., 0.])?;
            check(&[x, 0., 0., 0.], &[-x, 0., 0., 0.])?;
            check(&[x, x, 0.], &[0., -x, 0.])?;
            check(&[x, f64::MAX, -x], &[x.next_down(), f64::MAX, -x])?;
            check(&[x], &[-x])?;
        }
        let edge = 2_f64.powi(512);
        check(&[edge, edge.next_down()], &[0., 0.])?;
        check(&[edge, edge.next_down().next_down()], &[0., 0.])?;
        for offset in [
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            1.,
            2_f64.powi(969),
            2_f64.powi(970),
            2_f64.powi(971),
        ] {
            check(&[f64::MAX], &[offset])?;
            check(&[f64::MAX], &[-offset])?;
            check(&[f64::MAX; 2], &[offset, -offset])?;
        }
        // The largest difference itself is unrepresentable. Other rows
        // contain only roundoff-sized errors or cancel exactly.
        for n in [5, 17, 129] {
            let mut y = vec![f64::MAX; n];
            let mut p = y.clone();
            y[1] = f64::MAX.next_down();
            p[n - 1] = -f64::MAX;
            check(&y, &p)?;
        }
        Ok(())
    })
}
