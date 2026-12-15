#![cfg(feature = "reference")]

//! Compare each forecast-time transform and the moments after learning that row.
use numpy::{PyReadonlyArray1, ToPyArray};
use pyo3::prelude::*;
use sklearn_rust::{Axis, Vector, array, preprocessing::StandardScaler};

fn check(step: usize, name: &str, actual: &Vector, expected: Bound<'_, PyAny>) -> PyResult<()> {
    let expected = expected.extract::<PyReadonlyArray1<'_, f64>>()?;
    let values = expected.as_slice()?;
    assert_eq!(actual.len(), values.len());
    for (j, (&a, &b)) in actual.iter().zip(values).enumerate() {
        assert!(
            (a - b).abs() <= 1e-12 * (1. + b.abs()),
            "step {step}, {name}[{j}]: Rust {a} vs scikit-learn {b}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn transform_before_each_update_through_a_level_shift() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let version: String = py.import("sklearn")?.getattr("__version__")?.extract()?;
        assert_eq!(version, "1.10.0");
        let reference = py
            .import("sklearn.preprocessing")?
            .getattr("StandardScaler")?
            .call0()?;
        let history = array![[9., 31., 0.25], [11., 29., 0.75]];
        reference.call_method1("partial_fit", (history.to_pyarray(py),))?;
        let mut native = StandardScaler::fit_one(history.row(0)).unwrap();
        native.partial_fit_one(history.row(1)).unwrap();

        let stream = array![
            [10.5, 28., 0.4],
            [9.5, 32., 0.6],
            [12., 30., 0.3],
            [110., -8., 5.],
            [102., -12., 8.],
            [95., -11., 3.5],
            [105., -9., 7.25],
            [97., -10., 4.75],
            [11., 26., 0.8]
        ];
        let mut out = Vector::zeros(stream.ncols());
        for (step, row) in stream.rows().into_iter().enumerate() {
            let input = row.insert_axis(Axis(0)).to_pyarray(py);
            let z = reference.call_method1("transform", (&input,))?;
            native.transform_one_into(row, out.view_mut()).unwrap();
            check(step, "transform", &out, z.get_item(0)?)?;

            reference.call_method1("partial_fit", (&input,))?;
            native.partial_fit_one(row).unwrap();
            assert_eq!(native.count(), history.nrows() + step + 1);
            assert_eq!(
                reference.getattr("n_samples_seen_")?.extract::<f64>()?,
                native.count() as f64
            );
            check(step, "mean", native.mean(), reference.getattr("mean_")?)?;
            check(
                step,
                "variance",
                &native.variance(),
                reference.getattr("var_")?,
            )?;
            check(step, "scale", &native.scale(), reference.getattr("scale_")?)?;
        }
        Ok(())
    })
}
