//! Independently construct the group endpoints. Ask scikit-learn's
//! SGDRegressor for predictions before releasing each group of labels.
use super::{Matrix, Reference, Signal, Vector, close};
use numpy::{IntoPyArray, PyReadonlyArray1};
use pyo3::prelude::*;
use sklearn_bench::online::delivery::simulate;

pub(super) fn check(py: Python<'_>) -> PyResult<()> {
    for seed in [42, 73] {
        for (batch, first) in [(1, 1), (8, 8), (64, 64), (64, 32), (256, 256)] {
            let mut stream = Signal::with_seed(seed);
            let native = simulate(seed, batch, first).unwrap();
            let model = Reference::new(py, 0.05)?.model;
            let mut start = 0;
            let ends = std::iter::once(512)
                .chain((512 + first..2048).step_by(batch))
                .chain([2048]);
            for end in ends {
                let mut x = Matrix::zeros((end - start, 2));
                let mut y = Vector::zeros(end - start);
                for i in 0..end - start {
                    let ([a, b], target) = stream.draw();
                    x[[i, 0]] = a;
                    x[[i, 1]] = b;
                    y[i] = target;
                }
                let input = x.into_pyarray(py);
                if start >= 512 {
                    let predictions = model
                        .call_method1("predict", (&input,))?
                        .extract::<PyReadonlyArray1<'_, f64>>()?;
                    assert_eq!(predictions.as_slice()?.len(), end - start);
                    for (i, &pred) in predictions.as_slice()?.iter().enumerate() {
                        let (online, target) = native.forecasts[start - 512 + i];
                        close(online, pred);
                        close(target, y[i]);
                    }
                }
                model.call_method1("partial_fit", (&input, y.into_pyarray(py)))?;
                assert_eq!(model.getattr("t_")?.extract::<f64>()?, (end + 1) as f64);
                start = end;
            }
        }
    }
    Ok(())
}
