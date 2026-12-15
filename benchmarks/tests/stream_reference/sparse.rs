//! Rust SGDRegressor sees one CSR row at a time after warm-up. Inspect every
//! weight at each 64-label boundary against scikit-learn's CSR batch path.
use super::{Reference, close};
use numpy::{IntoPyArray, PyReadonlyArray1};
use pyo3::{prelude::*, types::PyDict};
use sklearn_bench::online::{
    RATE, regressor,
    sparse::{BATCH, WIDTHS, events},
};

pub(super) fn check(py: Python<'_>) -> PyResult<()> {
    let csr = py.import("scipy.sparse")?.getattr("csr_matrix")?;
    for width in WIDTHS {
        let upstream = Reference::new(py, RATE)?.model;
        let batches = events(width, BATCH).unwrap();
        let singles = events(width, 1).unwrap();
        let mut native = regressor(RATE)
            .partial_fit(&batches[0].0, &batches[0].1, None)
            .unwrap();
        let kwargs = PyDict::new(py);
        kwargs.set_item("shape", (BATCH, width))?;
        for (i, (x, y)) in batches.into_iter().enumerate() {
            if i > 0 {
                for (row, label) in &singles[i * BATCH..(i + 1) * BATCH] {
                    native.partial_fit(row, label, None).unwrap();
                }
            }
            let (offsets, indices, values) = x.into_parts();
            let input = csr.call(((values, indices, offsets),), Some(&kwargs))?;
            upstream.call_method1("partial_fit", (input, y.into_pyarray(py)))?;
            assert_eq!(native.samples_seen(), (i + 1) * BATCH);
            assert_eq!(
                upstream.getattr("t_")?.extract::<f64>()?,
                (native.samples_seen() + 1) as f64
            );
            close(
                native.intercept,
                upstream.getattr("intercept_")?.get_item(0)?.extract()?,
            );
            let weights = upstream
                .getattr("coef_")?
                .extract::<PyReadonlyArray1<'_, f64>>()?;
            let values = weights.as_slice()?;
            assert_eq!(values.len(), native.coef.len());
            for (&a, &b) in native.coef.iter().zip(values) {
                close(a, b);
            }
        }
    }
    Ok(())
}
