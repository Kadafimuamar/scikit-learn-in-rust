#![cfg(feature = "reference")]

//! Use scores that never came from either implementation's forward transform.
use numpy::ToPyArray;
use pyo3::{exceptions::PyValueError, prelude::*};
use sklearn_rust::{Matrix, array, preprocessing::StandardScaler};

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn inverse_scores_and_count_follow_the_current_batch_boundary() -> PyResult<()> {
    let m = 1e15;
    let batch = |d| {
        array![
            [m - d, 7., -3.],
            [m + d, 7., 1.],
            [m - d, 7., -1.],
            [m + d, 7., 4.]
        ]
    };
    let scores = array![[0.5, 2., -0.25], [-3., -1., 4.], [0., 0., 0.]];
    let wrong = Matrix::ones((2, 1));
    Python::initialize();
    Python::attach(|py| {
        let reference = py
            .import("sklearn.preprocessing")?
            .getattr("StandardScaler")?
            .call0()?;
        let checks = py.import("numpy.testing")?;
        let mut native = StandardScaler::fit(&batch(0.25)).unwrap();
        reference.call_method1("fit", (batch(0.25).to_pyarray(py),))?;
        for count in [4, 8] {
            if count == 8 {
                native.partial_fit(&batch(4.)).unwrap();
                reference.call_method1("partial_fit", (batch(4.).to_pyarray(py),))?;
            }
            assert_eq!(native.count(), count);
            assert_eq!(
                reference.getattr("n_samples_seen_")?.extract::<f64>()?,
                count as f64
            );
            let expected = reference.call_method1("inverse_transform", (scores.to_pyarray(py),))?;
            let restored = native.inverse_transform(&scores).unwrap();
            checks.call_method1("assert_array_equal", (restored.to_pyarray(py), expected))?;
            let mut in_place = scores.clone();
            native.inverse_transform_inplace(&mut in_place).unwrap();
            assert_eq!(in_place, restored);
            assert!(native.inverse_transform(&wrong).is_err());
            let error = reference
                .call_method1("inverse_transform", (wrong.to_pyarray(py),))
                .unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
        }
        Ok(())
    })
}
