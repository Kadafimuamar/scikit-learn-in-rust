#![cfg(feature = "reference")]

//! Fit scikit-learn afresh on each prefix: Rust smooths with the largest
//! full-history variance, whereas sklearn.partial_fit uses the latest batch.
use numpy::{PyReadonlyArray2, ToPyArray};
use pyo3::prelude::*;
use sklearn_rust::{Axis, Matrix, array, naive_bayes::GaussianNB};

#[test]
#[ignore = "requires the pinned scikit-learn benchmark environment"]
fn moving_a_constant_sensor_preserves_the_reduced_posterior() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        // A globally constant column has the same density in every class.
        // Cancel this common factor *before* the independent fit so a huge
        // finite distance cannot swallow the much smaller signal or priors.
        let classifier = py.import("sklearn.naive_bayes")?.getattr("GaussianNB")?;
        let signal = array![[-1.], [1.], [0.], [1.], [1.], [2.], [-1.25], [0.75]];
        let labels = array![0, 0, 1, 1, 1, 1, 0, 1];
        let probes = array![[-0.5], [0.25], [1.], [1.5]];
        let mut fit = GaussianNB::fit_one(&[0., -1., 2.], 0).unwrap();
        for i in 1..labels.len() {
            fit.partial_fit_one(&[0., signal[[i, 0]], 2.], labels[i])
                .unwrap();
            let end = i + 1;
            if end < 6 {
                continue;
            }
            fit = serde_json::from_slice(&serde_json::to_vec(&fit).unwrap()).unwrap();
            let reference = classifier.call0()?.call_method1(
                "fit",
                (
                    signal.slice_axis(Axis(0), (..end).into()).to_pyarray(py),
                    labels.slice_axis(Axis(0), (..end).into()).to_pyarray(py),
                ),
            )?;
            let probabilities = reference
                .call_method1("predict_proba", (probes.to_pyarray(py),))?
                .extract::<PyReadonlyArray2<'_, f64>>()?;
            let expected = probabilities.as_array();
            for offset in [0., 1., 1e4, -1e8, 1e12] {
                let x = Matrix::from_shape_fn((probes.nrows(), 3), |(i, j)| {
                    [offset, probes[[i, 0]], 2. - offset][j]
                });
                let batch = fit.predict_proba(&x).unwrap();
                for (i, row) in x.rows().into_iter().enumerate() {
                    let mut out = [0.; 2];
                    fit.predict_proba_one_into(row, &mut out).unwrap();
                    for (j, p) in out.into_iter().enumerate() {
                        let q = expected[[i, j]];
                        assert!(
                            (p - q).abs() < 1e-12 && (batch[[i, j]] - q).abs() < 1e-12,
                            "prefix {end}, offset {offset}, query {i}, class {j}: {p} / {} vs {q}",
                            batch[[i, j]]
                        );
                    }
                }
            }
        }
        // With no informative columns scikit-learn has zero smoothing.
        // Class counts alone determine the posterior in the floored model.
        let constant = GaussianNB::fit(&Matrix::zeros((4, 1)), &array![0, 1, 1, 1]).unwrap();
        for x in [0., 0.1, 1.] {
            let mut p = [0.; 2];
            constant.predict_proba_one_into(&[x], &mut p).unwrap();
            let batch = constant.predict_proba(&array![[x]]).unwrap();
            assert!((p[1] - 0.75).abs() < 1e-12 && (batch[[0, 1]] - 0.75).abs() < 1e-12);
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn benchmark environment"]
fn gaussian_probabilities_after_mixed_updates_and_restarts() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let version: String = py.import("sklearn")?.getattr("__version__")?.extract()?;
        assert_eq!(version, "1.10.0");
        let classifier = py.import("sklearn.naive_bayes")?.getattr("GaussianNB")?;

        // The second feature makes smoothing comparable to the variance of
        // the third. Transposing gives the borrowed paths strided rows.
        let x = array![
            [
                -1., -0.4, 0.8, 1.6, 0.3, -0.8, 1.2, 0.6, 1.1, -0.1, -0.9, 0.2
            ],
            [
                -700., -300., 500., 800., -900., -1400., 1200., 2400., -120., 350., -1650., 400.
            ],
            [
                -0.02, 0.01, 0.02, -0.03, 0.015, -0.01, 0.04, -0.018, 0.025, -0.02, 0.01, 0.028
            ],
        ]
        .reversed_axes();
        let y = array![73, 5, 73, 5, 73, 19, 19, 5, 73, 19, 5, 5];
        let probes = array![
            [-0.5, 0.2, 1.1, 0.4],
            [-200., 0., 900., -1200.],
            [-0.02, 0.01, 0.03, 0.05],
        ]
        .reversed_axes();
        let mut fit = GaussianNB::fit_one(x.row(0), y[0]).unwrap();
        fit.partial_fit_one(x.row(1), y[1]).unwrap();
        let mut seen = 2;
        // Every checked class has at least two distinct observations. Label
        // 19 arrives in a batch and inserts a column between 5 and 73.
        for end in [4, 5, 7, 8, 11, 12] {
            if end == seen + 1 {
                fit.partial_fit_one(x.row(seen), y[seen]).unwrap();
            } else {
                let batch = x.slice_axis(Axis(0), (seen..end).into()).to_owned();
                let labels = y.slice_axis(Axis(0), (seen..end).into()).to_owned();
                fit.partial_fit(&batch, &labels).unwrap();
            }
            seen = end;
            fit = serde_json::from_slice(&serde_json::to_vec(&fit).unwrap()).unwrap();
            assert_eq!(fit.count(), seen);

            let reference = classifier.call0()?.call_method1(
                "fit",
                (
                    x.slice_axis(Axis(0), (..seen).into()).to_pyarray(py),
                    y.slice_axis(Axis(0), (..seen).into()).to_pyarray(py),
                ),
            )?;
            let classes: Vec<usize> = reference
                .getattr("classes_")?
                .call_method0("tolist")?
                .extract()?;
            assert_eq!(fit.classes(), classes);
            let probabilities = reference
                .call_method1("predict_proba", (probes.to_pyarray(py),))?
                .extract::<PyReadonlyArray2<'_, f64>>()?;
            let expected = probabilities.as_array();
            assert_eq!(expected.dim(), (probes.nrows(), classes.len()));
            let mut out = vec![f64::NAN; classes.len()];
            for (i, row) in probes.rows().into_iter().enumerate() {
                fit.predict_proba_one_into(row, &mut out).unwrap();
                for (j, &p) in out.iter().enumerate() {
                    let q = expected[[i, j]];
                    assert!(
                        (p - q).abs() < 1e-12,
                        "prefix {seen}, probe {i}, class {}: {p:e} vs {q:e}",
                        classes[j]
                    );
                }
            }
        }
        Ok(())
    })
}
