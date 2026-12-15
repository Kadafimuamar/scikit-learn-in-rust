#![cfg(feature = "reference")]
//! Class order is immaterial. The first batch may omit a class entirely.
use numpy::{PyReadonlyArray2, ToPyArray};
use pyo3::prelude::*;
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Labels, Matrix,
    naive_bayes::{BernoulliNB, CategoricalNB, ComplementNB, MultinomialNB},
};

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn shuffled_declarations_keep_counts_and_probability_columns() -> PyResult<()> {
    let batch = |seed, rows, ids: &[usize]| {
        let mut rng = StdRng::seed_from_u64(seed);
        let x = Matrix::from_shape_fn((rows, 8), |_| rng.random_range(0..4) as f64);
        let y = Labels::from_shape_fn(rows, |i| ids[x[[i, 0]] as usize % ids.len()]);
        (x, y)
    };
    let (x1, y1) = batch(173, 8192, &[41, 7]);
    let (x2, y2) = batch(174, 8192, &[12, 7, 41]);
    let (q, _) = batch(175, 4097, &[12, 7, 41]);
    let declaration = [41, 7, 12];
    Python::initialize();
    Python::attach(|py| {
        let nb = py.import("sklearn.naive_bayes")?;
        let query = q.to_pyarray(py);
        macro_rules! compare {
            ($kind:ident) => {{
                let cls = nb.getattr(stringify!($kind))?;
                let repeated = [41, 7, 12, 7];
                let err = cls
                    .call0()?
                    .call_method1(
                        "partial_fit",
                        (x1.to_pyarray(py), y1.to_pyarray(py), repeated),
                    )
                    .unwrap_err();
                assert!(err.is_instance_of::<pyo3::exceptions::PyValueError>(py));
                assert!(
                    $kind::default()
                        .fit_with_classes(&x1, &y1, &repeated)
                        .is_err()
                );
                let model = cls.call0()?;
                model.call_method1(
                    "partial_fit",
                    (x1.to_pyarray(py), y1.to_pyarray(py), declaration),
                )?;
                let mut ours = $kind::default()
                    .fit_with_classes(&x1, &y1, &declaration)
                    .unwrap();
                let labels: Vec<usize> = model.getattr("classes_")?.extract()?;
                assert_eq!(ours.classes(), labels);
                let counts: Vec<f64> = model.getattr("class_count_")?.extract()?;
                assert_eq!(ours.class_count().to_vec(), counts);
                model.call_method1("partial_fit", (x2.to_pyarray(py), y2.to_pyarray(py)))?;
                ours.partial_fit(&x2, &y2).unwrap();
                let counts: Vec<f64> = model.getattr("class_count_")?.extract()?;
                assert_eq!(ours.class_count().to_vec(), counts);
                let expected: PyReadonlyArray2<'_, f64> =
                    model.call_method1("predict_proba", (&query,))?.extract()?;
                let actual = ours.predict_proba(&q).unwrap();
                assert_eq!(actual.dim(), expected.as_array().dim());
                for (a, b) in actual.iter().zip(expected.as_array()) {
                    assert!((a - b).abs() < 1e-12, "{}: {a} vs {b}", stringify!($kind));
                }
                let predicted: Vec<usize> = model.call_method1("predict", (&query,))?.extract()?;
                assert_eq!(ours.predict(&q).unwrap().to_vec(), predicted);
            }};
        }
        compare!(BernoulliNB);
        compare!(CategoricalNB);
        compare!(ComplementNB);
        compare!(MultinomialNB);
        Ok(())
    })
}
