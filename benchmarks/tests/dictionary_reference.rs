#![cfg(feature = "reference")]

//! A wide vocabulary makes accidental dense conversion expensive even
//! when every record names only two features.
use pyo3::prelude::*;
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::feature_extraction::{DictVectorizer, Record};

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn dictionary_preserves_known_entries_including_signed_zero() -> PyResult<()> {
    const WIDTH: usize = 32_768;
    let train: Vec<_> = (0..WIDTH)
        .rev()
        .map(|j| Record::from([(format!("sensor{j}"), 1.), ("bias".into(), 1.)]))
        .collect();
    let mut rng = StdRng::seed_from_u64(202);
    let query: Vec<_> = (0..16_385)
        .map(|i| match i % 4 {
            0 => Record::new(),
            1 => Record::from([("unseen".into(), 4.)]),
            _ => Record::from([
                (format!("sensor{}", rng.random_range(0..WIDTH)), -0.),
                ("bias".into(), rng.random_range(-1.0..1.0)),
                ("unseen".into(), 2.),
            ]),
        })
        .collect();
    let model = DictVectorizer::fit(&train);
    let matrix = model.transform_sparse(&query).unwrap();
    assert_eq!(matrix.shape(), (query.len(), WIDTH + 1));
    assert_eq!(matrix.nnz(), 16_384);
    let (offsets, ids, values) = matrix.into_parts();
    Python::initialize();
    Python::attach(|py| {
        let reference = py
            .import("sklearn.feature_extraction")?
            .getattr("DictVectorizer")?
            .call0()?
            .call_method1("fit", (train,))?;
        let names: Vec<String> = reference.getattr("feature_names_")?.extract()?;
        assert_eq!(names, model.vocabulary);
        let sparse = reference.call_method1("transform", (query,))?;
        assert_eq!(offsets, sparse.getattr("indptr")?.extract::<Vec<usize>>()?);
        assert_eq!(ids, sparse.getattr("indices")?.extract::<Vec<usize>>()?);
        let data: Vec<f64> = sparse.getattr("data")?.extract()?;
        assert_eq!(data.len(), values.len());
        for (a, b) in data.iter().zip(values) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        Ok(())
    })
}
