#![cfg(feature = "reference")]

//! Independent centered sparse projections. The reference selects ARPACK
//! on CSR input; Rust applies the centered operator without a dense copy.
use anyhow::{Error, Result};
use numpy::{PyReadonlyArray2, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{Matrix, csr::Features, decomposition::PCA};

fn compare(py: Python<'_>, x: &Matrix, query: &Matrix, k: usize, whiten: bool) -> Result<()> {
    let sparse = py.import("scipy.sparse")?.getattr("csr_matrix")?;
    let opts = PyDict::new(py);
    opts.set_item("random_state", 183)?;
    opts.set_item("whiten", whiten)?;
    let reference = py
        .import("sklearn.decomposition")?
        .getattr("PCA")?
        .call((k,), Some(&opts))?
        .call_method1("fit", (sparse.call1((x.to_pyarray(py),))?,))?;
    let train = Features::from(x).to_csr().map_err(Error::msg)?;
    let held = Features::from(query).to_csr().map_err(Error::msg)?;
    let fit = PCA::new(k)
        .with_seed(183)
        .with_whiten(whiten)
        .fit_matrix(&train)
        .map_err(Error::msg)?;
    let close = py.import("numpy.testing")?.getattr("assert_allclose")?;
    for (name, value) in [
        ("mean_", fit.mean()),
        ("singular_values_", fit.singular_values()),
        ("explained_variance_", fit.explained_variance()),
        ("explained_variance_ratio_", fit.explained_variance_ratio()),
    ] {
        close.call1((value.to_pyarray(py), reference.getattr(name)?, 1e-9, 1e-9))?;
    }
    close.call1((
        fit.noise_variance(),
        reference.getattr("noise_variance_")?,
        1e-9,
        1e-9,
    ))?;
    close.call1((
        fit.components().to_pyarray(py),
        reference.getattr("components_")?,
        1e-9,
        1e-9,
    ))?;
    let scores = reference.call_method1("transform", (sparse.call1((query.to_pyarray(py),))?,))?;
    let recon = reference.call_method1("inverse_transform", (&scores,))?;
    for layout in [Features::from(query), Features::from(&held)] {
        let z = fit.transform(layout).map_err(Error::msg)?;
        let restored = fit.inverse_transform(&z).map_err(Error::msg)?;
        close.call1((z.to_pyarray(py), &scores, 1e-9, 1e-8))?;
        close.call1((restored.to_pyarray(py), &recon, 1e-9, 1e-8))?;
    }
    Ok(())
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn pca_sparse_whitened_digits() -> Result<()> {
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let data = py
            .import("sklearn.datasets")?
            .call_method0("load_digits")?
            .getattr("data")?;
        let digits = data
            .extract::<PyReadonlyArray2<'_, f64>>()
            .map_err(PyErr::from)?;
        let digits = digits.as_array();
        assert_eq!(digits.dim(), (1797, 64));
        let (train, held) = digits.split_at(sklearn_rust::Axis(0), 1400);
        compare(py, &train.to_owned(), &held.to_owned(), 8, true)
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn pca_wide_sparse_signals() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(183);
    let mut rows = |n| {
        Matrix::from_shape_fn((n, 1024), |(_, j)| match j {
            0 => 20. + rng.random_range(-1.0..1.0),
            1..=5 => (9 - j) as f64 * rng.random_range(-1.0..1.0),
            _ if rng.random_bool(0.02) => rng.random_range(-1.0..1.0),
            _ => 0.,
        })
    };
    let (train, held) = (rows(256), rows(73));
    Python::initialize();
    Python::attach(|py| compare(py, &train, &held, 5, false))
}
