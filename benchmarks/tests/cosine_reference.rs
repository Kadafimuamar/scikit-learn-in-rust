#![cfg(feature = "reference")]

//! Compare normal-scale kernels and a downstream weighted regression.
//! At extreme scales use the same directions in safe units as a control.
use anyhow::{Error, Result};
use numpy::ToPyArray;
use pyo3::{prelude::*, types::PyDict};
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Matrix, Vector, array,
    csr::Features,
    kernel_ridge::{Kernel, KernelRidge},
};

fn observations(rows: usize, seed: u64) -> Matrix {
    let mut rng = StdRng::seed_from_u64(seed);
    Matrix::from_shape_fn((rows, 19), |(i, _)| {
        if i % 61 == 0 || rng.random_range(0..4) != 0 {
            0.
        } else {
            rng.random_range(-3.0..3.0)
        }
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn weighted_cosine_ridge_dense_csr_and_mixed() -> Result<()> {
    let train = observations(65, 288);
    let query = observations(389, 289);
    let sparse = Features::from(&train).to_csr().map_err(Error::msg)?;
    let queries = Features::from(&query).to_csr().map_err(Error::msg)?;
    let y = Matrix::from_shape_fn((65, 2), |(i, j)| train[[i, j]] + (i % 7) as f64);
    let weights = Vector::from_shape_fn(65, |i| (i % 5) as f64 / 3.);
    let penalties = [0.25, 1.5];
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let csr = py.import("scipy.sparse")?.getattr("csr_matrix")?;
        let input = |a: &Matrix, layout| match layout {
            Features::Dense(_) => Ok(a.to_pyarray(py).into_any()),
            Features::Sparse(_) => csr.call1((a.to_pyarray(py),)),
        };
        let cosine = py
            .import("sklearn.metrics.pairwise")?
            .getattr("cosine_similarity")?;
        let ridge = py.import("sklearn.kernel_ridge")?.getattr("KernelRidge")?;
        let opts = PyDict::new(py);
        opts.set_item("kernel", "cosine")?;
        opts.set_item("alpha", penalties)?;
        let check = py.import("numpy.testing")?.getattr("assert_allclose")?;
        let tol = PyDict::new(py);
        tol.set_item("rtol", 1e-11)?;
        tol.set_item("atol", 1e-12)?;
        for x in [Features::from(&train), Features::from(&sparse)] {
            let fit = KernelRidge::default()
                .with_kernel(Kernel::Cosine)
                .fit_targets(x, &y, Some(&weights), Some(&penalties))
                .map_err(Error::msg)?;
            let model = ridge.call((), Some(&opts))?;
            let a = input(&train, x)?;
            model.call_method1("fit", (&a, y.to_pyarray(py), weights.to_pyarray(py)))?;
            check.call(
                (fit.dual_coef.to_pyarray(py), model.getattr("dual_coef_")?),
                Some(&tol),
            )?;
            for q in [Features::from(&query), Features::from(&queries)] {
                let b = input(&query, q)?;
                let k = Kernel::Cosine.matrix(q, x).map_err(Error::msg)?;
                check.call((k.to_pyarray(py), cosine.call1((&b, &a))?), Some(&tol))?;
                let pred = fit.predict_targets(q).map_err(Error::msg)?;
                check.call(
                    (pred.to_pyarray(py), model.call_method1("predict", (&b,))?),
                    Some(&tol),
                )?;
            }
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn cosine_matches_rescaled_reference_at_extremes() -> Result<()> {
    let small = f64::from_bits(1);
    let big = f64::MAX;
    let raw = array![[small, -small], [big, big / 2.], [0., 0.], [-3., 4.]];
    let safe = array![[1., -1.], [2., 1.], [0., 0.], [-3., 4.]];
    let sparse = Features::from(&raw).to_csr().map_err(Error::msg)?;
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let cosine = py
            .import("sklearn.metrics.pairwise")?
            .getattr("cosine_similarity")?;
        let expected = cosine.call1((safe.to_pyarray(py),))?;
        let check = py.import("numpy.testing")?.getattr("assert_allclose")?;
        let tol = PyDict::new(py);
        tol.set_item("atol", 1e-14)?;
        tol.set_item("rtol", 0.)?;
        for a in [Features::from(&raw), Features::from(&sparse)] {
            for b in [Features::from(&raw), Features::from(&sparse)] {
                let k = Kernel::Cosine.matrix(a, b).map_err(Error::msg)?;
                check.call((k.to_pyarray(py), &expected), Some(&tol))?;
            }
        }
        Ok(())
    })
}
