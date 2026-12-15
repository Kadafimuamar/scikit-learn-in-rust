#![cfg(feature = "reference")]

//! Keep NumPy-compatible seeds distinct up to the inclusive upper bound.
use numpy::ToPyArray;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Matrix, Vector,
    cluster::KMeans,
    csr::Features,
    linear_model::{TheilSenOptions, TheilSenRegressor},
};

const SEEDS: [u64; 6] = [0, 1, u32::MAX as u64, 1 << 32, (1 << 32) | 1, u64::MAX];

fn samples() -> (Matrix, Matrix) {
    let mut rng = StdRng::seed_from_u64(172);
    let mut draw = |n| Matrix::from_shape_fn((n, 6), |_| rng.random_range(-1.0_f64..1.0));
    (draw(4096), draw(257))
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn kmeans_seed_boundaries() -> PyResult<()> {
    let (mut x, q) = samples();
    x.mapv_inplace(|v| if v.abs() < 0.5 { 0. } else { v });
    let csr = Features::from(&x).to_csr().unwrap();
    Python::initialize();
    Python::attach(|py| {
        let train = py
            .import("scipy.sparse")?
            .call_method1("csr_matrix", (x.to_pyarray(py),))?;
        let class = py.import("sklearn.cluster")?.getattr("KMeans")?;
        let testing = py.import("numpy.testing")?;
        let opts = PyDict::new(py);
        opts.set_item("n_init", 1)?;
        for seed in SEEDS {
            opts.set_item("random_state", seed)?;
            let reference = class
                .call((5,), Some(&opts))?
                .call_method1("fit", (&train,));
            let fit = KMeans {
                seed,
                ..KMeans::new(5)
            }
            .fit(&csr);
            if u32::try_from(seed).is_err() {
                assert!(reference.unwrap_err().is_instance_of::<PyValueError>(py));
                assert_eq!(fit.err(), Some("expected 32-bit seed"), "seed: {seed}");
                continue;
            }
            let reference = reference?;
            let fit = fit.unwrap();
            testing.call_method1(
                "assert_allclose",
                (
                    fit.centers.to_pyarray(py),
                    reference.getattr("cluster_centers_")?,
                    1e-11,
                    1e-12,
                ),
            )?;
            testing.call_method1(
                "assert_array_equal",
                (
                    fit.predict(&q).unwrap().to_pyarray(py),
                    reference.call_method1("predict", (q.to_pyarray(py),))?,
                ),
            )?;
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn theil_sen_permutation_seed_boundaries() -> PyResult<()> {
    let (x, q) = samples();
    let y = Vector::from_shape_fn(x.nrows(), |i| {
        3. + 2. * x[[i, 1]] - x[[i, 2]]
            + 0.2 * x[[i, 3]].powi(2)
            + if i % 11 == 0 { 8. } else { 0. }
    });
    Python::initialize();
    Python::attach(|py| {
        let class = py
            .import("sklearn.linear_model")?
            .getattr("TheilSenRegressor")?;
        let testing = py.import("numpy.testing")?;
        let opts = PyDict::new(py);
        opts.set_item("n_subsamples", 12)?;
        opts.set_item("max_subpopulation", 129)?;
        let options = TheilSenOptions {
            permutation: true,
            n_subsamples: Some(12),
            tol: 1e-3,
            ..Default::default()
        };
        let (train, target) = (x.to_pyarray(py), y.to_pyarray(py));
        for seed in SEEDS {
            opts.set_item("random_state", seed)?;
            let reference = class
                .call((), Some(&opts))?
                .call_method1("fit", (&train, &target));
            let fit = TheilSenRegressor {
                seed,
                max_subpopulation: 129,
            }
            .fit_with_options(&x, &y, options);
            if u32::try_from(seed).is_err() {
                assert!(reference.unwrap_err().is_instance_of::<PyValueError>(py));
                assert_eq!(fit.err(), Some("expected 32-bit seed"), "seed: {seed}");
                continue;
            }
            let reference = reference?;
            let fit = fit.unwrap();
            testing.call_method1(
                "assert_allclose",
                (
                    fit.predict(&q).unwrap().to_pyarray(py),
                    reference.call_method1("predict", (q.to_pyarray(py),))?,
                    1e-10,
                    1e-10,
                ),
            )?;
        }
        Ok(())
    })
}
