#![cfg(feature = "reference")]

//! The reference runs in ordinary units on dense data. Only Rust changes
//! layout or unit: a common scale preserves the graph and scales its heights.
use anyhow::{Error, Result};
use numpy::{PyReadonlyArray2, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Axis, Labels, Matrix,
    cluster::{AgglomerativeClustering, Linkage, TreeCut},
    csr::Features,
    semi_supervised::{Affinity, LabelPropagation, LabelSpreading, UNLABELED},
};

const UNITS: [f64; 3] = [1., 1e200, 1e-200];

fn rows(count: usize, seed: u64) -> Matrix {
    let mut rng = StdRng::seed_from_u64(seed);
    Matrix::from_shape_fn((count, 9), |(_, j)| {
        if j != 0 && rng.random_bool(0.65) {
            0.
        } else {
            rng.random_range(-1.0..1.0)
        }
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn sparse_merge_heights_in_safe_units() -> Result<()> {
    let train = rows(256, 169);
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let class = py
            .import("sklearn.cluster")?
            .getattr("AgglomerativeClustering")?;
        let equal = py.import("numpy.testing")?.getattr("assert_array_equal")?;
        for (name, linkage) in [
            ("single", Linkage::Single),
            ("complete", Linkage::Complete),
            ("average", Linkage::Average),
            ("ward", Linkage::Ward),
        ] {
            let cfg = AgglomerativeClustering {
                linkage,
                cut: TreeCut::Count(11),
                ..Default::default()
            };
            let opts = PyDict::new(py);
            opts.set_item("linkage", name)?;
            opts.set_item("compute_distances", true)?;
            let expected = class
                .call((11,), Some(&opts))?
                .call_method1("fit", (train.to_pyarray(py),))?;
            let heights: Vec<f64> = expected.getattr("distances_")?.extract()?;
            for unit in UNITS {
                let x = &train * unit;
                let sparse = Features::from(&x).to_csr().map_err(Error::msg)?;
                let fit = cfg.fit(&sparse).map_err(Error::msg)?;
                equal.call1((
                    fit.tree.children().to_pyarray(py),
                    expected.getattr("children_")?,
                ))?;
                equal.call1((fit.labels.to_pyarray(py), expected.getattr("labels_")?))?;
                assert_eq!(fit.tree.distances().len(), heights.len());
                for (&actual, &height) in fit.tree.distances().iter().zip(&heights) {
                    assert!(
                        (actual / unit - height).abs() <= 1e-11 * height,
                        "{name}: {} vs {height}",
                        actual / unit
                    );
                }
            }
        }
        Ok(())
    })
}

fn probabilities(actual: &Matrix, expected: &Bound<'_, PyAny>) -> PyResult<()> {
    let expected = expected.extract::<PyReadonlyArray2<'_, f64>>()?;
    let reference = expected.as_array();
    assert_eq!(actual.dim(), reference.dim());
    for (&p, &q) in actual.iter().zip(reference) {
        assert!((p - q).abs() <= 1e-11, "{p} vs {q}");
    }
    Ok(())
}

fn compare_graph(name: &str) -> Result<()> {
    let train = rows(512, 169);
    let mut query = rows(257, 170);
    query.invert_axis(Axis(1));
    let y = Labels::from_shape_fn(512, |i| if i % 4 == 0 { 2 + i % 3 } else { UNLABELED });
    let target = y.mapv(|v| if v == UNLABELED { -1 } else { v as i64 });
    let (kernel, tol, max_iter) = (Affinity::Knn(11), 1e-8, 1000);
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let opts = PyDict::new(py);
        opts.set_item("kernel", "knn")?;
        opts.set_item("n_neighbors", 11)?;
        opts.set_item("tol", tol)?;
        opts.set_item("max_iter", max_iter)?;
        let expected = py
            .import("sklearn.semi_supervised")?
            .getattr(name)?
            .call((), Some(&opts))?
            .call_method1("fit", (train.to_pyarray(py), target.to_pyarray(py)))?;
        let labels: Vec<usize> = expected.getattr("transduction_")?.extract()?;
        let test = query.to_pyarray(py);
        let predictions: Vec<usize> = expected.call_method1("predict", (&test,))?.extract()?;
        let scores = expected.call_method1("predict_proba", (&test,))?;
        for unit in UNITS {
            let x = &train * unit;
            let q = &query * unit;
            let sparse = Features::from(&x).to_csr().map_err(Error::msg)?;
            let qs = Features::from(&q).to_csr().map_err(Error::msg)?;
            for input in [Features::from(&sparse), Features::from(&x)] {
                let fit = match name {
                    "LabelPropagation" => LabelPropagation {
                        kernel,
                        tol,
                        max_iter,
                    }
                    .fit(input, &y),
                    "LabelSpreading" => LabelSpreading {
                        kernel,
                        tol,
                        max_iter,
                        alpha: 0.2,
                    }
                    .fit(input, &y),
                    _ => unreachable!(),
                }
                .map_err(Error::msg)?;
                assert!(fit.converged);
                assert_eq!(fit.n_iter, expected.getattr("n_iter_")?.extract::<usize>()?);
                assert_eq!(fit.transduction().to_vec(), labels);
                probabilities(
                    fit.label_distributions(),
                    &expected.getattr("label_distributions_")?,
                )?;
                for held in [Features::from(&qs), Features::from(&q)] {
                    assert_eq!(fit.predict(held).map_err(Error::msg)?.to_vec(), predictions);
                    probabilities(&fit.predict_proba(held).map_err(Error::msg)?, &scores)?;
                }
            }
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn sparse_label_propagation_in_safe_units() -> Result<()> {
    compare_graph("LabelPropagation")
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn sparse_label_spreading_in_safe_units() -> Result<()> {
    compare_graph("LabelSpreading")
}
