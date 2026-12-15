#![cfg(feature = "reference")]

//! Compare distances and affinities before looking at a map. Two independently
//! optimized t-SNE maps have no common axes, so score both with the same ranks.
use anyhow::{Error, Result};
use numpy::{PyReadonlyArray2, ToPyArray};
use pyo3::{
    prelude::*,
    types::{PyDict, PySlice},
};
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Matrix,
    cluster::{AgglomerativeClustering, DistanceMetric, Linkage, TreeCut},
    csr::Features,
    manifold::{TSNE, TsneInit, TsneMethod},
};

fn matrix(array: &Bound<'_, PyAny>) -> PyResult<Matrix> {
    let view = array.extract::<PyReadonlyArray2<'_, f64>>()?;
    Ok(view.as_array().to_owned())
}

fn observations() -> Matrix {
    let mut rng = StdRng::seed_from_u64(163);
    Matrix::from_shape_fn((256, 9), |(_, j)| {
        if j != 0 && rng.random_bool(0.65) {
            0.
        } else {
            rng.random_range(-1.0..1.0)
        }
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn minkowski_average_linkage_in_safe_units() -> Result<()> {
    let train = observations();
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let class = py
            .import("sklearn.cluster")?
            .getattr("AgglomerativeClustering")?;
        let distances = py
            .import("sklearn.metrics")?
            .getattr("pairwise_distances")?;
        let equal = py.import("numpy.testing")?.getattr("assert_array_equal")?;
        let opts = PyDict::new(py);
        opts.set_item("metric", "precomputed")?;
        opts.set_item("linkage", "average")?;
        opts.set_item("compute_distances", true)?;
        for p in [1., 1.5, 3., 7.] {
            let metric = PyDict::new(py);
            metric.set_item("metric", "minkowski")?;
            metric.set_item("p", p)?;
            let reference = distances.call((train.to_pyarray(py),), Some(&metric))?;
            let fit = class
                .call((7,), Some(&opts))?
                .call_method1("fit", (reference,))?;
            let heights: Vec<f64> = fit.getattr("distances_")?.extract()?;
            let cfg = AgglomerativeClustering {
                metric: DistanceMetric::Minkowski(p),
                linkage: Linkage::Average,
                cut: TreeCut::Count(7),
            };
            for unit in [1., 1e-240, 1e240] {
                let x = &train * unit;
                let csr = Features::from(&x).to_csr().map_err(Error::msg)?;
                for input in [Features::from(&x), Features::from(&csr)] {
                    let actual = cfg.fit(input).map_err(Error::msg)?;
                    equal.call1((
                        actual.tree.children().to_pyarray(py),
                        fit.getattr("children_")?,
                    ))?;
                    equal.call1((actual.labels.to_pyarray(py), fit.getattr("labels_")?))?;
                    assert_eq!(actual.tree.distances().len(), heights.len());
                    for (&d, &height) in actual.tree.distances().iter().zip(&heights) {
                        assert!(
                            (d / unit - height).abs() <= 1e-11 * height,
                            "p={p}, unit={unit:e}: {} vs {height}",
                            d / unit
                        );
                    }
                }
            }
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn tsne_sparse_and_exact_affinities() -> Result<()> {
    let x = observations();
    let csr = Features::from(&x).to_csr().map_err(Error::msg)?;
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let data = x.to_pyarray(py);
        let solver = py.import("sklearn.manifold._t_sne")?;
        let opts = PyDict::new(py);
        opts.set_item("squared", true)?;
        let distances = py.import("sklearn.metrics")?.call_method(
            "pairwise_distances",
            (&data,),
            Some(&opts),
        )?;
        let exact = solver.call_method1("_joint_probabilities", (distances, 12., 0))?;
        let square = py
            .import("scipy.spatial.distance")?
            .call_method1("squareform", (exact,))?;
        let opts = PyDict::new(py);
        opts.set_item("mode", "distance")?;
        let graph = py.import("sklearn.neighbors")?.call_method(
            "kneighbors_graph",
            (&data, 37),
            Some(&opts),
        )?;
        let lengths = graph.getattr("data")?;
        graph.setattr(
            "data",
            py.import("numpy")?.call_method1("square", (lengths,))?,
        )?;
        let nearby = solver
            .call_method1("_joint_probabilities_nn", (graph, 12., 0))?
            .call_method0("toarray")?;
        for (method, expected) in [
            (TsneMethod::Exact, square),
            (TsneMethod::BarnesHut { angle: 0.5 }, nearby),
        ] {
            let cfg = TSNE {
                method,
                perplexity: 12.,
                ..Default::default()
            };
            let dense = cfg.joint_probabilities(&x).map_err(Error::msg)?.to_dense();
            let sparse = cfg
                .joint_probabilities(&csr)
                .map_err(Error::msg)?
                .to_dense();
            assert_eq!(dense, sparse);
            let reference = matrix(&expected)?;
            assert_eq!(reference.dim(), sparse.dim());
            for (index, &value) in sparse.indexed_iter() {
                let q = reference[index];
                // The pinned binary search rounds distances to float32.
                assert!(
                    (value - q).abs() <= 2e-8 + 1e-5 * q,
                    "{method:?} {index:?}: {value} vs {q}"
                );
            }
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn tsne_sparse_digit_neighborhoods() -> Result<()> {
    digit_map("random", TsneInit::Random)
}

#[test]
#[ignore = "requires the pinned scikit-learn environment"]
fn tsne_sparse_pca_start() -> Result<()> {
    digit_map("pca", TsneInit::Pca)
}

fn digit_map(name: &str, init: TsneInit) -> Result<()> {
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let data = py
            .import("sklearn.datasets")?
            .call_method0("load_digits")?
            .getattr("data")?
            .get_item(PySlice::new(py, 0, 512, 1))?;
        let x = matrix(&data)?;
        let csr = Features::from(&x).to_csr().map_err(Error::msg)?;
        let fit = TSNE {
            perplexity: 20.,
            seed: 163,
            max_iter: 500,
            init,
            ..Default::default()
        }
        .fit(&csr)
        .map_err(Error::msg)?;
        let manifold = py.import("sklearn.manifold")?;
        let opts = PyDict::new(py);
        opts.set_item("max_iter", 500)?;
        opts.set_item("init", name)?;
        opts.set_item("random_state", 163)?;
        opts.set_item("perplexity", 20.)?;
        let sparse = py
            .import("scipy.sparse")?
            .call_method1("csr_matrix", (&data,))?;
        let model = manifold
            .getattr("TSNE")?
            .call((), Some(&opts))?
            .call_method1("fit", (sparse,))?;
        assert_eq!(
            fit.learning_rate,
            model.getattr("learning_rate_")?.extract::<f64>()?
        );
        let rank = PyDict::new(py);
        rank.set_item("n_neighbors", 10)?;
        let score = |z: Bound<'_, PyAny>| -> PyResult<f64> {
            manifold
                .call_method("trustworthiness", (&data, z), Some(&rank))?
                .extract()
        };
        let ours = score(fit.embedding.to_pyarray(py).into_any())?;
        let theirs = score(model.getattr("embedding_")?)?;
        assert!(ours > 0.95 && ours >= theirs - 0.03, "{ours} vs {theirs}");
        Ok(())
    })
}
