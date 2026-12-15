#![cfg(feature = "reference")]

use numpy::{IntoPyArray, ToPyArray};
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::{
    Matrix, Vector, array,
    csr::Features,
    neural_network::{
        Activation, BernoulliRBM, MLPClassifier, MLPRegressor, MlpOptions, RbmOptions,
    },
};

#[test]
#[ignore = "requires pinned scikit-learn"]
fn sparse_rbm_matches_chain_and_one_bit_scores() -> PyResult<()> {
    use rand::{Rng, SeedableRng, rngs::StdRng};
    Python::initialize();
    Python::attach(|py| {
        let mut rng = StdRng::seed_from_u64(158);
        let mut rows = |n| Matrix::from_shape_fn((n, 127), |_| f64::from(rng.random_bool(0.07)));
        let (x, q) = (rows(8195), rows(2049));
        let to_csr = |x: &Matrix| Features::from(x).to_csr().unwrap();
        let py_csr = |x: &Matrix| {
            py.import("scipy.sparse")?
                .getattr("csr_matrix")?
                .call1((x.to_pyarray(py),))
        };
        let kwargs = PyDict::new(py);
        kwargs.set_item("n_components", 17)?;
        kwargs.set_item("batch_size", 64)?;
        kwargs.set_item("n_iter", 2)?;
        kwargs.set_item("random_state", 158)?;
        let upstream = py
            .import("sklearn.neural_network")?
            .getattr("BernoulliRBM")?
            .call((), Some(&kwargs))?;
        upstream.call_method1("fit", (py_csr(&x)?,))?;
        let model = BernoulliRBM {
            options: RbmOptions {
                n_components: 17,
                batch_size: 64,
                n_iter: 2,
                seed: 158,
                ..Default::default()
            },
        }
        .fit(&to_csr(&x))
        .unwrap();
        close(
            model.components().iter().copied(),
            matrix_attr(&upstream, "components_")?.into_iter(),
        );
        close(
            model.chain().iter().copied(),
            matrix_attr(&upstream, "h_samples_")?.into_iter(),
        );
        let queries = py_csr(&q)?;
        let q = to_csr(&q);
        for (name, got) in [
            (
                "transform",
                model.transform(&q).unwrap().into_iter().collect::<Vec<_>>(),
            ),
            (
                "score_samples",
                model.score_samples(&q, 158).unwrap().to_vec(),
            ),
        ] {
            let expected: Vec<f64> = upstream
                .call_method1(name, (&queries,))?
                .call_method0("ravel")?
                .extract()?;
            close(got.into_iter(), expected.into_iter());
        }
        Ok(())
    })
}

fn close(a: impl Iterator<Item = f64>, b: impl Iterator<Item = f64>) {
    let a: Vec<_> = a.collect();
    let b: Vec<_> = b.collect();
    assert_eq!(a.len(), b.len());
    for (x, y) in a.into_iter().zip(b) {
        assert!((x - y).abs() < 1e-10, "{x} != {y}");
    }
}

fn matrix_attr(model: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    model
        .getattr(name)?
        .call_method0("ravel")?
        .call_method0("tolist")?
        .extract()
}

#[test]
#[ignore]
fn rbm_fit_and_partial_fit_match_upstream() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let x = array![[1., 0., 1.], [0., 1., 0.], [1., 1., 0.]];
        let opts = RbmOptions {
            n_components: 2,
            batch_size: 2,
            n_iter: 2,
            learning_rate: 0.1,
            seed: 7,
        };
        let rust = BernoulliRBM { options: opts };
        let kwargs = PyDict::new(py);
        kwargs.set_item("n_components", 2)?;
        kwargs.set_item("batch_size", 2)?;
        kwargs.set_item("n_iter", 2)?;
        kwargs.set_item("learning_rate", 0.1)?;
        kwargs.set_item("random_state", 7)?;
        let class = py
            .import("sklearn.neural_network")?
            .getattr("BernoulliRBM")?;
        let xp = x.clone().into_pyarray(py);
        let upstream = class.call((), Some(&kwargs))?;
        upstream.call_method1("fit", (&xp,))?;
        let fit = rust.fit(&x).unwrap();
        close(
            fit.components().iter().copied(),
            matrix_attr(&upstream, "components_")?.into_iter(),
        );
        close(
            fit.chain().iter().copied(),
            matrix_attr(&upstream, "h_samples_")?.into_iter(),
        );
        close(
            fit.transform(&x).unwrap().iter().copied(),
            upstream
                .call_method1("transform", (&xp,))?
                .call_method0("ravel")?
                .call_method0("tolist")?
                .extract::<Vec<f64>>()?
                .into_iter(),
        );
        let upstream = class.call((), Some(&kwargs))?;
        let mut partial = rust.partial_fit(&x).unwrap();
        upstream.call_method1("partial_fit", (&xp,))?;
        partial.partial_fit(&x).unwrap();
        upstream.call_method1("partial_fit", (&xp,))?;
        close(
            partial.components().iter().copied(),
            matrix_attr(&upstream, "components_")?.into_iter(),
        );
        close(
            partial.hidden_bias().iter().copied(),
            matrix_attr(&upstream, "intercept_hidden_")?.into_iter(),
        );
        close(
            partial.visible_bias().iter().copied(),
            matrix_attr(&upstream, "intercept_visible_")?.into_iter(),
        );
        close(
            partial.chain().iter().copied(),
            matrix_attr(&upstream, "h_samples_")?.into_iter(),
        );
        let samples: Vec<bool> = upstream
            .call_method1("gibbs", (&xp,))?
            .call_method0("ravel")?
            .call_method0("tolist")?
            .extract()?;
        close(
            partial.gibbs(&x).unwrap().iter().copied(),
            samples.into_iter().map(|v| if v { 1. } else { 0. }),
        );
        Ok(())
    })
}

fn mlp_options() -> MlpOptions {
    MlpOptions {
        hidden_layer_sizes: vec![3],
        activation: Activation::Tanh,
        alpha: 0.01,
        learning_rate: 0.05,
        batch_size: 3,
        max_iter: 1,
        tol: None,
        shuffle: false,
        seed: 7,
        ..Default::default()
    }
}

fn mlp_kwargs<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let k = PyDict::new(py);
    k.set_item("hidden_layer_sizes", (3,))?;
    k.set_item("activation", "tanh")?;
    k.set_item("solver", "sgd")?;
    k.set_item("learning_rate", "constant")?;
    k.set_item("learning_rate_init", 0.05)?;
    k.set_item("momentum", 0.)?;
    k.set_item("alpha", 0.01)?;
    k.set_item("batch_size", 3)?;
    k.set_item("max_iter", 1)?;
    k.set_item("shuffle", false)?;
    k.set_item("random_state", 7)?;
    Ok(k)
}

fn compare_curve(model: &Bound<'_, PyAny>, losses: &[f64]) -> PyResult<()> {
    let epochs: usize = model.getattr("n_iter_")?.extract()?;
    let expected: Vec<f64> = model.getattr("loss_curve_")?.extract()?;
    assert_eq!(
        losses.len(),
        epochs,
        "actual {losses:?}, reference {expected:?}"
    );
    close(losses.iter().copied(), expected.into_iter());
    Ok(())
}

#[test]
#[ignore]
fn mlp_regressor_matches_upstream() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let x = array![[0.1, 0.4], [0.8, 0.2], [0.5, 0.9]];
        let y = array![0.2, 0.7, -0.1];
        let model = MLPRegressor {
            options: mlp_options(),
        }
        .fit(&x, &y)
        .unwrap();
        let reference = py
            .import("sklearn.neural_network")?
            .getattr("MLPRegressor")?
            .call((), Some(&mlp_kwargs(py)?))?;
        reference.call_method1("fit", (x.clone().into_pyarray(py), y.into_pyarray(py)))?;
        let prediction: Vec<f64> = reference
            .call_method1("predict", (x.clone().into_pyarray(py),))?
            .call_method0("tolist")?
            .extract()?;
        close(
            model.predict(&x).unwrap().iter().copied(),
            prediction.into_iter(),
        );
        compare_curve(&reference, model.loss_curve())
    })
}

#[test]
#[ignore]
fn mlp_classifier_matches_upstream() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let x = array![[0.1, 0.4], [0.8, 0.2], [0.5, 0.9]];
        let y = array![0_usize, 1, 2];
        let model = MLPClassifier {
            options: mlp_options(),
        }
        .fit(&x, &y)
        .unwrap();
        let reference = py
            .import("sklearn.neural_network")?
            .getattr("MLPClassifier")?
            .call((), Some(&mlp_kwargs(py)?))?;
        reference.call_method1("fit", (x.clone().into_pyarray(py), y.into_pyarray(py)))?;
        let prediction: Vec<f64> = reference
            .call_method1("predict_proba", (x.clone().into_pyarray(py),))?
            .call_method0("ravel")?
            .call_method0("tolist")?
            .extract()?;
        close(
            model.predict_proba(&x).unwrap().iter().copied(),
            prediction.into_iter(),
        );
        compare_curve(&reference, model.loss_curve())
    })
}

#[test]
#[ignore]
fn mlp_flat_loss_at_zero_tolerance_runs_every_epoch() -> PyResult<()> {
    flat_loss(0.)
}

#[test]
#[ignore]
fn mlp_stopping_counts_the_initial_loss() -> PyResult<()> {
    flat_loss(0.1)
}

fn flat_loss(tol: f64) -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let x = array![[0., 0.], [0., 0.], [0., 0.], [0., 0.]];
        let y = array![1., 3., 1., 3.];
        let model = MLPRegressor {
            options: MlpOptions {
                hidden_layer_sizes: vec![],
                alpha: 0.,
                learning_rate: 1.,
                batch_size: 4,
                max_iter: 12,
                tol: Some(tol),
                n_iter_no_change: 2,
                shuffle: false,
                seed: 7,
                ..Default::default()
            },
        }
        .fit(&x, &y)
        .unwrap();
        let k = PyDict::new(py);
        k.set_item("hidden_layer_sizes", ())?;
        k.set_item("solver", "sgd")?;
        k.set_item("learning_rate", "constant")?;
        k.set_item("learning_rate_init", 1.)?;
        k.set_item("momentum", 0.)?;
        k.set_item("alpha", 0.)?;
        k.set_item("batch_size", 4)?;
        k.set_item("max_iter", 12)?;
        k.set_item("tol", tol)?;
        k.set_item("n_iter_no_change", 2)?;
        k.set_item("shuffle", false)?;
        k.set_item("random_state", 7)?;
        let reference = py
            .import("sklearn.neural_network")?
            .getattr("MLPRegressor")?
            .call((), Some(&k))?;
        reference.call_method1("fit", (x.clone().into_pyarray(py), y.into_pyarray(py)))?;
        compare_curve(&reference, model.loss_curve())?;
        let prediction: Vec<f64> = reference
            .call_method1("predict", (x.clone().into_pyarray(py),))?
            .call_method0("tolist")?
            .extract()?;
        close(
            model.predict(&x).unwrap().iter().copied(),
            prediction.into_iter(),
        );
        Ok(())
    })
}

#[test]
#[ignore]
fn mlp_stops_after_n_iter_no_change_is_exceeded() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let x = array![[-1.], [0.], [1.]];
        let y = array![8_usize, 2, 4];
        for patience in [1, 2, 3] {
            let model = MLPClassifier {
                options: MlpOptions {
                    max_iter: 100,
                    tol: Some(1e9),
                    n_iter_no_change: patience,
                    shuffle: false,
                    ..Default::default()
                },
            }
            .fit(&x, &y)
            .unwrap();
            let k = PyDict::new(py);
            k.set_item("solver", "sgd")?;
            k.set_item("learning_rate", "constant")?;
            k.set_item("learning_rate_init", 0.001)?;
            k.set_item("momentum", 0.)?;
            k.set_item("max_iter", 100)?;
            k.set_item("tol", 1e9)?;
            k.set_item("n_iter_no_change", patience)?;
            k.set_item("shuffle", false)?;
            k.set_item("random_state", 0)?;
            let reference = py
                .import("sklearn.neural_network")?
                .getattr("MLPClassifier")?
                .call((), Some(&k))?;
            reference.call_method1(
                "fit",
                (x.clone().into_pyarray(py), y.clone().into_pyarray(py)),
            )?;
            compare_curve(&reference, model.loss_curve())?;
        }
        Ok(())
    })
}

// Compare predictions before the loss curve: a changed row order changes
// the fitted parameters even when every run takes exactly the same steps.
fn minibatches(rows: usize, batch: usize, epochs: usize, shuffle: bool) -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let readings = |n, start: usize| {
            Matrix::from_shape_fn((n, 5), |(i, j)| {
                (((i + start) * (2 * j + 3) + j * j) % 97) as f64 / 48. - 1.
            })
        };
        let x = readings(rows, 0);
        let mut query = readings(31, rows);
        // Offset the first feature from the training grid.
        query.column_mut(0).mapv_inplace(|v| v + 1. / 32.);
        let options = MlpOptions {
            batch_size: batch,
            max_iter: epochs,
            shuffle,
            ..mlp_options()
        };
        let k = mlp_kwargs(py)?;
        k.set_item("batch_size", batch)?;
        k.set_item("max_iter", epochs)?;
        k.set_item("shuffle", shuffle)?;
        let module = py.import("sklearn.neural_network")?;
        let reg = module.getattr("MLPRegressor")?.call((), Some(&k))?;
        let cls = module.getattr("MLPClassifier")?.call((), Some(&k))?;
        let y = Vector::from_shape_fn(rows, |i| x[[i, 0]] - 0.25 * x[[i, 3]] + (i % 3) as f64);
        let labels = sklearn_rust::Labels::from_shape_fn(rows, |i| [7, 2, 11][i % 3]);
        let train = x.to_pyarray(py);
        let test = query.to_pyarray(py);
        reg.call_method1("fit", (&train, y.to_pyarray(py)))?;
        cls.call_method1("fit", (&train, labels.to_pyarray(py)))?;
        let r = MLPRegressor {
            options: options.clone(),
        }
        .fit(&x, &y)
        .unwrap();
        let c = MLPClassifier { options }.fit(&x, &labels).unwrap();
        let expected: Vec<f64> = reg
            .call_method1("predict", (&test,))?
            .call_method0("tolist")?
            .extract()?;
        let probabilities: Vec<f64> = cls
            .call_method1("predict_proba", (&test,))?
            .call_method0("ravel")?
            .call_method0("tolist")?
            .extract()?;
        let predictions = r.predict(&query).unwrap();
        for (i, (&prediction, target)) in predictions.iter().zip(&expected).enumerate() {
            assert!(
                (prediction - target).abs() < 1e-10,
                "shuffle={shuffle}, epochs={epochs}, query {i}: {prediction} != {target}"
            );
        }
        assert_eq!(predictions.len(), expected.len());
        close(
            c.predict_proba(&query).unwrap().into_iter(),
            probabilities.into_iter(),
        );
        compare_curve(&reg, r.loss_curve())?;
        compare_curve(&cls, c.loss_curve())
    })
}

#[test]
#[ignore]
fn mlp_uneven_batches_use_pre_update_losses() -> PyResult<()> {
    minibatches(4099, 128, 7, false)
}

#[test]
#[ignore]
fn mlp_shuffled_epochs_keep_the_previous_permutation() -> PyResult<()> {
    for epochs in [1, 2, 5] {
        minibatches(131, 16, epochs, true)?;
    }
    Ok(())
}

#[test]
#[ignore]
fn mlp_saturated_classes_clip_only_the_reported_loss() -> PyResult<()> {
    Python::initialize();
    Python::attach(|py| {
        let x = array![[10_000.], [10_000.], [10_000.]];
        let labels = array![0_usize, 1, 2];
        let options = MlpOptions {
            hidden_layer_sizes: vec![],
            alpha: 0.,
            ..mlp_options()
        };
        let k = mlp_kwargs(py)?;
        k.set_item("hidden_layer_sizes", ())?;
        k.set_item("alpha", 0.)?;
        let reference = py
            .import("sklearn.neural_network")?
            .getattr("MLPClassifier")?
            .call((), Some(&k))?;
        reference.call_method1("fit", (x.to_pyarray(py), labels.to_pyarray(py)))?;
        let model = MLPClassifier { options }.fit(&x, &labels).unwrap();
        let coef = reference.getattr("coefs_")?.get_item(0)?;
        let expected: Vec<f64> = coef
            .call_method0("ravel")?
            .call_method0("tolist")?
            .extract()?;
        close(
            model.layers()[0].weights.iter().copied(),
            expected.into_iter(),
        );
        compare_curve(&reference, model.loss_curve())
    })
}
