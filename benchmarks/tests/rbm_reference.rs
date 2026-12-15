#![cfg(feature = "reference")]

use numpy::IntoPyArray;
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::{
    array,
    neural_network::{
        Activation, BernoulliRBM, MLPClassifier, MLPRegressor, MlpOptions, RbmOptions,
    },
};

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
        Ok(())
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
        Ok(())
    })
}

// A flat loss with `tol=0` ties the best loss. Upstream resets its stall
// count on ties, so both fits run every epoch. Upstream records the loss
// before each epoch's update, so its curve leads the Rust one by an epoch.
#[test]
#[ignore]
fn mlp_flat_loss_at_zero_tolerance_runs_every_epoch() -> PyResult<()> {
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
                tol: Some(0.),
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
        k.set_item("tol", 0.)?;
        k.set_item("n_iter_no_change", 2)?;
        k.set_item("shuffle", false)?;
        k.set_item("random_state", 7)?;
        let reference = py
            .import("sklearn.neural_network")?
            .getattr("MLPRegressor")?
            .call((), Some(&k))?;
        reference.call_method1("fit", (x.clone().into_pyarray(py), y.into_pyarray(py)))?;
        let n_iter: usize = reference.getattr("n_iter_")?.extract()?;
        assert_eq!(model.loss_curve().len(), n_iter);
        let curve: Vec<f64> = reference.getattr("loss_curve_")?.extract()?;
        close(
            model.loss_curve()[..n_iter - 1].iter().copied(),
            curve[1..].iter().copied(),
        );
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

// With a huge `tol` every epoch after the first stalls, so the stopping
// epoch depends only on the patience limit, which upstream applies strictly.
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
            let n_iter: usize = reference.getattr("n_iter_")?.extract()?;
            assert_eq!(model.loss_curve().len(), n_iter, "patience {patience}");
        }
        Ok(())
    })
}
