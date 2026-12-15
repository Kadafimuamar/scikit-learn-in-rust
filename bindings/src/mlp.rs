use super::{Classes, Y, features::Input, invalid};
use numpy::{IntoPyArray, PyArray1, PyArray2, ToPyArray};
use pyo3::prelude::*;
use sklearn_rust::{
    Labels, Vector,
    neural_network::{
        Activation, Layer, MLPClassifier, MLPRegressor, MlpClassifierFit, MlpOptions,
        MlpRegressorFit, MlpSchedule, MlpSolver, MlpTraining,
    },
};

type Options<'a> = (
    Vec<usize>,
    &'a str,
    f64,
    f64,
    usize,
    usize,
    f64,
    usize,
    bool,
    u32,
);
type Solver<'a> = (&'a str, &'a str, f64, f64, bool, f64, f64, f64, Option<f64>);

fn settings(
    (
        sizes,
        activation,
        alpha,
        learning_rate,
        batch_size,
        max_iter,
        tol,
        n_iter_no_change,
        shuffle,
        seed,
    ): Options<'_>,
    (solver, schedule, power, momentum, nesterov, beta_1, beta_2, epsilon, validation_fraction): Solver<'_>,
) -> PyResult<(MlpOptions, MlpTraining)> {
    let activation = match activation {
        "identity" => Activation::Identity,
        "relu" => Activation::Relu,
        "tanh" => Activation::Tanh,
        "logistic" => Activation::Logistic,
        _ => return Err(invalid("unknown MLP activation")),
    };
    let schedule = match schedule {
        "constant" => MlpSchedule::Constant,
        "invscaling" => MlpSchedule::InverseScaling(power),
        "adaptive" => MlpSchedule::Adaptive,
        _ => return Err(invalid("unknown MLP learning rate schedule")),
    };
    let solver = match solver {
        "sgd" => MlpSolver::Sgd {
            momentum,
            nesterov,
            schedule,
        },
        "adam" => MlpSolver::Adam {
            beta_1,
            beta_2,
            epsilon,
        },
        _ => return Err(invalid("expected solver='sgd' or 'adam'")),
    };
    Ok((
        MlpOptions {
            hidden_layer_sizes: sizes,
            activation,
            alpha,
            learning_rate,
            batch_size,
            max_iter,
            tol: Some(tol),
            n_iter_no_change,
            shuffle,
            seed,
        },
        MlpTraining {
            solver,
            validation_fraction,
            binary_logit: true,
        },
    ))
}

enum Model {
    Classifier(MlpClassifierFit),
    Regressor(MlpRegressorFit),
}

enum Target {
    Classes(Labels, usize),
    Values(Vector),
}

fn target(y: &Bound<'_, PyAny>, classes: Option<usize>) -> PyResult<Target> {
    Ok(if let Some(k) = classes {
        Target::Classes(y.extract::<Classes<'_>>()?.as_array().to_owned(), k)
    } else {
        Target::Values(y.extract::<Y<'_>>()?.as_array().to_owned())
    })
}

#[pyclass]
pub struct Mlp(Model);

impl Mlp {
    fn layers(&self) -> &[Layer] {
        match &self.0 {
            Model::Classifier(fit) => fit.layers(),
            Model::Regressor(fit) => fit.layers(),
        }
    }
}

#[pymethods]
impl Mlp {
    #[new]
    fn new(
        py: Python<'_>,
        x: &Input,
        y: &Bound<'_, PyAny>,
        classes: Option<usize>,
        weights: Option<Y<'_>>,
        options: Options<'_>,
        solver: Solver<'_>,
    ) -> PyResult<Self> {
        let (options, training) = settings(options, solver)?;
        let y = target(y, classes)?;
        let w = weights.map(|w| w.as_array().to_owned());
        py.detach(|| match y {
            Target::Classes(y, k) => MLPClassifier { options }
                .fit_with_classes(
                    x.view(),
                    &y,
                    &(0..k).collect::<Vec<_>>(),
                    w.as_ref(),
                    training,
                )
                .map(Model::Classifier),
            Target::Values(y) => MLPRegressor { options }
                .fit_with_training(x.view(), &y, w.as_ref(), training)
                .map(Model::Regressor),
        })
        .map(Self)
        .map_err(invalid)
    }

    #[allow(clippy::too_many_arguments)]
    fn update(
        &mut self,
        py: Python<'_>,
        x: &Input,
        y: &Bound<'_, PyAny>,
        weights: Option<Y<'_>>,
        options: Options<'_>,
        solver: Solver<'_>,
        partial: bool,
    ) -> PyResult<()> {
        let (options, training) = settings(options, solver)?;
        let classes = match &self.0 {
            Model::Classifier(fit) => Some(fit.classes().len()),
            Model::Regressor(_) => None,
        };
        let y = target(y, classes)?;
        let w = weights.map(|w| w.as_array().to_owned());
        py.detach(|| match (&mut self.0, y) {
            (Model::Classifier(fit), Target::Classes(y, _)) => {
                if partial {
                    fit.partial_fit(x.view(), &y, w.as_ref(), &options)
                } else {
                    fit.refit(x.view(), &y, w.as_ref(), &options, training)
                }
            }
            (Model::Regressor(fit), Target::Values(y)) => {
                if partial {
                    fit.partial_fit(x.view(), &y, w.as_ref(), &options)
                } else {
                    fit.refit(x.view(), &y, w.as_ref(), &options, training)
                }
            }
            _ => Err("incompatible MLP response"),
        })
        .map_err(invalid)
    }

    fn predict<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyAny>> {
        match &self.0 {
            Model::Classifier(fit) => Ok(py
                .detach(|| fit.predict(x.view()))
                .map_err(invalid)?
                .into_pyarray(py)
                .into_any()),
            Model::Regressor(fit) => Ok(py
                .detach(|| fit.predict(x.view()))
                .map_err(invalid)?
                .into_pyarray(py)
                .into_any()),
        }
    }

    fn predict_proba<'py>(
        &self,
        py: Python<'py>,
        x: &Input,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let Model::Classifier(fit) = &self.0 else {
            return Err(invalid("probabilities require an MLP classifier"));
        };
        Ok(py
            .detach(|| fit.predict_proba(x.view()))
            .map_err(invalid)?
            .into_pyarray(py))
    }

    fn history(&self) -> (Vec<f64>, Vec<f64>, usize) {
        match &self.0 {
            Model::Classifier(fit) => (
                fit.loss_curve().to_vec(),
                fit.validation_scores().to_vec(),
                fit.samples_seen(),
            ),
            Model::Regressor(fit) => (
                fit.loss_curve().to_vec(),
                fit.validation_scores().to_vec(),
                fit.samples_seen(),
            ),
        }
    }

    #[getter]
    fn coefs<'py>(&self, py: Python<'py>) -> Vec<Bound<'py, PyArray2<f64>>> {
        self.layers()
            .iter()
            .map(|l| l.weights.to_pyarray(py))
            .collect()
    }

    #[getter]
    fn intercepts<'py>(&self, py: Python<'py>) -> Vec<Bound<'py, PyArray1<f64>>> {
        self.layers()
            .iter()
            .map(|l| l.biases.to_pyarray(py))
            .collect()
    }
}
