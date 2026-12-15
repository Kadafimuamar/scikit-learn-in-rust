use super::{Classes, Y, features::Input, invalid};
use numpy::{IntoPyArray, PyArray1, PyArray2, ToPyArray};
use pyo3::prelude::*;
use sklearn_rust::linear_model::{
    SGDClassifier, SGDOneClassSVM, SGDRegressor, SgdBatch, SgdClassWeight, SgdClassifierFit,
    SgdLoss, SgdOptions, SgdOutlierFit, SgdPenalty, SgdRate, SgdRegressorFit,
};

type Objective<'a> = (&'a str, f64, Option<&'a str>, f64, f64);
type Rate<'a> = (&'a str, f64, f64);
type Schedule = (bool, bool, u32, Option<usize>, usize, Option<f64>, usize);
type ClassesSpec = (usize, bool, Option<Vec<f64>>);
type Config<'a> = (Objective<'a>, Rate<'a>, Schedule, Option<ClassesSpec>);
type Parameters<'py> = (Bound<'py, PyAny>, Bound<'py, PyArray1<f64>>, usize, usize);

enum Model {
    Regression(SgdRegressorFit),
    Classification(SgdClassifierFit),
    Novelty(SgdOutlierFit),
}

enum Estimator {
    Regression(SGDRegressor),
    Classification(SGDClassifier, usize),
    Novelty(SGDOneClassSVM),
}

fn settings(config: Config<'_>) -> PyResult<Estimator> {
    let ((name, epsilon, regularizer, alpha, ratio), (rate, eta0, power), schedule, classes) =
        config;
    let (fit_intercept, shuffle, seed, average, max_iter, tol, n_iter_no_change) = schedule;
    let loss = match name {
        "squared_error" => SgdLoss::SquaredError,
        "huber" => SgdLoss::Huber(epsilon),
        "epsilon_insensitive" => SgdLoss::EpsilonInsensitive(epsilon),
        "squared_epsilon_insensitive" => SgdLoss::SquaredEpsilonInsensitive(epsilon),
        "hinge" | "one_class" => SgdLoss::Hinge,
        "squared_hinge" => SgdLoss::SquaredHinge,
        "log_loss" => SgdLoss::LogLoss,
        "perceptron" => SgdLoss::Perceptron,
        "modified_huber" => SgdLoss::ModifiedHuber,
        _ => return Err(invalid("unknown SGD loss")),
    };
    let penalty = match regularizer {
        None => SgdPenalty::None,
        Some("l2") => SgdPenalty::L2,
        Some("l1") if average.is_some() => SgdPenalty::ReferenceElasticNet(1.),
        Some("elasticnet") if average.is_some() => SgdPenalty::ReferenceElasticNet(ratio),
        Some("l1") => SgdPenalty::L1,
        Some("elasticnet") => SgdPenalty::ElasticNet(ratio),
        _ => return Err(invalid("unknown SGD penalty")),
    };
    let learning_rate = match rate {
        "constant" => SgdRate::Constant(eta0),
        "optimal" => SgdRate::Optimal,
        "invscaling" => SgdRate::InvScaling { eta0, power },
        "adaptive" => SgdRate::Adaptive(eta0),
        "pa1" => SgdRate::Pa1(eta0),
        "pa2" => SgdRate::Pa2(eta0),
        _ => return Err(invalid("unknown SGD learning rate")),
    };
    let options = SgdOptions {
        alpha,
        penalty,
        learning_rate,
        fit_intercept,
        shuffle,
        seed,
        average,
        max_iter,
        tol,
        n_iter_no_change,
    };
    Ok(match (classes, name) {
        (None, "one_class") => Estimator::Novelty(SGDOneClassSVM { options, nu: alpha }),
        (Some(_), "one_class") => return Err(invalid("unexpected classes for one-class SGD")),
        (None, _) => Estimator::Regression(SGDRegressor { options, loss }),
        (Some((k, balanced, factors)), _) => {
            let class_weight = if balanced {
                SgdClassWeight::Balanced
            } else {
                factors.map_or(SgdClassWeight::Uniform, SgdClassWeight::Values)
            };
            Estimator::Classification(
                SGDClassifier {
                    options,
                    loss,
                    class_weight,
                },
                k,
            )
        }
    })
}

#[pyclass]
pub struct Online(Model);

#[pymethods]
impl Online {
    #[new]
    fn new(
        py: Python<'_>,
        x: &Input,
        config: Config<'_>,
        partial: bool,
        y: Option<Y<'_>>,
        labels: Option<Classes<'_>>,
        w: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let estimator = settings(config)?;
        let y = y.map(|v| v.as_array().to_owned());
        let labels = labels.map(|v| v.as_array().to_owned());
        let w = w.map(|v| v.as_array().to_owned());
        py.detach(|| {
            let x = x.view();
            match (estimator, labels, y) {
                (Estimator::Classification(cfg, k), Some(y), None) => {
                    let classes;
                    let batch = if partial {
                        classes = (0..k).collect::<Vec<_>>();
                        SgdBatch::First(&classes)
                    } else {
                        SgdBatch::Fit
                    };
                    cfg.fit_with_reference_intercept(x, &y, w.as_ref(), batch)
                        .map(Model::Classification)
                }
                (Estimator::Regression(cfg), None, Some(y)) => {
                    let fit = if partial {
                        cfg.partial_fit(x, &y, w.as_ref())
                    } else if let Some(w) = w {
                        cfg.fit_with_sample_weight(x, &y, &w)
                    } else {
                        cfg.fit(x, &y)
                    };
                    fit.map(Model::Regression)
                }
                (Estimator::Novelty(cfg), None, None) => {
                    let fit = if partial {
                        cfg.partial_fit(x, w.as_ref())
                    } else if let Some(w) = w {
                        cfg.fit_with_sample_weight(x, &w)
                    } else {
                        cfg.fit(x)
                    };
                    fit.map(Model::Novelty)
                }
                _ => Err("invalid SGD targets"),
            }
        })
        .map(Self)
        .map_err(invalid)
    }

    fn update(
        &mut self,
        py: Python<'_>,
        x: &Input,
        config: Config<'_>,
        y: Option<Y<'_>>,
        labels: Option<Classes<'_>>,
        w: Option<Y<'_>>,
    ) -> PyResult<()> {
        let estimator = settings(config)?;
        let y = y.map(|v| v.as_array().to_owned());
        let labels = labels.map(|v| v.as_array().to_owned());
        let w = w.map(|v| v.as_array().to_owned());
        py.detach(|| match (&mut self.0, estimator, y, labels) {
            (Model::Regression(m), Estimator::Regression(cfg), Some(y), None) => {
                m.partial_fit_with_config(x.view(), &y, w.as_ref(), &cfg)
            }
            (Model::Classification(m), Estimator::Classification(cfg, k), None, Some(y))
                if m.classes().len() == k =>
            {
                *m =
                    cfg.fit_with_reference_intercept(x.view(), &y, w.as_ref(), SgdBatch::Next(m))?;
                Ok(())
            }
            (Model::Novelty(m), Estimator::Novelty(cfg), None, None) => {
                m.partial_fit_with_config(x.view(), w.as_ref(), &cfg)
            }
            _ => Err("invalid SGD targets"),
        })
        .map_err(invalid)
    }

    fn parameters<'py>(&self, py: Python<'py>) -> Parameters<'py> {
        match &self.0 {
            Model::Regression(m) => (
                m.coef.to_pyarray(py).into_any(),
                vec![m.intercept].into_pyarray(py),
                m.n_iter(),
                m.samples_seen(),
            ),
            Model::Classification(m) => (
                m.weights().into_pyarray(py).into_any(),
                m.intercepts().into_pyarray(py),
                m.n_iter(),
                m.samples_seen(),
            ),
            Model::Novelty(m) => (
                m.coef().to_pyarray(py).into_any(),
                vec![m.offset()].into_pyarray(py),
                m.n_iter(),
                m.samples_seen(),
            ),
        }
    }

    fn predict<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyAny>> {
        Ok(match &self.0 {
            Model::Regression(m) => py
                .detach(|| m.predict(x.view()))
                .map_err(invalid)?
                .into_pyarray(py)
                .into_any(),
            Model::Classification(m) => py
                .detach(|| m.predict(x.view()))
                .map_err(invalid)?
                .into_pyarray(py)
                .into_any(),
            Model::Novelty(m) => py
                .detach(|| m.predict(x.view()))
                .map_err(invalid)?
                .into_pyarray(py)
                .into_any(),
        })
    }

    fn scores<'py>(
        &self,
        py: Python<'py>,
        x: &Input,
        probability: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let Model::Classification(m) = &self.0 else {
            return Err(invalid("expected a classifier"));
        };
        let scores = py
            .detach(|| {
                if probability {
                    m.predict_proba(x.view())
                } else {
                    m.decision_function(x.view())
                }
            })
            .map_err(invalid)?;
        Ok(scores.into_pyarray(py))
    }

    fn novelty<'py>(
        &self,
        py: Python<'py>,
        x: &Input,
        raw: bool,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let Model::Novelty(m) = &self.0 else {
            return Err(invalid("expected a one-class estimator"));
        };
        let values = py
            .detach(|| {
                if raw {
                    m.score_samples(x.view())
                } else {
                    m.decision_function(x.view())
                }
            })
            .map_err(invalid)?;
        Ok(values.into_pyarray(py))
    }
}
