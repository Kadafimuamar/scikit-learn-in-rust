use super::{Classes, X, Y, invalid, tree};
use numpy::{IntoPyArray, PyArray2};
use pyo3::prelude::*;
use sklearn_rust::{Axis, Matrix, ensemble::*};

type Settings = (tree::Settings, usize, f64, f64, bool);
type Stats = (usize, Vec<f64>, Vec<f64>, Option<(Vec<f64>, Vec<f64>)>);
fn options((base, n_estimators, learning_rate, subsample, init_zero): Settings) -> BoostingOptions {
    BoostingOptions {
        tree: tree::options(base),
        n_estimators,
        learning_rate,
        subsample,
        init_zero,
    }
}

#[pyclass]
pub(super) struct Steps(pub(super) Box<dyn Iterator<Item = Matrix> + Send + Sync>);

#[pymethods]
impl Steps {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn __next__<'py>(&mut self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        py.detach(|| self.0.next()).map(|m| m.into_pyarray(py))
    }
}

enum Model {
    Class(FittedGradientBoostingClassifier),
    Number(FittedGradientBoostingRegressor),
}
#[pyclass]
pub struct Boost(Model);

impl Boost {
    fn model(&self) -> &BoostedTrees {
        match &self.0 {
            Model::Class(m) => m,
            Model::Number(m) => m,
        }
    }
}

#[pymethods]
impl Boost {
    #[staticmethod]
    fn classifier(
        py: Python<'_>,
        x: X<'_>,
        y: Classes<'_>,
        settings: Settings,
        w: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let cfg = GradientBoostingClassifier {
            options: options(settings),
        };
        let x = x.as_array().to_owned();
        let y = y.as_array().to_owned();
        let w = tree::weights(w, y.len());
        py.detach(|| cfg.fit_with_sample_weight(&x, &y, &w))
            .map(|m| Self(Model::Class(m)))
            .map_err(invalid)
    }
    #[staticmethod]
    fn regressor(
        py: Python<'_>,
        x: X<'_>,
        y: Y<'_>,
        settings: Settings,
        w: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let cfg = GradientBoostingRegressor {
            options: options(settings),
        };
        let x = x.as_array().to_owned();
        let y = y.as_array().to_owned();
        let w = tree::weights(w, y.len());
        py.detach(|| cfg.fit_with_sample_weight(&x, &y, &w))
            .map(|m| Self(Model::Number(m)))
            .map_err(invalid)
    }
    fn stats(&self) -> Stats {
        let model = self.model();
        (
            model.n_trees_per_iteration(),
            model.feature_importances().to_vec(),
            model.train_score.to_vec(),
            model.oob.as_ref().map(|(v, d)| (v.to_vec(), d.to_vec())),
        )
    }
    fn apply<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray2<usize>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.model().apply(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn raw<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| match &self.0 {
                Model::Class(m) => m.decision_function(&x),
                Model::Number(m) => m.predict(&x).map(|v| v.insert_axis(Axis(1))),
            })
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn probabilities<'py>(
        &self,
        py: Python<'py>,
        x: X<'_>,
        log: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let Model::Class(m) = &self.0 else {
            return Err(invalid("expected a classifier"));
        };
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| {
                if log {
                    m.predict_log_proba(&x)
                } else {
                    m.predict_proba(&x)
                }
            })
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn stages(&self, py: Python<'_>, x: X<'_>, probabilities: bool) -> PyResult<Steps> {
        let x = x.as_array().to_owned();
        py.detach(|| {
            if probabilities {
                let Model::Class(m) = &self.0 else {
                    return Err(invalid("expected a classifier"));
                };
                Ok(Steps(Box::new(m.staged_predict_proba(x).map_err(invalid)?)))
            } else {
                Ok(Steps(Box::new(
                    self.model().staged_raw_predict(x).map_err(invalid)?,
                )))
            }
        })
    }
}
