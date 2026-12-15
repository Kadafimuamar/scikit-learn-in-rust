use super::{Classes, X, features::Input, invalid};
use numpy::{IntoPyArray, PyArray2};
use pyo3::prelude::*;
use sklearn_rust::naive_bayes::{
    BernoulliNB, CategoricalModel, CategoricalNB, ComplementNB, DiscreteModel, DiscreteOptions,
    MultinomialNB,
};

type CategorySettings = (f64, bool, Vec<usize>);
fn categories((alpha, fit_prior, min_categories): CategorySettings) -> CategoricalNB {
    CategoricalNB {
        alpha,
        fit_prior,
        min_categories,
    }
}

#[pyclass]
pub struct Categories(CategoricalModel);

#[pymethods]
impl Categories {
    #[new]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        y: Classes<'_>,
        n_classes: usize,
        settings: CategorySettings,
    ) -> PyResult<Self> {
        let cfg = categories(settings);
        let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
        let labels: Vec<_> = (0..n_classes).collect();
        py.detach(|| cfg.fit_with_classes(&x, &y, &labels))
            .map(Self)
            .map_err(invalid)
    }
    fn update(
        &mut self,
        py: Python<'_>,
        x: X<'_>,
        y: Classes<'_>,
        settings: CategorySettings,
    ) -> PyResult<()> {
        let (x, y) = (x.as_array().to_owned(), y.as_array().to_owned());
        py.detach(|| self.0.partial_fit_with_config(&x, &y, categories(settings)))
            .map_err(invalid)
    }
    fn class_count(&self) -> Vec<f64> {
        self.0.class_count().to_vec()
    }
    fn class_log_prior(&self) -> Vec<f64> {
        self.0.class_log_prior().to_vec()
    }
    fn n_categories(&self) -> Vec<usize> {
        self.0.batch_categories().to_vec()
    }
    fn probabilities<'py>(
        &self,
        py: Python<'py>,
        x: X<'_>,
        log: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| {
                if log {
                    self.0.predict_log_proba(&x)
                } else {
                    self.0.predict_proba(&x)
                }
            })
            .map_err(invalid)?
            .into_pyarray(py))
    }
}

type Settings<'a> = (&'a str, f64, bool, Option<f64>, bool);
fn discrete((kind, alpha, fit_prior, binarize, norm): Settings<'_>) -> PyResult<DiscreteOptions> {
    Ok(match kind {
        "binary" => BernoulliNB {
            alpha,
            binarize,
            fit_prior,
        }
        .into(),
        "counts" => MultinomialNB { alpha, fit_prior }.into(),
        "complement" => ComplementNB { alpha, norm }.into(),
        _ => return Err(invalid("unknown likelihood")),
    })
}

#[pyclass]
pub struct Discrete(DiscreteModel);

#[pymethods]
impl Discrete {
    #[new]
    fn new(
        py: Python<'_>,
        x: &Input,
        y: Classes<'_>,
        n_classes: usize,
        settings: Settings<'_>,
    ) -> PyResult<Self> {
        let cfg = discrete(settings)?;
        let labels: Vec<_> = (0..n_classes).collect();
        let y = y.as_array().to_owned();
        py.detach(|| cfg.fit_with_classes(x.view(), &y, &labels))
            .map(Self)
            .map_err(invalid)
    }
    fn update(
        &mut self,
        py: Python<'_>,
        x: &Input,
        y: Classes<'_>,
        settings: Settings<'_>,
    ) -> PyResult<()> {
        let cfg = discrete(settings)?;
        let y = y.as_array().to_owned();
        py.detach(|| self.0.partial_fit_with_config(x.view(), &y, cfg))
            .map_err(invalid)
    }
    fn class_count(&self) -> Vec<f64> {
        self.0.class_count().to_vec()
    }
    fn class_log_prior(&self) -> Vec<f64> {
        self.0.class_log_prior().to_vec()
    }
    fn feature_count<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.0.feature_count().clone().into_pyarray(py)
    }
    fn feature_log_prob<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.0.feature_log_prob().clone().into_pyarray(py)
    }
    fn probabilities<'py>(
        &self,
        py: Python<'py>,
        x: &Input,
        log: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(py
            .detach(|| {
                if log {
                    self.0.predict_log_proba(x.view())
                } else {
                    self.0.predict_proba(x.view())
                }
            })
            .map_err(invalid)?
            .into_pyarray(py))
    }
}
