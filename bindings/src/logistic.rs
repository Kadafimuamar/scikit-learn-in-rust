use super::{Classes, Y, features::Input, folds::Cv, invalid};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyArray5};
use pyo3::prelude::*;
use sklearn_rust::linear_model::{
    LogisticModel, LogisticRegression, LogisticRegressionCV, LogisticScore,
};

type Grid<'py> = (Vec<f64>, Vec<f64>, Cv<'py>, bool, bool);
type Solver = (bool, bool, usize, f64, bool, usize);
type Selection<'py> = (
    Logit,
    f64,
    f64,
    Bound<'py, PyArray3<f64>>,
    Bound<'py, PyArray3<usize>>,
    Option<Bound<'py, PyArray5<f64>>>,
    bool,
);

fn metric(log_loss: bool) -> LogisticScore {
    if log_loss {
        LogisticScore::NegLogLoss
    } else {
        LogisticScore::Accuracy
    }
}

#[pyclass]
pub struct Logit(LogisticModel);

#[pymethods]
impl Logit {
    #[new]
    fn new(
        py: Python<'_>,
        x: &Input,
        y: Classes<'_>,
        settings: (f64, bool, usize, f64, bool),
        weights: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let (alpha, fit_intercept, max_iter, tol, balanced) = settings;
        let cfg = LogisticRegression {
            alpha,
            fit_intercept,
            max_iter,
            tol,
            balanced,
        };
        let y = y.as_array().to_owned();
        let weights = weights.map(|v| v.as_array().to_owned());
        py.detach(|| match weights {
            Some(ref w) => cfg.fit_with_sample_weight(x.view(), &y, w),
            None => cfg.fit(x.view(), &y),
        })
        .map(Self)
        .map_err(invalid)
    }
    #[staticmethod]
    fn grid(count: usize) -> Vec<f64> {
        LogisticRegressionCV::grid(count)
    }
    #[staticmethod]
    fn select<'py>(
        py: Python<'py>,
        x: &Input,
        y: Classes<'_>,
        grid: Grid<'_>,
        solver: Solver,
        weights: Option<Y<'_>>,
    ) -> PyResult<Selection<'py>> {
        let (alphas, l1_ratios, cv, log_loss, refit) = grid;
        let (cv, splits) = cv.parts();
        let (fit_intercept, balanced, max_iter, tol, store_paths, parallel_folds) = solver;
        let cfg = LogisticRegressionCV {
            alphas,
            l1_ratios,
            cv,
            scoring: metric(log_loss),
            refit,
            fit_intercept,
            balanced,
            max_iter,
            tol,
            store_paths,
            parallel_folds,
        };
        let y = y.as_array().to_owned();
        let weights = weights.map(|v| v.as_array().to_owned());
        let fit = py
            .detach(|| match (splits, weights.as_ref()) {
                (Some(rows), w) => cfg.fit_with_splits(x.view(), &y, rows, w),
                (None, Some(w)) => cfg.fit_with_sample_weight(x.view(), &y, w),
                (None, None) => cfg.fit(x.view(), &y),
            })
            .map_err(invalid)?;
        Ok((
            Self(fit.model),
            fit.alpha,
            fit.l1_ratio,
            fit.scores.into_pyarray(py),
            fit.n_iter.into_pyarray(py),
            fit.coefs_paths.map(|p| p.into_pyarray(py)),
            fit.converged,
        ))
    }
    fn score(
        &self,
        py: Python<'_>,
        x: &Input,
        y: Classes<'_>,
        log_loss: bool,
        w: Option<Y<'_>>,
    ) -> PyResult<f64> {
        let y = y.as_array().to_owned();
        let w = w.map(|v| v.as_array().to_owned());
        py.detach(|| self.0.score(x.view(), &y, w.as_ref(), metric(log_loss)))
            .map_err(invalid)
    }
    fn weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.0.weight_matrix().clone().into_pyarray(py)
    }
    fn intercept(&self) -> Vec<f64> {
        self.0.intercept_vec().to_vec()
    }
    fn diagnostics(&self) -> (usize, bool, f64, f64) {
        (
            self.0.n_iter,
            self.0.converged,
            self.0.gradient_norm,
            self.0.loss,
        )
    }
    fn predict<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyArray1<usize>>> {
        Ok(py
            .detach(|| self.0.predict(x.view()))
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn scores<'py>(
        &self,
        py: Python<'py>,
        x: &Input,
        mode: &str,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(py
            .detach(|| match mode {
                "log" => self.0.predict_log_proba(x.view()),
                "probability" => self.0.predict_proba(x.view()),
                "decision" => self.0.decision_function(x.view()),
                _ => Err("unknown score type"),
            })
            .map_err(invalid)?
            .into_pyarray(py))
    }
}
