use super::{Classes, X, Y, features::Input, folds::Cv, invalid, robust::response};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, ToPyArray};
use pyo3::prelude::*;
use sklearn_rust::linear_model::{
    Ridge, RidgeCV, RidgeClassifier, RidgeClassifierCV, RidgeDecision, RidgeSelection,
};

type Grid<'py> = (Vec<f64>, bool, Option<Cv<'py>>, bool);
type Scores<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
    Option<Bound<'py, PyArray3<f64>>>,
);
type Regression<'py> = (Bound<'py, PyAny>, Scores<'py>);

fn split<T>(py: Python<'_>, fit: RidgeSelection<T>) -> (T, Scores<'_>) {
    (
        fit.model,
        (
            fit.alpha.into_pyarray(py),
            fit.best_score.into_pyarray(py),
            fit.scores.into_pyarray(py),
            fit.cv_results.map(|m| m.into_pyarray(py)),
        ),
    )
}

#[pyfunction]
pub fn ridge<'py>(
    py: Python<'py>,
    x: &Input,
    y: X<'_>,
    single: bool,
    alpha: f64,
    intercept: bool,
    w: Option<Y<'_>>,
) -> PyResult<Bound<'py, PyAny>> {
    let y = y.as_array().to_owned();
    let w = w.map(|a| a.as_array().to_owned());
    let model = py
        .detach(|| Ridge::new(alpha).solve(x.view(), y.view(), w.as_ref(), intercept))
        .map_err(invalid)?;
    response(py, model, single)
}

#[pyfunction]
pub fn ridge_cv<'py>(
    py: Python<'py>,
    x: &Input,
    y: X<'_>,
    single: bool,
    grid: Grid<'_>,
    alpha_per_target: bool,
    w: Option<Y<'_>>,
) -> PyResult<Regression<'py>> {
    let (alphas, fit_intercept, cv, store_cv_results) = grid;
    let (count, splits) = cv.as_ref().map(Cv::parts).unzip();
    let cfg = RidgeCV {
        alphas,
        fit_intercept,
        cv: count,
        store_cv_results,
        alpha_per_target,
    };
    let y = y.as_array().to_owned();
    let w = w.map(|a| a.as_array().to_owned());
    let fit = py
        .detach(|| match splits.flatten() {
            Some(rows) => cfg.solve_with_splits(x.view(), y.view(), rows, w.as_ref()),
            None => cfg.solve(x.view(), y.view(), w.as_ref()),
        })
        .map_err(invalid)?;
    let (model, scores) = split(py, fit);
    Ok((response(py, model, single)?, scores))
}

#[pyclass(frozen)]
pub struct Margins(RidgeDecision);

#[pymethods]
impl Margins {
    #[new]
    fn new(
        py: Python<'_>,
        x: &Input,
        y: Classes<'_>,
        alpha: f64,
        fit_intercept: bool,
        balanced: bool,
        w: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let cfg = RidgeClassifier {
            alpha,
            fit_intercept,
            balanced,
        };
        let y = y.as_array().to_owned();
        let w = w.map(|a| a.as_array().to_owned());
        py.detach(|| match w.as_ref() {
            Some(w) => cfg.fit_with_sample_weight(x.view(), &y, w),
            None => cfg.fit(x.view(), &y),
        })
        .map(Self)
        .map_err(invalid)
    }

    #[staticmethod]
    fn select<'py>(
        py: Python<'py>,
        x: &Input,
        y: Classes<'_>,
        grid: Grid<'_>,
        balanced: bool,
        w: Option<Y<'_>>,
    ) -> PyResult<(Self, Scores<'py>)> {
        let (alphas, fit_intercept, cv, store_cv_results) = grid;
        let (count, splits) = cv.as_ref().map(Cv::parts).unzip();
        let cfg = RidgeClassifierCV {
            alphas,
            fit_intercept,
            cv: count,
            store_cv_results,
            balanced,
        };
        let y = y.as_array().to_owned();
        let w = w.map(|a| a.as_array().to_owned());
        let fit = py
            .detach(|| match (splits.flatten(), w.as_ref()) {
                (Some(rows), w) => cfg.fit_with_splits(x.view(), &y, rows, w),
                (None, Some(w)) => cfg.fit_with_sample_weight(x.view(), &y, w),
                (None, None) => cfg.fit(x.view(), &y),
            })
            .map_err(invalid)?;
        let (model, scores) = split(py, fit);
        Ok((Self(model), scores))
    }

    fn weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.0.model.coef.to_pyarray(py)
    }
    fn intercept<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.0.model.intercept.to_pyarray(py)
    }
    fn predict<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyArray1<usize>>> {
        Ok(py
            .detach(|| self.0.predict(x.view()))
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn decision<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(py
            .detach(|| self.0.decision_function(x.view()))
            .map_err(invalid)?
            .into_pyarray(py))
    }
}
