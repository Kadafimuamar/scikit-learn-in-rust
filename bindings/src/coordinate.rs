use super::{Linear, X, Y, features::Input, folds::Cv, invalid};
use numpy::{IntoPyArray, PyArray1, PyArray2, ToPyArray};
use pyo3::prelude::*;
use sklearn_rust::linear_model::{
    AlphaGrid, ElasticNetCV, MultiTaskElasticNet, MultiTaskElasticNetCV, MultiTaskFit, PathOptions,
};

#[pyclass(frozen)]
pub struct Joint(MultiTaskFit);

type Parameters<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>);
type Diagnostics<T> = (T, usize, f64, bool);

fn joint(fit: MultiTaskFit) -> Diagnostics<Joint> {
    let (n, gap, ok) = (fit.n_iter, fit.dual_gap, fit.converged);
    (Joint(fit), n, gap, ok)
}

#[pymethods]
impl Joint {
    #[staticmethod]
    fn coordinate(
        py: Python<'_>,
        x: &Input,
        y: X<'_>,
        settings: (f64, f64, bool, usize, f64),
        weights: Option<Y<'_>>,
    ) -> PyResult<Diagnostics<Self>> {
        let (alpha, ratio, intercept, steps, tol) = settings;
        let cfg = MultiTaskElasticNet::new()
            .with_alpha(alpha)
            .with_l1_ratio(ratio)
            .with_fit_intercept(intercept)
            .with_max_iter(steps)
            .with_tol(tol);
        let y = y.as_array().to_owned();
        let w = weights.map(|w| w.as_array().to_owned());
        py.detach(|| match w {
            Some(w) => cfg.fit_with_sample_weight(x.view(), &y, &w),
            None => cfg.fit(x.view(), &y),
        })
        .map(joint)
        .map_err(invalid)
    }

    fn parameters<'py>(&self, py: Python<'py>) -> Parameters<'py> {
        (self.0.coef.to_pyarray(py), self.0.intercept.to_pyarray(py))
    }

    fn predict<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(py
            .detach(|| self.0.predict(x.view()))
            .map_err(invalid)?
            .into_pyarray(py))
    }
}

type Grid = (Vec<f64>, Option<Vec<f64>>, usize, f64);
type Settings<'py> = (Cv<'py>, usize, bool, usize, f64, bool);
type Selection<'py> = (
    Bound<'py, PyAny>,
    f64,
    f64,
    Vec<Bound<'py, PyArray1<f64>>>,
    Vec<Bound<'py, PyArray2<f64>>>,
);

#[pyfunction]
pub fn coordinate_path<'py>(
    py: Python<'py>,
    x: &Input,
    y: &Bound<'py, PyAny>,
    grid: Grid,
    settings: Settings<'_>,
    weights: Option<Y<'_>>,
) -> PyResult<Selection<'py>> {
    let (l1_ratios, fixed, count, eps) = grid;
    let (cv, parallel_folds, fit_intercept, max_iter, tol, positive) = settings;
    let (cv, splits) = cv.parts();
    let alphas = fixed.map_or(AlphaGrid::Geometric { count, eps }, AlphaGrid::Fixed);
    let options = PathOptions {
        alphas,
        cv,
        parallel_folds,
        fit_intercept,
        max_iter,
        tol,
    };
    let w = weights.map(|w| w.as_array().to_owned());
    let (fit, alpha, ratio, paths) = if let Ok(y) = y.extract::<Y<'_>>() {
        let y = y.as_array().to_owned();
        let cfg = ElasticNetCV {
            options,
            l1_ratios,
            positive,
        };
        let result = py
            .detach(|| match (splits, w.as_ref()) {
                (Some(rows), w) => cfg.fit_with_splits(x.view(), &y, rows, w),
                (None, Some(w)) => cfg.fit_with_sample_weight(x.view(), &y, w),
                (None, None) => cfg.fit(x.view(), &y),
            })
            .map_err(invalid)?;
        let m = result.fit;
        let fit = (Linear(m.model), m.n_iter, m.dual_gap, m.converged);
        (
            fit.into_pyobject(py)?.into_any(),
            result.alpha,
            result.l1_ratio,
            result.paths,
        )
    } else {
        if positive {
            return Err(invalid("positive constraints require a single target"));
        }
        let y = y.extract::<X<'_>>()?.as_array().to_owned();
        let cfg = MultiTaskElasticNetCV { options, l1_ratios };
        let result = py
            .detach(|| match (splits, w.as_ref()) {
                (Some(rows), w) => cfg.fit_with_splits(x.view(), &y, rows, w),
                (None, Some(w)) => cfg.fit_with_sample_weight(x.view(), &y, w),
                (None, None) => cfg.fit(x.view(), &y),
            })
            .map_err(invalid)?;
        (
            joint(result.fit).into_pyobject(py)?.into_any(),
            result.alpha,
            result.l1_ratio,
            result.paths,
        )
    };
    let (grids, scores) = paths
        .into_iter()
        .map(|p| (p.alphas.into_pyarray(py), p.mse.into_pyarray(py)))
        .unzip();
    Ok((fit, alpha, ratio, grids, scores))
}
