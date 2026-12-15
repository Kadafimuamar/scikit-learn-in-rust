//! Sparse regression paths. Keep the least-angle knots compressed until
//! the caller actually asks for a features × steps coefficient array.
use super::{Linear, Y, features::Input, folds::Cv, invalid};
use numpy::{IntoPyArray, PyArray1, PyArray2, ToPyArray};
use pyo3::prelude::*;
use sklearn_rust::linear_model::{
    LarsCV, LarsOptions, LarsPath, LassoLarsCV, LassoLarsIC, OrthogonalMatchingPursuit,
    OrthogonalMatchingPursuitCV,
};

type Array<'py> = Bound<'py, PyArray1<f64>>;
type Grid<'py> = Bound<'py, PyArray2<f64>>;

#[pyfunction]
pub fn pursuit<'py>(
    py: Python<'py>,
    x: &Input,
    y: Y<'_>,
    settings: (Option<usize>, Option<f64>, bool),
    path: bool,
) -> PyResult<(Linear, usize, Option<Grid<'py>>)> {
    let (n_nonzero_coefs, tol, fit_intercept) = settings;
    let cfg = OrthogonalMatchingPursuit {
        n_nonzero_coefs,
        tol,
        fit_intercept,
    };
    let y = y.as_array().to_owned();
    let (fit, coefs) = py
        .detach(|| {
            if path {
                cfg.path(x.view(), &y).map(|p| {
                    let grid = p.coefficients();
                    (p.fit, Some(grid))
                })
            } else {
                cfg.fit(x.view(), &y).map(|m| (m, None))
            }
        })
        .map_err(invalid)?;
    Ok((
        Linear(fit.model),
        fit.active.len(),
        coefs.map(|m| m.into_pyarray(py)),
    ))
}

#[pyfunction]
pub fn pursuit_cv<'py>(
    py: Python<'py>,
    x: &Input,
    y: Y<'_>,
    cv: Cv<'_>,
    intercept: bool,
    steps: Option<usize>,
) -> PyResult<(Linear, usize, usize, Grid<'py>)> {
    let y = y.as_array().to_owned();
    let (cv, splits) = cv.parts();
    let cfg = OrthogonalMatchingPursuitCV { cv };
    let fit = py
        .detach(|| match splits {
            Some(rows) => cfg.select_with_splits(x.view(), &y, rows, steps, intercept),
            None => cfg.select(x.view(), &y, steps, intercept),
        })
        .map_err(invalid)?;
    Ok((
        Linear(fit.fit.model),
        fit.fit.active.len(),
        fit.n_nonzero_coefs,
        fit.mse_path.into_pyarray(py),
    ))
}

type Options = (bool, usize, bool);

fn options((fit_intercept, max_iter, positive): Options) -> LarsOptions {
    LarsOptions {
        fit_intercept,
        max_iter,
        positive,
    }
}

#[pyclass(frozen)]
pub struct Angle(LarsPath);

#[pymethods]
impl Angle {
    #[new]
    fn new(
        py: Python<'_>,
        x: &Input,
        y: Y<'_>,
        settings: Options,
        lasso: bool,
        alpha: f64,
    ) -> PyResult<Self> {
        let y = y.as_array().to_owned();
        py.detach(|| options(settings).path(x.view(), &y, lasso, alpha))
            .map(Self)
            .map_err(invalid)
    }

    #[staticmethod]
    fn select<'py>(
        py: Python<'py>,
        x: &Input,
        y: Y<'_>,
        settings: Options,
        lasso: bool,
        cv: Cv<'_>,
        limit: usize,
    ) -> PyResult<(Self, f64, Array<'py>, Grid<'py>)> {
        let y = y.as_array().to_owned();
        let opts = options(settings);
        let (cv, splits) = cv.parts();
        let fit = py
            .detach(|| {
                if lasso {
                    let cfg = LassoLarsCV { cv, alphas: vec![] };
                    match splits {
                        Some(rows) => cfg.select_with_splits(x.view(), &y, rows, opts, limit),
                        None => cfg.select(x.view(), &y, opts, limit),
                    }
                } else {
                    let cfg = LarsCV { cv };
                    match splits {
                        Some(rows) => cfg.select_with_splits(x.view(), &y, rows, opts, limit),
                        None => cfg.select(x.view(), &y, opts, limit),
                    }
                }
            })
            .map_err(invalid)?;
        Ok((
            Self(fit.path),
            fit.alpha,
            fit.cv_alphas.into_pyarray(py),
            fit.mse_path.into_pyarray(py),
        ))
    }

    fn parameters<'py>(&self, py: Python<'py>) -> (Array<'py>, f64) {
        (self.0.coef.to_pyarray(py), self.0.intercept)
    }

    fn knots<'py>(&self, py: Python<'py>) -> (Array<'py>, Vec<usize>) {
        (self.0.alphas.to_pyarray(py), self.0.active().to_vec())
    }

    fn coefficients<'py>(&self, py: Python<'py>) -> Grid<'py> {
        py.detach(|| self.0.coefficients()).into_pyarray(py)
    }

    fn predict<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Array<'py>> {
        Ok(py
            .detach(|| self.0.predict(x.view()))
            .map_err(invalid)?
            .into_pyarray(py))
    }
}

type Criterion<'py> = (Linear, f64, Array<'py>, Array<'py>, f64, usize);

#[pyfunction]
pub fn angle_ic<'py>(
    py: Python<'py>,
    x: &Input,
    y: Y<'_>,
    settings: Options,
    bic: bool,
    noise: Option<f64>,
) -> PyResult<Criterion<'py>> {
    let y = y.as_array().to_owned();
    if noise == Some(0.) {
        return Err(invalid("noise_variance must be positive"));
    }
    let cfg = LassoLarsIC {
        alphas: vec![],
        bic,
        noise_variance: noise.unwrap_or(0.),
    };
    let fit = py
        .detach(|| cfg.select(x.view(), &y, options(settings)))
        .map_err(invalid)?;
    Ok((
        Linear(fit.model),
        fit.alpha,
        fit.alphas.into_pyarray(py),
        fit.criterion.into_pyarray(py),
        fit.noise_variance,
        fit.n_iter,
    ))
}
