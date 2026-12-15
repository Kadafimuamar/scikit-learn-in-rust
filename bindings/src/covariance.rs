use super::{X, folds::Cv, invalid};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use sklearn_rust::covariance::{
    AlphaGrid, CovarianceStats, EllipticEnvelope, ErrorNorm, FittedCovariance, GraphicalFit,
    GraphicalLasso, GraphicalLassoCV, MinCovDet, Shrinkage,
};

#[pyclass(frozen)]
pub struct Moments(CovarianceStats);

#[pymethods]
impl Moments {
    #[new]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        centered: bool,
        block_size: usize,
        previous: Option<&Self>,
    ) -> PyResult<Self> {
        let x = x.as_array().to_owned();
        py.detach(|| {
            let mut stats = CovarianceStats::from_blocks(&x, centered, block_size)?;
            if let Some(old) = previous {
                stats.merge(&old.0)?;
            }
            Ok::<_, sklearn_rust::Error>(Self(stats))
        })
        .map_err(invalid)
    }

    fn count(&self) -> usize {
        self.0.n_samples()
    }

    fn estimate(
        &self,
        py: Python<'_>,
        method: &str,
        shrinkage: f64,
        store: bool,
    ) -> PyResult<Covariance> {
        let method = match method {
            "fixed" => Shrinkage::Fixed(shrinkage),
            "lw" => Shrinkage::LedoitWolf,
            "oas" => Shrinkage::Oracle,
            _ => return Err(invalid("invalid shrinkage method")),
        };
        py.detach(|| self.0.estimate(method, store))
            .map(Covariance)
            .map_err(invalid)
    }
}

#[pyclass(frozen)]
pub struct Covariance(FittedCovariance);

type RobustResult<'py> = (
    Covariance,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<f64>>,
    Option<f64>,
);

type GraphResult = (Covariance, Vec<(f64, f64)>, usize, bool);
type GraphOptions = (f64, f64, usize, bool);
type Selection<'py> = (
    GraphResult,
    f64,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
);

fn solver(alpha: f64, (tol, enet_tol, max_iter, assume_centered): GraphOptions) -> GraphicalLasso {
    GraphicalLasso {
        alpha,
        tol,
        enet_tol,
        max_iter,
        assume_centered,
    }
}

fn diagnostics(fit: GraphicalFit) -> GraphResult {
    (Covariance(fit.model), fit.costs, fit.n_iter, fit.converged)
}

#[pymethods]
impl Covariance {
    #[staticmethod]
    fn robust<'py>(
        py: Python<'py>,
        x: X<'_>,
        settings: (bool, bool, u32),
        support_fraction: Option<f64>,
        contamination: Option<f64>,
    ) -> PyResult<RobustResult<'py>> {
        let x = x.as_array().to_owned();
        let (assume_centered, store_precision, random_state) = settings;
        let estimator = MinCovDet {
            support_fraction,
            assume_centered,
            store_precision,
            random_state,
        };
        let (fit, offset) = py
            .detach(|| match contamination {
                Some(contamination) => EllipticEnvelope {
                    contamination,
                    estimator,
                }
                .fit(&x)
                .map(|m| (m.fit, Some(m.offset))),
                None => estimator.fit(&x).map(|m| (m, None)),
            })
            .map_err(invalid)?;
        Ok((
            Self(fit.model),
            fit.raw_location.into_pyarray(py),
            fit.raw_covariance.into_pyarray(py),
            fit.raw_support.into_pyarray(py),
            fit.support.into_pyarray(py),
            fit.dist.into_pyarray(py),
            offset,
        ))
    }
    #[staticmethod]
    fn graphical(
        py: Python<'_>,
        x: X<'_>,
        alpha: f64,
        precomputed: bool,
        options: GraphOptions,
    ) -> PyResult<GraphResult> {
        let x = x.as_array().to_owned();
        let cfg = solver(alpha, options);
        py.detach(|| {
            if precomputed {
                cfg.fit_covariance(&x)
            } else {
                cfg.fit(&x)
            }
        })
        .map(diagnostics)
        .map_err(invalid)
    }
    #[staticmethod]
    fn graphical_cv<'py>(
        py: Python<'py>,
        x: X<'_>,
        options: GraphOptions,
        cv: Cv<'_>,
        count: usize,
        rounds: usize,
        fixed: Option<Vec<f64>>,
    ) -> PyResult<Selection<'py>> {
        let x = x.as_array().to_owned();
        let alphas = fixed.map_or(AlphaGrid::Refine { count, rounds }, AlphaGrid::Fixed);
        let (cv, splits) = cv.parts();
        let cfg = GraphicalLassoCV {
            cv,
            alphas,
            solver: solver(0., options),
        };
        let fit = py
            .detach(|| match splits {
                Some(rows) => cfg.fit_with_splits(&x, rows),
                None => cfg.fit(&x),
            })
            .map_err(invalid)?;
        Ok((
            diagnostics(fit.fit),
            fit.alpha,
            fit.alphas.into_pyarray(py),
            fit.scores.into_pyarray(py),
        ))
    }
    fn location<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.0.location().clone().into_pyarray(py)
    }
    fn covariance<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.0.covariance().clone().into_pyarray(py)
    }
    fn precision<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(py
            .detach(|| self.0.get_precision())
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn shrinkage(&self) -> f64 {
        self.0.shrinkage()
    }
    fn mahalanobis<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.mahalanobis(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }
    fn score(&self, py: Python<'_>, x: X<'_>) -> PyResult<f64> {
        let x = x.as_array().to_owned();
        py.detach(|| self.0.score(&x)).map_err(invalid)
    }
    fn error_norm(
        &self,
        py: Python<'_>,
        x: X<'_>,
        norm: &str,
        scaling: bool,
        squared: bool,
    ) -> PyResult<f64> {
        let norm = match norm {
            "frobenius" => ErrorNorm::Frobenius,
            "spectral" => ErrorNorm::Spectral,
            _ => return Err(invalid("expected 'frobenius' or 'spectral'")),
        };
        let x = x.as_array().to_owned();
        py.detach(|| self.0.error_norm(&x, norm, scaling, squared))
            .map_err(invalid)
    }
}
