use super::{
    X, Y,
    features::{Input, output},
    invalid,
};
use numpy::{IntoPyArray, PyArray1, PyArray2, ToPyArray};
use pyo3::prelude::*;
use sklearn_rust::{
    Matrix,
    csr::Features,
    preprocessing::{
        BinMap, BinStrategy, KBinsDiscretizer, PolynomialFeatures, PolynomialMap, QuantileMethod,
        SplineExtrapolation, SplineKnots, SplineMap, SplineTransformer,
    },
};

#[pyclass(frozen)]
pub struct Expansion(Plan);

enum Plan {
    Bins(BinMap, bool),
    Splines(SplineMap),
}

fn dense(x: &Input) -> PyResult<&Matrix> {
    match x.view() {
        Features::Dense(x) => Ok(x),
        _ => Err(invalid("expected dense observations")),
    }
}

#[pymethods]
impl Expansion {
    #[staticmethod]
    fn bins(
        py: Python<'_>,
        x: &Input,
        counts: Vec<usize>,
        settings: (&str, &str, bool, Option<usize>, u32),
        weight: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let (strategy, method, ordinal, subsample, seed) = settings;
        let strategy = match strategy {
            "uniform" => BinStrategy::Uniform,
            "quantile" => BinStrategy::Quantile,
            "kmeans" => BinStrategy::KMeans,
            _ => return Err(invalid("unknown discretization strategy")),
        };
        let quantile_method = match method {
            "inverted_cdf" => QuantileMethod::InvertedCdf,
            "averaged_inverted_cdf" => QuantileMethod::AveragedInvertedCdf,
            "closest_observation" => QuantileMethod::ClosestObservation,
            "interpolated_inverted_cdf" => QuantileMethod::InterpolatedInvertedCdf,
            "hazen" => QuantileMethod::Hazen,
            "weibull" => QuantileMethod::Weibull,
            "linear" => QuantileMethod::Linear,
            "median_unbiased" => QuantileMethod::MedianUnbiased,
            "normal_unbiased" => QuantileMethod::NormalUnbiased,
            _ => return Err(invalid("unknown quantile method")),
        };
        let cfg = KBinsDiscretizer {
            strategy,
            quantile_method,
            subsample,
            seed,
            ..Default::default()
        };
        let x = dense(x)?;
        let w = weight.map(|w| w.as_array().to_owned());
        py.detach(|| cfg.fit_with_options(x, w.as_ref(), Some(&counts)))
            .map(|m| Self(Plan::Bins(m, ordinal)))
            .map_err(invalid)
    }

    #[staticmethod]
    fn splines(
        py: Python<'_>,
        x: &Input,
        settings: (usize, usize, &str, &str, bool, bool),
        knots: Option<X<'_>>,
        weight: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let (n_knots, degree, spacing, extrap, include_bias, missing_zeros) = settings;
        let knots = match (spacing, knots) {
            ("uniform", None) => SplineKnots::Uniform,
            ("quantile", None) => SplineKnots::Quantile,
            ("explicit", Some(t)) => SplineKnots::Explicit(t.as_array().to_owned()),
            _ => return Err(invalid("unknown spline knot placement")),
        };
        let extrapolation = match extrap {
            "constant" => SplineExtrapolation::Constant,
            "linear" => SplineExtrapolation::Linear,
            "continue" => SplineExtrapolation::Continue,
            "periodic" => SplineExtrapolation::Periodic,
            "error" => SplineExtrapolation::Error,
            _ => return Err(invalid("unknown spline extrapolation")),
        };
        let cfg = SplineTransformer {
            n_knots,
            degree,
            knots,
            extrapolation,
            include_bias,
            missing_zeros,
        };
        let x = dense(x)?;
        let w = weight.map(|w| w.as_array().to_owned());
        py.detach(|| match &w {
            Some(w) => cfg.fit_with_sample_weight(x, w),
            None => cfg.fit(x),
        })
        .map(Plan::Splines)
        .map(Self)
        .map_err(invalid)
    }

    fn grids<'py>(&self, py: Python<'py>) -> Vec<Bound<'py, PyArray1<f64>>> {
        let grids = match &self.0 {
            Plan::Bins(m, _) => m.bin_edges(),
            Plan::Splines(m) => m.knots(),
        };
        grids.iter().map(|v| v.as_slice().to_pyarray(py)).collect()
    }

    fn width(&self) -> usize {
        match &self.0 {
            Plan::Bins(m, true) => m.bin_edges().len(),
            Plan::Bins(m, false) => m.n_features_out(),
            Plan::Splines(m) => m.n_features_out(),
        }
    }

    fn transform<'py>(
        &self,
        py: Python<'py>,
        x: &Input,
        sparse: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let x = dense(x)?;
        if sparse {
            let z = py
                .detach(|| match &self.0 {
                    Plan::Bins(m, _) => m.transform_sparse(x),
                    Plan::Splines(m) => m.transform_sparse(x),
                })
                .map_err(invalid)?;
            return output(py, z, true);
        }
        let z = py
            .detach(|| match &self.0 {
                Plan::Bins(m, true) => m.transform(x),
                Plan::Bins(m, false) => m.transform_one_hot(x),
                Plan::Splines(m) => m.transform(x),
            })
            .map_err(invalid)?;
        Ok(z.into_pyarray(py).into_any())
    }

    fn inverse<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyAny>> {
        let z = match &self.0 {
            Plan::Bins(m, true) => {
                let x = dense(x)?;
                py.detach(|| m.inverse_transform(x))
            }
            Plan::Bins(m, false) => py.detach(|| m.inverse_one_hot(x.view())),
            Plan::Splines(_) => return Err(invalid("expected a bin map")),
        }
        .map_err(invalid)?;
        Ok(z.into_pyarray(py).into_any())
    }
}

#[pyclass(frozen)]
pub struct Poly(PolynomialMap);

#[pymethods]
impl Poly {
    #[new]
    fn new(
        py: Python<'_>,
        x: &Input,
        degree: usize,
        min_degree: usize,
        interaction_only: bool,
        include_bias: bool,
    ) -> PyResult<Self> {
        let cfg = PolynomialFeatures {
            degree,
            min_degree,
            interaction_only,
            include_bias,
        };
        py.detach(|| cfg.fit(x.view())).map(Self).map_err(invalid)
    }

    fn n_features_out(&self) -> usize {
        self.0.n_features_out()
    }

    fn powers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<usize>>> {
        Ok(py
            .detach(|| self.0.powers())
            .map_err(invalid)?
            .into_pyarray(py))
    }

    fn transform<'py>(&self, py: Python<'py>, x: &Input) -> PyResult<Bound<'py, PyAny>> {
        match x.view() {
            Features::Sparse(s) => {
                let z = py.detach(|| self.0.transform_sparse(s)).map_err(invalid)?;
                output(py, z, true)
            }
            Features::Dense(d) => {
                let z = py.detach(|| self.0.transform(d)).map_err(invalid)?;
                Ok(z.into_pyarray(py).into_any())
            }
        }
    }
}
