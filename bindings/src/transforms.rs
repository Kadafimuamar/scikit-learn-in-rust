use super::{
    X,
    features::{MissingInput, Storage, output},
    invalid,
};
use numpy::{IntoPyArray, PyArray1, PyArray2, ToPyArray};
use pyo3::prelude::*;
use sklearn_rust::{
    feature_selection::{VarianceMask, VarianceThreshold},
    impute::{
        ChainedImputation, Imputation, ImputationOrder, IterativeImputer, KNNImputer,
        MissingIndicator, NeighborImputation, SimpleImputer, Strategy,
    },
};

fn strategy(name: &str) -> PyResult<Strategy> {
    match name {
        "mean" => Ok(Strategy::Mean),
        "median" => Ok(Strategy::Median),
        _ => Err(invalid("expected 'mean' or 'median'")),
    }
}

#[pyclass]
pub struct Impute(Imputation);
#[pymethods]
impl Impute {
    #[new]
    fn new(py: Python<'_>, x: X<'_>, name: &str, keep_empty_features: bool) -> PyResult<Self> {
        let strategy = strategy(name)?;
        let x = x.as_array().to_owned();
        py.detach(|| {
            SimpleImputer {
                strategy,
                keep_empty_features,
            }
            .fit(&x)
        })
        .map(Self)
        .map_err(invalid)
    }
    fn statistics(&self) -> Vec<f64> {
        self.0.statistics().to_vec()
    }
    fn transform<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.transform(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }
}

#[pyclass]
pub struct Chain(ChainedImputation);

#[pymethods]
impl Chain {
    #[staticmethod]
    fn fit<'py>(
        py: Python<'py>,
        x: X<'_>,
        initial: &str,
        order: &str,
        settings: (usize, f64, Option<usize>, u32),
        bounds: (f64, f64),
        flags: (bool, bool, bool),
    ) -> PyResult<(Self, Bound<'py, PyArray2<f64>>)> {
        let (max_iter, tol, n_nearest_features, seed) = settings;
        let (min_value, max_value) = bounds;
        let (skip_complete, keep_empty_features, add_indicator) = flags;
        let order = match order {
            "ascending" => ImputationOrder::Ascending,
            "descending" => ImputationOrder::Descending,
            "roman" => ImputationOrder::LeftToRight,
            "arabic" => ImputationOrder::RightToLeft,
            "random" => ImputationOrder::Random,
            _ => return Err(invalid("unknown imputation order")),
        };
        let cfg = IterativeImputer {
            initial_strategy: strategy(initial)?,
            max_iter,
            tol,
            n_nearest_features,
            seed,
            min_value,
            max_value,
            skip_complete,
            keep_empty_features,
            add_indicator,
            order,
        };
        let x = x.as_array().to_owned();
        let (model, filled) = py.detach(|| cfg.fit_transform(&x)).map_err(invalid)?;
        Ok((Self(model), filled.into_pyarray(py)))
    }
    fn diagnostics(&self) -> (usize, bool, usize, Vec<f64>) {
        (
            self.0.n_iter,
            self.0.converged,
            self.0.sequence().len(),
            self.0.initial_statistics().to_vec(),
        )
    }
    fn steps(&self) -> Vec<(usize, Vec<usize>, super::Linear)> {
        self.0
            .sequence()
            .iter()
            .map(|s| {
                (
                    s.feature,
                    s.predictors.clone(),
                    super::Linear(s.model.clone()),
                )
            })
            .collect()
    }
    fn transform<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.transform(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }
}

#[pyclass]
pub struct NeighborFill(NeighborImputation);

#[pymethods]
impl NeighborFill {
    #[new]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        n_neighbors: usize,
        weights: &str,
        keep_empty_features: bool,
        add_indicator: bool,
    ) -> PyResult<Self> {
        let cfg = KNNImputer {
            n_neighbors,
            weights: super::neighbors::weighting(weights)?,
            keep_empty_features,
            add_indicator,
        };
        let x = x.as_array().to_owned();
        py.detach(|| cfg.fit_owned(x)).map(Self).map_err(invalid)
    }
    fn transform<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.transform(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }
}

#[pyclass]
pub struct Indicator(MissingIndicator);

#[pymethods]
impl Indicator {
    #[new]
    fn new(py: Python<'_>, x: X<'_>, all: bool, strict: bool) -> PyResult<Self> {
        let x = x.as_array().to_owned();
        py.detach(|| MissingIndicator::fit_with_options(&x, all, strict))
            .map(Self)
            .map_err(invalid)
    }
    fn features(&self) -> Vec<usize> {
        self.0.features().to_vec()
    }
    fn transform<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray2<bool>>> {
        let x = x.as_array().to_owned();
        let flags = py
            .detach(|| self.0.transform(&x).map(|z| z.mapv(|v| v != 0.)))
            .map_err(invalid)?;
        Ok(flags.into_pyarray(py))
    }
}

#[pyclass]
pub struct Variance(VarianceMask);
#[pymethods]
impl Variance {
    #[new]
    fn new(py: Python<'_>, x: &MissingInput, threshold: f64) -> PyResult<Self> {
        let rule = VarianceThreshold(threshold);
        py.detach(|| match &x.0 {
            Storage::Dense(x) => rule.fit(x),
            Storage::Sparse(x) => rule.fit_sparse(x),
        })
        .map(Self)
        .map_err(invalid)
    }
    fn variances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.0.variances().to_pyarray(py)
    }
    fn indices<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<usize>> {
        self.0.indices().to_pyarray(py)
    }
    fn transform<'py>(
        &self,
        py: Python<'py>,
        x: &MissingInput,
        inverse: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        match &x.0 {
            Storage::Dense(x) => {
                let z = py
                    .detach(|| {
                        if inverse {
                            self.0.inverse_transform(x)
                        } else {
                            self.0.transform(x)
                        }
                    })
                    .map_err(invalid)?;
                Ok(z.into_pyarray(py).into_any())
            }
            Storage::Sparse(x) => {
                let z = py
                    .detach(|| {
                        if inverse {
                            self.0.inverse_transform_sparse(x)
                        } else {
                            self.0.transform_sparse(x)
                        }
                    })
                    .map_err(invalid)?;
                output(py, z, true)
            }
        }
    }
}
use sklearn_rust::preprocessing::{
    Binarizer, MaxAbsScaler, MinMaxScaler, Norm, Normalizer, RobustScaler,
};

#[pyfunction]
pub fn row_transform<'py>(
    py: Python<'py>,
    x: X<'_>,
    mode: &str,
    threshold: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mut x = x.as_array().to_owned();
    py.detach(|| match mode {
        "binary" => Binarizer(threshold).transform_inplace(&mut x),
        "l1" => Normalizer(Norm::L1).transform_inplace(&mut x),
        "l2" => Normalizer(Norm::L2).transform_inplace(&mut x),
        "max" => Normalizer(Norm::Max).transform_inplace(&mut x),
        _ => Err("invalid norm"),
    })
    .map_err(invalid)?;
    Ok(x.into_pyarray(py))
}

#[pyclass]
pub struct Scaler(Kind);

enum Kind {
    Range(MinMaxScaler),
    MaxAbs(MaxAbsScaler),
    Robust(RobustScaler),
}

#[pymethods]
impl Scaler {
    #[new]
    fn new(py: Python<'_>, x: X<'_>, kind: &str) -> PyResult<Self> {
        let x = x.as_array().to_owned();
        py.detach(|| match kind {
            "range" => MinMaxScaler::fit(&x).map(Kind::Range),
            "max_abs" => MaxAbsScaler::fit(&x).map(Kind::MaxAbs),
            "robust" => RobustScaler::fit(&x).map(Kind::Robust),
            _ => Err("unknown scaler"),
        })
        .map(Self)
        .map_err(invalid)
    }

    fn update(&mut self, py: Python<'_>, x: X<'_>) -> PyResult<()> {
        let x = x.as_array().to_owned();
        py.detach(|| match &mut self.0 {
            Kind::Range(m) => m.partial_fit(&x),
            Kind::MaxAbs(m) => m.partial_fit(&x),
            Kind::Robust(_) => Err("robust scaling requires a complete training set"),
        })
        .map_err(invalid)
    }

    fn stats(&self) -> Vec<Vec<f64>> {
        match &self.0 {
            Kind::Range(m) => vec![
                m.data_min().to_vec(),
                m.data_max().to_vec(),
                m.scale().to_vec(),
            ],
            Kind::MaxAbs(m) => vec![m.max_abs().to_vec(), m.scale().to_vec()],
            Kind::Robust(m) => vec![m.center().to_vec(), m.scale().to_vec()],
        }
    }

    fn transform<'py>(
        &self,
        py: Python<'py>,
        x: X<'_>,
        inverse: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| match (&self.0, inverse) {
                (Kind::Range(m), false) => m.transform(&x),
                (Kind::Range(m), true) => m.inverse_transform(&x),
                (Kind::MaxAbs(m), false) => m.transform(&x),
                (Kind::MaxAbs(m), true) => m.inverse_transform(&x),
                (Kind::Robust(m), false) => m.transform(&x),
                (Kind::Robust(m), true) => m.inverse_transform(&x),
            })
            .map_err(invalid)?
            .into_pyarray(py))
    }
}
