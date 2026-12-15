use super::{Classes, X, Y, invalid};
use ferrolearn_core::{Fit, Predict, Transform};
use ferrolearn_tree::{
    AdaBoostAlgorithm, AdaBoostClassifier, AdaBoostLoss, AdaBoostRegressor, BaggingClassifier,
    BaggingRegressor, FittedAdaBoostClassifier, FittedAdaBoostRegressor, FittedBaggingClassifier,
    FittedBaggingRegressor, FittedIsolationForest, FittedRandomTreesEmbedding, IsolationForest,
    RandomTreesEmbedding,
};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::{exceptions::PyValueError, prelude::*};

fn ferro<E: std::fmt::Display>(e: E) -> PyErr {
    PyValueError::new_err(e.to_string())
}

#[pyclass(frozen)]
pub struct FerroIsolationForest(FittedIsolationForest<f64>);

#[pymethods]
impl FerroIsolationForest {
    #[new]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        n_estimators: usize,
        max_samples: Option<usize>,
        contamination: Option<f64>,
        seed: u64,
    ) -> PyResult<Self> {
        let x = x.as_array().to_owned();
        py.detach(|| {
            let mut m = IsolationForest::new()
                .with_n_estimators(n_estimators)
                .with_random_state(seed);
            if let Some(ms) = max_samples {
                m = m.with_max_samples(ms);
            }
            m = match contamination {
                Some(c) => m.with_contamination(c),
                None => m.with_contamination_auto(),
            };
            m.fit(&x, &())
        })
        .map(Self)
        .map_err(ferro)
    }

    fn predict<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<isize>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.predict(&x))
            .map_err(ferro)?
            .into_pyarray(py))
    }

    fn decision_function<'py>(
        &self,
        py: Python<'py>,
        x: X<'_>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.decision_function(&x))
            .map_err(ferro)?
            .into_pyarray(py))
    }

    fn score_samples<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.score_samples(&x))
            .map_err(ferro)?
            .into_pyarray(py))
    }

    #[getter]
    fn offset(&self) -> f64 {
        self.0.offset()
    }
}

#[pyclass(frozen)]
pub struct FerroRandomTreesEmbedding(FittedRandomTreesEmbedding<f64>);

#[pymethods]
impl FerroRandomTreesEmbedding {
    #[new]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        n_estimators: usize,
        max_depth: Option<usize>,
        min_samples_split: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let x = x.as_array().to_owned();
        py.detach(|| {
            RandomTreesEmbedding::new()
                .with_n_estimators(n_estimators)
                .with_max_depth(max_depth)
                .with_min_samples_split(min_samples_split)
                .with_random_state(seed)
                .fit(&x, &())
        })
        .map(Self)
        .map_err(ferro)
    }

    fn transform<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.transform(&x))
            .map_err(ferro)?
            .into_pyarray(py))
    }

    #[getter]
    fn n_output_features(&self) -> usize {
        self.0.n_output_features()
    }
}

#[pyclass(frozen)]
pub struct FerroAdaBoostClassifier(FittedAdaBoostClassifier<f64>);

#[pymethods]
impl FerroAdaBoostClassifier {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        y: Classes<'_>,
        n_estimators: usize,
        learning_rate: f64,
        algorithm: &str,
        seed: u64,
    ) -> PyResult<Self> {
        let algo = match algorithm {
            "samme" | "SAMME" => AdaBoostAlgorithm::Samme,
            "samme.r" | "SAMME.R" => AdaBoostAlgorithm::SammeR,
            _ => return Err(invalid("expected 'SAMME' or 'SAMME.R'")),
        };
        let x = x.as_array().to_owned();
        let y = y.as_array().to_owned();
        py.detach(|| {
            AdaBoostClassifier::new()
                .with_n_estimators(n_estimators)
                .with_learning_rate(learning_rate)
                .with_algorithm(algo)
                .with_random_state(seed)
                .fit(&x, &y)
        })
        .map(Self)
        .map_err(ferro)
    }

    fn predict<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<usize>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.predict(&x))
            .map_err(ferro)?
            .into_pyarray(py))
    }

    fn predict_proba<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.predict_proba(&x))
            .map_err(ferro)?
            .into_pyarray(py))
    }
}

#[pyclass(frozen)]
pub struct FerroAdaBoostRegressor(FittedAdaBoostRegressor<f64>);

#[pymethods]
impl FerroAdaBoostRegressor {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        y: Y<'_>,
        n_estimators: usize,
        learning_rate: f64,
        loss: &str,
        seed: u64,
    ) -> PyResult<Self> {
        let loss = match loss {
            "linear" => AdaBoostLoss::Linear,
            "square" => AdaBoostLoss::Square,
            "exponential" => AdaBoostLoss::Exponential,
            _ => return Err(invalid("expected 'linear', 'square', or 'exponential'")),
        };
        let x = x.as_array().to_owned();
        let y = y.as_array().to_owned();
        py.detach(|| {
            AdaBoostRegressor::new()
                .with_n_estimators(n_estimators)
                .with_learning_rate(learning_rate)
                .with_loss(loss)
                .with_random_state(seed)
                .fit(&x, &y)
        })
        .map(Self)
        .map_err(ferro)
    }

    fn predict<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.predict(&x))
            .map_err(ferro)?
            .into_pyarray(py))
    }
}

#[pyclass(frozen)]
pub struct FerroBaggingClassifier(FittedBaggingClassifier<f64>);

#[pymethods]
impl FerroBaggingClassifier {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        y: Classes<'_>,
        n_estimators: usize,
        max_samples: f64,
        max_features: f64,
        bootstrap: bool,
        bootstrap_features: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let x = x.as_array().to_owned();
        let y = y.as_array().to_owned();
        py.detach(|| {
            BaggingClassifier::new()
                .with_n_estimators(n_estimators)
                .with_max_samples(max_samples)
                .with_max_features(max_features)
                .with_bootstrap(bootstrap)
                .with_bootstrap_features(bootstrap_features)
                .with_random_state(seed)
                .fit(&x, &y)
        })
        .map(Self)
        .map_err(ferro)
    }

    fn predict<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<usize>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.predict(&x))
            .map_err(ferro)?
            .into_pyarray(py))
    }
}

#[pyclass(frozen)]
pub struct FerroBaggingRegressor(FittedBaggingRegressor<f64>);

#[pymethods]
impl FerroBaggingRegressor {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        y: Y<'_>,
        n_estimators: usize,
        max_samples: f64,
        max_features: f64,
        bootstrap: bool,
        bootstrap_features: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let x = x.as_array().to_owned();
        let y = y.as_array().to_owned();
        py.detach(|| {
            BaggingRegressor::new()
                .with_n_estimators(n_estimators)
                .with_max_samples(max_samples)
                .with_max_features(max_features)
                .with_bootstrap(bootstrap)
                .with_bootstrap_features(bootstrap_features)
                .with_random_state(seed)
                .fit(&x, &y)
        })
        .map(Self)
        .map_err(ferro)
    }

    fn predict<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.predict(&x))
            .map_err(ferro)?
            .into_pyarray(py))
    }
}
