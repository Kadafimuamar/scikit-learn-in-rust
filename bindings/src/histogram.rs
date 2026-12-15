//! Numeric histogram boosting. Keep omitted weights distinct from unit
//! weights: the capped mapper uses different draws for the two cases.
use super::{Classes, X, Y, boosting::Steps, invalid};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArrayDyn};
use pyo3::prelude::*;
use sklearn_rust::Matrix;
use sklearn_rust::ensemble::{
    FittedHistGradientBoostingClassifier, FittedHistGradientBoostingRegressor, HistBoostedTrees,
    HistBoostingOptions, HistGradientBoostingClassifier, HistGradientBoostingRegressor,
};

type Tree = (
    usize,
    f64,
    Option<usize>,
    Option<usize>,
    usize,
    f64,
    f64,
    usize,
    u64,
);
type Stopping = (Option<bool>, Option<f64>, usize, f64);
type Trace<'py> = Bound<'py, PyArray1<f64>>;
type Query<'py> = PyReadonlyArrayDyn<'py, f64>;

fn query(x: Query<'_>) -> PyResult<Matrix> {
    x.as_array()
        .into_dimensionality()
        .map(|matrix| matrix.to_owned())
        .map_err(|_| invalid("expected a two-dimensional query matrix"))
}

fn options((tree, stopping): (Tree, Stopping)) -> HistBoostingOptions {
    let (
        max_iter,
        learning_rate,
        max_leaf_nodes,
        max_depth,
        min_samples_leaf,
        l2_regularization,
        max_features,
        max_bins,
        random_state,
    ) = tree;
    let (early_stopping, validation_fraction, n_iter_no_change, tol) = stopping;
    HistBoostingOptions {
        max_iter,
        learning_rate,
        max_leaf_nodes,
        max_depth,
        min_samples_leaf,
        l2_regularization,
        max_features,
        max_bins,
        random_state,
        early_stopping,
        validation_fraction,
        n_iter_no_change,
        tol,
    }
}

enum Model {
    Class(FittedHistGradientBoostingClassifier),
    Number(FittedHistGradientBoostingRegressor),
}

#[pyclass(frozen)]
pub struct HistBoost(Model);

impl HistBoost {
    fn model(&self) -> &HistBoostedTrees {
        match &self.0 {
            Model::Class(m) => m,
            Model::Number(m) => m,
        }
    }
}

#[pymethods]
impl HistBoost {
    #[staticmethod]
    fn classifier(
        py: Python<'_>,
        x: X<'_>,
        y: Classes<'_>,
        settings: (Tree, Stopping),
        w: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let cfg = HistGradientBoostingClassifier {
            options: options(settings),
        };
        let x = x.as_array().to_owned();
        let y = y.as_array().to_owned();
        let w = w.map(|v| v.as_array().to_owned());
        py.detach(|| match w {
            Some(w) => cfg.fit_with_sample_weight(&x, &y, &w),
            None => cfg.fit(&x, &y),
        })
        .map(|m| Self(Model::Class(m)))
        .map_err(invalid)
    }

    #[staticmethod]
    fn regressor(
        py: Python<'_>,
        x: X<'_>,
        y: Y<'_>,
        settings: (Tree, Stopping),
        w: Option<Y<'_>>,
    ) -> PyResult<Self> {
        let cfg = HistGradientBoostingRegressor {
            options: options(settings),
        };
        let x = x.as_array().to_owned();
        let y = y.as_array().to_owned();
        let w = w.map(|v| v.as_array().to_owned());
        py.detach(|| match w {
            Some(w) => cfg.fit_with_sample_weight(&x, &y, &w),
            None => cfg.fit(&x, &y),
        })
        .map(|m| Self(Model::Number(m)))
        .map_err(invalid)
    }

    fn stats<'py>(&self, py: Python<'py>) -> (usize, usize, Trace<'py>, Trace<'py>) {
        let m = self.model();
        // sklearn reports negative losses from iteration zero, and empty
        // arrays when monitoring is disabled.
        let scores = |loss: &[f64]| loss.iter().map(|v| -v).collect::<Vec<_>>().into_pyarray(py);
        (
            m.n_iter(),
            m.n_trees_per_iteration(),
            scores(if m.do_early_stopping {
                &m.train_loss
            } else {
                &[]
            }),
            scores(m.validation_loss.as_deref().unwrap_or_default()),
        )
    }

    fn predict<'py>(&self, py: Python<'py>, x: Query<'_>) -> PyResult<Bound<'py, PyAny>> {
        let x = query(x)?;
        Ok(match &self.0 {
            Model::Class(m) => py
                .detach(|| m.predict(&x))
                .map_err(invalid)?
                .into_pyarray(py)
                .into_any(),
            Model::Number(m) => py
                .detach(|| m.predict(&x))
                .map_err(invalid)?
                .into_pyarray(py)
                .into_any(),
        })
    }

    fn scores<'py>(
        &self,
        py: Python<'py>,
        x: Query<'_>,
        probabilities: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let Model::Class(m) = &self.0 else {
            return Err(invalid("expected a classifier"));
        };
        let x = query(x)?;
        py.detach(|| {
            if probabilities {
                m.predict_proba(&x)
            } else {
                m.decision_function(&x)
            }
        })
        .map(|scores| scores.into_pyarray(py))
        .map_err(invalid)
    }

    fn stages(&self, py: Python<'_>, x: Query<'_>, probabilities: bool) -> PyResult<Steps> {
        let x = query(x)?;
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
