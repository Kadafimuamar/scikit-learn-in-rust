//! Tree ensembles, weighted voting and stacking with out-of-fold predictions.
// Keep the original FerroLearn submodules reachable with `full`.
#[path = "ensemble/adaboost.rs"]
mod native_adaboost;
#[path = "ensemble/bagging.rs"]
mod native_bagging;
mod stacking;
mod voting_classifier;
pub use native_adaboost::{
    AdaBoostClassifier, AdaBoostLoss, AdaBoostOptions, AdaBoostRegressor, FittedAdaBoostClassifier,
    FittedAdaBoostRegressor,
};
pub use native_bagging::{
    BaggingClassifier, BaggingOptions, BaggingRegressor, FittedBaggingClassifier,
    FittedBaggingRegressor,
};
pub use stacking::{Stack, StackingClassifier, StackingRegressor};
pub use voting_classifier::{
    FittedVotingClassifier, ProbabilityPredictor, ProbabilityTrainer, VotingClassifier,
    hard_vote_indices,
};

mod histogram;
pub use histogram::{
    FittedHistGradientBoostingClassifier, FittedHistGradientBoostingRegressor, HistBoostedTrees,
    HistBoostingOptions, HistGradientBoostingClassifier, HistGradientBoostingRegressor, HistNode,
    HistTree,
};

#[path = "ensemble/random_trees_embedding.rs"]
mod embedding;
#[path = "ensemble/isolation_forest.rs"]
mod isolation;
mod random_partition;
use crate::parallel::try_map_bounded;
pub use crate::tree::{
    ClassificationCriterion, MaxFeatures,
    boosting::{
        BoostedTrees, BoostingOptions, BoostingStages, FittedGradientBoostingClassifier,
        FittedGradientBoostingRegressor, GradientBoostingClassifier, GradientBoostingRegressor,
    },
    forest::{
        ExtraTreesClassifier, ExtraTreesRegressor, FittedForestClassifier, FittedForestRegressor,
        Forest, ForestOptions, OutOfBag, RandomForestClassifier, RandomForestRegressor,
    },
};
use crate::{Array1, Matrix, Result, Vector, check, supervised};
pub use embedding::{FittedRandomTreesEmbedding, RandomTreesEmbedding};
#[cfg(feature = "full")]
pub use ferrolearn_tree as backend;
#[cfg(feature = "full")]
pub use ferrolearn_tree::*;
pub use isolation::{FittedIsolationForest, IsolationForest};
use std::num::NonZeroUsize;

pub type Predictor<T> = Box<dyn Fn(&Matrix) -> Result<Array1<T>> + Send + Sync>;
pub type Trainer<T> = Box<dyn Fn(&Matrix, &Array1<T>) -> Result<Predictor<T>>>;
/// Thread-safe trainer for bounded parallel ensemble fitting.
pub type SyncTrainer<T> = Box<dyn Fn(&Matrix, &Array1<T>) -> Result<Predictor<T>> + Send + Sync>;

/// Average the predictions of independently fitted regressors.
pub struct VotingRegressor {
    pub estimators: Vec<Trainer<f64>>,
    /// One weight per estimator; `None` averages uniformly. Like `np.average`,
    /// negative weights are allowed but the sum must be nonzero.
    pub weights: Option<Vec<f64>>,
}

pub struct FittedVotingRegressor {
    models: Vec<Predictor<f64>>,
    weights: Vector,
    total: f64,
    width: usize,
}

fn validate_voting_weights(k: usize, weights: Option<&[f64]>) -> Result<(Vector, f64)> {
    if k == 0 {
        return Err("empty ensemble");
    }
    let weights = match weights {
        None => Vector::from_elem(k, 1.),
        Some(w) if w.len() != k => return Err("expected one weight per estimator"),
        Some(w) => Vector::from(w.to_vec()),
    };
    if weights.iter().any(|w| !w.is_finite()) {
        return Err("weights must be finite");
    }
    let total = weights.sum();
    if total == 0. || !total.is_finite() {
        return Err("weights must have a finite nonzero sum");
    }
    Ok((weights, total))
}

impl VotingRegressor {
    pub fn fit(&self, x: &Matrix, y: &Vector) -> Result<FittedVotingRegressor> {
        supervised(x, y)?;
        let (weights, total) =
            validate_voting_weights(self.estimators.len(), self.weights.as_deref())?;
        let models = self
            .estimators
            .iter()
            .map(|train| train(x, y))
            .collect::<Result<_>>()?;
        Ok(FittedVotingRegressor {
            models,
            weights,
            total,
            width: x.ncols(),
        })
    }

    /// Fit `SyncTrainer` estimators in bounded batches, preserving estimator order.
    pub fn fit_bounded(
        estimators: &[SyncTrainer<f64>],
        weights: Option<&[f64]>,
        parallel_fits: NonZeroUsize,
        x: &Matrix,
        y: &Vector,
    ) -> Result<FittedVotingRegressor> {
        supervised(x, y)?;
        let (weights, total) = validate_voting_weights(estimators.len(), weights)?;
        let mut models = Vec::with_capacity(estimators.len());
        try_map_bounded(
            estimators.len(),
            parallel_fits,
            |i| estimators[i](x, y),
            |_, model| models.push(model),
        )?;
        Ok(FittedVotingRegressor {
            models,
            weights,
            total,
            width: x.ncols(),
        })
    }
}

impl FittedVotingRegressor {
    /// Each estimator's predictions as one column, in the order given.
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.width)?;
        let mut out = Matrix::zeros((x.nrows(), self.models.len()));
        for (mut col, model) in out.columns_mut().into_iter().zip(&self.models) {
            let pred = model(x)?;
            if pred.len() != x.nrows() {
                return Err("base estimator returned wrong row count");
            }
            col.assign(&pred);
        }
        Ok(out)
    }

    pub fn predict(&self, x: &Matrix) -> Result<Vector> {
        Ok(self.transform(x)?.dot(&self.weights) / self.total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array;
    use crate::linear_model::Ridge;
    use std::cell::Cell;
    use std::rc::Rc;

    fn ridge_trainer(alpha: f64) -> Trainer<f64> {
        Box::new(move |x, y| {
            let fit = Ridge::new(alpha).fit(x, y)?;
            Ok(Box::new(move |q| fit.predict(q)))
        })
    }

    fn sync_ridge_trainer(alpha: f64) -> SyncTrainer<f64> {
        Box::new(move |x, y| {
            let fit = Ridge::new(alpha).fit(x, y)?;
            Ok(Box::new(move |q| fit.predict(q)))
        })
    }

    #[test]
    fn bounded_voting_matches_serial_predictions_across_widths() -> Result<()> {
        let x = array![[0., 1.], [1., 2.], [2., 0.], [3., 4.], [4., 1.], [5., 3.]];
        let y = array![1.0, 2.5, 2.0, 5.5, 4.5, 6.5];
        let q = array![[1.5, 1.0], [4.5, 2.0]];
        let weights = Some(vec![1.0, 2.5, 0.5, 1.5, 3.0]);
        let alphas = [0.1, 0.5, 1.0, 2.0, 5.0];

        let serial = VotingRegressor {
            estimators: alphas.iter().map(|&a| ridge_trainer(a)).collect(),
            weights: weights.clone(),
        }
        .fit(&x, &y)?;
        let serial_transform = serial.transform(&q)?;
        let serial_pred = serial.predict(&q)?;

        let sync_estimators: Vec<_> = alphas.iter().map(|&a| sync_ridge_trainer(a)).collect();
        for width in [1, 2, 4] {
            let fitted = VotingRegressor::fit_bounded(
                &sync_estimators,
                weights.as_deref(),
                NonZeroUsize::new(width).unwrap(),
                &x,
                &y,
            )?;
            assert_eq!(fitted.transform(&q)?, serial_transform);
            assert_eq!(fitted.predict(&q)?, serial_pred);
        }
        Ok(())
    }

    #[test]
    fn serial_voting_keeps_non_sync_closures_working() -> Result<()> {
        let x = array![[0.], [1.], [2.], [3.]];
        let y = array![0., 1., 2., 3.];
        let calls = Rc::new(Cell::new(0usize));
        let counter = Rc::clone(&calls);
        let trainer: Trainer<f64> = Box::new(move |x, y| {
            counter.set(counter.get() + 1);
            let fit = Ridge::new(1.0).fit(x, y)?;
            Ok(Box::new(move |q| fit.predict(q)))
        });
        let fitted = VotingRegressor {
            estimators: vec![trainer],
            weights: None,
        }
        .fit(&x, &y)?;
        assert_eq!(calls.get(), 1);
        assert_eq!(fitted.predict(&array![[1.5]])?.len(), 1);
        Ok(())
    }

    #[test]
    fn bounded_voting_reports_lowest_failing_index() {
        let x = array![[0.], [1.]];
        let y = array![0., 1.];
        let estimators: Vec<SyncTrainer<f64>> = vec![
            sync_ridge_trainer(1.0),
            Box::new(|_, _| Err("first failure")),
            Box::new(|_, _| Err("second failure")),
            Box::new(|_, _| panic!("later batch should not start")),
        ];
        let err =
            VotingRegressor::fit_bounded(&estimators, None, NonZeroUsize::new(3).unwrap(), &x, &y)
                .err()
                .unwrap();
        assert_eq!(err, "first failure");
    }
}
