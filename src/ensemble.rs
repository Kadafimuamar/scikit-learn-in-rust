//! Tree ensembles, weighted voting and stacking with out-of-fold predictions.
// Keep the original FerroLearn submodules reachable with `full`.
#[path = "ensemble/adaboost.rs"]
mod native_adaboost;
#[path = "ensemble/bagging.rs"]
mod native_bagging;
mod voting_classifier;
pub use native_adaboost::{
    AdaBoostClassifier, AdaBoostLoss, AdaBoostOptions, AdaBoostRegressor, FittedAdaBoostClassifier,
    FittedAdaBoostRegressor,
};
pub use native_bagging::{
    BaggingClassifier, BaggingOptions, BaggingRegressor, FittedBaggingClassifier,
    FittedBaggingRegressor,
};
pub use voting_classifier::{
    FittedVotingClassifier, ProbabilityPredictor, ProbabilityTrainer, VotingClassifier,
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
use crate::{
    Array1, Axis, Labels, Matrix, Result, Vector, check, classes, folds::Fold, kfold,
    stratified_kfold, supervised,
};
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

/// Base predictions come from unshuffled `KFold(folds)`, like scikit-learn's
/// integer `cv`.
pub struct StackingRegressor {
    pub folds: usize,
    pub base: Vec<Trainer<f64>>,
    pub final_estimator: Trainer<f64>,
}

/// Base predictions come from unshuffled `StratifiedKFold(folds)`, like
/// scikit-learn's integer `cv`. Hard predictions are one-hot encoded, where
/// scikit-learn's `stack_method="predict"` passes one label column.
pub struct StackingClassifier {
    pub folds: usize,
    pub base: Vec<Trainer<usize>>,
    pub final_estimator: Trainer<usize>,
}

pub struct Stack<T> {
    models: Vec<Predictor<T>>,
    meta: Predictor<T>,
    width: usize,
    encode: Encoder<T>,
}

type Encoder<T> = Box<dyn Fn(&Array1<T>) -> Result<Matrix> + Send + Sync>;

fn stack<T: Clone>(
    x: &Matrix,
    y: &Array1<T>,
    splits: Vec<Fold>,
    base: &[Trainer<T>],
    meta: &Trainer<T>,
    encode: Encoder<T>,
) -> Result<Stack<T>> {
    if base.is_empty() {
        return Err("empty ensemble");
    }
    let mut models = Vec::new();
    let cols = encode(y)?.ncols();
    let mut z = Matrix::zeros((x.nrows(), cols * base.len()));
    for (j, train) in base.iter().enumerate() {
        for (fit, test) in &splits {
            let model = train(&x.select(Axis(0), fit), &y.select(Axis(0), fit))?;
            let pred = model(&x.select(Axis(0), test))?;
            if pred.len() != test.len() {
                return Err("base estimator returned wrong row count");
            }
            let block = encode(&pred)?;
            for ((r, c), &v) in block.indexed_iter() {
                z[[test[r], j * cols + c]] = v;
            }
        }
        models.push(train(x, y)?);
    }
    Ok(Stack {
        models,
        meta: meta(&z, y)?,
        width: x.ncols(),
        encode,
    })
}

impl<T> Stack<T> {
    pub fn predict(&self, x: &Matrix) -> Result<Array1<T>> {
        check(x, self.width)?;
        let parts = self
            .models
            .iter()
            .map(|m| (self.encode)(&m(x)?))
            .collect::<Result<Vec<_>>>()?;
        let views: Vec<_> = parts.iter().map(|p| p.view()).collect();
        let z = ndarray::concatenate(Axis(1), &views).map_err(|_| "invalid base predictions")?;
        if z.nrows() != x.nrows() {
            return Err("unexpected prediction length");
        }
        (self.meta)(&z)
    }
}

impl StackingRegressor {
    pub fn fit(&self, x: &Matrix, y: &Vector) -> Result<Stack<f64>> {
        supervised(x, y)?;
        stack(
            x,
            y,
            kfold(x.nrows(), self.folds)?,
            &self.base,
            &self.final_estimator,
            Box::new(|pred| Ok(pred.clone().insert_axis(Axis(1)))),
        )
    }
}

impl StackingClassifier {
    pub fn fit(&self, x: &Matrix, y: &Labels) -> Result<Stack<usize>> {
        let labels = classes(x, y)?;
        let encode = move |pred: &Labels| {
            let mut block = Matrix::zeros((pred.len(), labels.len()));
            for (i, v) in pred.iter().enumerate() {
                let j = labels
                    .binary_search(v)
                    .map_err(|_| "unknown class prediction")?;
                block[[i, j]] = 1.;
            }
            Ok(block)
        };
        stack(
            x,
            y,
            stratified_kfold(y, self.folds)?,
            &self.base,
            &self.final_estimator,
            Box::new(encode),
        )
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
