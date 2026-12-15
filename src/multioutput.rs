//! Dense multioutput estimators. Targets and predictions have one column
//! per output, even with a single output. Classification uses `Array2<usize>`;
//! regression uses [`Matrix`]. Fits are sequential and reuse the same base
//! configuration, including its seed, for every output.
//!
//! ```
//! use sklearn_rust::{array, linear_model::Ridge, multioutput::MultiOutputRegressor};
//! let x = array![[-1.], [1.]];
//! let y = array![[-2., 1.], [2., 3.]];
//! let model = MultiOutputRegressor::new(Ridge::new(2.)).fit(&x, &y)?;
//! assert_eq!(model.predict(&array![[0.]])?, array![[0., 2.]]);
//! # Ok::<_, sklearn_rust::Error>(())
//! ```
//!
//! Classifiers implement [`Classifier`], including the native multiclass
//! reductions. Both learner traits also accept a fit function or closure
//! that returns an implementation of the corresponding model trait.
pub use crate::multiclass::{Classifier, ClassifierModel};
use crate::{
    Array2, Labels, Matrix, Result, Vector, check,
    compose::{FittedTargetRegressor, InverseTransform, TransformedTargetRegressor},
    dummy::DummyRegressor,
    linear_model::{LinearModel, LinearRegression, Ridge},
    metrics::native::{RegressionMetric, RegressionStats},
    multiclass::{probabilities, subset_accuracy},
    neighbors::{FittedKNeighborsRegressor, KNeighborsRegressor},
    pipeline::{FitEstimator, FitTransform, Predict, Transform},
    tree::{DecisionTreeRegressor, FittedDecisionTreeRegressor},
};

#[cfg(feature = "full")]
pub mod backend {
    pub use ferrolearn_model_sel::{
        ClassifierChain, MultiOutputClassifier, MultiOutputRegressor, RegressorChain,
    };
}

mod chain;
pub use chain::{
    ChainMethod, ChainOrder, ClassifierChain, ClassifierChainModel, RegressorChain,
    RegressorChainModel,
};

/// Train a fresh single-target regressor.
pub trait Regressor {
    type Model: RegressorModel;
    fn fit(&self, x: &Matrix, y: &Vector) -> Result<Self::Model>;
}

/// Return one finite prediction per row.
pub trait RegressorModel {
    fn predict(&self, x: &Matrix) -> Result<Vector>;
}

impl<M: RegressorModel, F: Fn(&Matrix, &Vector) -> Result<M>> Regressor for F {
    type Model = M;
    fn fit(&self, x: &Matrix, y: &Vector) -> Result<M> {
        self(x, y)
    }
}

macro_rules! regressor {
    ($model:ty $(, $config:ty)*) => {
        impl RegressorModel for $model {
            fn predict(&self, x: &Matrix) -> Result<Vector> {
                self.predict(x)
            }
        }
        $(
            impl Regressor for $config {
                type Model = $model;
                fn fit(&self, x: &Matrix, y: &Vector) -> Result<Self::Model> {
                    self.fit(x, y)
                }
            }
        )*
    };
}
regressor!(LinearModel, Ridge, LinearRegression);
regressor!(FittedKNeighborsRegressor, KNeighborsRegressor);
regressor!(FittedDecisionTreeRegressor, DecisionTreeRegressor);
regressor!(DummyRegressor);

// Concrete because a blanket impl over `FitEstimator` would overlap the closure impl.
impl<T, E, F, M> Regressor for TransformedTargetRegressor<T, E>
where
    T: FitTransform<Vector, Output = Vector, Fitted = F>,
    F: Transform<Vector, Output = Vector> + InverseTransform<Vector>,
    E: FitEstimator<Matrix, Vector, Fitted = M>,
    M: Predict<Matrix, Output = Vector>,
{
    type Model = FittedTargetRegressor<F, M>;
    fn fit(&self, x: &Matrix, y: &Vector) -> Result<Self::Model> {
        TransformedTargetRegressor::fit(self, x, y)
    }
}

impl<T: InverseTransform<Vector>, E: Predict<Matrix, Output = Vector>> RegressorModel
    for FittedTargetRegressor<T, E>
{
    fn predict(&self, x: &Matrix) -> Result<Vector> {
        FittedTargetRegressor::predict(self, x)
    }
}

fn validate<T>(x: &Matrix, y: &Array2<T>) -> Result<()> {
    check(x, x.ncols())?;
    if y.nrows() != x.nrows() || y.ncols() == 0 {
        return Err("expected one nonempty target row per sample");
    }
    Ok(())
}

fn regression_output(model: &impl RegressorModel, x: &Matrix) -> Result<Vector> {
    let values = model.predict(x)?;
    if values.len() != x.nrows() || values.iter().any(|v| !v.is_finite()) {
        return Err("expected one finite prediction per sample");
    }
    Ok(values)
}

fn class_output(model: &impl ClassifierModel, x: &Matrix, classes: &[usize]) -> Result<Labels> {
    let labels = model.predict(x)?;
    if labels.len() != x.nrows() || labels.iter().any(|v| classes.binary_search(v).is_err()) {
        return Err("expected one known class per sample");
    }
    Ok(labels)
}

/// Fit a separate regressor for each target, using the same X.
pub struct MultiOutputRegressor<R> {
    pub estimator: R,
}

pub struct MultiOutputRegression<M> {
    width: usize,
    estimators: Vec<M>,
}

impl<R: Regressor> MultiOutputRegressor<R> {
    pub fn new(estimator: R) -> Self {
        Self { estimator }
    }
    pub fn fit(&self, x: &Matrix, y: &Matrix) -> Result<MultiOutputRegression<R::Model>> {
        validate(x, y)?;
        check(y, y.ncols())?;
        let estimators = y
            .columns()
            .into_iter()
            .map(|target| self.estimator.fit(x, &target.to_owned()))
            .collect::<Result<_>>()?;
        Ok(MultiOutputRegression {
            width: x.ncols(),
            estimators,
        })
    }
}

impl<M: RegressorModel> MultiOutputRegression<M> {
    pub fn estimators(&self) -> &[M] {
        &self.estimators
    }
    pub fn predict(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.width)?;
        let mut out = Matrix::zeros((x.nrows(), self.estimators.len()));
        for (mut col, model) in out.columns_mut().into_iter().zip(&self.estimators) {
            col.assign(&regression_output(model, x)?);
        }
        Ok(out)
    }
    /// Uniform mean of per-output R². Constant targets score 1 for an
    /// exact fit and 0 otherwise. A single test row yields NaN.
    pub fn score(&self, x: &Matrix, y: &Matrix) -> Result<f64> {
        RegressionStats::from_batch(y, &self.predict(x)?)?.score(RegressionMetric::R2)
    }
}

impl<R: Regressor> FitEstimator<Matrix, Matrix> for MultiOutputRegressor<R> {
    type Fitted = MultiOutputRegression<R::Model>;
    fn fit(&self, x: &Matrix, y: &Matrix) -> Result<Self::Fitted> {
        MultiOutputRegressor::fit(self, x, y)
    }
}

impl<M: RegressorModel> Predict<Matrix> for MultiOutputRegression<M> {
    type Output = Matrix;
    fn predict(&self, x: &Matrix) -> Result<Matrix> {
        MultiOutputRegression::predict(self, x)
    }
}

/// Fit one classifier per output. Each output has its own label space.
/// Support for single-class columns depends on the base estimator.
pub struct MultiOutputClassifier<C> {
    pub estimator: C,
}

pub struct MultiOutputClassification<M> {
    width: usize,
    classes: Vec<Vec<usize>>,
    estimators: Vec<M>,
}

impl<C: Classifier> MultiOutputClassifier<C> {
    pub fn new(estimator: C) -> Self {
        Self { estimator }
    }
    pub fn fit(
        &self,
        x: &Matrix,
        y: &Array2<usize>,
    ) -> Result<MultiOutputClassification<C::Model>> {
        validate(x, y)?;
        let mut classes = Vec::with_capacity(y.ncols());
        let mut estimators = Vec::with_capacity(y.ncols());
        for col in y.columns() {
            let target = col.to_owned();
            estimators.push(self.estimator.fit(x, &target)?);
            let mut labels = target.to_vec();
            labels.sort_unstable();
            labels.dedup();
            labels.shrink_to_fit();
            classes.push(labels);
        }
        Ok(MultiOutputClassification {
            width: x.ncols(),
            classes,
            estimators,
        })
    }
}

impl<M: ClassifierModel> MultiOutputClassification<M> {
    pub fn estimators(&self) -> &[M] {
        &self.estimators
    }
    /// Sorted class IDs per target column.
    pub fn classes(&self) -> &[Vec<usize>] {
        &self.classes
    }
    pub fn predict(&self, x: &Matrix) -> Result<Array2<usize>> {
        check(x, self.width)?;
        let mut out = Array2::zeros((x.nrows(), self.estimators.len()));
        for (j, model) in self.estimators.iter().enumerate() {
            out.column_mut(j)
                .assign(&class_output(model, x, &self.classes[j])?);
        }
        Ok(out)
    }
    /// One matrix per output, with columns in that output's class order.
    pub fn predict_proba(&self, x: &Matrix) -> Result<Vec<Matrix>> {
        check(x, self.width)?;
        self.estimators
            .iter()
            .zip(&self.classes)
            .map(|(model, labels)| probabilities(model, x, labels.len()))
            .collect()
    }
    /// Subset accuracy: the entire predicted row must match.
    pub fn score(&self, x: &Matrix, y: &Array2<usize>) -> Result<f64> {
        subset_accuracy(y, &self.predict(x)?)
    }
}
