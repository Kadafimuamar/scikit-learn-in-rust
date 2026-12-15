use super::{
    Classifier, ClassifierModel, Regressor, RegressorModel, class_output, regression_output,
    validate,
};
use crate::{
    Array1, Array2, Axis, Labels, Matrix, Result, Vector, check, check_folds,
    metrics::native::{RegressionMetric, RegressionStats},
    mt19937::Mt19937,
    multiclass::{BinaryModel, subset_accuracy},
    stratified_ids, validation_range,
};

/// Which target column to fit at each step. Predictions are always
/// returned in the original column order.
#[derive(Clone, Debug, Default)]
pub enum ChainOrder {
    #[default]
    Natural,
    Explicit(Vec<usize>),
    /// A NumPy RandomState permutation with the given seed, reset at fit.
    Random(u32),
}

impl ChainOrder {
    fn resolve(&self, n: usize, outputs: usize, cv: Option<usize>) -> Result<Vec<usize>> {
        if let Some(k) = cv {
            check_folds(n, k)?;
        }
        match self {
            Self::Natural => Ok((0..outputs).collect()),
            Self::Random(seed) => Ok(Mt19937::new(*seed).permutation(outputs)),
            Self::Explicit(order) => {
                let mut seen = vec![false; outputs];
                if order.len() != outputs
                    || order
                        .iter()
                        .any(|&j| j >= outputs || std::mem::replace(&mut seen[j], true))
                {
                    return Err("chain order must be a permutation of output indices");
                }
                Ok(order.clone())
            }
        }
    }
}

// Append one column at a time to the same column-major allocation. No
// unfilled or future target columns are visible to the base estimator.
fn design(x: &Matrix, outputs: usize) -> Result<Matrix> {
    let mut z = Matrix::zeros((x.nrows(), 0));
    z.reserve_columns(x.ncols() + outputs - 1)
        .map_err(|_| "chain design too large")?;
    z.append(Axis(1), x.view())
        .map_err(|_| "cannot copy chain features")?;
    Ok(z)
}

fn append(z: &mut Matrix, column: &Vector) -> Result<()> {
    z.push_column(column.view())
        .map_err(|_| "invalid chain feature")
}

// Keep only one fold's indices, design and temporary model in flight.
fn held_out<T: Clone>(
    x: &Matrix,
    y: &Array1<T>,
    folds: usize,
    ids: Option<&Labels>,
    predict: impl Fn(&Matrix, &Array1<T>, &Matrix) -> Result<Vector>,
) -> Result<Vector> {
    let mut out = Vector::zeros(x.nrows());
    for fold in 0..folds {
        let range = validation_range(x.nrows(), folds, fold);
        let (test, train): (Vec<_>, Vec<_>) = (0..x.nrows()).partition(|&i| match ids {
            Some(ids) => ids[i] == fold,
            None => range.contains(&i),
        });
        let values = predict(
            &x.select(Axis(0), &train),
            &y.select(Axis(0), &train),
            &x.select(Axis(0), &test),
        )?;
        for (i, value) in test.into_iter().zip(values) {
            out[i] = value;
        }
    }
    Ok(out)
}

/// Regress on X and the preceding targets in chain order. At prediction
/// time, only preceding predictions are used.
///
/// ```
/// use sklearn_rust::{array, linear_model::Ridge, multioutput::{ChainOrder, RegressorChain}};
/// let mut chain = RegressorChain::new(Ridge::new(2.));
/// chain.order = ChainOrder::Explicit(vec![1, 0]);
/// let model = chain.fit(&array![[-1.], [1.]], &array![[-2., -1.], [2., 1.]])?;
/// assert_eq!(model.order(), [1, 0]);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
pub struct RegressorChain<R> {
    pub estimator: R,
    pub order: ChainOrder,
    /// None (default): append true targets during fitting. Some(k):
    /// append out-of-fold predictions from k contiguous folds instead.
    pub cv: Option<usize>,
}

pub struct RegressorChainModel<M> {
    width: usize,
    order: Vec<usize>,
    estimators: Vec<M>,
}

impl<R: Regressor> RegressorChain<R> {
    pub fn new(estimator: R) -> Self {
        Self {
            estimator,
            order: ChainOrder::Natural,
            cv: None,
        }
    }
    pub fn fit(&self, x: &Matrix, y: &Matrix) -> Result<RegressorChainModel<R::Model>> {
        validate(x, y)?;
        check(y, y.ncols())?;
        let order = self.order.resolve(x.nrows(), y.ncols(), self.cv)?;
        let mut z = design(x, order.len())?;
        let mut estimators = Vec::with_capacity(order.len());
        for (step, &j) in order.iter().enumerate() {
            let target = y.column(j).to_owned();
            estimators.push(self.estimator.fit(&z, &target)?);
            if step + 1 < order.len() {
                let next = match self.cv {
                    None => target,
                    Some(k) => held_out(&z, &target, k, None, |train, y, test| {
                        regression_output(&self.estimator.fit(train, y)?, test)
                    })?,
                };
                append(&mut z, &next)?;
            }
        }
        Ok(RegressorChainModel {
            width: x.ncols(),
            order,
            estimators,
        })
    }
}

impl<M: RegressorModel> RegressorChainModel<M> {
    pub fn order(&self) -> &[usize] {
        &self.order
    }
    /// Full-data models in chain order.
    pub fn estimators(&self) -> &[M] {
        &self.estimators
    }
    pub fn predict(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.width)?;
        let mut z = design(x, self.order.len())?;
        let mut out = Matrix::zeros((x.nrows(), self.order.len()));
        for (step, &j) in self.order.iter().enumerate() {
            let values = regression_output(&self.estimators[step], &z)?;
            out.column_mut(j).assign(&values);
            if step + 1 < self.order.len() {
                append(&mut z, &values)?;
            }
        }
        Ok(out)
    }
    /// Uniform mean of per-output R², as for `MultiOutputRegressor`.
    pub fn score(&self, x: &Matrix, y: &Matrix) -> Result<f64> {
        RegressionStats::from_batch(y, &self.predict(x)?)?.score(RegressionMetric::R2)
    }
}

/// Response fed to subsequent classifiers at prediction time and in
/// out-of-fold training. Independent of which response the caller requests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ChainMethod {
    #[default]
    Predict,
    /// Probability of membership (class 1).
    PredictProba,
    /// Signed margin. Requires a decision function from the base learner.
    DecisionFunction,
}

impl ChainMethod {
    fn response<M: ClassifierModel>(self, model: &BinaryModel<M>, x: &Matrix) -> Result<Vector> {
        match self {
            Self::Predict => match model {
                BinaryModel::Constant(v) => Ok(Vector::from_elem(x.nrows(), f64::from(*v))),
                BinaryModel::Fitted(m) => Ok(class_output(m, x, &[0, 1])?.mapv(|v| v as f64)),
            },
            Self::PredictProba => model.response(x, true),
            Self::DecisionFunction => model.response(x, false),
        }
    }
}

/// Chain of binary classifiers for a 0/1 multilabel indicator matrix.
/// Constant columns are supported even when the learner needs two classes.
/// The default uses natural order, true preceding labels during fitting
/// and hard preceding predictions at inference.
pub struct ClassifierChain<C> {
    pub estimator: C,
    pub order: ChainOrder,
    pub chain_method: ChainMethod,
    /// Some(k) replaces true training indicators with out-of-fold
    /// responses using unshuffled stratified folds per target.
    pub cv: Option<usize>,
}

pub struct ClassifierChainModel<M> {
    width: usize,
    order: Vec<usize>,
    method: ChainMethod,
    estimators: Vec<BinaryModel<M>>,
}

impl<C: Classifier> ClassifierChain<C> {
    pub fn new(estimator: C) -> Self {
        Self {
            estimator,
            order: ChainOrder::Natural,
            chain_method: ChainMethod::Predict,
            cv: None,
        }
    }
    pub fn fit(&self, x: &Matrix, y: &Array2<usize>) -> Result<ClassifierChainModel<C::Model>> {
        validate(x, y)?;
        if y.iter().any(|&v| v > 1) {
            return Err("classifier chains require binary indicator columns");
        }
        let order = self.order.resolve(x.nrows(), y.ncols(), self.cv)?;
        let mut z = design(x, order.len())?;
        let mut estimators = Vec::with_capacity(order.len());
        for (step, &j) in order.iter().enumerate() {
            let target = y.column(j).to_owned();
            estimators.push(BinaryModel::fit(&self.estimator, &z, &target)?);
            if step + 1 < order.len() {
                let next = match self.cv {
                    None => target.mapv(|v| v as f64),
                    Some(k) => {
                        let ids = stratified_ids(&target, k, None, false)?;
                        held_out(&z, &target, k, Some(&ids), |train, y, test| {
                            let model = BinaryModel::fit(&self.estimator, train, y)?;
                            self.chain_method.response(&model, test)
                        })?
                    }
                };
                append(&mut z, &next)?;
            }
        }
        Ok(ClassifierChainModel {
            width: x.ncols(),
            order,
            method: self.chain_method,
            estimators,
        })
    }
}

impl<M: ClassifierModel> ClassifierChainModel<M> {
    pub fn order(&self) -> &[usize] {
        &self.order
    }
    /// Full-data models in chain order.
    pub fn estimators(&self) -> &[BinaryModel<M>] {
        &self.estimators
    }
    fn responses(&self, x: &Matrix, requested: ChainMethod) -> Result<Matrix> {
        check(x, self.width)?;
        let mut z = design(x, self.order.len())?;
        let mut out = Matrix::zeros((x.nrows(), self.order.len()));
        for (step, &j) in self.order.iter().enumerate() {
            let model = &self.estimators[step];
            let values = requested.response(model, &z)?;
            out.column_mut(j).assign(&values);
            if step + 1 < self.order.len() {
                let next = if requested == self.method {
                    values
                } else {
                    self.method.response(model, &z)?
                };
                append(&mut z, &next)?;
            }
        }
        Ok(out)
    }
    pub fn predict(&self, x: &Matrix) -> Result<Array2<usize>> {
        Ok(self
            .responses(x, ChainMethod::Predict)?
            .mapv(|v| v as usize))
    }
    /// P(class 1) per original output, conditional on earlier responses.
    pub fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        self.responses(x, ChainMethod::PredictProba)
    }
    /// Signed margins, with -1 and +1 for constant 0 and 1 indicators.
    pub fn decision_function(&self, x: &Matrix) -> Result<Matrix> {
        self.responses(x, ChainMethod::DecisionFunction)
    }
    /// Subset accuracy in original column order.
    pub fn score(&self, x: &Matrix, y: &Array2<usize>) -> Result<f64> {
        subset_accuracy(y, &self.predict(x)?)
    }
}
