//! Dense multiclass reductions. Each binary problem is fitted separately
//! using labels 0 and 1. Base learners can parallelize internally; the
//! reductions do not schedule concurrent fits or predictions.
//!
//! ```
//! use sklearn_rust::{array, linear_model::RidgeClassifier, multiclass::OneVsOneClassifier};
//! let x = array![[-2.], [0.], [2.]];
//! let model = OneVsOneClassifier::new(RidgeClassifier::default())
//!     .fit(&x, &array![7, 2, 9])?;
//! assert_eq!(model.predict(&array![[0.]])?, array![2]);
//! # Ok::<_, sklearn_rust::Error>(())
//! ```
//!
//! All single-output `score` methods return accuracy. Class IDs are sorted
//! and need not be contiguous. Responses use a signed decision margin if
//! available, otherwise the probability of class 1. No calibration is applied.
use crate::{
    Array2, Axis, Labels, Matrix, Result, argmax, check, classes, euclidean,
    metrics::native::accuracy_score, mt19937::Mt19937,
};

#[cfg(feature = "full")]
pub mod backend {
    pub use ferrolearn_model_sel::{OneVsOneClassifier, OneVsRestClassifier, OutputCodeClassifier};
}

mod base;
pub use base::{BinaryModel, Classifier, ClassifierModel};
pub(crate) use base::{margin, probabilities};

fn responses<M: ClassifierModel>(
    models: &[BinaryModel<M>],
    width: usize,
    x: &Matrix,
    probability: bool,
) -> Result<Matrix> {
    check(x, width)?;
    let mut out = Matrix::zeros((x.nrows(), models.len()));
    for (mut col, model) in out.columns_mut().into_iter().zip(models) {
        col.assign(&model.response(x, probability)?);
    }
    Ok(out)
}

fn threshold<M: ClassifierModel>() -> f64 {
    if M::HAS_DECISION_FUNCTION { 0. } else { 0.5 }
}

/// Fit one indicator per class, or just the larger class for binary labels.
pub struct OneVsRestClassifier<C> {
    pub estimator: C,
}

pub struct OneVsRestModel<M> {
    classes: Vec<usize>,
    width: usize,
    estimators: Vec<BinaryModel<M>>,
}

impl<C: Classifier> OneVsRestClassifier<C> {
    pub fn new(estimator: C) -> Self {
        Self { estimator }
    }

    /// A single observed class is represented by a constant model.
    pub fn fit(&self, x: &Matrix, y: &Labels) -> Result<OneVsRestModel<C::Model>> {
        let classes = classes(x, y)?;
        let start = usize::from(classes.len() == 2);
        let estimators = classes[start..]
            .iter()
            .map(|&c| BinaryModel::fit(&self.estimator, x, &y.mapv(|v| usize::from(v == c))))
            .collect::<Result<_>>()?;
        Ok(OneVsRestModel {
            classes,
            width: x.ncols(),
            estimators,
        })
    }

    /// Each 0/1 column is a separate membership, including constant columns.
    pub fn fit_multilabel(
        &self,
        x: &Matrix,
        y: &Array2<usize>,
    ) -> Result<MultilabelModel<C::Model>> {
        check(x, x.ncols())?;
        if y.nrows() != x.nrows() || y.ncols() == 0 || y.iter().any(|&v| v > 1) {
            return Err("expected one nonempty binary indicator row per sample");
        }
        let estimators = y
            .columns()
            .into_iter()
            .map(|col| BinaryModel::fit(&self.estimator, x, &col.to_owned()))
            .collect::<Result<_>>()?;
        Ok(MultilabelModel {
            width: x.ncols(),
            estimators,
        })
    }
}

impl<M: ClassifierModel> OneVsRestModel<M> {
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }
    pub fn estimators(&self) -> &[BinaryModel<M>] {
        &self.estimators
    }
    /// One column in the binary case; otherwise one response per class.
    pub fn decision_function(&self, x: &Matrix) -> Result<Matrix> {
        responses(&self.estimators, self.width, x, !M::HAS_DECISION_FUNCTION)
    }
    /// Binary ties go to the smaller class (strictly above 0 or 0.5).
    /// Multiclass ties go to the first maximum, as in scikit-learn OvR.
    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        Ok(self.decision_function(x)?.map_axis(Axis(1), |row| {
            let j = if self.classes.len() == 2 {
                usize::from(row[0] > threshold::<M>())
            } else {
                (1..row.len()).fold(0, |best, j| if row[j] > row[best] { j } else { best })
            };
            self.classes[j]
        }))
    }
    /// Normalize independent probabilities across classes. An all-zero
    /// row stays zero. Requires probability support from fitted learners.
    pub fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        let mut p = responses(&self.estimators, self.width, x, true)?;
        if self.classes.len() == 2 {
            return Ok(Matrix::from_shape_fn((x.nrows(), 2), |(i, j)| {
                if j == 0 { 1. - p[[i, 0]] } else { p[[i, 0]] }
            }));
        }
        for mut row in p.rows_mut() {
            let total = row.sum();
            if total > 0. {
                row /= total;
            }
        }
        Ok(p)
    }
    pub fn score(&self, x: &Matrix, y: &Labels) -> Result<f64> {
        accuracy_score(y, &self.predict(x)?)
    }
}

pub struct MultilabelModel<M> {
    width: usize,
    estimators: Vec<BinaryModel<M>>,
}

impl<M: ClassifierModel> MultilabelModel<M> {
    pub fn estimators(&self) -> &[BinaryModel<M>] {
        &self.estimators
    }
    pub fn decision_function(&self, x: &Matrix) -> Result<Matrix> {
        responses(&self.estimators, self.width, x, !M::HAS_DECISION_FUNCTION)
    }
    pub fn predict(&self, x: &Matrix) -> Result<Array2<usize>> {
        Ok(self
            .decision_function(x)?
            .mapv(|v| usize::from(v > threshold::<M>())))
    }
    /// Marginal probabilities; rows need not sum to one.
    pub fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        responses(&self.estimators, self.width, x, true)
    }
    /// Subset accuracy: all columns must match for a row to count.
    pub fn score(&self, x: &Matrix, y: &Array2<usize>) -> Result<f64> {
        subset_accuracy(y, &self.predict(x)?)
    }
}

pub(crate) fn subset_accuracy(y: &Array2<usize>, predicted: &Array2<usize>) -> Result<f64> {
    if y.dim() != predicted.dim() || y.is_empty() {
        return Err("expected matching nonempty label matrices");
    }
    let hits = y
        .rows()
        .into_iter()
        .zip(predicted.rows())
        .filter(|(a, b)| a == b)
        .count();
    Ok(hits as f64 / y.nrows() as f64)
}

/// Train on each pair of classes, preserving training row order.
pub struct OneVsOneClassifier<C> {
    pub estimator: C,
}

pub struct OneVsOneModel<M> {
    classes: Vec<usize>,
    width: usize,
    estimators: Vec<M>,
}

fn pairs(k: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..k).flat_map(move |i| (i + 1..k).map(move |j| (i, j)))
}

impl<C: Classifier> OneVsOneClassifier<C> {
    pub fn new(estimator: C) -> Self {
        Self { estimator }
    }
    pub fn fit(&self, x: &Matrix, y: &Labels) -> Result<OneVsOneModel<C::Model>> {
        let classes = classes(x, y)?;
        if classes.len() < 2 {
            return Err("one-vs-one requires at least two classes");
        }
        let mut groups = vec![Vec::new(); classes.len()];
        for (i, v) in y.iter().enumerate() {
            groups[classes.binary_search(v).unwrap()].push(i);
        }
        let mut estimators = Vec::new();
        let mut ids = Vec::new();
        for (a, b) in pairs(classes.len()) {
            ids.clear();
            ids.extend_from_slice(&groups[a]);
            ids.extend_from_slice(&groups[b]);
            ids.sort_unstable();
            let target = Labels::from_iter(ids.iter().map(|&i| usize::from(y[i] == classes[b])));
            estimators.push(self.estimator.fit(&x.select(Axis(0), &ids), &target)?);
        }
        Ok(OneVsOneModel {
            classes,
            width: x.ncols(),
            estimators,
        })
    }
}

impl<M: ClassifierModel> OneVsOneModel<M> {
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }
    /// Lexicographic pair order; the larger ID is encoded as 1.
    pub fn estimators(&self) -> &[M] {
        &self.estimators
    }
    /// Add `s / (3 * (|s| + 1))` to each class's vote count, where `s`
    /// sums responses positively for the larger and negatively for the
    /// smaller class. Probability-only models contribute P(1) directly.
    /// For two classes return only the larger class's adjusted vote.
    pub fn decision_function(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.width)?;
        let k = self.classes.len();
        let mut votes = Matrix::zeros((x.nrows(), k));
        let mut sums = Matrix::zeros(votes.dim());
        for ((a, b), model) in pairs(k).zip(&self.estimators) {
            let labels = model.predict(x)?;
            if labels.len() != x.nrows() || labels.iter().any(|&v| v > 1) {
                return Err("invalid binary predictions");
            }
            let scores = if M::HAS_DECISION_FUNCTION {
                margin(model, x)?
            } else {
                probabilities(model, x, 2)?.index_axis_move(Axis(1), 1)
            };
            for i in 0..x.nrows() {
                votes[[i, if labels[i] == 0 { a } else { b }]] += 1.;
                sums[[i, a]] -= scores[i];
                sums[[i, b]] += scores[i];
            }
        }
        check(&sums, k)?;
        votes.zip_mut_with(&sums, |v, &s| *v += s / (s.abs() + 1.) / 3.);
        if k == 2 {
            Ok(votes.slice_move(ndarray::s![.., 1..]))
        } else {
            Ok(votes)
        }
    }
    /// The confidence correction cannot override a vote lead. Exact ties
    /// between adjusted votes go to the smallest class ID.
    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        Ok(self.decision_function(x)?.map_axis(Axis(1), |row| {
            self.classes[if row.len() == 1 {
                usize::from(row[0] > 0.5)
            } else {
                argmax(row)
            }]
        }))
    }
    pub fn score(&self, x: &Matrix, y: &Labels) -> Result<f64> {
        accuracy_score(y, &self.predict(x)?)
    }
}

/// Random error-correcting output codes with `floor(code_size * classes)`
/// bits. Defaults: code size 1.5, NumPy RandomState seed 0.
pub struct OutputCodeClassifier<C> {
    pub estimator: C,
    pub code_size: f64,
    pub random_state: u32,
}

pub struct OutputCodeModel<M> {
    classes: Vec<usize>,
    width: usize,
    code_book: Matrix,
    estimators: Vec<BinaryModel<M>>,
}

impl<C: Classifier> OutputCodeClassifier<C> {
    pub fn new(estimator: C) -> Self {
        Self {
            estimator,
            code_size: 1.5,
            random_state: 0,
        }
    }
    pub fn fit(&self, x: &Matrix, y: &Labels) -> Result<OutputCodeModel<C::Model>> {
        let classes = classes(x, y)?;
        let k = classes.len();
        let bits = (self.code_size * k as f64) as usize;
        if bits == 0 || bits > isize::MAX as usize / k / size_of::<f64>() {
            return Err("code size must yield a positive representable bit count");
        }
        let mut rng = Mt19937::new(self.random_state);
        let low = if C::Model::HAS_DECISION_FUNCTION {
            -1.
        } else {
            0.
        };
        let code_book =
            Matrix::from_shape_fn((k, bits), |_| if rng.uniform() > 0.5 { 1. } else { low });
        let ids = y.mapv(|v| classes.binary_search(&v).unwrap());
        let estimators = code_book
            .columns()
            .into_iter()
            .map(|col| {
                let y = ids.mapv(|i| usize::from(col[i] == 1.));
                BinaryModel::fit(&self.estimator, x, &y)
            })
            .collect::<Result<_>>()?;
        Ok(OutputCodeModel {
            classes,
            width: x.ncols(),
            code_book,
            estimators,
        })
    }
}

impl<M: ClassifierModel> OutputCodeModel<M> {
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }
    pub fn estimators(&self) -> &[BinaryModel<M>] {
        &self.estimators
    }
    /// Rows in class order. Signed margins use {-1, 1}, probabilities
    /// use {0, 1}. Constant columns and duplicate words are retained.
    pub fn code_book(&self) -> &Matrix {
        &self.code_book
    }
    /// Continuous responses, one column per bit, before decoding.
    pub fn code_scores(&self, x: &Matrix) -> Result<Matrix> {
        responses(&self.estimators, self.width, x, !M::HAS_DECISION_FUNCTION)
    }
    /// Nearest code word by Euclidean distance, smallest class ID on ties.
    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        let scores = self.code_scores(x)?;
        let mut out = Labels::zeros(x.nrows());
        for (v, row) in out.iter_mut().zip(scores.rows()) {
            let mut best = f64::INFINITY;
            for (&class, code) in self.classes.iter().zip(self.code_book.rows()) {
                let d = euclidean(row, code);
                if d < best {
                    *v = class;
                    best = d;
                }
            }
            if !best.is_finite() {
                return Err("code distance overflow");
            }
        }
        Ok(out)
    }
    pub fn score(&self, x: &Matrix, y: &Labels) -> Result<f64> {
        accuracy_score(y, &self.predict(x)?)
    }
}

// Allow reductions to serve as base classifiers in other meta-estimators.
macro_rules! reduction {
    ($config:ident, $model:ident) => {
        impl<C: Classifier> Classifier for $config<C> {
            type Model = $model<C::Model>;
            fn fit(&self, x: &Matrix, y: &Labels) -> Result<Self::Model> {
                self.fit(x, y)
            }
        }
    };
}
reduction!(OneVsRestClassifier, OneVsRestModel);
reduction!(OneVsOneClassifier, OneVsOneModel);
reduction!(OutputCodeClassifier, OutputCodeModel);

impl<M: ClassifierModel> ClassifierModel for OneVsRestModel<M> {
    const HAS_DECISION_FUNCTION: bool = M::HAS_DECISION_FUNCTION;
    fn predict(&self, x: &Matrix) -> Result<Labels> {
        self.predict(x)
    }
    fn decision_function(&self, x: &Matrix) -> Result<Matrix> {
        self.decision_function(x)
    }
    fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        self.predict_proba(x)
    }
}
impl<M: ClassifierModel> ClassifierModel for OneVsOneModel<M> {
    const HAS_DECISION_FUNCTION: bool = true;
    fn predict(&self, x: &Matrix) -> Result<Labels> {
        self.predict(x)
    }
    fn decision_function(&self, x: &Matrix) -> Result<Matrix> {
        self.decision_function(x)
    }
}
impl<M: ClassifierModel> ClassifierModel for OutputCodeModel<M> {
    fn predict(&self, x: &Matrix) -> Result<Labels> {
        self.predict(x)
    }
}
