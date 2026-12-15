use crate::{Axis, Labels, Matrix, Result, Vector, argmax, csr::Features};
use rayon::prelude::*;

mod likelihood;

/// Presence/absence likelihood. `None` requires binary input. A threshold
/// maps strictly larger values to one; sparse inputs require a nonnegative cutoff.
#[derive(Clone, Copy)]
pub struct BernoulliNB {
    pub alpha: f64,
    pub binarize: Option<f64>,
    pub fit_prior: bool,
}

/// Nonnegative counts or fractional weights, with additive smoothing.
#[derive(Clone, Copy)]
pub struct MultinomialNB {
    pub alpha: f64,
    pub fit_prior: bool,
}

/// Use counts from all *other* classes to estimate feature weights.
#[derive(Clone, Copy)]
pub struct ComplementNB {
    pub alpha: f64,
    pub norm: bool,
}

#[derive(Clone, Copy)]
enum Likelihood {
    Binary(Option<f64>),
    Counts,
    Complement(bool),
}

impl Likelihood {
    fn validate(self, x: Features<'_>) -> Result<()> {
        match self {
            Self::Binary(Some(t)) => {
                if !t.is_finite() || (t < 0. && matches!(x, Features::Sparse(_))) {
                    return Err("invalid binarization threshold for this input");
                }
                x.validate(|_| true)
            }
            Self::Binary(None) => x.validate(|&v| v == 0. || v == 1.),
            _ => x.validate(|&v| v >= 0.),
        }
    }

    fn value(self, v: f64) -> f64 {
        match self {
            Self::Binary(Some(t)) => f64::from(v > t),
            _ => v,
        }
    }
}

/// A discrete likelihood and its smoothing settings. Construct from
/// [`BernoulliNB`], [`MultinomialNB`] or [`ComplementNB`].
#[derive(Clone, Copy)]
pub struct DiscreteOptions {
    kind: Likelihood,
    alpha: f64,
    fit_prior: bool,
}

impl From<BernoulliNB> for DiscreteOptions {
    fn from(cfg: BernoulliNB) -> Self {
        Self {
            kind: Likelihood::Binary(cfg.binarize),
            alpha: cfg.alpha,
            fit_prior: cfg.fit_prior,
        }
    }
}
impl From<MultinomialNB> for DiscreteOptions {
    fn from(cfg: MultinomialNB) -> Self {
        Self {
            kind: Likelihood::Counts,
            alpha: cfg.alpha,
            fit_prior: cfg.fit_prior,
        }
    }
}
impl From<ComplementNB> for DiscreteOptions {
    fn from(cfg: ComplementNB) -> Self {
        Self {
            kind: Likelihood::Complement(cfg.norm),
            alpha: cfg.alpha,
            fit_prior: true,
        }
    }
}

impl DiscreteOptions {
    /// Start a count table with an explicit class vocabulary.
    pub fn fit_with_classes<'a>(
        self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        labels: &[usize],
    ) -> Result<DiscreteModel> {
        DiscreteModel::train(self, x.into(), y, super::declared_classes(labels)?, None)
    }
}

macro_rules! discrete {
    ($name:ident, $($field:ident: $default:expr),+) => {
        impl Default for $name {
            fn default() -> Self { Self { alpha: 1., $($field: $default),+ } }
        }
        impl $name {
            pub fn new(alpha: f64) -> Self { Self { alpha, ..Self::default() } }

            pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Labels) -> Result<DiscreteModel> {
                let mut labels = y.to_vec();
                labels.sort_unstable();
                labels.dedup();
                self.fit_with_classes(x, y, &labels)
            }

            /// Declare distinct class IDs in any order, including classes that
            /// first appear in a later batch. Count rows follow sorted class order.
            pub fn fit_with_classes<'a>(
                &self, x: impl Into<Features<'a>>, y: &Labels, labels: &[usize],
            ) -> Result<DiscreteModel> {
                DiscreteOptions::from(*self).fit_with_classes(x, y, labels)
            }
        }
    };
}
discrete!(BernoulliNB, binarize: Some(0.), fit_prior: true);
discrete!(MultinomialNB, fit_prior: true);
discrete!(ComplementNB, norm: false);

/// With `C` classes and `P` features, training state uses `O(CP)` memory
/// regardless of batch count. Dense and CSR batches can be mixed.
pub struct DiscreteModel {
    options: DiscreteOptions,
    labels: Vec<usize>,
    class_count: Vector,
    feature_count: Matrix,
    class_log_prior: Vector,
    feature_log_prob: Matrix,
    log_odds: Option<Matrix>,
    bias: Vector,
}

impl DiscreteModel {
    pub fn classes(&self) -> &[usize] {
        &self.labels
    }
    pub fn class_count(&self) -> &Vector {
        &self.class_count
    }
    pub fn feature_count(&self) -> &Matrix {
        &self.feature_count
    }
    pub fn class_log_prior(&self) -> &Vector {
        &self.class_log_prior
    }
    pub fn feature_log_prob(&self) -> &Matrix {
        &self.feature_log_prob
    }

    /// Stage counts and check all normalizers before reusing the weight
    /// tables. An invalid batch leaves the previous model available.
    pub fn partial_fit<'a>(&mut self, x: impl Into<Features<'a>>, y: &Labels) -> Result<()> {
        self.partial_fit_with_config(x, y, self.options)
    }

    /// Count this batch with the new settings, then smooth the accumulated
    /// counts. A new Bernoulli cutoff only affects incoming observations.
    pub fn partial_fit_with_config<'a>(
        &mut self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        config: impl Into<DiscreteOptions>,
    ) -> Result<()> {
        let options = config.into();
        if std::mem::discriminant(&self.options.kind) != std::mem::discriminant(&options.kind) {
            return Err("cannot change the likelihood of an existing count table");
        }
        *self = Self::train(options, x.into(), y, self.labels.clone(), Some(self))?;
        Ok(())
    }

    fn train(
        options: DiscreteOptions,
        x: Features<'_>,
        y: &Labels,
        labels: Vec<usize>,
        previous: Option<&mut Self>,
    ) -> Result<Self> {
        let DiscreteOptions {
            kind,
            alpha,
            fit_prior,
        } = options;
        if alpha <= 0. || !alpha.is_finite() {
            return Err("alpha must be finite and positive");
        }
        let (nrows, width) = x.shape();
        if nrows != y.len()
            || previous
                .as_ref()
                .is_some_and(|m| m.feature_count.ncols() != width)
        {
            return Err("expected one label per row and matching feature count");
        }
        kind.validate(x)?;
        let (mut class_count, mut feature_count) = match previous.as_ref() {
            Some(m) => (m.class_count.clone(), m.feature_count.clone()),
            None => (
                Vector::zeros(labels.len()),
                Matrix::zeros((labels.len(), width)),
            ),
        };
        // Encoded classes (including the binding's labels) already index
        // the sorted table. Other vocabularies can contain large, gapped IDs.
        let encoded = labels.last() == Some(&(labels.len() - 1));
        for (i, &label) in y.iter().enumerate() {
            let k = if encoded && label < labels.len() {
                label
            } else {
                labels
                    .binary_search(&label)
                    .map_err(|_| "unknown class in batch")?
            };
            class_count[k] += 1.;
            let mut row = feature_count.row_mut(k);
            x.visit(i, |j, v| row[j] += kind.value(v));
        }
        let n = class_count.sum();
        let prior = if fit_prior {
            class_count.mapv(|v| (v / n).ln())
        } else {
            Vector::from_elem(class_count.len(), -(class_count.len() as f64).ln())
        };
        let mut bias = prior.clone();
        let (weights, log_odds) =
            likelihood::tables(options, &class_count, &feature_count, &mut bias, previous)?;
        Ok(Self {
            options,
            labels,
            class_count,
            feature_count,
            class_log_prior: prior,
            feature_log_prob: weights,
            log_odds,
            bias,
        })
    }

    pub fn predict_log_proba<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let x = x.into();
        let (n, p) = x.shape();
        if p != self.feature_count.ncols() {
            return Err("feature count mismatch");
        }
        let kind = self.options.kind;
        kind.validate(x)?;
        let weights = self.log_odds.as_ref().unwrap_or(&self.feature_log_prob);
        let mut out = Matrix::zeros((n, self.labels.len()));
        out.axis_iter_mut(Axis(0))
            .into_par_iter()
            .with_min_len(128)
            .enumerate()
            .try_for_each(|(i, mut row)| {
                row.assign(&self.bias);
                x.visit(i, |j, v| {
                    let value = kind.value(v);
                    if value != 0. {
                        for (s, w) in row.iter_mut().zip(weights.column(j)) {
                            *s += value * w;
                        }
                    }
                });
                super::normalize_log(row)
            })?;
        Ok(out)
    }

    pub fn predict_proba<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        Ok(self.predict_log_proba(x)?.mapv_into(f64::exp))
    }
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Labels> {
        Ok(self
            .predict_log_proba(x)?
            .map_axis(Axis(1), |row| self.labels[argmax(row)]))
    }
}
