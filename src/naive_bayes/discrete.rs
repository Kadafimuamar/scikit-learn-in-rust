use crate::{Axis, Labels, Matrix, Result, Vector, argmax, csr::Features};
use rayon::prelude::*;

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

#[derive(Clone, Copy)]
struct Options {
    kind: Likelihood,
    alpha: f64,
    fit_prior: bool,
}

impl BernoulliNB {
    fn options(&self) -> Options {
        Options {
            kind: Likelihood::Binary(self.binarize),
            alpha: self.alpha,
            fit_prior: self.fit_prior,
        }
    }
}
impl MultinomialNB {
    fn options(&self) -> Options {
        Options {
            kind: Likelihood::Counts,
            alpha: self.alpha,
            fit_prior: self.fit_prior,
        }
    }
}
impl ComplementNB {
    fn options(&self) -> Options {
        Options {
            kind: Likelihood::Complement(self.norm),
            alpha: self.alpha,
            fit_prior: true,
        }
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
                DiscreteModel::train(self.options(), x.into(), y, super::declared_classes(labels)?, None)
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
    options: Options,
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

    /// Compute new counts and weights off to the side, preserving this fit if
    /// input validation or the likelihood calculation fails.
    pub fn partial_fit<'a>(&mut self, x: impl Into<Features<'a>>, y: &Labels) -> Result<()> {
        *self = Self::train(self.options, x.into(), y, self.labels.clone(), Some(self))?;
        Ok(())
    }

    fn train(
        options: Options,
        x: Features<'_>,
        y: &Labels,
        labels: Vec<usize>,
        previous: Option<&Self>,
    ) -> Result<Self> {
        let Options {
            kind,
            alpha,
            fit_prior,
        } = options;
        if alpha <= 0. || !alpha.is_finite() {
            return Err("alpha must be finite and positive");
        }
        let (nrows, width) = x.shape();
        if nrows != y.len() || previous.is_some_and(|m| m.feature_count.ncols() != width) {
            return Err("expected one label per row and matching feature count");
        }
        kind.validate(x)?;
        let (mut class_count, mut feature_count) = match previous {
            Some(m) => (m.class_count.clone(), m.feature_count.clone()),
            None => (
                Vector::zeros(labels.len()),
                Matrix::zeros((labels.len(), width)),
            ),
        };
        for (i, label) in y.iter().enumerate() {
            let k = labels
                .binary_search(label)
                .map_err(|_| "unknown class in batch")?;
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
        let mut weights = match kind {
            Likelihood::Complement(_) => {
                bias.fill(0.);
                feature_count.sum_axis(Axis(0)) - &feature_count
            }
            _ => feature_count.clone(),
        };
        let mut log_odds = None;
        match kind {
            Likelihood::Binary(_) => {
                // Absences contribute a per-class constant. Only present terms
                // need to be visited when scoring a sparse document.
                let mut odds = Matrix::zeros(weights.dim());
                for (k, mut row) in weights.rows_mut().into_iter().enumerate() {
                    let denom = (class_count[k] + 2. * alpha).ln();
                    for (j, v) in row.iter_mut().enumerate() {
                        let absent = (class_count[k] - *v + alpha).ln() - denom;
                        *v = (*v + alpha).ln() - denom;
                        odds[[k, j]] = *v - absent;
                        bias[k] += absent;
                    }
                }
                log_odds = Some(odds);
            }
            Likelihood::Counts | Likelihood::Complement(_) => {
                for mut row in weights.rows_mut() {
                    row += alpha;
                    let denom = row.sum().ln();
                    row.mapv_inplace(|v| v.ln() - denom);
                    if let Likelihood::Complement(norm) = kind {
                        let divisor = if norm { row.sum() } else { -1. };
                        if divisor == 0. {
                            return Err("cannot normalize zero complement weights");
                        }
                        row /= divisor;
                    }
                }
            }
        }
        if weights.iter().any(|v| !v.is_finite()) || bias.iter().any(|v| v.is_nan()) {
            return Err("discrete likelihood overflow; rescale counts or smoothing");
        }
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
