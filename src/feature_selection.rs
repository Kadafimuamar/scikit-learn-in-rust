//! Univariate and model-based feature selection.
use crate::{
    Axis, Matrix, Result, Vector, check,
    csr::{CsrMatrix, Features},
};
mod scores;
mod selectors;
pub use scores::{chi2, f_classif, f_regression, r_regression};
pub use selectors::FeatureSelection;

/// Recursive feature elimination; defaults to half the features, step one.
/// Dense supervised data and a callback returning finite per-column importances
/// are required. Magnitudes are ranked and ties remove earlier columns.
#[derive(Clone, Copy, Debug)]
pub struct RFE {
    pub n_features: Option<usize>,
    pub step: usize,
}

/// Cross-validated RFE; defaults to one minimum feature, step one and five
/// deterministic unshuffled contiguous folds. Scores must be maximized.
#[derive(Clone, Copy, Debug)]
pub struct RFECV {
    pub min_features: usize,
    pub step: usize,
    pub folds: usize,
}

/// Select absolute model importances at least `threshold` (default zero).
/// Dense supervised data only; no prefit or automatic threshold support.
#[derive(Clone, Copy, Debug, Default)]
pub struct SelectFromModel {
    pub threshold: f64,
}

/// Greedy forward or backward cross-validated selection. Defaults to forward,
/// half the features and five deterministic unshuffled contiguous folds.
/// Scores must be maximized; stratification and tolerance are not supported.
#[derive(Clone, Copy, Debug)]
pub struct SequentialFeatureSelector {
    pub n_features: Option<usize>,
    pub backward: bool,
    pub folds: usize,
}

#[cfg(feature = "full")]
pub use ferrolearn_preprocess::ScoreFunc;

/// Previous FerroLearn selectors, including those defined outside its
/// `feature_selection` module.
#[cfg(feature = "full")]
pub mod backend {
    pub use ferrolearn_preprocess::feature_selection::*;
    pub use ferrolearn_preprocess::{RFE, RFECV, SequentialFeatureSelector};
}

/// Keep features whose population variance is strictly above the threshold.
pub struct VarianceThreshold(pub f64);

pub struct VarianceMask {
    variances: Vector,
    indices: Vec<usize>,
}

impl VarianceThreshold {
    pub fn fit(&self, x: &Matrix) -> Result<VarianceMask> {
        if !self.0.is_finite() || self.0 < 0. {
            return Err("threshold must be finite and nonnegative");
        }
        let mut variances = crate::preprocessing::StandardScaler::fit_uncorrected(x)?.variance();
        let mut indices = Vec::new();
        for (j, v) in variances.iter_mut().enumerate() {
            // A constant such as 0.1 can differ from its accumulated mean.
            if x.column(j).iter().all(|&value| value == x[[0, j]]) {
                *v = 0.;
            }
            if !v.is_finite() {
                return Err("variance overflow");
            }
            if *v > self.0 {
                indices.push(j);
            }
        }
        if indices.is_empty() {
            return Err("no features exceed the variance threshold");
        }
        Ok(VarianceMask { variances, indices })
    }
}

impl VarianceMask {
    pub fn variances(&self) -> &Vector {
        &self.variances
    }
    pub fn indices(&self) -> &[usize] {
        &self.indices
    }
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.variances.len())?;
        Ok(x.select(Axis(1), &self.indices))
    }
}

#[derive(Clone, Copy, Debug)]
pub enum GenericUnivariateSelect {
    KBest(usize),
    Percentile(f64),
    Fpr(f64),
    Fdr(f64),
    Fwe(f64),
}
/// Fitted statistics and retained columns, in original feature order.
pub struct Selected {
    pub indices: Vec<usize>,
    pub scores: Vector,
    pub pvalues: Vector,
}
impl Selected {
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.scores.len())?;
        Ok(x.select(Axis(1), &self.indices))
    }

    /// Keep the input sparse, including explicitly stored zeros. CSR requires
    /// at least one column; inspect `indices` first for an empty discovery set.
    pub fn transform_sparse(&self, x: &CsrMatrix) -> Result<CsrMatrix> {
        let (n, p) = x.shape();
        if p != self.scores.len() || self.indices.is_empty() {
            return Err("expected matching widths and a nonempty CSR selection");
        }
        let mut remap = vec![usize::MAX; p];
        for (to, &from) in self.indices.iter().enumerate() {
            remap[from] = to;
        }
        let (mut offsets, mut columns, mut data) = (vec![0], vec![], vec![]);
        for i in 0..n {
            for (j, value) in x.row(i) {
                if remap[j] != usize::MAX {
                    columns.push(remap[j]);
                    data.push(value);
                }
            }
            offsets.push(data.len());
        }
        CsrMatrix::new((n, self.indices.len()), offsets, columns, data)
    }

    /// Restore the original width, filling discarded columns with zeros.
    pub fn inverse_transform(&self, z: &Matrix) -> Result<Matrix> {
        if z.nrows() == 0 || z.ncols() != self.indices.len() || z.iter().any(|v| !v.is_finite()) {
            return Err("expected a finite matrix with one column per selected feature");
        }
        let mut x = Matrix::zeros((z.nrows(), self.scores.len()));
        for (j, &col) in self.indices.iter().enumerate() {
            x.column_mut(col).assign(&z.column(j));
        }
        Ok(x)
    }
}
impl GenericUnivariateSelect {
    /// The callback returns one (score, p-value) per feature, using training data only.
    pub fn fit<'a, X: Into<Features<'a>> + Copy, Y>(
        &self,
        x: X,
        y: &Y,
        score: impl FnOnce(X, &Y) -> Result<(Vector, Vector)>,
    ) -> Result<Selected> {
        let features = x.into();
        features.validate(|_| true)?;
        let (scores, pvalues) = score(x, y)?;
        if scores.len() != features.shape().1 {
            return Err("expected one score per feature");
        }
        self.select(scores, pvalues)
    }

    /// Reuse precomputed statistics across thresholds. Undefined scores are
    /// ranked last; tests with an undefined p-value are never discoveries.
    pub fn select(&self, scores: Vector, pvalues: Vector) -> Result<Selected> {
        let width = scores.len();
        if width == 0
            || pvalues.len() != width
            || pvalues
                .iter()
                .any(|v| !v.is_nan() && !(0.0..=1.0).contains(v))
        {
            return Err("invalid univariate scores");
        }
        let mut indices: Vec<_> = (0..width).collect();
        let rank = |i: usize| {
            if scores[i].is_nan() {
                f64::NEG_INFINITY
            } else {
                scores[i]
            }
        };
        match *self {
            Self::KBest(k) if k < width => {
                // The tail of a stable increasing argsort prefers later ties.
                indices.select_nth_unstable_by(k, |&i, &j| {
                    rank(j).total_cmp(&rank(i)).then(j.cmp(&i))
                });
                indices.truncate(k);
            }
            Self::KBest(_) => (),
            Self::Percentile(q) if (0.0..=100.).contains(&q) => {
                indices.sort_by(|&i, &j| rank(j).total_cmp(&rank(i)));
                let pos = (width - 1) as f64 * q / 100.;
                let hi = pos.ceil() as usize;
                let lo = pos.floor() as usize;
                // A fractional cutoff between distinct scores keeps everything
                // above it. At a tie, take the earliest columns up to the quota.
                let keep = if rank(indices[lo]) == rank(indices[hi]) {
                    (width as f64 * q / 100.) as usize
                } else {
                    hi
                };
                indices.truncate(keep);
            }
            Self::Fpr(a) | Self::Fdr(a) | Self::Fwe(a) if (0.0..=1.).contains(&a) => match self {
                Self::Fpr(_) => indices.retain(|&i| pvalues[i] < a),
                Self::Fwe(_) => indices.retain(|&i| pvalues[i] < a / width as f64),
                _ => {
                    indices.retain(|&i| !pvalues[i].is_nan());
                    indices.sort_unstable_by(|&i, &j| pvalues[i].total_cmp(&pvalues[j]));
                    let keep = (1..=indices.len())
                        .rev()
                        .find(|&k| pvalues[indices[k - 1]] <= a * k as f64 / width as f64);
                    indices.truncate(keep.unwrap_or(0));
                }
            },
            _ => return Err("invalid selection threshold"),
        }
        indices.sort_unstable();
        Ok(Selected {
            indices,
            scores,
            pvalues,
        })
    }
}

/// Retain the k highest-scoring features, or all if k exceeds the width.
pub struct SelectKBest(pub usize);
/// Keep the requested percentage of top-scoring features.
pub struct SelectPercentile(pub f64);
/// Reject each null hypothesis with p-value strictly below alpha.
pub struct SelectFpr(pub f64);
/// Benjamini–Hochberg step-up control of false discovery rate.
pub struct SelectFdr(pub f64);
/// Bonferroni correction for family-wise error.
pub struct SelectFwe(pub f64);

macro_rules! selector {
    ($name:ident, $mode:ident, $default:expr) => {
        impl Default for $name {
            fn default() -> Self {
                Self($default)
            }
        }
        impl $name {
            pub fn fit<'a, X: Into<Features<'a>> + Copy, Y>(
                &self,
                x: X,
                y: &Y,
                score: impl FnOnce(X, &Y) -> Result<(Vector, Vector)>,
            ) -> Result<Selected> {
                GenericUnivariateSelect::$mode(self.0).fit(x, y, score)
            }
        }
    };
}
selector!(SelectKBest, KBest, 10);
selector!(SelectPercentile, Percentile, 10.);
selector!(SelectFpr, Fpr, 0.05);
selector!(SelectFdr, Fdr, 0.05);
selector!(SelectFwe, Fwe, 0.05);
