//! Univariate and model-based feature selection.
use crate::{
    Matrix, Result, Vector,
    csr::{CsrMatrix, Features},
};
mod projection;
mod scores;
mod selectors;
mod univariate;
mod variance;
pub use scores::{chi2, f_classif, f_regression, r_regression};
pub use selectors::FeatureSelection;
pub use variance::{VarianceMask, VarianceThreshold};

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
        projection::project(x, self.scores.len(), &self.indices)
    }

    /// Keep the input sparse, including explicitly stored zeros. CSR requires
    /// at least one column; inspect `indices` first for an empty discovery set.
    pub fn transform_sparse(&self, x: &CsrMatrix) -> Result<CsrMatrix> {
        let (n, p) = x.shape();
        if p != self.scores.len() || self.indices.is_empty() {
            return Err("expected matching widths and a nonempty CSR selection");
        }
        projection::check_indices(p, &self.indices)?;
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
        projection::check_indices(self.scores.len(), &self.indices)?;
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

    /// Reuse precomputed statistics across thresholds. NaN scores rank as
    /// `f64::MIN`; tests with an undefined p-value are never discoveries.
    pub fn select(&self, scores: Vector, pvalues: Vector) -> Result<Selected> {
        let indices = univariate::support(*self, &scores, &pvalues)?;
        Ok(Selected {
            indices,
            scores,
            pvalues,
        })
    }
}

/// Retain the k highest-scoring features, or all if k exceeds the width.
/// When a tie straddles the cutoff, retain the later columns.
pub struct SelectKBest(pub usize);
/// Keep scores above the interpolated percentile cutoff, filling tied
/// slots from the earliest features. The retained count can differ from
/// rounding the requested percentage of the training width.
pub struct SelectPercentile(pub f64);
/// Reject each null hypothesis with p-value strictly below alpha.
pub struct SelectFpr(pub f64);
/// Benjamini–Hochberg step-up control of false discovery rate.
/// At rank `k` the inclusive bound is `(alpha / width) * k`. Undefined
/// tests count toward the original width but are never selected.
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
