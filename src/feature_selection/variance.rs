//! Unsupervised column selection. Only a zero cutoff needs a range check.
use super::projection;
use crate::{
    Axis, Matrix, Result, Vector,
    csr::{CsrMatrix, Features},
    pipeline::{FitTransform, Transform},
    preprocessing::StandardScaler,
};
use ndarray::{ArrayView2, Zip};
use rayon::prelude::*;
mod sparse;

/// Keep features whose training statistic is strictly above the threshold.
///
/// At zero, cap population variance at the observed range. This removes
/// constants even when a rounded mean gives them a tiny positive variance.
/// Positive thresholds use the population variance directly.
/// For CSR, implicit zeros count as observations and variance uses
/// corrected two-pass scatter. Neither training nor projection densifies.
///
/// ```
/// use sklearn_rust::{array, feature_selection::VarianceThreshold};
/// let x = array![[-10., 1., 7.], [10., 2., 7.]];
/// let mask = VarianceThreshold(0.).fit(&x)?;
/// assert_eq!(mask.variances(), &array![20., 0.25, 0.]);
/// assert_eq!(mask.transform(&array![[3., 4., 99.]])?, array![[3., 4.]]);
/// assert_eq!(VarianceThreshold(0.25).fit(&x)?.indices(), &[0]);
/// # Ok::<(), sklearn_rust::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Default)]
pub struct VarianceThreshold(pub f64);

/// A fixed selection in the original column order.
pub struct VarianceMask {
    variances: Vector,
    indices: Vec<usize>,
}

impl VarianceThreshold {
    /// Fit on dense or CSR training rows. An empty selection is an error.
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<VarianceMask> {
        if !self.0.is_finite() || self.0 < 0. {
            return Err("threshold must be finite and nonnegative");
        }
        let variances = match x.into() {
            Features::Dense(x) => {
                let mut v = StandardScaler::fit_uncorrected(x)?.variance();
                if self.0 == 0. {
                    cap_at_range(x, &mut v);
                }
                v
            }
            Features::Sparse(x) => sparse::variances(x, self.0 == 0.)?,
        };
        let indices: Vec<_> = variances
            .iter()
            .enumerate()
            .filter_map(|(j, &v)| (v > self.0).then_some(j))
            .collect();
        if indices.is_empty() {
            return Err("no features exceed the variance threshold");
        }
        Ok(VarianceMask { variances, indices })
    }
}

impl VarianceMask {
    /// Per-feature training statistics, range-capped at a zero cutoff.
    pub fn variances(&self) -> &Vector {
        &self.variances
    }
    /// Zero-based indices of the retained columns.
    pub fn indices(&self) -> &[usize] {
        &self.indices
    }
    /// Apply the learned selection to finite rows with the training width.
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        projection::project(x, self.variances.len(), &self.indices)
    }
    /// Select columns without densifying, preserving stored zeros.
    pub fn transform_sparse(&self, x: &CsrMatrix) -> Result<CsrMatrix> {
        projection::project_sparse(x, self.variances.len(), &self.indices)
    }
    /// Restore the training width. Discarded measurements are replaced by zero.
    pub fn inverse_transform(&self, z: &Matrix) -> Result<Matrix> {
        projection::restore(z, self.variances.len(), &self.indices)
    }
    /// Restore original column numbers, leaving discarded zeros implicit.
    pub fn inverse_transform_sparse(&self, z: &CsrMatrix) -> Result<CsrMatrix> {
        projection::restore_sparse(z, self.variances.len(), &self.indices)
    }
}

impl FitTransform<Matrix> for VarianceThreshold {
    type Output = Matrix;
    type Fitted = VarianceMask;
    fn fit(&self, x: &Matrix) -> Result<VarianceMask> {
        self.fit(x)
    }
}

impl Transform<Matrix> for VarianceMask {
    type Output = Matrix;
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        self.transform(x)
    }
}

// Scan rows together: checking every constant column separately can read
// the same cache lines many times. The moments pass already checked finiteness.
fn extrema(x: ArrayView2<'_, f64>) -> (Vector, Vector) {
    let mut lo = x.row(0).to_owned();
    let mut hi = lo.clone();
    for row in x.rows().into_iter().skip(1) {
        Zip::from(&mut lo)
            .and(&mut hi)
            .and(row)
            .for_each(|a, b, &v| {
                *a = a.min(v);
                *b = b.max(v);
            });
    }
    (lo, hi)
}

fn cap_at_range(x: &Matrix, variances: &mut Vector) {
    let rows = (65_536 / x.ncols()).max(1);
    let (lo, hi) = if x.nrows() <= rows.max(32) {
        extrema(x.view())
    } else {
        // A prefix range is a lower bound on the full range. Often it
        // already covers every variance, so no further reads are needed.
        let (lo, hi) = extrema(x.slice_axis(Axis(0), (..32).into()));
        if Zip::from(&*variances)
            .and(&lo)
            .and(&hi)
            .all(|&v, &a, &b| v <= b - a)
        {
            return;
        }
        x.axis_chunks_iter(Axis(0), rows)
            .into_par_iter()
            .map(extrema)
            .reduce_with(|(mut lo, mut hi), (a, b)| {
                lo.zip_mut_with(&a, |v, &w| *v = v.min(w));
                hi.zip_mut_with(&b, |v, &w| *v = v.max(w));
                (lo, hi)
            })
            .unwrap()
    };
    Zip::from(variances)
        .and(&lo)
        .and(&hi)
        .for_each(|v, &a, &b| *v = v.min(b - a));
}
