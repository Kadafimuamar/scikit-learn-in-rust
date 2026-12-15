//! Unsupervised column selection. Only a zero cutoff needs a range check.
use super::projection;
use crate::{
    Matrix, Result, Vector,
    csr::{CsrMatrix, Features},
    pipeline::{FitTransform, Transform},
};
mod dense;
mod sparse;

/// Keep features whose training statistic is strictly above the threshold.
///
/// At zero, cap population variance at the observed range. This removes
/// constants even when a rounded mean gives them a tiny positive variance.
/// Positive thresholds use the population variance directly.
/// For dense input, summation follows the array layout as in NumPy's
/// `nanvar`. The last bits can change a strict cutoff decision.
/// NaNs are omitted per column. A missing reading makes its column's
/// range undefined, so even at zero the variance alone decides. A column
/// with no observations reports NaN and is never retained.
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
        match x.into() {
            Features::Dense(x) => self.fit_with(|cap| dense::variances(x, cap)),
            Features::Sparse(x) => self.fit_sparse(x),
        }
    }

    /// Fit either finite CSR or [`CsrMatrix::with_missing`] input.
    ///
    /// ```
    /// use sklearn_rust::{array, csr::CsrMatrix, feature_selection::VarianceThreshold};
    /// // First column: [missing, 4, implicit zero]. Second: [2, 1, implicit zero].
    /// let x = CsrMatrix::with_missing((3, 2), vec![0, 2, 4, 4],
    ///     vec![0, 1, 0, 1], vec![f64::NAN, 2., 4., 1.])?;
    /// let mask = VarianceThreshold(1.).fit_sparse(&x)?;
    /// assert_eq!(mask.variances(), &array![4., 2. / 3.]);
    /// let selected = mask.transform_sparse(&x)?;
    /// assert!(selected.row(0).next().unwrap().1.is_nan());
    /// # Ok::<(), sklearn_rust::Error>(())
    /// ```
    pub fn fit_sparse<const ALLOW_NAN: bool>(
        &self,
        x: &CsrMatrix<ALLOW_NAN>,
    ) -> Result<VarianceMask> {
        self.fit_with(|cap| sparse::variances(x, cap))
    }

    fn fit_with(&self, compute: impl FnOnce(bool) -> Result<Vector>) -> Result<VarianceMask> {
        if !self.0.is_finite() || self.0 < 0. {
            return Err("threshold must be finite and nonnegative");
        }
        let variances = compute(self.0 == 0.)?;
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
    /// Apply the learned selection, preserving dense NaNs and rejecting infinities.
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        projection::project_with(
            x,
            self.variances.len(),
            &self.indices,
            |v| !v.is_infinite(),
            "X must not contain infinity",
        )
    }
    /// Select columns without densifying, preserving stored zeros and NaNs.
    pub fn transform_sparse<const ALLOW_NAN: bool>(
        &self,
        x: &CsrMatrix<ALLOW_NAN>,
    ) -> Result<CsrMatrix<ALLOW_NAN>> {
        x.select_columns(self.variances.len(), &self.indices)
    }
    /// Restore the training width from finite selected values. Discarded
    /// measurements are replaced by zero.
    pub fn inverse_transform(&self, z: &Matrix) -> Result<Matrix> {
        projection::restore(z, self.variances.len(), &self.indices)
    }
    /// Restore original column numbers without changing stored values.
    /// Discarded zeros stay implicit, even in rows with stored NaNs.
    pub fn inverse_transform_sparse<const ALLOW_NAN: bool>(
        &self,
        z: &CsrMatrix<ALLOW_NAN>,
    ) -> Result<CsrMatrix<ALLOW_NAN>> {
        z.restore_columns(self.variances.len(), &self.indices)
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
