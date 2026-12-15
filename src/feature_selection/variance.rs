//! Unsupervised column selection. Only a zero cutoff needs a range check.
use super::projection;
use crate::{
    Axis, Matrix, Result, Vector,
    csr::{CsrMatrix, Features},
    matrix_all,
    pipeline::{FitTransform, Transform},
    preprocessing::StandardScaler,
};
use ndarray::{ArrayView2, Zip};
use rayon::prelude::*;
mod missing;
mod sparse;

/// Keep features whose training statistic is strictly above the threshold.
///
/// At zero, cap population variance at the observed range. This removes
/// constants even when a rounded mean gives them a tiny positive variance.
/// Positive thresholds use the population variance directly.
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
            Features::Dense(x) => self.fit_with(|cap| dense_variances(x, cap)),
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

fn dense_variances(x: &Matrix, cap: bool) -> Result<Vector> {
    // Avoid an extra validation pass on complete matrices. A short prefix
    // can route common missing-data cases directly to per-column counts;
    // a NaN anywhere else will still invalidate the shared moments.
    if x.len() > 65_536 && x.iter().take(256).any(|v| v.is_nan()) {
        return missing::variances(x, cap);
    }
    let mut v = match StandardScaler::fit_uncorrected(x) {
        Ok(stats) => stats.variance(),
        Err(_) if !matrix_all(x.view(), |v| !v.is_nan()) => return missing::variances(x, cap),
        Err(err) => return Err(err),
    };
    if cap {
        cap_at_range(x, &mut v, None);
    }
    Ok(v)
}

// Scan rows together: checking every constant column separately can read
// the same cache lines many times. Only complete columns use these bounds.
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

fn cap_at_range(x: &Matrix, variances: &mut Vector, observed: Option<&[usize]>) {
    let complete = |j: usize| observed.is_none_or(|n| n[j] == x.nrows());
    let rows = (65_536 / x.ncols()).max(1);
    let (lo, hi) = if x.nrows() <= rows.max(32) {
        extrema(x.view())
    } else {
        // A prefix range is a lower bound on the full range. Often it
        // already covers every variance, so no further reads are needed.
        let (lo, hi) = extrema(x.slice_axis(Axis(0), (..32).into()));
        if (0..x.ncols()).all(|j| !complete(j) || variances[j] <= hi[j] - lo[j]) {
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
    for (j, v) in variances.iter_mut().enumerate() {
        if complete(j) {
            *v = v.min(hi[j] - lo[j]);
        }
    }
}
