//! Unsupervised column selection. Only a zero cutoff needs a range check.
use crate::{Axis, Matrix, Result, Vector, check, preprocessing::StandardScaler};
use ndarray::{ArrayView2, Zip};
use rayon::prelude::*;

/// Keep features whose training statistic is strictly above the threshold.
///
/// At zero, cap population variance at the observed range. This removes
/// constants even when a rounded mean gives them a tiny positive variance.
/// Positive thresholds use the population variance directly.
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
pub struct VarianceThreshold(pub f64);

/// A fixed selection in the original column order.
pub struct VarianceMask {
    variances: Vector,
    indices: Vec<usize>,
}

impl VarianceThreshold {
    /// Fit on finite training rows. An empty selection is an error.
    pub fn fit(&self, x: &Matrix) -> Result<VarianceMask> {
        if !self.0.is_finite() || self.0 < 0. {
            return Err("threshold must be finite and nonnegative");
        }
        let mut variances = StandardScaler::fit_uncorrected(x)?.variance();
        if self.0 == 0. {
            cap_at_range(x, &mut variances);
        }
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
        check(x, self.variances.len())?;
        Ok(x.select(Axis(1), &self.indices))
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
