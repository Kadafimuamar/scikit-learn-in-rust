//! Dense nanvar: omit missing values from both the sum and the divisor.
//! Keep ordinary deviations about the rounded mean, as for complete data.
use crate::{Matrix, Result, Vector};

pub(super) fn variances(x: &Matrix, cap: bool) -> Result<Vector> {
    let mut counts = vec![0usize; x.ncols()];
    let mut means = vec![0.; x.ncols()];
    for row in x.rows() {
        for (j, &v) in row.iter().enumerate() {
            if !v.is_nan() {
                means[j] += v;
                counts[j] += 1;
            }
        }
    }
    for (mean, &n) in means.iter_mut().zip(&counts) {
        if !mean.is_finite() {
            return Err("infinite input or feature sum overflow");
        }
        if n != 0 {
            *mean /= n as f64;
        }
    }
    let mut v = Vector::zeros(x.ncols());
    for row in x.rows() {
        for (j, &value) in row.iter().enumerate() {
            if !value.is_nan() {
                v[j] += (value - means[j]).powi(2);
            }
        }
    }
    for (sum, &n) in v.iter_mut().zip(&counts) {
        if !sum.is_finite() {
            return Err("feature moments overflow");
        }
        *sum = if n == 0 { f64::NAN } else { *sum / n as f64 };
    }
    // np.ptp propagates NaNs. The minimum with an undefined range
    // therefore leaves that column's observed variance alone.
    if cap && counts.contains(&x.nrows()) {
        super::cap_at_range(x, &mut v, Some(&counts));
    }
    Ok(v)
}
