//! Dense nanvar: omit missing values from both the sum and the divisor.
//! Keep ordinary deviations about the rounded mean, as for complete data.
use crate::{Matrix, Result, Vector};
use ndarray::Zip;

pub(super) fn variances(x: &Matrix, cap: bool) -> Result<Vector> {
    let mut counts = vec![0usize; x.ncols()];
    let mut means = Vector::zeros(x.ncols());
    // Mask the two contributions independently. This keeps accumulation
    // in row order, while adjacent features can be processed together.
    for row in x.rows() {
        Zip::from(&mut means)
            .and(counts.as_mut_slice())
            .and(row)
            .for_each(|sum, n, &value| {
                *sum += if value.is_nan() { 0. } else { value };
                *n += usize::from(!value.is_nan());
            });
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
        Zip::from(&mut v)
            .and(&means)
            .and(row)
            .for_each(|sum, &mean, &value| {
                let d = if value.is_nan() { 0. } else { value - mean };
                *sum += d * d;
            });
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
