//! Two visits per stored value and O(width) workspace. A missing CSR
//! entry is an observed zero, even in a row with no stored entries.
use crate::{Result, Vector, csr::CsrMatrix};

pub(super) fn variances(x: &CsrMatrix, cap: bool) -> Result<Vector> {
    let (rows, width) = x.shape();
    let n = rows as f64;
    let mut means = vec![0.; width];
    let mut counts = vec![0usize; width];
    let mut ranges = cap.then(|| vec![(f64::INFINITY, f64::NEG_INFINITY); width]);
    for i in 0..rows {
        for (j, v) in x.row(i) {
            means[j] += v;
            counts[j] += 1;
            if let Some(ranges) = &mut ranges {
                let (lo, hi) = &mut ranges[j];
                *lo = lo.min(v);
                *hi = hi.max(v);
            }
        }
    }
    for mean in &mut means {
        *mean /= n;
    }
    let mut residuals = vec![0.; width];
    let mut scatter = vec![0.; width];
    for i in 0..rows {
        for (j, v) in x.row(i) {
            let d = v - means[j];
            residuals[j] += d;
            scatter[j] += d * d;
        }
    }
    for j in 0..width {
        // Add the implicit residuals in one step. When the column is
        // fully stored, avoid 0 * mean²: the square alone can overflow.
        let zeros = rows - counts[j];
        if zeros != 0 {
            residuals[j] -= zeros as f64 * means[j];
            scatter[j] += zeros as f64 * means[j].powi(2);
        }
        let r = residuals[j];
        let correction = if r.abs() <= f64::MAX.sqrt() {
            r * r / n
        } else {
            (r / n) * r
        };
        let variance = (scatter[j] - correction) / n;
        if !variance.is_finite() {
            return Err("feature moments overflow");
        }
        scatter[j] = variance.max(0.);
        if let Some(ranges) = &ranges {
            let (mut lo, mut hi) = ranges[j];
            if zeros != 0 {
                lo = lo.min(0.);
                hi = hi.max(0.);
            }
            scatter[j] = scatter[j].min(hi - lo);
        }
    }
    Ok(scatter.into())
}
