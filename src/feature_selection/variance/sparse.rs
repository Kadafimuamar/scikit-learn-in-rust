//! Two visits per stored value and O(width) workspace. Absent entries
//! are observed zeros. Only explicitly stored NaNs reduce the divisor.
use crate::{Result, Vector, csr::CsrMatrix, preprocessing::correct_scatter};

// Each random column lookup brings the state for both passes together.
#[derive(Clone, Default)]
struct Column {
    mean: f64,
    stored: usize,
    residual: f64,
    scatter: f64,
}

pub(super) fn variances<const ALLOW_NAN: bool>(
    x: &CsrMatrix<ALLOW_NAN>,
    cap: bool,
) -> Result<Vector> {
    let (rows, width) = x.shape();
    let mut columns = vec![Column::default(); width];
    let mut missing = if ALLOW_NAN {
        vec![0usize; width]
    } else {
        Vec::new()
    };
    let mut ranges = cap.then(|| vec![(f64::INFINITY, f64::NEG_INFINITY); width]);
    for (j, v) in x.entries() {
        let col = &mut columns[j];
        col.stored += 1;
        if ALLOW_NAN && v.is_nan() {
            missing[j] += 1;
            continue;
        }
        col.mean += v;
        if let Some(ranges) = &mut ranges {
            let (lo, hi) = &mut ranges[j];
            *lo = lo.min(v);
            *hi = hi.max(v);
        }
    }
    let observed = |j: usize| if ALLOW_NAN { rows - missing[j] } else { rows };
    for (j, col) in columns.iter_mut().enumerate() {
        let count = observed(j);
        if count != 0 {
            col.mean /= count as f64;
        }
    }
    for (j, v) in x.entries() {
        if ALLOW_NAN && v.is_nan() {
            continue;
        }
        let col = &mut columns[j];
        let d = v - col.mean;
        col.residual += d;
        col.scatter += d * d;
    }
    let mut output = Vec::with_capacity(width);
    for (j, mut col) in columns.into_iter().enumerate() {
        let count = observed(j);
        if count == 0 {
            output.push(f64::NAN);
            continue;
        }
        let n = count as f64;
        // Add the implicit residuals in one step. When the column is
        // fully stored, avoid 0 * mean²: the square alone can overflow.
        let zeros = rows - col.stored;
        if zeros != 0 {
            col.residual -= zeros as f64 * col.mean;
            col.scatter += zeros as f64 * col.mean.powi(2);
        }
        let mut variance = correct_scatter(col.scatter, col.residual, n) / n;
        if !variance.is_finite() {
            return Err("feature moments overflow");
        }
        // One missing observation makes the range undefined. The pinned
        // selector then takes the variance of just the observed values.
        if count == rows
            && let Some(ranges) = &ranges
        {
            let (mut lo, mut hi) = ranges[j];
            if zeros != 0 {
                lo = lo.min(0.);
                hi = hi.max(0.);
            }
            variance = variance.min(hi - lo);
        }
        output.push(variance);
    }
    Ok(output.into())
}
