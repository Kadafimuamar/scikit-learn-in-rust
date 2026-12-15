//! Two visits per stored value and O(width) workspace. A missing CSR
//! entry is an observed zero, even in a row with no stored entries.
use crate::{Result, Vector, csr::CsrMatrix, preprocessing::correct_scatter};

// Each random column lookup brings the state for both passes together.
#[derive(Clone, Default)]
struct Column {
    mean: f64,
    stored: usize,
    residual: f64,
    scatter: f64,
}

pub(super) fn variances(x: &CsrMatrix, cap: bool) -> Result<Vector> {
    let (rows, width) = x.shape();
    let n = rows as f64;
    let mut columns = vec![Column::default(); width];
    let mut ranges = cap.then(|| vec![(f64::INFINITY, f64::NEG_INFINITY); width]);
    for (j, v) in x.entries() {
        let col = &mut columns[j];
        col.mean += v;
        col.stored += 1;
        if let Some(ranges) = &mut ranges {
            let (lo, hi) = &mut ranges[j];
            *lo = lo.min(v);
            *hi = hi.max(v);
        }
    }
    for col in &mut columns {
        col.mean /= n;
    }
    for (j, v) in x.entries() {
        let col = &mut columns[j];
        let d = v - col.mean;
        col.residual += d;
        col.scatter += d * d;
    }
    let mut output = Vec::with_capacity(width);
    for (j, mut col) in columns.into_iter().enumerate() {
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
        if let Some(ranges) = &ranges {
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
