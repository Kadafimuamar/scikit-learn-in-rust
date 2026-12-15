//! CSR statistics for [`VarianceThreshold`](super::VarianceThreshold).
//! Two visits per stored value and O(width) workspace. Absent entries
//! are observed zeros. Only explicitly stored NaNs reduce the divisor.
use crate::{Result, Vector, csr::CsrMatrix, preprocessing::correct_scatter};

// Keep the fields accessed together in each pass in one cache-friendly
// record. The extrema are no longer needed once the range is known.
#[derive(Clone)]
struct Readings {
    sum: f64,
    present: usize,
    lo: f64,
    hi: f64,
}

impl Readings {
    fn range(&self, rows: usize) -> f64 {
        if self.present < rows {
            self.hi.max(0.) - self.lo.min(0.)
        } else {
            self.hi - self.lo
        }
    }

    fn center(self, count: usize) -> Centered {
        Centered {
            mean: if count == 0 {
                0.
            } else {
                self.sum / count as f64
            },
            zeros: count - self.present,
            residual: 0.,
            scatter: 0.,
        }
    }
}

struct Centered {
    mean: f64,
    zeros: usize,
    residual: f64,
    scatter: f64,
}

impl Centered {
    fn statistic(mut self, count: usize, bound: f64) -> Result<f64> {
        if count == 0 {
            return Ok(f64::NAN);
        }
        // Add the implicit residuals in one step. When the column is
        // fully stored, avoid 0 * mean²: the square alone can overflow.
        if self.zeros != 0 {
            self.residual -= self.zeros as f64 * self.mean;
            self.scatter += self.zeros as f64 * self.mean.powi(2);
        }
        let n = count as f64;
        let variance = correct_scatter(self.scatter, self.residual, n) / n;
        if !variance.is_finite() {
            return Err("feature moments overflow");
        }
        Ok(variance.min(bound))
    }
}

pub(super) fn variances<const ALLOW_NAN: bool>(
    x: &CsrMatrix<ALLOW_NAN>,
    cap: bool,
) -> Result<Vector> {
    let (rows, width) = x.shape();
    let empty = Readings {
        sum: 0.,
        present: 0,
        lo: f64::INFINITY,
        hi: f64::NEG_INFINITY,
    };
    let mut columns = vec![empty; width];
    let mut missing = if ALLOW_NAN {
        vec![0usize; width]
    } else {
        Vec::new()
    };
    for (j, v) in x.entries() {
        if ALLOW_NAN && v.is_nan() {
            missing[j] += 1;
            continue;
        }
        let col = &mut columns[j];
        col.present += 1;
        col.sum += v;
        if cap {
            col.lo = col.lo.min(v);
            col.hi = col.hi.max(v);
        }
    }
    let observed = |j: usize| if ALLOW_NAN { rows - missing[j] } else { rows };
    // Store the range in the output until we have the variance. A missing
    // observation makes the range undefined, so leave the cap unbounded.
    let mut output = vec![f64::INFINITY; width];
    let mut centered: Vec<_> = columns
        .into_iter()
        .enumerate()
        .map(|(j, col)| {
            let count = observed(j);
            if cap && count == rows {
                output[j] = col.range(rows);
            }
            col.center(count)
        })
        .collect();
    for (j, v) in x.entries() {
        let col = &mut centered[j];
        // A stored NaN contributes zero *residual*, not the residual
        // of an observed zero. Keep the two sums in storage order.
        let d = if ALLOW_NAN && v.is_nan() {
            0.
        } else {
            v - col.mean
        };
        col.residual += d;
        col.scatter += d * d;
    }
    for (j, col) in centered.into_iter().enumerate() {
        output[j] = col.statistic(observed(j), output[j])?;
    }
    Ok(output.into())
}
