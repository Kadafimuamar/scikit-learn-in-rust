//! NumPy's nanvar sums each column twice. Changing the order of either
//! reduction can move the result across a strict cutoff.
use crate::{Axis, Matrix, Result, Vector, check_shape, reduction::column_sums};
use ndarray::{ArrayView1, Zip};
use rayon::prelude::*;

pub(super) fn variances(x: &Matrix, cap: bool) -> Result<Vector> {
    check_shape(x, x.ncols())?;
    // nanvar copies its input in memory order before replacing NaNs by
    // zeros. The fast axis gets pairwise sums, even with padded storage.
    let strides = x.strides();
    if x.ncols() == 1 || strides[0].unsigned_abs() < strides[1].unsigned_abs() {
        let columns = x.axis_iter(Axis(1));
        let values: Result<Vec<_>> = if x.len() < 65_536 || x.ncols() == 1 {
            columns.map(|col| column_variance(col, cap)).collect()
        } else {
            columns
                .into_par_iter()
                .map(|col| column_variance(col, cap))
                .collect()
        };
        return values.map(Vector::from_vec);
    }
    row_variances(x, cap)
}

fn column_variance(x: ArrayView1<'_, f64>, cap: bool) -> Result<f64> {
    let [total, n] = column_sums(x, |v| if v.is_nan() { [0., 0.] } else { [v, 1.] });
    if !total.is_finite() {
        return Err("infinite input or feature sum overflow");
    }
    if n == 0. {
        return Ok(f64::NAN);
    }
    let mean = total / n;
    let [scatter] = column_sums(x, |v| [if v.is_nan() { 0. } else { (v - mean).powi(2) }]);
    if !scatter.is_finite() {
        return Err("feature moments overflow");
    }
    let variance = scatter / n;
    if cap && n == x.len() as f64 {
        let (mut lo, mut hi) = (x[0], x[0]);
        for &v in x {
            lo = lo.min(v);
            hi = hi.max(v);
            if hi - lo >= variance {
                return Ok(variance);
            }
        }
        return Ok(hi - lo);
    }
    Ok(variance)
}

// Keep each accumulator in a register for four successive updates. The
// columns are independent; the additions *within* one column are ordered.
fn fold_rows<T>(
    x: &Matrix,
    sums: &mut Vector,
    aux: &mut [T],
    step: impl Fn(&mut f64, &mut T, f64),
) {
    let mut rows = x.outer_iter();
    while rows.len() >= 4 {
        let [a, b, c, d] = std::array::from_fn(|_| rows.next().unwrap());
        Zip::from(&mut *sums)
            .and(&mut *aux)
            .and(a)
            .and(b)
            .and(c)
            .and(d)
            .for_each(|sum, state, &a, &b, &c, &d| {
                for value in [a, b, c, d] {
                    step(sum, state, value);
                }
            });
    }
    for row in rows {
        Zip::from(&mut *sums)
            .and(&mut *aux)
            .and(row)
            .for_each(|sum, state, &v| step(sum, state, v));
    }
}

fn row_variances(x: &Matrix, cap: bool) -> Result<Vector> {
    let mut counts = vec![x.nrows(); x.ncols()];
    let mut means = Vector::zeros(x.ncols());
    // On complete data neither pass needs a mask. A NaN always spoils
    // its column sum; sampling the prefix just avoids a common retry.
    let mut missing = x.iter().take(256).any(|v| v.is_nan());
    if !missing {
        fold_rows(x, &mut means, &mut counts, |s, _, v| *s += v);
        missing = means.iter().any(|m| m.is_nan());
    }
    if missing {
        means.fill(0.);
        fold_rows(x, &mut means, &mut counts, |sum, n, value| {
            *sum += if value.is_nan() { 0. } else { value };
            *n -= usize::from(value.is_nan());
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
    let centers = means.as_slice_mut().unwrap();
    if missing {
        fold_rows(x, &mut v, centers, |sum, mean, value| {
            let d = if value.is_nan() { 0. } else { value - *mean };
            *sum += d * d;
        });
    } else {
        fold_rows(x, &mut v, centers, |sum, mean, value| {
            *sum += (value - *mean).powi(2)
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
        super::cap_at_range(x, &mut v, &counts);
    }
    Ok(v)
}
