//! Dense statistics for [`VarianceThreshold`](super::VarianceThreshold).
//! NumPy's `nanvar` sums each column twice. Changing the order of either
//! reduction can move the result across a strict cutoff.
use crate::{Axis, Matrix, Result, Vector, check_shape, reduction::column_sums};
use ndarray::{ArrayView1, ArrayView2, Zip};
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
    x: ArrayView2<'_, f64>,
    sums: &mut [f64],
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
    let mut means = vec![0.; x.ncols()];
    let mut v = vec![0.; x.ncols()];
    // A NaN always spoils the plain sum. Save the running sums in the
    // output buffer, so even a late NaN only retries one block. Never
    // start the next block at zero: it continues the same ordered fold.
    let mut missing = false;
    let rows = (65_536 / x.ncols()).max(256);
    for block in x.axis_chunks_iter(Axis(0), rows) {
        if !missing {
            v.copy_from_slice(&means);
            fold_rows(block, &mut means, &mut counts, |s, _, v| *s += v);
            if !means.iter().any(|s| s.is_nan()) {
                continue;
            }
            means.copy_from_slice(&v);
            missing = true;
        }
        fold_rows(block, &mut means, &mut counts, |sum, n, value| {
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
    v.fill(0.);
    if missing {
        fold_rows(x.view(), &mut v, &mut means, |sum, mean, value| {
            let d = if value.is_nan() { 0. } else { value - *mean };
            *sum += d * d;
        });
    } else {
        fold_rows(x.view(), &mut v, &mut means, |sum, mean, value| {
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
        cap_at_range(x, &mut v, &counts);
    }
    Ok(Vector::from_vec(v))
}

// Unlike the sums, extrema can be computed independently on row blocks.
fn extrema(x: ArrayView2<'_, f64>) -> (Vec<f64>, Vec<f64>) {
    let mut lo = vec![f64::INFINITY; x.ncols()];
    let mut hi = vec![f64::NEG_INFINITY; x.ncols()];
    fold_rows(x, &mut lo, &mut hi, |a, b, v| {
        *a = a.min(v);
        *b = b.max(v);
    });
    (lo, hi)
}

fn cap_at_range(x: &Matrix, variances: &mut [f64], observed: &[usize]) {
    let complete = |j: usize| observed[j] == x.nrows();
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
                for j in 0..lo.len() {
                    lo[j] = lo[j].min(a[j]);
                    hi[j] = hi[j].max(b[j]);
                }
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
