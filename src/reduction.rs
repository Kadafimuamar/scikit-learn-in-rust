//! Compensation for scalar sums and NumPy-compatible fast-axis reductions.
//! StandardTargetScaler and the fast-axis path of VarianceThreshold
//! need the same addition order for a packed or strided logical column.
use ndarray::ArrayView1;
use std::array;

/// Neumaier's correction for a rounded `sum = a + b` (also for `a + (-b)`).
pub(crate) fn roundoff(a: f64, b: f64, sum: f64) -> f64 {
    if a.abs() >= b.abs() {
        (a - sum) + b
    } else {
        (b - sum) + a
    }
}

fn add<const N: usize>(a: [f64; N], b: [f64; N]) -> [f64; N] {
    array::from_fn(|i| a[i] + b[i])
}

// NumPy 2.3 reduces blocks of at most 128 values in eight lanes and
// bisects longer spans at a multiple of eight. Include any tail *after*
// combining the lanes. These details affect decisions near a cutoff.
fn pairwise<const N: usize>(
    start: usize,
    len: usize,
    read: &impl Fn(usize) -> [f64; N],
) -> [f64; N] {
    if len > 128 {
        let left = (len / 2) & !7;
        return add(
            pairwise(start, left, read),
            pairwise(start + left, len - left, read),
        );
    }
    let end = start + len;
    let mut i = start;
    let mut sum = [-0.; N];
    if len >= 8 {
        let mut lanes: [_; 8] = array::from_fn(|k| read(i + k));
        i += 8;
        while i + 8 <= end {
            for (k, lane) in lanes.iter_mut().enumerate() {
                *lane = add(*lane, read(i + k));
            }
            i += 8;
        }
        let [a, b, c, d, e, f, g, h] = lanes;
        sum = add(add(add(a, b), add(c, d)), add(add(e, f), add(g, h)));
    }
    for j in i..end {
        sum = add(sum, read(j));
    }
    sum
}

/// Accumulate one or more statistics per observation without storing
/// intermediate columns. One reduction spans the whole logical column;
/// restarting at a buffer boundary can move a high-offset mean by an ULP.
pub(crate) fn column_sums<const N: usize>(
    x: ArrayView1<'_, f64>,
    terms: impl Fn(f64) -> [f64; N],
) -> [f64; N] {
    add([0.; N], pairwise(0, x.len(), &|i| terms(x[i])))
}
