//! Row lengths for clustering and nearest-neighbor graphs.
//! Keep the dense summation order, including any unpaired suffix.
use crate::{csr::Features, euclidean};

pub(crate) fn euclidean_distance(x: Features<'_>, i: usize, y: Features<'_>, j: usize) -> f64 {
    if let (Features::Dense(a), Features::Dense(b)) = (x, y) {
        return euclidean(a.row(i), b.row(j));
    }
    let squared = fold_deltas(x, i, y, j, |sum, d| sum + d * d);
    if squared.is_normal() {
        squared.sqrt()
    } else {
        // A zero sum can hide a separation, even between two nonempty
        // rows with identical large entries. Retry the differences themselves.
        fold_deltas(x, i, y, j, f64::hypot)
    }
}

// The caller has validated finite p >= 1. Only rescale when the direct
// powered sum is unreliable, preserving ordinary dense results.
pub(crate) fn minkowski_distance(
    x: Features<'_>,
    i: usize,
    y: Features<'_>,
    j: usize,
    p: f64,
) -> f64 {
    if p == 1. {
        return fold_deltas(x, i, y, j, |s, d| s + d.abs());
    }
    if p == 2. {
        return euclidean_distance(x, i, y, j);
    }
    let powered = fold_deltas(x, i, y, j, |s, d| s + d.abs().powf(p));
    if powered.is_normal() {
        return powered.powf(1. / p);
    }
    // Scale the gaps, not the coordinates: huge shared values can cancel.
    let scale = fold_deltas(x, i, y, j, |s, d| s.max(d.abs()));
    if scale == 0. || !scale.is_finite() {
        return scale;
    }
    let normalized = fold_deltas(x, i, y, j, |s, d| s + (d.abs() / scale).powf(p));
    scale * normalized.powf(1. / p)
}

// These reductions are insensitive to the sign of a difference.
fn fold_deltas(
    x: Features<'_>,
    i: usize,
    y: Features<'_>,
    j: usize,
    step: impl Fn(f64, f64) -> f64,
) -> f64 {
    let mut sum = 0.;
    let (dense, sparse) = match (x, y) {
        (Features::Sparse(a), Features::Sparse(b)) => {
            let mut right = b.row(j).peekable();
            for (col, u) in a.row(i) {
                while let Some((_, v)) = right.next_if(|&(k, _)| k < col) {
                    sum = step(sum, v);
                }
                let v = right.next_if(|&(k, _)| k == col).map_or(0., |(_, v)| v);
                sum = step(sum, u - v);
            }
            return right.fold(sum, |s, (_, v)| step(s, v));
        }
        (Features::Dense(a), Features::Sparse(b)) => (a.row(i), b.row(j)),
        (Features::Sparse(a), Features::Dense(b)) => (b.row(j), a.row(i)),
        (Features::Dense(a), Features::Dense(b)) => {
            return a
                .row(i)
                .iter()
                .zip(b.row(j))
                .fold(0., |s, (u, v)| step(s, u - v));
        }
    };
    // Walk each gap as a run of dense values, without testing membership
    // at every column. Iteration also supports non-contiguous dense rows.
    let mut values = dense.iter().copied();
    let mut start = 0;
    for (col, v) in sparse {
        sum = values.by_ref().take(col - start).fold(sum, &step);
        sum = step(sum, values.next().unwrap() - v);
        start = col + 1;
    }
    values.fold(sum, step)
}
