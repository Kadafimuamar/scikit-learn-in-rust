//! Euclidean *lengths* for clustering and nearest-neighbor graphs.
//! Keep the dense summation order, including any unpaired suffix.
use crate::{csr::Features, euclidean};

pub(crate) fn row_distance(x: Features<'_>, i: usize, y: Features<'_>, j: usize) -> f64 {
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

// Both reductions are insensitive to the sign of a difference.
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
        (Features::Dense(_), Features::Dense(_)) => unreachable!(),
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
