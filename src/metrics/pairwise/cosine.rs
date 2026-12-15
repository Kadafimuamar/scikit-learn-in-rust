//! Normalize dot products in bounded blocks, both for a full matrix
//! and for a kernel projection. Sparse inputs stay sparse.
use crate::{
    Matrix,
    csr::{CsrMatrix, Features},
};
use ndarray::{ArrayViewMut2, Axis, linalg::general_mat_mul, s};

#[derive(Clone, Copy)]
struct Norm {
    scale: f64,
    length: f64,
}

impl Norm {
    fn for_row(features: Features<'_>, row: usize) -> Self {
        let mut largest = 0.0_f64;
        features.visit(row, |_, v| largest = largest.max(v.abs()));
        if largest == 0. {
            // Every dot product is zero. Use a unit divisor so it stays zero.
            return Self {
                scale: 1.,
                length: 1.,
            };
        }
        // For ordinary rows, the largest square is at least 1e-280 and
        // even 2^64 terms of size 1e280 cannot overflow the dot product.
        // Otherwise divide directly: 1 / a subnormal scale can overflow.
        let mut squares = 0.;
        let scale = if (1e-140..=1e140).contains(&largest) {
            features.visit(row, |_, v| squares += v * v);
            1.
        } else {
            features.visit(row, |_, v| squares += (v / largest).powi(2));
            largest
        };
        Self {
            scale,
            length: squares.sqrt(),
        }
    }
}

pub(super) struct Norms {
    left: Vec<Norm>,
    right: Vec<Norm>,
    by_feature: Option<CsrMatrix>,
}

impl Norms {
    pub(super) fn new(x: Features<'_>, y: Features<'_>) -> Self {
        let lengths = |a: Features<'_>| {
            (0..a.shape().0)
                .map(|i| Norm::for_row(a, i))
                .collect::<Vec<_>>()
        };
        // Reuse a column index across queries when it fits in 1 MiB,
        // including the temporary write offsets in CsrMatrix::transpose.
        // For very wide or large catalogs, intersect the two rows directly.
        let by_feature = match (x, y) {
            (Features::Sparse(a), Features::Sparse(b))
                if a.shape().0 >= 16 && b.nnz().saturating_add(b.shape().1) < 65_536 =>
            {
                Some(b.transpose())
            }
            _ => None,
        };
        Self {
            left: lengths(x),
            right: lengths(y),
            by_feature,
        }
    }

    pub(super) fn fill(
        &self,
        x: Features<'_>,
        y: Features<'_>,
        start: usize,
        mut block: ArrayViewMut2<'_, f64>,
    ) {
        let left = &self.left[start..start + block.nrows()];
        match (x, y, &self.by_feature) {
            (Features::Sparse(a), _, Some(columns)) => {
                indexed(a, start, columns, left, &self.right, block.view_mut());
            }
            (Features::Dense(a), Features::Dense(b), _) => {
                dense(a, start, b, left, &self.right, block.view_mut());
            }
            _ => {
                // Each scalar dot product is complete, so normalize it
                // immediately instead of walking the output a second time.
                for ((i, j), entry) in block.indexed_iter_mut() {
                    let (u, v) = (left[i], self.right[j]);
                    let dot = if u.scale == 1. && v.scale == 1. {
                        products(x, start + i, y, j, |a, b| a * b)
                    } else {
                        products(x, start + i, y, j, |a, b| (a / u.scale) * (b / v.scale))
                    };
                    *entry = dot / (u.length * v.length);
                }
                return;
            }
        }
        for (mut row, u) in block.rows_mut().into_iter().zip(left) {
            for (entry, v) in row.iter_mut().zip(&self.right) {
                *entry /= u.length * v.length;
            }
        }
    }
}

fn indexed(
    a: &CsrMatrix,
    start: usize,
    columns: &CsrMatrix,
    left: &[Norm],
    right: &[Norm],
    mut block: ArrayViewMut2<'_, f64>,
) {
    // The caller can reuse the same output block for many queries.
    block.fill(0.);
    for (i, mut row) in block.rows_mut().into_iter().enumerate() {
        for (k, value) in a.row(start + i) {
            let u = value / left[i].scale;
            for (j, v) in columns.row(k) {
                row[j] += u * (v / right[j].scale);
            }
        }
    }
}

fn dense(
    a: &Matrix,
    start: usize,
    b: &Matrix,
    left: &[Norm],
    right: &[Norm],
    mut block: ArrayViewMut2<'_, f64>,
) {
    // Limit the packed right-hand workspace per worker. An extreme row
    // on the right only needs a scalar fallback in its own tile.
    const TILE: usize = 128;
    let rows = a.slice(s![start..start + block.nrows(), ..]);
    let direct = left.iter().all(|n| n.scale == 1.);
    for (index, mut tile) in block.axis_chunks_iter_mut(Axis(1), TILE).enumerate() {
        let offset = index * TILE;
        let range = offset..offset + tile.ncols();
        if direct && right[range.clone()].iter().all(|n| n.scale == 1.) {
            general_mat_mul(1., &rows, &b.slice(s![range, ..]).t(), 0., &mut tile);
        } else {
            for ((i, j), entry) in tile.indexed_iter_mut() {
                let v = right[offset + j];
                *entry = super::sum(a.into(), start + i, b.into(), offset + j, |x, y| {
                    (x / left[i].scale) * (y / v.scale)
                });
            }
        }
    }
}

// Unlike a distance, a product vanishes whenever *either* operand is
// zero. Only shared coordinates matter. Keep each scale on its own side.
fn products(
    x: Features<'_>,
    i: usize,
    y: Features<'_>,
    j: usize,
    product: impl Fn(f64, f64) -> f64,
) -> f64 {
    match (x, y) {
        (Features::Dense(_), Features::Dense(_)) => unreachable!(),
        (Features::Sparse(a), Features::Dense(b)) => {
            a.row(i).map(|(k, u)| product(u, b[[j, k]])).sum()
        }
        (Features::Dense(a), Features::Sparse(b)) => {
            b.row(j).map(|(k, v)| product(a[[i, k]], v)).sum()
        }
        (Features::Sparse(a), Features::Sparse(b)) => {
            let mut right = b.row(j).peekable();
            let mut total = 0.;
            for (k, u) in a.row(i) {
                while right.next_if(|&(l, _)| l < k).is_some() {}
                if let Some((_, v)) = right.next_if(|&(l, _)| l == k) {
                    total += product(u, v);
                } else if right.peek().is_none() {
                    break;
                }
            }
            total
        }
    }
}
