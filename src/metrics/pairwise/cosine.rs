//! Normalize dot products without copying the inputs. Work on the same
//! bounded row blocks for a full matrix and for a kernel projection.
use crate::csr::Features;
use ndarray::{ArrayViewMut2, linalg::general_mat_mul, s};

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
    right_unscaled: bool,
}

impl Norms {
    pub(super) fn new(x: Features<'_>, y: Features<'_>) -> Self {
        let lengths = |a: Features<'_>| {
            (0..a.shape().0)
                .map(|i| Norm::for_row(a, i))
                .collect::<Vec<_>>()
        };
        let right = lengths(y);
        Self {
            left: lengths(x),
            right_unscaled: right.iter().all(|n| n.scale == 1.),
            right,
        }
    }

    pub(super) fn fill(
        &self,
        x: Features<'_>,
        y: Features<'_>,
        start: usize,
        mut block: ArrayViewMut2<'_, f64>,
    ) {
        let end = start + block.nrows();
        let left = &self.left[start..end];
        if let (Features::Dense(a), Features::Dense(b)) = (x, y)
            && self.right_unscaled
            && left.iter().all(|n| n.scale == 1.)
        {
            general_mat_mul(1., &a.slice(s![start..end, ..]), &b.t(), 0., &mut block);
            for (mut row, u) in block.rows_mut().into_iter().zip(left) {
                for (entry, v) in row.iter_mut().zip(&self.right) {
                    *entry /= u.length * v.length;
                }
            }
        } else {
            for ((i, j), entry) in block.indexed_iter_mut() {
                let (u, v) = (left[i], self.right[j]);
                let dot = if u.scale == 1. && v.scale == 1. {
                    products(x, start + i, y, j, |a, b| a * b)
                } else {
                    products(x, start + i, y, j, |a, b| (a / u.scale) * (b / v.scale))
                };
                *entry = dot / (u.length * v.length);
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
        (Features::Dense(_), Features::Dense(_)) => super::sum(x, i, y, j, product),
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
