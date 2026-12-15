//! Only the first layer sees the feature storage. A selected CSR batch
//! borrows row IDs, so neither forward nor reverse products need dense X.
use crate::{
    Axis, Matrix, Result, check,
    csr::{CsrMatrix, Features},
};
use ndarray::ArrayView2;

#[derive(Clone, Copy)]
pub(super) enum Batch<'a> {
    Dense(ArrayView2<'a, f64>),
    Sparse(&'a CsrMatrix, Option<&'a [usize]>),
}

pub(super) fn validate(x: Features<'_>, width: usize) -> Result<()> {
    match x {
        Features::Dense(x) => check(x, width),
        Features::Sparse(x) if x.shape().1 == width => Ok(()),
        _ => Err("expected matching feature count"),
    }
}

pub(super) fn selected<T>(x: Features<'_>, ids: &[usize], f: impl FnOnce(Batch<'_>) -> T) -> T {
    match x {
        Features::Dense(x) => f(Batch::Dense(x.select(Axis(0), ids).view())),
        Features::Sparse(x) => f(Batch::Sparse(x, Some(ids))),
    }
}

impl<'a> From<Features<'a>> for Batch<'a> {
    fn from(x: Features<'a>) -> Self {
        match x {
            Features::Dense(x) => Self::Dense(x.view()),
            Features::Sparse(x) => Self::Sparse(x, None),
        }
    }
}

impl Batch<'_> {
    pub(super) fn dot(self, weights: &Matrix) -> Matrix {
        match self {
            Self::Dense(x) => x.dot(weights),
            Self::Sparse(x, ids) => {
                let n = ids.map_or(x.shape().0, <[usize]>::len);
                let mut out = Matrix::zeros((n, weights.ncols()));
                for (i, mut row) in out.rows_mut().into_iter().enumerate() {
                    for (j, v) in x.row(ids.map_or(i, |ids| ids[i])) {
                        row.scaled_add(v, &weights.row(j));
                    }
                }
                out
            }
        }
    }

    pub(super) fn transpose_dot(self, delta: &Matrix) -> Matrix {
        match self {
            Self::Dense(x) => x.t().dot(delta),
            Self::Sparse(x, ids) => {
                let mut out = Matrix::zeros((x.shape().1, delta.ncols()));
                for (i, row) in delta.rows().into_iter().enumerate() {
                    for (j, v) in x.row(ids.map_or(i, |ids| ids[i])) {
                        out.row_mut(j).scaled_add(v, &row);
                    }
                }
                out
            }
        }
    }
}
