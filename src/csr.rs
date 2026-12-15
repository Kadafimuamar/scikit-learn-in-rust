//! Compressed sparse rows. Each row stores sorted, distinct feature indices.
use crate::{Axis, Matrix, Result};
use rayon::prelude::*;
mod columns;

/// Compressed rows backed by `O(rows + stored entries)` memory.
///
/// [`CsrMatrix::new`] requires finite values. [`CsrMatrix::with_missing`]
/// returns a distinct `CsrMatrix<true>` for algorithms that explicitly
/// handle stored NaNs. It cannot be passed as finite [`Features`].
///
/// ```compile_fail
/// use sklearn_rust::csr::{CsrMatrix, Features};
/// let x = CsrMatrix::with_missing((1, 1), vec![0, 1], vec![0], vec![f64::NAN]).unwrap();
/// let finite = Features::Sparse(&x);
/// ```
#[derive(Clone, Debug)]
pub struct CsrMatrix<const ALLOW_NAN: bool = false> {
    width: usize,
    offsets: Vec<usize>,
    indices: Vec<usize>,
    values: Vec<f64>,
}

impl CsrMatrix {
    /// Offsets start at zero and end at `values.len()`. Equal successive
    /// offsets indicate an empty row. Explicit zeros are allowed.
    pub fn new(
        shape: (usize, usize),
        offsets: Vec<usize>,
        indices: Vec<usize>,
        values: Vec<f64>,
    ) -> Result<Self> {
        Self::checked(shape, offsets, indices, values)
    }

    /// Like [`Self::new`], but a stored NaN marks a missing observation.
    /// An absent entry still represents an observed zero. Infinities are
    /// invalid in both representations.
    pub fn with_missing(
        shape: (usize, usize),
        offsets: Vec<usize>,
        indices: Vec<usize>,
        values: Vec<f64>,
    ) -> Result<CsrMatrix<true>> {
        CsrMatrix::checked(shape, offsets, indices, values)
    }
}

impl<const ALLOW_NAN: bool> CsrMatrix<ALLOW_NAN> {
    fn checked(
        shape: (usize, usize),
        offsets: Vec<usize>,
        indices: Vec<usize>,
        values: Vec<f64>,
    ) -> Result<Self> {
        let (rows, width) = shape;
        if rows == 0
            || width == 0
            || offsets.len().checked_sub(1) != Some(rows)
            || offsets[0] != 0
            || offsets[rows] != values.len()
            || indices.len() != values.len()
            || !offsets.is_sorted()
        {
            return Err("invalid CSR shape or row offsets");
        }
        if indices.iter().any(|&j| j >= width)
            || offsets.windows(2).any(|w| {
                indices[w[0]..w[1]]
                    .windows(2)
                    .any(|pair| pair[0] >= pair[1])
            })
        {
            return Err("expected sorted, unique CSR column indices in range");
        }
        if ALLOW_NAN {
            if values.iter().any(|v| v.is_infinite()) {
                return Err("CSR values must not contain infinity");
            }
        } else if values.iter().any(|v| !v.is_finite()) {
            return Err("CSR values must be finite");
        }
        Ok(Self {
            width,
            offsets,
            indices,
            values,
        })
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.offsets.len() - 1, self.width)
    }

    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Stored (column, value) pairs in row order. Column reductions that
    /// treat empty rows implicitly need not consult the row offsets.
    pub(crate) fn entries(&self) -> impl Iterator<Item = (usize, f64)> + '_ {
        self.indices
            .iter()
            .copied()
            .zip(self.values.iter().copied())
    }

    /// Regroup stored entries by column in linear time, retaining row order.
    pub fn transpose(&self) -> Self {
        let mut offsets = vec![0; self.width + 1];
        for &j in &self.indices {
            offsets[j + 1] += 1;
        }
        self.scatter_columns(offsets, 0..self.shape().0)
    }

    /// Transpose a validated row selection directly into column storage.
    /// Positions within the selection become the new sorted column indices.
    pub(crate) fn transpose_rows(&self, rows: &[usize]) -> Self {
        let mut offsets = vec![0; self.width + 1];
        for &i in rows {
            for &j in &self.indices[self.offsets[i]..self.offsets[i + 1]] {
                offsets[j + 1] += 1;
            }
        }
        self.scatter_columns(offsets, rows.iter().copied())
    }

    fn scatter_columns(
        &self,
        mut offsets: Vec<usize>,
        rows: impl ExactSizeIterator<Item = usize>,
    ) -> Self {
        let width = rows.len();
        for j in 0..self.width {
            offsets[j + 1] += offsets[j];
        }
        let mut next = offsets[..self.width].to_vec();
        let nnz = offsets[self.width];
        let mut indices = vec![0; nnz];
        let mut values = vec![0.; nnz];
        for (i, row) in rows.enumerate() {
            for (j, v) in self.row(row) {
                let pos = next[j];
                indices[pos] = i;
                values[pos] = v;
                next[j] += 1;
            }
        }
        Self {
            width,
            offsets,
            indices,
            values,
        }
    }

    pub fn row(&self, i: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let range = self.offsets[i]..self.offsets[i + 1];
        self.indices[range.clone()]
            .iter()
            .copied()
            .zip(self.values[range].iter().copied())
    }

    pub(crate) fn value(&self, i: usize, j: usize) -> f64 {
        let start = self.offsets[i];
        self.indices[start..self.offsets[i + 1]]
            .binary_search(&j)
            .map_or(0., |k| self.values[start + k])
    }

    pub(crate) fn row_mut(&mut self, i: usize) -> (&[usize], &mut [f64]) {
        let range = self.offsets[i]..self.offsets[i + 1];
        (&self.indices[range.clone()], &mut self.values[range])
    }

    pub fn to_dense(&self) -> Matrix {
        let mut out = Matrix::zeros(self.shape());
        for (i, mut row) in out.rows_mut().into_iter().enumerate() {
            for (j, v) in self.row(i) {
                row[j] = v;
            }
        }
        out
    }

    /// Apply rows of a dense linear map to each sparse input row.
    pub(crate) fn dot_transposed(&self, axes: &Matrix) -> Matrix {
        debug_assert_eq!(self.width, axes.ncols());
        let mut out = Matrix::zeros((self.shape().0, axes.nrows()));
        out.axis_iter_mut(Axis(0))
            .into_par_iter()
            .with_min_len(128)
            .enumerate()
            .for_each(|(i, mut row)| {
                for (j, v) in self.row(i) {
                    row.scaled_add(v, &axes.column(j));
                }
            });
        out
    }

    /// Return row offsets, column indices and stored values, in that order.
    pub fn into_parts(self) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
        (self.offsets, self.indices, self.values)
    }
}

/// A borrowed input. Algorithms can accept `&Matrix` or `&CsrMatrix` directly.
#[derive(Clone, Copy)]
pub enum Features<'a> {
    Dense(&'a Matrix),
    Sparse(&'a CsrMatrix),
}

impl<'a> From<&'a Matrix> for Features<'a> {
    fn from(x: &'a Matrix) -> Self {
        Self::Dense(x)
    }
}
impl<'a> From<&'a CsrMatrix> for Features<'a> {
    fn from(x: &'a CsrMatrix) -> Self {
        Self::Sparse(x)
    }
}

impl Features<'_> {
    pub fn shape(self) -> (usize, usize) {
        match self {
            Self::Dense(x) => x.dim(),
            Self::Sparse(x) => x.shape(),
        }
    }

    pub(crate) fn validate(self, valid: impl Fn(&f64) -> bool) -> Result<()> {
        let ok = match self {
            Self::Dense(x) => !x.is_empty() && x.iter().all(|v| v.is_finite() && valid(v)),
            Self::Sparse(x) => x.values.iter().all(valid),
        };
        if !ok {
            return Err("empty matrix or invalid feature values");
        }
        Ok(())
    }

    pub(crate) fn visit(self, i: usize, mut f: impl FnMut(usize, f64)) {
        match self {
            Self::Dense(x) => {
                for (j, &v) in x.row(i).iter().enumerate() {
                    f(j, v);
                }
            }
            Self::Sparse(x) => {
                for (j, v) in x.row(i) {
                    f(j, v);
                }
            }
        }
    }

    pub fn to_csr(self) -> Result<CsrMatrix> {
        if let Self::Sparse(x) = self {
            return Ok(x.clone());
        }
        let shape = self.shape();
        let mut offsets = vec![0];
        let mut indices = Vec::new();
        let mut values = Vec::new();
        for i in 0..shape.0 {
            self.visit(i, |j, v| {
                if v != 0. {
                    indices.push(j);
                    values.push(v);
                }
            });
            offsets.push(indices.len());
        }
        CsrMatrix::new(shape, offsets, indices, values)
    }
}
