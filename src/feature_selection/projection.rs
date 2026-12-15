//! Apply fitted selections in feature order, including public, editable masks.
use crate::{Axis, Matrix, Result, check, check_shape, csr::CsrMatrix, finite_matrix};
use ndarray::{ArrayView2, ArrayViewMut2};
use rayon::prelude::*;

fn check_indices(width: usize, indices: &[usize]) -> Result<()> {
    if indices.iter().any(|&j| j >= width) {
        return Err("selected column outside the training width");
    }
    Ok(())
}

pub(super) fn project(x: &Matrix, width: usize, indices: &[usize]) -> Result<Matrix> {
    check_shape(x, width)?;
    check_indices(width, indices)?;
    // Column-major and strided features can use ndarray's column copies.
    // An empty discovery set still requires checking the whole input.
    if x.strides()[1] != 1 || indices.is_empty() {
        check(x, width)?;
        return Ok(x.select(Axis(1), indices));
    }

    // Rows may have gaps between them or arrive in reverse order. Check
    // each logical row, including discarded values, while it is in cache.
    let gather = |src: ArrayView2<'_, f64>, mut dst: ArrayViewMut2<'_, f64>| {
        let slots = dst.as_slice_mut().unwrap().chunks_exact_mut(indices.len());
        for (row, out) in src.outer_iter().zip(slots) {
            let values = row.as_slice().unwrap();
            if !values.iter().fold(true, |ok, v| ok & v.is_finite()) {
                return Err("X must be finite");
            }
            for (value, &j) in out.iter_mut().zip(indices) {
                *value = values[j];
            }
        }
        Ok(())
    };
    let mut out = Matrix::zeros((x.nrows(), indices.len()));
    if x.len() < 131_072 {
        gather(x.view(), out.view_mut())?;
    } else {
        let rows = (32_768 / width).max(1);
        x.axis_chunks_iter(Axis(0), rows)
            .into_par_iter()
            .zip(out.axis_chunks_iter_mut(Axis(0), rows))
            .try_for_each(|(src, dst)| gather(src, dst))?;
    }
    Ok(out)
}

pub(super) fn restore(z: &Matrix, width: usize, indices: &[usize]) -> Result<Matrix> {
    // Dense selectors can have zero discoveries: (n, 0) expands to n zero rows.
    if z.nrows() == 0 || z.ncols() != indices.len() || !finite_matrix(z.view()) {
        return Err("expected a finite matrix with one column per selected feature");
    }
    check_indices(width, indices)?;
    let mut x = Matrix::zeros((z.nrows(), width));
    for (mut row, values) in x.outer_iter_mut().zip(z.outer_iter()) {
        for (&col, &value) in indices.iter().zip(values) {
            row[col] = value;
        }
    }
    Ok(x)
}

// Strictly increasing masks preserve the CSR row invariant in both directions.
// In contrast to dense selections, repeated indices cannot be remapped 1:1.
fn check_sparse(width: usize, indices: &[usize]) -> Result<()> {
    if indices.is_empty() || !indices.is_sorted_by(|a, b| a < b) {
        return Err("expected nonempty, strictly increasing CSR selection");
    }
    check_indices(width, indices)
}

pub(super) fn project_sparse(x: &CsrMatrix, width: usize, indices: &[usize]) -> Result<CsrMatrix> {
    if x.shape().1 != width {
        return Err("expected matching feature count");
    }
    check_sparse(width, indices)?;
    let mut remap = vec![usize::MAX; width];
    for (to, &from) in indices.iter().enumerate() {
        remap[from] = to;
    }
    remap_sparse(x, indices.len(), &remap)
}

pub(super) fn restore_sparse(z: &CsrMatrix, width: usize, indices: &[usize]) -> Result<CsrMatrix> {
    if z.shape().1 != indices.len() {
        return Err("expected one column per selected feature");
    }
    check_sparse(width, indices)?;
    remap_sparse(z, width, indices)
}

fn remap_sparse(x: &CsrMatrix, width: usize, remap: &[usize]) -> Result<CsrMatrix> {
    let rows = x.shape().0;
    let mut offsets = Vec::with_capacity(rows + 1);
    let (mut columns, mut data) = (Vec::new(), Vec::new());
    offsets.push(0);
    for i in 0..rows {
        for (j, value) in x.row(i) {
            if remap[j] != usize::MAX {
                columns.push(remap[j]);
                data.push(value);
            }
        }
        offsets.push(data.len());
    }
    CsrMatrix::new((rows, width), offsets, columns, data)
}
