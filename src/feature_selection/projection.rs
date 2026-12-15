//! Apply fitted selections in feature order, including public, editable masks.
use crate::{Axis, Matrix, Result, check_shape, finite_matrix, matrix_all};
use ndarray::{ArrayView2, ArrayViewMut2};
use rayon::prelude::*;

fn check_indices(width: usize, indices: &[usize]) -> Result<()> {
    if indices.iter().any(|&j| j >= width) {
        return Err("selected column outside the training width");
    }
    Ok(())
}

pub(super) fn project(x: &Matrix, width: usize, indices: &[usize]) -> Result<Matrix> {
    project_with(x, width, indices, f64::is_finite, "X must be finite")
}

pub(super) fn project_with(
    x: &Matrix,
    width: usize,
    indices: &[usize],
    valid: impl Fn(f64) -> bool + Sync,
    error: &'static str,
) -> Result<Matrix> {
    check_shape(x, width)?;
    check_indices(width, indices)?;
    // Column-major and strided features can use ndarray's column copies.
    // An empty discovery set still requires checking the whole input.
    if x.strides()[1] != 1 || indices.is_empty() {
        if !matrix_all(x.view(), &valid) {
            return Err(error);
        }
        return Ok(x.select(Axis(1), indices));
    }

    // Rows may have gaps between them or arrive in reverse order. Check
    // each logical row, including discarded values, while it is in cache.
    let gather = |src: ArrayView2<'_, f64>, mut dst: ArrayViewMut2<'_, f64>| {
        let slots = dst.as_slice_mut().unwrap().chunks_exact_mut(indices.len());
        for (row, out) in src.outer_iter().zip(slots) {
            let values = row.as_slice().unwrap();
            if !values.iter().fold(true, |ok, &v| ok & valid(v)) {
                return Err(error);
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
