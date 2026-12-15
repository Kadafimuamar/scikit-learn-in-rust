//! Apply fitted selections in feature order, including public, editable masks.
use crate::{Axis, Matrix, Result, check, check_shape};
use ndarray::{ArrayView2, ArrayViewMut2};
use rayon::prelude::*;

pub(super) fn check_indices(width: usize, indices: &[usize]) -> Result<()> {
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
