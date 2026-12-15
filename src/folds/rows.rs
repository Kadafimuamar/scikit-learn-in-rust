//! Keep one dense split in flight for estimators taking owned-array references.
use super::{Folds, validation_range};
use crate::{Array1, Axis, Labels, Matrix, Result};
use ndarray::{Zip, concatenate, s};
use std::ops::Range;

pub(crate) struct Fold<T> {
    pub train: Matrix,
    pub targets: Array1<T>,
    pub test: Matrix,
    /// Original positions of the test rows, in input order.
    pub indices: Vec<usize>,
}

impl<T: Clone> Fold<T> {
    // Stratification assigns one fold ID per row. Append directly to the two
    // output buffers: selecting via ndarray would allocate a view per row.
    fn stratified(x: &Matrix, y: &Array1<T>, ids: &Labels, fold: usize, held: usize) -> Self {
        let width = x.ncols();
        let keep = x.nrows() - held;
        let mut train = Vec::with_capacity(keep * width);
        let mut targets = Vec::with_capacity(keep);
        let mut test = Vec::with_capacity(held * width);
        let mut indices = Vec::with_capacity(held);
        for (i, (row, &id)) in x.outer_iter().zip(ids).enumerate() {
            let dst = if id == fold {
                indices.push(i);
                &mut test
            } else {
                targets.push(y[i].clone());
                &mut train
            };
            if let Some(values) = row.as_slice() {
                dst.extend_from_slice(values);
            } else {
                dst.extend(row.iter().copied());
            }
        }
        Self {
            train: Matrix::from_shape_vec((keep, width), train).expect("training row count"),
            targets: Array1::from_vec(targets),
            test: Matrix::from_shape_vec((held, width), test).expect("validation row count"),
            indices,
        }
    }

    fn block(x: &Matrix, y: &Array1<T>, test: Range<usize>) -> Self {
        let Range { start, end } = test;
        // Both slices have the input width and their combined length is
        // bounded by the input. Keep the prefix before the suffix.
        let train = concatenate(Axis(0), &[x.slice(s![..start, ..]), x.slice(s![end.., ..])])
            .expect("matching columns");
        let targets = Array1::from_iter(y.iter().take(start).chain(y.iter().skip(end)).cloned());
        Self {
            train,
            targets,
            test: x.slice(s![start..end, ..]).to_owned(),
            indices: test.collect(),
        }
    }

    fn advance(&mut self, y: &Array1<T>, next: Range<usize>) {
        // [prefix, A, B, suffix] with A held out has B in the training
        // slot starting at A.start. Swapping A and B moves the gap exactly
        // one block. Neither the prefix nor the suffix needs another copy.
        let start = self.indices[0];
        let end = next.start;
        Zip::from(self.train.slice_mut(s![start..end, ..]))
            .and(&mut self.test)
            .for_each(std::mem::swap);
        self.targets
            .slice_mut(s![start..end])
            .assign(&y.slice(s![start..end]));
        self.indices.clear();
        self.indices.extend(next);
    }
}

impl Folds {
    pub(crate) fn len(&self) -> usize {
        self.count
    }

    pub(crate) fn visit<T: Clone>(
        &self,
        x: &Matrix,
        y: &Array1<T>,
        mut visit: impl FnMut(&Fold<T>) -> Result<()>,
    ) -> Result<()> {
        debug_assert_eq!(self.rows, x.nrows());
        debug_assert_eq!(self.rows, y.len());
        if let Some(ids) = &self.ids {
            for f in 0..self.count {
                // Round-robin class allocation continues across class
                // boundaries, so the fold sizes match ordinary KFold.
                let held = validation_range(self.rows, self.count, f).len();
                visit(&Fold::stratified(x, y, ids, f, held))?;
            }
        } else {
            let range = |f| validation_range(self.rows, self.count, f);
            let mut split = Fold::block(x, y, range(0));
            visit(&split)?;
            for f in 1..self.count {
                let next = range(f);
                if next.len() == split.indices.len() {
                    split.advance(y, next);
                } else {
                    // At most one size change: the first folds take the remainder.
                    drop(split);
                    split = Fold::block(x, y, next);
                }
                visit(&split)?;
            }
        }
        Ok(())
    }
}
