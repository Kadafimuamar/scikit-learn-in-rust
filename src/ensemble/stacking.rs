//! Learn from out-of-fold predictions, then use full-data refits at inference.
use super::{Predictor, SyncTrainer, Trainer};
use crate::{
    Array1, Axis, Labels, Matrix, Result, Vector, check, classes, parallel::try_map_bounded,
    supervised,
};
use ndarray::{Zip, s};
use std::num::NonZeroUsize;

/// Each base regressor supplies one column to the final estimator.
pub struct StackingRegressor {
    /// Fold `f` holds out rows `f, f + folds, ...` in input order.
    pub folds: usize,
    pub base: Vec<Trainer<f64>>,
    pub final_estimator: Trainer<f64>,
}

/// One-hot encode hard predictions in sorted class order for each member.
pub struct StackingClassifier {
    /// Interleave classes by applying round-robin folds after a stable label sort.
    pub folds: usize,
    pub base: Vec<Trainer<usize>>,
    pub final_estimator: Trainer<usize>,
}

/// The fitted base models and the estimator trained on their held-out features.
pub struct Stack<T> {
    models: Vec<Predictor<T>>,
    meta: Predictor<T>,
    width: usize,
    encoding: Encoding<T>,
}

struct Encoding<T> {
    columns: usize,
    block: Box<dyn Fn(Array1<T>) -> Result<Matrix> + Send + Sync>,
}

impl<T> Encoding<T> {
    fn predict(&self, model: &Predictor<T>, x: &Matrix) -> Result<Matrix> {
        let predictions = model(x)?;
        if predictions.len() != x.nrows() {
            return Err("base estimator returned wrong row count");
        }
        (self.block)(predictions)
    }
}

impl<T> Stack<T> {
    /// Features from the full-data refits, in base estimator order. Even on
    /// training rows these differ from the out-of-fold features used to fit
    /// the final estimator.
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        self.transform_bounded(x, NonZeroUsize::MIN)
    }

    /// Evaluate independent base models in batches. The cap includes completed
    /// blocks waiting for earlier models; columns stay in base estimator order.
    /// Choose this separately from the training width, even after a serial fit.
    pub fn transform_bounded(&self, x: &Matrix, width: NonZeroUsize) -> Result<Matrix> {
        check(x, self.width)?;
        let cols = self.encoding.columns;
        let mut out = Matrix::zeros((x.nrows(), cols * self.models.len()));
        if width.get() == 1 {
            for (mut dest, model) in out.axis_chunks_iter_mut(Axis(1), cols).zip(&self.models) {
                dest.assign(&self.encoding.predict(model, x)?);
            }
        } else {
            try_map_bounded(
                self.models.len(),
                width,
                |j| self.encoding.predict(&self.models[j], x),
                |j, block| {
                    out.slice_mut(s![.., j * cols..(j + 1) * cols])
                        .assign(&block)
                },
            )?;
        }
        Ok(out)
    }

    pub fn predict(&self, x: &Matrix) -> Result<Array1<T>> {
        self.predict_bounded(x, NonZeroUsize::MIN)
    }

    /// Use [`Self::transform_bounded`] and apply the final estimator once.
    pub fn predict_bounded(&self, x: &Matrix, width: NonZeroUsize) -> Result<Array1<T>> {
        let predictions = (self.meta)(&self.transform_bounded(x, width)?)?;
        if predictions.len() != x.nrows() {
            return Err("final estimator returned wrong row count");
        }
        Ok(predictions)
    }
}

enum Members<'a, T> {
    Serial(&'a [Trainer<T>]),
    Bounded(&'a [SyncTrainer<T>], NonZeroUsize),
}

// A single split owns the dense inputs required by the Trainer API. Keep
// neither an n × folds table of training indices nor one copy per worker.
struct Fold<T> {
    x: Matrix,
    y: Array1<T>,
    held_out: Matrix,
}

impl<T: Clone> Fold<T> {
    fn new(x: &Matrix, y: &Array1<T>, folds: usize, f: usize) -> Self {
        let test = (x.nrows() - f).div_ceil(folds);
        let train = x.nrows() - test;
        let mut features = Vec::with_capacity(train * x.ncols());
        let mut targets = Vec::with_capacity(train);
        let mut held_out = Vec::with_capacity(test * x.ncols());
        for (i, row) in x.rows().into_iter().enumerate() {
            let dest = if i % folds == f {
                &mut held_out
            } else {
                targets.push(y[i].clone());
                &mut features
            };
            if let Some(values) = row.as_slice() {
                dest.extend_from_slice(values);
            } else {
                dest.extend(row);
            }
        }
        Self {
            x: Matrix::from_shape_vec((train, x.ncols()), features).unwrap(),
            y: Array1::from_vec(targets),
            held_out: Matrix::from_shape_vec((test, x.ncols()), held_out).unwrap(),
        }
    }

    fn visit(
        x: &Matrix,
        y: &Array1<T>,
        folds: usize,
        mut visit: impl FnMut(usize, &Self) -> Result<()>,
    ) -> Result<()> {
        let mut fold = Self::new(x, y, folds, 0);
        visit(0, &fold)?;
        for next in 1..folds {
            if next == x.nrows() % folds {
                // Only here does the final partial group lose its held-out row.
                drop(fold);
                fold = Self::new(x, y, folds, next);
            } else {
                // Moving the gap in [a, _, c, d] to [a, b, _, d] changes
                // just one training row. Swap c with b in every group.
                let f = next - 1;
                Zip::from(fold.x.slice_mut(s![f..;folds - 1, ..]))
                    .and(&mut fold.held_out)
                    .for_each(std::mem::swap);
                fold.y
                    .slice_mut(s![f..;folds - 1])
                    .assign(&y.slice(s![f..;folds]));
            }
            visit(next, &fold)?;
        }
        Ok(())
    }

    fn predict(
        &self,
        train: &impl Fn(&Matrix, &Array1<T>) -> Result<Predictor<T>>,
        encoding: &Encoding<T>,
    ) -> Result<Matrix> {
        let model = train(&self.x, &self.y)?;
        encoding.predict(&model, &self.held_out)
    }
}

fn stack<T: Clone + Sync>(
    x: &Matrix,
    y: &Array1<T>,
    folds: usize,
    members: Members<'_, T>,
    meta: &Trainer<T>,
    encoding: Encoding<T>,
) -> Result<Stack<T>> {
    let count = match members {
        Members::Serial(base) => base.len(),
        Members::Bounded(base, _) => base.len(),
    };
    if count == 0 {
        return Err("empty ensemble");
    }
    if !(2..=x.nrows()).contains(&folds) {
        return Err("require 2 <= folds <= n_samples");
    }
    let cols = encoding.columns;
    let mut z = Matrix::zeros((x.nrows(), cols * count));
    let mut place = |j: usize, f: usize, block: Matrix| {
        z.slice_mut(s![f..;folds, j * cols..(j + 1) * cols])
            .assign(&block);
    };
    let mut models = Vec::with_capacity(count);
    match members {
        Members::Serial(base) => {
            // Serial trainers can share local state. Keep their original call order.
            for (j, train) in base.iter().enumerate() {
                Fold::visit(x, y, folds, |f, fold| {
                    place(j, f, fold.predict(train, &encoding)?);
                    Ok(())
                })?;
                models.push(train(x, y)?);
            }
        }
        Members::Bounded(base, width) => {
            Fold::visit(x, y, folds, |f, fold| {
                try_map_bounded(
                    count,
                    width,
                    |j| fold.predict(&base[j], &encoding),
                    |j, block| place(j, f, block),
                )
            })?;
            try_map_bounded(
                count,
                width,
                |j| base[j](x, y),
                |_, model| models.push(model),
            )?;
        }
    }
    Ok(Stack {
        models,
        meta: meta(&z, y)?,
        width: x.ncols(),
        encoding,
    })
}

impl StackingRegressor {
    pub fn fit(&self, x: &Matrix, y: &Vector) -> Result<Stack<f64>> {
        Self::train(
            self.folds,
            Members::Serial(&self.base),
            &self.final_estimator,
            x,
            y,
        )
    }

    /// Share one split across independent trainers. Fit at most `parallel_fits`
    /// members at a time, visiting folds in order and doing full-data refits
    /// last. Within a batch, the lowest failing member determines the error.
    /// The final estimator runs once on the caller's thread.
    pub fn fit_bounded(
        folds: usize,
        base: &[SyncTrainer<f64>],
        final_estimator: &Trainer<f64>,
        parallel_fits: NonZeroUsize,
        x: &Matrix,
        y: &Vector,
    ) -> Result<Stack<f64>> {
        Self::train(
            folds,
            Members::Bounded(base, parallel_fits),
            final_estimator,
            x,
            y,
        )
    }

    fn train(
        folds: usize,
        members: Members<'_, f64>,
        meta: &Trainer<f64>,
        x: &Matrix,
        y: &Vector,
    ) -> Result<Stack<f64>> {
        supervised(x, y)?;
        let encoding = Encoding {
            columns: 1,
            block: Box::new(|pred: Vector| Ok(pred.insert_axis(Axis(1)))),
        };
        stack(x, y, folds, members, meta, encoding)
    }
}

impl StackingClassifier {
    pub fn fit(&self, x: &Matrix, y: &Labels) -> Result<Stack<usize>> {
        Self::train(
            self.folds,
            Members::Serial(&self.base),
            &self.final_estimator,
            x,
            y,
        )
    }

    /// Bound independent member fits as in [`StackingRegressor::fit_bounded`].
    /// Uses the same one-hot blocks and stable class order as [`Self::fit`].
    pub fn fit_bounded(
        folds: usize,
        base: &[SyncTrainer<usize>],
        final_estimator: &Trainer<usize>,
        parallel_fits: NonZeroUsize,
        x: &Matrix,
        y: &Labels,
    ) -> Result<Stack<usize>> {
        Self::train(
            folds,
            Members::Bounded(base, parallel_fits),
            final_estimator,
            x,
            y,
        )
    }

    fn train(
        folds: usize,
        members: Members<'_, usize>,
        meta: &Trainer<usize>,
        x: &Matrix,
        y: &Labels,
    ) -> Result<Stack<usize>> {
        let labels = classes(x, y)?;
        let mut order: Vec<_> = (0..y.len()).collect();
        order.sort_by_key(|&i| y[i]);
        let encoding = Encoding {
            columns: labels.len(),
            block: Box::new(move |pred: Labels| {
                let mut block = Matrix::zeros((pred.len(), labels.len()));
                for (i, v) in pred.iter().enumerate() {
                    let j = labels
                        .binary_search(v)
                        .map_err(|_| "unknown class prediction")?;
                    block[[i, j]] = 1.;
                }
                Ok(block)
            }),
        };
        stack(
            &x.select(Axis(0), &order),
            &y.select(Axis(0), &order),
            folds,
            members,
            meta,
            encoding,
        )
    }
}
