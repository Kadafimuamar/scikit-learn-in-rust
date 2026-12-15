//! Learn from out-of-fold predictions, then use full-data refits at inference.
use super::{Predictor, SyncTrainer, Trainer};
use crate::{
    Array1, Axis, Labels, Matrix, Result, Vector, check, classes, folds::Fold as Split, kfold,
    parallel::try_map_bounded, stratified_kfold, supervised,
};
use ndarray::s;
use std::num::NonZeroUsize;

/// Each base regressor supplies one column to the final estimator.
pub struct StackingRegressor {
    /// Unshuffled `KFold`, as for scikit-learn's integer `cv`.
    pub folds: usize,
    pub base: Vec<Trainer<f64>>,
    pub final_estimator: Trainer<f64>,
}

/// One-hot encode hard predictions in sorted class order for each member.
pub struct StackingClassifier {
    /// Unshuffled `StratifiedKFold`, preserving input order within each split.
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

// Members of a bounded batch share the dense inputs of a single split.
struct Fold<T> {
    x: Matrix,
    y: Array1<T>,
    held_out: Matrix,
}

impl<T: Clone> Fold<T> {
    fn visit(
        x: &Matrix,
        y: &Array1<T>,
        splits: &[Split],
        mut visit: impl FnMut(&[usize], &Self) -> Result<()>,
    ) -> Result<()> {
        for (train, test) in splits {
            let fold = Self {
                x: x.select(Axis(0), train),
                y: y.select(Axis(0), train),
                held_out: x.select(Axis(0), test),
            };
            visit(test, &fold)?;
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
    splits: Vec<Split>,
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
    let cols = encoding.columns;
    let mut z = Matrix::zeros((x.nrows(), cols * count));
    let mut place = |j: usize, test: &[usize], block: Matrix| {
        for ((r, c), &v) in block.indexed_iter() {
            z[[test[r], j * cols + c]] = v;
        }
    };
    let mut models = Vec::with_capacity(count);
    match members {
        Members::Serial(base) => {
            // Serial trainers can share local state. Keep their original call order.
            for (j, train) in base.iter().enumerate() {
                Fold::visit(x, y, &splits, |test, fold| {
                    place(j, test, fold.predict(train, &encoding)?);
                    Ok(())
                })?;
                models.push(train(x, y)?);
            }
        }
        Members::Bounded(base, width) => {
            Fold::visit(x, y, &splits, |test, fold| {
                try_map_bounded(
                    count,
                    width,
                    |j| fold.predict(&base[j], &encoding),
                    |j, block| place(j, test, block),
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
        stack(x, y, kfold(x.nrows(), folds)?, members, meta, encoding)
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
        stack(x, y, stratified_kfold(y, folds)?, members, meta, encoding)
    }
}
