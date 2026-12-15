//! Default ridge validation uses exact deleted residuals. Fold validation
//! uses R² for regression and accuracy for classification. Only integer
//! classification plans infer stratified folds.
use super::{
    LinearModel, MultiLinearModel, RegressionData, RidgeDecision, Signed, press, tolerance, winner,
};
use crate::{
    Axis, Labels, Matrix, Result, Vector, argmax,
    csr::Features,
    folds::Plan,
    metrics::native::{RegressionMetric, RegressionStats},
    model_selection::Split,
};
use ndarray::{Array3, ArrayView2};

#[derive(Clone, Debug)]
pub struct RidgeCV {
    pub alphas: Vec<f64>,
    pub fit_intercept: bool,
    /// `None` uses leave-one-out; otherwise use contiguous validation folds.
    pub cv: Option<usize>,
    /// Store per-observation weighted squared errors in leave-one-out mode.
    pub store_cv_results: bool,
    /// In leave-one-out mode, choose independently for each response.
    pub alpha_per_target: bool,
}

impl Default for RidgeCV {
    fn default() -> Self {
        Self {
            alphas: vec![0.1, 1., 10.],
            fit_intercept: true,
            cv: None,
            store_cv_results: false,
            alpha_per_target: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct RidgeClassifierCV {
    pub alphas: Vec<f64>,
    pub fit_intercept: bool,
    /// `None` scores leave-one-out errors on signed targets, otherwise
    /// stratify the folds and maximize mean classification accuracy.
    pub cv: Option<usize>,
    pub store_cv_results: bool,
    pub balanced: bool,
}

impl Default for RidgeClassifierCV {
    fn default() -> Self {
        Self {
            alphas: RidgeCV::default().alphas,
            fit_intercept: true,
            cv: None,
            store_cv_results: false,
            balanced: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct RidgeSelection<T> {
    pub model: T,
    /// One selected penalty, or one per target with `alpha_per_target`.
    pub alpha: Vector,
    pub best_score: Vector,
    /// Candidate rows in input order, one column per selection.
    pub scores: Matrix,
    /// Optional leave-one-out errors: samples × responses × candidates.
    pub cv_results: Option<Array3<f64>>,
}

impl<T> std::ops::Deref for RidgeSelection<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.model
    }
}

impl<T> RidgeSelection<T> {
    fn map<U>(self, f: impl FnOnce(T) -> U) -> RidgeSelection<U> {
        RidgeSelection {
            model: f(self.model),
            alpha: self.alpha,
            best_score: self.best_score,
            scores: self.scores,
            cv_results: self.cv_results,
        }
    }
}

impl RidgeCV {
    pub fn new(alphas: impl Into<Vec<f64>>) -> Self {
        Self {
            alphas: alphas.into(),
            ..Self::default()
        }
    }

    pub fn fit<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
    ) -> Result<RidgeSelection<LinearModel>> {
        Ok(self
            .solve(x, y.view().insert_axis(Axis(1)), None)?
            .map(MultiLinearModel::single))
    }

    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        w: &Vector,
    ) -> Result<RidgeSelection<LinearModel>> {
        Ok(self
            .solve(x, y.view().insert_axis(Axis(1)), Some(w))?
            .map(MultiLinearModel::single))
    }

    pub fn fit_multiple<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Matrix,
    ) -> Result<RidgeSelection<MultiLinearModel>> {
        self.solve(x, y.view(), None)
    }

    pub fn solve<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: ArrayView2<'_, f64>,
        w: Option<&Vector>,
    ) -> Result<RidgeSelection<MultiLinearModel>> {
        self.select(RegressionData::new(x.into(), y, w)?, None, None)
    }

    /// Select a shared penalty on exactly the supplied training and test rows.
    pub fn fit_with_splits<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        splits: &[Split],
        w: Option<&Vector>,
    ) -> Result<RidgeSelection<LinearModel>> {
        Ok(self
            .solve_with_splits(x, y.view().insert_axis(Axis(1)), splits, w)?
            .map(MultiLinearModel::single))
    }

    /// Multi-response version of [`Self::fit_with_splits`].
    pub fn solve_with_splits<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: ArrayView2<'_, f64>,
        splits: &[Split],
        w: Option<&Vector>,
    ) -> Result<RidgeSelection<MultiLinearModel>> {
        self.select(RegressionData::new(x.into(), y, w)?, None, Some(splits))
    }

    fn select(
        &self,
        data: RegressionData<'_>,
        labels: Option<&Labels>,
        splits: Option<&[Split]>,
    ) -> Result<RidgeSelection<MultiLinearModel>> {
        let cv = splits.map(<[Split]>::len).or(self.cv);
        if data.y.nrows() < 2
            || self.alphas.is_empty()
            || self
                .alphas
                .iter()
                .any(|&a| !a.is_finite() || a < 0. || (cv.is_none() && a == 0.))
        {
            return Err(
                "need two rows and finite nonnegative penalties, strictly positive for leave-one-out",
            );
        }
        if let Some(count) = cv {
            if self.store_cv_results || self.alpha_per_target {
                return Err(
                    "storing deleted errors and per-target selection require leave-one-out",
                );
            }
            self.fold_scores(&data, labels, Plan::new(data.y.nrows(), count, splits)?)
        } else {
            press::fit(&data, self)
        }
    }

    pub(super) fn finish(
        &self,
        scores: Matrix,
        cv_results: Option<Array3<f64>>,
        fit: impl FnOnce(&Vector) -> Result<MultiLinearModel>,
    ) -> Result<RidgeSelection<MultiLinearModel>> {
        if scores.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite ridge validation score");
        }
        let selected = scores.map_axis(Axis(0), argmax);
        let alpha = selected.mapv(|i| self.alphas[i]);
        let best_score = Vector::from_shape_fn(selected.len(), |j| scores[[selected[j], j]]);
        Ok(RidgeSelection {
            model: fit(&alpha)?,
            alpha,
            best_score,
            scores,
            cv_results,
        })
    }

    fn fold_scores(
        &self,
        data: &RegressionData<'_>,
        labels: Option<&Labels>,
        plan: Plan<'_>,
    ) -> Result<RidgeSelection<MultiLinearModel>> {
        let n = data.y.nrows();
        let folds = plan.tests(labels)?;
        let mut scores = Matrix::zeros((self.alphas.len(), 1));
        let solve = |rows: &[usize], a| data.ridge(rows, self.fit_intercept, tolerance(data.x), a);
        let mut held_out = Vec::new();
        let mut complement = Vec::new();
        for f in 0..plan.count {
            let (train, test) = folds.rows(f);
            if labels.is_none() && test.len() < 2 {
                return Err("R² requires at least two samples per validation fold");
            }
            let train = train.unwrap_or_else(|| {
                held_out.resize(n, false);
                for &i in test {
                    held_out[i] = true;
                }
                complement.clear();
                complement.extend((0..n).filter(|&i| !held_out[i]));
                for &i in test {
                    held_out[i] = false;
                }
                &complement
            });
            let truth = data.y.select(Axis(0), test);
            let weights =
                Vector::from_iter(test.iter().map(|&i| data.weights.map_or(1., |w| w[i])));
            let mass = weights.sum();
            if !mass.is_finite() || mass <= 0. {
                return Err("each validation fold needs positive finite weight");
            }
            let mut pred = Matrix::zeros(truth.dim());
            for (a, &alpha) in self.alphas.iter().enumerate() {
                let fit = solve(train, alpha)?;
                for (&i, mut row) in test.iter().zip(pred.rows_mut()) {
                    row.assign(&fit.intercept);
                    data.x
                        .visit(i, |j, v| row.scaled_add(v, &fit.coef.column(j)));
                }
                let score = if labels.is_some() {
                    crate::check(&pred, truth.ncols())?;
                    truth
                        .rows()
                        .into_iter()
                        .zip(pred.rows())
                        .zip(&weights)
                        .filter_map(|((t, p), &w)| (winner(t) == winner(p)).then_some(w))
                        .sum::<f64>()
                        / mass
                } else {
                    RegressionStats::from_weighted(&truth, &pred, &weights)?
                        .score(RegressionMetric::R2)?
                };
                scores[[a, 0]] += score / plan.count as f64;
            }
        }
        self.finish(scores, None, |alpha| {
            solve(&(0..n).collect::<Vec<_>>(), alpha[0])
        })
    }
}

impl RidgeClassifierCV {
    pub fn new(alphas: impl Into<Vec<f64>>) -> Self {
        Self {
            alphas: alphas.into(),
            ..Self::default()
        }
    }
    pub fn fit<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
    ) -> Result<RidgeSelection<RidgeDecision>> {
        self.train(x.into(), y, None, None)
    }
    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        w: &Vector,
    ) -> Result<RidgeSelection<RidgeDecision>> {
        self.train(x.into(), y, Some(w), None)
    }
    /// Use caller-supplied folds in place of the default stratification.
    pub fn fit_with_splits<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        splits: &[Split],
        w: Option<&Vector>,
    ) -> Result<RidgeSelection<RidgeDecision>> {
        self.train(x.into(), y, w, Some(splits))
    }
    fn train(
        &self,
        x: Features<'_>,
        y: &Labels,
        w: Option<&Vector>,
        splits: Option<&[Split]>,
    ) -> Result<RidgeSelection<RidgeDecision>> {
        let Signed {
            classes,
            targets,
            weights,
        } = Signed::new(x.shape().0, y, w, self.balanced)?;
        let data = RegressionData::new(x, targets.view(), Some(&weights))?;
        let cfg = RidgeCV {
            alphas: self.alphas.clone(),
            fit_intercept: self.fit_intercept,
            cv: self.cv,
            store_cv_results: self.store_cv_results,
            alpha_per_target: false,
        };
        Ok(cfg
            .select(data, Some(y), splits)?
            .map(|model| RidgeDecision { model, classes }))
    }
}
