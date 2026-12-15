//! Logistic paths share the dense or sparse matrix. Stratified folds mask
//! held-out rows; explicit folds traverse only their training indices.
use super::{LogisticModel, LogisticRegression, Objective, Training, likelihood};
use crate::{
    Axis, Labels, Matrix, Result, Vector, argmax,
    csr::Features,
    folds::Plan,
    model_selection::Split,
    parallel::try_map_bounded,
    sample_weight::{self, Rules},
};
use ndarray::{Array2, Array3, Array4, Array5, s};
use std::num::NonZeroUsize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogisticScore {
    Accuracy,
    NegLogLoss,
}

impl LogisticScore {
    fn row(self, mut scores: ndarray::ArrayViewMut1<'_, f64>, truth: usize) -> f64 {
        match self {
            Self::NegLogLoss => -likelihood(scores.as_slice_mut().unwrap(), truth),
            Self::Accuracy => {
                let pred = if scores.len() == 1 {
                    usize::from(scores[0] > 0.)
                } else {
                    argmax(scores.view())
                };
                f64::from(pred == truth)
            }
        }
    }
}

impl LogisticModel {
    /// Weighted accuracy or mean log probability of the observed class.
    pub fn score<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        weights: Option<&Vector>,
        scoring: LogisticScore,
    ) -> Result<f64> {
        let mut logits = self.decision_function(x)?;
        if y.len() != logits.nrows() {
            return Err("expected one label per row");
        }
        sample_weight::check(weights, y.len(), Rules::FINITE_MASS)?;
        let (mut total, mut mass) = (0., 0.);
        for (i, row) in logits.rows_mut().into_iter().enumerate() {
            let truth = self
                .classes
                .binary_search(&y[i])
                .map_err(|_| "unknown class in score")?;
            let w = weights.map_or(1., |w| w[i]);
            if w > 0. {
                total += w * scoring.row(row, truth);
                mass += w;
            }
        }
        if mass <= 0. || !mass.is_finite() || !total.is_finite() {
            return Err("invalid scoring weights or logits");
        }
        Ok(total / mass)
    }
}

#[derive(Clone, Debug)]
pub struct LogisticRegressionCV {
    pub alphas: Vec<f64>,
    pub l1_ratios: Vec<f64>,
    pub cv: usize,
    pub scoring: LogisticScore,
    pub fit_intercept: bool,
    pub balanced: bool,
    pub max_iter: usize,
    pub tol: f64,
    /// Fit the winning parameters on all rows. If false, average the
    /// individual fold winners instead.
    pub refit: bool,
    /// Retaining every coefficient costs folds × candidates × parameters.
    pub store_paths: bool,
    /// Limit simultaneous training workspaces independently of Rayon.
    pub parallel_folds: usize,
}

impl Default for LogisticRegressionCV {
    fn default() -> Self {
        Self {
            alphas: Self::grid(10),
            l1_ratios: vec![0.],
            cv: 5,
            scoring: LogisticScore::Accuracy,
            fit_intercept: true,
            balanced: false,
            max_iter: 100,
            tol: 1e-4,
            refit: true,
            store_paths: false,
            parallel_folds: 2,
        }
    }
}

#[derive(Debug)]
pub struct LogisticSelection {
    pub model: LogisticModel,
    pub alpha: f64,
    pub l1_ratio: f64,
    /// Folds × mixing ratios × penalties. Larger is better.
    pub scores: Array3<f64>,
    pub n_iter: Array3<usize>,
    /// The last two axes hold classes (one for binary) and slopes, with
    /// a final intercept column when fitted.
    pub coefs_paths: Option<Array5<f64>>,
    pub converged: bool,
}

impl std::ops::Deref for LogisticSelection {
    type Target = LogisticModel;
    fn deref(&self) -> &LogisticModel {
        &self.model
    }
}

struct Fold {
    scores: Matrix,
    iterations: Array2<usize>,
    paths: Option<Array4<f64>>,
    winner: Vec<f64>,
    best: (usize, usize),
    converged: bool,
}

impl Objective<'_> {
    fn score(&self, params: &[f64], test: &[usize], scoring: LogisticScore) -> Result<f64> {
        let mut scores = Vector::zeros(self.outputs);
        let (mut value, mut mass) = (0., 0.);
        for &i in test {
            let w = self.weights[i];
            if w == 0. {
                continue;
            }
            self.logits(params, i, scores.as_slice_mut().unwrap());
            value += w * scoring.row(scores.view_mut(), self.codes[i]);
            mass += w;
        }
        if mass <= 0. || !value.is_finite() {
            return Err("invalid logistic validation mass or score");
        }
        Ok(value / mass)
    }
}

impl LogisticRegressionCV {
    /// Logarithmically spaced from 10⁴ down to 10⁻⁴.
    pub fn grid(count: usize) -> Vec<f64> {
        (0..count)
            .map(|i| 10_f64.powf(4. - 8. * i as f64 / count.saturating_sub(1).max(1) as f64))
            .collect()
    }

    pub fn new(alphas: impl Into<Vec<f64>>) -> Self {
        Self {
            alphas: alphas.into(),
            ..Self::default()
        }
    }
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Labels) -> Result<LogisticSelection> {
        self.train(x.into(), y, None, None)
    }
    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        w: &Vector,
    ) -> Result<LogisticSelection> {
        self.train(x.into(), y, Some(w), None)
    }

    /// Replace stratification with ordered training and test rows for each path.
    pub fn fit_with_splits<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        splits: &[Split],
        w: Option<&Vector>,
    ) -> Result<LogisticSelection> {
        self.train(x.into(), y, w, Some(splits))
    }

    fn fold(&self, obj: &Objective<'_>, rows: Option<&[usize]>, test: &[usize]) -> Result<Fold> {
        let mut masked;
        let weights = if rows.is_some() {
            &obj.weights
        } else {
            masked = obj.weights.clone();
            for &i in test {
                masked[i] = 0.;
            }
            &masked
        };
        let training = Training { weights, rows };
        let mut seen = vec![false; obj.classes.len()];
        for k in 0..training.len() {
            let i = rows.map_or(k, |ids| ids[k]);
            seen[obj.codes[i]] |= weights[i] > 0.;
        }
        if seen.contains(&false) {
            return Err("each training fold needs weight in every class");
        }
        let (nr, na) = (self.l1_ratios.len(), self.alphas.len());
        let (c, d) = (obj.outputs, obj.dim() / obj.outputs);
        let mut fold = Fold {
            scores: Matrix::zeros((nr, na)),
            iterations: Array2::zeros((nr, na)),
            paths: self.store_paths.then(|| Array4::zeros((nr, na, c, d))),
            winner: Vec::new(),
            best: (0, 0),
            converged: true,
        };
        let mut high = f64::NEG_INFINITY;
        for (r, &ratio) in self.l1_ratios.iter().enumerate() {
            let mut params = vec![0.; obj.dim()];
            for (a, &alpha) in self.alphas.iter().enumerate() {
                let fit = obj.solve(training, alpha, ratio, params, self.max_iter)?;
                params = fit.params;
                let score = obj.score(&params, test, self.scoring)?;
                fold.scores[[r, a]] = score;
                fold.iterations[[r, a]] = fit.iterations;
                fold.converged &= fit.gradient_norm <= self.tol;
                if let Some(paths) = &mut fold.paths {
                    for ((k, j), v) in paths.slice_mut(s![r, a, .., ..]).indexed_iter_mut() {
                        *v = params[j * c + k];
                    }
                }
                if !self.refit && (score > high || (score == high && (a, r) < fold.best)) {
                    high = score;
                    fold.best = (a, r);
                    fold.winner.clone_from(&params);
                }
            }
        }
        Ok(fold)
    }

    fn train(
        &self,
        x: Features<'_>,
        y: &Labels,
        w: Option<&Vector>,
        splits: Option<&[Split]>,
    ) -> Result<LogisticSelection> {
        let invalid = "need nonnegative penalties, ratios in [0,1] and positive parallel_folds";
        let width = NonZeroUsize::new(self.parallel_folds).ok_or(invalid)?;
        if self.alphas.is_empty()
            || self.l1_ratios.is_empty()
            || self.alphas.iter().any(|&a| a < 0. || !a.is_finite())
            || self.l1_ratios.iter().any(|r| !(0.0..=1.).contains(r))
        {
            return Err(invalid);
        }
        let opts = LogisticRegression {
            alpha: 0.,
            fit_intercept: self.fit_intercept,
            max_iter: self.max_iter,
            tol: self.tol,
            balanced: self.balanced,
        };
        let obj = opts.prepare(x, y, w)?;
        let plan = Plan::new(y.len(), self.cv, splits)?;
        let folds = plan.tests(Some(y))?;
        let (nr, na) = (self.l1_ratios.len(), self.alphas.len());
        let (c, d) = (obj.outputs, obj.dim() / obj.outputs);
        let mut scores = Array3::zeros((plan.count, nr, na));
        let mut n_iter = Array3::zeros(scores.dim());
        let mut paths = self
            .store_paths
            .then(|| Array5::zeros((plan.count, nr, na, c, d)));
        let mut init = vec![0.; obj.dim()];
        let (mut alpha, mut ratio, mut converged) = (0., 0., true);
        let fraction = 1. / plan.count as f64;
        try_map_bounded(
            plan.count,
            width,
            |i| {
                let (train, test) = folds.rows(i);
                self.fold(&obj, train, test)
            },
            |i, fold| {
                scores.index_axis_mut(Axis(0), i).assign(&fold.scores);
                n_iter.index_axis_mut(Axis(0), i).assign(&fold.iterations);
                if let (Some(out), Some(path)) = (&mut paths, fold.paths) {
                    out.index_axis_mut(Axis(0), i).assign(&path);
                }
                converged &= fold.converged;
                if !self.refit {
                    alpha += fraction * self.alphas[fold.best.0];
                    ratio += fraction * self.l1_ratios[fold.best.1];
                    for (v, b) in init.iter_mut().zip(fold.winner) {
                        *v += fraction * b;
                    }
                }
            },
        )?;
        if self.refit {
            let sums = scores.sum_axis(Axis(0));
            let (mut a, mut r) = (0, 0);
            // In a tie, prefer the first penalty, then the first ratio.
            for j in 0..na {
                for i in 0..nr {
                    if sums[[i, j]] > sums[[r, a]] {
                        (a, r) = (j, i);
                    }
                }
            }
            alpha = self.alphas[a];
            ratio = self.l1_ratios[r];
            if let Some(paths) = &paths {
                for ((_, k, j), &v) in paths.slice(s![.., r, a, .., ..]).indexed_iter() {
                    init[j * c + k] += fraction * v;
                }
            }
        }
        let steps = if self.refit { self.max_iter } else { 0 };
        let solution = obj.solve(
            Training {
                weights: &obj.weights,
                rows: None,
            },
            alpha,
            ratio.clamp(0., 1.),
            init,
            steps,
        )?;
        let model = obj.model(solution, steps);
        converged &= !self.refit || model.converged;
        Ok(LogisticSelection {
            model,
            alpha,
            l1_ratio: ratio,
            scores,
            n_iter,
            coefs_paths: paths,
            converged,
        })
    }
}
