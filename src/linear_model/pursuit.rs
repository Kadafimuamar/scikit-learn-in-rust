//! Greedy least squares without a features × features Gram matrix.
use super::{
    LinearModel,
    active::{Active, Design},
};
use crate::{Matrix, Result, Vector, csr::Features, folds::Plan, model_selection::Split};
use rayon::prelude::*;
use std::ops::Deref;

/// Select the feature most correlated with the residual and refit all
/// selected slopes. Feature scales affect this choice. The default budget
/// is ten percent of the columns, rounded down, with a minimum of one.
#[derive(Clone, Copy, Debug)]
pub struct OrthogonalMatchingPursuit {
    pub n_nonzero_coefs: Option<usize>,
    /// Optional bound on residual sum of squares, overriding the budget.
    pub tol: Option<f64>,
    pub fit_intercept: bool,
}

impl Default for OrthogonalMatchingPursuit {
    fn default() -> Self {
        Self {
            n_nonzero_coefs: None,
            tol: None,
            fit_intercept: true,
        }
    }
}

#[derive(Debug)]
pub struct PursuitFit {
    pub model: LinearModel,
    /// Original feature indices in entry order.
    pub active: Vec<usize>,
    pub residual_sum_squares: f64,
}

impl PursuitFit {
    pub fn n_iter(&self) -> usize {
        self.active.len()
    }
}

impl Deref for PursuitFit {
    type Target = LinearModel;
    fn deref(&self) -> &Self::Target {
        &self.model
    }
}

/// The weights at step k use the first k entries of `fit.active`.
/// Storing only these entries keeps the path quadratic in the selected
/// count instead of multiplying every step by the input width.
#[derive(Debug)]
pub struct PursuitPath {
    pub fit: PursuitFit,
    pub weights: Vec<Vec<f64>>,
    pub intercepts: Vec<f64>,
    pub residuals: Vec<f64>,
}

impl PursuitPath {
    /// Materialize one column per step, starting at the first selected feature.
    pub fn coefficients(&self) -> Matrix {
        let mut out = Matrix::zeros((self.fit.coef.len(), self.weights.len()));
        for (k, weights) in self.weights.iter().enumerate() {
            for (&j, &w) in self.fit.active.iter().zip(weights) {
                out[[j, k]] = w;
            }
        }
        out
    }
}

struct Steps {
    active: Active,
    projected: Vec<f64>,
    rss: f64,
}

impl Steps {
    fn weights(&self) -> Vec<f64> {
        self.active.backsolve(self.projected.clone())
    }
    fn finish(self, data: &Design<'_>) -> Result<PursuitFit> {
        let model = data.model(&self.active.ids, &self.weights())?;
        Ok(PursuitFit {
            model,
            active: self.active.ids,
            residual_sum_squares: self.rss,
        })
    }
}

impl OrthogonalMatchingPursuit {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_n_nonzero_coefs(mut self, k: usize) -> Self {
        self.n_nonzero_coefs = Some(k);
        self
    }
    pub fn with_tol(mut self, tol: f64) -> Self {
        self.tol = Some(tol);
        self
    }
    pub fn with_fit_intercept(mut self, value: bool) -> Self {
        self.fit_intercept = value;
        self
    }

    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<PursuitFit> {
        let data = Design::new(x.into(), y, self.fit_intercept, 0..0)?;
        self.run(&data, |_, _| Ok(()))?.finish(&data)
    }

    pub fn path<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<PursuitPath> {
        let data = Design::new(x.into(), y, self.fit_intercept, 0..0)?;
        let (mut weights, mut intercepts, mut residuals) = (vec![], vec![], vec![]);
        let steps = self.run(&data, |step, _| {
            let slopes = step.weights();
            intercepts.push(data.intercept(&step.active.ids, &slopes)?);
            weights.push(slopes);
            residuals.push(step.rss);
            Ok(())
        })?;
        Ok(PursuitPath {
            fit: steps.finish(&data)?,
            weights,
            intercepts,
            residuals,
        })
    }

    fn run(
        &self,
        data: &Design<'_>,
        mut visit: impl FnMut(&Steps, &Vector) -> Result<()>,
    ) -> Result<Steps> {
        let p = data.mean.len();
        let limit = if let Some(tol) = self.tol {
            if !tol.is_finite() || tol < 0. {
                return Err("expected finite nonnegative residual tolerance");
            }
            p
        } else {
            self.n_nonzero_coefs.unwrap_or((p / 10).max(1))
        };
        if !(1..=p).contains(&limit) {
            return Err("expected 1..=n_features nonzero coefficients");
        }
        let mut residual = data.y.clone();
        let energy = data.dot(&residual, &residual);
        if !energy.is_finite() {
            return Err("target energy overflow");
        }
        let mut steps = Steps {
            active: Active::default(),
            projected: vec![],
            rss: energy,
        };
        let mut corr = Vector::zeros(p);
        let mut excluded = vec![false; p];
        let precision = f64::EPSILON * data.n as f64;
        let floor = energy * precision.powi(2);
        let mut correlation_floor = 0.;
        while steps.active.ids.len() < limit.min(data.rank_bound) && steps.rss > floor {
            data.correlations(&residual, &mut corr)?;
            // Break ties by original index. Reject a dependent column once.
            let added = loop {
                let (mut peak, mut index) = (0., 0);
                for (j, &c) in corr.iter().enumerate() {
                    if !excluded[j] && c.abs() > peak {
                        (peak, index) = (c.abs(), j);
                    }
                }
                if peak <= correlation_floor {
                    break false;
                }
                if steps.active.ids.is_empty() {
                    correlation_floor = precision * peak;
                }
                excluded[index] = true;
                if steps.active.push(data, index)? {
                    break true;
                }
            };
            if !added {
                break;
            }
            let u = steps.active.q.last().unwrap();
            let z = data.dot(u, &residual);
            steps.projected.push(z);
            residual.scaled_add(-z, u);
            steps.rss = data.dot(&residual, &residual);
            if !steps.rss.is_finite() {
                return Err("residual overflow");
            }
            visit(&steps, &residual)?;
            if self.tol.is_some_and(|t| steps.rss <= t) {
                break;
            }
        }
        Ok(steps)
    }
}

/// Select a sparsity budget by K-fold or explicit validation.
#[derive(Clone, Copy, Debug)]
pub struct OrthogonalMatchingPursuitCV {
    pub cv: usize,
}

impl Default for OrthogonalMatchingPursuitCV {
    fn default() -> Self {
        Self { cv: 5 }
    }
}

#[derive(Debug)]
pub struct PursuitSelection {
    pub fit: PursuitFit,
    pub n_nonzero_coefs: usize,
    /// One row per budget starting at one, one column per fold.
    pub mse_path: Matrix,
}

impl OrthogonalMatchingPursuitCV {
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<LinearModel> {
        Ok(self.select(x, y, None, true)?.fit.model)
    }

    /// Reuse each fold's QR basis across budgets. If a fold exhausts its
    /// independent features, compare only steps common to all folds.
    pub fn select<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        max_iter: Option<usize>,
        fit_intercept: bool,
    ) -> Result<PursuitSelection> {
        self.validate(x.into(), y, None, max_iter, fit_intercept)
    }

    /// Use the supplied folds instead of `cv` for all sparsity budgets.
    pub fn select_with_splits<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        splits: &[Split],
        max_iter: Option<usize>,
        fit_intercept: bool,
    ) -> Result<PursuitSelection> {
        self.validate(x.into(), y, Some(splits), max_iter, fit_intercept)
    }

    fn validate(
        &self,
        x: Features<'_>,
        y: &Vector,
        splits: Option<&[Split]>,
        max_iter: Option<usize>,
        fit_intercept: bool,
    ) -> Result<PursuitSelection> {
        let (n, p) = x.shape();
        let plan = Plan::new(n, self.cv, splits)?;
        let cv = plan.count;
        if p < 2 {
            return Err("require at least two features");
        }
        let max_iter = max_iter.unwrap_or((p / 10).max(5).min(p));
        let cfg = OrthogonalMatchingPursuit::new()
            .with_n_nonzero_coefs(max_iter)
            .with_fit_intercept(fit_intercept);
        let fold = |f| {
            let data = Design::partition(x, y, fit_intercept, plan.partition(f))?;
            let test = &data.test;
            let mut errors = vec![];
            cfg.run(&data, |_, r| {
                let mse = test.clone().map(|i| r[i] * r[i]).sum::<f64>() / test.len() as f64;
                if !mse.is_finite() {
                    return Err("nonfinite validation error");
                }
                errors.push(mse);
                Ok(())
            })?;
            Ok(errors)
        };
        let mut scores = Vec::with_capacity(cv);
        for start in (0..cv).step_by(2) {
            scores.extend(
                (start..(start + 2).min(cv))
                    .into_par_iter()
                    .map(fold)
                    .collect::<Result<Vec<_>>>()?,
            );
        }
        let len = scores.iter().map(Vec::len).min().unwrap();
        let mse_path = Matrix::from_shape_fn((len, cv), |(i, f)| scores[f][i]);
        let mut best = f64::INFINITY;
        let mut budget = 0;
        for (i, row) in mse_path.rows().into_iter().enumerate() {
            let loss = row.mean().unwrap();
            if loss < best {
                best = loss;
                budget = i + 1;
            }
        }
        let fit = if budget == 0 {
            let data = Design::new(x, y, fit_intercept, 0..0)?;
            PursuitFit {
                model: data.model(&[], &[])?,
                active: vec![],
                residual_sum_squares: data.dot(&data.y, &data.y),
            }
        } else {
            cfg.with_n_nonzero_coefs(budget).fit(x, y)?
        };
        Ok(PursuitSelection {
            fit,
            n_nonzero_coefs: budget,
            mse_path,
        })
    }
}
