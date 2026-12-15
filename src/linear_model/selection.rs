//! Validation and information criteria along piecewise linear paths.
use super::{LarsOptions, LarsPath, LinearModel, active::Design, lars::interval};
use crate::{Matrix, Result, Vector, csr::Features, folds::Plan, model_selection::Split};
use rayon::prelude::*;
use std::f64::consts::TAU;

#[derive(Clone, Copy, Debug)]
pub struct LarsCV {
    pub cv: usize,
}

impl Default for LarsCV {
    fn default() -> Self {
        Self { cv: 5 }
    }
}

#[derive(Clone, Debug)]
pub struct LassoLarsCV {
    pub cv: usize,
    /// Empty selects the union of the fold knots.
    pub alphas: Vec<f64>,
}

impl Default for LassoLarsCV {
    fn default() -> Self {
        Self {
            cv: 5,
            alphas: vec![],
        }
    }
}

#[derive(Debug)]
pub struct LarsSelection {
    pub path: LarsPath,
    pub alpha: f64,
    /// Ascending candidate penalties.
    pub cv_alphas: Vector,
    /// One row per candidate and one column per validation fold.
    pub mse_path: Matrix,
}

/// Residuals vary linearly between knots. Their mean squared norm is
/// therefore a quadratic, stored using just three numbers per segment.
#[derive(Default)]
struct Curve {
    alpha: Vec<f64>,
    loss: Vec<f64>,
    displacement: Vec<f64>,
}

impl Curve {
    fn fit(data: &Design<'_>, opts: LarsOptions, lasso: bool) -> Result<Self> {
        let mut curve = Self::default();
        let mut prev = vec![0.; data.test.len()];
        opts.walk(data, lasso, 0., |a, _, _, r| {
            let (mut rss, mut change) = (0., 0.);
            for (i, v) in data.test.clone().zip(&mut prev) {
                rss += r[i] * r[i];
                change += (r[i] - *v).powi(2);
                *v = r[i];
            }
            if !rss.is_finite() || !change.is_finite() {
                return Err("non-finite validation error");
            }
            curve.alpha.push(a);
            curve.loss.push(rss / prev.len() as f64);
            curve.displacement.push(change / prev.len() as f64);
            Ok(())
        })?;
        Ok(curve)
    }
    fn mse(&self, alpha: f64) -> f64 {
        let (i, j, t) = interval(&self.alpha, alpha);
        ((1. - t) * self.loss[i] + t * self.loss[j] - t * (1. - t) * self.displacement[j]).max(0.)
    }
}

fn check_grid(grid: &[f64]) -> Result<()> {
    if grid.iter().any(|&v| !v.is_finite() || v < 0.) {
        return Err("expected finite nonnegative penalties");
    }
    Ok(())
}

fn minimum(values: impl Iterator<Item = f64>) -> Result<usize> {
    let mut best = None;
    let mut loss = f64::INFINITY;
    for (i, v) in values.enumerate() {
        if v < loss {
            best = Some(i);
            loss = v;
        }
    }
    best.ok_or("empty grid or nonfinite criterion")
}

fn select(
    x: Features<'_>,
    y: &Vector,
    cv: usize,
    splits: Option<&[Split]>,
    grid: Option<&[f64]>,
    opts: LarsOptions,
    max_n_alphas: usize,
) -> Result<LarsSelection> {
    let plan = Plan::new(x.shape().0, cv, splits)?;
    let cv = plan.count;
    if max_n_alphas == 0 {
        return Err("invalid penalty count");
    }
    let lasso = grid.is_some();
    let given = grid.unwrap_or_default();
    check_grid(given)?;
    let fold = |f| {
        let data = Design::partition(x, y, opts.fit_intercept, plan.partition(f))?;
        Curve::fit(&data, opts, lasso)
    };
    let mut curves = Vec::with_capacity(cv);
    for start in (0..cv).step_by(2) {
        curves.extend(
            (start..(start + 2).min(cv))
                .into_par_iter()
                .map(fold)
                .collect::<Result<Vec<_>>>()?,
        );
    }
    let mut alphas = if given.is_empty() {
        curves
            .iter()
            .flat_map(|c| c.alpha.iter().copied())
            .collect()
    } else {
        given.to_vec()
    };
    alphas.sort_by(f64::total_cmp);
    alphas.dedup();
    if given.is_empty() {
        let stride = (alphas.len() / max_n_alphas).max(1);
        if stride > 1 {
            alphas = alphas.into_iter().step_by(stride).collect();
        }
    }
    let mse_path = Matrix::from_shape_fn((alphas.len(), cv), |(i, f)| curves[f].mse(alphas[i]));
    let best = minimum(mse_path.rows().into_iter().map(|r| r.mean().unwrap()))?;
    let alpha = alphas[best];
    let path = opts.path(x, y, lasso, alpha)?;
    Ok(LarsSelection {
        path,
        alpha,
        cv_alphas: Vector::from_vec(alphas),
        mse_path,
    })
}

impl LarsCV {
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<LinearModel> {
        Ok(self.select(x, y, LarsOptions::default(), 1000)?.path.model)
    }
    pub fn select<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        options: LarsOptions,
        max_n_alphas: usize,
    ) -> Result<LarsSelection> {
        select(x.into(), y, self.cv, None, None, options, max_n_alphas)
    }

    /// Follow the supplied folds, including partial training windows.
    pub fn select_with_splits<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        splits: &[Split],
        options: LarsOptions,
        max_n_alphas: usize,
    ) -> Result<LarsSelection> {
        select(
            x.into(),
            y,
            self.cv,
            Some(splits),
            None,
            options,
            max_n_alphas,
        )
    }
}

impl LassoLarsCV {
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<LinearModel> {
        Ok(self.select(x, y, LarsOptions::default(), 1000)?.path.model)
    }
    pub fn select<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        options: LarsOptions,
        max_n_alphas: usize,
    ) -> Result<LarsSelection> {
        select(
            x.into(),
            y,
            self.cv,
            None,
            Some(&self.alphas),
            options,
            max_n_alphas,
        )
    }

    /// Follow the supplied folds, including partial training windows.
    pub fn select_with_splits<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        splits: &[Split],
        options: LarsOptions,
        max_n_alphas: usize,
    ) -> Result<LarsSelection> {
        select(
            x.into(),
            y,
            self.cv,
            Some(splits),
            Some(&self.alphas),
            options,
            max_n_alphas,
        )
    }
}

/// Select a least-angle Lasso fit by AIC or BIC.
#[derive(Clone, Debug, Default)]
pub struct LassoLarsIC {
    /// Empty evaluates all path knots.
    pub alphas: Vec<f64>,
    /// Zero estimates residual variance at the unpenalized endpoint.
    pub noise_variance: f64,
    pub bic: bool,
}

#[derive(Debug)]
pub struct LarsCriterion {
    pub model: LinearModel,
    pub alpha: f64,
    pub alphas: Vector,
    pub criterion: Vector,
    pub noise_variance: f64,
    pub n_iter: usize,
}

impl LassoLarsIC {
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<LinearModel> {
        Ok(self.select(x, y, LarsOptions::default())?.model)
    }

    pub fn select<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        options: LarsOptions,
    ) -> Result<LarsCriterion> {
        let x = x.into();
        let (n, p) = x.shape();
        check_grid(&self.alphas)?;
        let path = options.path(x, y, true, 0.)?;
        let mut noise_variance = self.noise_variance;
        if noise_variance == 0. {
            let used = p + usize::from(options.fit_intercept);
            if used >= n || path.alphas[path.n_iter()] > 0. {
                return Err("estimating noise needs n > p + intercept and an unpenalized endpoint");
            }
            noise_variance = path.knots.last().unwrap().residual_sum_squares / (n - used) as f64;
        }
        if !noise_variance.is_finite() || noise_variance <= 0. {
            return Err("expected positive finite noise variance");
        }
        let factor = if self.bic { (n as f64).ln() } else { 2. };
        let offset = n as f64 * (TAU.ln() + noise_variance.ln());
        let score = |rss: f64, df: usize| offset + rss / noise_variance + factor * df as f64;
        let df = |v: &[f64]| v.iter().filter(|v| v.abs() > f64::EPSILON).count();
        let (alphas, criterion) = if self.alphas.is_empty() {
            let scores = Vector::from_iter(
                path.knots
                    .iter()
                    .map(|k| score(k.residual_sum_squares, df(&k.weights))),
            );
            (path.alphas.clone(), scores)
        } else {
            let mut scores = Vec::with_capacity(self.alphas.len());
            for &a in &self.alphas {
                let model = path.model_at(a)?;
                let residual = model.predict(x)? - y;
                scores.push(score(
                    residual.dot(&residual),
                    df(model.coef.as_slice().unwrap()),
                ));
            }
            (
                Vector::from_vec(self.alphas.clone()),
                Vector::from_vec(scores),
            )
        };
        let alpha = alphas[minimum(criterion.iter().copied())?];
        Ok(LarsCriterion {
            model: path.model_at(alpha)?,
            alpha,
            alphas,
            criterion,
            noise_variance,
            n_iter: path.n_iter(),
        })
    }
}
