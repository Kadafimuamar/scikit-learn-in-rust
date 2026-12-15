//! Evidence maximization for Gaussian linear regression. The response noise
//! has precision alpha; lambda is the prior precision of each coefficient.
use super::LinearModel;
use crate::{
    Axis, Matrix, Result, Vector,
    sample_weight::{self, Rules},
    supervised,
};
use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;

mod ard;
pub use ard::ARDRegression;

/// Common convergence settings and Gamma hyperpriors. The `_1` parameters
/// are shapes; the `_2` parameters are rates.
#[derive(Clone, Copy, Debug)]
pub struct BayesianOptions {
    pub max_iter: usize,
    pub tol: f64,
    pub fit_intercept: bool,
    pub compute_score: bool,
    pub alpha_1: f64,
    pub alpha_2: f64,
    pub lambda_1: f64,
    pub lambda_2: f64,
}

impl Default for BayesianOptions {
    fn default() -> Self {
        Self {
            max_iter: 300,
            tol: 1e-3,
            fit_intercept: true,
            compute_score: false,
            alpha_1: 1e-6,
            alpha_2: 1e-6,
            lambda_1: 1e-6,
            lambda_2: 1e-6,
        }
    }
}

/// Learn one shared shrinkage strength. A single thin SVD serves every
/// update. Fitting does not allocate a square feature matrix for wide data.
#[derive(Clone, Copy, Debug, Default)]
pub struct BayesianRidge {
    pub options: BayesianOptions,
    pub alpha_init: Option<f64>,
    pub lambda_init: Option<f64>,
}

/// Coefficient covariance is `rootᵀ root`, or `diag(prior) - rootᵀ root`
/// when a smaller dual system preserves variance in the null space.
struct Posterior {
    root: DMatrix<f64>,
    prior: Option<DVector<f64>>,
}

pub struct BayesianFit {
    pub model: LinearModel,
    pub alpha: f64,
    /// One precision for Bayesian ridge; one per original feature for ARD.
    pub lambda: Vector,
    pub n_iter: usize,
    /// Optional scikit-learn evidence trace. Bayesian ridge includes a final
    /// evaluation after the last precision update, using the previous
    /// coefficient penalty and the refitted residual (1.10 convention).
    pub scores: Vec<f64>,
    offset: Vector,
    active: Vec<usize>,
    posterior: Posterior,
}

impl std::ops::Deref for BayesianFit {
    type Target = LinearModel;
    fn deref(&self) -> &LinearModel {
        &self.model
    }
}

impl BayesianFit {
    pub fn active_features(&self) -> &[usize] {
        &self.active
    }
    pub fn x_offset(&self) -> &Vector {
        &self.offset
    }

    /// Materialize the square posterior covariance in active feature order.
    pub fn covariance(&self) -> Matrix {
        let Posterior { root, prior } = &self.posterior;
        let cov = root.tr_mul(root);
        Matrix::from_shape_fn(cov.shape(), |(i, j)| match prior {
            None => cov[(i, j)],
            Some(v) if i == j => (v[i] - cov[(i, i)]).max(0.),
            Some(_) => -cov[(i, j)],
        })
    }

    /// Predictive standard deviation includes observation noise. A query
    /// at the training mean has variance exactly `1 / alpha`.
    pub fn predict_with_std(&self, x: &Matrix) -> Result<(Vector, Vector)> {
        let mean = self.predict(x)?;
        let Posterior { root, prior } = &self.posterior;
        let mut std = Vector::zeros(x.nrows());
        std.axis_iter_mut(Axis(0))
            .into_par_iter()
            .with_min_len(64)
            .enumerate()
            .try_for_each_init(
                || {
                    (
                        DVector::zeros(self.active.len()),
                        DVector::zeros(root.nrows()),
                    )
                },
                |(q, t), (i, mut s)| {
                    for (k, &j) in self.active.iter().enumerate() {
                        q[k] = x[[i, j]] - self.offset[j];
                    }
                    t.gemv(1., root, q, 0.);
                    let v = t.norm_squared();
                    let uncertainty = match prior {
                        Some(d) => q.iter().zip(d).map(|(&a, &b)| a * a * b).sum::<f64>() - v,
                        None => v,
                    };
                    if !mean[i].is_finite() || !uncertainty.is_finite() {
                        return Err("prediction overflow; rescale features");
                    }
                    s[()] = (self.alpha.recip() + uncertainty.max(0.)).sqrt();
                    Ok(())
                },
            )?;
        Ok((mean, std))
    }
}

struct Design {
    x: DMatrix<f64>,
    y: DVector<f64>,
    mx: Vector,
    my: f64,
    mass: f64,
    alpha: f64,
}

fn precision(x: f64) -> Result<f64> {
    if x.is_finite() && x > 0. && x.recip().is_finite() {
        Ok(x)
    } else {
        Err("expected a positive finite precision; check priors and scaling")
    }
}

impl BayesianOptions {
    fn prepare(&self, x: &Matrix, y: &Vector, weights: Option<&Vector>) -> Result<Design> {
        supervised(x, y)?;
        if self.max_iter == 0
            || [
                self.tol,
                self.alpha_1,
                self.alpha_2,
                self.lambda_1,
                self.lambda_2,
            ]
            .iter()
            .any(|&v| !v.is_finite() || v < 0.)
        {
            return Err("expected positive max_iter and finite nonnegative tolerance and priors");
        }
        let (n, p) = x.dim();
        let mass = sample_weight::check(weights, n, Rules::FINITE_MASS)?;
        let w = weights.cloned().unwrap_or_else(|| Vector::ones(n));
        let mean = w.dot(y) / mass;
        let variance = w
            .iter()
            .zip(y)
            .map(|(&a, &b)| a * (b - mean).powi(2))
            .sum::<f64>()
            / mass;
        let alpha = precision((variance + f64::EPSILON).recip())?;
        let (mx, my) = if self.fit_intercept {
            (x.t().dot(&w) / mass, mean)
        } else {
            (Vector::zeros(p), 0.)
        };
        let scale = w.mapv_into(f64::sqrt);
        let x = DMatrix::from_fn(n, p, |i, j| scale[i] * (x[[i, j]] - mx[j]));
        let y = DVector::from_fn(n, |i, _| scale[i] * (y[i] - my));
        if x.iter().chain(y.iter()).any(|v| !v.is_finite()) {
            return Err("weighted centering overflow");
        }
        Ok(Design {
            x,
            y,
            mx,
            my,
            mass,
            alpha,
        })
    }
}

fn change(a: &DVector<f64>, b: &DVector<f64>) -> f64 {
    a.iter().zip(b).map(|(a, b)| (a - b).abs()).sum()
}

impl BayesianRidge {
    pub fn fit(&self, x: &Matrix, y: &Vector) -> Result<BayesianFit> {
        self.train(self.options.prepare(x, y, None)?)
    }
    pub fn fit_with_sample_weight(
        &self,
        x: &Matrix,
        y: &Vector,
        w: &Vector,
    ) -> Result<BayesianFit> {
        self.train(self.options.prepare(x, y, Some(w))?)
    }
    fn train(&self, data: Design) -> Result<BayesianFit> {
        let Design {
            x,
            y,
            mx,
            my,
            mass,
            alpha,
        } = data;
        let cfg = self.options;
        let (n, p) = x.shape();
        let mut alpha = precision(self.alpha_init.unwrap_or(alpha))?;
        let mut lambda = precision(self.lambda_init.unwrap_or(1.))?;
        let svd = x
            .try_svd(true, true, 5. * f64::EPSILON, 10_000)
            .ok_or("SVD did not converge")?;
        let (u, vt, s) = (svd.u.unwrap(), svd.v_t.unwrap(), svd.singular_values);
        let response = u.tr_mul(&y);
        // The part of y outside the column space is unaffected by shrinkage.
        let residual = (y - &u * &response).norm_squared();
        let spectrum = s.component_mul(&s);
        let mut scores = vec![];
        let mut previous = DVector::zeros(p);
        let mut n_iter = 0;
        let mut stop = false;
        // Always solve once more with the final updated precisions.
        let (coef, denom) = loop {
            let denom = spectrum.map(|v| lambda + alpha * v);
            let coef = vt.tr_mul(&DVector::from_fn(s.len(), |j, _| {
                s[j] * response[j] * (alpha / denom[j])
            }));
            let sse = residual
                + (0..s.len())
                    .map(|j| (response[j] * (lambda / denom[j])).powi(2))
                    .sum::<f64>();
            let norm = coef.norm_squared();
            if !sse.is_finite() || !norm.is_finite() || denom.iter().any(|v| !v.is_finite()) {
                return Err("non-finite Bayesian update; rescale features");
            }
            if cfg.compute_score {
                // The p-r null-space factors cancel in p*log(lambda)+log|Sigma|.
                let complexity = denom.iter().map(|v| lambda.ln() - v.ln()).sum::<f64>();
                let penalty = if stop || n_iter == cfg.max_iter {
                    previous.norm_squared()
                } else {
                    norm
                };
                scores.push(
                    cfg.lambda_1 * lambda.ln() - cfg.lambda_2 * lambda + cfg.alpha_1 * alpha.ln()
                        - cfg.alpha_2 * alpha
                        + 0.5
                            * (complexity + mass * (alpha.ln() - std::f64::consts::TAU.ln())
                                - alpha * sse
                                - lambda * penalty),
                );
            }
            if stop || n_iter == cfg.max_iter {
                break (coef, denom);
            }
            let gamma = spectrum
                .iter()
                .zip(&denom)
                .map(|(v, d)| alpha * v / d)
                .sum::<f64>();
            lambda = precision((gamma + 2. * cfg.lambda_1) / (norm + 2. * cfg.lambda_2))?;
            alpha = precision((mass - gamma + 2. * cfg.alpha_1) / (sse + 2. * cfg.alpha_2))?;
            stop = n_iter > 0 && change(&coef, &previous) < cfg.tol;
            n_iter += 1;
            previous = coef;
        };
        let mut root = vt;
        for (j, mut row) in root.row_iter_mut().enumerate() {
            row.scale_mut(if n < p {
                (alpha * spectrum[j] / denom[j] / lambda).sqrt()
            } else {
                denom[j].sqrt().recip()
            });
        }
        let prior = (n < p).then(|| DVector::from_element(p, lambda.recip()));
        let coef = Vector::from_iter(coef.iter().copied());
        let intercept = my - mx.dot(&coef);
        if !intercept.is_finite() {
            return Err("intercept overflow");
        }
        Ok(BayesianFit {
            model: LinearModel { coef, intercept },
            alpha,
            lambda: Vector::from_elem(1, lambda),
            n_iter,
            scores,
            offset: mx,
            active: (0..p).collect(),
            posterior: Posterior { root, prior },
        })
    }
}
