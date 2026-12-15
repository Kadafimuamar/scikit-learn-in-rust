use super::{LinearModel, least_squares::RegressionData};
use crate::{Axis, Matrix, Result, Vector, mt19937::Mt19937, supervised};
use nalgebra::{DMatrix, DVector};
use rand::{SeedableRng, rngs::StdRng, seq::index};
use rayon::prelude::*;

mod huber;
pub use huber::{HuberFit, HuberRegressor};
mod quantile;
pub use quantile::{QuantileFit, QuantileRegressor};
mod ransac;
pub use ransac::{RANSACRegressor, RansacFit, RansacLoss};

fn validate(n: usize, y: &Vector, weights: Option<&Vector>) -> Result<f64> {
    if n != y.len() || n == 0 || y.iter().any(|v| !v.is_finite()) {
        return Err("expected one finite target per row");
    }
    if let Some(w) = weights {
        let mass = w.sum();
        if w.len() != n || w.iter().any(|v| *v < 0.) || !mass.is_finite() || mass <= 0. {
            return Err("expected nonnegative weights with positive finite sum");
        }
        Ok(mass)
    } else {
        Ok(n as f64)
    }
}

fn median(values: &mut [f64]) -> f64 {
    let middle = values.len() / 2;
    let even = values.len().is_multiple_of(2);
    let (lower, pivot, _) = values.select_nth_unstable_by(middle, f64::total_cmp);
    if even {
        pivot.midpoint(lower.iter().copied().fold(f64::NEG_INFINITY, f64::max))
    } else {
        *pivot
    }
}

/// Spatial median of least-squares estimates on subsets of the rows.
#[derive(Clone, Copy, Debug)]
pub struct TheilSenRegressor {
    pub max_subpopulation: usize,
    pub seed: u64,
}

impl Default for TheilSenRegressor {
    fn default() -> Self {
        Self {
            max_subpopulation: 10_000,
            seed: 0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TheilSenOptions {
    pub fit_intercept: bool,
    /// Defaults to the number of fitted parameters, capped at the row count.
    pub n_subsamples: Option<usize>,
    pub max_iter: usize,
    pub tol: f64,
    /// Match RandomState choice by shuffling all n rows per draw. The
    /// default samples small subsets directly, without a full shuffle.
    pub permutation: bool,
}

impl Default for TheilSenOptions {
    fn default() -> Self {
        Self {
            fit_intercept: true,
            n_subsamples: None,
            max_iter: 300,
            tol: 1e-9,
            permutation: false,
        }
    }
}

#[derive(Debug)]
pub struct TheilSenFit {
    pub model: LinearModel,
    pub n_subpopulation: usize,
    pub breakdown: f64,
    /// Zero-based index of the final Weiszfeld iteration.
    pub n_iter: usize,
    pub converged: bool,
}

impl std::ops::Deref for TheilSenFit {
    type Target = LinearModel;
    fn deref(&self) -> &LinearModel {
        &self.model
    }
}

fn combinations(n: usize, k: usize, limit: usize) -> Option<usize> {
    let mut count = 1_u128;
    for j in 1..=k.min(n - k) {
        count = count * (n - j + 1) as u128 / j as u128;
        if count > limit as u128 {
            return None;
        }
    }
    Some(count as usize)
}

fn advance(rows: &mut [usize], n: usize) {
    let k = rows.len();
    if let Some(i) = (0..k).rev().find(|&i| rows[i] < n - k + i) {
        rows[i] += 1;
        for j in i + 1..k {
            rows[j] = rows[j - 1] + 1;
        }
    }
}

impl TheilSenRegressor {
    pub fn fit(&self, x: &Matrix, y: &Vector) -> Result<LinearModel> {
        Ok(self
            .fit_with_options(x, y, TheilSenOptions::default())?
            .model)
    }

    pub fn fit_with_options(
        &self,
        x: &Matrix,
        y: &Vector,
        options: TheilSenOptions,
    ) -> Result<TheilSenFit> {
        supervised(x, y)?;
        let (n, p) = x.dim();
        let bias = usize::from(options.fit_intercept);
        let dim = p + bias;
        let k = options.n_subsamples.unwrap_or(dim.min(n));
        if !(dim.min(n)..=n).contains(&k)
            || self.max_subpopulation == 0
            || options.max_iter == 0
            || !options.tol.is_finite()
            || options.tol < 0.
        {
            return Err("invalid Theil-Sen subset size, population limit or median tolerance");
        }
        let count = combinations(n, k, self.max_subpopulation);
        let population = count.unwrap_or(self.max_subpopulation);
        let mut rng = StdRng::seed_from_u64(self.seed);
        // Only the permutation path seeds MT19937, which takes a u32; the
        // default sampler above uses all 64 bits and exhaustive enumeration
        // uses no seed, so only that path rejects oversized seeds.
        let shuffle_seed = if count.is_none() && options.permutation {
            self.seed.try_into().map_err(|_| "expected 32-bit seed")?
        } else {
            0
        };
        let mut shuffle = Mt19937::new(shuffle_seed);
        let mut current: Vec<_> = (0..k).collect();
        let mut draw = || {
            if count.is_some() {
                let ids = current.clone();
                advance(&mut current, n);
                ids
            } else if options.permutation {
                shuffle.permutation(n)[..k].to_vec()
            } else {
                index::sample(&mut rng, n, k).into_vec()
            }
        };
        // Generate a bounded batch of subsets in order. Retain only each
        // solution, not a table of population × k sampled row indices.
        let mut estimates = Matrix::zeros((population, dim));
        let batch = (65536 / k).clamp(1, 256);
        for mut chunk in estimates.axis_chunks_iter_mut(Axis(0), batch) {
            let ids: Vec<_> = (0..chunk.nrows()).map(|_| draw()).collect();
            chunk
                .axis_iter_mut(Axis(0))
                .into_par_iter()
                .zip(ids)
                .try_for_each(|(mut row, ids)| {
                    // The intercept participates in the minimum-norm solution
                    // for rank-deficient subsets, so it is an explicit column.
                    let a =
                        DMatrix::from_fn(
                            k,
                            dim,
                            |i, j| if j < bias { 1. } else { x[[ids[i], j - bias]] },
                        );
                    let b = DVector::from_iterator(k, ids.iter().map(|&i| y[i]));
                    let svd = a.svd(true, true);
                    let fit = svd.solve(
                        &b,
                        f64::EPSILON * k.max(dim) as f64 * svd.singular_values.max(),
                    )?;
                    if fit.iter().any(|v| !v.is_finite()) {
                        return Err("nonfinite subset coefficients");
                    }
                    row.as_slice_mut().unwrap().copy_from_slice(fit.as_slice());
                    Ok(())
                })?;
        }
        let (center, n_iter, converged) = spatial_median(estimates, options)?;
        let intercept = if options.fit_intercept { center[0] } else { 0. };
        let coef = Vector::from_iter(center.into_iter().skip(bias));
        let breakdown =
            -(-std::f64::consts::LN_2 / k as f64).exp_m1() * (n - k + 1) as f64 / n as f64;
        Ok(TheilSenFit {
            model: LinearModel { coef, intercept },
            n_subpopulation: population,
            breakdown,
            n_iter,
            converged,
        })
    }
}

// Modified Weiszfeld iteration handles repeated estimates at the current iterate.
fn spatial_median(
    mut estimates: Matrix,
    options: TheilSenOptions,
) -> Result<(Vector, usize, bool)> {
    if estimates.ncols() == 1 {
        return Ok((
            Vector::from_elem(1, median(estimates.as_slice_mut().unwrap())),
            1,
            true,
        ));
    }
    let mut center = estimates.mean_axis(Axis(0)).unwrap();
    let mut direction = Vector::zeros(center.len());
    let mut delta = direction.clone();
    for step in 0..options.max_iter {
        direction.fill(0.);
        let (mut den, mut coincident) = (0., 0.);
        for v in estimates.rows() {
            delta.assign(&v);
            delta -= &center;
            let d = delta.dot(&delta).sqrt();
            if d < f64::EPSILON {
                coincident += 1.;
            } else {
                direction.scaled_add(1. / d, &delta);
                den += 1. / d;
            }
        }
        let norm = direction.dot(&direction).sqrt();
        if !norm.is_finite() || !den.is_finite() {
            return Err("nonfinite spatial median");
        }
        if norm <= coincident {
            return Ok((center, step, true));
        }
        center.scaled_add((1. - coincident / norm) / den, &direction);
        if (norm - coincident) / den < options.tol {
            return Ok((center, step, true));
        }
    }
    Ok((center, options.max_iter - 1, false))
}
