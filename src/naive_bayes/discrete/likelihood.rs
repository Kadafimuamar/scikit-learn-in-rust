//! Smoothing is dense even for sparse documents. Validate the small set of
//! denominators first, then overwrite each class's existing output buffers.
use super::{DiscreteModel, DiscreteOptions, Likelihood};
use crate::{Axis, Matrix, Result, Vector};
use ndarray::Zip;
use rayon::prelude::*;

const OVERFLOW: &str = "discrete likelihood overflow; rescale counts or smoothing";

// Short documents tend to leave many identical counts. Cache exact integer
// arguments only: fractional weights must take the ordinary logarithm.
const CACHE: usize = 64;

fn denominators(counts: &Matrix, totals: Option<&Vector>, alpha: f64) -> Result<Vector> {
    // Match ndarray's contiguous row reduction, including its order of
    // additions. Adding width * alpha after summation rounds differently.
    let mut scratch = Vector::zeros(counts.ncols());
    let mut out = Vector::zeros(counts.nrows());
    for (dst, row) in out.iter_mut().zip(counts.rows()) {
        if let Some(all) = totals {
            Zip::from(&mut scratch)
                .and(row)
                .and(all)
                .for_each(|v, &n, &t| *v = t - n + alpha);
        } else {
            Zip::from(&mut scratch)
                .and(row)
                .for_each(|v, &n| *v = n + alpha);
        }
        *dst = scratch.sum().ln();
        if !dst.is_finite() {
            return Err(OVERFLOW);
        }
    }
    Ok(out)
}

pub(super) fn tables(
    options: DiscreteOptions,
    classes: &Vector,
    counts: &Matrix,
    bias: &mut Vector,
    previous: Option<&mut DiscreteModel>,
) -> Result<(Matrix, Option<Matrix>)> {
    let DiscreteOptions { kind, alpha, .. } = options;
    let totals = matches!(kind, Likelihood::Complement(_)).then(|| counts.sum_axis(Axis(0)));
    let denom = match kind {
        Likelihood::Binary(_) => {
            let d = classes.mapv(|n| (n + 2. * alpha).ln());
            if d.iter().any(|v| !v.is_finite()) {
                return Err(OVERFLOW);
            }
            d
        }
        Likelihood::Complement(true) if counts.ncols() == 1 => {
            return Err("cannot normalize zero complement weights");
        }
        _ => denominators(counts, totals.as_ref(), alpha)?,
    };

    // Each smoothed term is positive and bounded by its finite row total.
    // With at least two terms one log probability is strictly negative,
    // so normalizing complement weights cannot divide by zero.
    let (mut weights, mut odds) = match previous {
        Some(m) => (std::mem::take(&mut m.feature_log_prob), m.log_odds.take()),
        None => (
            Matrix::zeros(counts.dim()),
            matches!(kind, Likelihood::Binary(_)).then(|| Matrix::zeros(counts.dim())),
        ),
    };
    let wide = counts.ncols() >= 512;
    let min_rows = (16_384 / counts.ncols()).max(1);
    if let Some(odds) = &mut odds {
        // Sum absent contributions in feature order, even across threads.
        weights
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .zip(odds.axis_iter_mut(Axis(0)))
            .zip(bias.as_slice_mut().unwrap().par_iter_mut())
            .enumerate()
            .with_min_len(min_rows)
            .for_each(|(k, ((mut row, mut odds), bias))| {
                let logs = |v: f64| {
                    (
                        (v + alpha).ln() - denom[k],
                        (classes[k] - v + alpha).ln() - denom[k],
                    )
                };
                let mut cache = [(0., 0.); CACHE];
                let size = if wide {
                    CACHE.min(classes[k] as usize + 1)
                } else {
                    0
                };
                for (i, pair) in cache[..size].iter_mut().enumerate() {
                    *pair = logs(i as f64);
                }
                for ((w, o), &n) in row.iter_mut().zip(&mut odds).zip(counts.row(k)) {
                    let i = n as usize; // Bernoulli counts are integers.
                    let (present, absent) = if i < size { cache[i] } else { logs(n) };
                    *w = present;
                    *o = present - absent;
                    *bias += absent;
                }
            });
    } else {
        if totals.is_some() {
            bias.fill(0.);
        }
        let mut cache = [0.; CACHE];
        if wide {
            for (i, value) in cache.iter_mut().enumerate() {
                *value = (i as f64 + alpha).ln();
            }
        }
        weights
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .enumerate()
            .with_min_len(min_rows)
            .for_each(|(k, mut row)| {
                let log_prob = |n: f64| {
                    let i = n as usize;
                    let log = if wide && i < CACHE && n == i as f64 {
                        cache[i]
                    } else {
                        (n + alpha).ln()
                    };
                    log - denom[k]
                };
                if let Some(all) = &totals {
                    Zip::from(&mut row)
                        .and(counts.row(k))
                        .and(all)
                        .for_each(|w, &n, &t| *w = log_prob(t - n));
                    let divisor = if matches!(kind, Likelihood::Complement(true)) {
                        row.sum()
                    } else {
                        -1.
                    };
                    row /= divisor;
                } else {
                    Zip::from(&mut row)
                        .and(counts.row(k))
                        .for_each(|w, &n| *w = log_prob(n));
                }
            });
    }
    Ok((weights, odds))
}
