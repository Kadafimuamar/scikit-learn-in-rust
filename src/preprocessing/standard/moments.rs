//! Two-pass feature moments. Some estimators use NumPy's uncorrected
//! deviations from the rounded mean, others correct the residual sum.
use super::StandardScaler;
use crate::{Axis, Matrix, Result, Vector, check, check_shape};
use ndarray::{ArrayView2, Zip};
use rayon::prelude::*;

fn column_means(x: ArrayView2<'_, f64>) -> Vector {
    // ndarray sums a contiguous column in lanes. Keep that reduction for
    // one feature and column-major inputs. Packed multi-feature rows use
    // row order; add their slices without setting up a broadcast per row.
    if x.ncols() > 1
        && let Some(values) = x.as_slice()
    {
        let mut means = vec![0.; x.ncols()];
        for row in values.chunks_exact(x.ncols()) {
            for (sum, &v) in means.iter_mut().zip(row) {
                *sum += v;
            }
        }
        for m in &mut means {
            *m /= x.nrows() as f64;
        }
        Vector::from_vec(means)
    } else {
        x.mean_axis(Axis(0)).unwrap()
    }
}

fn squared_deviations(x: ArrayView2<'_, f64>, mean: &Vector) -> Vector {
    let mut m2 = Vector::zeros(x.ncols());
    for row in x.rows() {
        Zip::from(&mut m2)
            .and(row)
            .and(mean)
            .for_each(|sum, &v, &m| *sum += (v - m).powi(2));
    }
    m2
}

fn corrected_scatter(x: ArrayView2<'_, f64>, mean: &Vector) -> Vector {
    let mut m2 = Vector::zeros(x.ncols());
    let mut residual = Vector::zeros(x.ncols());
    for row in x.rows() {
        Zip::from(&mut m2)
            .and(&mut residual)
            .and(row)
            .and(mean)
            .for_each(|sum, r, &v, &m| {
                let d = v - m;
                *sum += d * d;
                *r += d;
            });
    }
    // The rounded center can leave sum(d) != 0. Removing sum(d)² / n
    // recovers the centered scatter without ever squaring the raw data.
    let n = x.nrows() as f64;
    m2.zip_mut_with(&residual, |sum, &r| {
        let correction = if r.abs() <= f64::MAX.sqrt() {
            r * r / n
        } else {
            (r / n) * r
        };
        // A tiny negative from cancellation is not a negative variance.
        // Preserve nonfinite results for the diagnostic check below.
        *sum -= correction;
        if sum.is_finite() && *sum < 0. {
            *sum = 0.;
        }
    });
    m2
}

impl StandardScaler {
    /// Fit means and population variances using corrected two-pass scatter
    /// within each chunk. The fitted center is still rounded to `f64`.
    pub fn fit(x: &Matrix) -> Result<Self> {
        Self::fit_with(x, corrected_scatter)
    }

    /// GaussianNB and VarianceThreshold use ordinary population variance,
    /// even when the residuals around the rounded mean do not sum to zero.
    pub(crate) fn fit_uncorrected(x: &Matrix) -> Result<Self> {
        Self::fit_with(x, squared_deviations)
    }

    fn fit_with(x: &Matrix, scatter: fn(ArrayView2<'_, f64>, &Vector) -> Vector) -> Result<Self> {
        check_shape(x, x.ncols())?;
        let chunk_rows = (65_536 / x.ncols()).max(1);
        let summarize = |chunk: ArrayView2<'_, f64>| {
            let mean = column_means(chunk);
            Self {
                count: chunk.nrows(),
                m2: scatter(chunk, &mean),
                mean,
            }
        };
        // A nonfinite input necessarily spoils a chunk mean. Rescan only
        // on failure to distinguish bad data from finite-input overflow.
        let diagnose = || {
            check(x, x.ncols())?;
            Err("feature moments overflow")
        };
        let stats = if x.nrows() <= chunk_rows {
            summarize(x.view())
        } else {
            let parts: Vec<_> = x
                .axis_chunks_iter(Axis(0), chunk_rows)
                .into_par_iter()
                .map(summarize)
                .collect();
            let mut parts = parts.into_iter();
            let mut combined = parts.next().unwrap();
            for part in parts {
                if combined.merge(&part).is_err() {
                    return diagnose();
                }
            }
            combined
        };
        if stats.mean.iter().chain(&stats.m2).any(|v| !v.is_finite()) {
            return diagnose();
        }
        Ok(stats)
    }
}
