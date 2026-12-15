//! Univariate B-spline bases. Only the degree + 1 active basis functions
//! are evaluated, even for very long knot sequences.
use super::{bins::grid, quantile, quantiles};
use crate::{
    Axis, Matrix, Result, Vector, check,
    csr::CsrMatrix,
    sample_weight::{self, Rules},
};
use ndarray::ArrayView1;
use rayon::prelude::*;

#[derive(Clone, Debug, Default)]
pub enum SplineKnots {
    #[default]
    Uniform,
    Quantile,
    /// One strictly increasing sequence per column, without exterior knots.
    Explicit(Matrix),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SplineExtrapolation {
    #[default]
    Constant,
    Linear,
    Continue,
    Periodic,
    Error,
}

/// Expand each feature independently. With `include_bias`, bases for each
/// nonconstant feature sum to one. Drop the last basis for a model with an
/// intercept. Periodic bases identify the two ends of the training interval.
///
/// ```
/// use sklearn_rust::{array, preprocessing::{SplineExtrapolation, SplineTransformer}};
/// let cfg = SplineTransformer {
///     extrapolation: SplineExtrapolation::Periodic,
///     ..SplineTransformer::new(7, 3)
/// };
/// let clock = cfg.fit(&array![[0.],[24.]])?;
/// let z = clock.transform(&array![[-1.],[23.]])?;
/// assert_eq!(z.row(0), z.row(1));
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct SplineTransformer {
    pub n_knots: usize,
    pub degree: usize,
    pub knots: SplineKnots,
    pub extrapolation: SplineExtrapolation,
    pub include_bias: bool,
    /// Ignore NaNs while fitting and encode them as an all-zero block.
    pub missing_zeros: bool,
}

impl Default for SplineTransformer {
    fn default() -> Self {
        Self {
            n_knots: 5,
            degree: 3,
            knots: SplineKnots::Uniform,
            extrapolation: SplineExtrapolation::Constant,
            include_bias: true,
            missing_zeros: false,
        }
    }
}

pub struct SplineMap {
    knots: Vec<Vec<f64>>,
    degree: usize,
    width: usize,
    extrapolation: SplineExtrapolation,
    missing_zeros: bool,
}

impl SplineTransformer {
    pub fn new(n_knots: usize, degree: usize) -> Self {
        Self {
            n_knots,
            degree,
            ..Self::default()
        }
    }

    pub fn fit(&self, x: &Matrix) -> Result<SplineMap> {
        self.learn(x, None)
    }

    pub fn fit_with_sample_weight(&self, x: &Matrix, w: &Vector) -> Result<SplineMap> {
        self.learn(x, Some(w))
    }

    fn learn(&self, x: &Matrix, weights: Option<&Vector>) -> Result<SplineMap> {
        if x.nrows() < 2
            || x.ncols() == 0
            || x.iter()
                .any(|v| v.is_infinite() || (!self.missing_zeros && v.is_nan()))
        {
            return Err("expected at least two rows and valid spline features");
        }
        sample_weight::check(weights, x.nrows(), Rules::FINITE_MASS)?;
        let m = if let SplineKnots::Explicit(t) = &self.knots {
            check(t, x.ncols())?;
            if t.columns()
                .into_iter()
                .any(|col| !col.iter().is_sorted_by(|a, b| a < b))
            {
                return Err("explicit knots must be strictly increasing");
            }
            t.nrows()
        } else {
            self.n_knots
        };
        let d = self.degree;
        let periodic = self.extrapolation == SplineExtrapolation::Periodic;
        let limit = isize::MAX as usize / size_of::<f64>() / x.ncols();
        if m < 2 || m > limit || d > (limit - m) / 2 || (periodic && d >= m) {
            return Err("invalid knot count or spline degree");
        }
        let width = m - 1 + if periodic { 0 } else { d } - usize::from(!self.include_bias);
        if width == 0 {
            return Err("dropping the bias would remove every spline");
        }
        let knots = x
            .axis_iter(Axis(1))
            .into_par_iter()
            .enumerate()
            .map(|(j, col)| {
                let base = match &self.knots {
                    SplineKnots::Explicit(t) => t.column(j).to_vec(),
                    SplineKnots::Uniform => {
                        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                        for (i, &v) in col.iter().enumerate() {
                            if !v.is_nan() && weights.is_none_or(|w| w[i] > 0.) {
                                lo = lo.min(v);
                                hi = hi.max(v);
                            }
                        }
                        if lo > hi {
                            vec![0.; m]
                        } else {
                            grid(lo, hi, m - 1)
                        }
                    }
                    SplineKnots::Quantile => {
                        let ranks = grid(0., 1., m - 1).into_iter().map(|v| v * 100. / 100.);
                        if let Some(w) = weights {
                            let cdf = quantiles::weighted_cdf(col, w);
                            if cdf.is_empty() {
                                vec![0.; m]
                            } else {
                                ranks.map(|q| quantiles::weighted(&cdf, q, false)).collect()
                            }
                        } else {
                            let mut values: Vec<_> =
                                col.iter().copied().filter(|v| !v.is_nan()).collect();
                            values.sort_unstable_by(f64::total_cmp);
                            if values.is_empty() {
                                vec![0.; m]
                            } else {
                                ranks.map(|q| quantile(&values, q)).collect()
                            }
                        }
                    }
                };
                extend(&base, d, periodic)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(SplineMap {
            knots,
            degree: d,
            width,
            extrapolation: self.extrapolation,
            missing_zeros: self.missing_zeros,
        })
    }
}

// Extend the grid by d intervals at each end. A periodic grid repeats
// spacings from the opposite end; otherwise repeat the nearest spacing.
fn extend(base: &[f64], d: usize, periodic: bool) -> Result<Vec<f64>> {
    let end = base.len() - 1;
    let (lo, hi) = (base[0], base[end]);
    let period = hi - lo;
    let mut t = Vec::with_capacity(base.len() + 2 * d);
    for r in (1..=d).rev() {
        t.push(if periodic {
            base[end - r] - period
        } else {
            lo - r as f64 * (base[1] - lo)
        });
    }
    t.extend_from_slice(base);
    for r in 1..=d {
        t.push(if periodic {
            base[r] + period
        } else {
            hi + r as f64 * (hi - base[end - 1])
        });
    }
    if !period.is_finite() || !t.is_sorted() || t.iter().any(|v| !v.is_finite()) {
        return Err("invalid spline range; rescale the feature");
    }
    Ok(t)
}

// In-place Cox–de Boor recurrence. Each weight from the previous degree
// splits into a left and right contribution. At a boundary, the derivative
// is d times the slope of the final split with lower-degree weights fixed.
fn basis(t: &[f64], span: usize, x: f64, tangent: f64, values: &mut [f64]) {
    let d = values.len() - 1;
    values[0] = 1.;
    for r in 1..=d {
        let at = if r == d { x + d as f64 * tangent } else { x };
        let mut carry = 0.;
        for (j, v) in values[..r].iter_mut().enumerate() {
            let i = span + 1 - r + j;
            let length = t[i + r] - t[i];
            let w = if length == 0. { 0. } else { *v / length };
            *v = carry + (t[i + r] - at) * w;
            carry = (at - t[i]) * w;
        }
        values[r] = carry;
    }
}

impl SplineMap {
    /// Extended knots, one vector per feature, including the exterior spans.
    pub fn knots(&self) -> &[Vec<f64>] {
        &self.knots
    }
    pub fn n_features_out(&self) -> usize {
        self.width * self.knots.len()
    }

    fn row(
        &self,
        row: ArrayView1<'_, f64>,
        work: &mut [f64],
        mut emit: impl FnMut(usize, f64),
    ) -> Result<()> {
        let d = self.degree;
        for (j, &v) in row.iter().enumerate() {
            if v.is_nan() && self.missing_zeros {
                continue;
            }
            if !v.is_finite() {
                return Err("invalid spline input");
            }
            let t = &self.knots[j];
            let base = &t[d..t.len() - d];
            let end = base.len() - 1;
            let (lo, hi) = (base[0], base[end]);
            if hi == lo {
                continue;
            }
            let edge = v.clamp(lo, hi);
            let (x, tangent) = match self.extrapolation {
                SplineExtrapolation::Error if edge != v => {
                    return Err("value outside spline knots");
                }
                SplineExtrapolation::Linear => (edge, v - edge),
                SplineExtrapolation::Periodic => (lo + (v - lo).rem_euclid(hi - lo), 0.),
                SplineExtrapolation::Continue => (v, 0.),
                _ => (edge, 0.),
            };
            let start = base[1..end].partition_point(|&b| b <= x);
            basis(t, start + d, x, tangent, work);
            // Fold periodic columns before dropping the bias. When the
            // degree equals the period in spans, both ends hit one column.
            let periodic = self.extrapolation == SplineExtrapolation::Periodic;
            let mut len = d + 1;
            if periodic && d == end {
                work[0] += work[d];
                len -= 1;
            }
            let split = if periodic {
                (end - start).min(len)
            } else {
                len
            };
            // Emit wrapped entries first to keep CSR rows strictly sorted.
            for (offset, block) in [(0, &work[split..len]), (start, &work[..split])] {
                for (i, &y) in block.iter().enumerate() {
                    if !y.is_finite() {
                        return Err("spline evaluation overflow");
                    }
                    if y != 0. && offset + i < self.width {
                        emit(j * self.width + offset + i, y);
                    }
                }
            }
        }
        Ok(())
    }

    fn validate(&self, x: &Matrix) -> Result<()> {
        if x.is_empty() || x.ncols() != self.knots.len() {
            return Err("spline feature count mismatch");
        }
        Ok(())
    }

    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        self.validate(x)?;
        let width = self.n_features_out();
        if width > isize::MAX as usize / size_of::<f64>() / x.nrows() {
            return Err("spline output too large");
        }
        let mut out = Matrix::zeros((x.nrows(), width));
        out.axis_iter_mut(Axis(0))
            .into_par_iter()
            .with_min_len(128)
            .enumerate()
            .try_for_each_init(
                || vec![0.; self.degree + 1],
                |work, (i, mut dst)| self.row(x.row(i), work, |j, v| dst[j] = v),
            )?;
        Ok(out)
    }

    /// Direct CSR output uses at most `(degree + 1) * x.len()` entries.
    pub fn transform_sparse(&self, x: &Matrix) -> Result<CsrMatrix> {
        self.validate(x)?;
        let mut offsets = Vec::with_capacity(x.nrows() + 1);
        let (mut indices, mut data) = (Vec::new(), Vec::new());
        let mut work = vec![0.; self.degree + 1];
        offsets.push(0);
        for row in x.rows() {
            self.row(row, &mut work, |j, v| {
                indices.push(j);
                data.push(v);
            })?;
            offsets.push(data.len());
        }
        CsrMatrix::new((x.nrows(), self.n_features_out()), offsets, indices, data)
    }
}
