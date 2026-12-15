//! Feature transformations, categorical encodings and incremental scaling.
use crate::{Axis, Matrix, Result, Vector, check, linear_model::LinearModel};
use ndarray::{ArrayView1, ArrayViewMut1};
use rayon::prelude::*;

mod scaling;
pub use scaling::{MaxAbsScaler, MinMaxScaler, RobustScaler};
mod quantiles;
pub use quantiles::{QuantileMap, QuantileOutput, QuantileTransformer};
mod power;
pub use power::{PowerMap, PowerMethod, PowerTransformer};
mod bins;
pub use bins::{BinMap, BinStrategy, KBinsDiscretizer, QuantileMethod};
mod splines;
pub use splines::{SplineExtrapolation, SplineKnots, SplineMap, SplineTransformer};
mod labels;
pub use labels::{LabelBinarizer, LabelEncoder, MultiLabelBinarizer};
mod categorical;
pub use categorical::{DropCategory, OneHotEncoder, OrdinalEncoder};
mod target;
pub use target::{TargetEncoder, TargetMap, TargetType};
mod polynomial;
pub use polynomial::{PolynomialFeatures, PolynomialMap};
mod function;
pub use function::{FittedFunction, FunctionTransformer};

#[cfg(feature = "full")]
pub use ferrolearn_preprocess as backend;

#[derive(Clone, Copy)]
pub enum Norm {
    L1,
    L2,
    Max,
}

/// Unit-length rows. The all-zero vector is left unchanged.
pub struct Normalizer(pub Norm);
impl Normalizer {
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        let mut out = x.clone();
        self.transform_inplace(&mut out)?;
        Ok(out)
    }

    pub fn transform_inplace(&self, x: &mut Matrix) -> Result<()> {
        check(x, x.ncols())?;
        x.axis_iter_mut(Axis(0))
            .into_par_iter()
            .with_min_len(256)
            .for_each(|mut row| {
                let largest = row.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
                if largest == 0. {
                    return;
                }
                // Normalize in two stages so squaring extreme magnitudes stays finite.
                row /= largest;
                let norm = match self.0 {
                    Norm::L1 => row.iter().map(|v| v.abs()).sum(),
                    Norm::L2 => row.dot(&row).sqrt(),
                    Norm::Max => return,
                };
                row /= norm;
            });
        Ok(())
    }
}

/// A value exactly at the threshold maps to zero.
pub struct Binarizer(pub f64);
impl Binarizer {
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        let mut out = x.clone();
        self.transform_inplace(&mut out)?;
        Ok(out)
    }

    pub fn transform_inplace(&self, x: &mut Matrix) -> Result<()> {
        check(x, x.ncols())?;
        if !self.0.is_finite() {
            return Err("threshold must be finite");
        }
        x.mapv_inplace(|v| f64::from(v > self.0));
        Ok(())
    }
}

/// Linear interpolation between neighboring order statistics.
pub(crate) fn quantile(sorted: &[f64], q: f64) -> f64 {
    let rank = (sorted.len() - 1) as f64 * q;
    let t = rank.fract();
    sorted[rank.floor() as usize] * (1. - t) + sorted[rank.ceil() as usize] * t
}

/// Running per-feature means and population variances.
///
/// In an ordered stream, transform the current row using only past observations,
/// then learn the raw row. Updating first can make a surprise look ordinary:
///
/// ```
/// use sklearn_rust::preprocessing::StandardScaler;
/// let mut scaler = StandardScaler::fit_one(&[9.])?;
/// scaler.partial_fit_one(&[11.])?;
/// let mut out = [0.];
/// scaler.transform_one_into(&[110.], &mut out)?;
/// assert_eq!(out, [100.]); // mean 10, standard deviation 1
/// scaler.partial_fit_one(&[110.])?;
/// assert!(scaler.transform_one(&[110.])?[0] < 1.42);
/// # Ok::<(), sklearn_rust::Error>(())
/// ```
///
/// Changing the mean and scale moves the origin and units of the features.
/// Downstream weights and intercepts still use the old coordinates. Freeze the
/// scaler after warm-up or use [`Self::rebase_linear_model`] for a linear
/// prediction snapshot.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct StandardScaler {
    count: usize,
    mean: Vector,
    m2: Vector,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for StandardScaler {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct State {
            count: usize,
            mean: Vector,
            m2: Vector,
        }
        let State { count, mean, m2 } = State::deserialize(deserializer)?;
        if count == 0
            || mean.is_empty()
            || mean.len() != m2.len()
            || mean.iter().any(|v| !v.is_finite())
            || m2.iter().any(|&v| !v.is_finite() || v < 0.)
        {
            return Err(serde::de::Error::custom("invalid feature moments"));
        }
        Ok(Self { count, mean, m2 })
    }
}

/// Center a train Gram matrix or a test-by-train cross kernel in feature space.
pub struct KernelCenterer {
    column_mean: Vector,
}

impl KernelCenterer {
    pub fn column_mean(&self) -> &Vector {
        &self.column_mean
    }
    pub fn fit(k: &Matrix) -> Result<Self> {
        check(k, k.nrows())?;
        Ok(Self {
            column_mean: k.mean_axis(Axis(0)).unwrap(),
        })
    }
    pub fn transform(&self, k: &Matrix) -> Result<Matrix> {
        let mut centered = k.clone();
        self.transform_in_place(&mut centered)?;
        Ok(centered)
    }
    pub fn transform_in_place(&self, k: &mut Matrix) -> Result<()> {
        check(k, self.column_mean.len())?;
        let mean = self.column_mean.mean().unwrap();
        for mut row in k.rows_mut() {
            let offset = row.mean().unwrap() - mean;
            row -= &self.column_mean;
            row -= offset;
        }
        Ok(())
    }
}

impl StandardScaler {
    /// Start with a borrowed slice or ndarray row. Each initial scale is one.
    pub fn fit_one<'a>(row: impl Into<ArrayView1<'a, f64>>) -> Result<Self> {
        let row = row.into();
        if row.is_empty() || row.iter().any(|v| !v.is_finite()) {
            return Err("expected a non-empty finite row");
        }
        Ok(Self {
            count: 1,
            mean: row.to_owned(),
            m2: Vector::zeros(row.len()),
        })
    }

    pub fn fit(x: &Matrix) -> Result<Self> {
        check(x, x.ncols())?;
        let rows = (65536 / x.ncols()).max(1);
        let parts: Vec<_> = x
            .axis_chunks_iter(Axis(0), rows)
            .into_par_iter()
            .map(|chunk| {
                let mean = chunk.mean_axis(Axis(0)).unwrap();
                let mut m2 = Vector::zeros(chunk.ncols());
                for row in chunk.rows() {
                    ndarray::Zip::from(&mut m2)
                        .and(row)
                        .and(&mean)
                        .for_each(|sum, &v, &m| *sum += (v - m).powi(2));
                }
                Self {
                    count: chunk.nrows(),
                    mean,
                    m2,
                }
            })
            .collect();
        let mut parts = parts.into_iter();
        let mut stats = parts.next().unwrap();
        if stats.mean.iter().chain(&stats.m2).any(|v| !v.is_finite()) {
            return Err("feature moments overflow");
        }
        for part in parts {
            stats.merge(&part)?;
        }
        Ok(stats)
    }

    pub fn merge(&mut self, other: &Self) -> Result<()> {
        self.prepare_merge(other.count, other.mean.view(), |j| other.m2[j])
            .map(|commit| commit())
    }

    /// Learn one borrowed row, including a strided view, without allocating.
    /// A rejected row leaves both the count and all feature moments intact.
    pub fn partial_fit_one<'a>(&mut self, row: impl Into<ArrayView1<'a, f64>>) -> Result<()> {
        self.prepare_one(row.into()).map(|commit| commit())
    }

    /// Defer the write until a related update has also passed validation.
    pub(crate) fn prepare_one(&mut self, row: ArrayView1<'_, f64>) -> Result<impl FnOnce()> {
        // The row is its own mean and has zero within-group scatter.
        self.prepare_merge(1, row, |_| 0.)
    }

    fn prepare_merge(
        &mut self,
        count: usize,
        mean: ArrayView1<'_, f64>,
        m2: impl Fn(usize) -> f64,
    ) -> Result<impl FnOnce()> {
        if self.mean.len() != mean.len() {
            return Err("cannot merge different feature counts");
        }
        let n = self
            .count
            .checked_add(count)
            .ok_or("sample count overflow")?;
        let fraction = count as f64 / n as f64;
        let weight = self.count as f64 * fraction;
        let combine = move |j: usize, old_mean: f64, old_m2: f64| {
            let delta = mean[j] - old_mean;
            (
                old_mean + fraction * delta,
                old_m2 + m2(j) + weight * delta.powi(2),
            )
        };
        // Preflight every feature, then recompute rather than allocate scratch
        // vectors or leave a partial update on a late overflow.
        for j in 0..mean.len() {
            if !mean[j].is_finite() {
                return Err("X must be finite");
            }
            let (m, s) = combine(j, self.mean[j], self.m2[j]);
            if !m.is_finite() || !s.is_finite() {
                return Err("feature moments overflow");
            }
        }
        Ok(move || {
            for j in 0..mean.len() {
                (self.mean[j], self.m2[j]) = combine(j, self.mean[j], self.m2[j]);
            }
            self.count = n;
        })
    }

    pub fn partial_fit(&mut self, x: &Matrix) -> Result<()> {
        self.merge(&Self::fit(x)?)
    }

    pub fn mean(&self) -> &Vector {
        &self.mean
    }

    pub fn variance(&self) -> Vector {
        &self.m2 / self.count as f64
    }

    pub(crate) fn variances(&self) -> impl Iterator<Item = f64> {
        self.m2.iter().map(|&m2| m2 / self.count as f64)
    }

    pub(crate) fn scatter(&self) -> &Vector {
        &self.m2
    }

    /// Restore the exact moments of a column known to contain only `value`.
    pub(crate) fn set_constant(&mut self, j: usize, value: f64) {
        self.mean[j] = value;
        self.m2[j] = 0.;
    }

    pub fn count(&self) -> usize {
        self.count
    }

    fn feature_scale(&self, m2: f64) -> f64 {
        if m2 == 0. {
            1.
        } else {
            (m2 / self.count as f64).sqrt()
        }
    }

    pub fn scale(&self) -> Vector {
        self.m2.mapv(|v| self.feature_scale(v))
    }

    /// Express a linear prediction fitted on `self`'s standardized features in
    /// `next`'s coordinates. Both scalers must use the same feature order.
    ///
    /// Substitute `x = next_mean + next_scale * z_next` in the old predictor
    /// `b + sum(w * (x - mean) / scale)`. The new parameters are:
    ///
    /// ```text
    /// w_next[j] = w[j] * next_scale[j] / scale[j]
    /// b_next    = b + sum_j w[j] * (next_mean[j] - mean[j]) / scale[j]
    /// ```
    ///
    /// Constant features use the same unit scale as [`Self::transform`].
    /// This preserves predictions on raw inputs up to floating-point rounding.
    /// It converts a prediction snapshot only: optimizer state is not transferred
    /// and future training steps in the new coordinates can follow a different path.
    pub fn rebase_linear_model(&self, model: &LinearModel, next: &Self) -> Result<LinearModel> {
        if self.mean.len() != next.mean.len() || self.mean.len() != model.coef.len() {
            return Err("both scalers and the linear model must have the same feature count");
        }
        if !model.intercept.is_finite() || model.coef.iter().any(|w| !w.is_finite()) {
            return Err("linear model parameters must be finite");
        }
        let mut coef = Vec::with_capacity(model.coef.len());
        let mut intercept = model.intercept;
        let mut correction = 0.;
        for (j, &w) in model.coef.iter().enumerate() {
            let scale = self.feature_scale(self.m2[j]);
            let next_scale = next.feature_scale(next.m2[j]);
            if scale == 0. || next_scale == 0. {
                return Err("feature scale underflow");
            }
            // Divide first to preserve identity even for extreme weights.
            // Reorder if the ratio alone overflows or loses precision.
            let rescale = |value: f64| {
                let ratio = value / scale;
                if ratio.is_normal() || value == 0. {
                    w * ratio
                } else {
                    (w * value) / scale
                }
            };
            let weight = rescale(next_scale);
            if !weight.is_finite() || (weight == 0. && w != 0.) {
                return Err("rebased coefficient out of range");
            }
            coef.push(weight);
            // Difference the means first, then use Neumaier summation so
            // large opposing shifts do not erase a small intercept or term.
            let shift = rescale(next.mean[j] - self.mean[j]);
            let sum = intercept + shift;
            correction += if intercept.abs() >= shift.abs() {
                (intercept - sum) + shift
            } else {
                (shift - sum) + intercept
            };
            intercept = sum;
        }
        intercept += correction;
        if !intercept.is_finite() {
            return Err("rebased intercept overflow");
        }
        Ok(LinearModel {
            coef: Vector::from_vec(coef),
            intercept,
        })
    }

    /// Standardize a borrowed row without learning it. For repeated calls,
    /// reuse an output buffer with [`transform_one_into`](Self::transform_one_into).
    pub fn transform_one<'a>(&self, row: impl Into<ArrayView1<'a, f64>>) -> Result<Vector> {
        let mut out = Vector::zeros(self.mean.len());
        self.transform_one_into(row, out.view_mut())?;
        Ok(out)
    }

    /// Standardize into a caller-provided slice or ndarray row without allocating.
    /// Both views may be strided. Errors leave the output untouched.
    pub fn transform_one_into<'a, 'b>(
        &self,
        row: impl Into<ArrayView1<'a, f64>>,
        out: impl Into<ArrayViewMut1<'b, f64>>,
    ) -> Result<()> {
        let row = row.into();
        let mut out = out.into();
        if row.len() != self.mean.len() || out.len() != row.len() {
            return Err("row and output must match the feature count");
        }
        let standardize = |j: usize| (row[j] - self.mean[j]) / self.feature_scale(self.m2[j]);
        for j in 0..row.len() {
            if !row[j].is_finite() {
                return Err("X must be finite");
            }
            if !standardize(j).is_finite() {
                return Err("standardization overflow");
            }
        }
        for (j, value) in out.iter_mut().enumerate() {
            *value = standardize(j);
        }
        Ok(())
    }

    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        let mut out = x.clone();
        self.transform_inplace(&mut out)?;
        Ok(out)
    }

    pub fn transform_inplace(&self, x: &mut Matrix) -> Result<()> {
        check(x, self.mean.len())?;
        let scale = self.scale();
        x.axis_chunks_iter_mut(Axis(0), 1024)
            .into_par_iter()
            .for_each(|mut chunk| {
                chunk -= &self.mean;
                chunk /= &scale;
            });
        Ok(())
    }
}
