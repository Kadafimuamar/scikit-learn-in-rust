//! Feature transformations, categorical encodings and incremental scaling.
use crate::{Axis, Matrix, Result, Vector, check};
use rayon::prelude::*;

mod standard;
pub use standard::StandardScaler;
mod scaling;
pub use scaling::{MaxAbsScaler, MinMaxScaler, RobustScaler};
pub(crate) mod quantiles;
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

/// Remove the mean residual's contribution to a two-pass sum of squares.
/// Divide first only when squaring would overflow. Clamp finite rounding
/// noise and leave nonfinite results for the caller's overflow checks.
pub(crate) fn correct_scatter(sum: f64, residual: f64, n: f64) -> f64 {
    let correction = if residual.abs() <= f64::MAX.sqrt() {
        residual * residual / n
    } else {
        (residual / n) * residual
    };
    let corrected = sum - correction;
    if corrected.is_finite() && corrected < 0. {
        0.
    } else {
        corrected
    }
}

/// scikit-learn's `_is_constant_feature` bounds the uncertainty of a
/// two-pass variance. Use the same units for features and response columns
/// without replacing their measured scatter.
pub(crate) fn standard_divisor(mean: f64, scatter: f64, n: f64) -> f64 {
    let variance = scatter / n;
    let eps = n * f64::EPSILON;
    if variance <= eps * variance + (eps * mean).powi(2) {
        1.
    } else {
        variance.sqrt()
    }
}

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
