use super::TransformedTargetRegressor;
use crate::{
    Result, Vector, array_all,
    pipeline::{FitEstimator, FitTransform, Predict, RowCount, Transform},
    preprocessing::{correct_scatter, standard_divisor},
    reduction::column_sums,
};

/// Inverse of a fitted transformation.
pub trait InverseTransform<X> {
    fn inverse_transform(&self, x: &X) -> Result<X>;
}

/// Population standardization of one finite target. As for
/// [`StandardScaler`](crate::preprocessing::StandardScaler), center
/// numerically constant targets but use a divisor of one.
#[derive(Clone, Copy, Default)]
pub struct StandardTargetScaler;

/// Training mean and scale used for both target transformation directions.
pub struct TargetScale {
    pub mean: f64,
    pub scale: f64,
}

impl FitTransform<Vector> for StandardTargetScaler {
    type Output = Vector;
    type Fitted = TargetScale;
    fn fit(&self, y: &Vector) -> Result<TargetScale> {
        if y.is_empty() {
            return Err("expected nonempty finite targets");
        }
        let n = y.len() as f64;
        let [total] = column_sums(y.view(), |v| [v]);
        // Nonfinite inputs always spoil the sum. Diagnose them separately
        // from overflow without a validation pass on the common path.
        if !total.is_finite() {
            if !array_all(y.view(), f64::is_finite) {
                return Err("expected nonempty finite targets");
            }
            return Err("target statistics must be finite");
        }
        let mean = total / n;
        let [residual, squares] = column_sums(y.view(), |v| {
            let d = v - mean;
            [d, d * d]
        });
        let scatter = correct_scatter(squares, residual, n);
        if !scatter.is_finite() {
            return Err("target statistics must be finite");
        }
        Ok(TargetScale {
            mean,
            scale: standard_divisor(mean, scatter, n),
        })
    }
}
impl Transform<Vector> for TargetScale {
    type Output = Vector;
    fn transform(&self, y: &Vector) -> Result<Vector> {
        map_target(y, |v| (v - self.mean) / self.scale)
    }
}
impl InverseTransform<Vector> for TargetScale {
    fn inverse_transform(&self, y: &Vector) -> Result<Vector> {
        map_target(y, |v| v * self.scale + self.mean)
    }
}
fn map_target(y: &Vector, f: impl Fn(f64) -> f64) -> Result<Vector> {
    if y.is_empty() || !array_all(y.view(), f64::is_finite) {
        return Err("expected nonempty finite targets");
    }
    let out = y.mapv(f);
    if !array_all(out.view(), f64::is_finite) {
        return Err("transformed targets must be finite");
    }
    Ok(out)
}

/// Fitted target transformer and regressor.
pub struct FittedTargetRegressor<T, E> {
    pub transformer: T,
    pub regressor: E,
}

impl<T, E> TransformedTargetRegressor<T, E> {
    pub fn new(transformer: T, regressor: E) -> Self {
        Self {
            transformer,
            regressor,
        }
    }
    pub fn fit<X: RowCount, F>(
        &self,
        x: &X,
        y: &Vector,
    ) -> Result<FittedTargetRegressor<F, E::Fitted>>
    where
        T: FitTransform<Vector, Output = Vector, Fitted = F>,
        F: Transform<Vector, Output = Vector> + InverseTransform<Vector>,
        E: FitEstimator<X, Vector>,
    {
        if x.row_count() == 0 || x.row_count() != y.len() || !array_all(y.view(), f64::is_finite) {
            return Err("expected one finite target per sample");
        }
        let transformer = self.transformer.fit(y)?;
        let transformed = transformer.transform(y)?;
        if transformed.len() != y.len() || !array_all(transformed.view(), f64::is_finite) {
            return Err("target transform must preserve finite rows");
        }
        let regressor = self.regressor.fit(x, &transformed)?;
        Ok(FittedTargetRegressor {
            transformer,
            regressor,
        })
    }
}
impl<T, E> FittedTargetRegressor<T, E> {
    pub fn predict<X: RowCount>(&self, x: &X) -> Result<Vector>
    where
        T: InverseTransform<Vector>,
        E: Predict<X, Output = Vector>,
    {
        if x.row_count() == 0 {
            return Err("expected nonempty rows");
        }
        let y = self.regressor.predict(x)?;
        if y.len() != x.row_count() || !array_all(y.view(), f64::is_finite) {
            return Err("regressor must predict one finite value per sample");
        }
        let out = self.transformer.inverse_transform(&y)?;
        if out.len() != y.len() || !array_all(out.view(), f64::is_finite) {
            return Err("inverse must preserve finite rows");
        }
        Ok(out)
    }
}
impl<X: RowCount, T, E, F> FitEstimator<X, Vector> for TransformedTargetRegressor<T, E>
where
    T: FitTransform<Vector, Output = Vector, Fitted = F>,
    F: Transform<Vector, Output = Vector> + InverseTransform<Vector>,
    E: FitEstimator<X, Vector>,
{
    type Fitted = FittedTargetRegressor<F, E::Fitted>;
    fn fit(&self, x: &X, y: &Vector) -> Result<Self::Fitted> {
        TransformedTargetRegressor::fit(self, x, y)
    }
}
impl<X: RowCount, T: InverseTransform<Vector>, E: Predict<X, Output = Vector>> Predict<X>
    for FittedTargetRegressor<T, E>
{
    type Output = Vector;
    fn predict(&self, x: &X) -> Result<Vector> {
        FittedTargetRegressor::predict(self, x)
    }
}
