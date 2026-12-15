use super::LinearModel;
use crate::{Axis, Matrix, Result, Vector, csr::Features};
use std::ops::Deref;

mod cv;
mod design;
mod solver;
pub use cv::{
    AlphaGrid, CoordinateSelection, ElasticNetCV, LassoCV, MultiTaskElasticNetCV, MultiTaskLassoCV,
    PathOptions, PenaltyPath,
};
use solver::Solver;

/// Cyclic coordinate descent for
/// `||y-Xw||²/(2n) + alpha * (l1_ratio * ||w||₁ + (1-l1_ratio) * ||w||²/2)`.
#[derive(Clone, Copy, Debug)]
pub struct ElasticNet {
    pub alpha: f64,
    pub l1_ratio: f64,
    pub fit_intercept: bool,
    pub max_iter: usize,
    pub tol: f64,
    pub positive: bool,
}

impl Default for ElasticNet {
    fn default() -> Self {
        Self {
            alpha: 1.,
            l1_ratio: 0.5,
            fit_intercept: true,
            max_iter: 1000,
            tol: 1e-4,
            positive: false,
        }
    }
}

/// L1-only regression. Intercepts are never penalized.
#[derive(Clone, Copy, Debug)]
pub struct Lasso(ElasticNet);
impl Default for Lasso {
    fn default() -> Self {
        Self(ElasticNet::default().with_l1_ratio(1.))
    }
}

/// Joint regression with a sum of feature-wise coefficient norms and an
/// optional squared Frobenius penalty. Each feature is updated across all
/// responses in one block.
#[derive(Clone, Copy, Debug, Default)]
pub struct MultiTaskElasticNet(ElasticNet);

/// Joint Lasso regression, encouraging the same features across targets.
#[derive(Clone, Copy, Debug)]
pub struct MultiTaskLasso(ElasticNet);

impl Default for MultiTaskLasso {
    fn default() -> Self {
        Self(Lasso::default().0)
    }
}

/// A linear predictor and an optimization certificate. A truncated run still
/// returns its last iterate; inspect `converged` before using its coefficients.
#[derive(Debug)]
pub struct CoordinateFit {
    pub model: LinearModel,
    pub n_iter: usize,
    pub dual_gap: f64,
    pub converged: bool,
}

impl Deref for CoordinateFit {
    type Target = LinearModel;
    fn deref(&self) -> &Self::Target {
        &self.model
    }
}

#[derive(Debug)]
pub struct MultiTaskFit {
    /// One row per target and one column per input feature.
    pub coef: Matrix,
    pub intercept: Vector,
    pub n_iter: usize,
    pub dual_gap: f64,
    pub converged: bool,
}

impl MultiTaskFit {
    /// Mean of the individual targets' coefficients of determination.
    pub fn score<'a>(&self, x: impl Into<Features<'a>>, y: &Matrix) -> Result<f64> {
        use crate::metrics::native::{RegressionMetric, RegressionStats};
        RegressionStats::from_batch(y, &self.predict(x)?)?.score(RegressionMetric::R2)
    }

    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        super::least_squares::predict(x.into(), &self.coef, &self.intercept)
    }

    fn single(self) -> CoordinateFit {
        CoordinateFit {
            model: LinearModel {
                coef: self.coef.index_axis_move(Axis(0), 0),
                intercept: self.intercept[0],
            },
            n_iter: self.n_iter,
            dual_gap: self.dual_gap,
            converged: self.converged,
        }
    }
}

macro_rules! setters {
    ($($method:ident: $field:ident: $ty:ty),+) => {
        impl ElasticNet {
            pub fn new() -> Self { Self::default() }
            $(pub fn $method(mut self, value:$ty) -> Self { self.$field = value; self })+
        }
        impl Lasso {
            pub fn new() -> Self { Self::default() }
            $(pub fn $method(mut self, value:$ty) -> Self { self.0.$field = value; self })+
        }
        impl MultiTaskElasticNet {
            pub fn new() -> Self { Self::default() }
            $(pub fn $method(mut self, value:$ty) -> Self { self.0.$field = value; self })+
        }
        impl MultiTaskLasso {
            pub fn new() -> Self { Self::default() }
            $(pub fn $method(mut self, value:$ty) -> Self { self.0.$field = value; self })+
        }
    };
}
setters!(with_alpha:alpha:f64, with_fit_intercept:fit_intercept:bool, with_tol:tol:f64,
         with_max_iter:max_iter:usize);

impl Lasso {
    pub fn with_positive(mut self, positive: bool) -> Self {
        self.0.positive = positive;
        self
    }
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<CoordinateFit> {
        self.0.fit(x, y)
    }
    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        w: &Vector,
    ) -> Result<CoordinateFit> {
        self.0.fit_with_sample_weight(x, y, w)
    }
}

impl ElasticNet {
    pub fn with_positive(mut self, positive: bool) -> Self {
        self.positive = positive;
        self
    }

    pub fn with_l1_ratio(mut self, ratio: f64) -> Self {
        self.l1_ratio = ratio;
        self
    }

    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<CoordinateFit> {
        self.single(x.into(), y, None)
    }
    /// Nonnegative weights are normalized to sum to the sample count.
    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        w: &Vector,
    ) -> Result<CoordinateFit> {
        self.single(x.into(), y, Some(w))
    }
    fn single(&self, x: Features<'_>, y: &Vector, w: Option<&Vector>) -> Result<CoordinateFit> {
        Ok(
            Solver::new(x, y.view().insert_axis(Axis(1)), w, self.fit_intercept)?
                .fit(*self)?
                .single(),
        )
    }
}

impl MultiTaskElasticNet {
    pub fn with_l1_ratio(mut self, ratio: f64) -> Self {
        self.0.l1_ratio = ratio;
        self
    }
}

macro_rules! joint {
    ($name:ident) => {
        impl $name {
            pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Matrix) -> Result<MultiTaskFit> {
                Solver::new(x.into(), y.view(), None, self.0.fit_intercept)?.fit(self.0)
            }
            pub fn fit_with_sample_weight<'a>(
                &self,
                x: impl Into<Features<'a>>,
                y: &Matrix,
                w: &Vector,
            ) -> Result<MultiTaskFit> {
                Solver::new(x.into(), y.view(), Some(w), self.0.fit_intercept)?.fit(self.0)
            }
        }
    };
}
joint!(MultiTaskElasticNet);
joint!(MultiTaskLasso);
