//! Least squares, additive ridge statistics and sparse coordinate descent.
use crate::{Axis, Labels, Matrix, Result, Vector, check, csr::Features};
use nalgebra::{DMatrix, DVector};
use ndarray::{ArrayView1, ArrayView2, Zip, linalg::general_mat_mul, s};
use rayon::prelude::*;

mod active;
mod pursuit;
pub use pursuit::{
    OrthogonalMatchingPursuit, OrthogonalMatchingPursuitCV, PursuitFit, PursuitPath,
    PursuitSelection,
};
mod coordinate;
pub use coordinate::{
    AlphaGrid, CoordinateFit, CoordinateSelection, ElasticNet, ElasticNetCV, Lasso, LassoCV,
    MultiTaskElasticNet, MultiTaskElasticNetCV, MultiTaskFit, MultiTaskLasso, MultiTaskLassoCV,
    PathOptions, PenaltyPath,
};
mod bayesian;
pub use bayesian::{ARDRegression, BayesianFit, BayesianOptions, BayesianRidge};
mod glm;
pub use glm::{GammaRegressor, GlmFit, GlmOptions, Link, PoissonRegressor, TweedieRegressor};
mod logistic;
pub use logistic::{
    LogisticModel, LogisticRegression, LogisticRegressionCV, LogisticScore, LogisticSelection,
};
mod lars;
pub use lars::{Lars, LarsKnot, LarsOptions, LarsPath, LassoLars};
mod least_squares;
pub use least_squares::{LinearRegression, LsqrDiagnostics, MultiLinearModel};
mod ridge;
pub use ridge::{RidgeCV, RidgeClassifier, RidgeClassifierCV, RidgeDecision, RidgeSelection};
mod robust;
pub use robust::{
    HuberFit, HuberRegressor, QuantileFit, QuantileRegressor, RANSACRegressor, RansacFit,
    RansacLoss, TheilSenFit, TheilSenOptions, TheilSenRegressor,
};
mod selection;
pub use selection::{LarsCV, LarsCriterion, LarsSelection, LassoLarsCV, LassoLarsIC};
mod stochastic;
pub use stochastic::{
    SGDClassifier, SGDOneClassSVM, SGDRegressor, SgdBatch, SgdClassWeight, SgdClassifierFit,
    SgdLoss, SgdOptions, SgdOutlierFit, SgdPenalty, SgdRate, SgdRegressorFit,
};

#[cfg(feature = "full")]
pub use ferrolearn_linear as backend;
#[cfg(feature = "full")]
pub use ferrolearn_linear::sgd;

/// Why an iterative solver returned a model. Invalid inputs return `Err`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum SolverStop {
    /// The solver's stopping test passed, possibly on the last allowed step.
    Converged,
    /// The iteration budget ended before the stopping test passed.
    IterationLimit,
    /// The solver could not take another step at the current precision.
    Stalled,
    /// SGD completed the requested epochs with tolerance checks disabled.
    FixedEpochs,
    /// A single online batch was processed.
    PartialFit,
    /// Cross-validation evaluated the averaged model without refitting.
    Evaluated,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LinearModel {
    pub coef: Vector,
    pub intercept: f64,
}

impl LinearModel {
    /// Predict one dense observation without allocating an output vector.
    /// Accepts a borrowed slice or an ndarray row, including strided views.
    ///
    /// ```
    /// use sklearn_rust::{array, linear_model::SGDRegressor};
    /// let x = array![[1., 0.], [0., 1.]];
    /// let fit = SGDRegressor::default().partial_fit(&x, &array![3., 2.], None)?;
    /// let next = fit.predict_one(&[1., 0.])?;
    /// assert_eq!(next, fit.predict_one(x.row(0))?);
    /// # Ok::<(), &'static str>(())
    /// ```
    pub fn predict_one<'a>(&self, row: impl Into<ArrayView1<'a, f64>>) -> Result<f64> {
        let row = row.into();
        if row.is_empty() || row.len() != self.coef.len() {
            return Err("expected non-empty row with matching feature count");
        }
        if row.iter().any(|v| !v.is_finite()) {
            return Err("X must be finite");
        }
        Ok(row.dot(&self.coef) + self.intercept)
    }

    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Vector> {
        Ok(self.raw_scores(x)? + self.intercept)
    }

    fn raw_scores<'a>(&self, x: impl Into<Features<'a>>) -> Result<Vector> {
        let x = x.into();
        if x.shape().1 != self.coef.len() {
            return Err("feature count mismatch");
        }
        match x {
            Features::Dense(x) => {
                check(x, self.coef.len())?;
                Ok(x.dot(&self.coef))
            }
            Features::Sparse(x) => Ok(Vector::from_shape_fn(x.shape().0, |i| {
                x.row(i).map(|(j, v)| self.coef[j] * v).sum::<f64>()
            })),
        }
    }
}

/// One-vs-rest perceptron with deterministic sample order and early stopping.
pub struct Perceptron {
    pub max_iter: usize,
}

pub type LinearClassifier = SgdClassifierFit;

impl Perceptron {
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Labels) -> Result<LinearClassifier> {
        SGDClassifier {
            loss: SgdLoss::Perceptron,
            options: SgdOptions {
                learning_rate: SgdRate::Constant(1.),
                penalty: SgdPenalty::None,
                shuffle: false,
                tol: None,
                max_iter: self.max_iter,
                ..Default::default()
            },
            ..Default::default()
        }
        .fit(x, y)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Ridge {
    pub alpha: f64,
}

impl Ridge {
    pub fn new(alpha: f64) -> Self {
        Self { alpha }
    }
}

/// Merge independent shards in any fixed order. Stores O(p²) state for p features.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct RidgeStats {
    count: usize,
    mx: Vector,
    my: f64,
    gram: Matrix,
    rhs: Vector,
}

impl RidgeStats {
    pub fn count(&self) -> usize {
        self.count
    }
    pub fn n_features(&self) -> usize {
        self.mx.len()
    }

    pub fn from_batch(x: &Matrix, y: &Vector) -> Result<Self> {
        if x.is_empty() || x.nrows() != y.len() {
            return Err("expected non-empty X and one target per sample");
        }
        // Bound the number of p² intermediates. Wide matrices stay on one worker.
        let rows = 4096.max(x.nrows().div_ceil(64));
        if x.nrows() <= rows * 2 || x.ncols() > 256 {
            return Self::shard(x.view(), y.view());
        }
        let parts = x
            .axis_chunks_iter(Axis(0), rows)
            .into_par_iter()
            .zip(y.axis_chunks_iter(Axis(0), rows).into_par_iter())
            .map(|(a, b)| Self::shard(a, b))
            .collect::<Result<Vec<_>>>()?;
        // Merge in input order regardless of the number of Rayon workers.
        let mut parts = parts.into_iter();
        let mut stats = parts.next().unwrap();
        for part in parts {
            stats.merge(&part)?;
        }
        Ok(stats)
    }

    fn shard(x: ArrayView2<f64>, y: ArrayView1<f64>) -> Result<Self> {
        if !crate::finite_matrix(x) || y.iter().any(|v| !v.is_finite()) {
            return Err("X and y must be finite");
        }
        // Accumulate deviations, so summing a large common offset cannot
        // introduce spurious variation even in an exactly constant column.
        let base = x.row(0);
        let mut mx = Vector::zeros(x.ncols());
        for row in x.rows() {
            Zip::from(&mut mx)
                .and(row)
                .and(base)
                .for_each(|sum, &v, &origin| *sum += v - origin);
        }
        mx /= x.nrows() as f64;
        mx += &base;
        let my = y[0] + y.iter().map(|v| v - y[0]).sum::<f64>() / y.len() as f64;
        // Center before multiplying, even for inputs with large offsets.
        // Reuse at most 128 KiB (or one wide row) for the centered design.
        let p = x.ncols();
        let rows = (16384 / p).clamp(1, x.nrows());
        let mut block = Matrix::zeros((rows, p));
        let mut gram = Matrix::zeros((p, p));
        let mut rhs = Vector::zeros(p);
        for (features, targets) in x
            .axis_chunks_iter(Axis(0), rows)
            .zip(y.axis_chunks_iter(Axis(0), rows))
        {
            let mut z = block.slice_mut(s![..features.nrows(), ..]);
            Zip::from(&mut z)
                .and(features)
                .and_broadcast(&mx)
                .for_each(|out, &v, &mean| *out = v - mean);
            let b = rhs.as_slice_mut().unwrap();
            for (row, &target) in z.as_slice().unwrap().chunks_exact(p).zip(targets) {
                let residual = target - my;
                for (sum, &value) in b.iter_mut().zip(row) {
                    *sum += value * residual;
                }
            }
            general_mat_mul(1., &z.t(), &z, 1., &mut gram);
        }
        Ok(Self {
            count: x.nrows(),
            gram,
            rhs,
            mx,
            my,
        })
    }

    pub fn merge(&mut self, other: &Self) -> Result<()> {
        if self.mx.len() != other.mx.len() {
            return Err("cannot merge different feature counts");
        }
        let n = self
            .count
            .checked_add(other.count)
            .ok_or("sample count overflow")?;
        let fraction = other.count as f64 / n as f64;
        let weight = self.count as f64 * fraction;
        let dx = &other.mx - &self.mx;
        let dy = other.my - self.my;
        self.gram += &other.gram;
        for (i, mut row) in self.gram.rows_mut().into_iter().enumerate() {
            row.scaled_add(weight * dx[i], &dx);
        }
        self.rhs += &other.rhs;
        self.rhs.scaled_add(weight * dy, &dx);
        self.mx.scaled_add(fraction, &dx);
        self.my += fraction * dy;
        self.count = n;
        Ok(())
    }

    pub fn partial_fit(&mut self, x: &Matrix, y: &Vector) -> Result<()> {
        self.merge(&Self::from_batch(x, y)?)
    }

    /// Solve again with a different regularizer without revisiting the samples.
    pub fn solve(&self, alpha: f64) -> Result<LinearModel> {
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err("streaming ridge requires positive finite alpha");
        }
        let p = self.mx.len();
        let mut a = DMatrix::from_fn(p, p, |i, j| self.gram[[i, j]]);
        for i in 0..p {
            a[(i, i)] = self.gram[[i, i]] + alpha;
        }
        let b = DVector::from_iterator(p, self.rhs.iter().copied());
        let w = a
            .cholesky()
            .ok_or("ill-conditioned system; increase alpha")?
            .solve(&b);
        let coef = Vector::from_iter(w.iter().copied());
        let intercept = self.my - self.mx.dot(&coef);
        if !intercept.is_finite() || coef.iter().any(|v| !v.is_finite()) {
            return Err("ridge solution overflow; rescale inputs");
        }
        Ok(LinearModel { intercept, coef })
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for RidgeStats {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct State {
            count: usize,
            mx: Vector,
            my: f64,
            gram: Matrix,
            rhs: Vector,
        }
        let State {
            count,
            mx,
            my,
            gram,
            rhs,
        } = State::deserialize(deserializer)?;
        let p = mx.len();
        if count == 0
            || p == 0
            || rhs.len() != p
            || gram.dim() != (p, p)
            || !my.is_finite()
            || mx.iter().chain(&rhs).chain(&gram).any(|v| !v.is_finite())
            || gram.diag().iter().any(|&v| v < 0.)
        {
            return Err(serde::de::Error::custom(
                "invalid ridge sufficient statistics",
            ));
        }
        Ok(Self {
            count,
            mx,
            my,
            gram,
            rhs,
        })
    }
}
