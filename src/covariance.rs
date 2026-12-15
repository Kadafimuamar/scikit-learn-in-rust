//! Population covariance and shrinkage estimators with mergeable O(p²) state.
use crate::{Axis, Matrix, Result, Vector, check};
use nalgebra::DMatrix;
use ndarray::linalg::general_mat_mul;
use rayon::prelude::*;
use std::borrow::Cow;

mod graphical;
mod robust;
pub use graphical::{
    AlphaGrid, GraphicalFit, GraphicalLasso, GraphicalLassoCV, GraphicalSelection,
};
pub use robust::{EllipticEnvelope, FittedEllipticEnvelope, MinCovDet, RobustFit};

#[cfg(feature = "full")]
pub use ferrolearn_covariance::{
    self as backend, empirical_covariance, fast_mcd, graphical_lasso, ledoit_wolf,
    ledoit_wolf_shrinkage, log_likelihood, oas, shrunk_covariance,
};

/// All four estimators shrink toward trace(S)/p times the identity.
#[derive(Clone, Copy, Debug)]
pub enum Shrinkage {
    Fixed(f64),
    LedoitWolf,
    Oracle,
}

/// Centered cross products and two contractions of higher moments. For
/// centered rows z, keep Σ‖z‖²z and Σ‖z‖⁴ instead of third/fourth order tensors.
#[derive(Clone, Debug)]
pub struct CovarianceStats {
    count: usize,
    centered: bool,
    mean: Vector,
    scatter: Matrix,
    third: Vector,
    fourth: f64,
}

impl CovarianceStats {
    pub fn from_batch(x: &Matrix, assume_centered: bool) -> Result<Self> {
        Self::from_blocks(x, assume_centered, 4096)
    }
    /// Limit temporary centered data to at most `block_size` rows.
    pub fn from_blocks(x: &Matrix, assume_centered: bool, block_size: usize) -> Result<Self> {
        let (n, p) = x.dim();
        check(x, p)?;
        if block_size == 0 {
            return Err("expected a positive block size");
        }
        let mean = if assume_centered {
            Vector::zeros(p)
        } else {
            x.mean_axis(Axis(0)).unwrap()
        };
        let mut scatter = Matrix::zeros((p, p));
        let mut third = Vector::zeros(p);
        let mut fourth = 0.;
        // Also cap the workspace at about 4 MiB (or one very wide row).
        let chunk = (524288 / p).clamp(1, block_size);
        for part in x.axis_chunks_iter(Axis(0), chunk) {
            let z = &part - &mean;
            general_mat_mul(1., &z.t(), &z, 1., &mut scatter);
            let r = z.map_axis(Axis(1), |row| row.dot(&row));
            third += &z.t().dot(&r);
            fourth += r.dot(&r);
        }
        check(&scatter, p)?;
        Ok(Self {
            count: n,
            centered: assume_centered,
            mean,
            scatter,
            third,
            fourth,
        })
    }
    pub fn n_samples(&self) -> usize {
        self.count
    }
    pub fn location(&self) -> &Vector {
        &self.mean
    }

    // Translate the old residuals by d before adding them to the merged
    // statistics. The first centered moment vanishes in each shard.
    fn add_shifted(&mut self, part: &Self, d: &Vector) {
        let n = part.count as f64;
        let d2 = d.dot(d);
        let trace = part.scatter.diag().sum();
        let sd = part.scatter.dot(d);
        self.fourth +=
            part.fourth + 4. * part.third.dot(d) + 2. * d2 * trace + 4. * d.dot(&sd) + n * d2 * d2;
        self.third += &part.third;
        self.third.scaled_add(2., &sd);
        self.third.scaled_add(trace + n * d2, d);
        self.scatter += &part.scatter;
        for (i, mut row) in self.scatter.rows_mut().into_iter().enumerate() {
            row.scaled_add(n * d[i], d);
        }
    }

    pub fn merge(&mut self, other: &Self) -> Result<()> {
        let p = self.mean.len();
        if other.mean.len() != p || self.centered != other.centered {
            return Err("incompatible covariance widths or centering settings");
        }
        let count = self
            .count
            .checked_add(other.count)
            .ok_or("sample count overflow")?;
        let delta = &other.mean - &self.mean;
        let left = &delta * (-(other.count as f64) / count as f64);
        let right = &delta * (self.count as f64 / count as f64);
        let mut merged = Self {
            count,
            centered: self.centered,
            mean: &self.mean - &left,
            scatter: Matrix::zeros((p, p)),
            third: Vector::zeros(p),
            fourth: 0.,
        };
        merged.add_shifted(self, &left);
        merged.add_shifted(other, &right);
        check(&merged.scatter, p)?;
        *self = merged;
        Ok(())
    }
    pub fn partial_fit(&mut self, x: &Matrix) -> Result<()> {
        self.merge(&Self::from_batch(x, self.centered)?)
    }

    pub fn estimate(&self, method: Shrinkage, store_precision: bool) -> Result<FittedCovariance> {
        let n = self.count as f64;
        let p = self.mean.len() as f64;
        let mut cov = &self.scatter / n;
        let mu = cov.diag().iter().map(|d| d / p).sum::<f64>();
        let shrinkage = match method {
            Shrinkage::Fixed(a) => a,
            _ if self.mean.len() == 1 => 0.,
            _ => {
                let norm2: f64 = cov.iter().map(|v| v * v).sum();
                if !norm2.is_finite() {
                    return Err("covariance norm overflow; rescale features");
                }
                let delta = norm2 - p * mu * mu;
                match method {
                    Shrinkage::LedoitWolf => {
                        if !self.fourth.is_finite() {
                            return Err("fourth moment overflow; rescale features");
                        }
                        let beta = (self.fourth / n - norm2) / n;
                        if delta <= 0. {
                            0.
                        } else {
                            (beta / delta).clamp(0., 1.)
                        }
                    }
                    Shrinkage::Oracle => {
                        if delta <= 0. {
                            1.
                        } else {
                            ((norm2 + (p * mu).powi(2)) / ((n + 1.) * delta)).min(1.)
                        }
                    }
                    Shrinkage::Fixed(_) => unreachable!(),
                }
            }
        };
        if !(0.0..=1.0).contains(&shrinkage) {
            return Err("shrinkage must be in [0, 1]");
        }
        cov *= 1. - shrinkage;
        cov.diag_mut().mapv_inplace(|v| v + shrinkage * mu);
        check(&cov, self.mean.len())?;
        let precision = store_precision.then(|| inverse(&cov)).transpose()?;
        Ok(FittedCovariance {
            location: self.mean.clone(),
            covariance: cov,
            shrinkage,
            precision,
        })
    }
}

/// Eigenvalues in descending order and their matching column eigenvectors.
pub(crate) fn symmetric_eigen(x: &Matrix) -> Result<(Vector, Matrix)> {
    check(x, x.nrows())?;
    let p = x.nrows();
    let a = DMatrix::from_fn(p, p, |i, j| x[[i, j]]);
    let eig = a
        .try_symmetric_eigen(f64::EPSILON, 10000)
        .ok_or("eigendecomposition did not converge")?;
    let mut ids: Vec<_> = (0..p).collect();
    ids.sort_unstable_by(|&i, &j| eig.eigenvalues[j].total_cmp(&eig.eigenvalues[i]));
    let values = Vector::from_shape_fn(p, |i| eig.eigenvalues[ids[i]]);
    let rotation = Matrix::from_shape_fn((p, p), |(i, j)| eig.eigenvectors[(i, ids[j])]);
    if values.iter().chain(&rotation).any(|v| !v.is_finite()) {
        return Err("non-finite eigendecomposition");
    }
    Ok((values, rotation))
}

#[derive(Clone)]
struct Precision {
    matrix: Matrix,
    logdet: f64,
}

fn inverse(cov: &Matrix) -> Result<Precision> {
    let (mut values, vectors) = symmetric_eigen(cov)?;
    let cutoff = values[0] * values.len() as f64 * f64::EPSILON;
    let mut logdet = 0.;
    for v in &mut values {
        if *v > cutoff {
            logdet -= v.ln();
            *v = v.recip();
        } else {
            *v = 0.;
            logdet = f64::NEG_INFINITY;
        }
    }
    let matrix = (&vectors * &values).dot(&vectors.t());
    check(&matrix, cov.ncols())?;
    Ok(Precision { matrix, logdet })
}

pub struct FittedCovariance {
    location: Vector,
    covariance: Matrix,
    shrinkage: f64,
    precision: Option<Precision>,
}

#[derive(Clone, Copy)]
pub enum ErrorNorm {
    Frobenius,
    Spectral,
}

impl FittedCovariance {
    pub fn location(&self) -> &Vector {
        &self.location
    }
    pub fn covariance(&self) -> &Matrix {
        &self.covariance
    }
    pub fn shrinkage(&self) -> f64 {
        self.shrinkage
    }
    fn get(&self) -> Result<Cow<'_, Precision>> {
        match &self.precision {
            Some(p) => Ok(Cow::Borrowed(p)),
            None => Ok(Cow::Owned(inverse(&self.covariance)?)),
        }
    }
    /// Symmetric Moore-Penrose inverse, computed on demand if not cached.
    pub fn get_precision(&self) -> Result<Matrix> {
        Ok(self.get()?.into_owned().matrix)
    }
    /// Compare to another covariance; optional scaling divides squared error by p.
    pub fn error_norm(
        &self,
        other: &Matrix,
        norm: ErrorNorm,
        scaling: bool,
        squared: bool,
    ) -> Result<f64> {
        let p = self.location.len();
        check(other, p)?;
        if other.nrows() != p {
            return Err("expected a square covariance matrix");
        }
        let diff = other - &self.covariance;
        let mut error = match norm {
            ErrorNorm::Frobenius => diff.iter().map(|v| v * v).sum(),
            ErrorNorm::Spectral => symmetric_eigen(&diff.t().dot(&diff))?.0[0].max(0.),
        };
        if scaling {
            error /= p as f64;
        }
        Ok(if squared { error } else { error.sqrt() })
    }
    fn distances(&self, x: &Matrix, precision: &Matrix) -> Result<Vector> {
        check(x, self.location.len())?;
        let values: Vec<_> = x
            .axis_iter(Axis(0))
            .into_par_iter()
            .with_min_len(128)
            .map_init(
                || Vector::zeros(x.ncols()),
                |z, row| {
                    z.assign(&row);
                    *z -= &self.location;
                    let mut d = 0.0_f64;
                    for (j, r) in precision.rows().into_iter().enumerate() {
                        d += z[j] * r.dot(z);
                    }
                    if !d.is_finite() {
                        return Err("distance overflow; rescale features");
                    }
                    Ok(d.max(0.))
                },
            )
            .collect::<Result<_>>()?;
        Ok(Vector::from_vec(values))
    }
    /// Squared Mahalanobis distances to the fitted location.
    pub fn mahalanobis(&self, x: &Matrix) -> Result<Vector> {
        self.distances(x, &self.get()?.matrix)
    }
    /// Average Gaussian log-likelihood. Singular covariances score −∞.
    pub fn score(&self, x: &Matrix) -> Result<f64> {
        let precision = self.get()?;
        let mean_d = self.distances(x, &precision.matrix)?.mean().unwrap();
        Ok(0.5 * (precision.logdet - mean_d - x.ncols() as f64 * std::f64::consts::TAU.ln()))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct EmpiricalCovariance {
    pub assume_centered: bool,
    pub store_precision: bool,
}
#[derive(Clone, Copy, Debug)]
pub struct ShrunkCovariance {
    pub assume_centered: bool,
    pub store_precision: bool,
    pub shrinkage: f64,
}
#[derive(Clone, Copy, Debug)]
pub struct LedoitWolf {
    pub assume_centered: bool,
    pub store_precision: bool,
}
#[derive(Clone, Copy, Debug)]
pub struct OAS {
    pub assume_centered: bool,
    pub store_precision: bool,
}

macro_rules! estimator {
    ($name:ident, $method:expr $(, $arg:ident = $default:expr)?) => {
        impl Default for $name {
            fn default() -> Self { Self::new($($default)?) }
        }
        impl $name {
            pub fn new($($arg: f64)?) -> Self {
                Self { assume_centered: false, store_precision: true, $($arg,)? }
            }
            pub fn assume_centered(mut self, v: bool) -> Self {
                self.assume_centered = v;
                self
            }
            pub fn store_precision(mut self, v: bool) -> Self {
                self.store_precision = v;
                self
            }
            pub fn fit(&self, x: &Matrix) -> Result<FittedCovariance> {
                CovarianceStats::from_batch(x, self.assume_centered)?
                    .estimate(($method)(self), self.store_precision)
            }
        }
    }
}
estimator!(EmpiricalCovariance, |_| Shrinkage::Fixed(0.));
estimator!(
    ShrunkCovariance,
    |m: &ShrunkCovariance| Shrinkage::Fixed(m.shrinkage),
    shrinkage = 0.1
);
estimator!(LedoitWolf, |_| Shrinkage::LedoitWolf);
estimator!(OAS, |_| Shrinkage::Oracle);
