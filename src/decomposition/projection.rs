use crate::{Axis, Matrix, Result, Vector, check, csr::Features};
use nalgebra::DMatrix;
use std::sync::OnceLock;

mod incremental;
mod sparse;
mod truncated;
pub use incremental::{IncrementalPCA, StreamingPCA};
pub use truncated::TruncatedSVD;

/// Centered principal component analysis. Dense fitting uses a full SVD.
/// CSR fitting applies the centered operator implicitly and computes only
/// the leading axes. Its count must be strictly below both dimensions;
/// `auto()` keeps one fewer than the smaller dimension on sparse input.
///
/// ```
/// use sklearn_rust::{array, decomposition::PCA};
/// let x = array![[1., 2.], [2., 4.], [3., 6.]];
/// let fit = PCA::new(1).fit_matrix(&x)?;
/// let z = fit.transform(&x)?;
/// assert!((fit.inverse_transform(&z)? - x).mapv(f64::abs).sum() < 1e-10);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
#[derive(Clone, Copy, Default)]
pub struct PCA {
    rank: Rank,
    whiten: bool,
    seed: u32,
}

#[derive(Clone, Copy, Default)]
enum Rank {
    #[default]
    All,
    Count(usize),
    Fraction(f64),
}

/// A fitted orthogonal projection. Rows of `components()` are unit axes.
pub struct Projection {
    components: Matrix,
    mean: Vector,
    singular_values: Vector,
    explained_variance: Vector,
    explained_variance_ratio: Vector,
    noise_variance: f64,
    whiten: bool,
    // Uncentered SVD needs no shift. Dense-only callers never construct
    // the sparse centering plan. An incremental refit replaces this state.
    centering: Option<OnceLock<sparse::Centering>>,
}

// Request right vectors only. No n_samples × n_samples covariance matrix.
pub(crate) fn decompose(a: DMatrix<f64>) -> Result<(Vector, DMatrix<f64>)> {
    if a.iter().any(|v| !v.is_finite()) {
        return Err("non-finite SVD input; rescale features");
    }
    let svd = a
        .try_svd(false, true, 5. * f64::EPSILON, 10_000)
        .ok_or("SVD failed to converge")?;
    let s = Vector::from_iter(svd.singular_values.iter().copied());
    let vt = svd.v_t.ok_or("missing right singular vectors")?;
    if s.iter().chain(vt.iter()).any(|v| !v.is_finite()) {
        return Err("SVD overflow; rescale features");
    }
    Ok((s, vt))
}

fn axes(vt: &DMatrix<f64>, k: usize) -> Matrix {
    let mut axes = Matrix::from_shape_fn((k, vt.ncols()), |(i, j)| vt[(i, j)]);
    orient(&mut axes);
    axes
}

fn orient(axes: &mut Matrix) {
    // Resolve sign ambiguity by making the first largest-magnitude loading positive.
    for mut row in axes.rows_mut() {
        let pivot = row
            .iter()
            .copied()
            .fold(0_f64, |a, b| if b.abs() > a.abs() { b } else { a });
        if pivot < 0. {
            row *= -1.;
        }
    }
}

impl PCA {
    pub fn new(n_components: usize) -> Self {
        Self {
            rank: Rank::Count(n_components),
            ..Self::default()
        }
    }
    pub fn auto() -> Self {
        Self::default()
    }
    /// Keep the fewest components whose cumulative ratio exceeds `fraction`.
    pub fn with_variance_ratio(fraction: f64) -> Self {
        Self {
            rank: Rank::Fraction(fraction),
            ..Self::default()
        }
    }
    pub fn with_whiten(mut self, whiten: bool) -> Self {
        self.whiten = whiten;
        self
    }

    /// Seed the initial subspace in the iterative CSR solver.
    pub fn with_seed(mut self, seed: u32) -> Self {
        self.seed = seed;
        self
    }

    /// Accept a unit target for compatibility with the full catalog's unsupervised interface.
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, _: &()) -> Result<Projection> {
        self.fit_matrix(x)
    }

    pub fn fit_matrix<'a>(&self, x: impl Into<Features<'a>>) -> Result<Projection> {
        let x = match x.into() {
            Features::Dense(x) => x,
            Features::Sparse(x) => return self.fit_sparse(x),
        };
        let (n, p) = x.dim();
        check(x, p)?;
        if n < 2 {
            return Err("PCA needs at least two samples");
        }
        let limit = n.min(p);
        match self.rank {
            Rank::Count(k) if k == 0 || k > limit => {
                return Err("invalid principal component count");
            }
            Rank::Fraction(q) if !(q > 0. && q < 1.) => {
                return Err("variance fraction must be between zero and one");
            }
            _ => {}
        }
        let mean = x.mean_axis(Axis(0)).unwrap();
        let a = DMatrix::from_fn(n, p, |i, j| x[[i, j]] - mean[j]);
        self.fit_centered(a, mean, n, None)
    }

    // With a truncated history the available singular values omit residual
    // variance. In that case use the exact total from the streaming moments.
    fn fit_centered(
        &self,
        a: DMatrix<f64>,
        mean: Vector,
        n: usize,
        total_variance: Option<f64>,
    ) -> Result<Projection> {
        let (s, vt) = decompose(a)?;
        let limit = s.len();
        let variance = s.mapv(|v| (v / ((n - 1) as f64).sqrt()).powi(2));
        let total = total_variance.unwrap_or_else(|| variance.sum());
        if !total.is_finite() || variance.iter().any(|v| !v.is_finite()) {
            return Err("variance overflow; rescale features");
        }
        let k = match self.rank {
            Rank::Count(k) => k,
            Rank::All => limit,
            Rank::Fraction(q) => {
                if total == 0. {
                    return Err("cannot select a variance fraction on constant data");
                }
                let mut sum = 0.;
                variance
                    .iter()
                    .position(|v| {
                        sum += v;
                        sum > q * total
                    })
                    .map_or(limit, |i| i + 1)
            }
        };
        let noise_variance = if k < limit {
            variance.iter().skip(k).sum::<f64>() / (limit - k) as f64
        } else {
            0.
        };
        let explained_variance = Vector::from_iter(variance.iter().take(k).copied());
        Ok(Projection {
            components: axes(&vt, k),
            mean,
            singular_values: Vector::from_iter(s.iter().take(k).copied()),
            explained_variance_ratio: &explained_variance / total,
            explained_variance,
            noise_variance,
            whiten: self.whiten,
            centering: Some(OnceLock::new()),
        })
    }
}

impl Projection {
    pub fn components(&self) -> &Matrix {
        &self.components
    }
    pub fn mean(&self) -> &Vector {
        &self.mean
    }
    pub fn singular_values(&self) -> &Vector {
        &self.singular_values
    }
    pub fn explained_variance(&self) -> &Vector {
        &self.explained_variance
    }
    /// Undefined (NaN) for a training set with zero total variance.
    pub fn explained_variance_ratio(&self) -> &Vector {
        &self.explained_variance_ratio
    }
    pub fn noise_variance(&self) -> f64 {
        self.noise_variance
    }

    /// Apply the projection to dense or compressed rows. Sparse centering
    /// handles large offsets before projection without expanding input rows.
    pub fn transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        self.transform_with_whitening(x, self.whiten)
    }

    /// Choose the scale at readout time, without changing the learned basis.
    pub fn transform_with_whitening<'a>(
        &self,
        x: impl Into<Features<'a>>,
        whiten: bool,
    ) -> Result<Matrix> {
        let x = x.into();
        if x.shape().1 != self.components.ncols() {
            return Err("feature count mismatch");
        }
        let mut z = match x {
            Features::Dense(x) => {
                check(x, self.components.ncols())?;
                if self.centering.is_some() {
                    (x - &self.mean).dot(&self.components.t())
                } else {
                    x.dot(&self.components.t())
                }
            }
            Features::Sparse(x) => sparse::project(self, x),
        };
        if whiten {
            z /= &self.explained_variance.mapv(|v| v.sqrt().max(f64::EPSILON));
        }
        check(&z, self.components.nrows())?;
        Ok(z)
    }
    pub fn inverse_transform(&self, z: &Matrix) -> Result<Matrix> {
        self.inverse_with_whitening(z, self.whiten)
    }

    /// Reconstruct scores produced by [`Self::transform_with_whitening`].
    pub fn inverse_with_whitening(&self, z: &Matrix, whiten: bool) -> Result<Matrix> {
        check(z, self.components.nrows())?;
        let mut x = if whiten {
            (z * &self.explained_variance.mapv(f64::sqrt)).dot(&self.components)
        } else {
            z.dot(&self.components)
        };
        if self.centering.is_some() {
            x += &self.mean;
        }
        check(&x, self.components.ncols())?;
        Ok(x)
    }
}
