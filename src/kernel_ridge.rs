//! Weighted kernel ridge regression. Fitting requires a square training
//! kernel. Prediction projects new rows in bounded blocks.
pub use crate::metrics::pairwise::Kernel;
use crate::{
    Axis, Matrix, Result, Vector, check, covariance::symmetric_eigen, csr::Features,
    metrics::pairwise::Basis,
};
use nalgebra::DMatrix;

#[cfg(feature = "full")]
pub use ferrolearn_kernel as backend;

#[derive(Clone, Copy, Debug)]
pub struct KernelRidge {
    pub alpha: f64,
    pub kernel: Kernel,
}

impl Default for KernelRidge {
    fn default() -> Self {
        Self {
            alpha: 1.,
            kernel: Kernel::Linear,
        }
    }
}

pub struct KernelFit {
    pub dual_coef: Matrix,
    kernel: Kernel,
    basis: Basis,
}

fn solve(gram: &Matrix, rhs: &Matrix, alpha: &[f64]) -> Result<Matrix> {
    let n = gram.nrows();
    if alpha.iter().all(|&a| a == alpha[0]) && alpha[0] > 0. {
        let regularized = DMatrix::from_fn(n, n, |i, j| {
            gram[[i, j]] + if i == j { alpha[0] } else { 0. }
        });
        if let Some(cholesky) = regularized.cholesky() {
            let mut z = DMatrix::from_fn(n, rhs.ncols(), |i, j| rhs[[i, j]]);
            cholesky.solve_mut(&mut z);
            return Ok(Matrix::from_shape_fn(rhs.dim(), |(i, j)| z[(i, j)]));
        }
    }
    // One spectrum serves every target penalty. Drop only the numerical
    // null space when a shifted system is singular (minimum norm solution).
    let (eigenvalues, v) = symmetric_eigen(gram)?;
    let mut z = v.t().dot(rhs);
    for (j, mut col) in z.columns_mut().into_iter().enumerate() {
        let a = alpha[j % alpha.len()];
        let cutoff = (eigenvalues[0] + a)
            .abs()
            .max((eigenvalues[n - 1] + a).abs())
            * n as f64
            * f64::EPSILON;
        for (value, &lambda) in col.iter_mut().zip(&eigenvalues) {
            let d = lambda + a;
            *value = if d.abs() > cutoff { *value / d } else { 0. };
        }
    }
    Ok(v.dot(&z))
}

impl KernelRidge {
    pub fn new(alpha: f64) -> Self {
        Self {
            alpha,
            ..Self::default()
        }
    }
    pub fn with_kernel(mut self, kernel: Kernel) -> Self {
        self.kernel = kernel;
        self
    }
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<KernelFit> {
        self.fit_targets(x, &y.clone().insert_axis(Axis(1)), None, None)
    }
    /// Solve multiple targets together. If supplied, `penalties` overrides
    /// alpha with one common value or one regularizer per target.
    pub fn fit_targets<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Matrix,
        weights: Option<&Vector>,
        penalties: Option<&[f64]>,
    ) -> Result<KernelFit> {
        let x = x.into();
        let n = x.shape().0;
        check(y, y.ncols())?;
        let alpha = penalties.unwrap_or(std::slice::from_ref(&self.alpha));
        if y.nrows() != n
            || !(alpha.len() == 1 || alpha.len() == y.ncols())
            || alpha.iter().any(|a| !a.is_finite() || *a < 0.)
        {
            return Err("expected matching targets and one nonnegative alpha or one per target");
        }
        let mut rhs = y.clone();
        let w = if let Some(w) = weights {
            if w.len() != n || w.iter().any(|v| !v.is_finite() || *v < 0.) {
                return Err("expected one finite nonnegative weight per sample");
            }
            if !w.iter().any(|v| *v > 0.) {
                return Err("sample weights must have positive mass");
            }
            Some(w.mapv(f64::sqrt))
        } else {
            None
        };
        let mut gram = self.kernel.gram(x)?;
        if let Some(s) = &w {
            gram *= s;
            let col = s.view().insert_axis(Axis(1));
            gram *= &col;
            rhs *= &col;
        }
        let mut dual_coef = solve(&gram, &rhs, alpha)?;
        drop(gram);
        if let Some(s) = w {
            dual_coef *= &s.insert_axis(Axis(1));
        }
        check(&dual_coef, y.ncols())?;
        let basis = Basis::training(self.kernel, x)?;
        Ok(KernelFit {
            dual_coef,
            kernel: self.kernel,
            basis,
        })
    }
}

impl KernelFit {
    pub fn predict_targets<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        self.kernel.project(x.into(), &self.basis, &self.dual_coef)
    }
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Vector> {
        if self.dual_coef.ncols() != 1 {
            return Err("use predict_targets for multi-output regression");
        }
        Ok(self.predict_targets(x)?.remove_axis(Axis(1)))
    }
}
