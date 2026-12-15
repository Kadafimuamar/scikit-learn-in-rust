//! One training covariance factorization supplies the likelihood, its
//! optional gradient, the predictive weights and the uncertainty solve.
use super::Kernel;
use crate::{Matrix, Vector};
use nalgebra::{Cholesky, DMatrix, Dyn};

const LN_2PI: f64 = 1.837_877_066_409_345_5;

pub(super) struct Posterior {
    pub kernel: Kernel,
    pub likelihood: f64,
    pub alpha: DMatrix<f64>,
    pub chol: Cholesky<f64, Dyn>,
}

impl Posterior {
    /// A non-positive-definite trial has no posterior. In particular, it
    /// must not displace an earlier accepted point during a line search.
    pub fn evaluate(
        kernel: Kernel,
        x: &Matrix,
        y: &Matrix,
        noise: &Vector,
        gradient: Option<&mut [f64]>,
    ) -> Option<Self> {
        let (n, t) = y.dim();
        let (mut k, derivatives) = kernel.gram(x, gradient.is_some());
        k.diag_mut().scaled_add(1., noise);
        // All Gram constructors produce a symmetric, packed matrix. Its
        // row-major buffer is also the column-major buffer of Kᵀ = K.
        debug_assert!(k.is_standard_layout());
        let (data, offset) = k.into_raw_vec_and_offset();
        debug_assert_eq!(offset, Some(0));
        let chol = DMatrix::from_vec(n, n, data).cholesky()?;
        let mut alpha = DMatrix::from_fn(n, t, |i, j| y[[i, j]]);
        chol.solve_mut(&mut alpha);

        let half_log_det: f64 = (0..n).map(|i| chol.l_dirty()[(i, i)].ln()).sum();
        let fit: f64 = (0..t)
            .map(|j| (0..n).map(|i| y[[i, j]] * alpha[(i, j)]).sum::<f64>())
            .sum();
        let likelihood = -0.5 * fit - t as f64 * (half_log_det + 0.5 * n as f64 * LN_2PI);
        if let Some(g) = gradient.filter(|g| !g.is_empty()) {
            // Reuse the inverse's allocation for ααᵀ − t K⁻¹. Keep the
            // original row order in the trace sum for the line search.
            let mut inner = chol.inverse();
            for j in 0..n {
                for i in 0..n {
                    let dot = (0..t).map(|c| alpha[(i, c)] * alpha[(j, c)]).sum::<f64>();
                    inner[(i, j)] = dot - t as f64 * inner[(i, j)];
                }
            }
            for (out, d) in g.iter_mut().zip(derivatives) {
                let mut sum = 0.;
                for i in 0..n {
                    for j in 0..n {
                        sum += inner[(i, j)] * d[[j, i]];
                    }
                }
                *out = 0.5 * sum;
            }
        }
        Some(Self {
            kernel,
            likelihood,
            alpha,
            chol,
        })
    }
}
