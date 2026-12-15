use super::Kernel;
use crate::{Axis, Labels, Matrix, Result, Vector, argmax, check, classes, logit};
use nalgebra::{DMatrix, DVector};
use statrs::function::{erf::erf, gamma::gamma_lr};

/// Gaussian process classification with a logistic link and Laplace posterior.
///
/// Fits one binary model for two classes and one per class (one-vs-rest)
/// otherwise. Kernel parameters stay fixed; there is no hyperparameter search,
/// one-vs-one mode or joint multiclass likelihood. Intended for small dense
/// datasets: each binary model takes O(n³) time per Newton step and O(n²)
/// storage. With `full`, the FerroLearn classifier is available via
/// `gaussian_process::backend`.
///
/// ```
/// use sklearn_rust::{array, gaussian_process::{GaussianProcessClassifier, Kernel}};
/// let fit = GaussianProcessClassifier::new(Kernel::rbf(0.8))
///     .fit(&array![[-1.], [-0.5], [0.5], [1.]], &array![2, 2, 7, 7])?;
/// assert_eq!(fit.predict(&array![[-0.8], [0.8]])?, array![2, 7]);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct GaussianProcessClassifier {
    /// Covariance at the supplied values. `None` (default) uses constant(1) * RBF(1).
    pub kernel: Option<Kernel>,
    /// Maximum Newton steps per binary model (default 100, must be positive).
    pub max_iter_predict: usize,
    /// Absolute tolerance on changes in approximate log marginal likelihood
    /// (default 1e-10, must be finite and positive).
    pub tol: f64,
}

impl Default for GaussianProcessClassifier {
    fn default() -> Self {
        Self {
            kernel: None,
            max_iter_predict: 100,
            tol: 1e-10,
        }
    }
}

/// Mode-finding diagnostics for a single binary task.
#[derive(Clone, Debug)]
pub struct LaplaceDiagnostics {
    /// Label encoded as one against all other labels.
    pub positive_class: usize,
    /// Number of Newton steps taken.
    pub n_iter: usize,
    /// Whether the likelihood change met the tolerance before or at the cap.
    pub converged: bool,
    /// Laplace approximation at the final step.
    pub log_marginal_likelihood: f64,
}

struct Posterior {
    residual: Vector,
    sqrt_w: DVector<f64>,
    lower: DMatrix<f64>,
}

/// Fitted binary or one-vs-rest logistic Gaussian processes.
pub struct FittedGaussianProcessClassifier {
    /// One entry for the larger label in binary classification, otherwise
    /// one per class in ascending label order.
    pub diagnostics: Vec<LaplaceDiagnostics>,
    /// Mean approximate log marginal likelihood across the binary tasks.
    pub log_marginal_likelihood: f64,
    kernel: Kernel,
    classes: Vec<usize>,
    x_train: Matrix,
    models: Vec<Posterior>,
}

impl GaussianProcessClassifier {
    /// Use the given kernel at its current hyperparameter values.
    pub fn new(kernel: Kernel) -> Self {
        Self {
            kernel: Some(kernel),
            ..Self::default()
        }
    }

    /// Fit nonempty, finite dense `x` (samples × features) with one `usize`
    /// label per row. At least two distinct labels are required. A fit that
    /// reaches the iteration limit remains usable; check `diagnostics`.
    pub fn fit(&self, x: &Matrix, y: &Labels) -> Result<FittedGaussianProcessClassifier> {
        let classes = classes(x, y)?;
        if classes.len() < 2 {
            return Err("expected at least two classes");
        }
        if self.max_iter_predict == 0 || !(self.tol.is_finite() && self.tol > 0.) {
            return Err("expected positive max_iter_predict and finite positive tol");
        }
        let kernel = self.kernel.clone().unwrap_or_default();
        kernel.validate(x.ncols())?;
        let kernel = kernel.fixed();
        let (gram, _) = kernel.gram(x, false);
        if !crate::finite_matrix(gram.view()) {
            return Err("non-finite training covariance");
        }
        let k = DMatrix::from_fn(y.len(), y.len(), |i, j| gram[[i, j]]);
        drop(gram);
        let tasks = if classes.len() == 2 {
            &classes[1..]
        } else {
            &classes
        };
        let mut models = Vec::with_capacity(tasks.len());
        let mut diagnostics = Vec::with_capacity(tasks.len());
        for &label in tasks {
            let (model, info) = self.posterior(&k, y, label)?;
            models.push(model);
            diagnostics.push(info);
        }
        let log_marginal_likelihood = diagnostics
            .iter()
            .map(|d| d.log_marginal_likelihood)
            .sum::<f64>()
            / tasks.len() as f64;
        Ok(FittedGaussianProcessClassifier {
            diagnostics,
            log_marginal_likelihood,
            kernel,
            classes,
            x_train: x.clone(),
            models,
        })
    }

    // GPML Algorithm 3.1. Factor I + sqrt(W) K sqrt(W), not K: even
    // duplicate observations and rank-deficient kernels are admissible.
    fn posterior(
        &self,
        k: &DMatrix<f64>,
        y: &Labels,
        positive_class: usize,
    ) -> Result<(Posterior, LaplaceDiagnostics)> {
        let n = y.len();
        let mut f = DVector::zeros(n);
        let mut previous = f64::NEG_INFINITY;
        let mut residual = Vector::zeros(n);
        let mut sqrt_w = DVector::zeros(n);
        let mut b = DVector::zeros(n);
        for n_iter in 1..=self.max_iter_predict {
            for i in 0..n {
                let [q, p] = logit::binary_probabilities(f[i]);
                residual[i] = if y[i] == positive_class { q } else { -p };
                sqrt_w[i] = (p * q).sqrt();
                b[i] = p * q * f[i] + residual[i];
            }
            let system = DMatrix::from_fn(n, n, |i, j| {
                sqrt_w[i] * k[(i, j)] * sqrt_w[j] + f64::from(i == j)
            });
            let chol = system
                .cholesky()
                .ok_or("Laplace system is not positive definite")?;
            let rhs = sqrt_w.component_mul(&(k * &b));
            let a = &b - sqrt_w.component_mul(&chol.solve(&rhs));
            f = k * &a;
            let loss: f64 = f
                .iter()
                .zip(y)
                .map(|(&z, &label)| logit::binary_loss(z, usize::from(label == positive_class)).0)
                .sum();
            let log_marginal_likelihood = -0.5 * a.dot(&f) - loss - 0.5 * chol.ln_determinant();
            if !log_marginal_likelihood.is_finite() {
                return Err("non-finite Laplace log marginal likelihood");
            }
            let converged = (log_marginal_likelihood - previous).abs() < self.tol;
            if converged || n_iter == self.max_iter_predict {
                return Ok((
                    Posterior {
                        residual,
                        sqrt_w,
                        lower: chol.unpack(),
                    },
                    LaplaceDiagnostics {
                        positive_class,
                        n_iter,
                        converged,
                        log_marginal_likelihood,
                    },
                ));
            }
            previous = log_marginal_likelihood;
        }
        unreachable!("max_iter_predict is positive")
    }
}

impl FittedGaussianProcessClassifier {
    /// Distinct training labels in probability column order.
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }

    /// Fixed covariance shared by all binary tasks.
    pub fn kernel(&self) -> &Kernel {
        &self.kernel
    }

    fn cross_and_mean(&self, x: &Matrix) -> Result<(Matrix, Matrix)> {
        check(x, self.x_train.ncols())?;
        let cross = self.kernel.cross(x, &self.x_train);
        let mut mean = Matrix::zeros((x.nrows(), self.models.len()));
        for (mut col, model) in mean.columns_mut().into_iter().zip(&self.models) {
            col.assign(&cross.dot(&model.residual));
        }
        if !crate::finite_matrix(mean.view()) {
            return Err("non-finite latent mean");
        }
        Ok((cross, mean))
    }

    /// Latent means at finite query rows with the training feature count.
    /// One column for the positive (larger) binary label, otherwise one
    /// per class. Multiclass prediction also accounts for latent variance.
    pub fn decision_function(&self, x: &Matrix) -> Result<Matrix> {
        Ok(self.cross_and_mean(x)?.1)
    }

    /// Latent Gaussian means and variances, both in `decision_function` order.
    pub fn latent_mean_and_variance(&self, x: &Matrix) -> Result<(Matrix, Matrix)> {
        let (cross, mean) = self.cross_and_mean(x)?;
        let prior = self.kernel.diag(x);
        let mut variance = Matrix::zeros(mean.dim());
        for (j, model) in self.models.iter().enumerate() {
            // GPML Algorithm 3.2: subtract diag(Vᵀ V) without forming it.
            let mut v = DMatrix::from_fn(cross.ncols(), cross.nrows(), |i, r| {
                model.sqrt_w[i] * cross[[r, i]]
            });
            if !model.lower.solve_lower_triangular_mut(&mut v) {
                return Err("singular Laplace factor");
            }
            for r in 0..x.nrows() {
                let var = prior[r] - v.column(r).norm_squared();
                if !var.is_finite() {
                    return Err("non-finite latent variance");
                }
                variance[[r, j]] = var.max(0.);
            }
        }
        Ok((mean, variance))
    }

    /// Approximate predictive probabilities (samples × sorted classes).
    /// Independent one-vs-rest probabilities are normalized per row.
    pub fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        let (mut mean, variance) = self.latent_mean_and_variance(x)?;
        mean.zip_mut_with(&variance, |m, &v| *m = integrated_logistic(*m, v));
        if self.classes.len() == 2 {
            return Ok(Matrix::from_shape_fn((x.nrows(), 2), |(i, j)| {
                let p = mean[[i, 0]];
                if j == 0 { 1. - p } else { p }
            }));
        }
        for mut row in mean.rows_mut() {
            let total = row.sum();
            if total <= 0. {
                return Err("zero total one-vs-rest probability");
            }
            row /= total;
        }
        Ok(mean)
    }

    /// Choose by latent sign for binary classification, or by largest
    /// predictive probability for multiclass. Ties favor the smaller label.
    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        if self.classes.len() == 2 {
            return Ok(self
                .decision_function(x)?
                .column(0)
                .mapv(|z| self.classes[usize::from(z > 0.)]));
        }
        Ok(self
            .predict_proba(x)?
            .map_axis(Axis(1), |row| self.classes[argmax(row)]))
    }
}

// Williams & Barber, Appendix A, with scikit-learn's five erf coefficients.
// Integrating the erf terms analytically avoids division by a small variance.
// Center at exactly 1/2 (the rounded coefficients sum to 1 - 1e-8).
fn integrated_logistic(mean: f64, variance: f64) -> f64 {
    const TERMS: [(f64, f64); 5] = [
        (0.41, -1854.8214151),
        (0.40, 3516.89893646),
        (0.37, 221.29346712),
        (0.44, 128.12323805),
        (0.39, -2010.49422654),
    ];
    let adjustment: f64 = TERMS
        .iter()
        .map(|&(scale, weight)| {
            let z = scale * mean / (1. + 2. * scale * scale * variance).sqrt();
            // The large, alternating weights amplify rounding in statrs'
            // complementary-erf approximation. Use erf(z) = sign(z) P(½,z²)
            // in that range, up to where erf rounds to ±1.
            let value = if (0.5..6.).contains(&z.abs()) {
                gamma_lr(0.5, z * z).copysign(z)
            } else {
                erf(z)
            };
            weight * value
        })
        .sum();
    (0.5 + 0.5 * adjustment).clamp(0., 1.)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array;

    #[test]
    fn conflicting_duplicates_have_an_analytic_posterior() -> Result<()> {
        let fit = GaussianProcessClassifier::default().fit(&array![[0.], [0.]], &array![9, 2])?;
        // At the mode f = 0, the two observations each add precision 1/4.
        let query = array![[0.], [1.]];
        let (mean, var) = fit.latent_mean_and_variance(&query)?;
        assert_eq!(mean, Matrix::zeros((2, 1)));
        assert!((var[[0, 0]] - 2. / 3.).abs() < 1e-14);
        assert!((var[[1, 0]] - (1. - (-1_f64).exp() / 3.)).abs() < 1e-14);
        let evidence = -2. * 2_f64.ln() - 0.5 * 1.5_f64.ln();
        assert!((fit.log_marginal_likelihood - evidence).abs() < 1e-14);
        assert_eq!(fit.diagnostics.len(), 1);
        assert!(fit.diagnostics[0].converged);
        assert_eq!(fit.diagnostics[0].positive_class, 9);
        assert_eq!(fit.predict_proba(&query)?, Matrix::from_elem((2, 2), 0.5));
        assert_eq!(fit.predict(&query)?, array![2, 2]);
        Ok(())
    }

    #[test]
    fn one_vs_rest_preserves_label_order_and_normalizes() -> Result<()> {
        let x = array![[-3.], [-2.], [-0.2], [0.3], [2.], [3.]];
        let y = array![17, 17, 2, 2, 8, 8];
        let kernel = Kernel::constant(3.) * Kernel::rbf(0.8) + Kernel::white(0.2);
        let mut model = GaussianProcessClassifier::new(kernel.clone());
        let fit = model.fit(&x, &y)?;
        assert_eq!(fit.kernel(), &kernel.fixed());
        assert_eq!(fit.classes(), &[2, 8, 17]);
        assert_eq!(fit.diagnostics.len(), 3);
        for (info, &label) in fit.diagnostics.iter().zip(fit.classes()) {
            assert_eq!(info.positive_class, label);
            assert!(info.converged);
        }
        let query = array![[-2.5], [0.], [2.6], [100.]];
        assert_eq!(fit.predict(&query)?, array![17, 2, 8, 2]);
        let probabilities = fit.predict_proba(&query)?;
        for row in probabilities.rows() {
            assert!((row.sum() - 1.).abs() < 1e-14);
            assert!(row.iter().all(|p| (0.0..=1.0).contains(p)));
        }
        assert_eq!(probabilities.row(3), array![1. / 3., 1. / 3., 1. / 3.]);

        model.max_iter_predict = 1;
        let limited = model.fit(&x, &y)?;
        assert!(
            limited
                .diagnostics
                .iter()
                .all(|d| !d.converged && d.n_iter == 1)
        );
        Ok(())
    }

    #[test]
    fn invalid_inputs_options_and_covariances_are_rejected() -> Result<()> {
        let x = array![[0.], [1.]];
        let y = array![0, 1];
        let mut model = GaussianProcessClassifier::default();
        assert!(model.fit(&x, &array![0]).is_err());
        assert!(model.fit(&x, &array![3, 3]).is_err());
        assert!(model.fit(&array![[0.], [f64::NAN]], &y).is_err());
        let fit = model.fit(&x, &y)?;
        assert!(fit.predict(&array![[0., 1.]]).is_err());
        assert!(fit.predict_proba(&array![[f64::INFINITY]]).is_err());
        model.kernel = Some(Kernel::rbf_ard(&[1., 1.]));
        assert!(model.fit(&x, &y).is_err());
        model.kernel = Some(Kernel::constant(f64::MAX) * Kernel::constant(2.));
        assert!(model.fit(&x, &y).is_err());
        model.kernel = None;
        model.max_iter_predict = 0;
        assert!(model.fit(&x, &y).is_err());
        model.max_iter_predict = 10;
        model.tol = f64::NAN;
        assert!(model.fit(&x, &y).is_err());
        Ok(())
    }
}
