//! Gaussian process regression and fixed-kernel Laplace classification.
//! For regression (Rasmussen and Williams, Algorithm 2.1):
//! Kernel hyperparameters live in log space and are fitted by maximizing the
//! log marginal likelihood with L-BFGS kept inside the log bounds, from the
//! initial kernel and from seeded restarts drawn uniformly within the bounds.
//! Starts whose training kernel is not positive definite are skipped.
use crate::{Axis, Matrix, Result, Vector, check, mt19937::Mt19937};
use nalgebra::{DMatrix, DMatrixViewMut};
use std::ops::{Add, Mul};

#[cfg(feature = "full")]
pub use ferrolearn_kernel as backend;

mod classifier;
mod posterior;
pub use classifier::{
    FittedGaussianProcessClassifier, GaussianProcessClassifier, LaplaceDiagnostics,
};
use posterior::Posterior;

/// Default hyperparameter bounds, as in scikit-learn.
pub const BOUNDS: (f64, f64) = (1e-5, 1e5);

/// A covariance function. Leaves carry one hyperparameter (one per feature for
/// an anisotropic RBF) and its bounds; `None` bounds keep it fixed.
#[derive(Clone, Debug, PartialEq)]
pub enum Kernel {
    /// `value` everywhere.
    Constant {
        value: f64,
        bounds: Option<(f64, f64)>,
    },
    /// `exp(-|x - y|^2 / (2 l^2))`; one length scale or one per feature.
    Rbf {
        length_scale: Vec<f64>,
        bounds: Option<(f64, f64)>,
    },
    /// `noise_level` on the training diagonal only, zero between distinct
    /// sample sets, so predictive means exclude it and variances include it.
    White {
        noise_level: f64,
        bounds: Option<(f64, f64)>,
    },
    Sum(Box<Kernel>, Box<Kernel>),
    Product(Box<Kernel>, Box<Kernel>),
}

impl Default for Kernel {
    /// Unit amplitude and length scale, both with adjustable bounds.
    fn default() -> Self {
        Self::constant(1.) * Self::rbf(1.)
    }
}

impl Add for Kernel {
    type Output = Kernel;
    fn add(self, other: Kernel) -> Kernel {
        Kernel::Sum(Box::new(self), Box::new(other))
    }
}

impl Mul for Kernel {
    type Output = Kernel;
    fn mul(self, other: Kernel) -> Kernel {
        Kernel::Product(Box::new(self), Box::new(other))
    }
}

impl Kernel {
    pub fn constant(value: f64) -> Self {
        Self::Constant {
            value,
            bounds: Some(BOUNDS),
        }
    }
    pub fn rbf(length_scale: f64) -> Self {
        Self::Rbf {
            length_scale: vec![length_scale],
            bounds: Some(BOUNDS),
        }
    }
    /// An anisotropic RBF with one length scale per feature.
    pub fn rbf_ard(length_scale: &[f64]) -> Self {
        Self::Rbf {
            length_scale: length_scale.to_vec(),
            bounds: Some(BOUNDS),
        }
    }
    pub fn white(noise_level: f64) -> Self {
        Self::White {
            noise_level,
            bounds: Some(BOUNDS),
        }
    }
    /// Set the bounds of a leaf kernel; composite kernels are unchanged.
    pub fn with_bounds(mut self, low: f64, high: f64) -> Self {
        if let Self::Constant { bounds, .. }
        | Self::Rbf { bounds, .. }
        | Self::White { bounds, .. } = &mut self
        {
            *bounds = Some((low, high));
        }
        self
    }
    /// Keep every hyperparameter of this kernel at its current value.
    pub fn fixed(mut self) -> Self {
        self.visit(&mut |leaf| match leaf {
            Self::Constant { bounds, .. }
            | Self::Rbf { bounds, .. }
            | Self::White { bounds, .. } => *bounds = None,
            _ => {}
        });
        self
    }

    fn visit(&mut self, f: &mut impl FnMut(&mut Kernel)) {
        match self {
            Self::Sum(a, b) | Self::Product(a, b) => {
                a.visit(f);
                b.visit(f);
            }
            leaf => f(leaf),
        }
    }

    fn leaves<'a>(&'a self, out: &mut Vec<&'a Kernel>) {
        match self {
            Self::Sum(a, b) | Self::Product(a, b) => {
                a.leaves(out);
                b.leaves(out);
            }
            leaf => out.push(leaf),
        }
    }

    /// Log of the free hyperparameters, left operand first.
    pub fn theta(&self) -> Vec<f64> {
        let mut leaves = Vec::new();
        self.leaves(&mut leaves);
        let mut theta = Vec::new();
        for leaf in leaves {
            match leaf {
                Self::Constant {
                    value,
                    bounds: Some(_),
                } => theta.push(value.ln()),
                Self::White {
                    noise_level,
                    bounds: Some(_),
                } => theta.push(noise_level.ln()),
                Self::Rbf {
                    length_scale,
                    bounds: Some(_),
                } => theta.extend(length_scale.iter().map(|l| l.ln())),
                _ => {}
            }
        }
        theta
    }

    /// Log bounds of the free hyperparameters, in `theta` order.
    pub fn bounds(&self) -> Vec<(f64, f64)> {
        let mut leaves = Vec::new();
        self.leaves(&mut leaves);
        let mut out = Vec::new();
        for leaf in leaves {
            match leaf {
                Self::Constant {
                    bounds: Some((l, h)),
                    ..
                }
                | Self::White {
                    bounds: Some((l, h)),
                    ..
                } => out.push((l.ln(), h.ln())),
                Self::Rbf {
                    length_scale,
                    bounds: Some((l, h)),
                } => out.extend(std::iter::repeat_n((l.ln(), h.ln()), length_scale.len())),
                _ => {}
            }
        }
        out
    }

    /// A copy with the free hyperparameters set from log values.
    pub fn with_theta(&self, theta: &[f64]) -> Result<Self> {
        let mut kernel = self.clone();
        let mut values = theta.iter().map(|t| t.exp());
        let mut short = false;
        let mut take = |slot: &mut f64| match values.next() {
            Some(v) => *slot = v,
            None => short = true,
        };
        kernel.visit(&mut |leaf| match leaf {
            Self::Constant {
                value,
                bounds: Some(_),
            } => take(value),
            Self::White {
                noise_level,
                bounds: Some(_),
            } => take(noise_level),
            Self::Rbf {
                length_scale,
                bounds: Some(_),
            } => length_scale.iter_mut().for_each(&mut take),
            _ => {}
        });
        if short || values.next().is_some() {
            return Err("expected one log hyperparameter per free kernel parameter");
        }
        Ok(kernel)
    }

    fn validate(&self, features: usize) -> Result<()> {
        let mut leaves = Vec::new();
        self.leaves(&mut leaves);
        for leaf in leaves {
            let (values, bounds): (&[f64], _) = match leaf {
                Self::Constant { value, bounds } => (std::slice::from_ref(value), bounds),
                Self::White {
                    noise_level,
                    bounds,
                } => (std::slice::from_ref(noise_level), bounds),
                Self::Rbf {
                    length_scale,
                    bounds,
                } => {
                    if !(length_scale.len() == 1 || length_scale.len() == features) {
                        return Err("expected one RBF length scale or one per feature");
                    }
                    (length_scale.as_slice(), bounds)
                }
                _ => unreachable!(),
            };
            if values.iter().any(|v| !(v.is_finite() && *v > 0.)) {
                return Err("kernel hyperparameters must be finite and positive");
            }
            if let Some((l, h)) = bounds
                && !(l.is_finite() && h.is_finite() && 0. < *l && l < h)
            {
                return Err("kernel bounds must satisfy 0 < low < high < inf");
            }
        }
        Ok(())
    }

    /// Cross covariance between the rows of `x` and `y`.
    pub fn matrix(&self, x: &Matrix, y: &Matrix) -> Result<Matrix> {
        if x.ncols() != y.ncols() {
            return Err("expected matching feature counts");
        }
        self.validate(x.ncols())?;
        Ok(self.cross(x, y))
    }

    fn cross(&self, x: &Matrix, y: &Matrix) -> Matrix {
        match self {
            Self::Constant { value, .. } => Matrix::from_elem((x.nrows(), y.nrows()), *value),
            Self::White { .. } => Matrix::zeros((x.nrows(), y.nrows())),
            Self::Rbf { length_scale, .. } => {
                let scale = |d: usize| length_scale[if length_scale.len() == 1 { 0 } else { d }];
                Matrix::from_shape_fn((x.nrows(), y.nrows()), |(i, j)| {
                    let mut s = 0.;
                    for d in 0..x.ncols() {
                        s += ((x[[i, d]] - y[[j, d]]) / scale(d)).powi(2);
                    }
                    (-0.5 * s).exp()
                })
            }
            Self::Sum(a, b) => a.cross(x, y) + b.cross(x, y),
            Self::Product(a, b) => a.cross(x, y) * b.cross(x, y),
        }
    }

    /// The prior variance of each row: `k(x, x)` including white noise.
    pub fn diag(&self, x: &Matrix) -> Vector {
        match self {
            Self::Constant { value, .. } => Vector::from_elem(x.nrows(), *value),
            Self::White { noise_level, .. } => Vector::from_elem(x.nrows(), *noise_level),
            Self::Rbf { .. } => Vector::ones(x.nrows()),
            Self::Sum(a, b) => a.diag(x) + b.diag(x),
            Self::Product(a, b) => a.diag(x) * b.diag(x),
        }
    }

    /// The training covariance and its derivatives with respect to `theta`.
    fn gram(&self, x: &Matrix, gradient: bool) -> (Matrix, Vec<Matrix>) {
        let n = x.nrows();
        match self {
            Self::Constant { value, bounds } => {
                let k = Matrix::from_elem((n, n), *value);
                let g = if gradient && bounds.is_some() {
                    vec![k.clone()]
                } else {
                    vec![]
                };
                (k, g)
            }
            Self::White {
                noise_level,
                bounds,
            } => {
                let k = Matrix::eye(n) * *noise_level;
                let g = if gradient && bounds.is_some() {
                    vec![k.clone()]
                } else {
                    vec![]
                };
                (k, g)
            }
            Self::Rbf {
                length_scale,
                bounds,
            } => {
                let k = self.cross(x, x);
                let mut g = Vec::new();
                if gradient && bounds.is_some() {
                    if length_scale.len() == 1 {
                        let l2 = length_scale[0].powi(2);
                        g.push(Matrix::from_shape_fn((n, n), |(i, j)| {
                            let s: f64 = (0..x.ncols())
                                .map(|d| (x[[i, d]] - x[[j, d]]).powi(2))
                                .sum();
                            k[[i, j]] * s / l2
                        }));
                    } else {
                        for (d, l) in length_scale.iter().enumerate() {
                            g.push(Matrix::from_shape_fn((n, n), |(i, j)| {
                                k[[i, j]] * ((x[[i, d]] - x[[j, d]]) / l).powi(2)
                            }));
                        }
                    }
                }
                (k, g)
            }
            Self::Sum(a, b) => {
                let (ka, mut ga) = a.gram(x, gradient);
                let (kb, gb) = b.gram(x, gradient);
                ga.extend(gb);
                (ka + kb, ga)
            }
            Self::Product(a, b) => {
                let (ka, ga) = a.gram(x, gradient);
                let (kb, gb) = b.gram(x, gradient);
                let mut g: Vec<Matrix> = ga.into_iter().map(|d| d * &kb).collect();
                g.extend(gb.into_iter().map(|d| d * &ka));
                (ka * kb, g)
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct GaussianProcessRegressor {
    /// `None` starts at `constant(1) * rbf(1)`. As in scikit-learn 1.10,
    /// both parameters are fitted unless `optimize` is false.
    pub kernel: Option<Kernel>,
    /// Added to the training diagonal (noise variance and jitter).
    pub alpha: f64,
    /// Fit the free hyperparameters; `false` keeps the kernel as given.
    pub optimize: bool,
    /// Extra L-BFGS starts drawn uniformly within the log bounds.
    pub n_restarts: usize,
    /// Center and scale each target before fitting (population std).
    pub normalize_y: bool,
    pub seed: u32,
    pub max_iter: usize,
    /// Stopping tolerance on the largest gradient entry.
    pub tol: f64,
}

impl Default for GaussianProcessRegressor {
    fn default() -> Self {
        Self {
            kernel: None,
            alpha: 1e-10,
            optimize: true,
            n_restarts: 0,
            normalize_y: false,
            seed: 0,
            max_iter: 15_000,
            tol: 1e-9,
        }
    }
}

pub struct GaussianProcessFit {
    /// The kernel at the fitted hyperparameters.
    pub kernel: Kernel,
    /// Log marginal likelihood of the training targets at `kernel`.
    pub log_marginal_likelihood: f64,
    /// `K^-1 y` of the (normalized) training targets, one column per target.
    pub alpha: Matrix,
    x_train: Matrix,
    y_train: Matrix,
    noise: Vector,
    chol_l: DMatrix<f64>,
    y_mean: Vector,
    y_std: Vector,
}

impl GaussianProcessRegressor {
    pub fn new(kernel: Kernel) -> Self {
        Self {
            kernel: Some(kernel),
            ..Self::default()
        }
    }
    pub fn fit(&self, x: &Matrix, y: &Vector) -> Result<GaussianProcessFit> {
        self.fit_targets(x, &y.clone().insert_axis(Axis(1)), None)
    }
    /// Fit one or more targets together; `noise` overrides `alpha` per sample.
    pub fn fit_targets(
        &self,
        x: &Matrix,
        y: &Matrix,
        noise: Option<&Vector>,
    ) -> Result<GaussianProcessFit> {
        check(x, x.ncols())?;
        let n = x.nrows();
        if y.nrows() != n || y.ncols() == 0 || y.iter().any(|v| !v.is_finite()) {
            return Err("expected one finite target row per sample");
        }
        let noise = match noise {
            Some(v) if v.len() == n && v.iter().all(|a| a.is_finite() && *a >= 0.) => v.clone(),
            Some(_) => return Err("expected one finite nonnegative alpha per sample"),
            None if self.alpha.is_finite() && self.alpha >= 0. => Vector::from_elem(n, self.alpha),
            None => return Err("alpha must be finite and nonnegative"),
        };
        let kernel = self.kernel.clone().unwrap_or_default();
        kernel.validate(x.ncols())?;
        let (y_mean, y_std) = if self.normalize_y {
            let mean = y.mean_axis(Axis(0)).unwrap();
            let std = y
                .std_axis(Axis(0), 0.)
                .mapv(|s| if s < 10. * f64::EPSILON { 1. } else { s });
            (mean, std)
        } else {
            (Vector::zeros(y.ncols()), Vector::ones(y.ncols()))
        };
        let y_train = (y - &y_mean) / &y_std;
        let theta0 = kernel.theta();
        let posterior = if self.optimize && !theta0.is_empty() {
            let bounds = kernel.bounds();
            let mut rng = Mt19937::new(self.seed);
            let restarts = (0..self.n_restarts).map(|_| {
                bounds
                    .iter()
                    .map(|&(l, h)| l + (h - l) * rng.uniform())
                    .collect()
            });
            // A start whose kernel is not positive definite is skipped; the
            // fit keeps the best valid optimum and fails only if none is valid.
            let mut best: Option<Posterior> = None;
            for start in std::iter::once(theta0).chain(restarts) {
                let Ok(fit) = self.optimize_from(&kernel, &bounds, start, x, &y_train, &noise)
                else {
                    continue;
                };
                if best.as_ref().is_none_or(|b| fit.likelihood > b.likelihood) {
                    best = Some(fit);
                }
            }
            best.ok_or(
                "no start gave a positive definite training kernel; increase alpha or change the kernel",
            )?
        } else {
            Posterior::evaluate(kernel, x, &y_train, &noise, None)
                .ok_or("the training kernel is not positive definite; increase alpha")?
        };
        Ok(GaussianProcessFit {
            kernel: posterior.kernel,
            log_marginal_likelihood: posterior.likelihood,
            alpha: Matrix::from_shape_fn(y.dim(), |(i, j)| posterior.alpha[(i, j)]),
            x_train: x.clone(),
            y_train,
            noise,
            chol_l: posterior.chol.unpack(),
            y_mean,
            y_std,
        })
    }

    // Maximize the likelihood over the log hyperparameters with L-BFGS kept
    // inside the log bounds (projected steps), so a start on a bound can move
    // inward and an optimum on a bound is reached exactly, as with L-BFGS-B.
    fn optimize_from(
        &self,
        kernel: &Kernel,
        bounds: &[(f64, f64)],
        start: Vec<f64>,
        x: &Matrix,
        y: &Matrix,
        noise: &Vector,
    ) -> Result<Posterior> {
        let lower: Vec<f64> = bounds.iter().map(|b| b.0).collect();
        let upper: Vec<f64> = bounds.iter().map(|b| b.1).collect();
        let (_, posterior) = crate::lbfgs::minimize_bounded(
            start,
            &lower,
            &upper,
            self.max_iter,
            self.tol,
            |theta, g| {
                let fit = Posterior::evaluate(kernel.with_theta(theta)?, x, y, noise, Some(g))
                    .ok_or("the training kernel is not positive definite")?;
                for gi in g {
                    *gi = -*gi;
                }
                Ok((-fit.likelihood, fit))
            },
        )?;
        Ok(posterior)
    }
}

impl GaussianProcessFit {
    /// Log marginal likelihood and its gradient at other log hyperparameters
    /// of the fitted kernel, on the stored (normalized) training targets.
    pub fn log_marginal_likelihood_at(&self, theta: &[f64]) -> Result<(f64, Vec<f64>)> {
        let kernel = self.kernel.with_theta(theta)?;
        let mut g = vec![0.; theta.len()];
        let value = Posterior::evaluate(
            kernel,
            &self.x_train,
            &self.y_train,
            &self.noise,
            Some(&mut g),
        )
        .map_or(f64::NEG_INFINITY, |p| p.likelihood);
        Ok((value, g))
    }

    // Each row of the cross covariance is already one contiguous column
    // of the transposed right-hand side. Overwrite it with L⁻¹ k.
    fn solve_lower(&self, mut cross: Matrix) -> Result<Matrix> {
        let (queries, n) = cross.dim();
        let mut rhs = DMatrixViewMut::from_slice(
            cross.as_slice_mut().expect("packed kernel rows"),
            n,
            queries,
        );
        if !self.chol_l.solve_lower_triangular_mut(&mut rhs) {
            return Err("singular training factor");
        }
        Ok(cross)
    }

    fn cross(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.x_train.ncols())?;
        Ok(self.kernel.cross(x, &self.x_train))
    }

    /// Predictive means, one column per target.
    pub fn predict_targets(&self, x: &Matrix) -> Result<Matrix> {
        Ok(self.cross(x)?.dot(&self.alpha) * &self.y_std + &self.y_mean)
    }
    pub fn predict(&self, x: &Matrix) -> Result<Vector> {
        if self.alpha.ncols() != 1 {
            return Err("use predict_targets for multi-output regression");
        }
        Ok(self.predict_targets(x)?.remove_axis(Axis(1)))
    }
    /// Predictive means and standard deviations, one column per target.
    pub fn predict_std_targets(&self, x: &Matrix) -> Result<(Matrix, Matrix)> {
        let k_trans = self.cross(x)?;
        let mean = k_trans.dot(&self.alpha) * &self.y_std + &self.y_mean;
        let v = self.solve_lower(k_trans)?;
        let prior = self.kernel.diag(x);
        let var = Vector::from_shape_fn(x.nrows(), |i| {
            (prior[i] - v.row(i).iter().map(|e| e * e).sum::<f64>()).max(0.)
        });
        let std =
            Matrix::from_shape_fn(mean.dim(), |(i, j)| (var[i] * self.y_std[j].powi(2)).sqrt());
        Ok((mean, std))
    }
    pub fn predict_std(&self, x: &Matrix) -> Result<(Vector, Vector)> {
        if self.alpha.ncols() != 1 {
            return Err("use predict_std_targets for multi-output regression");
        }
        let (mean, std) = self.predict_std_targets(x)?;
        Ok((mean.remove_axis(Axis(1)), std.remove_axis(Axis(1))))
    }
    /// Predictive mean and joint covariance of a single target.
    pub fn predict_cov(&self, x: &Matrix) -> Result<(Vector, Matrix)> {
        if self.alpha.ncols() != 1 {
            return Err("predict_cov supports a single target");
        }
        let k_trans = self.cross(x)?;
        let mean = (k_trans.dot(&self.alpha) * &self.y_std + &self.y_mean).remove_axis(Axis(1));
        let v = self.solve_lower(k_trans)?;
        let (prior, _) = self.kernel.gram(x, false);
        Ok((mean, (prior - v.dot(&v.t())) * self.y_std[0].powi(2)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gradient_requests_preserve_the_symmetric_training_matrix() {
        let x = crate::array![[1., -1., 0., -0.], [5., 1., 1., 2.]].reversed_axes();
        let ard = Kernel::rbf_ard(&[0.1, 7.]);
        for kernel in [
            Kernel::rbf(0.5),
            Kernel::white(0.4),
            Kernel::constant(1.25).fixed() * ard.clone() + Kernel::white(0.1),
            (ard + Kernel::rbf(1.)) * Kernel::constant(3.),
        ] {
            let (plain, _) = kernel.gram(&x, false);
            let (training, derivatives) = kernel.gram(&x, true);
            assert_eq!(derivatives.len(), kernel.theta().len());
            assert!(plain.is_standard_layout() && training.is_standard_layout());
            let bits = plain.mapv(f64::to_bits);
            assert_eq!(bits, bits.t());
            assert_eq!(bits, training.mapv(f64::to_bits));
        }
    }

    // np.random.RandomState(0).uniform(low, high) for the log bounds of
    // constant * rbf_ard([1, 1]) + white, as scikit-learn draws its restarts.
    #[test]
    fn restarts_follow_numpy_random_state() {
        let kernel = Kernel::constant(1.) * Kernel::rbf_ard(&[1., 1.]) + Kernel::white(0.01);
        let bounds = kernel.bounds();
        let mut rng = Mt19937::new(0);
        let expected = [
            [
                1.1239724647986424,
                4.954918271799672,
                2.366214178483082,
                1.0334734809477855,
            ],
            [
                -1.7579132096387724,
                3.3593360990287024,
                -1.4371075695871092,
                9.020906714383615,
            ],
            [
                10.676229605061385,
                -2.6838582121379133,
                6.717217239422636,
                0.6653301148629698,
            ],
        ];
        for row in expected {
            for (&(l, h), e) in bounds.iter().zip(row) {
                assert!((l + (h - l) * rng.uniform() - e).abs() < 1e-13);
            }
        }
    }
}
