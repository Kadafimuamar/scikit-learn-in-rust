use super::{
    ClassWeight, Kernel, SolverStatus, classification, penalties, regression,
    smo::{Solution, Variable, fill, solve},
    stopping,
};
use crate::{
    Array1, Labels, Matrix, Result, Vector, argmax, check,
    csr::Features,
    metrics::pairwise::{Basis, squared_distance, sum},
};

#[derive(Clone, Copy, Debug)]
pub struct KernelOptions {
    /// None selects RBF with gamma = 1 / (n_features * variance(X)).
    /// Also accepts linear, RBF, Laplacian and nonnegative polynomial
    /// kernels, or a caller-supplied positive semidefinite Gram matrix.
    /// OneClassSVM also accepts a potentially indefinite sigmoid kernel.
    pub kernel: Option<Kernel>,
    /// Maximum cached kernel values in bytes, excluding linear workspace.
    /// A budget smaller than a row streams entries without caching.
    pub cache_bytes: usize,
    /// Absolute KKT tolerance and pair-update limit per binary problem.
    pub tol: f64,
    pub max_iter: usize,
}

impl Default for KernelOptions {
    fn default() -> Self {
        Self {
            kernel: None,
            cache_bytes: 8 << 20,
            tol: 1e-3,
            max_iter: 100_000,
        }
    }
}

fn entry(x: Features<'_>, i: usize, j: usize) -> f64 {
    match x {
        Features::Dense(x) => x[[i, j]],
        Features::Sparse(x) => x.value(i, j),
    }
}

pub(super) fn value(kernel: Kernel, x: Features<'_>, i: usize, y: Features<'_>, j: usize) -> f64 {
    let dot = || sum(x, i, y, j, |u, v| u * v);
    match kernel {
        Kernel::Linear => dot(),
        Kernel::Polynomial {
            gamma,
            degree,
            coef0,
        } => (gamma * dot() + coef0).powi(degree as i32),
        Kernel::Sigmoid { gamma, coef0 } => {
            // Preserve feature order: even small rounding differences in
            // the diagonal can change a nonconvex solver's working set.
            let product = if let (Features::Dense(a), Features::Dense(b)) = (x, y)
                && let (Some(u), Some(v)) = (a.as_slice(), b.as_slice())
            {
                let p = a.ncols();
                u[i * p..][..p]
                    .iter()
                    .zip(&v[j * p..][..p])
                    .map(|(a, b)| a * b)
                    .sum()
            } else {
                dot()
            };
            (gamma * product + coef0).tanh()
        }
        Kernel::Rbf(g) => (-g * squared_distance(x, i, y, j)).exp(),
        Kernel::Laplacian(g) => (-g * sum(x, i, y, j, |u, v| (u - v).abs())).exp(),
        Kernel::Precomputed => entry(x, i, j),
        _ => unreachable!(),
    }
}

impl KernelOptions {
    /// Dense `gamma="scale"` using NumPy's two-pass variance reduction.
    /// A one-ulp change can affect the active set of an indefinite kernel.
    pub fn scaled_gamma(x: &Matrix) -> Result<f64> {
        use crate::reduction::column_sums;
        check(x, x.ncols())?;
        let x = x.as_standard_layout();
        let values = x.as_slice().unwrap();
        let n = values.len() as f64;
        // The flat NumPy iterator reduces one buffer at a time.
        fn sum(values: &[f64], f: impl Fn(f64) -> [f64; 1]) -> f64 {
            values
                .chunks(8192)
                .map(|part| column_sums(part.into(), &f)[0])
                .sum()
        }
        let mean = sum(values, |v| [v]) / n;
        let variance = sum(values, |v| [(v - mean).powi(2)]) / n;
        let gamma = if variance == 0. {
            1.
        } else {
            1. / (x.ncols() as f64 * variance)
        };
        if gamma.is_finite() && gamma > 0. {
            Ok(gamma)
        } else {
            Err("invalid scaled gamma; rescale features")
        }
    }

    fn resolve(self, x: Features<'_>) -> Result<Kernel> {
        stopping(self.max_iter, self.tol)?;
        let (n, p) = x.shape();
        let Some(kernel) = self.kernel else {
            // Two passes avoid cancellation for nearly constant columns.
            // Count implicit sparse zeros without visiting them.
            let mut total = 0.;
            let mut stored = 0usize;
            for i in 0..n {
                x.visit(i, |_, v| {
                    total += v;
                    stored += 1;
                });
            }
            let size = n as f64 * p as f64;
            let mean = total / size;
            let mut ss = (size - stored as f64) * mean.powi(2);
            for i in 0..n {
                x.visit(i, |_, v| ss += (v - mean).powi(2));
            }
            let gamma = if ss == 0. { 1. } else { n as f64 / ss };
            if !gamma.is_finite() || gamma <= 0. {
                return Err("invalid scaled gamma; rescale features");
            }
            return Ok(Kernel::Rbf(gamma));
        };
        let valid = match kernel {
            Kernel::Linear => true,
            Kernel::Rbf(g) | Kernel::Laplacian(g) => g.is_finite() && g > 0.,
            Kernel::Polynomial {
                gamma,
                coef0,
                degree,
            } => {
                gamma.is_finite()
                    && gamma >= 0.
                    && coef0.is_finite()
                    && coef0 >= 0.
                    && degree <= i32::MAX as u32
            }
            Kernel::Precomputed => {
                if n != p
                    || (0..n).any(|i| {
                        entry(x, i, i) < 0. || (0..i).any(|j| entry(x, i, j) != entry(x, j, i))
                    })
                {
                    return Err("expected a symmetric positive semidefinite training kernel");
                }
                true
            }
            _ => false,
        };
        if !valid {
            return Err("unsupported kernel or invalid kernel parameters");
        }
        Ok(kernel)
    }
}

/// A single binary decision function or regression expansion.
#[derive(Clone, Debug)]
pub struct SupportModel {
    /// Original training row indices in ascending order.
    pub support: Vec<usize>,
    /// Signed coefficients, aligned with `support`.
    pub dual_coef: Vector,
    pub intercept: f64,
    /// For nu-SVC only: multiply the returned dual and intercept by
    /// this margin to recover the fixed-mass solution before scaling.
    pub nu_scale: Option<f64>,
    pub status: SolverStatus,
    positions: Vec<usize>,
}

impl SupportModel {
    fn new(ids: &[usize], solution: Solution) -> Self {
        let mut support = Vec::new();
        let mut dual = Vec::new();
        for (&id, &c) in ids.iter().zip(&solution.coef) {
            if c != 0. {
                support.push(id);
                dual.push(c);
            }
        }
        Self {
            support,
            dual_coef: Vector::from_vec(dual),
            intercept: solution.intercept,
            nu_scale: None,
            status: solution.status,
            positions: Vec::new(),
        }
    }
}

// Store the union of one-vs-one support rows once. Precomputed kernels
// need only their training indices; an empty SVR expansion is valid too.
struct Vectors {
    kernel: Kernel,
    width: usize,
    basis: Option<Basis>,
    count: usize,
}

impl Vectors {
    fn collect(x: Features<'_>, kernel: Kernel, models: &mut [SupportModel]) -> Result<Self> {
        let mut ids: Vec<_> = models
            .iter()
            .flat_map(|m| m.support.iter().copied())
            .collect();
        ids.sort_unstable();
        ids.dedup();
        let precomputed = kernel == Kernel::Precomputed;
        for m in models {
            m.positions = m
                .support
                .iter()
                .map(|&i| {
                    if precomputed {
                        i
                    } else {
                        ids.binary_search(&i).unwrap()
                    }
                })
                .collect();
        }
        let basis = if ids.is_empty() || precomputed {
            None
        } else {
            Some(Basis::select(x, Some(&ids))?)
        };
        Ok(Self {
            kernel,
            width: x.shape().1,
            basis,
            count: ids.len(),
        })
    }

    fn scores(&self, x: Features<'_>, models: &[SupportModel], bias: bool) -> Result<Matrix> {
        x.validate(|_| true)?;
        if x.shape().1 != self.width {
            return Err("kernel feature count mismatch");
        }
        let mut scores = Matrix::zeros((x.shape().0, models.len()));
        let mut row = vec![0.; self.count];
        for (i, mut out) in scores.rows_mut().into_iter().enumerate() {
            if let Some(basis) = &self.basis {
                let y = basis.view().unwrap();
                for (j, v) in row.iter_mut().enumerate() {
                    *v = value(self.kernel, x, i, y, j);
                }
            }
            for (v, m) in out.iter_mut().zip(models) {
                for (&j, &c) in m.positions.iter().zip(&m.dual_coef) {
                    *v += c * if self.kernel == Kernel::Precomputed {
                        entry(x, i, j)
                    } else {
                        row[j]
                    };
                }
                if bias {
                    *v += m.intercept;
                }
            }
        }
        check(&scores, models.len())?;
        Ok(scores)
    }
}

/// C-support vector classification with an unregularized bias.
#[derive(Clone, Debug)]
pub struct SVC {
    pub c: f64,
    pub class_weight: ClassWeight,
    pub options: KernelOptions,
}

impl Default for SVC {
    fn default() -> Self {
        Self {
            c: 1.,
            class_weight: ClassWeight::Uniform,
            options: KernelOptions::default(),
        }
    }
}

pub struct SVCFit {
    pub classes: Vec<usize>,
    /// Lexicographically ordered class pairs. Positive favors the larger label.
    pub models: Vec<SupportModel>,
    vectors: Vectors,
}

impl SVC {
    pub fn new(c: f64) -> Self {
        Self {
            c,
            ..Default::default()
        }
    }

    pub fn with_kernel(mut self, kernel: Kernel) -> Self {
        self.options.kernel = Some(kernel);
        self
    }

    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Labels) -> Result<SVCFit> {
        self.train(x.into(), y, None, None)
    }

    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        w: &Vector,
    ) -> Result<SVCFit> {
        self.train(x.into(), y, Some(w), None)
    }

    pub(super) fn train(
        &self,
        x: Features<'_>,
        y: &Labels,
        w: Option<&Vector>,
        nu: Option<f64>,
    ) -> Result<SVCFit> {
        if let Some(nu) = nu {
            validate_nu(nu)?;
        }
        let (classes, costs) = classification(x, y, self.c, w, &self.class_weight)?;
        let kernel = self.options.resolve(x)?;
        let mut models = Vec::new();
        for (a, &first) in classes.iter().enumerate() {
            for &second in &classes[a + 1..] {
                let ids: Vec<_> = (0..y.len())
                    .filter(|&i| costs[i] > 0. && (y[i] == first || y[i] == second))
                    .collect();
                let vars = ids
                    .iter()
                    .enumerate()
                    .map(|(row, &i)| {
                        let sign = if y[i] == second { 1. } else { -1. };
                        let target = if nu.is_some() { 0. } else { sign };
                        Variable::new(row, target, sign, costs[i])
                    })
                    .collect();
                let mass = nu.map(|v| v * ids.iter().map(|&i| costs[i]).sum::<f64>() / 2.);
                let solution = solve(x, &ids, kernel, self.options, vars, mass)?;
                let margin = -solution.half_difference;
                let mut model = SupportModel::new(&ids, solution);
                if nu.is_some() {
                    if margin <= 0. || !margin.is_finite() {
                        return Err("nu-SVC has no positive margin to normalize");
                    }
                    model.nu_scale = Some(margin);
                    model.intercept /= margin;
                    model.dual_coef /= margin;
                    if !model.intercept.is_finite()
                        || model.dual_coef.iter().any(|c| !c.is_finite())
                    {
                        return Err("nu-SVC normalization overflow");
                    }
                }
                models.push(model);
            }
        }
        let vectors = Vectors::collect(x, kernel, &mut models)?;
        Ok(SVCFit {
            classes,
            models,
            vectors,
        })
    }
}

impl SVCFit {
    pub fn kernel(&self) -> Kernel {
        self.vectors.kernel
    }

    pub fn pairwise_decision_function<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        self.vectors.scores(x.into(), &self.models, true)
    }

    fn votes(&self, pairs: &Matrix, break_ties: bool) -> Result<Matrix> {
        let k = self.classes.len();
        let mut votes = Matrix::zeros((pairs.nrows(), k));
        let mut confidence = Vector::zeros(k);
        for (row, mut out) in pairs.rows().into_iter().zip(votes.rows_mut()) {
            confidence.fill(0.);
            let mut j = 0;
            for a in 0..k {
                for b in a + 1..k {
                    let v = row[j];
                    out[if v > 0. { b } else { a }] += 1.;
                    confidence[a] -= v;
                    confidence[b] += v;
                    j += 1;
                }
            }
            if break_ties {
                for (v, &c) in out.iter_mut().zip(&confidence) {
                    *v += c / (1. + c.abs()) / 3.;
                }
            }
        }
        check(&votes, k)?;
        Ok(votes)
    }

    /// Binary margin (one column), or class votes with a bounded confidence
    /// correction that cannot overturn a one-vote lead.
    pub fn decision_function<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let pairs = self.pairwise_decision_function(x)?;
        if self.classes.len() == 2 {
            Ok(pairs)
        } else {
            self.votes(&pairs, true)
        }
    }

    /// Majority vote. Exact ties favor the first class in sorted order.
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Labels> {
        let pairs = self.pairwise_decision_function(x)?;
        let votes = self.votes(&pairs, false)?;
        Ok(Labels::from_iter(
            votes
                .rows()
                .into_iter()
                .map(|row| self.classes[argmax(row)]),
        ))
    }
}

/// Epsilon-insensitive kernel regression with an unregularized bias.
#[derive(Clone, Copy, Debug)]
pub struct SVR {
    pub c: f64,
    pub epsilon: f64,
    pub options: KernelOptions,
}

impl Default for SVR {
    fn default() -> Self {
        Self {
            c: 1.,
            epsilon: 0.1,
            options: KernelOptions::default(),
        }
    }
}

pub struct SVRFit {
    pub model: SupportModel,
    pub epsilon: f64,
    vectors: Vectors,
}

impl SVR {
    pub fn new(c: f64) -> Self {
        Self {
            c,
            ..Default::default()
        }
    }

    pub fn with_kernel(mut self, kernel: Kernel) -> Self {
        self.options.kernel = Some(kernel);
        self
    }

    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<SVRFit> {
        self.train(x.into(), y, None, None)
    }

    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        w: &Vector,
    ) -> Result<SVRFit> {
        self.train(x.into(), y, Some(w), None)
    }

    pub(super) fn train(
        &self,
        x: Features<'_>,
        y: &Vector,
        w: Option<&Vector>,
        nu: Option<f64>,
    ) -> Result<SVRFit> {
        if let Some(nu) = nu {
            validate_nu(nu)?;
        }
        let costs = regression(x, y, self.c, w, self.epsilon)?;
        let kernel = self.options.resolve(x)?;
        let ids: Vec<_> = (0..y.len()).filter(|&i| costs[i] > 0.).collect();
        let mut vars = Vec::with_capacity(2 * ids.len());
        for (row, &i) in ids.iter().enumerate() {
            for sign in [1., -1.] {
                vars.push(Variable::new(
                    row,
                    y[i] - sign * self.epsilon,
                    sign,
                    costs[i],
                ));
            }
        }
        let mass = nu.map(|v| v * costs.iter().sum::<f64>() / 2.);
        let solution = solve(x, &ids, kernel, self.options, vars, mass)?;
        let epsilon = if nu.is_some() {
            solution.half_difference.max(0.)
        } else {
            self.epsilon
        };
        let mut model = SupportModel::new(&ids, solution);
        let vectors = Vectors::collect(x, kernel, std::slice::from_mut(&mut model))?;
        Ok(SVRFit {
            model,
            epsilon,
            vectors,
        })
    }
}

impl SVRFit {
    pub fn kernel(&self) -> Kernel {
        self.vectors.kernel
    }

    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Vector> {
        let scores = self
            .vectors
            .scores(x.into(), std::slice::from_ref(&self.model), true)?;
        Ok(scores.column(0).to_owned())
    }
}

fn validate_nu(nu: f64) -> Result<()> {
    if !(nu > 0. && nu <= 1.) {
        return Err("expected nu in (0, 1]");
    }
    Ok(())
}

/// Estimate the support of a distribution. The dual uses the LIBSVM
/// scale: 0 <= alpha_i <= weight_i, sum(alpha) = nu * sum(weights).
/// With a sigmoid kernel the dual need not be convex. Convergence then
/// describes a first-order condition, not a global minimum. A zero
/// iteration limit returns the initial feasible point for this kernel.
#[derive(Clone, Copy, Debug)]
pub struct OneClassSVM {
    pub nu: f64,
    pub options: KernelOptions,
}

impl Default for OneClassSVM {
    fn default() -> Self {
        Self {
            nu: 0.5,
            options: KernelOptions::default(),
        }
    }
}

pub struct OneClassSVMFit {
    pub model: SupportModel,
    vectors: Vectors,
}

impl OneClassSVM {
    pub fn new(nu: f64) -> Self {
        Self {
            nu,
            ..Default::default()
        }
    }

    pub fn with_kernel(mut self, kernel: Kernel) -> Self {
        self.options.kernel = Some(kernel);
        self
    }

    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<OneClassSVMFit> {
        self.train(x.into(), None)
    }

    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        w: &Vector,
    ) -> Result<OneClassSVMFit> {
        self.train(x.into(), Some(w))
    }

    fn train(&self, x: Features<'_>, w: Option<&Vector>) -> Result<OneClassSVMFit> {
        validate_nu(self.nu)?;
        let weights = penalties(x, 1., w)?;
        let kernel = match self.options.kernel {
            Some(kernel @ Kernel::Sigmoid { .. }) => {
                kernel.validate(x)?;
                if !self.options.tol.is_finite() || self.options.tol <= 0. {
                    return Err("expected finite positive tolerance");
                }
                kernel
            }
            _ => self.options.resolve(x)?,
        };
        let ids: Vec<_> = (0..weights.len()).filter(|&i| weights[i] > 0.).collect();
        let mut vars: Vec<_> = ids
            .iter()
            .enumerate()
            .map(|(row, &i)| Variable::new(row, 0., 1., weights[i]))
            .collect();
        fill(&mut vars, self.nu * weights.iter().sum::<f64>())?;
        let solution = solve(x, &ids, kernel, self.options, vars, None)?;
        let mut model = SupportModel::new(&ids, solution);
        let vectors = Vectors::collect(x, kernel, std::slice::from_mut(&mut model))?;
        Ok(OneClassSVMFit { model, vectors })
    }
}

impl OneClassSVMFit {
    pub fn kernel(&self) -> Kernel {
        self.vectors.kernel
    }

    pub fn offset(&self) -> f64 {
        -self.model.intercept
    }

    pub fn score_samples<'a>(&self, x: impl Into<Features<'a>>) -> Result<Vector> {
        let scores = self
            .vectors
            .scores(x.into(), std::slice::from_ref(&self.model), false)?;
        Ok(scores.column(0).to_owned())
    }

    pub fn decision_function<'a>(&self, x: impl Into<Features<'a>>) -> Result<Vector> {
        let scores = self
            .vectors
            .scores(x.into(), std::slice::from_ref(&self.model), true)?;
        Ok(scores.column(0).to_owned())
    }

    /// Strictly inside the boundary is +1; outside or on it is -1.
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Array1<i32>> {
        Ok(self
            .decision_function(x)?
            .mapv(|v| if v > 0. { 1 } else { -1 }))
    }
}
