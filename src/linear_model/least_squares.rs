//! Weighted least squares for full data or a selection of rows. Use one
//! thin SVD for all dense targets; for CSR, apply the centered design and
//! its transpose without storing the centered matrix.
use super::{LinearModel, SolverStop};
use crate::{
    Axis, Matrix, Result, Vector,
    csr::Features,
    sample_weight::{self, Rules},
};
use nalgebra::DMatrix;
use ndarray::ArrayView2;

#[derive(Clone, Debug)]
pub struct MultiLinearModel {
    /// One row per response, one column per feature.
    pub coef: Matrix,
    pub intercept: Vector,
}

impl MultiLinearModel {
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        predict(x.into(), &self.coef, &self.intercept)
    }

    pub(super) fn single(self) -> LinearModel {
        debug_assert_eq!(self.coef.nrows(), 1);
        LinearModel {
            coef: self.coef.index_axis_move(Axis(0), 0),
            intercept: self.intercept[0],
        }
    }
}

pub(super) fn predict(x: Features<'_>, coef: &Matrix, intercept: &Vector) -> Result<Matrix> {
    if x.shape().1 != coef.ncols() || intercept.len() != coef.nrows() {
        return Err("feature or response count mismatch");
    }
    x.validate(|_| true)?;
    let mut z = match x {
        Features::Dense(a) => a.dot(&coef.t()),
        Features::Sparse(a) => a.dot_transposed(coef),
    };
    z += intercept;
    crate::check(&z, coef.nrows())?;
    Ok(z)
}

/// Minimum-norm least squares, with an unpenalized intercept by default.
/// Dense input uses an SVD, CSR input uses matrix-free LSQR.
pub struct LinearRegression;

/// LSQR recurrence estimates for one response. The system includes damping
/// rows and uses weights divided by their maximum before centering/scaling.
#[derive(Clone, Copy, Debug)]
pub struct LsqrDiagnostics {
    pub n_iter: usize,
    pub stop_reason: SolverStop,
    /// Estimated Euclidean norm of `r = b - A x`.
    pub residual_norm: f64,
    /// Estimated Euclidean norm of `Aᵀ r`.
    pub normal_residual_norm: f64,
}

pub(super) fn tolerance(x: Features<'_>) -> f64 {
    match x {
        Features::Dense(x) => f64::EPSILON * x.nrows().max(x.ncols()) as f64,
        Features::Sparse(_) => 1e-10,
    }
}

impl LinearRegression {
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<LinearModel> {
        let x = x.into();
        self.solve(x, y.view().insert_axis(Axis(1)), None, true, tolerance(x))
            .map(MultiLinearModel::single)
    }

    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        w: &Vector,
    ) -> Result<LinearModel> {
        let x = x.into();
        self.solve(
            x,
            y.view().insert_axis(Axis(1)),
            Some(w),
            true,
            tolerance(x),
        )
        .map(MultiLinearModel::single)
    }

    pub fn fit_multiple<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Matrix,
    ) -> Result<MultiLinearModel> {
        let x = x.into();
        self.solve(x, y.view(), None, true, tolerance(x))
    }

    /// Weighted single- or multi-response solve. `tol` is the relative
    /// singular-value cutoff for dense data or the relative stopping
    /// tolerance for the sparse iterative solver.
    pub fn solve<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: ArrayView2<'_, f64>,
        weights: Option<&Vector>,
        fit_intercept: bool,
        tol: f64,
    ) -> Result<MultiLinearModel> {
        let data = RegressionData::new(x.into(), y, weights)?;
        let rows: Vec<_> = (0..y.nrows()).collect();
        data.solve(&rows, fit_intercept, tol)
    }
}

/// Validate once before drawing subsets. Row indices always refer to the
/// original input, including the sample weights.
pub(super) struct RegressionData<'a> {
    pub x: Features<'a>,
    pub y: ArrayView2<'a, f64>,
    pub weights: Option<&'a Vector>,
}

/// Normalize weights before centering. Penalties in the summed objective
/// must be divided by `scale` as well.
pub(super) struct Centering {
    pub root: Vector,
    pub mx: Vector,
    pub my: Vector,
    pub scale: f64,
}

impl<'a> RegressionData<'a> {
    pub fn new(
        x: Features<'a>,
        y: ArrayView2<'a, f64>,
        weights: Option<&'a Vector>,
    ) -> Result<Self> {
        x.validate(|_| true)?;
        if y.is_empty() || x.shape().0 != y.nrows() || y.iter().any(|v| !v.is_finite()) {
            return Err("expected one finite target row per sample");
        }
        sample_weight::check(weights, y.nrows(), Rules::POSITIVE)?;
        Ok(Self { x, y, weights })
    }

    pub fn center(&self, rows: &[usize], intercept: bool) -> Result<Centering> {
        let (p, k) = (self.x.shape().1, self.y.ncols());
        let mut root = Vector::from_iter(rows.iter().map(|&i| self.weights.map_or(1., |w| w[i])));
        let largest = root.iter().copied().fold(0., f64::max);
        if largest == 0. {
            return Err("selected rows have zero mass");
        }
        root /= largest;
        let mut mx = Vector::zeros(p);
        let mut my = Vector::zeros(k);
        if intercept {
            let mass = root.sum();
            let first = rows[root.iter().position(|v| *v > 0.).unwrap()];
            for (&i, &w) in rows.iter().zip(&root) {
                if w == 0. {
                    continue;
                }
                match self.x {
                    Features::Dense(x) => {
                        for ((m, &v), &base) in mx.iter_mut().zip(x.row(i)).zip(x.row(first)) {
                            *m += w * (v - base);
                        }
                    }
                    Features::Sparse(x) => {
                        for (j, v) in x.row(i) {
                            mx[j] += w * v;
                        }
                    }
                }
                for j in 0..k {
                    my[j] += w * (self.y[[i, j]] - self.y[[first, j]]);
                }
            }
            mx /= mass;
            my /= mass;
            if let Features::Dense(x) = self.x {
                mx += &x.row(first);
            }
            my += &self.y.row(first);
        }
        root.mapv_inplace(f64::sqrt);
        if mx.iter().chain(&my).any(|v| !v.is_finite()) {
            return Err("weighted centering overflow");
        }
        Ok(Centering {
            root,
            mx,
            my,
            scale: largest,
        })
    }

    pub fn solve(&self, rows: &[usize], intercept: bool, tol: f64) -> Result<MultiLinearModel> {
        self.ridge(rows, intercept, tol, 0.)
    }

    pub fn ridge(
        &self,
        rows: &[usize],
        intercept: bool,
        tol: f64,
        alpha: f64,
    ) -> Result<MultiLinearModel> {
        self.ridge_with_reports(rows, intercept, tol, alpha, None)
            .map(|(model, _)| model)
    }

    pub fn ridge_with_reports(
        &self,
        rows: &[usize],
        intercept: bool,
        tol: f64,
        alpha: f64,
        max_iter: Option<usize>,
    ) -> Result<(MultiLinearModel, Vec<LsqrDiagnostics>)> {
        if !tol.is_finite() || tol <= 0. || !alpha.is_finite() || alpha < 0. {
            return Err("expected positive finite tolerance and nonnegative finite alpha");
        }
        let (n, p, k) = (rows.len(), self.x.shape().1, self.y.ncols());
        let Centering {
            root,
            mx,
            my,
            scale,
        } = self.center(rows, intercept)?;
        let damp = alpha.sqrt() / scale.sqrt();
        if !damp.is_finite() {
            return Err("ridge penalty overflow; rescale weights");
        }
        let centered = |i: usize, j: usize| {
            if root[i] == 0. {
                0.
            } else {
                root[i] * (self.y[[rows[i], j]] - my[j])
            }
        };
        let mut reports = Vec::new();
        let coef = match self.x {
            Features::Dense(x) => {
                let a = DMatrix::from_fn(n, p, |i, j| {
                    if root[i] == 0. {
                        0.
                    } else {
                        root[i] * (x[[rows[i], j]] - mx[j])
                    }
                });
                let b = DMatrix::from_fn(n, k, centered);
                if a.iter().chain(b.iter()).any(|v| !v.is_finite()) {
                    return Err("weighted centering overflow");
                }
                let svd = a.svd(true, true);
                let solution = if damp == 0. {
                    svd.solve(&b, tol * svd.singular_values.max())?
                } else {
                    let mut projected = svd.u.unwrap().tr_mul(&b);
                    for (i, &s) in svd.singular_values.iter().enumerate() {
                        let norm = s.hypot(damp);
                        projected.row_mut(i).scale_mut((s / norm) / norm);
                    }
                    svd.v_t.unwrap().tr_mul(&projected)
                };
                Matrix::from_shape_fn((k, p), |(i, j)| solution[(j, i)])
            }
            Features::Sparse(x) => {
                let apply = |v: &Vector, u: &mut Vector, scale: f64| {
                    let offset = mx.dot(v);
                    for (i, &row) in rows.iter().enumerate() {
                        if root[i] == 0. {
                            u[i] = 0.;
                            continue;
                        }
                        let dot = x.row(row).map(|(j, a)| a * v[j]).sum::<f64>();
                        u[i] = scale * u[i] + root[i] * (dot - offset);
                    }
                    // Append sqrt(alpha) I implicitly. This also keeps the
                    // LSQR stopping test valid for the penalized system.
                    if damp != 0. {
                        for j in 0..p {
                            u[n + j] = scale * u[n + j] + damp * v[j];
                        }
                    }
                };
                let transpose = |u: &Vector, v: &mut Vector, scale: f64| {
                    *v *= scale;
                    let mut sum = 0.;
                    for (i, &row) in rows.iter().enumerate() {
                        let c = root[i] * u[i];
                        sum += c;
                        for (j, a) in x.row(row) {
                            v[j] += c * a;
                        }
                    }
                    v.scaled_add(-sum, &mx);
                    if damp != 0. {
                        for j in 0..p {
                            v[j] += damp * u[n + j];
                        }
                    }
                };
                let mut coef = Matrix::zeros((k, p));
                let len = if damp == 0. { n } else { n + p };
                let limit = max_iter.unwrap_or(4 * p.min(len) + 8);
                for (j, mut row) in coef.rows_mut().into_iter().enumerate() {
                    let target =
                        Vector::from_shape_fn(len, |i| if i < n { centered(i, j) } else { 0. });
                    let (solution, report) = lsqr(p, target, tol, limit, apply, transpose)?;
                    row.assign(&solution);
                    if max_iter.is_some() {
                        reports.push(report);
                    }
                }
                coef
            }
        };
        let intercept = my - coef.dot(&mx);
        if coef.iter().chain(&intercept).any(|v| !v.is_finite()) {
            return Err("nonfinite least-squares fit");
        }
        Ok((MultiLinearModel { coef, intercept }, reports))
    }
}

fn lsqr_norm(v: &Vector) -> Result<f64> {
    let square = v.dot(v);
    // A finite nonzero norm may have an underflowing or overflowing square.
    let norm = if square.is_normal() {
        square.sqrt()
    } else {
        v.iter().copied().fold(0., f64::hypot)
    };
    if !norm.is_finite() {
        return Err("LSQR norm overflow; rescale data");
    }
    Ok(norm)
}

fn normalize(v: &mut Vector) -> Result<f64> {
    let norm = lsqr_norm(v)?;
    if norm > 0. {
        *v /= norm;
    }
    Ok(norm)
}

// Golub-Kahan bidiagonalization followed by a rotation that eliminates
// the new subdiagonal. Work vectors have lengths n or p, never n*p.
fn lsqr(
    p: usize,
    mut u: Vector,
    tol: f64,
    max_iter: usize,
    apply: impl Fn(&Vector, &mut Vector, f64),
    transpose: impl Fn(&Vector, &mut Vector, f64),
) -> Result<(Vector, LsqrDiagnostics)> {
    let mut x = Vector::zeros(p);
    let b = normalize(&mut u)?;
    let mut report = LsqrDiagnostics {
        n_iter: 0,
        stop_reason: SolverStop::Converged,
        residual_norm: b,
        normal_residual_norm: 0.,
    };
    if b == 0. {
        return Ok((x, report));
    }
    let mut v = Vector::zeros(p);
    transpose(&u, &mut v, 0.);
    let mut alpha = normalize(&mut v)?;
    if alpha == 0. {
        return Ok((x, report));
    }
    report.stop_reason = SolverStop::IterationLimit;
    report.normal_residual_norm = alpha * b;
    let mut d = v.clone();
    let (mut diagonal, mut residual) = (alpha, b);
    let mut norm = 0.0_f64;
    for iteration in 1..=max_iter {
        apply(&v, &mut u, -alpha);
        let beta = normalize(&mut u)?;
        norm = norm.hypot(alpha).hypot(beta);
        transpose(&u, &mut v, -beta);
        alpha = normalize(&mut v)?;
        let rho = diagonal.hypot(beta);
        if rho == 0. {
            report.stop_reason = SolverStop::Stalled;
            break;
        }
        let (c, s) = (diagonal / rho, beta / rho);
        let phi = c * residual;
        diagonal = -c * alpha;
        residual *= s;
        x.scaled_add(phi / rho, &d);
        d *= -s * alpha / rho;
        d += &v;
        report.n_iter = iteration;
        report.residual_norm = residual;
        report.normal_residual_norm = alpha * (s * phi).abs();
        // Compatible systems stop on residual norm. For inconsistent
        // systems stop when the residual is orthogonal to the design.
        if residual <= tol * (b + norm * lsqr_norm(&x)?)
            || report.normal_residual_norm <= tol * norm * residual
        {
            report.stop_reason = SolverStop::Converged;
            break;
        }
    }
    Ok((x, report))
}
