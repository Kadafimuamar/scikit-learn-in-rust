//! Cyclic block coordinate descent. The one-target case reduces to soft
//! thresholding. The same workspace can follow a descending penalty path.
use super::{ElasticNet, MultiTaskFit};
use crate::{
    Matrix, Result, Vector,
    csr::{CsrMatrix, Features},
    sample_weight::{self, Rules},
};
use ndarray::{ArrayView1, ArrayView2};

enum Columns {
    Dense(Matrix),
    Sparse(CsrMatrix),
}

pub(super) struct Solver {
    columns: Columns,
    mean: Vector,
    norms: Vector,
    target_mean: Vector,
    // Each row is contiguous in the innermost loop of the update.
    pub(super) residual: Matrix, // targets × observations
    pub(super) coef: Matrix,     // features × targets
    // CSR leaves the constant part of each column implicit. Its direction
    // after row scaling is sqrt(weight), rather than the all-ones vector.
    center: Option<Vector>,
    energy: f64,
}

fn squared(a: &Matrix) -> f64 {
    a.rows().into_iter().map(|r| r.dot(&r)).sum()
}

fn norm(a: ArrayView1<'_, f64>) -> f64 {
    if a.len() == 1 {
        a[0].abs()
    } else {
        a.dot(&a).sqrt()
    }
}

pub(super) fn weights(w: Option<&Vector>, n: usize) -> Result<Vector> {
    sample_weight::check(w, n, Rules::POSITIVE)?;
    let Some(w) = w else {
        return Ok(Vector::ones(n));
    };
    let largest = w.iter().copied().fold(0., f64::max);
    let mut scaled = w / largest;
    scaled *= n as f64 / scaled.sum();
    Ok(scaled)
}

impl Solver {
    pub(super) fn new(
        x: Features<'_>,
        y: ArrayView2<'_, f64>,
        w: Option<&Vector>,
        intercept: bool,
    ) -> Result<Self> {
        x.validate(|_| true)?;
        let (n, p) = x.shape();
        if y.nrows() != n || y.is_empty() || y.iter().any(|v| !v.is_finite()) {
            return Err("expected one row of finite targets per observation");
        }
        let w = weights(w, n)?;
        let root = w.mapv(f64::sqrt);
        let mut mean = Vector::zeros(p);
        let mut norms = Vector::zeros(p);
        let sparse_center = intercept && matches!(x, Features::Sparse(_));
        let columns = match x {
            Features::Dense(a) => {
                if intercept {
                    mean = w.dot(a) / n as f64;
                }
                let xt = Matrix::from_shape_fn((p, n), |(j, i)| root[i] * (a[[i, j]] - mean[j]));
                for (j, col) in xt.rows().into_iter().enumerate() {
                    norms[j] = col.dot(&col);
                }
                Columns::Dense(xt)
            }
            Features::Sparse(a) => {
                let mut xt = a.transpose();
                for j in 0..p {
                    let (ids, values) = xt.row_mut(j);
                    if intercept {
                        mean[j] = ids
                            .iter()
                            .zip(&*values)
                            .map(|(&i, &v)| w[i] * v)
                            .sum::<f64>()
                            / n as f64;
                    }
                    let mut mass = 0.;
                    for (&i, v) in ids.iter().zip(values) {
                        mass += w[i];
                        norms[j] += (root[i] * (*v - mean[j])).powi(2);
                        *v *= root[i];
                    }
                    if ids.len() != n {
                        norms[j] += (n as f64 - mass).max(0.) * mean[j].powi(2);
                    }
                }
                Columns::Sparse(xt)
            }
        };
        let q = y.ncols();
        let target_mean = if intercept {
            w.dot(&y) / n as f64
        } else {
            Vector::zeros(q)
        };
        let residual =
            Matrix::from_shape_fn((q, n), |(t, i)| root[i] * (y[[i, t]] - target_mean[t]));
        let energy = squared(&residual);
        if !energy.is_finite() || norms.iter().any(|s| !s.is_finite()) {
            return Err("coordinate descent overflow; rescale training data");
        }
        Ok(Self {
            columns,
            mean,
            norms,
            target_mean,
            residual,
            coef: Matrix::zeros((p, q)),
            center: sparse_center.then_some(root),
            energy,
        })
    }

    fn correlation(&self, j: usize, t: usize, sum: f64) -> f64 {
        let r = self.residual.row(t);
        match &self.columns {
            Columns::Dense(a) => a.row(j).dot(&r),
            Columns::Sparse(a) => a.row(j).map(|(i, v)| v * r[i]).sum::<f64>() - self.mean[j] * sum,
        }
    }

    /// At a zero solution all block correlations must be inside the
    /// penalty ball. This is its smallest radius per observation.
    pub(super) fn max_penalty(&self, positive: bool) -> Result<f64> {
        let q = self.residual.nrows();
        let sums = self
            .center
            .as_ref()
            .map_or_else(|| Vector::zeros(q), |c| self.residual.dot(c));
        let mut best = 0_f64;
        let mut rho = Vector::zeros(q);
        for j in 0..self.coef.nrows() {
            for t in 0..q {
                rho[t] = self.correlation(j, t, sums[t]);
            }
            let length = if positive { rho[0] } else { norm(rho.view()) };
            if !length.is_finite() {
                return Err("non-finite initial correlation");
            }
            best = best.max(length);
        }
        Ok(best / self.residual.ncols() as f64)
    }

    fn update(&mut self, j: usize, t: usize, delta: f64) {
        let mut r = self.residual.row_mut(t);
        match &self.columns {
            Columns::Dense(a) => r.scaled_add(delta, &a.row(j)),
            Columns::Sparse(a) => {
                for (i, v) in a.row(j) {
                    r[i] += delta * v;
                }
            }
        }
    }

    pub(super) fn intercept(&self) -> Result<Vector> {
        let b = &self.target_mean - &self.mean.dot(&self.coef);
        if b.iter().any(|v| !v.is_finite()) {
            return Err("non-finite intercept");
        }
        Ok(b)
    }

    pub(super) fn fit(mut self, options: ElasticNet) -> Result<MultiTaskFit> {
        let (n_iter, dual_gap, converged) = self.solve(options)?;
        let intercept = self.intercept()?;
        Ok(MultiTaskFit {
            coef: self.coef.reversed_axes(),
            intercept,
            n_iter,
            dual_gap,
            converged,
        })
    }

    pub(super) fn solve(&mut self, options: ElasticNet) -> Result<(usize, f64, bool)> {
        let n = self.residual.ncols() as f64;
        let (p, q) = self.coef.dim();
        let ElasticNet {
            alpha,
            l1_ratio,
            positive,
            tol,
            max_iter,
            ..
        } = options;
        let penalty = alpha * n;
        if !penalty.is_finite()
            || penalty <= 0.
            || !(0.0..=1.).contains(&l1_ratio)
            || !tol.is_finite()
            || tol <= 0.
            || max_iter == 0
            || (positive && q != 1)
        {
            return Err(
                "require positive alpha, tol and max_iter, 0 <= l1_ratio <= 1 and a single target for positivity",
            );
        }
        let (l1, l2) = (penalty * l1_ratio, penalty * (1. - l1_ratio));
        let threshold = tol * self.energy;
        if !threshold.is_finite() || self.norms.iter().any(|s| !(s + l2).is_finite()) {
            return Err("penalty or tolerance overflow");
        }
        let mut sums = Vector::zeros(q);
        let mut rho = Vector::zeros(q);
        if let Some(c) = &self.center {
            for (sum, r) in sums.iter_mut().zip(self.residual.rows()) {
                *sum = r.dot(c);
            }
        }
        for it in 1..=max_iter {
            let (mut change, mut largest) = (0_f64, 0_f64);
            for j in 0..p {
                let d = self.norms[j];
                if d == 0. {
                    continue;
                }
                for t in 0..q {
                    rho[t] = self.correlation(j, t, sums[t]) + self.coef[[j, t]] * d;
                }
                let length = norm(rho.view());
                if !length.is_finite() {
                    return Err("non-finite correlation; rescale training data");
                }
                // Minimize (d+l2)||b||²/2 - rhoᵀb + l1||b||. Every active
                // block is parallel to rho; only its length is shrunk.
                let active = length > l1 && (!positive || rho[0] > 0.);
                for t in 0..q {
                    let next = if active {
                        (rho[t] / length) * ((length - l1) / (d + l2))
                    } else {
                        0.
                    };
                    let delta = self.coef[[j, t]] - next;
                    if delta != 0. {
                        self.update(j, t, delta);
                        if self.center.is_some() {
                            sums[t] += delta * self.mean[j] * n;
                        }
                        self.coef[[j, t]] = next;
                    }
                    change = change.max(delta.abs());
                    largest = largest.max(next.abs());
                }
            }
            if let Some(c) = &self.center {
                for (sum, mut r) in sums.iter_mut().zip(self.residual.rows_mut()) {
                    let correction = -r.dot(c) / n;
                    r.scaled_add(correction, c);
                    *sum = r.dot(c);
                }
            }
            if change <= tol * largest || it == max_iter {
                let gap = self.gap(&sums, l1, l2, positive)?;
                if gap <= threshold || it == max_iter {
                    return Ok((it, gap / n, gap <= threshold));
                }
            }
        }
        unreachable!("the last iteration returns its certificate")
    }

    // Augment X by sqrt(l2) I. Feasibility requires every row of the
    // augmented residual correlations to lie in the l1-radius Euclidean
    // ball. A single pass gives the scale and the complementary slackness.
    fn gap(&self, sums: &Vector, l1: f64, l2: f64, positive: bool) -> Result<f64> {
        let (mut bound, mut penalty, mut pairing) = (0_f64, 0., 0.);
        let mut ridge = 0.;
        let mut gradient = Vector::zeros(self.coef.ncols());
        for (j, b) in self.coef.rows().into_iter().enumerate() {
            for (t, g) in gradient.iter_mut().enumerate() {
                let c = self.correlation(j, t, sums[t]);
                *g = c - l2 * b[t];
                if l1 == 0. {
                    ridge += if positive && c < 0. {
                        0.5 * l2 * b[t] * b[t] - c * b[t]
                    } else {
                        0.5 * (*g) * (*g) / l2
                    };
                }
            }
            let length = if positive {
                gradient[0]
            } else {
                norm(gradient.view())
            };
            if !length.is_finite() {
                return Err("non-finite dual correlation");
            }
            bound = bound.max(length);
            penalty += l1 * norm(b);
            pairing += b.dot(&gradient);
        }
        let gap = if l1 == 0. {
            ridge
        } else {
            let scale = if bound > l1 { l1 / bound } else { 1. };
            let energy = squared(&self.residual) + l2 * squared(&self.coef);
            0.5 * (1. - scale).powi(2) * energy + (penalty - scale * pairing).max(0.)
        };
        if !gap.is_finite() || !penalty.is_finite() || !pairing.is_finite() {
            return Err("coordinate descent did not produce finite scores");
        }
        Ok(gap)
    }
}
