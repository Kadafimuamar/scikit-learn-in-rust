//! Active-set least squares. A fold borrows the original rows. Inner
//! products use only training rows, but the same projections are applied
//! to held-out rows, giving their predictions throughout the path.
use super::LinearModel;
use crate::{Result, Vector, csr::Features, folds::Partition, model_selection::Split};
use ndarray::s;
use std::ops::Range;

pub(super) struct Design<'a> {
    x: Features<'a>,
    // Explicit folds pack only active vectors, in [train, test] order.
    // Feature columns still come from the original dense or sparse matrix.
    order: Option<&'a Split>,
    pub mean: Vector,
    pub target_mean: f64,
    pub y: Vector,
    pub test: Range<usize>,
    pub n: usize,
    pub rank_bound: usize,
}

impl<'a> Design<'a> {
    pub fn new(x: Features<'a>, y: &Vector, intercept: bool, test: Range<usize>) -> Result<Self> {
        Self::partition(x, y, intercept, Partition::Block(test))
    }

    pub fn partition(
        x: Features<'a>,
        y: &Vector,
        intercept: bool,
        fold: Partition<'a>,
    ) -> Result<Self> {
        x.validate(|_| true)?;
        let (total, p) = x.shape();
        let (rows, test, order) = match fold {
            Partition::Block(test) => (total, test, None),
            Partition::Indexed(s) => {
                let end = s.train.len() + s.test.len();
                (end, s.train.len()..end, Some(s))
            }
        };
        if y.len() != total
            || y.iter().any(|v| !v.is_finite())
            || test.end > rows
            || test.len() >= rows
        {
            return Err("expected finite targets and nonempty training rows");
        }
        let n = rows - test.len();
        let mut mean = Vector::zeros(p);
        let mut target_mean = 0.;
        if intercept {
            let mut train = (0..test.start)
                .chain(test.end..rows)
                .map(|i| order.map_or(i, |s| s.train[i]))
                .peekable();
            let first = *train.peek().unwrap();
            for i in train {
                target_mean += y[i] - y[first];
                match x {
                    Features::Dense(a) => {
                        for ((m, &v), &base) in mean.iter_mut().zip(a.row(i)).zip(a.row(first)) {
                            *m += v - base;
                        }
                    }
                    Features::Sparse(a) => {
                        for (j, v) in a.row(i) {
                            mean[j] += v;
                        }
                    }
                }
            }
            target_mean = y[first] + target_mean / n as f64;
            mean /= n as f64;
            if let Features::Dense(a) = x {
                mean += &a.row(first);
            }
        }
        let y = match order {
            Some(s) => {
                Vector::from_iter(s.train.iter().chain(&s.test).map(|&i| y[i] - target_mean))
            }
            None => y - target_mean,
        };
        if !target_mean.is_finite() || mean.iter().chain(&y).any(|v| !v.is_finite()) {
            return Err("centering overflow; rescale the training data");
        }
        Ok(Self {
            x,
            order,
            mean,
            target_mean,
            y,
            test,
            n,
            rank_bound: p.min(n - usize::from(intercept)),
        })
    }

    pub fn dot(&self, a: &Vector, b: &Vector) -> f64 {
        if self.test.is_empty() {
            return a.dot(b);
        }
        let (i, j) = (self.test.start, self.test.end);
        a.slice(s![..i]).dot(&b.slice(s![..i])) + a.slice(s![j..]).dot(&b.slice(s![j..]))
    }

    pub fn correlations(&self, r: &Vector, out: &mut Vector) -> Result<()> {
        out.fill(0.);
        let train = (0..self.test.start)
            .chain(self.test.end..r.len())
            .map(|k| (self.order.map_or(k, |s| s.train[k]), r[k]));
        match self.x {
            Features::Dense(x) => {
                for (i, c) in train {
                    for ((v, &a), &m) in out.iter_mut().zip(x.row(i)).zip(&self.mean) {
                        *v += c * (a - m);
                    }
                }
            }
            Features::Sparse(x) => {
                let mut sum = 0.;
                for (i, c) in train {
                    sum += c;
                    for (j, a) in x.row(i) {
                        out[j] += c * a;
                    }
                }
                out.scaled_add(-sum, &self.mean);
            }
        }
        if out.iter().any(|v| !v.is_finite()) {
            return Err("correlation overflow; rescale data");
        }
        Ok(())
    }

    fn column(&self, j: usize) -> Vector {
        if let Some(s) = self.order {
            let rows = s.train.iter().chain(&s.test);
            let mean = self.mean[j];
            return match self.x {
                Features::Dense(x) => Vector::from_iter(rows.map(|&i| x[[i, j]] - mean)),
                Features::Sparse(x) => Vector::from_iter(rows.map(|&i| x.value(i, j) - mean)),
            };
        }
        match self.x {
            Features::Dense(x) => &x.column(j) - self.mean[j],
            Features::Sparse(x) => {
                Vector::from_shape_fn(x.shape().0, |i| x.value(i, j) - self.mean[j])
            }
        }
    }

    pub fn intercept(&self, active: &[usize], weights: &[f64]) -> Result<f64> {
        let offset = self.target_mean
            - active
                .iter()
                .zip(weights)
                .map(|(&j, &v)| self.mean[j] * v)
                .sum::<f64>();
        if !offset.is_finite() {
            return Err("invalid active-set coefficients");
        }
        Ok(offset)
    }

    pub fn model(&self, active: &[usize], weights: &[f64]) -> Result<LinearModel> {
        let mut coef = Vector::zeros(self.mean.len());
        for (&j, &v) in active.iter().zip(weights) {
            coef[j] = v;
        }
        Ok(LinearModel {
            coef,
            intercept: self.intercept(active, weights)?,
        })
    }
}

/// Thin QR of only the active columns. Store R by column and expand it
/// one step at a time. Reorthogonalization avoids squaring the condition
/// number of nearly parallel features in a Gram solve.
#[derive(Default)]
pub(super) struct Active {
    pub ids: Vec<usize>,
    pub q: Vec<Vector>,
    r: Vec<Vec<f64>>,
}

impl Active {
    pub fn push(&mut self, data: &Design<'_>, j: usize) -> Result<bool> {
        let mut col = data.column(j);
        let norm = data.dot(&col, &col).sqrt();
        let mut row = vec![0.; self.ids.len()];
        for _ in 0..2 {
            for (v, u) in row.iter_mut().zip(&self.q) {
                let projection = data.dot(&col, u);
                *v += projection;
                col.scaled_add(-projection, u);
            }
        }
        let diag = data.dot(&col, &col).sqrt();
        if !norm.is_finite() || !diag.is_finite() {
            return Err("active column overflow");
        }
        if diag <= norm * (f64::EPSILON * data.n as f64) {
            return Ok(false);
        }
        col /= diag;
        row.push(diag);
        self.ids.push(j);
        self.q.push(col);
        self.r.push(row);
        Ok(true)
    }

    pub fn backsolve(&self, mut rhs: Vec<f64>) -> Vec<f64> {
        for j in (0..rhs.len()).rev() {
            let value = rhs[j] / self.r[j][j];
            rhs[j] = value;
            for (v, &a) in rhs[..j].iter_mut().zip(&self.r[j]) {
                *v -= value * a;
            }
        }
        rhs
    }

    /// For X_A = QR solve Rᵀ z = signs, then R d = z. Moving the
    /// coefficients by d moves the predictions by u = Qz, with X_Aᵀu
    /// exactly equal to the requested signs. No Gram matrix is formed.
    pub fn equiangular(&self, signs: &[f64]) -> (Vec<f64>, Vector) {
        let mut z = signs.to_vec();
        let mut u = Vector::zeros(self.q[0].len());
        for (j, column) in self.r.iter().enumerate() {
            let off = column.iter().zip(&z[..j]).map(|(a, b)| a * b).sum::<f64>();
            z[j] = (signs[j] - off) / column[j];
            u.scaled_add(z[j], &self.q[j]);
        }
        (self.backsolve(z), u)
    }

    /// Removing a column leaves one subdiagonal in R. Chase it out
    /// with plane rotations, applying the inverse rotations to Q.
    pub fn remove(&mut self, pos: usize) {
        self.ids.remove(pos);
        self.r.remove(pos);
        for i in pos..self.r.len() {
            let (a, b) = (self.r[i][i], self.r[i][i + 1]);
            let norm = a.hypot(b);
            let (c, s) = (a / norm, b / norm);
            for col in &mut self.r[i..] {
                (col[i], col[i + 1]) = (c * col[i] + s * col[i + 1], c * col[i + 1] - s * col[i]);
            }
            self.r[i].pop();
            let (left, right) = self.q.split_at_mut(i + 1);
            for (x, y) in left[i].iter_mut().zip(&mut right[0]) {
                (*x, *y) = (c * *x + s * *y, c * *y - s * *x);
            }
        }
        self.q.pop();
    }
}
