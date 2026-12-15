//! Kernels on pairs of dense or CSR rows. Projecting onto coefficients
//! computes the cross-kernel in blocks rather than a test-by-training matrix.
use crate::{
    Axis, Matrix, Result, check,
    csr::{CsrMatrix, Features},
};
use ndarray::linalg::general_mat_mul;
use rayon::prelude::*;

/// Euclidean distances over jointly observed entries, scaled by the square
/// root of (total columns / shared columns). A pair sharing no data gives NaN.
pub fn nan_euclidean_distances(x: &Matrix, y: &Matrix) -> Result<Matrix> {
    if x.is_empty()
        || y.is_empty()
        || x.ncols() != y.ncols()
        || x.iter().chain(y).any(|v| v.is_infinite())
    {
        return Err("expected matching nonempty features with finite values or NaN");
    }
    let mut out = Matrix::zeros((x.nrows(), y.nrows()));
    out.axis_iter_mut(Axis(0))
        .into_par_iter()
        .enumerate()
        .try_for_each(|(i, mut row)| {
            for (v, b) in row.iter_mut().zip(y.rows()) {
                *v = nan_distance(x.row(i), b)?.unwrap_or(f64::NAN);
            }
            Ok(())
        })?;
    Ok(out)
}

pub(crate) fn nan_distance(
    a: ndarray::ArrayView1<'_, f64>,
    b: ndarray::ArrayView1<'_, f64>,
) -> Result<Option<f64>> {
    let deltas = a
        .iter()
        .zip(&b)
        .filter_map(|(&u, &v)| (!u.is_nan() && !v.is_nan()).then_some(u - v));
    let (mut shared, mut sum, mut nonzero) = (0usize, 0., false);
    for d in deltas.clone() {
        shared += 1;
        sum += d * d;
        nonzero |= d != 0.;
    }
    if shared == 0 {
        return Ok(None);
    }
    let norm = if sum.is_normal() || !nonzero {
        sum.sqrt()
    } else {
        deltas.fold(0., f64::hypot)
    };
    let distance = norm * (a.len() as f64 / shared as f64).sqrt();
    if !distance.is_finite() {
        return Err("distance overflow; rescale observed features");
    }
    Ok(Some(distance))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kernel {
    Linear,
    Cosine,
    Rbf(f64),
    Laplacian(f64),
    Polynomial { gamma: f64, degree: u32, coef0: f64 },
    Sigmoid { gamma: f64, coef0: f64 },
    AdditiveChi2,
    Chi2(f64),
    Precomputed,
}

pub(crate) enum Basis {
    Dense(Matrix),
    Sparse(CsrMatrix),
    Precomputed(usize),
}

impl Basis {
    pub(crate) fn training(kernel: Kernel, x: Features<'_>) -> Result<Self> {
        if kernel == Kernel::Precomputed {
            Ok(Self::Precomputed(x.shape().0))
        } else {
            Self::select(x, None)
        }
    }
    pub(crate) fn select(x: Features<'_>, ids: Option<&[usize]>) -> Result<Self> {
        match (x, ids) {
            (Features::Dense(a), None) => Ok(Self::Dense(a.clone())),
            (Features::Sparse(a), None) => Ok(Self::Sparse(a.clone())),
            (Features::Dense(a), Some(ids)) => Ok(Self::Dense(a.select(Axis(0), ids))),
            (Features::Sparse(a), Some(ids)) => {
                let (mut offsets, mut indices, mut data) = (vec![0], Vec::new(), Vec::new());
                for &i in ids {
                    for (j, v) in a.row(i) {
                        indices.push(j);
                        data.push(v);
                    }
                    offsets.push(indices.len());
                }
                Ok(Self::Sparse(CsrMatrix::new(
                    (ids.len(), a.shape().1),
                    offsets,
                    indices,
                    data,
                )?))
            }
        }
    }
    pub(crate) fn view(&self) -> Option<Features<'_>> {
        match self {
            Self::Dense(x) => Some(x.into()),
            Self::Sparse(x) => Some(x.into()),
            Self::Precomputed(_) => None,
        }
    }
}

fn dense(x: Features<'_>) -> Matrix {
    match x {
        Features::Dense(a) => a.clone(),
        Features::Sparse(a) => a.to_dense(),
    }
}

// All supported coordinate functions are zero at (0,0).
// A merged CSR walk visits just the union of the two rows' supports.
pub(crate) fn sum(
    x: Features<'_>,
    i: usize,
    y: Features<'_>,
    j: usize,
    term: impl Fn(f64, f64) -> f64,
) -> f64 {
    match (x, y) {
        (Features::Dense(a), Features::Dense(b)) => a
            .row(i)
            .iter()
            .zip(b.row(j))
            .map(|(&u, &v)| term(u, v))
            .sum(),
        (Features::Sparse(a), Features::Sparse(b)) => {
            let mut row = b.row(j).peekable();
            let mut total = 0.;
            for (k, u) in a.row(i) {
                while row.peek().is_some_and(|&(l, _)| l < k) {
                    total += term(0., row.next().unwrap().1);
                }
                let v = row.next_if(|&(l, _)| l == k).map_or(0., |(_, v)| v);
                total += term(u, v);
            }
            total + row.map(|(_, v)| term(0., v)).sum::<f64>()
        }
        _ => {
            let (a, b, swapped) = match (x, y) {
                (Features::Sparse(a), Features::Dense(b)) => (a.row(i), b.row(j), false),
                (Features::Dense(a), Features::Sparse(b)) => (b.row(j), a.row(i), true),
                _ => unreachable!(),
            };
            let mut row = a.peekable();
            b.iter()
                .enumerate()
                .map(|(k, &v)| {
                    let u = row.next_if(|&(l, _)| l == k).map_or(0., |(_, u)| u);
                    if swapped { term(v, u) } else { term(u, v) }
                })
                .sum()
        }
    }
}

pub(crate) fn squared_distance(x: Features<'_>, i: usize, y: Features<'_>, j: usize) -> f64 {
    sum(x, i, y, j, |a, b| (a - b).powi(2))
}

#[derive(Clone, Copy)]
struct CosineNorm {
    scale: f64,
    length: f64,
}

impl CosineNorm {
    fn for_row(features: Features<'_>, row: usize) -> Self {
        // Scale by the largest magnitude before squaring. Dividing directly
        // also works when the reciprocal of a subnormal scale would overflow.
        let mut scale = 0.0_f64;
        features.visit(row, |_, value| scale = scale.max(value.abs()));
        let mut squares = 0.0_f64;
        if scale != 0. {
            features.visit(row, |_, value| squares += (value / scale).powi(2));
        }
        Self {
            scale,
            length: squares.sqrt(),
        }
    }
}

struct Pairs<'a> {
    x: Features<'a>,
    y: Features<'a>,
    kernel: Kernel,
    norms: Option<(Vec<CosineNorm>, Vec<CosineNorm>)>,
}

impl Pairs<'_> {
    fn value(&self, i: usize, j: usize) -> f64 {
        let dot = || sum(self.x, i, self.y, j, |a, b| a * b);
        let chi = || {
            sum(self.x, i, self.y, j, |a, b| {
                if a + b == 0. {
                    0.
                } else {
                    (a - b).powi(2) / (a + b)
                }
            })
        };
        match self.kernel {
            Kernel::Linear => dot(),
            Kernel::Cosine => {
                let (a, b) = self.norms.as_ref().unwrap();
                let (a, b) = (a[i], b[j]);
                if a.scale == 0. || b.scale == 0. {
                    0.
                } else {
                    sum(self.x, i, self.y, j, |u, v| (u / a.scale) * (v / b.scale))
                        / (a.length * b.length)
                }
            }
            Kernel::Polynomial {
                gamma,
                degree,
                coef0,
            } => (gamma * dot() + coef0).powi(degree as i32),
            Kernel::Sigmoid { gamma, coef0 } => (gamma * dot() + coef0).tanh(),
            Kernel::Rbf(g) => (-g * squared_distance(self.x, i, self.y, j)).exp(),
            Kernel::Laplacian(g) => (-g * sum(self.x, i, self.y, j, |a, b| (a - b).abs())).exp(),
            Kernel::AdditiveChi2 => -chi(),
            Kernel::Chi2(g) => (-g * chi()).exp(),
            Kernel::Precomputed => unreachable!(),
        }
    }
    fn fill(&self, start: usize, mut block: ndarray::ArrayViewMut2<'_, f64>) {
        if let (Kernel::Linear, Features::Dense(a), Features::Dense(b)) =
            (self.kernel, self.x, self.y)
        {
            let rows = a.slice(ndarray::s![start..start + block.nrows(), ..]);
            general_mat_mul(1., &rows, &b.t(), 0., &mut block);
        } else {
            for ((i, j), v) in block.indexed_iter_mut() {
                *v = self.value(start + i, j);
            }
        }
    }
}

impl Kernel {
    pub(crate) fn validate(self, x: Features<'_>) -> Result<()> {
        let nonnegative = matches!(self, Self::Chi2(_) | Self::AdditiveChi2);
        x.validate(|v| !nonnegative || *v >= 0.)
    }

    fn prepare<'a>(self, x: Features<'a>, y: Features<'a>) -> Result<Pairs<'a>> {
        self.validate(x)?;
        self.validate(y)?;
        if x.shape().1 != y.shape().1 {
            return Err("kernel feature count mismatch");
        }
        let valid = match self {
            Self::Rbf(g) | Self::Laplacian(g) | Self::Chi2(g) => g.is_finite() && g >= 0.,
            Self::Polynomial {
                gamma,
                degree,
                coef0,
            } => gamma >= 0. && gamma.is_finite() && coef0.is_finite() && degree <= i32::MAX as u32,
            Self::Sigmoid { gamma, coef0 } => gamma >= 0. && gamma.is_finite() && coef0.is_finite(),
            _ => true,
        };
        if !valid {
            return Err("invalid kernel parameters");
        }
        let lengths = |features: Features<'_>| {
            (0..features.shape().0)
                .map(|i| CosineNorm::for_row(features, i))
                .collect()
        };
        let norms = (self == Self::Cosine).then(|| (lengths(x), lengths(y)));
        Ok(Pairs {
            x,
            y,
            kernel: self,
            norms,
        })
    }

    pub fn matrix<'a>(
        self,
        x: impl Into<Features<'a>>,
        y: impl Into<Features<'a>>,
    ) -> Result<Matrix> {
        let (x, y) = (x.into(), y.into());
        let (n, m) = (x.shape().0, y.shape().0);
        if self == Self::Precomputed {
            x.validate(|_| true)?;
            if x.shape().1 != m {
                return Err("precomputed kernel width must match training rows");
            }
            return Ok(dense(x));
        }
        let pairs = self.prepare(x, y)?;
        let mut k = Matrix::zeros((n, m));
        k.axis_chunks_iter_mut(Axis(0), 32)
            .into_par_iter()
            .enumerate()
            .for_each(|(i, block)| pairs.fill(i * 32, block));
        check(&k, m)?;
        Ok(k)
    }

    /// Training kernels are symmetric, including when supplied by the caller.
    pub fn gram<'a>(self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let x = x.into();
        let gram = self.matrix(x, x)?;
        if self == Self::Precomputed
            && gram
                .indexed_iter()
                .any(|((i, j), v)| (*v - gram[[j, i]]).abs() > 1e-10 * (1. + v.abs()))
        {
            return Err("precomputed training kernel must be symmetric");
        }
        Ok(gram)
    }

    pub(crate) fn project(self, x: Features<'_>, basis: &Basis, coef: &Matrix) -> Result<Matrix> {
        let n = x.shape().0;
        let m = match basis {
            Basis::Precomputed(width) => *width,
            _ => basis.view().unwrap().shape().0,
        };
        if coef.nrows() != m {
            return Err("expected one coefficient row per basis vector");
        }
        let mut out = Matrix::zeros((n, coef.ncols()));
        if let Basis::Precomputed(width) = basis {
            x.validate(|_| true)?;
            if x.shape().1 != *width {
                return Err("expected one kernel value per training row");
            }
            if coef.ncols() == 0 {
                return Ok(out);
            }
            match x {
                Features::Dense(a) => general_mat_mul(1., a, coef, 0., &mut out),
                Features::Sparse(a) => {
                    for (i, mut row) in out.rows_mut().into_iter().enumerate() {
                        for (j, v) in a.row(i) {
                            row.scaled_add(v, &coef.row(j));
                        }
                    }
                }
            }
        } else {
            let pairs = self.prepare(x, basis.view().unwrap())?;
            if coef.ncols() == 0 {
                return Ok(out);
            }
            // At most 1 MiB of kernel values per worker, or a single long row.
            let rows = (131072 / m).clamp(1, 128);
            out.axis_chunks_iter_mut(Axis(0), rows)
                .into_par_iter()
                .enumerate()
                .for_each_init(
                    || Matrix::zeros((rows.min(n), m)),
                    |buf, (i, mut block)| {
                        let mut k = buf.slice_mut(ndarray::s![..block.nrows(), ..]);
                        pairs.fill(i * rows, k.view_mut());
                        general_mat_mul(1., &k, coef, 0., &mut block);
                    },
                );
        }
        check(&out, coef.ncols())?;
        Ok(out)
    }
}
