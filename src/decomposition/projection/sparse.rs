//! Matrix-free PCA on compressed observations. Store the Krylov basis on
//! the smaller side, and use one scratch vector on the larger side.
use super::{DMatrix, PCA, Projection, Rank, axes, decompose, orient};
use crate::{Axis, Matrix, Result, Vector, csr::CsrMatrix, krylov};
use ndarray::{ArrayView1, ArrayViewMut1, s};
use rayon::prelude::*;

// X Vᵀ − μ Vᵀ loses small scores if both products contain a large shared
// offset. Center means larger than the leading score's standard deviation
// explicitly. Merge those columns with each query, including absent values.
pub(super) fn project(fit: &Projection, x: &CsrMatrix) -> Matrix {
    let axes = &fit.components;
    let spread = fit.explained_variance[0].sqrt();
    let explicit: Vec<_> = fit
        .mean
        .iter()
        .enumerate()
        .filter_map(|(j, m)| (m.abs() > spread).then_some(j))
        .collect();
    if explicit.is_empty() {
        return x.dot_transposed(axes) - &axes.dot(&fit.mean);
    }
    let mut remaining = fit.mean.clone();
    for &j in &explicit {
        remaining[j] = 0.;
    }
    let offset = axes.dot(&remaining);
    let mut scores = Matrix::zeros((x.shape().0, axes.nrows()));
    scores
        .axis_iter_mut(Axis(0))
        .into_par_iter()
        .with_min_len(128)
        .enumerate()
        .for_each(|(i, mut row)| {
            let mut shifts = explicit.iter().copied().peekable();
            for (j, mut value) in x.row(i) {
                while let Some(k) = shifts.next_if(|&k| k < j) {
                    row.scaled_add(-fit.mean[k], &axes.column(k));
                }
                if shifts.next_if_eq(&j).is_some() {
                    value -= fit.mean[j];
                }
                row.scaled_add(value, &axes.column(j));
            }
            for k in shifts {
                row.scaled_add(-fit.mean[k], &axes.column(k));
            }
            row -= &offset;
        });
    scores
}

struct Centered<'a> {
    x: &'a CsrMatrix,
    // A fully stored column can have a large shared offset. Subtract its
    // first reading before accumulating, so small variations survive.
    origin: Vector,
    mean: Vector,
    scatter: f64,
}

impl<'a> Centered<'a> {
    fn new(x: &'a CsrMatrix) -> Result<Self> {
        let (n, p) = x.shape();
        let mut implicit = vec![n; p];
        for (j, _) in x.entries() {
            implicit[j] -= 1;
        }
        let mut origin = Vector::zeros(p);
        for (j, v) in x.row(0) {
            if implicit[j] == 0 {
                origin[j] = v;
            }
        }
        let mut mean = Vector::zeros(p);
        for (j, v) in x.entries() {
            mean[j] += v - origin[j];
        }
        mean /= n as f64;
        let mut scatter = 0.;
        for (j, v) in x.entries() {
            scatter += (v - origin[j] - mean[j]).powi(2);
        }
        for (zeros, &m) in implicit.into_iter().zip(&mean) {
            if zeros != 0 {
                scatter += zeros as f64 * m.powi(2);
            }
        }
        if !scatter.is_finite() {
            return Err("variance overflow; rescale features");
        }
        Ok(Self {
            x,
            origin,
            mean,
            scatter,
        })
    }

    // A v = X v − 1 (meanᵀ v), where X is already shifted by origin.
    fn apply(&self, v: ArrayView1<'_, f64>, mut out: ArrayViewMut1<'_, f64>) {
        let offset = self.mean.dot(&v);
        for (i, value) in out.iter_mut().enumerate() {
            *value = self
                .x
                .row(i)
                .map(|(j, a)| (a - self.origin[j]) * v[j])
                .sum::<f64>()
                - offset;
        }
    }

    // Aᵀ u = Xᵀ u − mean (1ᵀ u). Each stored entry contributes once.
    fn transpose(&self, u: ArrayView1<'_, f64>, mut out: ArrayViewMut1<'_, f64>) {
        out.fill(0.);
        for (i, &value) in u.iter().enumerate() {
            for (j, a) in self.x.row(i) {
                out[j] += (a - self.origin[j]) * value;
            }
        }
        out.scaled_add(-u.sum(), &self.mean);
    }

    fn leading(&self, k: usize, seed: u32) -> Result<(Vector, Matrix)> {
        let (n, p) = self.x.shape();
        if self.scatter == 0. {
            let mut components = Matrix::zeros((k, p));
            components.diag_mut().fill(1.);
            return Ok((Vector::zeros(k), components));
        }
        let mut scratch = Vector::zeros(n.max(p));
        let norm = self.scatter.sqrt();
        // Normalizing both products makes the trace one in either space.
        let (_, modes) = krylov::leading(n.min(p), k, seed, 1e-12, |v, mut out| {
            if p <= n {
                self.apply(v, scratch.view_mut());
                scratch /= norm;
                self.transpose(scratch.view(), out.view_mut());
            } else {
                self.transpose(v, scratch.view_mut());
                scratch /= norm;
                self.apply(scratch.view(), out.view_mut());
            }
            out /= norm;
        })?;
        if p <= n {
            // Measure each singular value directly, avoiding the square
            // root of an uncertain eigenvalue near the null space.
            let mut components = modes.slice(s![.., ..k]).t().as_standard_layout().to_owned();
            orient(&mut components);
            let singular = Vector::from_shape_fn(k, |i| {
                self.apply(components.row(i), scratch.view_mut());
                scratch.dot(&scratch).sqrt()
            });
            Ok((singular, components))
        } else {
            // Lift the left subspace with UᵀA. Its small SVD gives unit
            // right axes even for a rank-deficient training matrix.
            let mut compressed = DMatrix::zeros(k, p);
            for i in 0..k {
                self.transpose(modes.column(i), scratch.view_mut());
                for (j, &value) in scratch.iter().enumerate() {
                    compressed[(i, j)] = value;
                }
            }
            let (singular, vt) = decompose(compressed)?;
            Ok((singular, axes(&vt, k)))
        }
    }
}

impl PCA {
    pub(super) fn fit_sparse(&self, x: &CsrMatrix) -> Result<Projection> {
        let (n, p) = x.shape();
        let limit = n.min(p);
        let k = match self.rank {
            Rank::All if limit > 1 => limit - 1,
            Rank::Count(k) if (1..limit).contains(&k) => k,
            _ => return Err("CSR PCA requires 1 <= n_components < min(n_samples, n_features)"),
        };
        let centered = Centered::new(x)?;
        let (singular_values, components) = centered.leading(k, self.seed)?;
        let total = centered.scatter / (n - 1) as f64;
        let explained_variance = singular_values.mapv(|s| s.powi(2) / (n - 1) as f64);
        let residual = total - explained_variance.sum();
        if !residual.is_finite() {
            return Err("variance overflow; rescale features");
        }
        Ok(Projection {
            components,
            mean: centered.origin + centered.mean,
            singular_values,
            explained_variance_ratio: &explained_variance / total,
            explained_variance,
            noise_variance: residual.max(0.) / (limit - k) as f64,
            whiten: self.whiten,
            centered: true,
        })
    }
}
