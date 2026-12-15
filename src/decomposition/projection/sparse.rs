//! Matrix-free PCA on compressed observations. Store the Krylov basis on
//! the smaller side, and use one scratch vector on the larger side.
use super::{DMatrix, PCA, Projection, Rank, decompose, orient};
use crate::{Axis, Matrix, Result, Vector, csr::CsrMatrix, krylov};
use ndarray::{ArrayView1, ArrayViewMut1, s};
use rayon::prelude::*;

// X Vᵀ − μ Vᵀ loses small scores if both products contain a large shared
// offset. Center means larger than the leading score's standard deviation
// explicitly. Project the remaining means just once per fitted model.
pub(super) struct Centering {
    explicit: Vec<usize>,
    offset: Vector,
}

impl Centering {
    fn new(fit: &Projection) -> Self {
        let spread = fit.explained_variance[0].sqrt();
        let explicit: Vec<_> = fit
            .mean
            .iter()
            .enumerate()
            .filter_map(|(j, m)| (m.abs() > spread).then_some(j))
            .collect();
        let mut remaining = std::borrow::Cow::Borrowed(&fit.mean);
        for &j in &explicit {
            remaining.to_mut()[j] = 0.;
        }
        // Use the same contiguous reduction as a row-major projection, even
        // when the loadings are packed by feature for the sparse row scan.
        let offset = Vector::from_iter(
            fit.components
                .rows()
                .into_iter()
                .map(|a| a.as_standard_layout().dot(remaining.as_ref())),
        );
        Self { explicit, offset }
    }
}

pub(super) fn project(fit: &Projection, x: &CsrMatrix) -> Matrix {
    let axes = &fit.components;
    let Some(plan) = &fit.centering else {
        return x.dot_transposed(axes);
    };
    let Centering { explicit, offset } = plan.get_or_init(|| Centering::new(fit));
    if explicit.is_empty() {
        return x.dot_transposed(axes) - offset;
    }
    // Merge explicitly centered columns with each row, including gaps.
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
            row -= offset;
        });
    scores
}

struct Centered<'a> {
    x: &'a CsrMatrix,
    // A fully stored column can have a large shared offset. Subtract its
    // first reading before accumulating, so small variations survive.
    origin: Option<Vector>,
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
        // In text data every column has gaps. Keep the common products
        // to one indirect load per entry instead of reading a zero vector.
        let origin = implicit.contains(&0).then(|| {
            let mut shift = Vector::zeros(p);
            for (j, v) in x.row(0) {
                if implicit[j] == 0 {
                    shift[j] = v;
                }
            }
            shift
        });
        let shifted = || {
            x.entries()
                .map(|(j, v)| (j, origin.as_ref().map_or(v, |s| v - s[j])))
        };
        let mut mean = Vector::zeros(p);
        for (j, v) in shifted() {
            mean[j] += v;
        }
        mean /= n as f64;
        let mut scatter = 0.;
        for (j, v) in shifted() {
            scatter += (v - mean[j]).powi(2);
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
        let score = |(i, value): (usize, &mut f64)| {
            let row = self.x.row(i);
            let product = match &self.origin {
                Some(origin) => row.map(|(j, a)| (a - origin[j]) * v[j]).sum::<f64>(),
                None => row.map(|(j, a)| a * v[j]).sum::<f64>(),
            };
            *value = product - offset;
        };
        // Each output row is independent. Keep the addition order inside
        // a row and leave small inputs on the calling thread.
        let out = out.as_slice_mut().expect("contiguous solver output");
        if self.x.nnz() >= 131_072 {
            out.par_iter_mut()
                .with_min_len(1024)
                .enumerate()
                .for_each(score);
        } else {
            out.iter_mut().enumerate().for_each(score);
        }
    }

    // Aᵀ u = Xᵀ u − mean (1ᵀ u). Each stored entry contributes once.
    fn transpose(&self, u: ArrayView1<'_, f64>, mut out: ArrayViewMut1<'_, f64>) {
        out.fill(0.);
        let dst = out.as_slice_mut().expect("contiguous solver output");
        for (i, &value) in u.iter().enumerate() {
            if let Some(origin) = &self.origin {
                for (j, a) in self.x.row(i) {
                    dst[j] += (a - origin[j]) * value;
                }
            } else {
                for (j, a) in self.x.row(i) {
                    dst[j] += a * value;
                }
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
            // nalgebra already packs the k loadings for each input term
            // together. Reuse its allocation for contiguous CSR updates.
            let mut components = Matrix::from_shape_vec((p, k), vt.data.into())
                .map_err(|_| "unexpected sparse SVD dimensions")?
                .reversed_axes();
            orient(&mut components);
            Ok((singular, components))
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
        let mut mean = centered.mean;
        if let Some(origin) = centered.origin {
            mean += &origin;
        }
        Ok(Projection {
            components,
            mean,
            singular_values,
            explained_variance_ratio: &explained_variance / total,
            explained_variance,
            noise_variance: residual.max(0.) / (limit - k) as f64,
            whiten: self.whiten,
            centering: Some(Default::default()),
        })
    }
}
