//! Semi-supervised classification. Mark missing class IDs with [`UNLABELED`].
use crate::{
    Array2, Axis, Labels, Matrix, Result, Vector, argmax, check,
    csr::{CsrMatrix, Features},
    metrics::pairwise::{Basis, Kernel, euclidean_distance},
    neighbors::{Index, NearestNeighbors, finish_neighbors, push_neighbor},
};
use rayon::prelude::*;

#[cfg(feature = "full")]
pub mod backend {
    pub use ferrolearn_cluster::{LabelPropagation, LabelSpreading};
    pub use ferrolearn_model_sel::{SelfTrainingClassifier, UNLABELED};
}
mod self_training;
pub use self_training::{Criterion, SelfTrained, SelfTrainingClassifier, Termination};

pub const UNLABELED: usize = usize::MAX;

fn known_classes(y: &Labels) -> Result<Vec<usize>> {
    let mut classes: Vec<_> = y.iter().copied().filter(|&v| v != UNLABELED).collect();
    classes.sort_unstable();
    classes.dedup();
    if classes.is_empty() {
        return Err("at least one training row must have a label");
    }
    Ok(classes)
}

#[derive(Clone, Copy, Debug)]
pub enum Affinity {
    /// Fully connected RBF graph. Stores a square training matrix during fitting.
    Rbf(f64),
    /// Directed k-nearest-neighbor graph, including the query itself in training.
    Knn(usize),
}

/// Iterate neighbor averages with fixed labels on the seed observations.
#[derive(Clone, Copy)]
pub struct LabelPropagation {
    pub kernel: Affinity,
    pub max_iter: usize,
    pub tol: f64,
}

/// Diffuse labels on the normalized graph, retaining `1-alpha` of each seed.
#[derive(Clone, Copy)]
pub struct LabelSpreading {
    pub kernel: Affinity,
    pub alpha: f64,
    pub max_iter: usize,
    pub tol: f64,
}

impl Default for LabelPropagation {
    fn default() -> Self {
        Self {
            kernel: Affinity::Rbf(20.),
            max_iter: 1000,
            tol: 1e-3,
        }
    }
}
impl Default for LabelSpreading {
    fn default() -> Self {
        Self {
            kernel: Affinity::Rbf(20.),
            alpha: 0.2,
            max_iter: 30,
            tol: 1e-3,
        }
    }
}

impl LabelPropagation {
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Labels) -> Result<LabelModel> {
        fit(x.into(), y, self.kernel, None, self.max_iter, self.tol)
    }
}
impl LabelSpreading {
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Labels) -> Result<LabelModel> {
        fit(
            x.into(),
            y,
            self.kernel,
            Some(self.alpha),
            self.max_iter,
            self.tol,
        )
    }
}

enum Training {
    Radial(Kernel, Basis),
    Neighbors(Neighborhood, usize),
}

enum Neighborhood {
    Dense(Index),
    Sparse(CsrMatrix),
}

impl Neighborhood {
    fn indices(&self, x: Features<'_>, k: usize) -> Result<Array2<usize>> {
        let train: Features<'_> = match self {
            Self::Dense(index) => (&index.train).into(),
            Self::Sparse(a) => a.into(),
        };
        x.validate(|_| true)?;
        if x.shape().1 != train.shape().1 {
            return Err("feature count mismatch");
        }
        let mut result = Array2::zeros((x.shape().0, k));
        result
            .axis_iter_mut(Axis(0))
            .into_par_iter()
            .enumerate()
            .try_for_each_init(
                Vec::<(usize, f64)>::new,
                |edges, (i, mut row)| -> Result<()> {
                    if let (Self::Dense(index), Features::Dense(q)) = (self, x) {
                        index.search(q.row(i), edges)?;
                    } else {
                        // Ascending row IDs: a later tie cannot beat the
                        // k rows that established the current bound.
                        edges.clear();
                        let mut cutoff = f64::INFINITY;
                        for j in 0..train.shape().0 {
                            let d = euclidean_distance(x, i, train, j);
                            if !d.is_finite() {
                                return Err("distance overflow; rescale features");
                            }
                            if d < cutoff
                                && let Some(bound) = push_neighbor(edges, (j, d), k)
                            {
                                cutoff = bound;
                            }
                        }
                        finish_neighbors(edges, k);
                    }
                    for (id, &(j, _)) in row.iter_mut().zip(edges.iter()) {
                        *id = j;
                    }
                    Ok(())
                },
            )?;
        Ok(result)
    }
}

// The k-NN graph needs no distances or per-edge weights. For soft clamping
// we store one inverse square-root degree per vertex and omit the diagonal.
enum Graph {
    Dense(Matrix),
    Knn(Array2<usize>, Option<Vector>),
}

fn reciprocal_root(d: f64) -> f64 {
    if d == 0. { 1. } else { d.sqrt().recip() }
}

impl Graph {
    fn build(x: Features<'_>, kernel: Affinity, soft: bool) -> Result<(Self, Training)> {
        let n = x.shape().0;
        match kernel {
            Affinity::Rbf(gamma) => {
                let kernel = Kernel::Rbf(gamma);
                let mut a = kernel.gram(x)?;
                if soft {
                    a.diag_mut().fill(0.);
                    let scale = a.sum_axis(Axis(0)).mapv(reciprocal_root);
                    a *= &scale;
                    a *= &scale.insert_axis(Axis(1));
                } else {
                    normalize(&mut a);
                }
                Ok((
                    Self::Dense(a),
                    Training::Radial(kernel, Basis::select(x, None)?),
                ))
            }
            Affinity::Knn(k) => {
                if k == 0 || k > n {
                    return Err("require 1 <= n_neighbors <= sample count");
                }
                let neighbors = match x {
                    Features::Dense(a) => {
                        Neighborhood::Dense(NearestNeighbors::new().with_n_neighbors(k).fit(a)?)
                    }
                    Features::Sparse(a) => Neighborhood::Sparse(a.clone()),
                };
                let ids = neighbors.indices(x, k)?;
                let scale = soft.then(|| {
                    // scipy's directed graph Laplacian uses in-degree, not k.
                    let mut degree = Vector::zeros(n);
                    for ((i, _), &j) in ids.indexed_iter() {
                        if i != j {
                            degree[j] += 1.;
                        }
                    }
                    degree.mapv(reciprocal_root)
                });
                Ok((Self::Knn(ids, scale), Training::Neighbors(neighbors, k)))
            }
        }
    }

    fn apply(&self, labels: &Matrix, out: &mut Matrix) {
        match self {
            Self::Dense(a) => {
                out.axis_chunks_iter_mut(Axis(0), 128)
                    .into_par_iter()
                    .enumerate()
                    .for_each(|(block, mut z)| {
                        let start = block * 128;
                        let rows = a.slice(ndarray::s![start..start + z.nrows(), ..]);
                        ndarray::linalg::general_mat_mul(1., &rows, labels, 0., &mut z);
                    });
            }
            Self::Knn(ids, scale) => {
                out.axis_iter_mut(Axis(0))
                    .into_par_iter()
                    .with_min_len(128)
                    .enumerate()
                    .for_each(|(i, mut row)| {
                        row.fill(0.);
                        for &j in ids.row(i) {
                            if let Some(inv) = scale {
                                if i != j {
                                    row.scaled_add(inv[i] * inv[j], &labels.row(j));
                                }
                            } else {
                                row += &labels.row(j);
                            }
                        }
                    });
            }
        }
    }
}

fn normalize(a: &mut Matrix) {
    for mut row in a.rows_mut() {
        let total = row.sum();
        if total > 0. {
            row /= total;
        }
    }
}

pub struct LabelModel {
    training: Training,
    classes: Vec<usize>,
    distributions: Matrix,
    pub n_iter: usize,
    pub converged: bool,
}

fn fit(
    x: Features<'_>,
    y: &Labels,
    kernel: Affinity,
    alpha: Option<f64>,
    max_iter: usize,
    tol: f64,
) -> Result<LabelModel> {
    if y.len() != x.shape().0
        || max_iter == 0
        || !tol.is_finite()
        || tol < 0.
        || alpha.is_some_and(|a| !(a > 0. && a < 1.))
    {
        return Err(
            "require matching labels, positive iterations, finite tolerance and 0 < alpha < 1",
        );
    }
    let classes = known_classes(y)?;
    let seeds: Vec<_> = y
        .iter()
        .enumerate()
        .filter_map(|(i, v)| classes.binary_search(v).ok().map(|j| (i, j)))
        .collect();
    let (graph, training) = Graph::build(x, kernel, alpha.is_some())?;
    let mut labels = Matrix::zeros((y.len(), classes.len()));
    for &ij in &seeds {
        labels[ij] = 1.;
    }
    let mut previous = Matrix::zeros(labels.dim());
    let mut n_iter = 0;
    while n_iter < max_iter {
        let delta: f64 = labels
            .iter()
            .zip(&previous)
            .map(|(a, b)| (a - b).abs())
            .sum();
        if delta < tol {
            break;
        }
        std::mem::swap(&mut previous, &mut labels);
        graph.apply(&previous, &mut labels);
        if let Some(a) = alpha {
            labels *= a;
            for &ij in &seeds {
                labels[ij] += 1. - a;
            }
        } else {
            // The row normalization cancels the common 1/k in a k-NN row.
            normalize(&mut labels);
            for &(i, j) in &seeds {
                labels.row_mut(i).fill(0.);
                labels[[i, j]] = 1.;
            }
        }
        n_iter += 1;
    }
    normalize(&mut labels);
    check(&labels, classes.len())?;
    Ok(LabelModel {
        training,
        classes,
        distributions: labels,
        n_iter,
        converged: n_iter < max_iter,
    })
}

impl LabelModel {
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }
    /// An unseeded, unreachable component has all-zero rows.
    pub fn label_distributions(&self) -> &Matrix {
        &self.distributions
    }
    pub fn transduction(&self) -> Labels {
        self.distributions
            .map_axis(Axis(1), |row| self.classes[argmax(row)])
    }
    /// A new query with no contributing labeled mass has undefined (NaN) probabilities.
    pub fn predict_proba<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let x = x.into();
        let mut p = match &self.training {
            Training::Radial(kernel, basis) => kernel.project(x, basis, &self.distributions)?,
            Training::Neighbors(index, k) => {
                let ids = index.indices(x, *k)?;
                let mut out = Matrix::zeros((x.shape().0, self.classes.len()));
                Graph::Knn(ids, None).apply(&self.distributions, &mut out);
                out
            }
        };
        for mut row in p.rows_mut() {
            let total = row.sum();
            row /= total;
        }
        Ok(p)
    }
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Labels> {
        Ok(self
            .predict_proba(x)?
            .map_axis(Axis(1), |row| self.classes[argmax(row)]))
    }
}
