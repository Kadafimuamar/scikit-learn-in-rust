//! Stochastic neighbor embedding with exact or Barnes-Hut repulsion.
mod tree;
use super::DistanceMetric;
use crate::{
    Matrix, Result, check,
    cluster::Distances,
    csr::{CsrMatrix, Features},
    decomposition::PCA,
    mt19937::Mt19937,
    neighbors::Graph,
};
use rayon::prelude::*;
use tree::Tree;

#[cfg(test)]
mod checks;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TsneMethod {
    /// All conditional probabilities and repulsive pairs.
    Exact,
    /// Retain up to floor(3 perplexity + 1) neighbors. Angle zero evaluates
    /// the repulsive forces exactly while keeping sparse attraction.
    BarnesHut { angle: f64 },
}

#[derive(Clone, Debug, Default)]
pub enum TsneInit {
    #[default]
    Pca,
    Random,
    Coordinates(Matrix),
}

/// Visualize local neighborhoods with a Student-t map. A fitted embedding
/// describes the training rows only. Coordinates depend on initialization.
#[derive(Clone, Debug)]
pub struct TSNE {
    pub n_components: usize,
    pub perplexity: f64,
    pub early_exaggeration: f64,
    /// `None` chooses max(50, samples / (4 × early_exaggeration)).
    pub learning_rate: Option<f64>,
    pub max_iter: usize,
    pub n_iter_without_progress: usize,
    pub min_grad_norm: f64,
    pub metric: DistanceMetric,
    pub init: TsneInit,
    pub seed: u32,
    pub method: TsneMethod,
}

impl Default for TSNE {
    fn default() -> Self {
        Self {
            n_components: 2,
            perplexity: 30.,
            early_exaggeration: 12.,
            learning_rate: None,
            max_iter: 1000,
            n_iter_without_progress: 300,
            min_grad_norm: 1e-7,
            metric: DistanceMetric::Euclidean,
            init: TsneInit::Pca,
            seed: 0,
            method: TsneMethod::BarnesHut { angle: 0.5 },
        }
    }
}

#[derive(Debug)]
pub struct TsneMap {
    pub embedding: Matrix,
    pub learning_rate: f64,
    pub iterations: usize,
    /// KL(P || Q) at the returned coordinates, without exaggeration.
    pub kl_divergence: f64,
}

// Tune one precision to the requested entropy. Subtracting the smallest
// squared distance leaves the distribution unchanged and prevents underflow
// of the entire row (including when several distances tie for the minimum).
fn conditional(edges: &mut [(usize, f64)], target: f64, work: &mut Vec<f64>) -> Result<()> {
    work.clear();
    let min = edges[0].1;
    for &(_, d) in edges.iter() {
        let diff = (d - min) * (d + min);
        if !diff.is_finite() {
            return Err("pairwise variance overflow; rescale X");
        }
        work.push(diff);
    }
    let (mut beta, mut lo, mut hi) = (1., 0., f64::INFINITY);
    for _ in 0..100 {
        let mut sum = 0.;
        let mut moment = 0.;
        for ((_, p), &d) in edges.iter_mut().zip(work.iter()) {
            *p = (-beta * d).exp();
            sum += *p;
            moment += d * *p;
        }
        for (_, p) in edges.iter_mut() {
            *p /= sum;
        }
        let delta = sum.ln() + beta * (moment / sum) - target;
        if delta.abs() <= 1e-5 {
            break;
        }
        if delta > 0. {
            lo = beta;
            beta = if hi.is_infinite() {
                2. * beta
            } else {
                0.5 * (beta + hi)
            };
        } else {
            hi = beta;
            beta = 0.5 * (beta + lo);
        }
    }
    Ok(())
}

fn symmetrize(mut graph: Graph) -> Result<CsrMatrix> {
    let n = graph.len();
    let k = graph[0].len();
    for i in 0..n {
        for e in 0..k {
            let (j, p) = graph[i][e];
            if p > 0. {
                graph[j].push((i, p));
            }
        }
    }
    let (mut offsets, mut indices, mut data) = (
        vec![0],
        Vec::with_capacity(n * k),
        Vec::with_capacity(n * k),
    );
    for mut row in graph {
        row.sort_unstable_by_key(|e| e.0);
        for group in row.chunk_by(|a, b| a.0 == b.0) {
            let p = group.iter().map(|e| e.1).sum::<f64>() / (2. * n as f64);
            if p > 0. {
                indices.push(group[0].0);
                data.push(p);
            }
        }
        offsets.push(indices.len());
    }
    CsrMatrix::new((n, n), offsets, indices, data)
}

impl TSNE {
    pub fn new(n_components: usize) -> Self {
        Self {
            n_components,
            ..Self::default()
        }
    }

    /// Symmetric training affinities with zero diagonal and unit total mass.
    pub fn joint_probabilities<'a>(&self, x: impl Into<Features<'a>>) -> Result<CsrMatrix> {
        let d = Distances::new(x.into(), self.metric)?;
        let n = d.len();
        if n < 2 || !(self.perplexity > 0. && self.perplexity < n as f64) {
            return Err("expected 0 < perplexity < n_samples");
        }
        let k = match self.method {
            TsneMethod::Exact => n - 1,
            TsneMethod::BarnesHut { .. } => ((3. * self.perplexity + 1.) as usize).min(n - 1),
        };
        let mut graph = d.graph(k, f64::INFINITY)?;
        let entropy = self.perplexity.ln();
        graph
            .par_iter_mut()
            .try_for_each_init(Vec::new, |work, row| conditional(row, entropy, work))?;
        symmetrize(graph)
    }

    fn initial(&self, x: Features<'_>) -> Result<Matrix> {
        let (n, k) = (x.shape().0, self.n_components);
        match &self.init {
            TsneInit::Coordinates(z) => {
                check(z, k)?;
                if z.nrows() != n {
                    return Err("expected one initial position per training row");
                }
                return Ok(z.as_standard_layout().to_owned());
            }
            TsneInit::Pca => {
                if self.metric == DistanceMetric::Precomputed {
                    return Err("use random or explicit initialization with precomputed distances");
                }
                let mut z = PCA::new(k)
                    .with_seed(self.seed)
                    .fit_matrix(x)?
                    .transform(x)?;
                let scale = z.column(0).std(0.);
                if scale >= 1e-12 {
                    z *= 1e-4 / scale;
                    return Ok(z.as_standard_layout().to_owned());
                }
            }
            TsneInit::Random => {}
        }
        let mut rng = Mt19937::new(self.seed);
        Ok(Matrix::from_shape_fn((n, k), |_| 1e-4 * rng.normal()))
    }

    pub fn fit_transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        Ok(self.fit(x)?.embedding)
    }
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<TsneMap> {
        let x = x.into();
        let (n, dim) = (x.shape().0, self.n_components);
        let learning_rate = self
            .learning_rate
            .unwrap_or_else(|| (n as f64 / (4. * self.early_exaggeration)).max(50.));
        if dim == 0
            || dim > n
            || self.max_iter < 250
            || !learning_rate.is_finite()
            || learning_rate <= 0.
            || !self.early_exaggeration.is_finite()
            || self.early_exaggeration < 1.
            || !self.min_grad_norm.is_finite()
            || self.min_grad_norm < 0.
        {
            return Err(
                "invalid t-SNE dimensions or optimizer options; need at least 250 iterations",
            );
        }
        let angle = match self.method {
            TsneMethod::Exact => 0.,
            TsneMethod::BarnesHut { angle } if dim <= 3 && (0. ..=1.).contains(&angle) => angle,
            _ => return Err("Barnes-Hut requires 1..=3 dimensions and angle in [0,1]"),
        };
        let mut embedding = self.initial(x)?;
        let p = self.joint_probabilities(x)?;
        let z = embedding.as_slice_mut().unwrap();
        let mut forces = Forces::new(&p, dim, angle);
        let mut velocity = vec![0.; z.len()];
        let mut gain = vec![1_f64; z.len()];
        let mut iterations = 0;
        for (end, momentum, boost, patience) in [
            (250, 0.5, self.early_exaggeration, 250),
            (self.max_iter, 0.8, 1., self.n_iter_without_progress),
        ] {
            velocity.fill(0.);
            gain.fill(1.);
            let (mut best, mut last) = (f64::INFINITY, iterations);
            while iterations < end {
                iterations += 1;
                let inspect = iterations % 50 == 0;
                let loss = forces.gradient(z, boost, inspect)?;
                let mut norm = 0.;
                for (i, &g) in forces.grad.iter().enumerate() {
                    gain[i] = if velocity[i] * g < 0. {
                        gain[i] + 0.2
                    } else {
                        (gain[i] * 0.8).max(0.01)
                    };
                    let step = g * gain[i];
                    velocity[i] = momentum * velocity[i] - learning_rate * step;
                    z[i] += velocity[i];
                    norm += step * step;
                }
                if !norm.is_finite() {
                    return Err("t-SNE optimizer diverged; reduce learning rate");
                }
                if inspect {
                    if loss < best {
                        best = loss;
                        last = iterations;
                    }
                    if iterations - last > patience || norm.sqrt() <= self.min_grad_norm {
                        break;
                    }
                }
            }
        }
        let kl_divergence = forces.gradient(z, 1., true)?;
        Ok(TsneMap {
            embedding,
            iterations,
            learning_rate,
            kl_divergence,
        })
    }
}

fn squared(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| (a - b) * (a - b)).sum()
}

// Return the Student kernel and its logarithmic derivative factor.
fn student(d2: f64, df: f64) -> (f64, f64) {
    let u = df / (df + d2);
    (if df == 1. { u } else { u.powf((df + 1.) * 0.5) }, u)
}

fn repel(x: &[f64], y: &[f64], grad: &mut [f64], df: f64, d2: f64, mass: f64) -> f64 {
    let (w, u) = student(d2, df);
    for ((g, a), b) in grad.iter_mut().zip(x).zip(y) {
        *g += mass * w * u * (a - b);
    }
    mass * w
}

struct Forces<'a> {
    p: &'a CsrMatrix,
    dim: usize,
    angle: f64,
    grad: Vec<f64>,
    negative: Vec<f64>,
    terms: Vec<(f64, f64)>,
}

impl<'a> Forces<'a> {
    fn new(p: &'a CsrMatrix, dim: usize, angle: f64) -> Self {
        let n = p.shape().0;
        Self {
            p,
            dim,
            angle,
            grad: vec![0.; n * dim],
            negative: vec![0.; n * dim],
            terms: vec![(0., 0.); n],
        }
    }
    fn gradient(&mut self, z: &[f64], boost: f64, inspect: bool) -> Result<f64> {
        let dim = self.dim;
        let df = (dim - 1).max(1) as f64;
        let tree = (self.angle > 0.).then(|| Tree::build(z, dim, self.angle));
        self.grad
            .par_chunks_mut(dim)
            .zip(self.negative.par_chunks_mut(dim))
            .zip(&mut self.terms)
            .enumerate()
            .with_min_len(64)
            .for_each(|(i, ((pos, neg), term))| {
                let row = &z[i * dim..][..dim];
                pos.fill(0.);
                neg.fill(0.);
                let mut loss = 0.;
                for (j, p) in self.p.row(i) {
                    let other = &z[j * dim..][..dim];
                    let (w, u) = student(squared(row, other), df);
                    for b in 0..dim {
                        pos[b] += p * u * (row[b] - other[b]);
                    }
                    if inspect {
                        loss += p * (p / w).ln();
                    }
                }
                let norm = if let Some(tree) = &tree {
                    tree.force(z, i, neg, df)
                } else {
                    z.chunks_exact(dim)
                        .enumerate()
                        .filter(|&(j, _)| i != j)
                        .map(|(_, other)| repel(row, other, neg, df, squared(row, other), 1.))
                        .sum()
                };
                *term = (norm, loss);
            });
        // Sum in sample order, independent of worker count.
        let norm = self.terms.iter().map(|t| t.0).sum::<f64>();
        if !norm.is_finite() || norm <= 0. {
            return Err("invalid t-SNE normalization");
        }
        let factor = 2. * (df + 1.) / df;
        for (v, b) in self.grad.iter_mut().zip(&self.negative) {
            *v = factor * (boost * *v - b / norm);
        }
        let loss = if inspect {
            self.terms.iter().map(|t| t.1).sum::<f64>() + norm.ln()
        } else {
            0.
        };
        if !loss.is_finite() {
            return Err("nonfinite t-SNE loss");
        }
        Ok(loss)
    }
}
