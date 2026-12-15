//! Exact Euclidean search, Gaussian kernel density and supervised distance learning.
use crate::{Axis, Labels, Matrix, Result, Vector, check, classes, distance2};
use rayon::prelude::*;

mod exact;
mod outlier;
mod search;
pub(crate) use exact::weighted;
pub use exact::{
    FittedKNeighborsClassifier, FittedKNeighborsRegressor, FittedRadiusNeighborsClassifier,
    FittedRadiusNeighborsRegressor, KNeighborsClassifier, KNeighborsRegressor,
    RadiusNeighborsClassifier, RadiusNeighborsRegressor, Weights,
};
pub use outlier::{FittedLocalOutlierFactor, LocalOutlierFactor};
pub use search::{Index, NearestNeighbors};
pub(crate) use search::{finish_neighbors, push_neighbor};

/// The optional backend retains its KD-tree, ball-tree and generic estimators.
#[cfg(feature = "full")]
pub use ferrolearn_neighbors::{self as backend, balltree, kdtree};

/// Classify by Euclidean distance to the class means, with uniform priors.
/// Storage after fitting is independent of the number of training rows.
pub struct NearestCentroid {
    labels: Vec<usize>,
    index: Index,
}

impl NearestCentroid {
    pub fn fit(x: &Matrix, y: &Labels) -> Result<Self> {
        let labels = classes(x, y)?;
        if labels.len() < 2 {
            return Err("nearest centroid needs at least two classes");
        }
        let mut centers = Matrix::zeros((labels.len(), x.ncols()));
        let mut counts = vec![0usize; labels.len()];
        for (row, label) in x.rows().into_iter().zip(y) {
            let i = labels.binary_search(label).unwrap();
            counts[i] += 1;
            let mut center = centers.row_mut(i);
            for (mean, &v) in center.iter_mut().zip(row) {
                *mean += (v - *mean) / counts[i] as f64;
            }
        }
        check(&centers, x.ncols())?;
        Ok(Self {
            labels,
            index: Index::knn(centers, 1)?,
        })
    }

    pub fn classes(&self) -> &[usize] {
        &self.labels
    }
    pub fn centroids(&self) -> &Matrix {
        &self.index.train
    }

    /// A tie goes to the smallest class ID.
    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        self.index
            .map_neighbors(x, |edges| self.labels[edges[0].0])
            .map(Labels::from_vec)
    }
}

/// Sparse distance graph, one list of (training index, distance) per query.
pub type Graph = Vec<Vec<(usize, f64)>>;

pub struct KNeighborsTransformer(pub usize);
pub struct RadiusNeighborsTransformer(pub f64);

impl KNeighborsTransformer {
    pub fn fit(&self, x: &Matrix) -> Result<Index> {
        check(x, x.ncols())?;
        Index::knn(x.clone(), self.0)
    }
}

impl RadiusNeighborsTransformer {
    pub fn fit(&self, x: &Matrix) -> Result<Index> {
        check(x, x.ncols())?;
        Index::radius(x.clone(), self.0)
    }
}

pub struct KernelDensity {
    train: Matrix,
    bandwidth: f64,
}

impl KernelDensity {
    pub fn fit(x: &Matrix, bandwidth: f64) -> Result<Self> {
        Self::fit_owned(x.clone(), bandwidth)
    }

    pub fn fit_owned(x: Matrix, bandwidth: f64) -> Result<Self> {
        check(&x, x.ncols())?;
        if !bandwidth.is_finite() || bandwidth <= 0. {
            return Err("invalid bandwidth");
        }
        Ok(Self {
            train: x,
            bandwidth,
        })
    }

    /// Gaussian log density using a running log-sum-exp accumulator.
    pub fn score_samples(&self, x: &Matrix) -> Result<Vector> {
        check(x, self.train.ncols())?;
        let log_norm = (self.train.nrows() as f64).ln()
            + x.ncols() as f64 * (self.bandwidth.ln() + 0.5 * std::f64::consts::TAU.ln());
        let values: Vec<_> = x
            .axis_iter(Axis(0))
            .into_par_iter()
            .map(|query| {
                let mut max = f64::NEG_INFINITY;
                let mut sum = 0.;
                for row in self.train.rows() {
                    let log = -0.5 * distance2(query, row) / self.bandwidth / self.bandwidth;
                    if log > max {
                        sum = sum * (max - log).exp() + 1.;
                        max = log;
                    } else if log.is_finite() {
                        sum += (log - max).exp();
                    }
                }
                max + sum.ln() - log_norm
            })
            .collect();
        Ok(Vector::from_vec(values))
    }
}

/// Learn a linear embedding maximizing leave-one-out stochastic neighbor accuracy.
/// For n rows projected onto r axes, evaluating the pairwise probabilities
/// takes O(n²r) work but only O(nr) additional space.
pub struct NeighborhoodComponentsAnalysis {
    pub n_components: usize,
    pub max_iter: usize,
}

pub struct Projection {
    pub components: Matrix,
    pub n_iter: usize,
    /// Sum of probabilities of a correct stochastic leave-one-out prediction.
    pub objective: f64,
    pub gradient_norm: f64,
}
impl Projection {
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.components.ncols())?;
        Ok(x.dot(&self.components.t()))
    }
}

// Keep just the shift, normalizer and hit probability for each row. Recompute
// both directed probabilities when forming each row of the embedding gradient.
fn objective(x: &Matrix, y: &Labels, params: &[f64], gradient: &mut [f64]) -> f64 {
    let shape = (params.len() / x.ncols(), x.ncols());
    let a = ndarray::ArrayView2::from_shape(shape, params).unwrap();
    let z = x.dot(&a.t());
    let stats: Vec<_> = z
        .axis_iter(Axis(0))
        .into_par_iter()
        .with_min_len(32)
        .enumerate()
        .map(|(i, zi)| {
            let (mut min, mut sum, mut hits) = (f64::INFINITY, 0., 0.);
            for (j, zj) in z.rows().into_iter().enumerate() {
                if i == j {
                    continue;
                }
                let d = distance2(zi, zj);
                if d < min {
                    let scale = (d - min).exp();
                    sum *= scale;
                    hits *= scale;
                    min = d;
                }
                let weight = (min - d).exp();
                sum += weight;
                if y[i] == y[j] {
                    hits += weight;
                }
            }
            (min, 1. / sum, hits / sum)
        })
        .collect();
    let mut dz = Matrix::zeros(z.dim());
    dz.axis_iter_mut(Axis(0))
        .into_par_iter()
        .with_min_len(32)
        .enumerate()
        .for_each(|(i, mut row)| {
            let zi = z.row(i);
            for (j, zj) in z.rows().into_iter().enumerate() {
                if i == j {
                    continue;
                }
                let d = distance2(zi, zj);
                let same = f64::from(y[i] == y[j]);
                let contribution =
                    |(min, inv, hit): (f64, f64, f64)| (min - d).exp() * inv * (same - hit);
                let factor = 2. * (contribution(stats[i]) + contribution(stats[j]));
                for ((g, &a), &b) in row.iter_mut().zip(zi).zip(zj) {
                    *g += factor * (a - b);
                }
            }
        });
    let da = dz.t().dot(x);
    for (g, &v) in gradient.iter_mut().zip(&da) {
        *g = v;
    }
    -stats.iter().map(|s| s.2).sum::<f64>()
}

impl NeighborhoodComponentsAnalysis {
    pub fn fit(&self, x: &Matrix, y: &Labels) -> Result<Projection> {
        if self.n_components > x.ncols() {
            return Err("too many components");
        }
        let a = Matrix::from_shape_fn((self.n_components, x.ncols()), |(i, j)| f64::from(i == j));
        self.fit_initialized(x, y, &a, 1e-5)
    }
    pub fn fit_initialized(
        &self,
        x: &Matrix,
        y: &Labels,
        init: &Matrix,
        tol: f64,
    ) -> Result<Projection> {
        check(x, x.ncols())?;
        check(init, x.ncols())?;
        if x.nrows() < 2
            || x.nrows() != y.len()
            || self.n_components != init.nrows()
            || self.n_components > x.ncols()
            || self.max_iter == 0
            || !tol.is_finite()
            || tol < 0.
        {
            return Err("invalid NCA dimensions or optimizer settings");
        }
        let fit = crate::lbfgs::minimize(
            init.iter().copied().collect(),
            self.max_iter,
            tol,
            |params, gradient| objective(x, y, params, gradient),
        )?;
        Ok(Projection {
            components: Matrix::from_shape_vec(init.dim(), fit.params).unwrap(),
            n_iter: fit.iterations,
            gradient_norm: fit.gradient_norm,
            objective: -fit.loss,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array;

    #[test]
    fn symmetric_gradient_matches_central_differences() {
        let x = array![
            [1., 0., 0.5],
            [0., 1., 2.],
            [0.1, 0.4, -1.],
            [1., 1., 0.],
            [0.3, 0.2, 0.]
        ];
        let y = array![1, 2, 1, 2, 2];
        let mut a = [0.4, 0.2, -0.3, 0.7, -1., 0.5];
        let mut g = [0.; 6];
        objective(&x, &y, &a, &mut g);
        for i in 0..a.len() {
            let old = a[i];
            a[i] = old + 1e-6;
            let high = objective(&x, &y, &a, &mut [0.; 6]);
            a[i] = old - 1e-6;
            let low = objective(&x, &y, &a, &mut [0.; 6]);
            a[i] = old;
            assert!(((high - low) / 2e-6 - g[i]).abs() < 1e-8);
        }
    }
}
