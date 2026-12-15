//! Validated distances on borrowed feature rows. A cosine query reuses the
//! norms; paired sparse rows traverse only the union of their supports.
use crate::{
    Result, Vector,
    csr::Features,
    metrics::pairwise::{row_distance, sum},
    neighbors::{Graph, Index, NearestNeighbors, finish_neighbors, push_neighbor},
};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum DistanceMetric {
    #[default]
    Euclidean,
    Manhattan,
    Minkowski(f64),
    Cosine,
    /// Dense symmetric matrix of nonnegative distances with zero diagonal.
    Precomputed,
}

pub(crate) struct Distances<'a> {
    x: Features<'a>,
    metric: DistanceMetric,
    norms: Vec<f64>,
}

impl<'a> Distances<'a> {
    pub fn new(x: Features<'a>, metric: DistanceMetric) -> Result<Self> {
        x.validate(|_| true)?;
        if let DistanceMetric::Minkowski(p) = metric
            && (!p.is_finite() || p < 1.)
        {
            return Err("Minkowski p must be finite and at least one");
        }
        let n = x.shape().0;
        let mut norms = vec![];
        if metric == DistanceMetric::Precomputed {
            let Features::Dense(a) = x else {
                return Err("expected dense precomputed distances");
            };
            if a.ncols() != n
                || (0..n).any(|i| {
                    a[[i, i]] != 0.
                        || (0..i).any(|j| {
                            let (u, v) = (a[[i, j]], a[[j, i]]);
                            u < 0. || v < 0. || (u - v).abs() > 1e-10 * u.max(v).max(1.)
                        })
                })
            {
                return Err("expected square symmetric nonnegative distances with zero diagonal");
            }
        } else if metric == DistanceMetric::Cosine {
            for i in 0..n {
                let mut norm = 0_f64;
                x.visit(i, |_, v| norm = norm.hypot(v));
                if norm == 0. || !norm.is_finite() {
                    return Err("cosine distance requires nonzero finite row norms");
                }
                norms.push(norm);
            }
        }
        Ok(Self { x, metric, norms })
    }
    pub fn len(&self) -> usize {
        self.x.shape().0
    }
    pub fn get(&self, i: usize, j: usize) -> Result<f64> {
        if i == j {
            return Ok(0.);
        }
        if let (DistanceMetric::Precomputed, Features::Dense(x)) = (self.metric, self.x) {
            return Ok(x[[i.min(j), i.max(j)]]);
        }
        self.cross(i, self, j)
    }

    // Both sets must already be validated with the same feature metric and width.
    pub(crate) fn cross(&self, i: usize, other: &Distances<'_>, j: usize) -> Result<f64> {
        let (x, y) = (self.x, other.x);
        let d = match self.metric {
            DistanceMetric::Precomputed => return Err("expected features for cross distances"),
            DistanceMetric::Euclidean | DistanceMetric::Minkowski(2.) => row_distance(x, i, y, j),
            DistanceMetric::Manhattan => sum(x, i, y, j, |a, b| (a - b).abs()),
            DistanceMetric::Minkowski(p) => {
                sum(x, i, y, j, |a, b| (a - b).abs().powf(p)).powf(1. / p)
            }
            DistanceMetric::Cosine => (1.
                - sum(x, i, y, j, |a, b| {
                    (a / self.norms[i]) * (b / other.norms[j])
                }))
            .clamp(0., 2.),
        };
        if !d.is_finite() {
            return Err("distance overflow; rescale X");
        }
        Ok(d)
    }

    /// Directed neighbor rows excluding self, even in the presence of duplicates.
    pub(crate) fn graph(&self, k: usize, limit: f64) -> Result<Graph> {
        if k == 0 || k >= self.len() {
            return Err("expected 1 <= n_neighbors < n_samples");
        }
        let (mut graph, _) = self.map_neighbors(k + 1, limit, |row| row.to_vec())?;
        for (i, row) in graph.iter_mut().enumerate() {
            row.retain(|&(j, _)| j != i);
            row.truncate(k);
        }
        Ok(graph)
    }

    /// Distance to the k-th row, including the query itself. For narrow
    /// Euclidean data, keep the index for subsequent radius searches.
    pub fn core(&self, k: usize, limit: f64) -> Result<(Vector, Option<Index>)> {
        let (values, index) = self.map_neighbors(k, limit, |edges| {
            edges.get(k - 1).map_or(f64::INFINITY, |e| e.1)
        })?;
        Ok((Vector::from_vec(values), index))
    }

    fn map_neighbors<T: Send + Default>(
        &self,
        k: usize,
        limit: f64,
        f: impl Fn(&[(usize, f64)]) -> T + Sync,
    ) -> Result<(Vec<T>, Option<Index>)> {
        let n = self.len();
        if !(1..=n).contains(&k) || limit.is_nan() || limit < 0. {
            return Err("expected 1..=n_samples neighbors and nonnegative search radius");
        }
        if let (DistanceMetric::Euclidean, Features::Dense(x)) = (self.metric, self.x)
            && x.ncols() <= 12
            && n > 64
        {
            let index = NearestNeighbors::new().fit(x)?;
            let values = index.map(Some(x), (k, limit), |edges| Ok(f(edges)))?;
            return Ok((values, Some(index)));
        }
        let values = (0..n)
            .into_par_iter()
            .map_init(Vec::new, |edges, i| {
                edges.clear();
                let mut cutoff = limit;
                for j in 0..n {
                    let d = self.get(i, j)?;
                    if d <= cutoff
                        && let Some(next) = push_neighbor(edges, (j, d), k)
                    {
                        cutoff = next;
                    }
                }
                finish_neighbors(edges, k);
                Ok(f(edges))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((values, None))
    }
}

pub(crate) fn nearest_rows(x: Features<'_>, metric: DistanceMetric, k: usize) -> Result<Graph> {
    Ok(Distances::new(x, metric)?
        .map_neighbors(k, f64::INFINITY, |row| row.to_vec())?
        .0)
}
