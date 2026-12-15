use crate::{Array1, Axis, Matrix, Result, Vector, check, euclidean};
use rayon::prelude::*;

/// Exact, inclusive-radius Euclidean DBSCAN. The query itself counts toward
/// `min_samples`. Uses O(n) auxiliary memory excluding input and fitted output;
/// worst-case distance work remains quadratic.
#[derive(Clone, Copy, Debug)]
pub struct DBSCAN {
    pub eps: f64,
    pub min_samples: usize,
}

pub struct DensityClusters {
    /// Contiguous zero-based cluster IDs, or -1 for noise.
    pub labels: Array1<isize>,
    pub core_sample_indices: Vec<usize>,
    pub components: Matrix,
    pub n_clusters: usize,
}

impl DBSCAN {
    pub fn new(eps: f64) -> Self {
        Self {
            eps,
            min_samples: 5,
        }
    }
    pub fn with_min_samples(mut self, n: usize) -> Self {
        self.min_samples = n;
        self
    }
    pub fn fit(&self, x: &Matrix) -> Result<DensityClusters> {
        self.cluster(x, None)
    }
    pub fn fit_predict(&self, x: &Matrix) -> Result<Array1<isize>> {
        Ok(self.fit(x)?.labels)
    }

    /// Count neighborhood mass instead of rows. Negative weights may inhibit
    /// nearby points from becoming core samples.
    pub fn fit_with_sample_weight(&self, x: &Matrix, weights: &Vector) -> Result<DensityClusters> {
        if x.nrows() != weights.len() || weights.iter().any(|v| !v.is_finite()) {
            return Err("expected one finite sample weight per row");
        }
        if weights.iter().all(|v| *v == 0.) {
            return Err("sample weights must not all be zero");
        }
        self.cluster(x, Some(weights))
    }

    fn cluster(&self, x: &Matrix, weights: Option<&Vector>) -> Result<DensityClusters> {
        check(x, x.ncols())?;
        if !self.eps.is_finite() || self.eps <= 0. || self.min_samples == 0 {
            return Err("eps and min_samples must be positive");
        }
        let n = x.nrows();
        // Project onto the widest coordinate. Any true neighbor lies within
        // this one-dimensional window, even for duplicate or boundary points.
        let axis = x
            .columns()
            .into_iter()
            .enumerate()
            .map(|(j, col)| {
                let lo = col.iter().copied().fold(f64::INFINITY, f64::min);
                let hi = col.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                (j, hi - lo)
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap()
            .0;
        let key = x.column(axis);
        let mut order: Vec<_> = (0..n).collect();
        order.sort_unstable_by(|&a, &b| key[a].total_cmp(&key[b]).then(a.cmp(&b)));
        let candidates = |i: usize| {
            let lo = order.partition_point(|&j| key[j] - key[i] < -self.eps);
            let hi = order.partition_point(|&j| key[j] - key[i] <= self.eps);
            order[lo..hi].iter().copied()
        };
        let within = |i: usize, j: usize| {
            i == j || x.ncols() == 1 || euclidean(x.row(i), x.row(j)) <= self.eps
        };
        let core: Vec<bool> = (0..n)
            .into_par_iter()
            .map(|i| {
                let mut neighbors = candidates(i).filter(|&j| within(i, j));
                if let Some(w) = weights {
                    let mass = neighbors.map(|j| w[j]).sum::<f64>();
                    if !mass.is_finite() {
                        return Err("neighborhood weight overflow");
                    }
                    Ok(mass >= self.min_samples as f64)
                } else {
                    Ok(neighbors.nth(self.min_samples - 1).is_some())
                }
            })
            .collect::<Result<_>>()?;
        let core_sample_indices: Vec<_> = (0..n).filter(|&i| core[i]).collect();
        let mut labels = Array1::from_elem(n, -1_isize);
        let mut stack = Vec::new();
        let mut n_clusters = 0;
        let mut remaining = n;
        // Assign on discovery so each core row enters the stack at most once.
        // A shared border belongs to the first component in training-row order.
        for &root in &core_sample_indices {
            if labels[root] >= 0 {
                continue;
            }
            let label = n_clusters as isize;
            n_clusters += 1;
            labels[root] = label;
            remaining -= 1;
            stack.push(root);
            while let Some(i) = stack.pop() {
                if remaining == 0 {
                    break;
                }
                for j in candidates(i) {
                    if labels[j] != -1 || !within(i, j) {
                        continue;
                    }
                    labels[j] = label;
                    remaining -= 1;
                    if core[j] {
                        stack.push(j);
                    }
                }
            }
        }
        let components = x.select(Axis(0), &core_sample_indices);
        Ok(DensityClusters {
            labels,
            core_sample_indices,
            components,
            n_clusters,
        })
    }
}
