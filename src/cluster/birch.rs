//! BIRCH inserts rows into a height-balanced clustering-feature tree. Store
//! centered scatter rather than subtracting two large uncentered moments.
use super::{
    AgglomerativeClustering,
    centroid::{nearest_labels, transform},
};
use crate::{Labels, Matrix, Result, Vector, csr::Features, distance2};
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
pub struct Birch {
    /// Maximum root-mean-square radius after absorbing a row.
    pub threshold: f64,
    /// Maximum number of entries in a node before a farthest-pair split.
    pub branching_factor: usize,
    /// Ward clustering on the leaf centers. `None` skips this stage.
    pub n_clusters: Option<usize>,
    pub compute_labels: bool,
}

impl Default for Birch {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            branching_factor: 50,
            n_clusters: Some(3),
            compute_labels: true,
        }
    }
}

#[derive(Clone)]
struct Entry {
    mean: Vector,
    n: usize,
    scatter: f64,
    child: Option<usize>,
}

impl Entry {
    fn row(x: &Vector) -> Self {
        Self {
            mean: x.clone(),
            n: 1,
            scatter: 0.,
            child: None,
        }
    }
    fn distance(&self, other: &Vector) -> f64 {
        distance2(self.mean.view(), other.view())
    }
    /// Parallel-axis theorem. Evaluate a leaf's trial radius before
    /// changing any statistics; internal entries accept every descendant.
    fn merge(&mut self, mean: &Vector, n: usize, scatter: f64, limit: f64) -> Result<bool> {
        let total = self.n + n;
        let fraction = n as f64 / total as f64;
        let next = self.scatter + scatter + self.distance(mean) * (self.n as f64 * fraction);
        if !next.is_finite() {
            return Err("BIRCH scatter overflow; rescale X");
        }
        if next / total as f64 > limit {
            return Ok(false);
        }
        for (v, &x) in self.mean.iter_mut().zip(mean) {
            *v += (x - *v) * fraction;
        }
        self.n = total;
        self.scatter = next;
        Ok(true)
    }
}

// A split replaces the child with two nodes using the parent's limits.
// Only a root split takes its limits from the latest batch.
#[derive(Clone, Copy)]
struct Limits {
    radius_squared: f64,
    capacity: usize,
}

impl From<Birch> for Limits {
    fn from(cfg: Birch) -> Self {
        Self {
            radius_squared: cfg.threshold.powi(2),
            capacity: cfg.branching_factor,
        }
    }
}

#[derive(Clone)]
struct Node {
    limits: Limits,
    entries: Vec<Entry>,
    // Node zero always remains the leftmost leaf. Leaf order is independent
    // of rebalancing at higher levels of the tree.
    next_leaf: Option<usize>,
}

impl Node {
    fn new(limits: Limits) -> Self {
        Self {
            limits,
            entries: Vec::new(),
            next_leaf: None,
        }
    }
}

#[derive(Clone)]
struct Tree {
    nodes: Vec<Arc<Node>>,
    root: usize,
    count: usize,
    width: usize,
}

impl Tree {
    fn summary(&self, id: usize) -> Result<Entry> {
        let (first, rest) = self.nodes[id].entries.split_first().unwrap();
        let mut parent = first.clone();
        parent.child = Some(id);
        for entry in rest {
            parent.merge(&entry.mean, entry.n, entry.scatter, f64::INFINITY)?;
        }
        Ok(parent)
    }
    fn split(&mut self, id: usize, limits: Limits) -> Result<[Entry; 2]> {
        let right = self.nodes.len();
        let node = Arc::make_mut(&mut self.nodes[id]);
        let rows = std::mem::take(&mut node.entries);
        let mut far = (0, 1, -1.);
        for (i, a) in rows.iter().enumerate() {
            for (j, b) in rows.iter().enumerate().skip(i + 1) {
                let d = a.distance(&b.mean);
                if d > far.2 {
                    far = (i, j, d);
                }
            }
        }
        if !far.2.is_finite() {
            return Err("BIRCH split overflow; rescale X");
        }
        node.limits = limits;
        let mut sibling = Node::new(limits);
        if rows[0].child.is_none() {
            sibling.next_leaf = node.next_leaf.replace(right);
        }
        let (a, b) = (&rows[far.0].mean, &rows[far.1].mean);
        let first: Vec<_> = rows
            .iter()
            .enumerate()
            .map(|(i, e)| i == far.0 || e.distance(a) < e.distance(b))
            .collect();
        for (entry, keep) in rows.into_iter().zip(first) {
            if keep {
                node.entries.push(entry);
            } else {
                sibling.entries.push(entry);
            }
        }
        self.nodes.push(Arc::new(sibling));
        Ok([self.summary(id)?, self.summary(right)?])
    }
    fn insert(&mut self, x: &Vector, cfg: &Birch, path: &mut Vec<(usize, usize)>) -> Result<()> {
        let mut id = self.root;
        path.clear();
        loop {
            let node = &self.nodes[id];
            if node.entries.is_empty() {
                Arc::make_mut(&mut self.nodes[id])
                    .entries
                    .push(Entry::row(x));
                return Ok(());
            }
            let mut best = (0, f64::INFINITY);
            for (i, entry) in node.entries.iter().enumerate() {
                let d = entry.distance(x);
                if d < best.1 {
                    best = (i, d);
                }
            }
            if !best.1.is_finite() {
                return Err("BIRCH distance overflow; rescale X");
            }
            if let Some(child) = node.entries[best.0].child {
                path.push((id, best.0));
                id = child;
            } else {
                let leaf = Arc::make_mut(&mut self.nodes[id]);
                if !leaf.entries[best.0].merge(x, 1, 0., leaf.limits.radius_squared)? {
                    leaf.entries.push(Entry::row(x));
                }
                break;
            }
        }
        // Propagate the new row or a split up the path. Only splitting the
        // root increases the depth, and it does so for every leaf.
        loop {
            if self.nodes[id].entries.len() > self.nodes[id].limits.capacity {
                let parent = path.pop();
                let limits = parent.map_or_else(|| (*cfg).into(), |(i, _)| self.nodes[i].limits);
                let [left, right] = self.split(id, limits)?;
                let Some((parent, j)) = parent else {
                    self.root = self.nodes.len();
                    self.nodes.push(Arc::new(Node {
                        entries: vec![left, right],
                        limits,
                        next_leaf: None,
                    }));
                    return Ok(());
                };
                let entries = &mut Arc::make_mut(&mut self.nodes[parent]).entries;
                entries[j] = left;
                entries.push(right);
                id = parent;
            } else {
                for &(parent, j) in path.iter().rev() {
                    Arc::make_mut(&mut self.nodes[parent]).entries[j].merge(
                        x,
                        1,
                        0.,
                        f64::INFINITY,
                    )?;
                }
                return Ok(());
            }
        }
    }
    fn entries(&self) -> impl Iterator<Item = &Entry> {
        std::iter::successors(Some(0), |&i| self.nodes[i].next_leaf)
            .flat_map(|i| &self.nodes[i].entries)
    }
    fn append(mut self, x: Features<'_>, cfg: Birch) -> Result<BirchClusters> {
        if cfg.threshold <= 0. || !cfg.threshold.is_finite() || cfg.branching_factor < 2 {
            return Err("expected positive threshold and branching_factor >= 2");
        }
        x.validate(|_| true)?;
        let (n, p) = x.shape();
        if p != self.width {
            return Err("feature count mismatch");
        }
        if cfg.n_clusters == Some(0) {
            return Err("expected positive cluster count");
        }
        self.count = self.count.checked_add(n).ok_or("sample count overflow")?;
        let mut path = vec![];
        let mut row = Vector::zeros(p);
        for i in 0..n {
            if matches!(x, Features::Sparse(_)) {
                row.fill(0.);
            }
            x.visit(i, |j, v| row[j] = v);
            self.insert(&row, &cfg, &mut path)?;
        }
        let mut centers = Matrix::zeros((self.entries().count(), p));
        for (mut row, entry) in centers.rows_mut().into_iter().zip(self.entries()) {
            row.assign(&entry.mean);
        }
        let latest = if cfg.compute_labels {
            Some(nearest_labels(x, &centers)?)
        } else {
            None
        };
        let mut fit = BirchClusters {
            tree: self,
            config: cfg,
            centers,
            latest,
            groups: Labels::zeros(0),
            labels: None,
        };
        fit.finalize(cfg.n_clusters)?;
        Ok(fit)
    }
}

/// The tree holds statistics, not training rows. The number of leaf
/// summaries depends on the radius and can grow to the number of rows.
pub struct BirchClusters {
    tree: Tree,
    config: Birch,
    centers: Matrix,
    groups: Labels,
    latest: Option<Labels>,
    /// Global labels of the most recent batch, if requested.
    pub labels: Option<Labels>,
}

impl Birch {
    pub fn new(threshold: f64) -> Self {
        Self {
            threshold,
            ..Self::default()
        }
    }
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<BirchClusters> {
        let x = x.into();
        let tree = Tree {
            nodes: vec![Arc::new(Node::new((*self).into()))],
            root: 0,
            count: 0,
            width: x.shape().1,
        };
        tree.append(x, *self)
    }
    pub fn partial_fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<BirchClusters> {
        self.fit(x)
    }
}

impl BirchClusters {
    pub fn count(&self) -> usize {
        self.tree.count
    }
    pub fn subcluster_centers(&self) -> &Matrix {
        &self.centers
    }
    pub fn subcluster_labels(&self) -> &Labels {
        &self.groups
    }
    pub fn subcluster_sizes(&self) -> Labels {
        Labels::from_iter(self.tree.entries().map(|e| e.n))
    }
    pub fn subcluster_radii(&self) -> Vector {
        Vector::from_iter(self.tree.entries().map(|e| (e.scatter / e.n as f64).sqrt()))
    }
    /// Copy only touched nodes and commit on success, including the optional
    /// global refit. A bad batch leaves the previous tree available.
    pub fn partial_fit<'a>(&mut self, x: impl Into<Features<'a>>) -> Result<()> {
        self.update(x, self.config.n_clusters, self.config.compute_labels)
    }
    pub fn update<'a>(
        &mut self,
        x: impl Into<Features<'a>>,
        n_clusters: Option<usize>,
        compute_labels: bool,
    ) -> Result<()> {
        let cfg = Birch {
            n_clusters,
            compute_labels,
            ..self.config
        };
        self.partial_fit_with_config(x, cfg)
    }

    /// Existing nodes keep their merge radius and capacity. A new root and
    /// its children adopt the current settings when the old root splits.
    pub fn partial_fit_with_config<'a>(
        &mut self,
        x: impl Into<Features<'a>>,
        cfg: Birch,
    ) -> Result<()> {
        *self = self.tree.clone().append(x.into(), cfg)?;
        Ok(())
    }
    /// Recluster just the leaf summaries. Use `None` while streaming to
    /// defer the quadratic Ward step until the last batch is complete.
    pub fn finalize(&mut self, n_clusters: Option<usize>) -> Result<()> {
        let m = self.centers.nrows();
        self.groups = match n_clusters {
            Some(0) => return Err("expected positive cluster count"),
            Some(1) => Labels::zeros(m),
            Some(k) if k <= m && m > 1 => {
                AgglomerativeClustering::new(k).fit_predict(&self.centers)?
            }
            _ => Labels::from_iter(0..m),
        };
        self.labels = self.latest.as_ref().map(|ids| ids.mapv(|i| self.groups[i]));
        self.config.n_clusters = n_clusters;
        Ok(())
    }
    /// Map the nearest leaf center to its global group.
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Labels> {
        Ok(nearest_labels(x.into(), &self.centers)?.mapv_into(|j| self.groups[j]))
    }
    /// Distances to every leaf center (before the optional global grouping).
    pub fn transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        transform(x.into(), &self.centers)
    }
}
