use super::HistBoostingOptions;
use crate::{Matrix, Result, Vector};
use ndarray::ArrayView1;
use rand::{rngs::StdRng, seq::index};
use std::{cmp::Ordering, collections::BinaryHeap, ops::Range};

const MISSING: u8 = u8::MAX;

// Round toward the lower value when the two floats are adjacent: the
// upper observation must remain on the right of a <= comparison.
fn midpoint(lo: f64, hi: f64) -> f64 {
    let mid = lo.midpoint(hi);
    if mid < hi { mid } else { lo }
}

fn thresholds(values: &mut [(f64, f64)], limit: usize) -> Vec<f64> {
    values.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut cuts: Vec<_> = values
        .windows(2)
        .filter(|p| p[0].0 != p[1].0)
        .take(limit)
        .map(|p| midpoint(p[0].0, p[1].0))
        .collect();
    if cuts.len() < limit {
        return cuts;
    }

    // High cardinality: midpoint percentiles for equal weights, and
    // inverse cumulative mass (averaging at jumps) otherwise.
    cuts.clear();
    let last = values.len() - 1;
    if values.iter().all(|v| v.1 == values[0].1) {
        for j in 1..limit {
            let rank = last * j;
            cuts.push(midpoint(
                values[rank / limit].0,
                values[rank.div_ceil(limit)].0,
            ));
        }
    } else {
        let total: f64 = values.iter().map(|v| v.1).sum();
        let mut i = 0;
        let mut mass = values[0].1;
        for j in 1..limit {
            let target = total * (j as f64 / limit as f64);
            while mass < target && i < last {
                i += 1;
                mass += values[i].1;
            }
            let v = values[i].0;
            cuts.push(if mass == target && i < last {
                midpoint(v, values[i + 1].0)
            } else {
                v
            });
        }
    }
    cuts.dedup();
    cuts.retain(|&v| v < values[last].0);
    cuts
}

pub(super) struct Bins {
    pub thresholds: Vec<Vec<f64>>,
    // Feature-major bytes, indexed by original row so derivatives and
    // validation predictions need no second copy of the input matrix.
    columns: Vec<Vec<u8>>,
}

impl Bins {
    pub fn fit(x: &Matrix, w: &Vector, rows: &[usize], limit: usize, rng: &mut StdRng) -> Self {
        // Learn cuts from contributors only. Assign every training row a
        // bin afterwards: a zero-weight row can still satisfy a leaf count.
        let positive;
        let contributors = if rows.iter().any(|&i| w[i] == 0.) {
            positive = rows
                .iter()
                .copied()
                .filter(|&i| w[i] > 0.)
                .collect::<Vec<_>>();
            &positive[..]
        } else {
            rows
        };
        let sample;
        let fit_rows = if contributors.len() > 200_000 {
            sample = index::sample(rng, contributors.len(), 200_000)
                .iter()
                .map(|i| contributors[i])
                .collect::<Vec<_>>();
            &sample[..]
        } else {
            contributors
        };
        let mut values = Vec::with_capacity(fit_rows.len());
        let mut edges = Vec::with_capacity(x.ncols());
        let mut columns = Vec::with_capacity(x.ncols());
        for col in x.columns() {
            values.clear();
            values.extend(fit_rows.iter().filter_map(|&i| {
                let v = col[i];
                (!v.is_nan()).then_some((v, w[i]))
            }));
            let cuts = thresholds(&mut values, limit);
            let mut bins = vec![MISSING; x.nrows()];
            for &i in rows {
                let v = col[i];
                if !v.is_nan() {
                    bins[i] = cuts.partition_point(|&c| c < v) as u8;
                }
            }
            edges.push(cuts);
            columns.push(bins);
        }
        Self {
            thresholds: edges,
            columns,
        }
    }
}

/// Children occupy adjacent slots `left` and `left + 1`. A threshold of
/// +infinity separates observed values from NaNs. Leaf values include shrinkage.
#[derive(Clone, Debug, PartialEq)]
pub enum HistNode {
    Split {
        feature: usize,
        threshold: f64,
        missing_left: bool,
        left: usize,
        /// Twice the reduction in regularized quadratic loss before shrinkage.
        gain: f64,
    },
    Leaf {
        value: f64,
        count: usize,
    },
}

#[derive(Debug)]
pub struct HistTree {
    nodes: Vec<HistNode>,
    depth: usize,
}

impl HistTree {
    pub fn nodes(&self) -> &[HistNode] {
        &self.nodes
    }
    pub fn depth(&self) -> usize {
        self.depth
    }
    pub fn n_leaves(&self) -> usize {
        self.nodes.len().div_ceil(2)
    }
    pub(super) fn leaf(&self, row: ArrayView1<f64>) -> (usize, f64) {
        let mut id = 0;
        loop {
            match self.nodes[id] {
                HistNode::Leaf { value, .. } => return (id, value),
                HistNode::Split {
                    feature,
                    threshold,
                    missing_left,
                    left,
                    ..
                } => {
                    let v = row[feature];
                    let go_left = if v.is_nan() {
                        missing_left
                    } else {
                        v <= threshold
                    };
                    id = left + usize::from(!go_left);
                }
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Stats {
    g: f64,
    h: f64,
    count: usize,
}

impl Stats {
    fn add(self, other: Self) -> Self {
        Self {
            g: self.g + other.g,
            h: self.h + other.h,
            count: self.count + other.count,
        }
    }
    fn score(self, lambda: f64) -> f64 {
        self.g / (self.h + lambda) * self.g
    }
}

struct Split {
    feature: usize,
    bin: usize,
    missing_left: bool,
    gain: f64,
    children: [Stats; 2],
}

struct Pending {
    id: usize,
    rows: Range<usize>,
    depth: usize,
    split: Split,
}

// Best-first growth; earlier nodes win exact gain ties.
impl Ord for Pending {
    fn cmp(&self, other: &Self) -> Ordering {
        self.split
            .gain
            .total_cmp(&other.split.gain)
            .then(other.id.cmp(&self.id))
    }
}
impl PartialOrd for Pending {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Pending {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for Pending {}

struct Search<'a> {
    bins: &'a Bins,
    derivatives: &'a [(f64, f64)],
    options: HistBoostingOptions,
    rng: &'a mut StdRng,
    features: Vec<usize>,
}

impl Search<'_> {
    fn best(&mut self, rows: &[usize], parent: Stats, depth: usize) -> Result<Option<Split>> {
        let cfg = self.options;
        // Guard tiny curvatures, particularly for saturated probabilities.
        const MIN_HESSIAN: f64 = 1e-3;
        if cfg.max_depth == Some(depth)
            || rows.len() / 2 < cfg.min_samples_leaf
            || parent.h < 2. * MIN_HESSIAN
        {
            return Ok(None);
        }
        let base = parent.score(cfg.l2_regularization);
        let mut best = None;
        let mut best_gain = 0.;
        let p = self.bins.columns.len();
        if cfg.max_features < 1. {
            let n = ((p as f64 * cfg.max_features) as usize).max(1);
            self.features = index::sample(self.rng, p, n).into_vec();
            self.features.sort_unstable();
        }
        let mut hist = [Stats::default(); 256];
        let mut suffix = [Stats::default(); 256];
        for &feature in &self.features {
            let col = &self.bins.columns[feature];
            let n = self.bins.thresholds[feature].len() + 1;
            hist[..n].fill(Stats::default());
            hist[MISSING as usize] = Stats::default();
            for &i in rows {
                let (g, h) = self.derivatives[i];
                let bin = &mut hist[col[i] as usize];
                bin.g += g;
                bin.h += h;
                bin.count += 1;
            }
            // Separate prefix and suffix sums avoid losing a light child
            // by subtracting two almost equal large Hessians.
            suffix[n] = Stats::default();
            for j in (0..n).rev() {
                suffix[j] = hist[j].add(suffix[j + 1]);
            }
            let missing = hist[MISSING as usize];
            let mut prefix = Stats::default();
            for j in 0..n {
                prefix = prefix.add(hist[j]);
                if hist[j].count == 0 {
                    continue;
                }
                let right = suffix[j + 1];
                for move_missing in [false, true] {
                    if move_missing && missing.count == 0 {
                        break;
                    }
                    let (a, b) = if move_missing {
                        (prefix.add(missing), right)
                    } else {
                        (prefix, right.add(missing))
                    };
                    if a.count.min(b.count) < cfg.min_samples_leaf || a.h.min(b.h) < MIN_HESSIAN {
                        continue;
                    }
                    let gain =
                        a.score(cfg.l2_regularization) + b.score(cfg.l2_regularization) - base;
                    if !gain.is_finite() {
                        return Err("histogram split gain overflow");
                    }
                    if gain > best_gain {
                        best_gain = gain;
                        best = Some(Split {
                            feature,
                            // If no larger observed bin exists, this is
                            // a pure missingness test, even on new values.
                            bin: if right.count == 0 { n - 1 } else { j },
                            missing_left: if missing.count == 0 {
                                a.count > b.count
                            } else {
                                move_missing
                            },
                            gain,
                            children: [a, b],
                        });
                    }
                }
            }
        }
        Ok(best)
    }
}

pub(super) fn grow(
    bins: &Bins,
    train: &[usize],
    derivatives: &[(f64, f64)],
    options: HistBoostingOptions,
    rng: &mut StdRng,
) -> Result<HistTree> {
    let mut search = Search {
        bins,
        derivatives,
        options,
        rng,
        features: (0..bins.columns.len()).collect(),
    };
    let mut rows = train.to_vec();
    let mut root = Stats::default();
    for &i in train {
        let (g, h) = derivatives[i];
        root = root.add(Stats { g, h, count: 1 });
    }
    if !root.g.is_finite() || !root.h.is_finite() {
        return Err("histogram derivatives overflow");
    }
    let mut tree = HistTree {
        nodes: vec![HistNode::Leaf {
            value: 0.,
            count: rows.len(),
        }],
        depth: 0,
    };
    let mut pending = BinaryHeap::new();
    if let Some(split) = search.best(&rows, root, 0)? {
        pending.push(Pending {
            id: 0,
            rows: 0..rows.len(),
            depth: 0,
            split,
        });
    }
    while let Some(Pending {
        id,
        rows: range,
        depth,
        split,
    }) = pending.pop()
    {
        let cuts = &bins.thresholds[split.feature];
        let left = tree.nodes.len();
        tree.nodes[id] = HistNode::Split {
            feature: split.feature,
            threshold: cuts.get(split.bin).copied().unwrap_or(f64::INFINITY),
            missing_left: split.missing_left,
            left,
            gain: split.gain,
        };
        tree.depth = tree.depth.max(depth + 1);
        let full = options.max_leaf_nodes == Some(tree.n_leaves() + 1);
        let mut mid = range.start;
        if !full {
            let col = &bins.columns[split.feature];
            for i in range.clone() {
                let bin = col[rows[i]];
                if bin as usize <= split.bin || (bin == MISSING && split.missing_left) {
                    rows.swap(mid, i);
                    mid += 1;
                }
            }
        }
        for (stats, part) in split
            .children
            .into_iter()
            .zip([range.start..mid, mid..range.end])
        {
            let value = -stats.g / (stats.h + options.l2_regularization) * options.learning_rate;
            if !value.is_finite() {
                return Err("histogram Newton step overflow");
            }
            let child = tree.nodes.len();
            tree.nodes.push(HistNode::Leaf {
                value,
                count: stats.count,
            });
            if !full && let Some(split) = search.best(&rows[part.clone()], stats, depth + 1)? {
                pending.push(Pending {
                    id: child,
                    rows: part,
                    depth: depth + 1,
                    split,
                });
            }
        }
        if full {
            break;
        }
    }
    Ok(tree)
}
