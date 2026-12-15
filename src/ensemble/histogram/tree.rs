use super::{
    HistBoostingOptions,
    bins::{Bins, MISSING},
};
use crate::Result;
use ndarray::ArrayView1;
use rand::{rngs::StdRng, seq::index};
use std::{cmp::Ordering, collections::BinaryHeap, ops::Range};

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

#[inline]
pub(super) fn goes_left(value: f64, threshold: f64, missing_left: bool) -> bool {
    // NaN compares false even at the observed-vs-missing +infinity cut.
    (value <= threshold) | (missing_left & value.is_nan())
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
                    id = left + usize::from(!goes_left(row[feature], threshold, missing_left));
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

// Guard tiny curvatures, particularly for saturated probabilities.
const MIN_HESSIAN: f64 = 1e-3;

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
        if cfg.max_depth == Some(depth)
            || rows.len() / 2 < cfg.min_samples_leaf
            || parent.h < 2. * MIN_HESSIAN
        {
            return Ok(None);
        }
        let base = parent.score(cfg.l2_regularization);
        let mut best = None;
        let p = self.bins.columns.len();
        if cfg.max_features < 1. {
            let n = ((p as f64 * cfg.max_features) as usize).max(1);
            self.features = index::sample(self.rng, p, n).into_vec();
            self.features.sort_unstable();
        }
        let (blocks, tail) = self.features.as_chunks::<4>();
        self.scan(blocks, rows, base, &mut best)?;
        self.scan(tail.as_chunks::<1>().0, rows, base, &mut best)?;
        Ok(best)
    }

    // Read each derivative pair once per block. Four byte columns use
    // 24 KiB of histogram scratch, independent of the table's width.
    // Each bin still sees rows in order, and ties still use feature order.
    fn scan<const N: usize>(
        &self,
        blocks: &[[usize; N]],
        rows: &[usize],
        base: f64,
        best: &mut Option<Split>,
    ) -> Result<()> {
        if blocks.is_empty() {
            return Ok(());
        }
        let mut histograms = [[Stats::default(); 256]; N];
        let mut suffix = [Stats::default(); 256];
        for block in blocks {
            let columns = block.map(|f| self.bins.columns[f].as_slice());
            for (hist, &feature) in histograms.iter_mut().zip(block) {
                hist[..=self.bins.thresholds[feature].len()].fill(Stats::default());
                hist[MISSING as usize] = Stats::default();
            }
            for &i in rows {
                let (g, h) = self.derivatives[i];
                for k in 0..N {
                    let bin = &mut histograms[k][columns[k][i] as usize];
                    bin.g += g;
                    bin.h += h;
                    bin.count += 1;
                }
            }
            for (hist, &feature) in histograms.iter().zip(block) {
                self.consider(feature, hist, &mut suffix, base, best)?;
            }
        }
        Ok(())
    }

    fn consider(
        &self,
        feature: usize,
        hist: &[Stats; 256],
        suffix: &mut [Stats; 256],
        base: f64,
        best: &mut Option<Split>,
    ) -> Result<()> {
        let cfg = self.options;
        let n = self.bins.thresholds[feature].len() + 1;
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
                let gain = a.score(cfg.l2_regularization) + b.score(cfg.l2_regularization) - base;
                if !gain.is_finite() {
                    return Err("histogram split gain overflow");
                }
                if gain > best.as_ref().map_or(0., |s| s.gain) {
                    *best = Some(Split {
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
        Ok(())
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
            count: train.len(),
        }],
        depth: 0,
    };
    let Some(split) = search.best(train, root, 0)? else {
        return Ok(tree);
    };
    let mut rows = train.to_vec();
    let mut pending = BinaryHeap::from([Pending {
        id: 0,
        rows: 0..rows.len(),
        depth: 0,
        split,
    }]);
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
