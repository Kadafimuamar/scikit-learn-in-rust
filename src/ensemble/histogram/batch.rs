//! Share split decisions across trees. A bit in a word represents one query.
use super::{HistNode, HistTree, tree::goes_left};
use crate::Matrix;
use std::collections::BTreeMap;

const ROWS: usize = u64::BITS as usize;
const TREES: usize = 64;
const NODES: usize = 63;

/// Return false before writing anything if ordinary row walks are preferable.
pub(super) fn update(x: &Matrix, scores: &mut Matrix, trees: &[HistTree]) -> bool {
    // Bound the plan to 64 trees of at most 32 leaves. Small inputs don't
    // amortize the setup, and very large trees favor a single path per row.
    if x.nrows() < 256 || trees.len() < 8 || trees.iter().any(|t| t.nodes().len() > NODES) {
        return false;
    }
    let Some(packed) = x.as_slice() else {
        return false;
    };
    let width = scores.ncols();
    let out = scores.as_slice_mut().unwrap();
    for (i, block) in trees.chunks(TREES).enumerate() {
        let mut tests = BTreeMap::new();
        let mut slots = Vec::new();
        for node in block.iter().flat_map(HistTree::nodes) {
            if let &HistNode::Split {
                feature,
                threshold,
                missing_left,
                ..
            } = node
            {
                // Two nodes at the same cut can send NaNs opposite ways.
                let key = (feature, threshold.to_bits(), missing_left);
                let next = tests.len();
                slots.push(*tests.entry(key).or_insert(next));
            }
        }
        let mut masks = vec![0_u64; tests.len()];
        let mut active = [0_u64; NODES];
        let p = x.ncols();
        for (queries, values) in packed.chunks(ROWS * p).zip(out.chunks_mut(ROWS * width)) {
            for (&(feature, bits, missing_left), &slot) in &tests {
                let cut = f64::from_bits(bits);
                masks[slot] = queries.chunks_exact(p).rev().fold(0, |word, row| {
                    (word << 1) | u64::from(goes_left(row[feature], cut, missing_left))
                });
            }
            let mut splits = slots.iter();
            for (j, tree) in block.iter().enumerate() {
                let class = (i * TREES + j) % width;
                active[0] = u64::MAX >> (ROWS - values.len() / width);
                // Growth appends both children after the parent. Every
                // non-root mask is overwritten before it is read.
                for (id, node) in tree.nodes().iter().enumerate() {
                    let mut rows = active[id];
                    match *node {
                        HistNode::Split { left, .. } => {
                            let mask = masks[*splits.next().unwrap()];
                            active[left] = rows & mask;
                            active[left + 1] = rows & !mask;
                        }
                        HistNode::Leaf { value, .. } => {
                            while rows != 0 {
                                let row = rows.trailing_zeros() as usize;
                                values[row * width + class] += value;
                                rows &= rows - 1;
                            }
                        }
                    }
                }
            }
        }
    }
    true
}
