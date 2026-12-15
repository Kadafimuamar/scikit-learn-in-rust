//! Seeded validation membership and row order, before weighting or binning.
use crate::{Labels, Result, mt19937::Mt19937};

// Allocate the largest fractional remainders first, shuffling equal
// remainders in class order. This is the stratified shuffle split's
// approximate multivariate hypergeometric mode.
fn quotas(counts: &[usize], draws: usize, rng: &mut Mt19937) -> Vec<usize> {
    let n = counts.iter().sum::<usize>() as f64;
    let exact: Vec<_> = counts
        .iter()
        .map(|&c| c as f64 / n * draws as f64)
        .collect();
    let mut sizes: Vec<_> = exact.iter().map(|&v| v as usize).collect();
    let mut left = draws - sizes.iter().sum::<usize>();
    if left > 0 {
        let mut order: Vec<_> = (0..counts.len()).collect();
        order.sort_by(|&i, &j| exact[j].fract().total_cmp(&exact[i].fract()));
        for tied in order.chunk_by_mut(|&i, &j| exact[i].fract() == exact[j].fract()) {
            rng.shuffle(tied);
            for &i in tied.iter().take(left) {
                sizes[i] += 1;
                left -= 1;
            }
            if left == 0 {
                break;
            }
        }
    }
    sizes
}

/// Split encoded labels, or shuffle without stratifying when `None`.
/// Borrow the stream: some callers initialize parameters before splitting.
pub(crate) fn split(
    train: &mut Vec<usize>,
    classes: Option<(&Labels, usize)>,
    fraction: f64,
    rng: &mut Mt19937,
) -> Result<Vec<usize>> {
    let n = train.len();
    let count = (fraction * n as f64).ceil() as usize;
    if count >= n {
        return Err("validation split leaves no training rows");
    }
    let Some((labels, k)) = classes else {
        rng.shuffle(train);
        return Ok(train.drain(..count).collect());
    };
    if count < k || n - count < k {
        return Err("training and validation sizes must be at least the number of classes");
    }
    let mut groups = vec![Vec::new(); k];
    for i in train.drain(..) {
        groups[labels[i]].push(i);
    }
    let mut counts: Vec<_> = groups.iter().map(Vec::len).collect();
    if counts.contains(&1) {
        return Err("stratified holdout requires two samples per class");
    }
    let take = quotas(&counts, n - count, rng);
    for (c, used) in counts.iter_mut().zip(&take) {
        *c -= used;
    }
    // Even when all remaining rows are held out, rounding in the second
    // quota pass can consume tie draws before the class permutations.
    let held_sizes = quotas(&counts, count, rng);
    let mut held = Vec::with_capacity(count);
    for (j, mut group) in groups.into_iter().enumerate() {
        rng.shuffle(&mut group);
        train.extend_from_slice(&group[..take[j]]);
        held.extend_from_slice(&group[take[j]..take[j] + held_sizes[j]]);
    }
    rng.shuffle(train);
    rng.shuffle(&mut held);
    Ok(held)
}
