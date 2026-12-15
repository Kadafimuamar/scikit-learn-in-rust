//! Turn a fitted vector of scores or p-values into ordered feature indices.
use super::GenericUnivariateSelect;
use crate::{Result, Vector};
use std::cmp::Ordering;

pub(super) fn support(
    rule: GenericUnivariateSelect,
    scores: &Vector,
    pvalues: &Vector,
) -> Result<Vec<usize>> {
    use GenericUnivariateSelect::*;
    let width = scores.len();
    // Neither comparison holds for NaN: undefined tests are allowed.
    // Accumulate both bounds together so dense families can be vectorized.
    if width == 0
        || pvalues.len() != width
        || pvalues
            .iter()
            .fold(false, |bad, &p| bad | (p < 0.) | (p > 1.))
    {
        return Err("invalid univariate scores");
    }
    let below = |cutoff| {
        pvalues
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| (p < cutoff).then_some(i))
            .collect()
    };
    Ok(match rule {
        Fpr(a) if (0.0..=1.).contains(&a) => below(a),
        Fwe(a) if (0.0..=1.).contains(&a) => below(a / width as f64),
        Fdr(a) if (0.0..=1.).contains(&a) => step_up(pvalues, a),
        KBest(k) => k_best(scores, k),
        Percentile(q) if (0.0..=100.).contains(&q) => percentile(scores, q),
        _ => return Err("invalid selection threshold"),
    })
}

// Match scikit-learn's _clean_nans without altering the published scores.
// In particular, negative infinity ranks below a missing score.
fn clean(value: f64) -> f64 {
    if value.is_nan() { f64::MIN } else { value }
}

// NaNs have already been replaced; ordinary comparison ties both zeros.
fn by_score(a: &f64, b: &f64) -> Ordering {
    a.partial_cmp(b).unwrap_or(Ordering::Equal)
}

fn k_best(scores: &Vector, k: usize) -> Vec<usize> {
    if k == 0 {
        return Vec::new();
    }
    if k >= scores.len() {
        return (0..scores.len()).collect();
    }
    if k <= scores.len() / 64 {
        return shortlist(scores, k);
    }
    let packed = scores.as_standard_layout();
    let values = packed.as_slice().unwrap();
    let (cutoff, ties) = top_boundary(values, k);
    ranked_indices(values, cutoff, ties, k, true)
}

// Discard everything below the top k of each prefix before reading
// another block. Only the scores matter here; recover the actual tied
// indices from the original order once the final boundary is known.
fn top_boundary(scores: &[f64], k: usize) -> (f64, usize) {
    let capacity = scores.len().min((4 * k).max(65_536));
    let mut values = Vec::with_capacity(capacity);
    let mut input = scores.iter().copied().map(clean);
    while input.len() > 0 {
        let space = capacity - values.len();
        values.extend(input.by_ref().take(space));
        values.select_nth_unstable_by(k - 1, |a, b| by_score(b, a));
        values.truncate(k);
    }
    let cutoff = values[k - 1];
    (cutoff, values.iter().filter(|&&v| v == cutoff).count())
}

// For a narrow selection, keep at most 2k candidates. After each
// partition, a score at or below the current kth best cannot displace
// the k later columns we already saw, including on signed-zero ties.
fn shortlist(scores: &Vector, k: usize) -> Vec<usize> {
    let trim = |ids: &mut Vec<usize>| {
        let (_, &mut last, _) = ids.select_nth_unstable_by(k - 1, |&i, &j| {
            by_score(&clean(scores[j]), &clean(scores[i])).then(j.cmp(&i))
        });
        ids.truncate(k);
        clean(scores[last])
    };
    let start = scores.len() - 2 * k;
    let mut ids: Vec<_> = (start..scores.len()).collect();
    let mut cutoff = trim(&mut ids);
    for i in (0..start).rev() {
        if clean(scores[i]) > cutoff {
            ids.push(i);
            if ids.len() == 2 * k {
                cutoff = trim(&mut ids);
            }
        }
    }
    if ids.len() > k {
        trim(&mut ids);
    }
    ids.sort_unstable();
    ids
}

fn percentile(scores: &Vector, q: f64) -> Vec<usize> {
    if q == 0. {
        return Vec::new();
    }
    if q == 100. {
        return (0..scores.len()).collect();
    }
    let packed = scores.as_standard_layout();
    let scores = packed.as_slice().unwrap();
    let mut values: Vec<_> = scores.iter().copied().map(clean).collect();
    let cutoff = percentile_cutoff(&mut values, q);
    let above = values.iter().filter(|&&v| v > cutoff).count();
    let quota = (scores.len() as f64 * q / 100.) as usize;
    // Take the *earliest* ties. If interpolation rounded down and there
    // are already more than quota above the cutoff, the reference slice
    // ties[:quota - above] has a negative end, relative to the last tie.
    let remaining = if above <= quota {
        quota - above
    } else {
        values
            .iter()
            .filter(|&&v| v == cutoff)
            .count()
            .saturating_sub(above - quota)
    };
    drop(values);
    ranked_indices(scores, cutoff, remaining, above + remaining, false)
}

// Compare a block at a time before visiting selected positions. The low
// bit is the first feature to consider: right to left for k-best, left
// to right for percentile. Only tied scores spend the tie budget.
fn ranked_indices(
    scores: &[f64],
    cutoff: f64,
    mut ties: usize,
    capacity: usize,
    late: bool,
) -> Vec<usize> {
    let mut indices = Vec::with_capacity(capacity);
    let (blocks, tail) = scores.as_chunks::<32>();
    let mut visit = |base: usize, block: &[f64]| {
        let (mut keep, mut equal) = (0_u32, 0_u32);
        for (i, &value) in block.iter().enumerate() {
            let v = clean(value);
            keep |= u32::from(v > cutoff) << i;
            equal |= u32::from(v == cutoff) << i;
        }
        if late {
            keep = keep.reverse_bits();
            equal = equal.reverse_bits();
        }
        while equal != 0 && ties > 0 {
            keep |= 1 << equal.trailing_zeros();
            equal &= equal - 1;
            ties -= 1;
        }
        while keep != 0 {
            let bit = keep.trailing_zeros() as usize;
            indices.push(base + if late { 31 - bit } else { bit });
            keep &= keep - 1;
        }
    };
    if late {
        visit(32 * blocks.len(), tail);
        for (i, block) in blocks.iter().enumerate().rev() {
            visit(32 * i, block);
        }
        indices.reverse();
    } else {
        for (i, block) in blocks.iter().enumerate() {
            visit(32 * i, block);
        }
        visit(32 * blocks.len(), tail);
    }
    indices
}

fn percentile_cutoff(values: &mut [f64], q: f64) -> f64 {
    // NumPy's linear percentile interpolates from the nearer endpoint.
    // Even between distinct scores the result can round onto a tie.
    let pos = (values.len() - 1) as f64 * ((100. - q) / 100.);
    let (_, lower, tail) = values.select_nth_unstable_by(pos as usize, by_score);
    let a = *lower;
    let b = tail.iter().copied().reduce(f64::min).unwrap_or(a);
    let t = pos.fract();
    if t < 0.5 {
        a + (b - a) * t
    } else {
        b - (b - a) * (1. - t)
    }
}

fn step_up(p: &Vector, alpha: f64) -> Vec<usize> {
    // Divide first, as in scikit-learn: exchanging the operations can
    // admit a p-value one representable step above the boundary.
    let step = alpha / p.len() as f64;
    let rank = largest_passing_rank(p, step);
    let cutoff = step * rank as f64;
    let mut indices = Vec::with_capacity(rank);
    if rank > 0 {
        indices.extend(
            p.iter()
                .enumerate()
                .filter_map(|(i, &v)| (v <= cutoff).then_some(i)),
        );
    }
    indices
}

fn largest_passing_rank(p: &Vector, step: f64) -> usize {
    // Rank r passes exactly when at least r values are <= step * r.
    // Start above every passing rank. Recounting at this upper bound
    // cannot skip a passing rank. A fixed point is therefore the largest.
    let mut upper = p.len();
    for _ in 0..8 {
        let cutoff = step * upper as f64;
        let count = p.iter().filter(|&&v| v <= cutoff).count();
        if count == 0 || count == upper {
            return count;
        }
        upper = count;
    }

    // A staircase can eliminate just one candidate per pass. Bound the
    // work by sorting only the remaining candidates in that case.
    let cutoff = step * upper as f64;
    let mut candidates = Vec::with_capacity(upper);
    candidates.extend(p.iter().copied().filter(|&v| v <= cutoff));
    candidates.sort_unstable_by(f64::total_cmp);
    (1..=candidates.len())
        .rev()
        .find(|&r| candidates[r - 1] <= step * r as f64)
        .unwrap_or(0)
}
