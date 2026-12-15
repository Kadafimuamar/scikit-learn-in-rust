//! Turn a fitted vector of scores or p-values into ordered feature indices.
use super::GenericUnivariateSelect;
use crate::{Result, Vector};

pub(super) fn support(
    rule: GenericUnivariateSelect,
    scores: &Vector,
    pvalues: &Vector,
) -> Result<Vec<usize>> {
    use GenericUnivariateSelect::*;
    let width = scores.len();
    if width == 0
        || pvalues.len() != width
        || pvalues
            .iter()
            .any(|v| !v.is_nan() && !(0.0..=1.0).contains(v))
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
    match rule {
        Fpr(a) if (0.0..=1.).contains(&a) => return Ok(below(a)),
        Fwe(a) if (0.0..=1.).contains(&a) => return Ok(below(a / width as f64)),
        Fdr(a) if (0.0..=1.).contains(&a) => return Ok(step_up(pvalues, a)),
        KBest(_) => (),
        Percentile(q) if (0.0..=100.).contains(&q) => (),
        _ => return Err("invalid selection threshold"),
    }
    let mut indices: Vec<_> = (0..width).collect();
    let rank = |i: usize| {
        if scores[i].is_nan() {
            f64::NEG_INFINITY
        } else {
            scores[i]
        }
    };
    match rule {
        KBest(k) if k < width => {
            // The tail of a stable increasing argsort prefers later ties.
            indices.select_nth_unstable_by(k, |&i, &j| rank(j).total_cmp(&rank(i)).then(j.cmp(&i)));
            indices.truncate(k);
        }
        Percentile(q) => {
            indices.sort_by(|&i, &j| rank(j).total_cmp(&rank(i)));
            let pos = (width - 1) as f64 * q / 100.;
            let hi = pos.ceil() as usize;
            let lo = pos.floor() as usize;
            // A fractional cutoff between distinct scores keeps everything
            // above it. At a tie, take the earliest columns up to the quota.
            let keep = if rank(indices[lo]) == rank(indices[hi]) {
                (width as f64 * q / 100.) as usize
            } else {
                hi
            };
            indices.truncate(keep);
        }
        _ => return Ok(indices),
    }
    indices.sort_unstable();
    Ok(indices)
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
