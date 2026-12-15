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

fn k_best(scores: &Vector, k: usize) -> Vec<usize> {
    if k == 0 {
        return Vec::new();
    }
    if k >= scores.len() {
        return (0..scores.len()).collect();
    }
    // The tail of a stable ascending sort prefers *later* ties. Count
    // the tied values on the discarded side of the partition, then skip
    // that many in feature order. Numeric equality ties +0 and -0.
    let (cutoff, mut skip) = {
        let mut values: Vec<_> = scores.iter().copied().map(clean).collect();
        let (lower, cutoff, _) = values.select_nth_unstable_by(scores.len() - k, f64::total_cmp);
        (*cutoff, lower.iter().filter(|&&v| v == *cutoff).count())
    };
    let mut indices = Vec::with_capacity(k);
    for (i, &value) in scores.iter().enumerate() {
        let v = clean(value);
        if v == cutoff && skip > 0 {
            skip -= 1;
        } else if v >= cutoff {
            indices.push(i);
        }
    }
    indices
}

fn percentile(scores: &Vector, q: f64) -> Vec<usize> {
    if q == 0. {
        return Vec::new();
    }
    if q == 100. {
        return (0..scores.len()).collect();
    }
    let mut values: Vec<_> = scores.iter().copied().map(clean).collect();
    let cutoff = percentile_cutoff(&mut values, q);
    let above = values.iter().filter(|&&v| v > cutoff).count();
    let quota = (scores.len() as f64 * q / 100.) as usize;
    // Take the *earliest* ties. If interpolation rounded down and there
    // are already more than quota above the cutoff, the reference slice
    // ties[:quota - above] has a negative end, relative to the last tie.
    let mut remaining = if above <= quota {
        quota - above
    } else {
        values
            .iter()
            .filter(|&&v| v == cutoff)
            .count()
            .saturating_sub(above - quota)
    };
    drop(values);
    let mut indices = Vec::with_capacity(above + remaining);
    for (i, &value) in scores.iter().enumerate() {
        let v = clean(value);
        if v > cutoff {
            indices.push(i);
        } else if v == cutoff && remaining > 0 {
            indices.push(i);
            remaining -= 1;
        }
    }
    indices
}

fn percentile_cutoff(values: &mut [f64], q: f64) -> f64 {
    // NumPy's linear percentile interpolates from the nearer endpoint.
    // Even between distinct scores the result can round onto a tie.
    let pos = (values.len() - 1) as f64 * ((100. - q) / 100.);
    let (_, lower, tail) = values.select_nth_unstable_by(pos as usize, f64::total_cmp);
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
