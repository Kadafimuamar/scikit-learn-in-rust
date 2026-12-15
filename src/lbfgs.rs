//! Limited-memory inverse-Hessian products with a backtracking Armijo search.
use crate::Result;
use std::collections::VecDeque;

const MEMORY: usize = 10;

struct Pair {
    step: Vec<f64>,
    change: Vec<f64>,
    curvature: f64,
    alpha: f64,
}

pub(super) struct Solution {
    pub params: Vec<f64>,
    pub iterations: usize,
    pub gradient_norm: f64,
    pub loss: f64,
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

fn add(x: &mut [f64], scale: f64, y: &[f64]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += scale * b;
    }
}

fn subgradient(g: f64, w: f64, l1: f64) -> f64 {
    if w > 0. {
        g + l1
    } else if w < 0. {
        g - l1
    } else {
        g - g.clamp(-l1, l1)
    }
}

// The two-loop recursion stores a fixed number of vectors, never a square Hessian.
fn direction(history: &mut VecDeque<Pair>, gradient: &[f64]) -> Vec<f64> {
    let mut d = gradient.to_vec();
    for pair in history.iter_mut().rev() {
        pair.alpha = dot(&pair.step, &d) / pair.curvature;
        add(&mut d, -pair.alpha, &pair.change);
    }
    if let Some(pair) = history.back() {
        let scale = pair.curvature / dot(&pair.change, &pair.change);
        for v in &mut d {
            *v *= scale;
        }
    }
    for pair in history {
        let beta = dot(&pair.change, &d) / pair.curvature;
        add(&mut d, pair.alpha - beta, &pair.step);
    }
    d.iter_mut().for_each(|v| *v = -*v);
    d
}

pub(super) fn minimize(
    params: Vec<f64>,
    max_iter: usize,
    tol: f64,
    evaluate: impl FnMut(&[f64], &mut [f64]) -> f64,
) -> Result<Solution> {
    minimize_l1(params, max_iter, tol, 0, 0., evaluate)
}

/// Orthant-wise L-BFGS for an L1 penalty on the first `width` parameters.
/// The evaluator supplies only the smooth part. Keep curvature pairs smooth
/// but use the minimum-norm subgradient for descent and stopping.
pub(super) fn minimize_l1(
    mut params: Vec<f64>,
    max_iter: usize,
    tol: f64,
    width: usize,
    l1: f64,
    mut evaluate: impl FnMut(&[f64], &mut [f64]) -> f64,
) -> Result<Solution> {
    let width = if l1 == 0. { 0 } else { width };
    let mut objective = |w: &[f64], g: &mut [f64]| {
        evaluate(w, g) + l1 * w[..width].iter().map(|v| v.abs()).sum::<f64>()
    };
    let mut gradient = vec![0.; params.len()];
    let mut loss = objective(&params, &mut gradient);
    if !loss.is_finite() || gradient.iter().any(|v| !v.is_finite()) {
        return Err("invalid objective; rescale features or weights");
    }
    let mut history = VecDeque::with_capacity(MEMORY);
    let mut trial = params.clone();
    let mut next_grad = gradient.clone();
    let mut iterations = 0;
    let mut pseudo = Vec::new();
    let gradient_norm = loop {
        let g = if width == 0 {
            &gradient
        } else {
            pseudo.clone_from(&gradient);
            for (v, &w) in pseudo.iter_mut().zip(&params[..width]) {
                *v = subgradient(*v, w, l1);
            }
            &pseudo
        };
        let norm = g.iter().map(|v| v.abs()).fold(0., f64::max);
        if iterations >= max_iter || norm <= tol {
            break norm;
        }
        let mut d = direction(&mut history, g);
        for j in 0..width {
            if d[j] * g[j] >= 0. {
                d[j] = 0.;
            }
        }
        let mut slope = dot(g, &d);
        if !slope.is_finite() || slope >= 0. {
            history.clear();
            d = direction(&mut history, g);
            slope = dot(g, &d);
        }
        if !slope.is_finite() {
            return Err("gradient overflow; rescale features");
        }
        let mut rate = if history.is_empty() {
            1. / (-slope).sqrt().max(1.)
        } else {
            1.
        };
        let mut accepted = false;
        for _ in 0..50 {
            trial.copy_from_slice(&params);
            add(&mut trial, rate, &d);
            // Stop at a zero crossing. A coefficient can enter the other
            // orthant on the next iteration if its gradient warrants it.
            let mut change = rate * slope;
            for j in 0..width {
                if params[j] * trial[j] < 0. {
                    change -= g[j] * trial[j];
                    trial[j] = 0.;
                }
            }
            if trial == params {
                break;
            }
            next_grad.fill(0.);
            let candidate = objective(&trial, &mut next_grad);
            // Near a minimum, the expected improvement can be smaller than
            // rounding error in the summed loss. Break such ties using the
            // same stationarity measure as the stopping condition.
            let roundoff = 32. * f64::EPSILON * loss.abs();
            let improves = || {
                -change <= roundoff
                    && candidate - loss <= roundoff
                    && next_grad.iter().enumerate().all(|(j, &v)| {
                        let grad = if j < width {
                            subgradient(v, trial[j], l1)
                        } else {
                            v
                        };
                        grad.abs() < norm
                    })
            };
            if candidate.is_finite()
                && (candidate <= loss + 1e-4 * change || improves())
                && next_grad.iter().all(|v| v.is_finite())
            {
                loss = candidate;
                accepted = true;
                break;
            }
            rate *= 0.5;
        }
        if !accepted {
            break norm;
        }
        std::mem::swap(&mut params, &mut trial);
        std::mem::swap(&mut gradient, &mut next_grad);
        let step: Vec<_> = params.iter().zip(&trial).map(|(a, b)| a - b).collect();
        let change: Vec<_> = gradient
            .iter()
            .zip(&next_grad)
            .map(|(a, b)| a - b)
            .collect();
        let curvature = dot(&step, &change);
        if curvature > 1e-12 * dot(&step, &step).sqrt() * dot(&change, &change).sqrt() {
            if history.len() == MEMORY {
                history.pop_front();
            }
            history.push_back(Pair {
                step,
                change,
                curvature,
                alpha: 0.,
            });
        }
        iterations += 1;
    };
    Ok(Solution {
        params,
        iterations,
        gradient_norm,
        loss,
    })
}

/// L-BFGS within a box. A variable that sits on a bound with the gradient
/// pushing outward is held there and left out of the quasi-Newton direction;
/// every trial point is projected back into the box. Stopping uses the
/// projected gradient, so an optimum on a bound converges exactly and a start
/// on a bound can still move inward. Carry the evaluation's state alongside
/// the accepted parameters: a rejected line search must leave both intact.
pub(super) fn minimize_bounded<T>(
    mut params: Vec<f64>,
    lower: &[f64],
    upper: &[f64],
    max_iter: usize,
    tol: f64,
    mut evaluate: impl FnMut(&[f64], &mut [f64]) -> Result<(f64, T)>,
) -> Result<(Solution, T)> {
    let n = params.len();
    for (p, (&l, &h)) in params.iter_mut().zip(lower.iter().zip(upper)) {
        *p = p.clamp(l, h);
    }
    let blocked = |x: &[f64], g: &[f64], i: usize| {
        (x[i] <= lower[i] && g[i] > 0.) || (x[i] >= upper[i] && g[i] < 0.)
    };
    let project = |x: &[f64], g: &[f64]| -> Vec<f64> {
        (0..n)
            .map(|i| if blocked(x, g, i) { 0. } else { g[i] })
            .collect()
    };
    let mut gradient = vec![0.; n];
    let (mut loss, mut state) = evaluate(&params, &mut gradient)?;
    if !loss.is_finite() || gradient.iter().any(|v| !v.is_finite()) {
        return Err("invalid objective at the starting point");
    }
    let mut history = VecDeque::with_capacity(MEMORY);
    let mut trial = params.clone();
    let mut next_grad = gradient.clone();
    let mut iterations = 0;
    let gradient_norm = loop {
        let g = project(&params, &gradient);
        let norm = g.iter().map(|v| v.abs()).fold(0., f64::max);
        if iterations >= max_iter || norm <= tol {
            break norm;
        }
        let mut d = direction(&mut history, &g);
        for i in 0..n {
            if g[i] == 0.
                || (params[i] <= lower[i] && d[i] < 0.)
                || (params[i] >= upper[i] && d[i] > 0.)
            {
                d[i] = 0.;
            }
        }
        let mut slope = dot(&g, &d);
        if !slope.is_finite() || slope >= 0. {
            history.clear();
            d = g.iter().map(|v| -v).collect();
            slope = dot(&g, &d);
        }
        let mut rate = if history.is_empty() {
            1. / (-slope).sqrt().max(1.)
        } else {
            1.
        };
        let mut accepted = false;
        for _ in 0..60 {
            for i in 0..n {
                trial[i] = (params[i] + rate * d[i]).clamp(lower[i], upper[i]);
            }
            if trial == params {
                break;
            }
            next_grad.fill(0.);
            let Ok((candidate, trial_state)) = evaluate(&trial, &mut next_grad) else {
                rate *= 0.5;
                continue;
            };
            let change: f64 = (0..n).map(|i| gradient[i] * (trial[i] - params[i])).sum();
            // As in `minimize_l1`: near a minimum, break rounding ties with
            // the stationarity measure used for stopping.
            let roundoff = 32. * f64::EPSILON * loss.abs();
            let improves = || {
                -change <= roundoff
                    && candidate - loss <= roundoff
                    && project(&trial, &next_grad).iter().all(|v| v.abs() < norm)
            };
            if candidate.is_finite()
                && next_grad.iter().all(|v| v.is_finite())
                && (candidate <= loss + 1e-4 * change || improves())
            {
                loss = candidate;
                state = trial_state;
                accepted = true;
                break;
            }
            rate *= 0.5;
        }
        if !accepted {
            break norm;
        }
        let step: Vec<_> = trial.iter().zip(&params).map(|(a, b)| a - b).collect();
        let change: Vec<_> = next_grad
            .iter()
            .zip(&gradient)
            .map(|(a, b)| a - b)
            .collect();
        std::mem::swap(&mut params, &mut trial);
        std::mem::swap(&mut gradient, &mut next_grad);
        let curvature = dot(&step, &change);
        if curvature > 1e-12 * dot(&step, &step).sqrt() * dot(&change, &change).sqrt() {
            if history.len() == MEMORY {
                history.pop_front();
            }
            history.push_back(Pair {
                step,
                change,
                curvature,
                alpha: 0.,
            });
        }
        iterations += 1;
    };
    Ok((
        Solution {
            params,
            iterations,
            gradient_norm,
            loss,
        },
        state,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stalled_search_keeps_the_last_accepted_state() -> Result<()> {
        // The first step hits an invalid point; its half step is accepted.
        // Every subsequent trial is invalid or on the far side of a jump.
        let (solution, state) = minimize_bounded(vec![0.], &[0.], &[1.], 10, 1e-8, |x, g| {
            if x[0] > 0.75 {
                return Err("outside the domain");
            }
            g[0] = -1.;
            let loss = if x[0] > 0.5 { 10. } else { 1. - x[0] };
            Ok((loss, Box::new(x[0])))
        })?;
        assert_eq!(solution.iterations, 1);
        assert_eq!(solution.params, [0.5]);
        assert_eq!(*state, solution.params[0]);
        Ok(())
    }
}
