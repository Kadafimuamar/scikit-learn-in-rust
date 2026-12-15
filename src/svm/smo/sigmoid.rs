//! The one-class sigmoid dual can have negative pair curvature. Select
//! the second coordinate by predicted decrease, as in LIBSVM. Rejecting a
//! nonpositive curvature and retrying the same pair can stall forever.
use super::{KernelOptions, Result, Rows, Solution, SolverStatus, Variable, coefficients};

pub(super) fn solve(
    rows: &mut Rows<'_>,
    vars: &mut [Variable],
    options: KernelOptions,
) -> Result<Solution> {
    let n = vars.len();
    let diagonal: Vec<_> = (0..n).map(|i| rows.entry(i, i)).collect();
    let mut scores = vec![0.; n];
    for (i, v) in vars.iter().enumerate() {
        if v.u != 0. {
            rows.add(i, v.u, &mut scores);
        }
    }
    let mut row = vec![0.; n];
    let mut n_iter = 0;
    loop {
        // All one-class coordinates are nonnegative, with one per row.
        // Increase the last available coordinate of minimum gradient.
        let (mut i, mut low, mut high) = (0, f64::INFINITY, f64::NEG_INFINITY);
        let (mut free, mut sum) = (0, 0.);
        for (k, (v, &score)) in vars.iter().zip(&scores).enumerate() {
            if !score.is_finite() {
                return Err("nonfinite kernel gradient; rescale inputs");
            }
            if v.u < v.upper && score <= low {
                low = score;
                i = k;
            }
            if v.u > 0. {
                high = high.max(score);
                if v.u < v.upper {
                    sum += score;
                    free += 1;
                }
            }
        }
        let violation = (high - low).max(0.);
        let converged = violation < options.tol;
        if converged || n_iter == options.max_iter {
            let offset = if free > 0 {
                sum / free as f64
            } else if low.is_finite() {
                low.midpoint(high)
            } else {
                high // All available mass is at the upper bounds.
            };
            return Ok(Solution {
                coef: coefficients(vars, n),
                intercept: -offset,
                half_difference: 0.,
                status: SolverStatus {
                    n_iter,
                    violation,
                    converged,
                },
            });
        }

        rows.visit(i, |j, k| row[j] = k);
        let mut best = None;
        let mut gain = -1.;
        for (j, v) in vars.iter().enumerate() {
            let gap = scores[j] - low;
            if v.u == 0. || gap <= 0. {
                continue;
            }
            let curvature = diagonal[i] + diagonal[j] - 2. * row[j];
            // A small positive denominator ranks indefinite directions.
            // The actual step below uses the exact feasible interval.
            let decrease = gap * gap / if curvature > 0. { curvature } else { 1e-12 };
            if decrease >= gain {
                gain = decrease;
                best = Some((j, gap, curvature));
            }
        }
        let (j, gap, curvature) = best.ok_or("no improving sigmoid pair")?;
        let (a, b) = (vars[i].u, vars[j].u);
        let cap = vars[i].upper;
        let room = cap - a;
        // On a flat or concave segment with a downhill slope, the far
        // endpoint minimizes the objective over the feasible interval.
        let limit = room.min(b);
        let step = if curvature > 0. {
            (gap / curvature).min(limit)
        } else {
            limit
        };
        // If both bounds are reached together, tie them within one rounding
        // unit at the cap. A residual of 1e-17 can otherwise create a free
        // support vector and switch the offset from a midpoint to its score.
        (vars[i].u, vars[j].u) = if step == limit && (room - b).abs() <= f64::EPSILON * cap {
            (cap, 0.)
        } else if step == room {
            (cap, b - room)
        } else {
            (a + step, b - step)
        };
        let (di, dj) = (vars[i].u - a, vars[j].u - b);
        if di == 0. && dj == 0. {
            return Err("sigmoid pair step below floating-point resolution");
        }
        rows.visit(j, |k, v| scores[k] += row[k] * di + v * dj);
        n_iter += 1;
    }
}
