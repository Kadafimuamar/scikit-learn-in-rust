//! The sigmoid dual of OneClassSVM can have negative pair curvature.
//! Select the second coordinate by predicted decrease, as in LIBSVM.
//! Rejecting nonpositive curvature and retrying the same pair can stall forever.
use super::{KernelOptions, Result, Rows, Solution, SolverStatus, Variable, coefficients};

// Match LIBSVM's training precision, including when streaming. Diagonal
// values for pair selection and the prediction expansion remain f64.
fn pack(k: f64) -> f32 {
    k as f32
}

fn initial_scores(rows: &mut Rows<'_, f32>, vars: &[Variable], diagonal: &[f64]) -> Vec<f64> {
    // fill() puts all the initial mass on a prefix of the positive caps.
    let active = vars.partition_point(|v| v.u > 0.);
    let mut scores = vec![0.; vars.len()];
    if active > rows.capacity && rows.capacity > 0 {
        // Bound-to-bound moves often touch each row just once. Keep the
        // cache for coordinates selected again by the pair solver.
        rows.defer = vec![true; vars.len()];
    }
    for (i, v) in vars[..active].iter().enumerate() {
        if active <= rows.capacity {
            // Warm the cache when all these rows can be reused.
            rows.visit(i, pack, |j, k| scores[j] += v.u * f64::from(k));
            continue;
        }
        // Otherwise visit the active triangle once. Earlier rows have
        // already contributed to score i. Finish it in the same order as
        // the full sum, adding Kij to both gradients before discarding it.
        let mut score = scores[i] + v.u * f64::from(pack(diagonal[i]));
        for j in i + 1..active {
            let k = f64::from(pack(rows.entry(i, j)));
            scores[j] += v.u * k;
            score += vars[j].u * k;
        }
        scores[i] = score;
        for (j, s) in scores.iter_mut().enumerate().skip(active) {
            *s += v.u * f64::from(pack(rows.entry(i, j)));
        }
    }
    scores
}

pub(super) fn solve(
    rows: &mut Rows<'_, f32>,
    vars: &mut [Variable],
    options: KernelOptions,
) -> Result<Solution> {
    let n = vars.len();
    let diagonal: Vec<_> = (0..n).map(|i| rows.entry(i, i)).collect();
    let mut scores = initial_scores(rows, vars, &diagonal);
    let mut row = vec![0f32; n];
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

        rows.visit(i, pack, |j, k| row[j] = k);
        let mut best = None;
        let mut gain = -1.;
        for (j, v) in vars.iter().enumerate() {
            let gap = scores[j] - low;
            if v.u == 0. || gap <= 0. {
                continue;
            }
            let curvature = diagonal[i] + diagonal[j] - 2. * f64::from(row[j]);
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
        // Clip against the rounded pair sum, as in LIBSVM. Even a single
        // representable value above the cap leaves a free coefficient;
        // snapping it to zero can change the next working set and offset.
        let sum = a + b;
        let step = if curvature > 0. {
            gap / curvature
        } else {
            f64::INFINITY
        };
        (vars[i].u, vars[j].u) = if sum > cap && a + step > cap {
            (cap, sum - cap)
        } else if sum <= cap && step > b {
            (sum, 0.)
        } else {
            (a + step, b - step)
        };
        let (di, dj) = (vars[i].u - a, vars[j].u - b);
        if di == 0. && dj == 0. {
            return Err("sigmoid pair step below floating-point resolution");
        }
        rows.visit(j, pack, |k, v| {
            let (left, right) = (f64::from(row[k]), f64::from(v) * dj);
            // The arm64 reference contracts the first multiply into the
            // addition. The x86-64 wheel rounds both products separately.
            scores[k] += if cfg!(target_arch = "aarch64") {
                left.mul_add(di, right)
            } else {
                left * di + right
            };
        });
        n_iter += 1;
    }
}
