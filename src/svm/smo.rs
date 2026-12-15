//! Pair coordinate descent with a conserved signed sum. Each variable
//! contributes u to its sample's coefficient and -target*u to the objective.
use super::{Kernel, KernelOptions, SolverStatus, kernel::value};
use crate::{Result, Vector, csr::Features};
use std::collections::VecDeque;

mod sigmoid;

pub(super) struct Variable {
    row: usize,
    target: f64,
    lower: f64,
    upper: f64,
    u: f64,
}

impl Variable {
    pub fn new(row: usize, target: f64, sign: f64, c: f64) -> Self {
        Self {
            row,
            target,
            lower: if sign < 0. { -c } else { 0. },
            upper: if sign > 0. { c } else { 0. },
            u: 0.,
        }
    }
}

// Fill a feasible capped simplex, starting at a vertex. Use the exact
// bounds for a saturated simplex rather than subtracting rounded weights.
pub(super) fn fill(vars: &mut [Variable], mass: f64) -> Result<()> {
    let capacity: f64 = vars.iter().map(|v| v.upper - v.lower).sum();
    // A feasible boundary such as 0.14 * 100 / 2 can round above 7.
    let saturated = (mass - capacity).abs() <= 8. * f64::EPSILON * capacity;
    if !mass.is_finite() || mass <= 0. || !capacity.is_finite() || (mass > capacity && !saturated) {
        return Err("infeasible dual mass; check nu and weights");
    }
    let mut remaining = mass;
    for v in vars {
        let cap = v.upper - v.lower;
        let amount = if saturated { cap } else { remaining.min(cap) };
        v.u = if v.lower < 0. { -amount } else { amount };
        remaining -= amount;
    }
    Ok(())
}

// A cache entry is a row of the current binary subproblem, not a row
// per dual variable (SVR has two per sample). Recycle the LRU allocation.
struct Rows<'a, T> {
    x: Features<'a>,
    ids: &'a [usize],
    kernel: Kernel,
    capacity: usize,
    cache: VecDeque<(usize, Vec<T>)>,
    // An empty list admits rows immediately. Otherwise stream the first
    // visit so a scan of one-use rows does not evict reused rows.
    defer: Vec<bool>,
}

impl Rows<'_, f64> {
    fn add(&mut self, i: usize, step: f64, scores: &mut [f64]) {
        self.visit(i, std::convert::identity, |j, k| scores[j] += step * k);
    }
}

impl<'a, T: Copy + Default> Rows<'a, T> {
    fn new(x: Features<'a>, ids: &'a [usize], kernel: Kernel, bytes: usize) -> Self {
        Self {
            x,
            ids,
            kernel,
            capacity: bytes / size_of::<T>() / ids.len(),
            cache: VecDeque::new(),
            defer: Vec::new(),
        }
    }

    fn entry(&self, i: usize, j: usize) -> f64 {
        value(self.kernel, self.x, self.ids[i], self.x, self.ids[j])
    }

    fn visit(&mut self, i: usize, pack: impl Fn(f64) -> T, mut apply: impl FnMut(usize, T)) {
        if self.capacity == 0 || self.defer.get_mut(i).is_some_and(std::mem::take) {
            for j in 0..self.ids.len() {
                apply(j, pack(self.entry(i, j)));
            }
            return;
        }
        let row = if let Some(pos) = self.cache.iter().position(|(k, _)| *k == i) {
            self.cache.remove(pos).unwrap().1
        } else {
            let mut row = if self.cache.len() == self.capacity {
                self.cache.pop_back().unwrap().1
            } else {
                vec![T::default(); self.ids.len()]
            };
            for (j, v) in row.iter_mut().enumerate() {
                *v = pack(self.entry(i, j));
            }
            row
        };
        for (j, &k) in row.iter().enumerate() {
            apply(j, k);
        }
        self.cache.push_front((i, row));
    }
}

// KKT requires max(target - score) on increasable coordinates to be
// <= min(target - score) on decreasable ones. Any bias in between works.
struct Pair {
    inc: usize,
    dec: usize,
    high: f64,
    low: f64,
}

impl Pair {
    fn select(vars: &[Variable], scores: &[f64]) -> Result<Self> {
        let mut pair = Self {
            inc: 0,
            dec: 0,
            high: f64::NEG_INFINITY,
            low: f64::INFINITY,
        };
        for (i, v) in vars.iter().enumerate() {
            let r = v.target - scores[v.row];
            if !r.is_finite() {
                return Err("nonfinite kernel gradient; rescale inputs");
            }
            if v.u < v.upper && r > pair.high {
                pair.high = r;
                pair.inc = i;
            }
            if v.u > v.lower && r < pair.low {
                pair.low = r;
                pair.dec = i;
            }
        }
        Ok(pair)
    }

    fn gap(&self) -> f64 {
        (self.high - self.low).max(0.)
    }

    fn bias(&self) -> f64 {
        // At full mass only one side of the KKT interval is finite.
        if !self.high.is_finite() {
            self.low
        } else if !self.low.is_finite() {
            self.high
        } else {
            self.high.midpoint(self.low)
        }
    }
}

fn coefficients(vars: &[Variable], n: usize) -> Vector {
    let mut coef = Vector::zeros(n);
    for v in vars {
        coef[v.row] += v.u;
    }
    coef
}

pub(super) struct Solution {
    pub coef: Vector,
    pub intercept: f64,
    // Half the difference of the positive and negative KKT levels:
    // epsilon for nu-SVR, minus the unnormalized margin for nu-SVC.
    pub half_difference: f64,
    pub status: SolverStatus,
}

pub(super) fn solve(
    x: Features<'_>,
    ids: &[usize],
    kernel: Kernel,
    options: KernelOptions,
    mut vars: Vec<Variable>,
    nu_mass: Option<f64>,
) -> Result<Solution> {
    let n = ids.len();
    // Nu problems additionally fix the positive and negative masses.
    // Pair steps within either block preserve both constraints.
    let split = if let Some(mass) = nu_mass {
        vars.sort_by_key(|v| v.lower < 0.);
        let split = vars.partition_point(|v| v.lower == 0.);
        fill(&mut vars[..split], mass)?;
        fill(&mut vars[split..], mass)?;
        split
    } else {
        vars.len()
    };
    if matches!(kernel, Kernel::Sigmoid { .. }) {
        let mut rows = Rows::new(x, ids, kernel, options.cache_bytes);
        return sigmoid::solve(&mut rows, &mut vars, options);
    }
    let mut rows = Rows::new(x, ids, kernel, options.cache_bytes);
    let mut scores = vec![0.; n];
    let mut n_iter = 0;
    let mut refresh = true;
    loop {
        // Initialize nonzero feasible points and recheck stopping from
        // the returned coefficients, not just the incremental gradient.
        let fresh = refresh;
        if refresh {
            scores.fill(0.);
            for (i, &c) in coefficients(&vars, n).iter().enumerate() {
                if c != 0. {
                    rows.add(i, c, &mut scores);
                }
            }
            refresh = false;
        }
        let mut pair = Pair::select(&vars[..split], &scores)?;
        let mut intercept = pair.bias();
        let mut half_difference = 0.;
        if split < vars.len() {
            let mut other = Pair::select(&vars[split..], &scores)?;
            let second = other.bias();
            half_difference = intercept.midpoint(-second);
            intercept = intercept.midpoint(second);
            if other.gap() > pair.gap() {
                other.inc += split;
                other.dec += split;
                pair = other;
            }
        }
        let violation = pair.gap();
        if !violation.is_finite() {
            return Err("kernel violation overflow");
        }
        let converged = violation <= options.tol;
        if converged || n_iter == options.max_iter {
            if !fresh {
                refresh = true;
                continue;
            }
            return Ok(Solution {
                coef: coefficients(&vars, n),
                intercept,
                half_difference,
                status: SolverStatus {
                    n_iter,
                    violation,
                    converged,
                },
            });
        }
        let (a, b) = (pair.inc, pair.dec);
        let (i, j) = (vars[a].row, vars[b].row);
        let room = vars[a].upper - vars[a].u;
        let available = vars[b].u - vars[b].lower;
        let cross = rows.entry(i, j);
        let (ii, jj) = (rows.entry(i, i), rows.entry(j, j));
        let curvature = (ii - cross) + (jj - cross);
        if !curvature.is_finite() {
            return Err("kernel curvature overflow");
        }
        if curvature < -16. * f64::EPSILON * ii.max(jj).max(cross.abs()) {
            return Err("negative curvature; expected a positive semidefinite kernel");
        }
        // Coincident feature maps leave a linear subproblem. Move all
        // the way to the blocking bound rather than dividing by zero.
        let limit = room.min(available);
        let step = if curvature > 0. {
            limit.min(violation / curvature)
        } else {
            limit
        };
        vars[a].u = if step == room {
            vars[a].upper
        } else {
            (vars[a].u + step).min(vars[a].upper)
        };
        vars[b].u = if step == available {
            vars[b].lower
        } else {
            (vars[b].u - step).max(vars[b].lower)
        };
        rows.add(i, step, &mut scores);
        rows.add(j, -step, &mut scores);
        n_iter += 1;
    }
}
