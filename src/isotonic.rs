//! Weighted monotone least squares. The pool-adjacent-violators step is
//! linear after sorting; only the ends of each plateau survive in the fit.
use crate::{
    Result, Vector,
    sample_weight::{self, Rules},
};

#[cfg(feature = "full")]
pub use ferrolearn_linear::isotonic as backend;

#[derive(Clone, Copy, Debug)]
pub enum OutOfBounds {
    Nan,
    Clip,
    Raise,
}

#[derive(Clone, Copy, Debug)]
pub struct IsotonicRegression {
    /// `None` chooses the direction using Spearman rank correlation.
    pub increasing: Option<bool>,
    pub y_min: Option<f64>,
    pub y_max: Option<f64>,
    pub out_of_bounds: OutOfBounds,
}

impl Default for IsotonicRegression {
    fn default() -> Self {
        Self {
            increasing: Some(true),
            y_min: None,
            y_max: None,
            out_of_bounds: OutOfBounds::Nan,
        }
    }
}

pub struct IsotonicModel {
    x: Vector,
    y: Vector,
    pub increasing: bool,
    bounds: OutOfBounds,
}

fn order(x: &Vector) -> Vec<usize> {
    let mut ids: Vec<_> = (0..x.len()).collect();
    ids.sort_unstable_by(|&i, &j| x[i].total_cmp(&x[j]).then(i.cmp(&j)));
    ids
}

// Twice the centered mid-rank, assigning the average rank to ties.
fn ranks(x: &Vector, ids: &[usize]) -> Vector {
    let mut r = Vector::zeros(ids.len());
    let mut start = 0;
    while start < ids.len() {
        let mut end = start + 1;
        while end < ids.len() && x[ids[end]] == x[ids[start]] {
            end += 1;
        }
        let rank = (start + end) as f64 - ids.len() as f64;
        for &i in &ids[start..end] {
            r[i] = rank;
        }
        start = end;
    }
    r
}

#[derive(Clone, Copy)]
struct Block {
    start: usize,
    end: usize,
    mean: f64,
    weight: f64,
}

impl Block {
    fn merge(self, right: Self) -> Result<Self> {
        let weight = self.weight + right.weight;
        if !weight.is_finite() {
            return Err("sample weight overflow");
        }
        let mean = blend(self.mean, right.mean, right.weight / weight);
        Ok(Self {
            start: self.start,
            end: right.end,
            mean,
            weight,
        })
    }
}

fn blend(a: f64, b: f64, t: f64) -> f64 {
    if a.is_sign_positive() == b.is_sign_positive() {
        a + (b - a) * t
    } else {
        a * (1. - t) + b * t
    }
}

// A new observation can only violate the last ordering constraint.
// Each pop permanently removes a boundary, so at most n-1 merges occur.
fn pool(stack: &mut Vec<Block>, mut next: Block, increasing: bool) -> Result<()> {
    while let Some(left) = stack.last() {
        if (increasing && left.mean < next.mean) || (!increasing && left.mean > next.mean) {
            break;
        }
        next = stack.pop().unwrap().merge(next)?;
    }
    stack.push(next);
    Ok(())
}

// Block merges check their own sums, so an overflowing total is only an
// error once two such blocks pool.
fn validate(y: &Vector, weights: Option<&Vector>) -> Result<()> {
    if y.is_empty() || y.iter().any(|v| !v.is_finite()) {
        return Err("expected finite nonempty targets");
    }
    sample_weight::check(weights, y.len(), Rules::POSITIVE)?;
    Ok(())
}

/// Project an already ordered series onto a monotone sequence in O(n).
/// Use [`IsotonicRegression::fit_with_sample_weight`] for unordered data or zero weights.
pub fn isotonic_regression(
    y: &Vector,
    weights: Option<&Vector>,
    increasing: bool,
) -> Result<Vector> {
    validate(y, weights)?;
    let mut stack = Vec::new();
    for (i, &mean) in y.iter().enumerate() {
        let weight = weights.map_or(1., |w| w[i]);
        if weight == 0. {
            return Err("ordered projection needs strictly positive weights");
        }
        pool(
            &mut stack,
            Block {
                start: i,
                end: i,
                mean,
                weight,
            },
            increasing,
        )?;
    }
    let mut out = Vector::zeros(y.len());
    for b in stack {
        out.slice_mut(ndarray::s![b.start..=b.end]).fill(b.mean);
    }
    Ok(out)
}

impl IsotonicRegression {
    pub fn fit(&self, x: &Vector, y: &Vector) -> Result<IsotonicModel> {
        self.train(x, y, None)
    }
    pub fn fit_with_sample_weight(
        &self,
        x: &Vector,
        y: &Vector,
        w: &Vector,
    ) -> Result<IsotonicModel> {
        self.train(x, y, Some(w))
    }
    fn train(&self, x: &Vector, y: &Vector, w: Option<&Vector>) -> Result<IsotonicModel> {
        validate(y, w)?;
        let lo = self.y_min.unwrap_or(f64::NEG_INFINITY);
        let hi = self.y_max.unwrap_or(f64::INFINITY);
        if x.len() != y.len()
            || x.iter().any(|v| !v.is_finite())
            || lo > hi
            || [self.y_min, self.y_max]
                .into_iter()
                .flatten()
                .any(|v| !v.is_finite())
        {
            return Err("expected finite matching input and ordered finite bounds");
        }
        let mut ids = order(x);
        let increasing = self
            .increasing
            .unwrap_or_else(|| ranks(x, &ids).dot(&ranks(y, &order(y))) >= 0.);
        if let Some(w) = w {
            ids.retain(|&i| w[i] > 0.);
        }
        let mut stack = Vec::new();
        let mut i = 0;
        while i < ids.len() {
            let point = |row| Block {
                start: row,
                end: row,
                mean: y[row],
                weight: w.map_or(1., |w| w[row]),
            };
            let mut block = point(ids[i]);
            i += 1;
            // All observations at the same location share one fitted value.
            while i < ids.len() && x[ids[i]] == x[block.start] {
                block = block.merge(point(ids[i]))?;
                i += 1;
            }
            pool(&mut stack, block, increasing)?;
        }
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for b in stack {
            let height = b.mean.clamp(lo, hi);
            for v in [x[b.start], x[b.end]] {
                if xs.last() == Some(&v) {
                    continue;
                }
                let n = ys.len();
                if n >= 2 && ys[n - 1] == height && ys[n - 2] == height {
                    xs[n - 1] = v;
                } else {
                    xs.push(v);
                    ys.push(height);
                }
            }
        }
        Ok(IsotonicModel {
            x: xs.into(),
            y: ys.into(),
            increasing,
            bounds: self.out_of_bounds,
        })
    }
}

impl IsotonicModel {
    pub fn x_thresholds(&self) -> &Vector {
        &self.x
    }
    pub fn y_thresholds(&self) -> &Vector {
        &self.y
    }

    /// Linearly interpolate adjacent thresholds. A single observed location
    /// yields a constant predictor for all finite queries.
    pub fn predict(&self, x: &Vector) -> Result<Vector> {
        if x.is_empty() || x.iter().any(|v| !v.is_finite()) {
            return Err("expected finite queries");
        }
        let knots = self.x.as_slice().unwrap();
        let last = knots.len() - 1;
        if last == 0 {
            return Ok(Vector::from_elem(x.len(), self.y[0]));
        }
        let mut out = Vector::zeros(x.len());
        for (pred, &v) in out.iter_mut().zip(x) {
            if v < knots[0] || v > knots[last] {
                *pred = match self.bounds {
                    OutOfBounds::Clip => self.y[if v < knots[0] { 0 } else { last }],
                    OutOfBounds::Nan => f64::NAN,
                    OutOfBounds::Raise => return Err("query outside training domain"),
                };
                continue;
            }
            let j = knots.partition_point(|&k| k < v);
            if knots[j] == v {
                *pred = self.y[j];
                continue;
            }
            let (a, b) = (knots[j - 1], knots[j]);
            let t = if (b - a).is_finite() {
                (v - a) / (b - a)
            } else {
                (v / 2. - a / 2.) / (b / 2. - a / 2.)
            };
            *pred = blend(self.y[j - 1], self.y[j], t);
        }
        Ok(out)
    }
    pub fn transform(&self, x: &Vector) -> Result<Vector> {
        self.predict(x)
    }
}
