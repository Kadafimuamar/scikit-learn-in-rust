//! Mergeable weighted errors. Store one summary per output, independent of row count.
use crate::{
    Axis, Matrix, Result, Vector,
    sample_weight::{self, Rules},
};
use ndarray::ArrayView2;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RegressionMetric {
    Mae,
    /// Mean asymmetric absolute error at a quantile in [0, 1].
    Pinball(f64),
    Mse,
    Rmse,
    /// Relative error as a fraction, using machine epsilon for zero targets.
    Mape,
    R2,
    ExplainedVariance,
}

// Use `&` so independent summary checks can run together on the common valid path.
fn finite_nonnegative(v: f64) -> bool {
    v.is_finite() & (v >= 0.)
}

// Keep the mean relative to the first nonzero-weight value. A large
// constant offset then cancels before any small increments are added.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct Moments {
    base: f64,
    offset: f64,
    scatter: f64,
}

impl Moments {
    fn is_valid(&self) -> bool {
        self.base.is_finite() & self.offset.is_finite() & finite_nonnegative(self.scatter)
    }

    fn merge(&mut self, other: Self, fraction: f64, correction: f64) {
        let d = (other.base - self.base) + (other.offset - self.offset);
        self.offset += fraction * d;
        self.scatter += other.scatter + correction * d * d;
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct Output {
    truth: Moments,
    error: Moments,
    // Store the two sides separately. This avoids subtracting nearly
    // equal sums for extreme quantiles and allows scoring any q after merging.
    under: f64,
    over: f64,
    squared: f64,
    relative: f64,
}

impl Output {
    #[inline]
    fn validate(&self) -> Result<()> {
        let valid = self.truth.is_valid()
            & self.error.is_valid()
            & finite_nonnegative(self.under)
            & finite_nonnegative(self.over)
            & finite_nonnegative(self.squared)
            & finite_nonnegative(self.relative);
        if !valid {
            return Err("regression summary overflow; rescale targets or weights");
        }
        Ok(())
    }

    fn observation(y: f64, p: f64, w: f64) -> Self {
        let d = y - p;
        Self {
            truth: Moments {
                base: y,
                ..Default::default()
            },
            error: Moments {
                base: d,
                ..Default::default()
            },
            under: w * d.max(0.),
            over: w * (-d).max(0.),
            squared: w * d * d,
            relative: (w * d.abs()) / y.abs().max(f64::EPSILON),
        }
    }
    fn merge(&mut self, other: Self, fraction: f64, correction: f64) {
        self.truth.merge(other.truth, fraction, correction);
        self.error.merge(other.error, fraction, correction);
        self.under += other.under;
        self.over += other.over;
        self.squared += other.squared;
        self.relative += other.relative;
    }

    // Check even excluded rows, but skip their residuals: two finite
    // values can have a difference outside the range of f64.
    #[inline]
    fn observe(&mut self, y: f64, p: f64, weight: f64, mass: f64, fraction: f64) -> Result<()> {
        if !(y.is_finite() & p.is_finite()) {
            return Err("expected finite observations and predictions");
        }
        if weight > 0. {
            let row = Self::observation(y, p, weight);
            if mass == 0. {
                *self = row;
            } else {
                self.merge(row, fraction, mass * fraction);
            }
        }
        Ok(())
    }

    #[inline]
    fn try_merge(&mut self, other: Self, fraction: f64, correction: f64) -> Result<()> {
        let mut next = *self;
        next.merge(other, fraction, correction);
        next.validate()?;
        *self = next;
        Ok(())
    }
}

/// Weighted per-target metrics for dense regression batches. Clone or merge
/// this state rather than concatenating predictions. A default state is empty.
/// The `serde` feature supports resuming finite summaries, including
/// all-zero-weight batches, without saving the individual samples.
#[derive(Clone, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct RegressionStats {
    rows: usize,
    mass: f64,
    outputs: Vec<Output>,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for RegressionStats {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct Snapshot {
            rows: usize,
            mass: f64,
            outputs: Vec<Output>,
        }
        let Snapshot {
            rows,
            mass,
            outputs,
        } = Snapshot::deserialize(d)?;
        if !finite_nonnegative(mass)
            || (rows == 0) != outputs.is_empty()
            || (rows == 0 && mass != 0.)
            || outputs
                .iter()
                .any(|o| o.validate().is_err() || (mass == 0. && *o != Output::default()))
        {
            return Err(serde::de::Error::custom(
                "invalid regression metric summary",
            ));
        }
        Ok(Self {
            rows,
            mass,
            outputs,
        })
    }
}

impl RegressionStats {
    pub fn from_batch(y: &Matrix, predicted: &Matrix) -> Result<Self> {
        Self::from_views(y.view(), predicted.view(), None)
    }

    pub fn from_weighted(y: &Matrix, predicted: &Matrix, weight: &Vector) -> Result<Self> {
        Self::from_views(y.view(), predicted.view(), Some(weight))
    }

    pub fn from_vectors(y: &Vector, predicted: &Vector) -> Result<Self> {
        Self::from_views(
            y.view().insert_axis(Axis(1)),
            predicted.view().insert_axis(Axis(1)),
            None,
        )
    }

    fn from_views(
        y: ArrayView2<'_, f64>,
        p: ArrayView2<'_, f64>,
        w: Option<&Vector>,
    ) -> Result<Self> {
        if y.is_empty() || y.dim() != p.dim() {
            return Err("expected matching nonempty regression arrays");
        }
        let batch = Rules {
            zero_mass: true,
            ..Rules::POSITIVE
        };
        sample_weight::check(w, y.nrows(), batch)?;
        let mut state = Self {
            rows: y.nrows(),
            mass: 0.,
            outputs: vec![Output::default(); y.ncols()],
        };
        let step = |i: usize, previous: f64| {
            let weight = w.map_or(1., |weights| weights[i]);
            let mass = previous + weight;
            let fraction = if weight == 0. { 0. } else { weight / mass };
            (weight, mass, fraction)
        };
        // A single target needs no row views or inner column loop. Keep
        // logical order even when one of the inputs has a negative stride.
        if let ([out], Some(a), Some(b)) =
            (state.outputs.as_mut_slice(), y.as_slice(), p.as_slice())
        {
            let mut summary = Output::default();
            for (i, (&v, &u)) in a.iter().zip(b).enumerate() {
                let (weight, mass, fraction) = step(i, state.mass);
                summary.observe(v, u, weight, state.mass, fraction)?;
                state.mass = mass;
            }
            *out = summary;
        } else {
            for (i, (a, b)) in y.rows().into_iter().zip(p.rows()).enumerate() {
                let (weight, mass, fraction) = step(i, state.mass);
                for ((&v, &u), out) in a.iter().zip(b).zip(&mut state.outputs) {
                    out.observe(v, u, weight, state.mass, fraction)?;
                }
                state.mass = mass;
            }
        }
        if !state.mass.is_finite() {
            return Err("sample weight overflow");
        }
        // The batch is still private. Check its summaries once, outside the row loop.
        state.outputs.iter().try_for_each(Output::validate)?;
        Ok(state)
    }

    pub fn count(&self) -> usize {
        self.rows
    }
    pub fn weight_sum(&self) -> f64 {
        self.mass
    }

    pub fn partial_fit(&mut self, y: &Matrix, predicted: &Matrix) -> Result<()> {
        self.merge(&Self::from_batch(y, predicted)?)
    }

    /// Accumulate a single observed value and its prediction with unit weight.
    /// After the first sample this reuses the single-output summary.
    pub fn partial_fit_one(&mut self, y: f64, predicted: f64) -> Result<()> {
        if !y.is_finite() || !predicted.is_finite() {
            return Err("expected finite observations and predictions");
        }
        let row = Output::observation(y, predicted, 1.);
        if self.mass == 0. || self.outputs.len() != 1 {
            return self.merge_outputs(1, 1., &[row]);
        }
        let (rows, mass) = self.checked_totals(1, 1.)?;
        let fraction = 1. / mass;
        self.outputs[0].try_merge(row, fraction, self.mass * fraction)?;
        self.rows = rows;
        self.mass = mass;
        Ok(())
    }

    /// A batch with zero weight contributes to the row count but not the
    /// scores. The combined state must have positive mass before scoring.
    pub fn partial_fit_with_sample_weight(
        &mut self,
        y: &Matrix,
        predicted: &Matrix,
        weight: &Vector,
    ) -> Result<()> {
        self.merge(&Self::from_weighted(y, predicted, weight)?)
    }

    pub fn merge(&mut self, other: &Self) -> Result<()> {
        self.merge_outputs(other.rows, other.mass, &other.outputs)
    }

    fn checked_totals(&self, count: usize, weight: f64) -> Result<(usize, f64)> {
        let rows = self
            .rows
            .checked_add(count)
            .ok_or("sample count overflow")?;
        let mass = self.mass + weight;
        if !mass.is_finite() {
            return Err("sample weight overflow");
        }
        Ok((rows, mass))
    }

    fn merge_outputs(&mut self, count: usize, weight: f64, outputs: &[Output]) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        if self.rows != 0 && outputs.len() != self.outputs.len() {
            return Err("inconsistent target count");
        }
        let (rows, mass) = self.checked_totals(count, weight)?;
        if self.mass == 0. {
            // The incoming output may be a fresh observation from partial_fit_one.
            outputs.iter().try_for_each(Output::validate)?;
            self.outputs.clear();
            self.outputs.extend_from_slice(outputs);
        } else if weight > 0. {
            let fraction = weight / mass;
            let correction = self.mass * fraction;
            if let ([a], [b]) = (self.outputs.as_mut_slice(), outputs) {
                a.try_merge(*b, fraction, correction)?;
            } else {
                // Preflight every column before writing any, without a scratch vector.
                for (mut next, &b) in self.outputs.iter().copied().zip(outputs) {
                    next.merge(b, fraction, correction);
                    next.validate()?;
                }
                for (a, &b) in self.outputs.iter_mut().zip(outputs) {
                    a.merge(b, fraction, correction);
                }
            }
        }
        self.rows = rows;
        self.mass = mass;
        Ok(())
    }

    /// Compute each output independently. For a constant target `force_finite`
    /// maps the undefined perfect score to 1 and a nonzero numerator to 0.
    pub fn raw_values(&self, metric: RegressionMetric, force_finite: bool) -> Result<Vector> {
        use RegressionMetric::*;
        if self.mass == 0. {
            return Err("scores require positive sample mass");
        }
        if metric == R2 && self.rows < 2 {
            return Ok(Vector::from_elem(self.outputs.len(), f64::NAN));
        }
        let mut scores = Vector::zeros(self.outputs.len());
        for (value, out) in scores.iter_mut().zip(&self.outputs) {
            *value = match metric {
                Mae => (out.under + out.over) / self.mass,
                Pinball(q) if (0.0..=1.).contains(&q) => {
                    (q * out.under + (1. - q) * out.over) / self.mass
                }
                Pinball(_) => return Err("expected a quantile in [0, 1]"),
                Mse => out.squared / self.mass,
                Rmse => (out.squared / self.mass).sqrt(),
                Mape => out.relative / self.mass,
                R2 | ExplainedVariance => {
                    let loss = if metric == R2 {
                        out.squared
                    } else {
                        out.error.scatter
                    };
                    let total = out.truth.scatter;
                    if !loss.is_finite() || !total.is_finite() {
                        return Err("regression scatter overflow");
                    }
                    if total == 0. && force_finite {
                        f64::from(loss == 0.)
                    } else {
                        1. - loss / total
                    }
                }
            };
            if !value.is_finite() && (force_finite || !matches!(metric, R2 | ExplainedVariance)) {
                return Err("regression score overflow; rescale targets");
            }
        }
        Ok(scores)
    }

    /// Uniform mean. In particular, RMSE takes the square root *before*
    /// averaging over outputs.
    pub fn score(&self, metric: RegressionMetric) -> Result<f64> {
        self.average(metric, true, None)
    }

    pub fn average(
        &self,
        metric: RegressionMetric,
        force_finite: bool,
        output_weights: Option<&Vector>,
    ) -> Result<f64> {
        let values = self.raw_values(metric, force_finite)?;
        let Some(w) = output_weights else {
            return Ok(values.mean().unwrap());
        };
        let sum = w.sum();
        if w.len() != values.len() || !sum.is_finite() || sum <= 0. || w.iter().any(|v| *v < 0.) {
            return Err("expected nonnegative output weights with positive finite mass");
        }
        Ok(values.dot(&(w / sum)))
    }

    pub fn variance_weighted(&self, metric: RegressionMetric, force_finite: bool) -> Result<f64> {
        if !matches!(
            metric,
            RegressionMetric::R2 | RegressionMetric::ExplainedVariance
        ) {
            return Err("variance weighting requires R2 or explained variance");
        }
        let weights = Vector::from_iter(self.outputs.iter().map(|o| o.truth.scatter));
        self.average(
            metric,
            force_finite,
            weights.iter().any(|&v| v > 0.).then_some(&weights),
        )
    }
}

pub fn r2_score(y: &Vector, predicted: &Vector) -> Result<f64> {
    RegressionStats::from_vectors(y, predicted)?.score(RegressionMetric::R2)
}
pub fn explained_variance_score(y: &Vector, predicted: &Vector) -> Result<f64> {
    RegressionStats::from_vectors(y, predicted)?.score(RegressionMetric::ExplainedVariance)
}
pub fn mean_absolute_percentage_error(y: &Vector, predicted: &Vector) -> Result<f64> {
    RegressionStats::from_vectors(y, predicted)?.score(RegressionMetric::Mape)
}
pub fn mean_pinball_loss(y: &Vector, predicted: &Vector, quantile: f64) -> Result<f64> {
    RegressionStats::from_vectors(y, predicted)?.score(RegressionMetric::Pinball(quantile))
}
