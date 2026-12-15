use crate::{Labels, Result, Vector};

fn loss(actual: usize, probability: f64) -> Result<f64> {
    if !(0.0..=1.0).contains(&probability) {
        return Err("expected finite probabilities in [0, 1]");
    }
    // Match the observed column of scikit-learn's [1 - p, p] before clipping.
    let observed = match actual {
        0 => 1. - probability,
        1 => probability,
        _ => return Err("expected binary labels 0 or 1"),
    };
    Ok(-observed.clamp(f64::EPSILON, 1. - f64::EPSILON).ln())
}

/// Mean negative natural log probability of the observed class, with fixed
/// labels `[0, 1]`. Supply one finite probability of class 1 in `[0, 1]` per
/// label. A nonempty batch may contain just one class. Probabilities are
/// clipped to `[f64::EPSILON, 1 - f64::EPSILON]` before taking logarithms.
pub fn binary_log_loss(actual: &Labels, probability: &Vector) -> Result<f64> {
    let mut state = BinaryLogLoss::new();
    state.partial_fit(actual, probability)?;
    state.log_loss()
}

/// Constant-space, unweighted [`binary_log_loss`] for a stream or its shards.
/// Failed updates and merges leave the state intact.
///
/// With `serde`, both parts of the compensated sum are saved. Use a format
/// that round-trips `f64` and resume in the same update and merge order for
/// identical results. Loading checks the sum against the clipped loss bounds
/// and the size of its rounding correction.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct BinaryLogLoss {
    rows: usize,
    sum: f64,
    correction: f64,
}

impl BinaryLogLoss {
    /// Start an empty stream.
    pub fn new() -> Self {
        Self::default()
    }

    fn add_rows(&mut self, rows: usize) -> Result<()> {
        self.rows = self.rows.checked_add(rows).ok_or("sample count overflow")?;
        Ok(())
    }

    fn add(&mut self, x: f64) {
        // Recover the rounding error even when a new loss dominates the sum.
        let next = self.sum + x;
        let error = if self.sum.abs() >= x.abs() {
            (self.sum - next) + x
        } else {
            (x - next) + self.sum
        };
        // Fold the accumulated error back in, retaining only the part that
        // cannot be represented in the rounded sum (at most half an ulp).
        let tail = self.correction + error;
        self.sum = next + tail;
        self.correction = (next - self.sum) + tail;
    }

    /// Record one binary label and its forecast probability of class 1.
    pub fn partial_fit_one(&mut self, actual: usize, probability: f64) -> Result<()> {
        let value = loss(actual, probability)?;
        self.add_rows(1)?;
        self.add(value);
        Ok(())
    }

    /// Accumulate a nonempty batch in order, committing only after the last row.
    pub fn partial_fit(&mut self, actual: &Labels, probability: &Vector) -> Result<()> {
        if actual.is_empty() || actual.len() != probability.len() {
            return Err("expected two nonempty vectors of equal length");
        }
        let mut next = *self;
        next.add_rows(actual.len())?;
        for (&y, &p) in actual.iter().zip(probability) {
            next.add(loss(y, p)?);
        }
        *self = next;
        Ok(())
    }

    /// Combine totals, including the other shard's rounding correction.
    /// An empty shard contributes nothing.
    pub fn merge(&mut self, other: &Self) -> Result<()> {
        self.add_rows(other.rows)?;
        self.add(other.sum);
        self.add(other.correction);
        Ok(())
    }

    pub fn count(&self) -> usize {
        self.rows
    }

    /// Mean loss in nats. An empty stream has no score.
    pub fn log_loss(&self) -> Result<f64> {
        if self.rows == 0 {
            return Err("cannot score an empty stream");
        }
        Ok(self.sum / self.rows as f64)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for BinaryLogLoss {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(rename = "BinaryLogLoss", deny_unknown_fields)]
        struct Snapshot {
            rows: usize,
            sum: f64,
            correction: f64,
        }

        let Snapshot {
            rows,
            sum,
            correction,
        } = Snapshot::deserialize(d)?;
        let n = rows as f64;
        let min = -(1. - f64::EPSILON).ln() * n;
        let max = -f64::EPSILON.ln() * n;
        // Allow rounding in the aggregate bounds, including conversion of
        // counts above 2^53. Empty and singleton states have no roundoff.
        let valid = if rows <= 1 {
            (min..=max).contains(&sum) && correction == 0.
        } else {
            (min.next_down()..=max.next_up()).contains(&sum) && sum + correction == sum
        };
        if !valid {
            return Err(serde::de::Error::custom("invalid binary log loss summary"));
        }
        Ok(Self {
            rows,
            sum,
            correction,
        })
    }
}
