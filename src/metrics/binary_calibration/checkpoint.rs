//! Check sufficient statistics without normalizing the saved summation state.
use super::{Bin, BinaryCalibration, Sum, squared_error};
use crate::Result;
use serde::{
    Deserialize, Deserializer,
    de::{Error, SeqAccess, Visitor},
};
use std::fmt;

// Enforce the allocation limit while decoding, even for a sequence with no
// length prefix. The sequence length is the only stored bin configuration.
fn read_bins<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<Vec<Bin>, D::Error> {
    struct Bins;
    impl<'de> Visitor<'de> for Bins {
        type Value = Vec<Bin>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(
                f,
                "at most {} calibration bins",
                BinaryCalibration::MAX_BINS
            )
        }

        fn visit_seq<A: SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> std::result::Result<Vec<Bin>, A::Error> {
            let size = seq.size_hint().unwrap_or(0);
            if size > BinaryCalibration::MAX_BINS {
                return Err(A::Error::invalid_length(size, &self));
            }
            let mut bins = Vec::with_capacity(size);
            while let Some(bin) = seq.next_element()? {
                if bins.len() == BinaryCalibration::MAX_BINS {
                    return Err(A::Error::invalid_length(bins.len() + 1, &self));
                }
                bins.push(bin);
            }
            Ok(bins)
        }
    }
    d.deserialize_seq(Bins)
}

impl<'de> Deserialize<'de> for BinaryCalibration {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename = "BinaryCalibration", deny_unknown_fields)]
        struct Snapshot {
            rows: usize,
            loss: Sum,
            #[serde(deserialize_with = "read_bins")]
            bins: Vec<Bin>,
        }

        let Snapshot { rows, loss, bins } = Snapshot::deserialize(d)?;
        let edges = Self::uniform_edges(bins.len()).map_err(D::Error::custom)?;
        let state = Self {
            rows,
            loss,
            edges,
            bins,
        };
        state.validate().map_err(D::Error::custom)?;
        Ok(state)
    }
}

impl Sum {
    fn checked_total(self, count: usize) -> Result<f64> {
        let n = count as f64;
        let total = self.value + self.correction;
        // Each input and merge contributes O(epsilon) relative rounding to
        // the leading sum. Allow linear growth, but never arbitrary cancellation.
        let relative = (4. * n * f64::EPSILON).min(1.);
        if !self.value.is_finite()
            || !self.correction.is_finite()
            || self.value < 0.
            || !(0.0..=n).contains(&total)
            || (count <= 1 && self.correction != 0.)
            || self.correction.abs() > relative * self.value.min(total)
        {
            return Err("invalid compensated calibration sum");
        }
        Ok(total)
    }

    // Distance from count * edge. Avoid rounding the corrected mean onto
    // the wrong side of an edge. Even count itself can round above 2^53.
    fn excess(self, count: usize, edge: f64) -> f64 {
        let n = count as f64;
        let tail = (count as i128 - n as i128) as f64;
        let difference = (-n).mul_add(edge, self.value) + self.correction;
        (-tail).mul_add(edge, difference)
    }
}

impl Bin {
    fn loss_bounds(&self, lo: f64, hi: f64) -> Result<(f64, f64)> {
        if self.positives > self.count {
            return Err("invalid calibration positive count");
        }
        let sum = self.probability.checked_total(self.count)?;
        if self.count == 0 {
            return Ok((0., 0.));
        }
        if self.count == 1 {
            if !(lo..=hi).contains(&sum) {
                return Err("forecast outside calibration bin");
            }
            let loss = squared_error(self.positives, sum)?;
            return Ok((loss, loss));
        }

        // Neumaier's low component is itself summed in floating point.
        // Allow second-order error in the aggregate, capped at a few ulps
        // so a very large count cannot disable the support check.
        let roundoff = (4. * self.count as f64 * f64::EPSILON)
            .powi(2)
            .min(8. * f64::EPSILON)
            * sum;
        let above = self.probability.excess(self.count, lo);
        let below = -self.probability.excess(self.count, hi);
        if above < -roundoff || below < -roundoff {
            return Err("probability sum outside calibration bin");
        }

        let width = hi - lo;
        let positives = self.positives as f64;
        let negatives = (self.count - self.positives) as f64;
        // Start with negatives at lo and positives at hi. To minimize
        // squared error, spread the required change evenly over the group
        // that can move in that direction. Subtract the positive baseline
        // before rounding: in a single bin, sum(p) can be almost sum(y).
        let change = (-negatives).mul_add(lo, self.probability.excess(self.positives, hi));
        let (mut min, mut max) = (0., 0.);
        for (n, base, required, available) in [
            (negatives, lo, change, above),
            (positives, 1. - hi, -change, below),
        ] {
            if n == 0. {
                continue;
            }
            let least = (required - roundoff).clamp(0., n * width);
            min += n * (base + least / n).powi(2);

            // For the maximum, move negatives up before positives. By
            // convexity, all but at most one forecast are at an endpoint.
            let most = (available + roundoff).clamp(0., n * width);
            let partial = most % width;
            max += n * base.powi(2)
                + (most - partial) * (2. * base + width)
                + partial * (2. * base + partial);
        }
        Ok((min, max))
    }
}

impl BinaryCalibration {
    fn validate(&self) -> Result<()> {
        let loss = self.loss.checked_total(self.rows)?;
        let mut remaining = self.rows;
        let (mut min, mut max) = (Sum::default(), Sum::default());
        let mut lo = 0.;
        for (i, bin) in self.bins.iter().enumerate() {
            remaining = remaining
                .checked_sub(bin.count)
                .ok_or("calibration count overflow")?;
            let hi = self.edges.get(i).copied().unwrap_or(1.);
            let (lower, upper) = bin.loss_bounds(lo, hi)?;
            min.add(lower);
            max.add(upper);
            lo = hi.next_up();
        }
        if remaining != 0 {
            return Err("inconsistent calibration count");
        }
        // A singleton has no summation error. Otherwise allow rounding in
        // the bounds and the squared residuals, including gradual underflow.
        let tolerance = if self.rows <= 1 {
            0.
        } else {
            32. * f64::EPSILON * loss + 4. * self.rows as f64 * f64::from_bits(1)
        };
        if loss + tolerance < min.value + min.correction
            || loss - tolerance > max.value + max.correction
        {
            return Err("Brier loss incompatible with calibration bins");
        }
        Ok(())
    }
}
