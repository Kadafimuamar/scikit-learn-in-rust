//! Constant-space reductions for unweighted regression vectors. Rescaling
//! protects the exponent range; both passes still round in `f64`, so very
//! small terms in a mixed-scale batch can be lost.
use crate::{Result, Vector};

mod ceiling;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Loss {
    Mae,
    Mse,
    Rmse,
}

// Neumaier's correction for a rounded sum (also used for x + (-y)).
fn roundoff(a: f64, b: f64, sum: f64) -> f64 {
    if a.abs() >= b.abs() {
        (a - sum) + b
    } else {
        (b - sum) + a
    }
}

impl Loss {
    fn term(self, d: f64) -> f64 {
        match self {
            Self::Mae => d.abs(),
            Self::Mse | Self::Rmse => d * d,
        }
    }

    #[inline]
    pub(super) fn score(self, actual: &Vector, predicted: &Vector) -> Result<f64> {
        // Keep the original reduction order. Any nonfinite input makes
        // this mean nonfinite, so only the retry needs to check targets.
        let mean = actual
            .iter()
            .zip(predicted)
            .map(|(a, b)| self.term(a - b))
            .sum::<f64>()
            / actual.len() as f64;
        let tiny = self != Self::Mae && mean < f64::MIN_POSITIVE;
        if tiny || !mean.is_finite() || mean >= f64::MAX.next_down() {
            return self.rescaled(actual, predicted, tiny);
        }
        Ok(if self == Self::Rmse {
            mean.sqrt()
        } else {
            mean
        })
    }

    #[cold]
    fn rescaled(self, actual: &Vector, predicted: &Vector, tiny: bool) -> Result<f64> {
        // Scaling down before subtraction bounds |d| by 2^425, so even
        // 2^64 squares fit. For a zero or subnormal mean square, subtract
        // first (equal MAXs must cancel). Scaling up then keeps even
        // (2^-1074 * 2^600)^2 / 2^64 normal.
        let unit = if tiny {
            2_f64.powi(-600)
        } else {
            2_f64.powi(600)
        };
        let scale = unit.recip();
        let (mut sum, mut correction, mut square_tail) = (0., 0., 0.);
        for (&a, &b) in actual.iter().zip(predicted) {
            if !a.is_finite() || !b.is_finite() {
                return Err("expected finite targets");
            }
            if a == b {
                continue;
            }
            let (d, low) = if tiny {
                ((a - b) * scale, 0.)
            } else {
                let (x, y) = (a * scale, b * scale);
                let d = x - y;
                (d, roundoff(x, -y, d))
            };
            let term = self.term(d);
            // A residual just beyond MAX can round back to MAX. Retain
            // the low parts of the subtraction, the square and the sum.
            if self == Self::Mae {
                correction += if d < 0. { -low } else { low };
            } else {
                correction += 2. * d * low + low * low;
                square_tail += d.mul_add(d, -term);
            }
            let next = sum + term;
            correction += roundoff(sum, term, next);
            sum = next;
        }

        // Carry the low parts through division (e.g. averaging five MAXs).
        let n = actual.len() as f64;
        let mean = sum / n;
        let mean = mean + ((-mean).mul_add(n, sum) + correction + square_tail) / n;
        let score = match self {
            Self::Mae => mean * unit,
            Self::Mse => mean * unit * unit,
            Self::Rmse => mean.sqrt() * unit,
        };

        // Even a compensated total cannot distinguish MAX from MAX plus
        // the least subnormal. Only at the ceiling, compare the exact sums.
        if !score.is_finite()
            || (score >= f64::MAX.next_down() && ceiling::exceeded(self, actual, predicted))
        {
            return Err("regression score overflow; rescale targets");
        }
        Ok(score)
    }
}
