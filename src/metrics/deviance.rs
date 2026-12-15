//! Unit deviances shared by regression scores and generalized linear models.
use crate::{
    Result, Vector, array_all,
    sample_weight::{self, Rules},
};

/// Half the unit deviance, including the target-only term so a perfect
/// prediction has zero loss. `mu` must be positive unless `power == 0`.
#[inline]
pub(crate) fn half(y: f64, mu: f64, power: f64) -> f64 {
    if power == 0. {
        let delta = mu - y;
        return 0.5 * delta * delta;
    }
    positive_mean_half(y, mu, power)
}

fn positive_mean_half(y: f64, mu: f64, power: f64) -> f64 {
    let delta = mu - y;
    if delta == 0. {
        return 0.;
    }
    if power == 1.5 {
        let root = mu.sqrt();
        return 2. * (root - y.sqrt()).powi(2) / root;
    }
    if power == 3. {
        return 0.5 * (delta / mu).powi(2) / y;
    }
    let (a, b) = (2. - power, 1. - power);
    if y <= 0. {
        // For negative powers the target-only term uses max(y,0).
        if y == 0. {
            return mu.powf(a) / a;
        }
        return mu.powf(a) / a - y * mu.powf(b) / b;
    }
    let r = delta / y;
    if r.abs() * (1. + power.abs()) < 1e-4 {
        // Integrate (t-y)/t^power near the minimum; avoids subtracting
        // first-order terms to get a second-order quantity.
        return r * r * y.powf(a) * (0.5 - r * power * (1. / 3. - r * (power + 1.) / 8.));
    }
    let log_ratio = || {
        if r.abs() < 0.5 {
            r.ln_1p()
        } else {
            mu.ln() - y.ln()
        }
    };
    if power == 1. {
        return delta - y * log_ratio();
    }
    if power == 2. {
        return log_ratio() - delta / mu;
    }
    if a.abs().min(b.abs()) < 1e-3 {
        // Rewrite using expm1 to stay continuous near Poisson and Gamma.
        let t = log_ratio();
        return y.powf(a) * ((a * t).exp_m1() / a - (b * t).exp_m1() / b);
    }
    y.powf(a) / (a * b) - y * mu.powf(b) / b + mu.powf(a) / a
}

/// A validated target and optional nonnegative weights. Normalization makes
/// both the data loss and the regularization invariant to weight units.
pub(crate) struct Targets<'a> {
    pub y: &'a Vector,
    weights: Option<&'a Vector>,
    mass: f64,
    pub power: f64,
}
impl<'a> Targets<'a> {
    pub fn new(y: &'a Vector, w: Option<&'a Vector>, power: f64) -> Result<Self> {
        if !power.is_finite()
            || y.is_empty()
            || !array_all(y.view(), |v| {
                v.is_finite() & ((power <= 0.) | (v >= 0.)) & ((power < 2.) | (v > 0.))
            })
        {
            return Err("invalid targets for the requested Tweedie power");
        }
        let mass = sample_weight::check(w, y.len(), Rules::FINITE_MASS)?;
        Ok(Self {
            y,
            weights: w,
            mass,
            power,
        })
    }
    pub fn weight(&self, i: usize) -> f64 {
        self.weights.map_or(1., |w| w[i]) / self.mass
    }
    pub fn mean(&self) -> f64 {
        let mut mean = 0.;
        let mut mass = 0.;
        for (i, &y) in self.y.iter().enumerate() {
            let w = self.weight(i);
            if w == 0. {
                continue;
            }
            mass += w;
            mean += (y - mean) * (w / mass);
        }
        mean
    }
    fn deviance(&self, predicted: &Vector) -> Result<f64> {
        if predicted.len() != self.y.len()
            || !array_all(predicted.view(), |v| {
                v.is_finite() & ((self.power == 0.) | (v > 0.))
            })
        {
            return Err("expected one finite prediction per target, positive for nonzero power");
        }
        let mut loss = 0.;
        // The domain checks above include excluded rows. For the loss
        // itself, read the pair only if its normalized weight contributes.
        for i in 0..self.y.len() {
            let w = self.weight(i);
            if w > 0. {
                loss += w * half(self.y[i], predicted[i], self.power);
            }
        }
        let result = 2. * loss;
        if !result.is_finite() {
            return Err("deviance overflow; rescale targets");
        }
        Ok(result)
    }
    pub fn score(&self, predicted: &Vector) -> Result<f64> {
        let loss = self.deviance(predicted)?;
        if self.y.len() < 2 {
            return Ok(f64::NAN);
        }
        let mean = self.mean();
        if self.power != 0. && mean <= 0. {
            return Ok(if mean == 0. && self.power > 0. && loss > 0. {
                f64::NEG_INFINITY
            } else {
                f64::NAN
            });
        }
        let mut baseline = 0.;
        for (i, &y) in self.y.iter().enumerate() {
            let w = self.weight(i);
            if w > 0. {
                baseline += w * half(y, mean, self.power);
            }
        }
        Ok(1. - loss / (2. * baseline))
    }
}

fn metric<'a>(y: &'a Vector, weight: Option<&'a Vector>, power: f64) -> Result<Targets<'a>> {
    if power > 0. && power < 1. {
        return Err("Tweedie distributions require power <= 0 or power >= 1");
    }
    Targets::new(y, weight, power)
}

/// Weighted by observation count. Power zero equals mean squared error.
pub fn mean_tweedie_deviance(y: &Vector, predicted: &Vector, power: f64) -> Result<f64> {
    metric(y, None, power)?.deviance(predicted)
}
pub fn mean_tweedie_deviance_with_sample_weight(
    y: &Vector,
    predicted: &Vector,
    power: f64,
    weight: &Vector,
) -> Result<f64> {
    metric(y, Some(weight), power)?.deviance(predicted)
}
pub fn mean_poisson_deviance(y: &Vector, predicted: &Vector) -> Result<f64> {
    mean_tweedie_deviance(y, predicted, 1.)
}
pub fn mean_gamma_deviance(y: &Vector, predicted: &Vector) -> Result<f64> {
    mean_tweedie_deviance(y, predicted, 2.)
}
/// Fraction of deviance explained relative to always predicting the mean.
/// Undefined for a single observation or a perfect constant baseline.
pub fn d2_tweedie_score(y: &Vector, predicted: &Vector, power: f64) -> Result<f64> {
    metric(y, None, power)?.score(predicted)
}
pub fn d2_tweedie_score_with_sample_weight(
    y: &Vector,
    predicted: &Vector,
    power: f64,
    weight: &Vector,
) -> Result<f64> {
    metric(y, Some(weight), power)?.score(predicted)
}
