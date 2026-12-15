//! Random sample consensus for linear regression. Score candidate
//! subsets in draw order so that early stopping is reproducible.
use super::{LinearModel, RegressionData, median};
use crate::{
    Axis, Matrix, Result, Vector, csr::Features, linear_model::MultiLinearModel, mt19937::Mt19937,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RansacLoss {
    AbsoluteError,
    SquaredError,
}

/// Fit weighted least squares to a random subset, keep the largest
/// consensus (breaking ties by mean R²), then refit on that consensus.
#[derive(Clone, Copy, Debug)]
pub struct RANSACRegressor {
    /// Defaults to the number of features plus one.
    pub min_samples: Option<usize>,
    /// Defaults to the median absolute deviation of the target values.
    pub residual_threshold: Option<f64>,
    pub max_trials: usize,
    pub max_skips: usize,
    pub stop_n_inliers: usize,
    pub stop_score: f64,
    pub stop_probability: f64,
    pub loss: RansacLoss,
    pub fit_intercept: bool,
    /// Relative tolerance for subset and consensus least squares.
    pub tol: f64,
    pub seed: u32,
}

impl Default for RANSACRegressor {
    fn default() -> Self {
        Self {
            min_samples: None,
            residual_threshold: None,
            max_trials: 100,
            max_skips: usize::MAX,
            stop_n_inliers: usize::MAX,
            stop_score: f64::INFINITY,
            stop_probability: 0.99,
            loss: RansacLoss::AbsoluteError,
            fit_intercept: true,
            tol: 1e-10,
            seed: 0,
        }
    }
}

#[derive(Debug)]
pub struct RansacFit<M = LinearModel> {
    pub model: M,
    /// Membership is decided by the winning candidate, before refitting.
    pub inlier_mask: Vec<bool>,
    pub residual_threshold: f64,
    pub n_trials: usize,
    pub n_skips_no_inliers: usize,
    pub n_skips_invalid_data: usize,
}

impl<M> std::ops::Deref for RansacFit<M> {
    type Target = M;
    fn deref(&self) -> &M {
        &self.model
    }
}

fn trial_limit(n: usize, k: usize, inliers: usize, probability: f64) -> usize {
    let good = (inliers as f64 / n as f64).powf(k as f64);
    if probability == 0. {
        return 0;
    }
    if good == 0. {
        return usize::MAX;
    }
    let log_miss = |p: f64| (-p).ln_1p().max(f64::EPSILON.ln());
    (log_miss(probability) / log_miss(good)).ceil() as usize
}

impl RANSACRegressor {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_min_samples(mut self, n: usize) -> Self {
        self.min_samples = Some(n);
        self
    }
    pub fn with_residual_threshold(mut self, v: f64) -> Self {
        self.residual_threshold = Some(v);
        self
    }
    pub fn with_max_trials(mut self, n: usize) -> Self {
        self.max_trials = n;
        self
    }
    pub fn with_random_state(mut self, seed: u32) -> Self {
        self.seed = seed;
        self
    }

    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<RansacFit> {
        self.single(x.into(), y, None)
    }
    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        w: &Vector,
    ) -> Result<RansacFit> {
        self.single(x.into(), y, Some(w))
    }
    fn single(&self, x: Features<'_>, y: &Vector, w: Option<&Vector>) -> Result<RansacFit> {
        let fit = self.train(RegressionData::new(x, y.view().insert_axis(Axis(1)), w)?)?;
        Ok(RansacFit {
            model: fit.model.single(),
            inlier_mask: fit.inlier_mask,
            residual_threshold: fit.residual_threshold,
            n_trials: fit.n_trials,
            n_skips_no_inliers: fit.n_skips_no_inliers,
            n_skips_invalid_data: fit.n_skips_invalid_data,
        })
    }

    /// Inlier decisions sum the losses over targets. All responses share
    /// the same consensus and, for dense inputs, the same SVD.
    pub fn fit_multiple<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Matrix,
        weights: Option<&Vector>,
    ) -> Result<RansacFit<MultiLinearModel>> {
        self.train(RegressionData::new(x.into(), y.view(), weights)?)
    }

    fn train(&self, data: RegressionData<'_>) -> Result<RansacFit<MultiLinearModel>> {
        let (n, p) = data.x.shape();
        let k = self.min_samples.unwrap_or(p.saturating_add(1));
        if !(1..=n).contains(&k)
            || self.max_trials == 0
            || self.stop_score.is_nan()
            || !(0.0..=1.).contains(&self.stop_probability)
        {
            return Err(
                "expected a valid subset size, positive trial limit and probability in [0,1]",
            );
        }
        let threshold = self.residual_threshold.unwrap_or_else(|| {
            let mut values: Vec<_> = data.y.iter().copied().collect();
            let center = median(&mut values);
            for v in &mut values {
                *v = (*v - center).abs();
            }
            median(&mut values)
        });
        if !threshold.is_finite() || threshold < 0. {
            return Err("expected a finite nonnegative threshold");
        }
        let mut rng = Mt19937::new(self.seed);
        let mut best = Vec::new();
        let mut candidate = Vec::new();
        let mut best_score = f64::NEG_INFINITY;
        let (mut n_trials, mut skipped) = (0, 0);
        let mut limit = self.max_trials;
        while n_trials < limit {
            n_trials += 1;
            if skipped > self.max_skips {
                break;
            }
            let ids = rng.subset(n, k);
            // A sampled estimator fit must propagate its errors. In
            // particular, zero-mass subsets are not invalid-data skips.
            let fit = data.solve(&ids, self.fit_intercept, self.tol)?;
            let Some(score) = consensus(
                &data,
                &fit,
                self.loss,
                threshold,
                best.len().max(1),
                &mut candidate,
            ) else {
                skipped += 1;
                continue;
            };
            if candidate.len() == best.len() && score < best_score {
                continue;
            }
            best_score = score;
            std::mem::swap(&mut candidate, &mut best);
            limit = limit.min(trial_limit(n, k, best.len(), self.stop_probability));
            if best.len() >= self.stop_n_inliers || score >= self.stop_score {
                break;
            }
        }
        if best.is_empty() {
            return Err("no consensus within the RANSAC trial budget");
        }
        let model = data.solve(&best, self.fit_intercept, self.tol)?;
        let mut inlier_mask = vec![false; n];
        for i in best {
            inlier_mask[i] = true;
        }
        Ok(RansacFit {
            model,
            inlier_mask,
            residual_threshold: threshold,
            n_trials,
            n_skips_no_inliers: skipped,
            n_skips_invalid_data: 0,
        })
    }
}

// Accumulate unweighted R² on inliers only, in one scan. No candidate
// predictions or copies of the inlier feature matrix need to be stored.
fn consensus(
    data: &RegressionData<'_>,
    model: &MultiLinearModel,
    loss: RansacLoss,
    threshold: f64,
    minimum: usize,
    ids: &mut Vec<usize>,
) -> Option<f64> {
    ids.clear();
    let (n, k) = data.y.dim();
    let mut err = Vector::zeros(k);
    let mut mean = Vector::zeros(k);
    let mut total = Vector::zeros(k);
    let mut rss = Vector::zeros(k);
    for i in 0..n {
        if ids.len() + (n - i) < minimum {
            return None;
        }
        err.assign(&model.intercept);
        data.x.visit(i, |j, v| {
            for (a, &b) in err.iter_mut().zip(model.coef.column(j)) {
                *a += v * b;
            }
        });
        err -= &data.y.row(i);
        let residual = match loss {
            RansacLoss::AbsoluteError => err.iter().map(|v| v.abs()).sum(),
            RansacLoss::SquaredError => err.dot(&err),
        };
        if residual <= threshold {
            ids.push(i);
            for j in 0..k {
                let y = data.y[[i, j]];
                let delta = y - mean[j];
                mean[j] += delta / ids.len() as f64;
                total[j] += delta * (y - mean[j]);
                rss[j] += err[j] * err[j];
            }
        }
    }
    if ids.len() < minimum {
        return None;
    }
    let score = (0..k)
        .map(|j| {
            if total[j] == 0. {
                f64::from(rss[j] == 0.)
            } else {
                1. - rss[j] / total[j]
            }
        })
        .sum::<f64>()
        / k as f64;
    score.is_finite().then_some(score)
}
