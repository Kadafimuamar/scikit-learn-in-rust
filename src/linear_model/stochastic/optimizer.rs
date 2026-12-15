//! One online optimizer per response. Scaling the weight vector and
//! averaging it both take constant work apart from the current row.
use super::{LinearModel, SgdClassWeight, SgdLoss, SgdOptions, SgdPenalty, SgdRate, SolverStop};
use crate::{
    Result, Vector, csr::Features, logit::likelihood, mt19937::Mt19937, patience::Patience,
};
use ndarray::{ArrayView1, Axis};

mod continuation;
use continuation::Saved;

const SPARSE_BIAS_RATE: f64 = 0.01;
const GRADIENT_LIMIT: f64 = 1e12;

impl SgdLoss {
    // Return loss and the negative derivative with respect to the prediction.
    fn step(self, y: f64, p: f64) -> (f64, f64) {
        let r = y - p;
        let z = y * p;
        match self {
            Self::SquaredError => (0.5 * r * r, r),
            Self::Huber(e) if r.abs() > e => (e * (r.abs() - 0.5 * e), e * r.signum()),
            Self::Huber(_) => (0.5 * r * r, r),
            Self::EpsilonInsensitive(e) if r.abs() > e => (r.abs() - e, r.signum()),
            Self::SquaredEpsilonInsensitive(e) => {
                let d = (r.abs() - e).max(0.);
                (d * d, 2. * r.signum() * d)
            }
            Self::Hinge if z <= 1. => (1. - z, y),
            Self::Perceptron if z <= 0. => (-z, y),
            Self::ModifiedHuber if z < -1. => (-4. * z, 4. * y),
            Self::SquaredHinge | Self::ModifiedHuber if z < 1. => {
                ((1. - z).powi(2), 2. * y * (1. - z))
            }
            Self::LogLoss => {
                let mut score = [p];
                (likelihood(&mut score, usize::from(y > 0.)), -score[0])
            }
            _ => (0., 0.),
        }
    }
}

impl SgdOptions {
    fn unpenalized_rate(&self) -> Option<f64> {
        match self.learning_rate {
            SgdRate::Constant(eta)
                if self.penalty == SgdPenalty::None && self.average.is_none() =>
            {
                Some(eta)
            }
            _ => None,
        }
    }

    // Initializing NumPy's 624-word generator can dominate partial_fit.
    // With no permutation, there is no dataset seed or index buffer to build.
    pub(super) fn shuffle_rng(&self, rows: usize) -> Option<Mt19937> {
        (self.shuffle && rows > 1).then(|| Mt19937::new(self.seed))
    }

    pub(super) fn validate(&self, loss: SgdLoss, classification: bool) -> Result<()> {
        let positive = |v: f64| v.is_finite() && v > 0.;
        let valid_loss = match loss {
            SgdLoss::SquaredError => true,
            SgdLoss::Huber(e)
            | SgdLoss::EpsilonInsensitive(e)
            | SgdLoss::SquaredEpsilonInsensitive(e) => e >= 0. && e.is_finite(),
            _ => classification,
        };
        let valid_rate = match self.learning_rate {
            SgdRate::Optimal => self.alpha > 0.,
            SgdRate::Constant(v) | SgdRate::Adaptive(v) => positive(v),
            SgdRate::InvScaling { eta0, power } => {
                positive(eta0) && power.is_finite() && power >= 0.
            }
            SgdRate::Pa1(c) | SgdRate::Pa2(c) => {
                positive(c)
                    && matches!(
                        (classification, loss),
                        (true, SgdLoss::Hinge) | (false, SgdLoss::EpsilonInsensitive(_))
                    )
            }
        };
        if !valid_loss
            || !valid_rate
            || self.alpha < 0.
            || !self.alpha.is_finite()
            || matches!(self.penalty, SgdPenalty::ElasticNet(r) | SgdPenalty::ReferenceElasticNet(r)
                if !(0.0..=1.).contains(&r))
            || self.max_iter == 0
            || self.n_iter_no_change == 0
            || self.average == Some(0)
            || self.tol.is_some_and(|v| !v.is_finite() || v < 0.)
        {
            return Err("invalid SGD loss, penalty, learning rate or stopping options");
        }
        Ok(())
    }
}

pub(super) fn seed(rng: &mut Mt19937) -> u32 {
    rng.interval(i32::MAX as usize - 1) as u32
}

// Shuffle the current permutation in place with a fresh copy of the
// dataset seed at every epoch, as in scikit-learn's sequential dataset.
fn shuffle(order: &mut [usize], seed: u32) {
    let mut s = seed.max(1);
    for i in 0..order.len() - 1 {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        let j = i + (s & 0x7fff_ffff) as usize % (order.len() - i);
        order.swap(i, j);
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(super) struct State {
    last: LinearModel,
    mean: Option<LinearModel>,
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    saved: Option<Box<Saved>>,
    pub(super) averaged: usize,
    pub iterations: usize,
    pub stop_reason: SolverStop,
    pub seen: usize,
    // Distinguish a frozen intercept from a corrupt nonzero bias on an
    // estimator that never fit one. Old checkpoints need no new field.
    #[cfg(feature = "serde")]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    frozen_intercept: Option<f64>,
}

impl State {
    pub fn model(&self) -> &LinearModel {
        self.mean.as_ref().unwrap_or(&self.last)
    }

    // In the pinned binary wrapper, the standard intercept is only
    // written back while the average is not yet exposed to callers.
    pub(super) fn retain_standard_intercept(&mut self, previous: Option<&Self>) {
        if self.averaged > 0 {
            self.last.intercept = previous.map_or(0., |s| s.standard().1);
        }
    }

    // Call after validating the options, including the one-based average start.
    #[cfg(feature = "serde")]
    pub(super) fn valid_snapshot(&self, cfg: SgdOptions, width: usize) -> bool {
        let valid = |m: &LinearModel| {
            m.coef.len() == width
                && m.coef.iter().all(|v| v.is_finite())
                && m.intercept.is_finite()
                && (cfg.fit_intercept || self.frozen_intercept.is_some() || m.intercept == 0.)
        };
        if let Some(bias) = self.frozen_intercept
            && (cfg.fit_intercept
                || self.stop_reason != SolverStop::PartialFit
                || self.seen < 2
                || bias != self.last.intercept)
        {
            return false;
        }
        let it = self.iterations;
        let stop_ok = match self.stop_reason {
            SolverStop::PartialFit => it == 1,
            SolverStop::FixedEpochs => cfg.tol.is_none() && it == cfg.max_iter,
            SolverStop::IterationLimit => cfg.tol.is_some() && it == cfg.max_iter,
            SolverStop::Converged => cfg.tol.is_some() && it > cfg.n_iter_no_change,
            _ => false,
        };
        let limit = cfg
            .average
            .map_or(0, |start| self.seen.saturating_sub(start - 1));
        // PA-I may skip zero-norm rows. They count towards the public sample
        // clock but do not add an iterate to the running average.
        width > 0
            && valid(&self.last)
            && stop_ok
            && (1..=cfg.max_iter).contains(&it)
            && self.seen >= it
            && self.seen.is_multiple_of(it)
            && self.averaged <= limit
            && (matches!(cfg.learning_rate, SgdRate::Pa1(_)) || self.averaged == limit)
            && (self.averaged > 0) == self.mean.is_some()
            && self.mean.as_ref().is_none_or(valid)
            && self.valid_saved(cfg, width)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for super::SgdRegressorFit {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        use serde::de::Error;
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Snapshot {
            config: super::SGDRegressor,
            state: State,
        }
        let Snapshot { config, state } = Snapshot::deserialize(d)?;
        let cfg = config.options;
        cfg.validate(config.loss, false).map_err(D::Error::custom)?;
        if !state.valid_snapshot(cfg, state.last.coef.len()) {
            return Err(D::Error::custom("invalid fitted SGD regression state"));
        }
        // Recheck the coefficient bound before the first in-place update.
        Ok(Self {
            config,
            state,
            coefficients_bounded: false,
        })
    }
}

impl super::SgdRegressorFit {
    fn single_rate(&self, width: usize, target: f64) -> Option<f64> {
        let eta = self.config.options.unpenalized_rate()?;
        (self.config.loss == SgdLoss::SquaredError
            && width == self.state.last.coef.len()
            && target.is_finite())
        .then_some(eta)
    }

    // Return false *before writing anything* to use the general solver,
    // including its validation and overflow errors.
    pub(super) fn try_single_row(&mut self, x: Features<'_>, y: &Vector) -> bool {
        if y.len() != 1 || x.shape().0 != 1 {
            return false;
        }
        match x {
            Features::Dense(x) => self.try_dense(x.row(0), y[0]),
            Features::Sparse(x) => self
                .single_rate(x.shape().1, y[0])
                .is_some_and(|eta| self.single_step(|| x.row(0), y[0], eta, SPARSE_BIAS_RATE)),
        }
    }

    pub(super) fn try_dense(&mut self, row: ArrayView1<'_, f64>, target: f64) -> bool {
        let Some(eta) = self.single_rate(row.len(), target) else {
            return false;
        };
        row.iter().all(|v| v.is_finite())
            && self.single_step(|| row.iter().copied().enumerate(), target, eta, 1.)
    }

    fn single_step<I: Iterator<Item = (usize, f64)>>(
        &mut self,
        row: impl Fn() -> I,
        target: f64,
        eta: f64,
        bias_rate: f64,
    ) -> bool {
        if !self.coefficients_bounded && !self.state.bounded() {
            return false;
        }
        let rate = if self.config.options.fit_intercept {
            bias_rate
        } else {
            0.
        };
        let Some(change) = self
            .state
            .checked_step(&row, self.config.loss, target, eta, rate)
        else {
            return false;
        };
        self.state.commit_step(row(), change);
        self.coefficients_bounded = true;
        true
    }
}

impl super::SgdClassifierFit {
    pub(super) fn try_dense(&mut self, row: ArrayView1<'_, f64>, label: usize) -> bool {
        let cfg = self.config.options;
        let Some(eta) = cfg.unpenalized_rate() else {
            return false;
        };
        if self.config.loss != SgdLoss::LogLoss
            || !matches!(self.config.class_weight, SgdClassWeight::Uniform)
            || row.len() != self.states[0].last.coef.len()
            || self.classes.binary_search(&label).is_err()
            || !crate::finite_matrix(row.insert_axis(Axis(0)))
        {
            return false;
        }

        // Stage just the scalar changes, never a copy of the coefficients.
        // Keep small class sets (including binary) on the stack.
        let n = self.states.len();
        let mut local = [Change::default(); 8];
        let mut large;
        let changes = if n <= local.len() {
            &mut local[..n]
        } else {
            large = vec![Change::default(); n];
            large.as_mut_slice()
        };
        let values = || row.iter().copied().enumerate();
        let bias_rate = f64::from(cfg.fit_intercept);
        for (j, state) in self.states.iter().enumerate() {
            // A preceding batch may have produced large but finite weights.
            if !state.bounded() {
                return false;
            }
            let positive = if n == 1 { 1 } else { j };
            let target = if label == self.classes[positive] {
                1.
            } else {
                -1.
            };
            let Some(change) =
                state.checked_step(&values, self.config.loss, target, eta, bias_rate)
            else {
                return false;
            };
            changes[j] = change;
        }
        for (state, &change) in self.states.iter_mut().zip(changes.iter()) {
            state.commit_step(values(), change);
        }
        true
    }
}

#[derive(Clone, Copy, Default)]
struct Change {
    step: f64,
    bias: f64,
}

impl State {
    // The solver tracks squared norm even without a penalty. Bounding both
    // old and proposed slopes keeps even 2^64 terms of size (2e100)^2 finite.
    // Delegate larger values to the solver for its exact overflow checks.
    const LIMIT: f64 = 1e100;

    fn bounded(&self) -> bool {
        self.last.coef.iter().all(|a| a.abs() <= Self::LIMIT)
    }

    fn checked_step<I: Iterator<Item = (usize, f64)>>(
        &self,
        row: &impl Fn() -> I,
        loss: SgdLoss,
        target: f64,
        eta: f64,
        bias_rate: f64,
    ) -> Option<Change> {
        let model = &self.last;
        // Match the solver's feature order, including for strided inputs.
        let dot = row().fold(0., |d, (j, v)| d + model.coef[j] * v);
        let prediction = dot + model.intercept;
        let (loss, gradient) = loss.step(target, prediction);
        let step = eta * gradient.clamp(-GRADIENT_LIMIT, GRADIENT_LIMIT);
        let bias = model.intercept + bias_rate * step;
        // Dense and CSR rows both visit each column at most once. With a
        // fixed step, every change depends only on its own old coefficient.
        if self.seen == usize::MAX
            || !prediction.is_finite()
            || !loss.is_finite()
            || !step.is_finite()
            || !bias.is_finite()
            || !row().all(|(j, v)| (model.coef[j] + step * v).abs() <= Self::LIMIT)
        {
            return None;
        }
        Some(Change { step, bias })
    }

    fn commit_step(
        &mut self,
        row: impl Iterator<Item = (usize, f64)>,
        Change { step, bias }: Change,
    ) {
        if step != 0. {
            for (j, v) in row {
                self.last.coef[j] += step * v;
            }
        }
        self.last.intercept = bias;
        self.seen += 1;
        self.iterations = 1;
        self.stop_reason = SolverStop::PartialFit;
    }
}

// If b = scale * raw, the accumulated slopes are sum + pending * raw.
// Subtract pending * delta before changing any raw coordinate by delta.
// This keeps every preceding iterate in the sum without revisiting it.
struct Weights {
    raw: Vector,
    scale: f64,
    sum: Option<Vector>,
    pending: f64,
    l1: f64,
    l2: f64,
    truncation: Option<Vector>,
    budget: f64,
    reference_average: bool,
}

impl Weights {
    fn flush(&mut self) {
        if let Some(sum) = &mut self.sum {
            sum.scaled_add(self.pending, &self.raw);
            self.pending = 0.;
        }
        self.raw *= self.scale;
        self.scale = 1.;
    }

    fn update(&mut self, x: Features<'_>, i: usize, step: f64, decay: f64, threshold: f64) {
        self.scale *= decay;
        self.l1 *= decay;
        self.l2 *= decay * decay;
        // With averaging, materialize sooner: pending * raw can be
        // much larger than the sum left after applying its correction.
        let floor = if self.sum.is_some() && !self.reference_average {
            1e-4
        } else {
            1e-9
        };
        if self.scale < floor {
            self.flush();
        }
        if step == 0. && self.truncation.is_none() {
            return;
        }
        self.budget += threshold;
        let factor = step / self.scale;
        x.visit(i, |j, v| {
            let old = self.raw[j];
            let gradient_step = factor * v;
            let mut new = old + gradient_step;
            // Cumulative L1 truncation charges skipped sparse coordinates
            // the next time they are visited.
            if let Some(paid) = &mut self.truncation {
                let before = new;
                if new > 0. {
                    new = (new - (self.budget + paid[j]) / self.scale).max(0.);
                } else if new < 0. {
                    new = (new + (self.budget - paid[j]) / self.scale).min(0.);
                }
                paid[j] += (new - before) * self.scale;
            }
            if let Some(sum) = &mut self.sum {
                // The reference charges shrinkage to all pending iterates.
                // The arithmetic mean corrects the entire coordinate change.
                let delta = if self.reference_average {
                    gradient_step
                } else {
                    new - old
                };
                sum[j] -= self.pending * delta;
            }
            self.l1 += self.scale * (new.abs() - old.abs());
            self.l2 += self.scale * self.scale * (new - old) * (new + old);
            self.raw[j] = new;
        });
    }
}

pub(super) struct Solver {
    pub options: SgdOptions,
    pub loss: SgdLoss,
    pub one_class: bool,
}

impl Solver {
    pub fn train(
        &self,
        x: Features<'_>,
        target: impl Fn(usize) -> (f64, f64),
        prior: Option<(&State, &SgdOptions)>,
        partial: bool,
        shuffle_seed: Option<u32>,
    ) -> Result<State> {
        let (n, p) = x.shape();
        let cfg = self.options;
        let epochs = if partial { 1 } else { cfg.max_iter };
        let previous = prior.map(|(s, _)| s);
        let seen = previous.map_or(0, |s| s.seen);
        if previous.is_some_and(|s| s.last.coef.len() != p)
            || epochs
                .checked_mul(n)
                .and_then(|v| seen.checked_add(v))
                .is_none()
        {
            return Err("SGD feature count mismatch or sample count overflow");
        }
        let (l1, l2) = match cfg.penalty {
            SgdPenalty::None => (0., 0.),
            SgdPenalty::L2 => (0., cfg.alpha),
            SgdPenalty::L1 => (cfg.alpha, 0.),
            SgdPenalty::ElasticNet(r) | SgdPenalty::ReferenceElasticNet(r) => {
                (cfg.alpha * r, cfg.alpha * (1. - r))
            }
        };
        let mut saved = match prior {
            Some((s, old)) => s.continuation(old, &cfg)?,
            None => None,
        };
        let initial = previous.map(|s| {
            if cfg.average.is_none() {
                let visible = s.model();
                (&visible.coef, visible.intercept)
            } else {
                s.standard()
            }
        });
        let raw = initial.map_or_else(|| Vector::zeros(p), |(coef, _)| coef.clone());
        let mut bias = initial.map_or(f64::from(self.one_class), |(_, intercept)| intercept);
        let mut count = match cfg.average {
            None => 0,
            Some(_) if matches!(cfg.learning_rate, SgdRate::Pa1(_)) => {
                previous.map_or(0, |s| s.averaged)
            }
            Some(start) => seen.saturating_sub(start - 1),
        };
        let mean = previous.and_then(State::average);
        let mut avg_bias = mean.map_or(0., |(_, intercept)| intercept);
        let mut w = Weights {
            l1: raw.iter().map(|a| a.abs()).sum(),
            l2: raw.dot(&raw),
            raw,
            scale: 1.,
            sum: cfg
                .average
                // The reference stores slopes in a lazy buffer with an
                // initial divisor of one, even when a revised start is
                // ahead of the clock. The intercept uses the online mean.
                .map(|_| {
                    mean.map_or_else(|| Vector::zeros(p), |(coef, _)| coef * count.max(1) as f64)
                }),
            pending: 0.,
            budget: 0.,
            truncation: (l1 > 0.).then(|| Vector::zeros(p)),
            reference_average: matches!(cfg.penalty, SgdPenalty::ReferenceElasticNet(_)),
        };
        let bias_rate = match x {
            Features::Dense(_) => 1.,
            Features::Sparse(_) => SPARSE_BIAS_RATE,
        };
        let offset_cost = if self.one_class { cfg.alpha } else { 0. };
        let mut order = shuffle_seed.map(|seed| (seed, (0..n).collect::<Vec<_>>()));
        let mut adaptive = if let SgdRate::Adaptive(v) = cfg.learning_rate {
            v
        } else {
            0.
        };
        let init = if cfg.learning_rate == SgdRate::Optimal {
            1. / (cfg.alpha * (1. / cfg.alpha.sqrt()).sqrt())
        } else {
            0.
        };
        let mut patience = cfg.tol.map(Patience::new);
        let mut iterations = 0;
        let mut stop_reason = if partial {
            SolverStop::PartialFit
        } else if cfg.tol.is_none() {
            SolverStop::FixedEpochs
        } else {
            SolverStop::IterationLimit
        };
        let mut t = seen;
        for epoch in 1..=epochs {
            if let Some((seed, ids)) = &mut order {
                shuffle(ids, *seed);
            }
            let mut objective = 0.;
            for row in 0..n {
                let i = order.as_ref().map_or(row, |(_, ids)| ids[row]);
                let (y, weight) = target(i);
                let mut dot = 0.;
                x.visit(i, |j, v| dot += w.raw[j] * v);
                let prediction = w.scale * dot + bias;
                let (loss, gradient) = self.loss.step(y, prediction);
                let (eta, step) = match cfg.learning_rate {
                    SgdRate::Pa1(c) | SgdRate::Pa2(c) => {
                        objective += loss;
                        let mut norm = 0.;
                        x.visit(i, |_, v| norm += v * v);
                        let a = if matches!(cfg.learning_rate, SgdRate::Pa1(_)) {
                            if norm == 0. {
                                continue;
                            }
                            (loss / norm).min(c)
                        } else {
                            loss / (norm + 0.5 / c)
                        };
                        (c, a * gradient.signum())
                    }
                    rate => {
                        let eta = match rate {
                            SgdRate::Optimal => 1. / (cfg.alpha * (init + t as f64)),
                            SgdRate::InvScaling { eta0, power } => {
                                eta0 / ((t + 1) as f64).powf(power)
                            }
                            SgdRate::Constant(v) => v,
                            _ => adaptive,
                        };
                        objective += loss + l1 * w.l1 + 0.5 * l2 * w.l2 + offset_cost * bias;
                        (eta, eta * gradient.clamp(-GRADIENT_LIMIT, GRADIENT_LIMIT))
                    }
                };
                let step = step * weight;
                if !step.is_finite() || !prediction.is_finite() {
                    return Err("SGD update overflow; rescale inputs");
                }
                w.update(x, i, step, (1. - eta * l2).max(0.), eta * l1);
                if cfg.fit_intercept {
                    bias += bias_rate * (step - eta * offset_cost);
                }
                t += 1;
                if cfg.average.is_some_and(|start| t >= start) {
                    count += 1;
                    w.pending += w.scale;
                    avg_bias += (bias - avg_bias) / count as f64;
                }
            }
            iterations = epoch;
            if !bias.is_finite() || !objective.is_finite() || !w.l2.is_finite() {
                return Err("SGD objective overflow; rescale inputs");
            }
            if let Some(patience) = &mut patience
                && patience.observe(objective / n as f64) >= cfg.n_iter_no_change
            {
                if adaptive > 1e-6 {
                    adaptive /= 5.;
                    patience.reset();
                } else {
                    stop_reason = SolverStop::Converged;
                    break;
                }
            }
        }
        w.flush();
        let mut mean = w
            .sum
            .filter(|_| count > 0 || mean.is_some())
            .map(|sum| LinearModel {
                coef: sum / count.max(1) as f64,
                intercept: avg_bias,
            });
        if mean
            .as_ref()
            .is_some_and(|m| !m.intercept.is_finite() || m.coef.iter().any(|v| !v.is_finite()))
        {
            return Err("SGD average overflow; rescale inputs");
        }
        if count == 0
            && let Some(deferred) = mean.take()
        {
            saved = Some(Box::new(Saved::Deferred(deferred)));
        }
        Ok(State {
            last: LinearModel {
                coef: w.raw,
                intercept: bias,
            },
            #[cfg(feature = "serde")]
            frozen_intercept: (!cfg.fit_intercept
                && previous.is_some()
                && (bias != 0. || mean.as_ref().is_some_and(|m| m.intercept != 0.)))
            .then_some(bias),
            mean,
            saved,
            averaged: count,
            seen: seen + iterations * n,
            iterations,
            stop_reason,
        })
    }
}
