//! Parameter-sized state is allocated only for solvers that use it.
use super::Layer;
use crate::Result;
use ndarray::{Array, Dimension, Zip};

/// Learning-rate changes for stochastic gradient descent.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum MlpSchedule {
    #[default]
    Constant,
    /// Divide the initial rate by `(1 + samples_seen)^power` after each epoch.
    InverseScaling(f64),
    /// Divide by five on a plateau, stopping once the rate is at most 1e-6.
    Adaptive,
}

/// Minibatch optimizer. The initial rate is `MlpOptions::learning_rate`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MlpSolver {
    Sgd {
        momentum: f64,
        nesterov: bool,
        schedule: MlpSchedule,
    },
    Adam {
        beta_1: f64,
        beta_2: f64,
        epsilon: f64,
    },
}

impl Default for MlpSolver {
    fn default() -> Self {
        Self::Sgd {
            momentum: 0.,
            nesterov: false,
            schedule: MlpSchedule::Constant,
        }
    }
}

/// Optional controls, separate from the original plain-SGD options.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MlpTraining {
    pub solver: MlpSolver,
    /// Monitor a held-out score and restore the best parameters.
    pub validation_fraction: Option<f64>,
    /// Use one logistic output instead of two softmax columns for binary labels.
    pub binary_logit: bool,
}

impl MlpTraining {
    pub(super) fn validate(self) -> Result<()> {
        if self
            .validation_fraction
            .is_some_and(|v| !(0. < v && v < 1.))
        {
            return Err("expected a validation fraction between zero and one");
        }
        match self.solver {
            MlpSolver::Sgd {
                momentum, schedule, ..
            } => {
                if !(0. ..=1.).contains(&momentum)
                    || matches!(schedule, MlpSchedule::InverseScaling(p) if !p.is_finite())
                {
                    return Err("invalid MLP momentum or power");
                }
            }
            MlpSolver::Adam {
                beta_1,
                beta_2,
                epsilon,
            } => {
                if !(0. ..1.).contains(&beta_1)
                    || !(0. ..1.).contains(&beta_2)
                    || !epsilon.is_finite()
                    || epsilon <= 0.
                {
                    return Err("invalid Adam parameters");
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone)]
pub(super) struct Optimizer {
    solver: MlpSolver,
    initial: f64,
    rate: f64,
    steps: usize,
    first: Vec<Layer>,
    second: Vec<Layer>,
}

impl Optimizer {
    pub(super) fn new(solver: MlpSolver, rate: f64, layers: &[Layer]) -> Self {
        let zeros = || {
            layers
                .iter()
                .map(|l| Layer {
                    weights: Array::zeros(l.weights.dim()),
                    biases: Array::zeros(l.biases.dim()),
                })
                .collect()
        };
        let (first, second) = match solver {
            MlpSolver::Sgd { momentum: 0., .. } => (vec![], vec![]),
            MlpSolver::Sgd { .. } => (zeros(), vec![]),
            MlpSolver::Adam { .. } => (zeros(), zeros()),
        };
        Self {
            solver,
            initial: rate,
            rate,
            steps: 0,
            first,
            second,
        }
    }

    pub(super) fn step(&mut self, layers: &mut [Layer], gradients: &[Layer]) {
        self.steps += 1;
        let pairs = layers.iter_mut().zip(gradients);
        match self.solver {
            MlpSolver::Sgd { momentum: 0., .. } => {
                for (layer, grad) in pairs {
                    layer.weights.scaled_add(-self.rate, &grad.weights);
                    layer.biases.scaled_add(-self.rate, &grad.biases);
                }
            }
            MlpSolver::Sgd {
                momentum, nesterov, ..
            } => {
                let update = |w: &mut f64, &g: &f64, v: &mut f64| {
                    let change = self.rate * g;
                    *v = momentum * *v - change;
                    *w += if nesterov { momentum * *v - change } else { *v };
                };
                for ((layer, grad), velocity) in pairs.zip(&mut self.first) {
                    Zip::from(&mut layer.weights)
                        .and(&grad.weights)
                        .and(&mut velocity.weights)
                        .for_each(update);
                    Zip::from(&mut layer.biases)
                        .and(&grad.biases)
                        .and(&mut velocity.biases)
                        .for_each(update);
                }
            }
            MlpSolver::Adam {
                beta_1,
                beta_2,
                epsilon,
            } => {
                let t = self.steps as f64;
                // Bias correction is applied to the rate, not to epsilon.
                let rate = self.initial * (1. - beta_2.powf(t)).sqrt() / (1. - beta_1.powf(t));
                let adam = AdamStep {
                    rate,
                    beta_1,
                    beta_2,
                    epsilon,
                };
                for (((layer, grad), m), v) in pairs.zip(&mut self.first).zip(&mut self.second) {
                    adam.update(
                        &mut layer.weights,
                        &grad.weights,
                        &mut m.weights,
                        &mut v.weights,
                    );
                    adam.update(
                        &mut layer.biases,
                        &grad.biases,
                        &mut m.biases,
                        &mut v.biases,
                    );
                }
            }
        }
    }

    pub(super) fn end_epoch(&mut self, samples: usize) {
        if let MlpSolver::Sgd {
            schedule: MlpSchedule::InverseScaling(power),
            ..
        } = self.solver
        {
            self.rate = self.initial / (samples as f64 + 1.).powf(power);
        }
    }

    pub(super) fn reduce_rate(&mut self) -> bool {
        if matches!(
            self.solver,
            MlpSolver::Sgd {
                schedule: MlpSchedule::Adaptive,
                ..
            }
        ) && self.rate > 1e-6
        {
            self.rate /= 5.;
            true
        } else {
            false
        }
    }
}

struct AdamStep {
    rate: f64,
    beta_1: f64,
    beta_2: f64,
    epsilon: f64,
}

impl AdamStep {
    fn update<D: Dimension>(
        &self,
        w: &mut Array<f64, D>,
        g: &Array<f64, D>,
        m: &mut Array<f64, D>,
        v: &mut Array<f64, D>,
    ) {
        Zip::from(w).and(g).and(m).and(v).for_each(|w, &g, m, v| {
            *m = self.beta_1 * *m + (1. - self.beta_1) * g;
            *v = self.beta_2 * *v + (1. - self.beta_2) * (g * g);
            *w -= self.rate * *m / (v.sqrt() + self.epsilon);
        });
    }
}
