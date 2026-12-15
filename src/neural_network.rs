//! Dense and sparse multilayer perceptrons with seeded minibatch training.
//!
//! See `docs/mlp.md` for options, continuation semantics and an example.
use crate::{
    Array1, Axis, Labels, Matrix, Result, Vector,
    csr::Features,
    finite_matrix,
    mt19937::Mt19937,
    patience::Patience,
    sample_weight::{self, Rules},
};
use batch::Batch;
use optimizer::Optimizer;
use std::borrow::Cow;

mod batch;
mod optimizer;
pub mod rbm;
/// The original FerroLearn neural-network backend.
#[cfg(feature = "full")]
pub use ferrolearn_neural as backend;
pub use optimizer::{MlpSchedule, MlpSolver, MlpTraining};
pub use rbm::{RbmFit, RbmOptions};

/// Bernoulli restricted Boltzmann machine; see [`rbm`] for inputs and limits.
#[derive(Clone, Debug, Default)]
pub struct BernoulliRBM {
    pub options: RbmOptions,
}

/// Activation used in every hidden layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Identity,
    Logistic,
    Tanh,
    Relu,
}

/// Training options shared by the classifier and regressor.
#[derive(Clone, Debug)]
pub struct MlpOptions {
    pub hidden_layer_sizes: Vec<usize>,
    pub activation: Activation,
    pub alpha: f64,
    pub learning_rate: f64,
    pub batch_size: usize,
    pub max_iter: usize,
    /// Minimum improvement in epoch loss; `None` disables early stopping.
    pub tol: Option<f64>,
    pub n_iter_no_change: usize,
    pub shuffle: bool,
    pub seed: u32,
}

impl Default for MlpOptions {
    fn default() -> Self {
        Self {
            hidden_layer_sizes: vec![100],
            activation: Activation::Relu,
            alpha: 0.0001,
            learning_rate: 0.001,
            batch_size: 200,
            max_iter: 200,
            tol: Some(0.0001),
            n_iter_no_change: 10,
            shuffle: true,
            seed: 0,
        }
    }
}

impl MlpOptions {
    fn validate(&self) -> Result<()> {
        if self.hidden_layer_sizes.contains(&0)
            || !self.alpha.is_finite()
            || self.alpha < 0.
            || !self.learning_rate.is_finite()
            || self.learning_rate <= 0.
            || self.batch_size == 0
            || self.max_iter == 0
            || self.n_iter_no_change == 0
            || self.tol.is_some_and(|v| !v.is_finite() || v < 0.)
        {
            return Err("invalid MLP options");
        }
        Ok(())
    }
}

/// A dense affine layer; weights have shape (input features, output features).
#[derive(Clone, Debug)]
pub struct Layer {
    pub weights: Matrix,
    pub biases: Vector,
}

#[derive(Clone, Copy)]
enum Targets<'a> {
    Regression(&'a Vector),
    Classes(&'a Labels),
}

impl Targets<'_> {
    fn validate(self, n: usize, weights: Option<&Vector>) -> Result<()> {
        match self {
            Self::Regression(y) if y.len() != n || y.iter().any(|v| !v.is_finite()) => {
                return Err("expected one finite target per sample");
            }
            Self::Classes(y) if y.len() != n => return Err("expected one label per sample"),
            _ => {}
        }
        sample_weight::check(
            weights,
            n,
            Rules {
                negative: true,
                ..Rules::FINITE_MASS
            },
        )?;
        Ok(())
    }

    // Visit targets in the same order as the input batch. Reuse the
    // output buffer for the unscaled gradient of the final layer.
    fn loss_and_delta(
        self,
        output: &mut Matrix,
        rows: impl Iterator<Item = usize>,
        weights: Option<&Vector>,
        n: f64,
    ) -> f64 {
        let weight = |i| weights.map_or(1., |w| w[i]);
        match self {
            Self::Regression(y) => {
                let mut squared = 0.;
                for (value, i) in output.column_mut(0).iter_mut().zip(rows) {
                    *value -= y[i];
                    squared += weight(i) * value.powi(2);
                    *value *= weight(i);
                }
                0.5 * (squared / n)
            }
            Self::Classes(indices) if output.ncols() == 1 => {
                let mut loss = 0.;
                for (p, i) in output.column_mut(0).iter_mut().zip(rows) {
                    let clipped = p.clamp(f64::EPSILON, 1. - f64::EPSILON);
                    let correct = if indices[i] == 1 {
                        clipped
                    } else {
                        1. - clipped
                    };
                    loss -= weight(i) * correct.ln();
                    *p = (*p - indices[i] as f64) * weight(i);
                }
                loss / n
            }
            Self::Classes(indices) => {
                let mut log_likelihood = 0.;
                for (mut row, i) in output.rows_mut().into_iter().zip(rows) {
                    // Only the observed class contributes to cross-entropy
                    // and only that entry changes in p − one_hot(y).
                    let p = &mut row[indices[i]];
                    log_likelihood += weight(i) * p.clamp(f64::EPSILON, 1. - f64::EPSILON).ln();
                    *p -= 1.;
                    if let Some(w) = weights {
                        row *= w[i];
                    }
                }
                -log_likelihood / n
            }
        }
    }
}

#[derive(Clone)]
struct Network {
    layers: Vec<Layer>,
    rng: Mt19937,
    // The next random permutation acts on the previous epoch's order.
    // Keep it alongside the random state for uninterrupted continuation.
    order: Vec<usize>,
    options: MlpOptions,
    loss_curve: Vec<f64>,
    patience: Option<Patience>,
    training: MlpTraining,
    optimizer: Optimizer,
    samples: usize,
    validation_scores: Vec<f64>,
}

impl Network {
    fn new(inputs: usize, outputs: usize, options: &MlpOptions, training: MlpTraining) -> Self {
        let mut rng = Mt19937::new(options.seed);
        let mut widths = vec![inputs];
        widths.extend(&options.hidden_layer_sizes);
        widths.push(outputs);
        let layers: Vec<_> = widths
            .windows(2)
            .map(|w| {
                let factor = if options.activation == Activation::Logistic {
                    2.0
                } else {
                    6.0
                };
                let bound = (factor / (w[0] + w[1]) as f64).sqrt();
                let weights =
                    Matrix::from_shape_fn((w[0], w[1]), |_| (2. * rng.uniform() - 1.) * bound);
                let biases = Vector::from_shape_fn(w[1], |_| (2. * rng.uniform() - 1.) * bound);
                Layer { weights, biases }
            })
            .collect();
        Self {
            optimizer: Optimizer::new(training.solver, options.learning_rate, &layers),
            training,
            samples: 0,
            validation_scores: Vec::new(),
            layers,
            rng,
            order: Vec::new(),
            options: options.clone(),
            loss_curve: Vec::new(),
            patience: options.tol.map(Patience::new),
        }
    }

    // The input is borrowed: only the layer outputs are needed by backprop.
    fn forward(&self, x: Batch<'_>, classification: bool, cache: bool) -> Vec<Matrix> {
        let mut activations: Vec<Matrix> = Vec::with_capacity(self.layers.len());
        for (i, layer) in self.layers.iter().enumerate() {
            let mut z = match activations.last() {
                Some(previous) => previous.dot(&layer.weights),
                None => x.dot(&layer.weights),
            };
            z += &layer.biases;
            if i + 1 < self.layers.len() {
                z.mapv_inplace(|v| activate(v, self.options.activation));
            } else if classification && z.ncols() == 1 {
                z.mapv_inplace(|v| activate(v, Activation::Logistic));
            } else if classification {
                for mut row in z.rows_mut() {
                    let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    row.mapv_inplace(|v| (v - max).exp());
                    let sum = row.sum();
                    row.mapv_inplace(|v| v / sum);
                }
            }
            if !cache {
                activations.clear();
            }
            activations.push(z);
        }
        activations
    }

    fn penalty(&self, n: f64) -> f64 {
        if self.options.alpha == 0. {
            return 0.;
        }
        let squared_norm = self
            .layers
            .iter()
            .map(|l| l.weights.iter().map(|v| v * v).sum::<f64>())
            .sum::<f64>();
        (0.5 * self.options.alpha) * squared_norm / n
    }

    fn backprop(
        &self,
        x: Batch<'_>,
        y: Targets<'_>,
        rows: impl Iterator<Item = usize> + Clone,
        sample_weights: Option<&Vector>,
    ) -> (f64, Vec<Layer>) {
        let mut acts = self.forward(x, matches!(y, Targets::Classes(_)), true);
        let mut delta = acts.pop().unwrap();
        let n = sample_weights.map_or_else(
            || delta.nrows() as f64,
            |w| rows.clone().map(|i| w[i]).sum(),
        );
        let loss = y.loss_and_delta(&mut delta, rows, sample_weights, n) + self.penalty(n);
        let mut gradients = Vec::with_capacity(self.layers.len());
        for i in (0..self.layers.len()).rev() {
            let mut weights = if i == 0 {
                x.transpose_dot(&delta)
            } else {
                acts[i - 1].t().dot(&delta)
            };
            weights.scaled_add(self.options.alpha, &self.layers[i].weights);
            weights /= n;
            let biases = delta.sum_axis(crate::Axis(0)) / n;
            gradients.push(Layer { weights, biases });
            if i > 0 {
                delta = delta.dot(&self.layers[i].weights.t());
                delta.zip_mut_with(&acts[i - 1], |d, &a| {
                    *d *= derivative(a, self.options.activation)
                });
            }
        }
        gradients.reverse();
        (loss, gradients)
    }
}

mod train;

fn activate(x: f64, activation: Activation) -> f64 {
    match activation {
        Activation::Identity => x,
        Activation::Logistic => {
            if x >= 0. {
                1. / (1. + (-x).exp())
            } else {
                let e = x.exp();
                e / (1. + e)
            }
        }
        Activation::Tanh => x.tanh(),
        Activation::Relu => x.max(0.),
    }
}

fn derivative(a: f64, activation: Activation) -> f64 {
    match activation {
        Activation::Identity => 1.,
        Activation::Logistic => a * (1. - a),
        Activation::Tanh => 1. - a * a,
        Activation::Relu => {
            if a > 0. {
                1.
            } else {
                0.
            }
        }
    }
}

/// Single-output squared-error regressor.
#[derive(Clone, Debug, Default)]
pub struct MLPRegressor {
    pub options: MlpOptions,
}

/// Fitted regressor; continuation preserves parameters and random state.
#[derive(Clone)]
pub struct MlpRegressorFit {
    network: Network,
}

impl MLPRegressor {
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<MlpRegressorFit> {
        self.fit_with_training(x, y, None, MlpTraining::default())
    }

    /// Fit a scalar response with optional weights and solver settings.
    pub fn fit_with_training<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        weights: Option<&Vector>,
        training: MlpTraining,
    ) -> Result<MlpRegressorFit> {
        let network = Network::fit(
            x.into(),
            Targets::Regression(y),
            weights,
            1,
            &self.options,
            training,
        )?;
        Ok(MlpRegressorFit { network })
    }
}

impl MlpRegressorFit {
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Vector> {
        let x = x.into();
        batch::validate(x, self.network.layers[0].weights.nrows())?;
        let result = self
            .network
            .forward(x.into(), false, false)
            .pop()
            .unwrap()
            .index_axis_move(Axis(1), 0);
        if result.iter().any(|v| !v.is_finite()) {
            return Err("non-finite MLP prediction");
        }
        Ok(result)
    }
    /// Continue with the original options for up to `max_iter` additional epochs.
    /// On error the original fitted model is unchanged.
    pub fn warm_start<'a>(&mut self, x: impl Into<Features<'a>>, y: &Vector) -> Result<()> {
        self.network.resume(
            x.into(),
            Targets::Regression(y),
            None,
            train::Resume::Continue,
        )
    }
    /// One epoch with a fresh index order, retaining the optimizer.
    pub fn partial_fit<'a>(
        &mut self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        weights: Option<&Vector>,
        options: &MlpOptions,
    ) -> Result<()> {
        self.network.resume(
            x.into(),
            Targets::Regression(y),
            weights,
            train::Resume::Partial(options),
        )
    }
    /// Refit with a new optimizer, initialized at the learned parameters.
    pub fn refit<'a>(
        &mut self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        weights: Option<&Vector>,
        options: &MlpOptions,
        training: MlpTraining,
    ) -> Result<()> {
        self.network.resume(
            x.into(),
            Targets::Regression(y),
            weights,
            train::Resume::Refit(options, training),
        )
    }
    pub fn layers(&self) -> &[Layer] {
        &self.network.layers
    }
    /// Row-weighted mean of the pre-update batch losses for each epoch.
    pub fn loss_curve(&self) -> &[f64] {
        &self.network.loss_curve
    }
    pub fn validation_scores(&self) -> &[f64] {
        &self.network.validation_scores
    }
    pub fn samples_seen(&self) -> usize {
        self.network.samples
    }
}

/// Multiclass softmax classifier for nonnegative integer labels.
#[derive(Clone, Debug, Default)]
pub struct MLPClassifier {
    pub options: MlpOptions,
}

#[derive(Clone)]
pub struct MlpClassifierFit {
    network: Network,
    classes: Vec<usize>,
}

fn class_indices<'a>(y: &'a Labels, classes: &[usize]) -> Result<Cow<'a, Labels>> {
    if classes.iter().copied().eq(0..classes.len()) && y.iter().all(|&k| k < classes.len()) {
        return Ok(Cow::Borrowed(y));
    }
    let mut indices = Labels::zeros(y.len());
    for (index, label) in indices.iter_mut().zip(y) {
        *index = classes
            .binary_search(label)
            .map_err(|_| "warm start received an unknown class")?;
    }
    Ok(Cow::Owned(indices))
}

impl MLPClassifier {
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Labels) -> Result<MlpClassifierFit> {
        self.fit_with_training(x, y, None, MlpTraining::default())
    }

    pub fn fit_with_training<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        weights: Option<&Vector>,
        training: MlpTraining,
    ) -> Result<MlpClassifierFit> {
        let mut labels = y.to_vec();
        labels.sort_unstable();
        labels.dedup();
        // Release the row-sized sorting buffer before allocating any layers.
        labels.shrink_to_fit();
        self.fit_sorted(x.into(), y, labels, weights, training)
    }

    /// Declare the output columns even if the first batch lacks a class.
    pub fn fit_with_classes<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        classes: &[usize],
        weights: Option<&Vector>,
        training: MlpTraining,
    ) -> Result<MlpClassifierFit> {
        let mut labels = classes.to_vec();
        labels.sort_unstable();
        if labels.windows(2).any(|w| w[0] == w[1]) {
            return Err("MLP classifier requires distinct classes");
        }
        self.fit_sorted(x.into(), y, labels, weights, training)
    }

    fn fit_sorted(
        &self,
        x: Features<'_>,
        y: &Labels,
        labels: Vec<usize>,
        weights: Option<&Vector>,
        training: MlpTraining,
    ) -> Result<MlpClassifierFit> {
        if labels.is_empty() || (labels.len() == 1 && !training.binary_logit) {
            return Err("MLP classifier requires at least two classes");
        }
        let indices = class_indices(y, &labels)?;
        let outputs = if training.binary_logit && labels.len() <= 2 {
            1
        } else {
            labels.len()
        };
        let network = Network::fit(
            x,
            Targets::Classes(&indices),
            weights,
            outputs,
            &self.options,
            training,
        )?;
        Ok(MlpClassifierFit {
            network,
            classes: labels,
        })
    }
}

impl MlpClassifierFit {
    pub fn predict_proba<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let x = x.into();
        batch::validate(x, self.network.layers[0].weights.nrows())?;
        let result = self.network.forward(x.into(), true, false).pop().unwrap();
        if !finite_matrix(result.view()) {
            return Err("non-finite MLP prediction");
        }
        if result.ncols() == 1 {
            return Ok(Matrix::from_shape_fn((result.nrows(), 2), |(i, j)| {
                let p = result[[i, 0]];
                if j == 0 { 1. - p } else { p }
            }));
        }
        Ok(result)
    }
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Labels> {
        let p = self.predict_proba(x)?;
        if self.classes.len() == 1 {
            return Ok(Labels::from_elem(p.nrows(), self.classes[0]));
        }
        Ok(Array1::from_iter(
            p.rows()
                .into_iter()
                .map(|row| self.classes[crate::argmax(row)]),
        ))
    }
    /// Continue training; labels not seen in the original fit are rejected.
    pub fn warm_start<'a>(&mut self, x: impl Into<Features<'a>>, y: &Labels) -> Result<()> {
        let indices = class_indices(y, &self.classes)?;
        self.network.resume(
            x.into(),
            Targets::Classes(&indices),
            None,
            train::Resume::Continue,
        )
    }
    /// One epoch with a fresh index order, retaining the optimizer.
    pub fn partial_fit<'a>(
        &mut self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        weights: Option<&Vector>,
        options: &MlpOptions,
    ) -> Result<()> {
        let indices = class_indices(y, &self.classes)?;
        self.network.resume(
            x.into(),
            Targets::Classes(&indices),
            weights,
            train::Resume::Partial(options),
        )
    }
    /// Refit with a new optimizer, initialized at the learned parameters.
    pub fn refit<'a>(
        &mut self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        weights: Option<&Vector>,
        options: &MlpOptions,
        training: MlpTraining,
    ) -> Result<()> {
        let indices = class_indices(y, &self.classes)?;
        self.network.resume(
            x.into(),
            Targets::Classes(&indices),
            weights,
            train::Resume::Refit(options, training),
        )
    }
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }
    pub fn layers(&self) -> &[Layer] {
        &self.network.layers
    }
    /// Row-weighted mean of the pre-update batch losses for each epoch.
    pub fn loss_curve(&self) -> &[f64] {
        &self.network.loss_curve
    }
    pub fn validation_scores(&self) -> &[f64] {
        &self.network.validation_scores
    }
    pub fn samples_seen(&self) -> usize {
        self.network.samples
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array;

    #[test]
    fn gradients_match_finite_differences() {
        let x = array![[0.2, -0.5], [0.8, 0.3], [-0.4, 0.7]];
        for activation in [
            Activation::Identity,
            Activation::Logistic,
            Activation::Tanh,
            Activation::Relu,
        ] {
            for classification in [false, true] {
                let options = MlpOptions {
                    hidden_layer_sizes: vec![3],
                    activation,
                    alpha: 0.2,
                    ..Default::default()
                };
                let mut net = Network::new(
                    2,
                    if classification { 2 } else { 1 },
                    &options,
                    MlpTraining::default(),
                );
                let labels = array![0, 1, 0];
                let values = array![0.1, -0.2, 0.4];
                let targets = if classification {
                    Targets::Classes(&labels)
                } else {
                    Targets::Regression(&values)
                };
                let (_, grad) = net.backprop(Batch::Dense(x.view()), targets, 0..x.nrows(), None);
                let loss = |net: &Network| {
                    let output = net
                        .forward(Batch::Dense(x.view()), classification, false)
                        .pop()
                        .unwrap();
                    let data = if classification {
                        -output[[0, 0]].ln() - output[[1, 1]].ln() - output[[2, 0]].ln()
                    } else {
                        0.5 * (&output.column(0) - &values).mapv(|d| d * d).sum()
                    };
                    data / 3. + net.penalty(3.)
                };
                let eps = 1e-6;
                for (i, g) in grad.iter().enumerate() {
                    for k in 0..net.layers[i].weights.len() {
                        let (r, c) = (
                            k / net.layers[i].weights.ncols(),
                            k % net.layers[i].weights.ncols(),
                        );
                        net.layers[i].weights[[r, c]] += eps;
                        let plus = loss(&net);
                        net.layers[i].weights[[r, c]] -= 2. * eps;
                        let minus = loss(&net);
                        net.layers[i].weights[[r, c]] += eps;
                        assert!(((plus - minus) / (2. * eps) - g.weights[[r, c]]).abs() < 1e-7);
                    }
                    for k in 0..net.layers[i].biases.len() {
                        net.layers[i].biases[k] += eps;
                        let plus = loss(&net);
                        net.layers[i].biases[k] -= 2. * eps;
                        let minus = loss(&net);
                        net.layers[i].biases[k] += eps;
                        assert!(((plus - minus) / (2. * eps) - g.biases[k]).abs() < 1e-7);
                    }
                }
            }
        }
    }
    #[test]
    fn initializer_and_extreme_logits() {
        let options = MlpOptions {
            hidden_layer_sizes: vec![],
            ..Default::default()
        };
        let mut net = Network::new(1, 2, &options, MlpTraining::default());
        let again = Network::new(1, 2, &options, MlpTraining::default());
        assert_eq!(net.layers[0].weights, again.layers[0].weights);
        let bound = (6.0_f64 / 3.).sqrt();
        assert!(
            net.layers[0]
                .weights
                .iter()
                .chain(net.layers[0].biases.iter())
                .all(|v| v.abs() <= bound)
        );
        net.layers[0].weights.fill(0.);
        net.layers[0].biases = array![1000., -1000.];
        let x = array![[1.]];
        let (loss, grad) = net.backprop(
            Batch::Dense(x.view()),
            Targets::Classes(&array![1]),
            0..1,
            None,
        );
        assert_eq!(loss, -f64::EPSILON.ln());
        assert_eq!(grad[0].biases, array![1., -1.]);
        assert_eq!(
            net.forward(Batch::Dense(x.view()), true, false)
                .last()
                .unwrap(),
            &array![[1., 0.]]
        );
    }
}
