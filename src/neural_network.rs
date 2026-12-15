//! Dense multilayer perceptrons trained with deterministic minibatch SGD.
//!
//! See `docs/mlp.md` for options, continuation semantics and an example.
use crate::{
    Array1, Labels, Matrix, Result, Vector, check, check_shape, classes, finite_matrix,
    mt19937::Mt19937, patience::Patience, supervised,
};
use ndarray::{ArrayView2, Axis};
use std::borrow::Cow;

pub mod rbm;
/// The original FerroLearn neural-network backend.
#[cfg(feature = "full")]
pub use ferrolearn_neural as backend;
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
    // Visit targets in the same order as the input batch. Reuse the
    // output buffer for the unscaled gradient of the final layer.
    fn loss_and_delta(self, output: &mut Matrix, rows: impl Iterator<Item = usize>) -> f64 {
        let n = output.nrows() as f64;
        match self {
            Self::Regression(y) => {
                let mut squared = 0.;
                for (value, i) in output.column_mut(0).iter_mut().zip(rows) {
                    *value -= y[i];
                    squared += value.powi(2);
                }
                0.5 * (squared / n)
            }
            Self::Classes(indices) => {
                let mut log_likelihood = 0.;
                for (mut row, i) in output.rows_mut().into_iter().zip(rows) {
                    // Only the observed class contributes to cross-entropy
                    // and only that entry changes in p − one_hot(y).
                    let p = &mut row[indices[i]];
                    log_likelihood += p.clamp(f64::EPSILON, 1. - f64::EPSILON).ln();
                    *p -= 1.;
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
}

impl Network {
    fn new(inputs: usize, outputs: usize, options: &MlpOptions) -> Self {
        let mut rng = Mt19937::new(options.seed);
        let mut widths = vec![inputs];
        widths.extend(&options.hidden_layer_sizes);
        widths.push(outputs);
        let layers = widths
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
            layers,
            rng,
            order: Vec::new(),
            options: options.clone(),
            loss_curve: Vec::new(),
            patience: options.tol.map(Patience::new),
        }
    }

    // The input is borrowed: only the layer outputs are needed by backprop.
    fn forward(&self, x: ArrayView2<'_, f64>, softmax: bool) -> Vec<Matrix> {
        let mut activations: Vec<Matrix> = Vec::with_capacity(self.layers.len());
        for (i, layer) in self.layers.iter().enumerate() {
            let mut z = match activations.last() {
                Some(previous) => previous.dot(&layer.weights),
                None => x.dot(&layer.weights),
            };
            z += &layer.biases;
            if i + 1 < self.layers.len() {
                z.mapv_inplace(|v| activate(v, self.options.activation));
            } else if softmax {
                for mut row in z.rows_mut() {
                    let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    row.mapv_inplace(|v| (v - max).exp());
                    let sum = row.sum();
                    row.mapv_inplace(|v| v / sum);
                }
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
        x: ArrayView2<'_, f64>,
        y: Targets<'_>,
        rows: impl Iterator<Item = usize>,
    ) -> (f64, Vec<Layer>) {
        let mut acts = self.forward(x, matches!(y, Targets::Classes(_)));
        let mut delta = acts.pop().unwrap();
        let n = x.nrows() as f64;
        let loss = y.loss_and_delta(&mut delta, rows) + self.penalty(n);
        let mut gradients = Vec::with_capacity(self.layers.len());
        for i in (0..self.layers.len()).rev() {
            let mut weights = if i == 0 {
                x.t().dot(&delta)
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

    fn train(&mut self, x: &Matrix, y: Targets<'_>) -> Result<()> {
        if self.options.shuffle && self.order.len() != x.nrows() {
            self.order = (0..x.nrows()).collect();
        }
        for _ in 0..self.options.max_iter {
            let mut total = 0.;
            if self.options.shuffle {
                self.rng.shuffle(&mut self.order);
            }
            for start in (0..x.nrows()).step_by(self.options.batch_size) {
                let rows = start..start.saturating_add(self.options.batch_size).min(x.nrows());
                let count = rows.len();
                let (loss, gradients) = if self.options.shuffle {
                    let batch = &self.order[rows];
                    self.backprop(x.select(Axis(0), batch).view(), y, batch.iter().copied())
                } else {
                    self.backprop(x.slice_axis(Axis(0), rows.clone().into()), y, rows)
                };
                // The final batch may be shorter than batch_size.
                total += loss * count as f64;
                if !total.is_finite() {
                    return Err("non-finite MLP loss during training");
                }
                for (layer, grad) in self.layers.iter_mut().zip(gradients) {
                    layer
                        .weights
                        .scaled_add(-self.options.learning_rate, &grad.weights);
                    layer
                        .biases
                        .scaled_add(-self.options.learning_rate, &grad.biases);
                }
                if self.layers.iter().any(|l| {
                    !finite_matrix(l.weights.view()) || l.biases.iter().any(|v| !v.is_finite())
                }) {
                    return Err("non-finite MLP parameters during training");
                }
            }
            let loss = total / x.nrows() as f64;
            self.loss_curve.push(loss);
            if let Some(patience) = &mut self.patience
                && patience.observe(loss) > self.options.n_iter_no_change
            {
                break;
            }
        }
        Ok(())
    }
}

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
    pub fn fit(&self, x: &Matrix, y: &Vector) -> Result<MlpRegressorFit> {
        self.options.validate()?;
        supervised(x, y)?;
        let mut network = Network::new(x.ncols(), 1, &self.options);
        network.train(x, Targets::Regression(y))?;
        Ok(MlpRegressorFit { network })
    }
}

impl MlpRegressorFit {
    pub fn predict(&self, x: &Matrix) -> Result<Vector> {
        check(x, self.network.layers[0].weights.nrows())?;
        let a = self.network.forward(x.view(), false);
        let result = a.last().unwrap().column(0).to_owned();
        if result.iter().any(|v| !v.is_finite()) {
            return Err("non-finite MLP prediction");
        }
        Ok(result)
    }
    /// Continue with the original options for up to `max_iter` additional epochs.
    /// On error the original fitted model is unchanged.
    pub fn warm_start(&mut self, x: &Matrix, y: &Vector) -> Result<()> {
        supervised(x, y)?;
        check_shape(x, self.network.layers[0].weights.nrows())?;
        let mut network = self.network.clone();
        network.train(x, Targets::Regression(y))?;
        self.network = network;
        Ok(())
    }
    pub fn layers(&self) -> &[Layer] {
        &self.network.layers
    }
    /// Row-weighted mean of the pre-update batch losses for each epoch.
    pub fn loss_curve(&self) -> &[f64] {
        &self.network.loss_curve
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
    pub fn fit(&self, x: &Matrix, y: &Labels) -> Result<MlpClassifierFit> {
        self.options.validate()?;
        let mut labels = classes(x, y)?;
        if labels.len() < 2 {
            return Err("MLP classifier requires at least two classes");
        }
        labels.shrink_to_fit();
        let indices = class_indices(y, &labels)?;
        let mut network = Network::new(x.ncols(), labels.len(), &self.options);
        network.train(x, Targets::Classes(&indices))?;
        Ok(MlpClassifierFit {
            network,
            classes: labels,
        })
    }
}

impl MlpClassifierFit {
    pub fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.network.layers[0].weights.nrows())?;
        let result = self.network.forward(x.view(), true).pop().unwrap();
        if result.iter().any(|v| !v.is_finite()) {
            return Err("non-finite MLP prediction");
        }
        Ok(result)
    }
    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        let p = self.predict_proba(x)?;
        Ok(Array1::from_iter(
            p.rows()
                .into_iter()
                .map(|row| self.classes[crate::argmax(row)]),
        ))
    }
    /// Continue training; labels not seen in the original fit are rejected.
    pub fn warm_start(&mut self, x: &Matrix, y: &Labels) -> Result<()> {
        check(x, self.network.layers[0].weights.nrows())?;
        if x.nrows() != y.len() {
            return Err("expected one label per sample");
        }
        let indices = class_indices(y, &self.classes)?;
        let mut network = self.network.clone();
        network.train(x, Targets::Classes(&indices))?;
        self.network = network;
        Ok(())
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
                let mut net = Network::new(2, if classification { 2 } else { 1 }, &options);
                let labels = array![0, 1, 0];
                let values = array![0.1, -0.2, 0.4];
                let targets = if classification {
                    Targets::Classes(&labels)
                } else {
                    Targets::Regression(&values)
                };
                let (_, grad) = net.backprop(x.view(), targets, 0..x.nrows());
                let loss = |net: &Network| {
                    let output = net.forward(x.view(), classification).pop().unwrap();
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
        let mut net = Network::new(1, 2, &options);
        let again = Network::new(1, 2, &options);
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
        let (loss, grad) = net.backprop(x.view(), Targets::Classes(&array![1]), 0..1);
        assert_eq!(loss, -f64::EPSILON.ln());
        assert_eq!(grad[0].biases, array![1., -1.]);
        assert_eq!(
            net.forward(x.view(), true).last().unwrap(),
            &array![[1., 0.]]
        );
    }
}
