//! Dense multilayer perceptrons trained with deterministic minibatch SGD.
//!
//! See `docs/mlp.md` for options, continuation semantics and an example.
use crate::{Array1, Labels, Matrix, Result, Vector, check, classes, mt19937::Mt19937, supervised};
use ndarray::{ArrayView2, Axis};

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

#[derive(Clone)]
struct Network {
    layers: Vec<Layer>,
    rng: Mt19937,
    options: MlpOptions,
    loss_curve: Vec<f64>,
    best_loss: f64,
    no_change: usize,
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
            options: options.clone(),
            loss_curve: Vec::new(),
            best_loss: f64::INFINITY,
            no_change: 0,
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

    // Evaluate the final parameters of the epoch, without storing activations
    // for the entire dataset or computing another round of gradients.
    fn loss(&self, x: &Matrix, y: &Matrix, classification: bool) -> f64 {
        let n = x.nrows() as f64;
        let mut loss = 0.;
        let size = self.options.batch_size.min(x.nrows());
        for (bx, by) in x
            .axis_chunks_iter(Axis(0), size)
            .zip(y.axis_chunks_iter(Axis(0), size))
        {
            let outputs = self.forward(bx, false);
            let output = outputs.last().unwrap();
            if classification {
                // Compute cross entropy from logits, even for saturated probabilities.
                for (z, target) in output.rows().into_iter().zip(by.rows()) {
                    let max = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let log_sum = z.iter().map(|v| (v - max).exp()).sum::<f64>().ln();
                    for (&v, &t) in z.iter().zip(target) {
                        if t != 0. {
                            loss += t * ((max - v) + log_sum);
                        }
                    }
                }
            } else {
                for (a, b) in output.iter().zip(by) {
                    loss += 0.5 * (a - b).powi(2);
                }
            }
        }
        loss /= n;
        loss += self
            .layers
            .iter()
            .map(|l| l.weights.iter().map(|v| v * v).sum::<f64>())
            .sum::<f64>()
            * self.options.alpha
            / (2. * n);
        loss
    }

    fn gradient(
        &self,
        x: ArrayView2<'_, f64>,
        y: ArrayView2<'_, f64>,
        classification: bool,
    ) -> Vec<Layer> {
        let mut acts = self.forward(x, classification);
        let mut delta = acts.pop().unwrap();
        delta -= &y;
        let n = x.nrows() as f64;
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
        gradients
    }

    fn train(&mut self, x: &Matrix, y: &Matrix, classification: bool) -> Result<()> {
        let mut ids = Vec::new();
        for _ in 0..self.options.max_iter {
            if self.options.shuffle {
                // Start each epoch from canonical row order, including after continuation.
                ids.clear();
                ids.extend(0..x.nrows());
                self.rng.shuffle(&mut ids);
            }
            for start in (0..x.nrows()).step_by(self.options.batch_size) {
                let rows = start..start.saturating_add(self.options.batch_size).min(x.nrows());
                let gradients = if self.options.shuffle {
                    let batch = &ids[rows];
                    self.gradient(
                        x.select(Axis(0), batch).view(),
                        y.select(Axis(0), batch).view(),
                        classification,
                    )
                } else {
                    self.gradient(
                        x.slice_axis(Axis(0), rows.clone().into()),
                        y.slice_axis(Axis(0), rows.into()),
                        classification,
                    )
                };
                for (layer, grad) in self.layers.iter_mut().zip(gradients) {
                    layer
                        .weights
                        .scaled_add(-self.options.learning_rate, &grad.weights);
                    layer
                        .biases
                        .scaled_add(-self.options.learning_rate, &grad.biases);
                }
                if self.layers.iter().any(|l| {
                    l.weights
                        .iter()
                        .chain(l.biases.iter())
                        .any(|v| !v.is_finite())
                }) {
                    return Err("non-finite MLP parameters during training");
                }
            }
            let loss = self.loss(x, y, classification);
            if !loss.is_finite() {
                return Err("non-finite MLP loss during training");
            }
            self.loss_curve.push(loss);
            if let Some(tol) = self.options.tol {
                // As in scikit-learn, a loss exactly `tol` below the best counts
                // as an improvement, so a flat loss with `tol=0` resets the count.
                if loss > self.best_loss - tol {
                    self.no_change += 1;
                } else {
                    self.no_change = 0;
                }
                self.best_loss = self.best_loss.min(loss);
                if self.no_change >= self.options.n_iter_no_change {
                    break;
                }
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
        network.train(x, &y.clone().insert_axis(crate::Axis(1)), false)?;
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
        check(x, self.network.layers[0].weights.nrows())?;
        let mut network = self.network.clone();
        network.train(x, &y.clone().insert_axis(crate::Axis(1)), false)?;
        self.network = network;
        Ok(())
    }
    pub fn layers(&self) -> &[Layer] {
        &self.network.layers
    }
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

fn targets(y: &Labels, labels: &[usize]) -> Result<Matrix> {
    let mut target = Matrix::zeros((y.len(), labels.len()));
    for (i, &label) in y.iter().enumerate() {
        let j = labels
            .binary_search(&label)
            .map_err(|_| "warm start received an unknown class")?;
        target[[i, j]] = 1.;
    }
    Ok(target)
}

impl MLPClassifier {
    pub fn fit(&self, x: &Matrix, y: &Labels) -> Result<MlpClassifierFit> {
        self.options.validate()?;
        let labels = classes(x, y)?;
        if labels.len() < 2 {
            return Err("MLP classifier requires at least two classes");
        }
        let mut network = Network::new(x.ncols(), labels.len(), &self.options);
        network.train(x, &targets(y, &labels)?, true)?;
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
        classes(x, y)?;
        check(x, self.network.layers[0].weights.nrows())?;
        let target = targets(y, &self.classes)?;
        let mut network = self.network.clone();
        network.train(x, &target, true)?;
        self.network = network;
        Ok(())
    }
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }
    pub fn layers(&self) -> &[Layer] {
        &self.network.layers
    }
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
                    batch_size: 2, // exercise a partial final batch in the loss
                    ..Default::default()
                };
                let mut net = Network::new(2, 2, &options);
                let y = if classification {
                    array![[1., 0.], [0., 1.], [1., 0.]]
                } else {
                    array![[0.1, 0.3], [-0.2, 0.5], [0.4, -0.1]]
                };
                let grad = net.gradient(x.view(), y.view(), classification);
                let eps = 1e-6;
                for i in 0..net.layers.len() {
                    for k in 0..net.layers[i].weights.len() {
                        let (r, c) = (
                            k / net.layers[i].weights.ncols(),
                            k % net.layers[i].weights.ncols(),
                        );
                        net.layers[i].weights[[r, c]] += eps;
                        let plus = net.loss(&x, &y, classification);
                        net.layers[i].weights[[r, c]] -= 2. * eps;
                        let minus = net.loss(&x, &y, classification);
                        net.layers[i].weights[[r, c]] += eps;
                        assert!(
                            ((plus - minus) / (2. * eps) - grad[i].weights[[r, c]]).abs() < 1e-7
                        );
                    }
                    for k in 0..net.layers[i].biases.len() {
                        net.layers[i].biases[k] += eps;
                        let plus = net.loss(&x, &y, classification);
                        net.layers[i].biases[k] -= 2. * eps;
                        let minus = net.loss(&x, &y, classification);
                        net.layers[i].biases[k] += eps;
                        assert!(((plus - minus) / (2. * eps) - grad[i].biases[k]).abs() < 1e-7);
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
        let y = array![[0., 1.]];
        let loss = net.loss(&x, &y, true);
        let grad = net.gradient(x.view(), y.view(), true);
        assert!((loss - 2000.).abs() < 1e-10);
        assert!(grad[0].biases.iter().all(|v| v.is_finite()));
        assert_eq!(
            net.forward(x.view(), true).last().unwrap(),
            &array![[1., 0.]]
        );
    }
}
