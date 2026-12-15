//! Bernoulli RBM trained with persistent contrastive divergence (PCD-1).
//!
//! Input is a finite dense or CSR matrix of samples by visible features. Values
//! are conventionally binary or probabilities in [0, 1]; they are not clipped
//! or range-checked, matching scikit-learn. The backend remains available via
//! [`super::backend`] with the `full` feature.
//!
//! Defaults: 256 hidden units, learning rate 0.1, batch size 10, 10 epochs,
//! seed 0. `fit` starts afresh and uses ordered minibatches; `partial_fit`
//! processes its entire input as one batch, regardless of configured batch
//! size, and preserves the persistent chain and RNG. The chain always has
//! `batch_size` rows, including on a short minibatch, as in scikit-learn.

use super::BernoulliRBM;
use crate::{Axis, Matrix, Result, Vector, check, csr::Features, finite_matrix, mt19937::Mt19937};
use std::ops::Range;

/// Training parameters for a Bernoulli RBM.
#[derive(Clone, Debug)]
pub struct RbmOptions {
    pub n_components: usize,
    pub learning_rate: f64,
    pub batch_size: usize,
    pub n_iter: usize,
    pub seed: u32,
}

impl Default for RbmOptions {
    fn default() -> Self {
        Self {
            n_components: 256,
            learning_rate: 0.1,
            batch_size: 10,
            n_iter: 10,
            seed: 0,
        }
    }
}

/// Fitted parameters and persistent Markov chain.
#[derive(Clone)]
pub struct RbmFit {
    components: Matrix,
    hidden_bias: Vector,
    visible_bias: Vector,
    chain: Matrix,
    rng: Mt19937,
    learning_rate: f64,
}

fn sigmoid(x: f64) -> f64 {
    let tail = (-x.abs()).exp();
    (if x >= 0. { 1. } else { tail }) / (1. + tail)
}

fn validate(x: Features<'_>, width: usize) -> Result<()> {
    match x {
        Features::Dense(x) => check(x, width),
        Features::Sparse(x) if x.shape().1 == width => Ok(()),
        _ => Err("expected matching feature count"),
    }
}

fn sample(mut probabilities: Matrix, rng: &mut Mt19937) -> Matrix {
    // Draw in logical row order, even for column-major dot products.
    if let Some(slice) = probabilities.as_slice_mut() {
        rng.sample_bits(slice);
    } else {
        for v in &mut probabilities {
            *v = f64::from(rng.uniform() < *v);
        }
    }
    probabilities
}

fn visibles(h: &Matrix, weights: &Matrix, bias: &Vector, rng: &mut Mt19937) -> Matrix {
    let mut v = h.dot(weights);
    v += bias;
    v.mapv_inplace(sigmoid);
    sample(v, rng)
}

impl BernoulliRBM {
    fn initialize(&self, x: Features<'_>) -> Result<RbmFit> {
        let width = x.shape().1;
        validate(x, width)?;
        let o = &self.options;
        if o.n_components == 0
            || o.batch_size == 0
            || !o.learning_rate.is_finite()
            || o.learning_rate <= 0.
            || o.n_components
                .checked_mul(width.max(o.batch_size))
                .is_none()
        {
            return Err("invalid RBM options");
        }
        let mut rng = Mt19937::new(o.seed);
        let components = Matrix::from_shape_fn((o.n_components, width), |_| 0.01 * rng.normal());
        Ok(RbmFit {
            components,
            hidden_bias: Vector::zeros(o.n_components),
            visible_bias: Vector::zeros(width),
            chain: Matrix::zeros((o.batch_size, o.n_components)),
            rng,
            learning_rate: o.learning_rate,
        })
    }

    /// Fit from scratch, consuming ordered minibatches for each epoch.
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<RbmFit> {
        let x = x.into();
        let mut model = self.initialize(x)?;
        let (rows, size) = (x.shape().0, self.options.batch_size);
        for _ in 0..self.options.n_iter {
            for start in (0..rows).step_by(size) {
                model.update(
                    x,
                    start..start.saturating_add(size).min(rows),
                    self.options.learning_rate,
                )?;
            }
        }
        Ok(model)
    }

    /// Initialize and train on one batch; later calls use [`RbmFit::partial_fit`].
    pub fn partial_fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<RbmFit> {
        let x = x.into();
        let mut model = self.initialize(x)?;
        model.update(x, 0..x.shape().0, self.options.learning_rate)?;
        Ok(model)
    }
}

impl RbmFit {
    fn logits(&self, x: Features<'_>, rows: Range<usize>) -> Matrix {
        let mut h = match x {
            Features::Dense(x) => x.slice_axis(Axis(0), rows.into()).dot(&self.components.t()),
            Features::Sparse(x) => {
                let mut out = Matrix::zeros((rows.len(), self.components.nrows()));
                for (i, mut row) in rows.zip(out.rows_mut()) {
                    for (j, v) in x.row(i) {
                        row.scaled_add(v, &self.components.column(j));
                    }
                }
                out
            }
        };
        h += &self.hidden_bias;
        h
    }

    fn hidden(&self, x: Features<'_>, rows: Range<usize>) -> Matrix {
        let mut h = self.logits(x, rows);
        h.mapv_inplace(sigmoid);
        h
    }

    fn update(&mut self, x: Features<'_>, rows: Range<usize>, learning_rate: f64) -> Result<()> {
        let rate = learning_rate / rows.len() as f64;
        let hp = self.hidden(x, rows.clone());
        let (mut weights, mut visible) = match x {
            Features::Dense(x) => {
                let batch = x.slice_axis(Axis(0), rows.into());
                (hp.t().dot(&batch), batch.sum_axis(Axis(0)))
            }
            Features::Sparse(x) => {
                let mut weights = Matrix::zeros(self.components.dim());
                let mut sums = Vector::zeros(self.visible_bias.len());
                for (i, h) in rows.zip(hp.rows()) {
                    for (j, v) in x.row(i) {
                        weights.column_mut(j).scaled_add(v, &h);
                        sums[j] += v;
                    }
                }
                (weights, sums)
            }
        };
        // The chain keeps its original size, even on a short final batch.
        // Stage the next parameters in the positive-phase buffers. A failed
        // step consumes neither random draws nor the preceding chain.
        let mut rng = self.rng.clone();
        let vn = visibles(&self.chain, &self.components, &self.visible_bias, &mut rng);
        let hn = self.hidden((&vn).into(), 0..vn.nrows());
        ndarray::Zip::from(&mut weights)
            .and(&self.components)
            .and(&hn.t().dot(&vn))
            .for_each(|pos, &old, &neg| *pos = old + rate * (*pos - neg));
        let mut hidden = hp.sum_axis(Axis(0)) - hn.sum_axis(Axis(0));
        hidden *= rate;
        hidden += &self.hidden_bias;
        visible -= &vn.sum_axis(Axis(0));
        visible *= rate;
        visible += &self.visible_bias;
        if !finite_matrix(weights.view()) || hidden.iter().chain(&visible).any(|v| !v.is_finite()) {
            return Err("non-finite RBM parameters during training");
        }
        self.components = weights;
        self.hidden_bias = hidden;
        self.visible_bias = visible;
        self.chain = sample(hn, &mut rng);
        self.rng = rng;
        self.learning_rate = learning_rate;
        Ok(())
    }

    /// Continue with one entire minibatch. On error the model remains unchanged.
    pub fn partial_fit<'a>(&mut self, x: impl Into<Features<'a>>) -> Result<()> {
        self.partial_fit_with_rate(x, self.learning_rate)
    }

    /// Change the step size while retaining the chain and the random stream.
    pub fn partial_fit_with_rate<'a>(
        &mut self,
        x: impl Into<Features<'a>>,
        rate: f64,
    ) -> Result<()> {
        let x = x.into();
        validate(x, self.components.ncols())?;
        if !rate.is_finite() || rate <= 0. {
            return Err("expected positive finite RBM learning rate");
        }
        self.update(x, 0..x.shape().0, rate)
    }

    /// Hidden activation probabilities for each input row.
    pub fn transform<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let x = x.into();
        validate(x, self.components.ncols())?;
        let p = self.hidden(x, 0..x.shape().0);
        if !finite_matrix(p.view()) {
            return Err("non-finite RBM activation");
        }
        Ok(p)
    }

    /// Approximate log likelihood by flipping one randomly selected bit in
    /// each row. The scoring stream is independent of the persistent chain.
    pub fn score_samples<'a>(&self, x: impl Into<Features<'a>>, seed: u32) -> Result<Vector> {
        let x = x.into();
        let (rows, width) = x.shape();
        validate(x, self.components.ncols())?;
        let mut rng = Mt19937::new(seed);
        let mut scores = Vector::zeros(rows);
        let softplus = |v: f64| v.max(0.) + (-v.abs()).exp().ln_1p();
        // Flipping bit j adds (1 - 2*x[j]) * W[:,j] to the old logits.
        // Compute F(x) - F(flipped) without copying X or a second product.
        for start in (0..rows).step_by(512) {
            let logits = self.logits(x, start..(start + 512).min(rows));
            for (i, h) in (start..).zip(logits.rows()) {
                let j = rng.interval(width - 1);
                let v = match x {
                    Features::Dense(x) => x[[i, j]],
                    Features::Sparse(x) => x.value(i, j),
                };
                let change = 1. - 2. * v;
                let mut gap = change * self.visible_bias[j];
                for (&z, &w) in h.iter().zip(self.components.column(j)) {
                    gap += softplus(z + change * w) - softplus(z);
                }
                scores[i] = -(width as f64) * softplus(gap);
                if !scores[i].is_finite() {
                    return Err("non-finite RBM pseudo-likelihood");
                }
            }
        }
        Ok(scores)
    }

    /// Start an independent sampling stream without resetting the fitted chain.
    pub fn restart_sampling(&mut self, seed: u32) {
        self.rng = Mt19937::new(seed);
    }

    /// One Gibbs step, advancing the same random state used for training.
    pub fn gibbs<'a>(&mut self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let h = sample(self.transform(x)?, &mut self.rng);
        Ok(visibles(
            &h,
            &self.components,
            &self.visible_bias,
            &mut self.rng,
        ))
    }

    /// Weight matrix, with shape (hidden units, visible features).
    pub fn components(&self) -> &Matrix {
        &self.components
    }
    pub fn hidden_bias(&self) -> &Vector {
        &self.hidden_bias
    }
    pub fn visible_bias(&self) -> &Vector {
        &self.visible_bias
    }
    pub fn chain(&self) -> &Matrix {
        &self.chain
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array;

    #[test]
    fn continuation_sampling_and_validation() {
        let x = array![[1., 0.], [0., 1.], [1., 1.]];
        let rbm = BernoulliRBM {
            options: RbmOptions {
                n_components: 3,
                batch_size: 2,
                n_iter: 2,
                ..Default::default()
            },
        };
        let a = rbm.fit(&x).unwrap();
        let mut b = rbm
            .partial_fit(&x.slice(ndarray::s![0..2, ..]).to_owned())
            .unwrap();
        b.partial_fit(&x.slice(ndarray::s![2..3, ..]).to_owned())
            .unwrap();
        b.partial_fit(&x.slice(ndarray::s![0..2, ..]).to_owned())
            .unwrap();
        b.partial_fit(&x.slice(ndarray::s![2..3, ..]).to_owned())
            .unwrap();
        assert_eq!(a.components(), b.components());
        assert_eq!(a.chain(), b.chain());
        let mut c = b.clone();
        assert_eq!(b.gibbs(&x).unwrap(), c.gibbs(&x).unwrap());
        assert!(b.partial_fit(&array![[f64::NAN, 0.]]).is_err());
        assert!(b.transform(&array![[0.]]).is_err());
        assert!(rbm.fit(&Matrix::zeros((0, 2))).is_err());
        assert!(rbm.fit(&Matrix::zeros((2, 0))).is_err());
        let invalid = BernoulliRBM {
            options: RbmOptions {
                batch_size: 0,
                ..Default::default()
            },
        };
        assert!(invalid.fit(&x).is_err());
        assert!(
            b.partial_fit(&array![[f64::MAX, f64::MAX], [f64::MAX, f64::MAX]])
                .is_err()
        );
        assert_eq!(b.components(), c.components());
    }
}
