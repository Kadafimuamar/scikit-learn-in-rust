//! Stochastic gradients on dense or compressed sparse rows. `fit` runs
//! multiple epochs; `partial_fit` runs one and retains the learning clock.
use super::{LinearModel, SolverStop};
use crate::{
    Array1, Axis, Labels, Matrix, Result, Vector,
    csr::Features,
    logit::binary_probabilities,
    mt19937::Mt19937,
    sample_weight::{self, Rules},
};
use ndarray::{ArrayView1, ArrayViewMut1, linalg::general_mat_vec_mul};
use rayon::prelude::*;

#[cfg(feature = "serde")]
mod checkpoint;
mod optimizer;
use optimizer::{Solver, State, seed};

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SgdLoss {
    SquaredError,
    Huber(f64),
    EpsilonInsensitive(f64),
    SquaredEpsilonInsensitive(f64),
    Hinge,
    SquaredHinge,
    Perceptron,
    ModifiedHuber,
    LogLoss,
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SgdPenalty {
    None,
    L2,
    L1,
    /// Fraction of the penalty assigned to L1.
    ElasticNet(f64),
    /// Match scikit-learn 1.10's lazy average: the gradient corrects the
    /// pending sum, but subsequent L1 truncation does not. Use 1 for pure
    /// L1. For the arithmetic mean of the truncated iterates use
    /// [`Self::ElasticNet`] or [`Self::L1`] instead.
    ReferenceElasticNet(f64),
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SgdRate {
    Optimal,
    Constant(f64),
    InvScaling {
        eta0: f64,
        power: f64,
    },
    Adaptive(f64),
    /// Passive-aggressive I, with an upper bound on the step.
    Pa1(f64),
    /// Passive-aggressive II, with a quadratic slack penalty.
    Pa2(f64),
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SgdOptions {
    pub alpha: f64,
    pub penalty: SgdPenalty,
    pub learning_rate: SgdRate,
    pub fit_intercept: bool,
    pub shuffle: bool,
    pub seed: u32,
    /// First sample (one-based) to include in the model average. Moving
    /// the start on continuation reweights the existing average; earlier
    /// observations are not replayed. Turning averaging off continues
    /// from the visible coefficients and discards the averaging buffers.
    pub average: Option<usize>,
    pub max_iter: usize,
    /// Set to `None` for a fixed number of epochs.
    pub tol: Option<f64>,
    pub n_iter_no_change: usize,
}
impl Default for SgdOptions {
    fn default() -> Self {
        Self {
            alpha: 1e-4,
            penalty: SgdPenalty::L2,
            learning_rate: SgdRate::Optimal,
            fit_intercept: true,
            shuffle: true,
            seed: 0,
            average: None,
            max_iter: 1000,
            tol: Some(1e-3),
            n_iter_no_change: 5,
        }
    }
}

impl SgdOptions {
    // The sample clock also locates the start of the running average.
    // PA-I skips zero-norm rows, so its average has a different clock.
    fn check_continuation(&self, old: &Self) -> Result<()> {
        if self.average.is_some() && old.average.is_none() {
            return Err("enabling SGD averaging requires a fresh fit");
        }
        if self.average.is_some() {
            let pa = matches!(self.learning_rate, SgdRate::Pa1(_));
            if pa != matches!(old.learning_rate, SgdRate::Pa1(_))
                || (pa && self.average != old.average)
            {
                return Err("cannot change the PA-I averaging clock");
            }
        }
        Ok(())
    }
}

fn validate(x: Features<'_>, w: Option<&Vector>) -> Result<()> {
    x.validate(|_| true)?;
    sample_weight::check(w, x.shape().0, Rules::POSITIVE)?;
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SGDRegressor {
    pub loss: SgdLoss,
    pub options: SgdOptions,
}

impl Default for SGDRegressor {
    fn default() -> Self {
        Self {
            loss: SgdLoss::SquaredError,
            options: SgdOptions {
                learning_rate: SgdRate::InvScaling {
                    eta0: 0.01,
                    power: 0.25,
                },
                ..Default::default()
            },
        }
    }
}

/// A fitted regressor. With the `serde` feature a snapshot retains both
/// the weights used for prediction and the last iterate used for updates.
/// Resume with the same feature order and the next `partial_fit` batch.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct SgdRegressorFit {
    config: SGDRegressor,
    state: State,
    // A full solver call invalidates the singleton norm bound.
    #[cfg_attr(feature = "serde", serde(skip))]
    coefficients_bounded: bool,
}

impl std::ops::Deref for SgdRegressorFit {
    type Target = LinearModel;
    fn deref(&self) -> &LinearModel {
        self.state.model()
    }
}

impl SGDRegressor {
    /// Start an online regression with one dense observation and its label.
    /// Accepts a slice or an ndarray row. Continue with the fitted model's
    /// [`partial_fit_one`](SgdRegressorFit::partial_fit_one) or a batch.
    ///
    /// ```
    /// use sklearn_rust::linear_model::{SGDRegressor, SgdOptions, SgdPenalty, SgdRate};
    /// let options = SgdOptions {
    ///     learning_rate: SgdRate::Constant(0.05),
    ///     penalty: SgdPenalty::None,
    ///     ..Default::default()
    /// };
    /// let estimator = SGDRegressor { options, ..Default::default() };
    /// let mut model = estimator.partial_fit_one(&[1., 0.], 2.)?;
    /// let next = [0., 1.];
    /// let prediction = model.predict_one(&next)?;
    /// assert_eq!(prediction, 0.1);
    /// model.partial_fit_one(&next, 3.)?;
    /// assert_eq!(model.samples_seen(), 2);
    /// # Ok::<(), &'static str>(())
    /// ```
    pub fn partial_fit_one<'a>(
        &self,
        row: impl Into<ArrayView1<'a, f64>>,
        target: f64,
    ) -> Result<SgdRegressorFit> {
        self.train_one(row.into(), target, None)
    }

    fn train_one(
        &self,
        row: ArrayView1<'_, f64>,
        target: f64,
        previous: Option<&State>,
    ) -> Result<SgdRegressorFit> {
        let x = row.to_owned().insert_axis(Axis(0));
        self.train(
            (&x).into(),
            &Vector::from_elem(1, target),
            None,
            previous,
            true,
        )
    }

    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<SgdRegressorFit> {
        self.train(x.into(), y, None, None, false)
    }
    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        w: &Vector,
    ) -> Result<SgdRegressorFit> {
        self.train(x.into(), y, Some(w), None, false)
    }
    pub fn partial_fit<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        w: Option<&Vector>,
    ) -> Result<SgdRegressorFit> {
        self.train(x.into(), y, w, None, true)
    }
    fn train(
        &self,
        x: Features<'_>,
        y: &Vector,
        w: Option<&Vector>,
        old: Option<&State>,
        partial: bool,
    ) -> Result<SgdRegressorFit> {
        validate(x, w)?;
        self.options.validate(self.loss, false)?;
        if y.len() != x.shape().0 || y.iter().any(|v| !v.is_finite()) {
            return Err("expected one finite response per sample");
        }
        let solver = Solver {
            options: self.options,
            loss: self.loss,
            one_class: false,
        };
        let state = solver.train(
            x,
            |i| (y[i], w.map_or(1., |w| w[i])),
            old,
            partial,
            self.options.shuffle_rng(x.shape().0).as_mut().map(seed),
        )?;
        Ok(SgdRegressorFit {
            state,
            config: *self,
            coefficients_bounded: false,
        })
    }
}
impl SgdRegressorFit {
    /// Settings from the most recent successful fit or online update.
    pub fn config(&self) -> &SGDRegressor {
        &self.config
    }

    /// Learn one unweighted dense observation. A rejected observation leaves
    /// the fitted model and sample count intact.
    ///
    /// With squared loss, constant rate, no penalty and no averaging, ordinary
    /// updates reuse fitted storage. Other configurations and extreme values
    /// use the general one-row solver. For sparse rows or sample weights use
    /// [`partial_fit`](Self::partial_fit).
    pub fn partial_fit_one<'a>(
        &mut self,
        row: impl Into<ArrayView1<'a, f64>>,
        target: f64,
    ) -> Result<()> {
        let row = row.into();
        if !self.try_dense(row, target) {
            *self = self.config.train_one(row, target, Some(&self.state))?;
        }
        Ok(())
    }

    pub fn partial_fit<'a>(
        &mut self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        w: Option<&Vector>,
    ) -> Result<()> {
        let config = self.config;
        self.partial_fit_with_config(x, y, w, &config)
    }

    /// Run one pass with new solver settings. Turning off `fit_intercept`
    /// freezes the current intercept. The sample clock keeps advancing.
    pub fn partial_fit_with_config<'a>(
        &mut self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        w: Option<&Vector>,
        config: &SGDRegressor,
    ) -> Result<()> {
        let x = x.into();
        if w.is_none() && x.shape().0 == 1 && self.config == *config && self.try_single_row(x, y) {
            return Ok(());
        }
        config.options.check_continuation(&self.config.options)?;
        *self = config.train(x, y, w, Some(&self.state), true)?;
        Ok(())
    }
    pub fn n_iter(&self) -> usize {
        self.state.iterations
    }
    pub fn stop_reason(&self) -> SolverStop {
        self.state.stop_reason
    }
    pub fn samples_seen(&self) -> usize {
        self.state.seen
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SgdClassWeight {
    #[default]
    Uniform,
    Balanced,
    /// Positive-class multipliers in sorted class order. Binary models
    /// also use the negative class multiplier.
    Values(
        #[cfg_attr(feature = "serde", serde(deserialize_with = "checkpoint::weights"))] Vec<f64>,
    ),
}

fn valid_class_weights(values: &[f64]) -> bool {
    values.len() >= 2 && values.iter().all(|a| a.is_finite() && *a >= 0.)
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct SGDClassifier {
    pub loss: SgdLoss,
    pub class_weight: SgdClassWeight,
    pub options: SgdOptions,
}

impl Default for SGDClassifier {
    fn default() -> Self {
        Self {
            loss: SgdLoss::Hinge,
            class_weight: SgdClassWeight::Uniform,
            options: Default::default(),
        }
    }
}

/// With `serde`, a snapshot retains the sorted class vocabulary and every
/// binary solver's last iterate, optional average and learning clock.
/// Resume with the same feature order.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct SgdClassifierFit {
    config: SGDClassifier,
    classes: Vec<usize>,
    states: Vec<State>,
    // A full fit can stop at a different epoch for each class. Remember its
    // row count to validate clock offsets after subsequent online updates.
    #[cfg(feature = "serde")]
    fit_rows: usize,
    // Historical epoch limits may no longer follow from the current
    // stopping settings after a full fit followed by a reconfigured update.
    #[cfg(feature = "serde")]
    #[serde(skip_serializing_if = "Option::is_none")]
    fit_limits: Option<(usize, usize)>,
}

/// Source of the class vocabulary and optimizer state for one SGD call.
#[derive(Clone, Copy)]
pub enum SgdBatch<'a> {
    /// Discover classes and train for up to `max_iter` epochs.
    Fit,
    /// Declare all classes and start with a single pass.
    First(&'a [usize]),
    /// Continue from a successful fit, preserving the class order.
    Next(&'a SgdClassifierFit),
}

impl SGDClassifier {
    /// Start an online classifier from one dense slice or ndarray row.
    /// Declare every possible class, including labels that will arrive later.
    /// Class weights follow sorted class order, as in [`partial_fit`](Self::partial_fit).
    ///
    /// ```
    /// use sklearn_rust::linear_model::SGDClassifier;
    /// let mut fit = SGDClassifier::default().partial_fit_one(&[1., 0.], 8, &[8, 2, 19])?;
    /// assert_eq!(fit.classes(), &[2, 8, 19]);
    /// let next = [0., 1.];
    /// let prediction = fit.predict_one(&next)?;
    /// assert!(fit.classes().contains(&prediction));
    /// fit.partial_fit_one(&next, 19)?;
    /// assert_eq!(fit.samples_seen(), 2);
    /// # Ok::<(), &'static str>(())
    /// ```
    pub fn partial_fit_one<'a>(
        &self,
        row: impl Into<ArrayView1<'a, f64>>,
        label: usize,
        classes: &[usize],
    ) -> Result<SgdClassifierFit> {
        let x = row.into().to_owned().insert_axis(Axis(0));
        self.partial_fit(&x, &Labels::from_elem(1, label), classes, None)
    }

    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Labels) -> Result<SgdClassifierFit> {
        self.train(x.into(), y, None, SgdBatch::Fit)
    }
    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        w: &Vector,
    ) -> Result<SgdClassifierFit> {
        self.train(x.into(), y, Some(w), SgdBatch::Fit)
    }
    /// Declare all possible classes on the first batch, including absent labels.
    pub fn partial_fit<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        classes: &[usize],
        w: Option<&Vector>,
    ) -> Result<SgdClassifierFit> {
        self.train(x.into(), y, w, SgdBatch::First(classes))
    }

    /// Reproduce scikit-learn 1.10's binary intercept writeback. Once an
    /// average is available, the next batch starts from the intercept at
    /// the *start* of that call rather than its final iterate. Select this
    /// method from the first batch onward for compatibility. Ordinary Rust
    /// [`Self::partial_fit`] carries both slopes and intercept continuously.
    pub fn fit_with_reference_intercept<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        w: Option<&Vector>,
        batch: SgdBatch<'_>,
    ) -> Result<SgdClassifierFit> {
        let mut fit = self.train(x.into(), y, w, batch)?;
        if let [state] = fit.states.as_mut_slice() {
            state.retain_standard_intercept(match batch {
                SgdBatch::Next(old) => Some(&old.states[0]),
                _ => None,
            });
        }
        Ok(fit)
    }
    fn train(
        &self,
        x: Features<'_>,
        y: &Labels,
        w: Option<&Vector>,
        batch: SgdBatch<'_>,
    ) -> Result<SgdClassifierFit> {
        let (declared, old) = match batch {
            SgdBatch::Fit => (None, None),
            SgdBatch::First(classes) => (Some(classes), None),
            SgdBatch::Next(m) => {
                self.options.check_continuation(&m.config.options)?;
                (Some(m.classes()), Some(m))
            }
        };
        validate(x, w)?;
        self.options.validate(self.loss, true)?;
        let partial = declared.is_some();
        let mut classes = declared.map_or_else(|| y.to_vec(), |v| v.to_vec());
        classes.sort_unstable();
        classes.dedup();
        let k = classes.len();
        if k < 2 || y.len() != x.shape().0 {
            return Err("SGD requires two or more classes and one label per row");
        }
        let mut counts = vec![0; k];
        for label in y {
            let j = classes
                .binary_search(label)
                .map_err(|_| "undeclared SGD class")?;
            counts[j] += 1;
        }
        let factors = match &self.class_weight {
            SgdClassWeight::Uniform => vec![1.; k],
            SgdClassWeight::Balanced if partial => {
                return Err("use fixed class weights with partial_fit");
            }
            SgdClassWeight::Balanced => counts
                .iter()
                .map(|&n| y.len() as f64 / k as f64 / n as f64)
                .collect(),
            SgdClassWeight::Values(v) if v.len() == k && valid_class_weights(v) => v.clone(),
            _ => return Err("expected one finite nonnegative weight per class"),
        };
        let solver = Solver {
            options: self.options,
            loss: self.loss,
            one_class: false,
        };
        let binary = k == 2;
        // Draw in class order before parallel work. The binary dataset
        // uses the original generator; one-vs-rest derives a seed per class.
        let seeds = self.options.shuffle_rng(x.shape().0).map(|mut rng| {
            let dataset_seed = |dataset: &mut Mt19937| {
                dataset.interval(i32::MAX as usize - 2);
                seed(dataset)
            };
            if binary {
                vec![dataset_seed(&mut rng)]
            } else {
                (0..k)
                    .map(|_| dataset_seed(&mut Mt19937::new(seed(&mut rng))))
                    .collect()
            }
        });
        let states = (0..if binary { 1 } else { k })
            .into_par_iter()
            .map(|j| {
                let positive = if binary { 1 } else { j };
                let negative_weight = if binary { factors[0] } else { 1. };
                solver.train(
                    x,
                    |i| {
                        let (sign, factor) = if y[i] == classes[positive] {
                            (1., factors[positive])
                        } else {
                            (-1., negative_weight)
                        };
                        (sign, factor * w.map_or(1., |w| w[i]))
                    },
                    old.map(|v| &v.states[j]),
                    partial,
                    seeds.as_ref().map(|v| v[j]),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(SgdClassifierFit {
            config: self.clone(),
            states,
            classes,
            #[cfg(feature = "serde")]
            fit_rows: if partial {
                old.map_or(0, |m| m.fit_rows)
            } else {
                x.shape().0
            },
            #[cfg(feature = "serde")]
            fit_limits: old.filter(|m| m.fit_rows > 0).and_then(|m| {
                let historical = m
                    .fit_limits
                    .unwrap_or_else(|| checkpoint::limits(m.config.options));
                (historical != checkpoint::limits(self.options)).then_some(historical)
            }),
        })
    }
}

impl SgdClassifierFit {
    /// Settings from the most recent successful fit or online update.
    pub fn config(&self) -> &SGDClassifier {
        &self.config
    }

    /// Learn one dense observation with unit sample weight. A rejected row
    /// leaves all class models and their sample counts intact.
    ///
    /// Ordinary constant-rate log-loss updates reuse the fitted storage when
    /// class weights are uniform, with no penalty or averaging. Other settings
    /// use the general solver. For sample weights or sparse rows, use
    /// [`partial_fit`](Self::partial_fit).
    pub fn partial_fit_one<'a>(
        &mut self,
        row: impl Into<ArrayView1<'a, f64>>,
        label: usize,
    ) -> Result<()> {
        let row = row.into();
        if self.try_dense(row, label) {
            return Ok(());
        }
        let x = row.to_owned().insert_axis(Axis(0));
        self.partial_fit(&x, &Labels::from_elem(1, label), None)
    }

    pub fn partial_fit<'a>(
        &mut self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        w: Option<&Vector>,
    ) -> Result<()> {
        *self = self.config.train(x.into(), y, w, SgdBatch::Next(self))?;
        Ok(())
    }

    /// Run one pass with new solver settings and class weights in the
    /// original sorted order. Publish all class models together on success.
    pub fn partial_fit_with_config<'a>(
        &mut self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        w: Option<&Vector>,
        config: &SGDClassifier,
    ) -> Result<()> {
        *self = config.train(x.into(), y, w, SgdBatch::Next(self))?;
        Ok(())
    }
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }
    pub fn n_iter(&self) -> usize {
        self.states.iter().map(|s| s.iterations).max().unwrap()
    }
    /// All one-vs-rest fits must meet the stopping test for convergence.
    pub fn stop_reason(&self) -> SolverStop {
        if self
            .states
            .iter()
            .any(|s| s.stop_reason == SolverStop::IterationLimit)
        {
            SolverStop::IterationLimit
        } else {
            self.states[0].stop_reason
        }
    }
    pub fn samples_seen(&self) -> usize {
        self.states.iter().map(|s| s.seen).max().unwrap()
    }
    pub fn weights(&self) -> Matrix {
        Matrix::from_shape_fn(
            (self.states.len(), self.states[0].model().coef.len()),
            |(i, j)| self.states[i].model().coef[j],
        )
    }
    pub fn intercepts(&self) -> Vector {
        Vector::from_iter(self.states.iter().map(|s| s.model().intercept))
    }

    // Validate the borrowed view once for all one-vs-rest models. Keep the
    // margins lazy so label prediction needs only the current winner.
    fn scores_one(&self, row: ArrayView1<'_, f64>) -> Result<impl ExactSizeIterator<Item = f64>> {
        if row.is_empty() || row.len() != self.states[0].model().coef.len() {
            return Err("expected non-empty row with matching feature count");
        }
        if !crate::finite_matrix(row.insert_axis(Axis(0))) {
            return Err("X must be finite");
        }
        Ok(self.states.iter().map(move |state| {
            let model = state.model();
            row.dot(&model.coef) + model.intercept
        }))
    }

    /// Return the margins for one borrowed dense row. Binary models return
    /// one margin for `classes()[1]`; multiclass models return one per class
    /// in [`classes`](Self::classes) order.
    pub fn decision_function_one<'a>(&self, row: impl Into<ArrayView1<'a, f64>>) -> Result<Vector> {
        Ok(Vector::from_iter(self.scores_one(row.into())?))
    }

    pub fn decision_function<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let x = x.into();
        // All one-vs-rest models share a feature space. Check dense input once
        // and use the same matrix-vector product as dot directly in each column.
        if let Features::Dense(a) = x {
            let width = self.states[0].model().coef.len();
            if a.ncols() != width {
                return Err("feature count mismatch");
            }
            crate::check(a, width)?;
        }
        let mut scores = Matrix::zeros((x.shape().0, self.states.len()));
        for (mut out, state) in scores.columns_mut().into_iter().zip(&self.states) {
            let model = state.model();
            match x {
                Features::Dense(a) => {
                    general_mat_vec_mul(1., a, &model.coef, 0., &mut out);
                    out += model.intercept;
                }
                Features::Sparse(_) => out.assign(&model.predict(x)?),
            }
        }
        Ok(scores)
    }

    fn label(&self, mut scores: impl Iterator<Item = f64>) -> usize {
        let mut best = scores.next().unwrap();
        if self.classes.len() == 2 {
            return self.classes[usize::from(best > 0.)];
        }
        let mut winner = self.classes[0];
        for (&class, score) in self.classes[1..].iter().zip(scores) {
            if score > best {
                best = score;
                winner = class;
            }
        }
        winner
    }

    /// Predict a label from a borrowed slice or ndarray row, including
    /// strided views, without allocating a score vector. Ties (including a
    /// zero binary margin) favor the first class in sorted order.
    pub fn predict_one<'a>(&self, row: impl Into<ArrayView1<'a, f64>>) -> Result<usize> {
        Ok(self.label(self.scores_one(row.into())?))
    }

    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Labels> {
        Ok(self
            .decision_function(x)?
            .map_axis(Axis(1), |r| self.label(r.iter().copied())))
    }

    fn probability_link(&self) -> Result<fn(f64) -> [f64; 2]> {
        match self.config.loss {
            SgdLoss::LogLoss => Ok(binary_probabilities),
            SgdLoss::ModifiedHuber => Ok(|v| {
                let p = 0.5 * (v.clamp(-1., 1.) + 1.);
                [1. - p, p]
            }),
            _ => Err("probabilities require log loss or modified Huber"),
        }
    }

    fn normalize(mut row: ArrayViewMut1<'_, f64>) {
        let total = row.sum();
        if total == 0. {
            let p = 1. / row.len() as f64;
            row.fill(p);
        } else {
            row /= total;
        }
    }

    /// Return one probability per class in [`classes`](Self::classes) order
    /// for log loss or modified Huber. Multiclass probabilities normalize
    /// the one-vs-rest estimates, falling back to uniform if all are zero.
    /// To reuse a buffer, see [`predict_proba_one_into`](Self::predict_proba_one_into).
    pub fn predict_proba_one<'a>(&self, row: impl Into<ArrayView1<'a, f64>>) -> Result<Vector> {
        let mut scores = self.scores_one(row.into())?;
        let probabilities = self.probability_link()?;
        if scores.len() == 1 {
            return Ok(Vector::from_iter(probabilities(scores.next().unwrap())));
        }
        let mut out = Vector::from_iter(scores.map(|v| probabilities(v)[1]));
        Self::normalize(out.view_mut());
        Ok(out)
    }

    /// Compute the same probabilities as [`predict_proba_one`](Self::predict_proba_one)
    /// without allocating. The input may be a slice or a strided row. `out` must
    /// have one slot per class in sorted [`classes`](Self::classes) order.
    /// Errors leave `out` untouched.
    pub fn predict_proba_one_into<'a>(
        &self,
        row: impl Into<ArrayView1<'a, f64>>,
        out: &mut [f64],
    ) -> Result<()> {
        if out.len() != self.classes.len() {
            return Err("expected one output per class");
        }
        let mut scores = self.scores_one(row.into())?;
        let probabilities = self.probability_link()?;
        if scores.len() == 1 {
            out.copy_from_slice(&probabilities(scores.next().unwrap()));
        } else {
            for (p, score) in out.iter_mut().zip(scores) {
                *p = probabilities(score)[1];
            }
            Self::normalize(out.into());
        }
        Ok(())
    }

    pub fn predict_proba<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        let mut scores = self.decision_function(x)?;
        let probabilities = self.probability_link()?;
        if scores.ncols() == 1 {
            let mut out = Matrix::zeros((scores.nrows(), 2));
            for (row, &z) in out
                .as_slice_mut()
                .unwrap()
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(&scores)
            {
                *row = probabilities(z);
            }
            return Ok(out);
        }
        scores.mapv_inplace(|v| probabilities(v)[1]);
        for row in scores.rows_mut() {
            Self::normalize(row);
        }
        Ok(scores)
    }
}

/// Online linear novelty detection. `nu` takes the place of alpha and
/// sets the offset drift. The slopes always use the L2 penalty.
#[derive(Clone, Copy, Debug)]
pub struct SGDOneClassSVM {
    pub nu: f64,
    pub options: SgdOptions,
}
impl Default for SGDOneClassSVM {
    fn default() -> Self {
        Self {
            nu: 0.5,
            options: Default::default(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct SgdOutlierFit {
    config: SGDOneClassSVM,
    state: State,
}
impl SGDOneClassSVM {
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<SgdOutlierFit> {
        self.train(x.into(), None, None, false)
    }
    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        w: &Vector,
    ) -> Result<SgdOutlierFit> {
        self.train(x.into(), Some(w), None, false)
    }
    pub fn partial_fit<'a>(
        &self,
        x: impl Into<Features<'a>>,
        w: Option<&Vector>,
    ) -> Result<SgdOutlierFit> {
        self.train(x.into(), w, None, true)
    }
    fn train(
        &self,
        x: Features<'_>,
        w: Option<&Vector>,
        old: Option<&State>,
        partial: bool,
    ) -> Result<SgdOutlierFit> {
        validate(x, w)?;
        let options = SgdOptions {
            alpha: self.nu,
            penalty: SgdPenalty::L2,
            ..self.options
        };
        if !(self.nu > 0. && self.nu <= 1.)
            || matches!(options.learning_rate, SgdRate::Pa1(_) | SgdRate::Pa2(_))
        {
            return Err("expected nu in (0,1] and a one-class learning rate");
        }
        options.validate(SgdLoss::Hinge, true)?;
        let solver = Solver {
            options,
            loss: SgdLoss::Hinge,
            one_class: true,
        };
        let state = solver.train(
            x,
            |i| (1., w.map_or(1., |w| w[i])),
            old,
            partial,
            options.shuffle_rng(x.shape().0).as_mut().map(seed),
        )?;
        Ok(SgdOutlierFit {
            state,
            config: *self,
        })
    }
}
impl SgdOutlierFit {
    pub fn partial_fit<'a>(
        &mut self,
        x: impl Into<Features<'a>>,
        w: Option<&Vector>,
    ) -> Result<()> {
        let config = self.config;
        self.partial_fit_with_config(x, w, &config)
    }

    /// Update the slopes and offset with a new regularization or schedule.
    pub fn partial_fit_with_config<'a>(
        &mut self,
        x: impl Into<Features<'a>>,
        w: Option<&Vector>,
        config: &SGDOneClassSVM,
    ) -> Result<()> {
        config.options.check_continuation(&self.config.options)?;
        *self = config.train(x.into(), w, Some(&self.state), true)?;
        Ok(())
    }
    pub fn n_iter(&self) -> usize {
        self.state.iterations
    }
    pub fn stop_reason(&self) -> SolverStop {
        self.state.stop_reason
    }
    pub fn samples_seen(&self) -> usize {
        self.state.seen
    }
    pub fn coef(&self) -> &Vector {
        &self.state.model().coef
    }
    pub fn offset(&self) -> f64 {
        1. - self.state.model().intercept
    }
    pub fn score_samples<'a>(&self, x: impl Into<Features<'a>>) -> Result<Vector> {
        self.state.model().raw_scores(x)
    }
    pub fn decision_function<'a>(&self, x: impl Into<Features<'a>>) -> Result<Vector> {
        Ok(self.score_samples(x)? - self.offset())
    }
    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Array1<i32>> {
        Ok(self
            .decision_function(x)?
            .mapv(|d| if d >= 0. { 1 } else { -1 }))
    }
}
