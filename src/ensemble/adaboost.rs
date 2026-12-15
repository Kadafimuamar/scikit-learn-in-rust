use crate::{
    Axis, Labels, Matrix, Result, Vector, argmax, check, classes,
    logit::log_probabilities,
    mt19937::Mt19937,
    sample_weight::{self, Rules},
    supervised,
    tree::{
        DecisionTreeClassifier, DecisionTreeRegressor, FittedDecisionTreeClassifier,
        FittedDecisionTreeRegressor,
    },
};

/// Shared sequential boosting settings. Trees are refit from scratch; no
/// warm start. A perfect learner ends training immediately.
#[derive(Clone, Copy, Debug)]
pub struct AdaBoostOptions {
    /// Maximum number of rounds (default 50, must be positive).
    pub n_estimators: usize,
    /// Positive finite multiplier on each non-perfect learner's weight (default 1).
    pub learning_rate: f64,
    /// MT19937 seed for tree seeds and R2 draws, restarted on each fit
    /// (default 0). Native tree split ties may differ from scikit-learn.
    pub random_state: u32,
}

impl Default for AdaBoostOptions {
    fn default() -> Self {
        Self {
            n_estimators: 50,
            learning_rate: 1.,
            random_state: 0,
        }
    }
}

/// Discrete SAMME with weighted CART stumps by default. Accepts dense
/// finite rows × features (`f32` tree comparisons) and one `usize` label
/// per row. A first round no better than random guessing is an error;
/// later such rounds are discarded. Vote ties favor the smallest label.
#[derive(Clone, Copy, Debug)]
pub struct AdaBoostClassifier {
    pub options: AdaBoostOptions,
    /// Gini tree by default. The ensemble overrides its seed.
    pub estimator: DecisionTreeClassifier,
}

impl Default for AdaBoostClassifier {
    fn default() -> Self {
        Self {
            options: AdaBoostOptions::default(),
            estimator: DecisionTreeClassifier::new().with_max_depth(Some(1)),
        }
    }
}

/// Transform absolute residuals scaled by the largest positive-weight residual.
#[derive(Clone, Copy, Debug, Default)]
pub enum AdaBoostLoss {
    /// `r` (default).
    #[default]
    Linear,
    /// `r²`.
    Square,
    /// `1 - exp(-r)`.
    Exponential,
}

/// AdaBoost.R2 with weighted resampling and depth-three least-squares CART
/// by default. Accepts dense finite rows × features (`f32` tree comparisons)
/// and one finite `f64` target per row. Mean loss ≥ 0.5 stops training;
/// retain the rejected tree only if it is the sole predictor.
#[derive(Clone, Copy, Debug)]
pub struct AdaBoostRegressor {
    pub options: AdaBoostOptions,
    /// Tree template; the ensemble overrides its seed.
    pub estimator: DecisionTreeRegressor,
    pub loss: AdaBoostLoss,
}

impl Default for AdaBoostRegressor {
    fn default() -> Self {
        Self {
            options: AdaBoostOptions::default(),
            estimator: DecisionTreeRegressor::new().with_max_depth(Some(3)),
            loss: AdaBoostLoss::Linear,
        }
    }
}

struct Stages<T> {
    trees: Vec<T>,
    weights: Vec<f64>,
    errors: Vec<f64>,
}

pub struct FittedAdaBoostClassifier(Stages<FittedDecisionTreeClassifier>);
pub struct FittedAdaBoostRegressor(Stages<FittedDecisionTreeRegressor>);

macro_rules! adaboost {
    ($name:ident, $target:ty, $fitted:ident) => {
        impl $name {
            pub fn new() -> Self {
                Self::default()
            }
            pub fn with_n_estimators(mut self, n: usize) -> Self {
                self.options.n_estimators = n;
                self
            }
            pub fn with_learning_rate(mut self, rate: f64) -> Self {
                self.options.learning_rate = rate;
                self
            }
            pub fn with_random_state(mut self, seed: u32) -> Self {
                self.options.random_state = seed;
                self
            }
            pub fn fit(&self, x: &Matrix, y: &$target) -> Result<$fitted> {
                self.fit_with_sample_weight(x, y, &Vector::ones(y.len()))
            }
        }
        impl $fitted {
            /// One weight per retained learner, without padding after early stopping.
            pub fn estimator_weights(&self) -> &[f64] {
                &self.0.weights
            }
            /// Weighted training losses in fitting order.
            pub fn estimator_errors(&self) -> &[f64] {
                &self.0.errors
            }
        }
    };
}
adaboost!(AdaBoostClassifier, Labels, FittedAdaBoostClassifier);
adaboost!(AdaBoostRegressor, Vector, FittedAdaBoostRegressor);

enum Objective {
    Samme(usize),
    R2,
}

impl AdaBoostOptions {
    fn train<T>(
        self,
        objective: Objective,
        n: usize,
        initial: &Vector,
        fit: impl Fn(&Vector, &mut Mt19937) -> Result<(T, Vector)>,
    ) -> Result<Stages<T>> {
        if self.n_estimators == 0 || self.learning_rate <= 0. || !self.learning_rate.is_finite() {
            return Err("expected positive n_estimators and finite positive learning_rate");
        }
        let mass = sample_weight::check(Some(initial), n, Rules::FINITE_MASS)?;
        let mut rng = Mt19937::new(self.random_state);
        let mut weights = initial / mass;
        let mut stages = Stages {
            trees: Vec::new(),
            weights: Vec::new(),
            errors: Vec::new(),
        };
        let (cutoff, offset) = match objective {
            // Compute the ratio directly: 1 - 1/3 rounds above 2/3.
            Objective::Samme(k) => {
                let others = (k - 1) as f64;
                (others / k as f64, others.max(1.).ln())
            }
            Objective::R2 => (0.5, 0.),
        };
        let mut total = 0.;
        for round in 0..self.n_estimators {
            for (w, &original) in weights.iter_mut().zip(initial) {
                if original > 0. {
                    *w = w.max(f64::EPSILON);
                }
            }
            let (tree, losses) = fit(&weights, &mut rng)?;
            let error = weights.dot(&losses) / weights.sum();
            if !error.is_finite() {
                return Err("non-finite boosting loss");
            }
            if error > 0. && error >= cutoff {
                if round == 0 {
                    if matches!(objective, Objective::Samme(_)) {
                        return Err("first classifier is no better than random guessing");
                    }
                    stages.trees.push(tree);
                    stages.weights.push(0.);
                    stages.errors.push(error);
                }
                break;
            }
            let alpha = if error == 0. {
                1.
            } else {
                self.learning_rate * (((1. - error) / error).ln() + offset)
            };
            total += alpha;
            if !total.is_finite() || alpha <= 0. {
                return Err("invalid boosting weight; rescale the learning rate");
            }
            stages.trees.push(tree);
            stages.weights.push(alpha);
            stages.errors.push(error);
            if error == 0. || round + 1 == self.n_estimators {
                break;
            }
            // SAMME multiplies mistakes by exp(alpha); R2 multiplies by
            // beta^((1-loss)*rate). Both normalize to the same update for
            // their respective losses. Shift before exponentiating.
            let peak = losses.iter().copied().fold(0., f64::max);
            for (w, loss) in weights.iter_mut().zip(losses) {
                *w *= (alpha * (loss - peak)).exp();
            }
            weights /= weights.sum();
        }
        Ok(stages)
    }
}

impl AdaBoostClassifier {
    /// Nonnegative finite initial weights, one per row. Zero weights stay zero.
    pub fn fit_with_sample_weight(
        &self,
        x: &Matrix,
        y: &Labels,
        w: &Vector,
    ) -> Result<FittedAdaBoostClassifier> {
        let k = classes(x, y)?.len();
        self.options
            .train(Objective::Samme(k), y.len(), w, |weights, rng| {
                let tree = self
                    .estimator
                    .with_random_state(rng.interval(i32::MAX as usize - 1) as u64)
                    .fit_with_sample_weight(x, y, weights)?;
                let prediction = tree.predict(x)?;
                let losses =
                    Vector::from_iter(prediction.iter().zip(y).map(|(a, b)| f64::from(a != b)));
                Ok((tree, losses))
            })
            .map(FittedAdaBoostClassifier)
    }
}

impl FittedAdaBoostClassifier {
    pub fn classes(&self) -> &[usize] {
        self.0.trees[0].classes()
    }

    fn votes(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.0.trees[0].n_features())?;
        let mut votes = Matrix::zeros((x.nrows(), self.classes().len()));
        for (tree, &weight) in self.0.trees.iter().zip(&self.0.weights) {
            for (i, label) in tree.predict(x)?.iter().enumerate() {
                votes[[i, self.classes().binary_search(label).unwrap()]] += weight;
            }
        }
        Ok(votes)
    }

    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        Ok(self
            .votes(x)?
            .map_axis(Axis(1), |row| self.classes()[argmax(row)]))
    }

    /// SAMME softmax probabilities in sorted class order, not vote fractions.
    pub fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        let mut votes = self.votes(x)?;
        let k = votes.ncols() as f64;
        if k == 1. {
            votes.fill(1.);
            return Ok(votes);
        }
        // Centered class scores are (k * vote_fraction - 1) / (k - 1).
        // The common offset cancels in softmax.
        votes /= self.0.weights.iter().sum::<f64>();
        votes *= k / (k - 1.).powi(2);
        Ok(log_probabilities(votes).mapv_into(f64::exp))
    }
}

impl AdaBoostRegressor {
    pub fn with_loss(mut self, loss: AdaBoostLoss) -> Self {
        self.loss = loss;
        self
    }

    /// Nonnegative finite initial sampling weights, one per row. Zero-weight
    /// rows are excluded from both draws and residual normalization.
    pub fn fit_with_sample_weight(
        &self,
        x: &Matrix,
        y: &Vector,
        w: &Vector,
    ) -> Result<FittedAdaBoostRegressor> {
        supervised(x, y)?;
        self.options
            .train(Objective::R2, y.len(), w, |weights, rng| {
                let seed = rng.interval(i32::MAX as usize - 1) as u64;
                let mut mass = 0.;
                let mut cdf: Vec<_> = weights
                    .iter()
                    .map(|w| {
                        mass += w;
                        mass
                    })
                    .collect();
                for c in &mut cdf {
                    *c /= mass;
                }
                let ids: Vec<_> = (0..y.len())
                    .map(|_| {
                        let u = rng.uniform();
                        cdf.partition_point(|&c| c <= u)
                    })
                    .collect();
                let tree = self
                    .estimator
                    .with_random_state(seed)
                    .fit(&x.select(Axis(0), &ids), &y.select(Axis(0), &ids))?;
                let mut losses = tree.predict(x)?;
                let mut max = 0_f64;
                for ((v, &target), &weight) in losses.iter_mut().zip(y).zip(weights) {
                    *v = if weight > 0. { (*v - target).abs() } else { 0. };
                    max = max.max(*v);
                }
                if max > 0. {
                    losses.mapv_inplace(|v| {
                        let r = v / max;
                        match self.loss {
                            AdaBoostLoss::Linear => r,
                            AdaBoostLoss::Square => r * r,
                            AdaBoostLoss::Exponential => -(-r).exp_m1(),
                        }
                    });
                }
                Ok((tree, losses))
            })
            .map(FittedAdaBoostRegressor)
    }
}

fn weighted_median(values: &mut [(f64, f64)]) -> f64 {
    values.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let half = values.iter().map(|v| v.1).sum::<f64>() * 0.5;
    let mut cumulative = 0.;
    for &(value, weight) in values.iter() {
        cumulative += weight;
        if cumulative >= half {
            return value;
        }
    }
    unreachable!()
}

impl FittedAdaBoostRegressor {
    /// Weighted median, taking the smaller prediction at exactly half the mass.
    pub fn predict(&self, x: &Matrix) -> Result<Vector> {
        check(x, self.0.trees[0].n_features())?;
        let mut out = Vector::zeros(x.nrows());
        let mut values = Vec::with_capacity(self.0.trees.len());
        // Bound scratch independently of query length.
        for (batch, mut result) in x
            .axis_chunks_iter(Axis(0), 256)
            .zip(out.axis_chunks_iter_mut(Axis(0), 256))
        {
            let batch = batch.to_owned();
            let predictions = self
                .0
                .trees
                .iter()
                .map(|t| t.predict(&batch))
                .collect::<Result<Vec<_>>>()?;
            for (i, v) in result.iter_mut().enumerate() {
                values.clear();
                values.extend(
                    predictions
                        .iter()
                        .zip(&self.0.weights)
                        .map(|(p, &w)| (p[i], w)),
                );
                *v = weighted_median(&mut values);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array;

    #[test]
    fn samme_adjusts_for_class_count_and_shrinkage() -> Result<()> {
        // A stump can isolate only one class. It misses one of three rows.
        let x = array![[0.], [1.], [2.]];
        let m = AdaBoostClassifier::new()
            .with_n_estimators(1)
            .with_learning_rate(0.5)
            .fit(&x, &array![2, 4, 9])?;
        assert!((m.estimator_weights()[0] - 2_f64.ln()).abs() < 1e-12);
        assert_eq!(m.classes(), [2, 4, 9]);
        let p = m.predict_proba(&x)?;
        assert!((p[[0, 0]] - 0.75_f64.exp() / (0.75_f64.exp() + 2.)).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn perfect_and_chance_learners_stop_differently() -> Result<()> {
        let x = Matrix::ones((2, 1));
        let clf = AdaBoostClassifier::new();
        let y = array![8, 3];
        assert!(clf.fit(&x, &y).is_err());
        assert!(clf.fit(&Matrix::ones((3, 1)), &array![8, 3, 5]).is_err());
        let m = clf.fit_with_sample_weight(&x, &y, &array![1., 0.])?;
        assert_eq!(m.estimator_weights(), [1.]);
        assert_eq!(m.estimator_errors(), [0.]);
        assert_eq!(m.predict(&x)?, array![8, 8]);
        let single = clf.fit(&x, &array![3, 3])?;
        assert_eq!(single.predict_proba(&x)?, Matrix::ones((2, 1)));

        // The first R2 sample contains only row 1; loss is exactly 1/2.
        let reg = AdaBoostRegressor::new().fit(&x, &array![0., 2.])?;
        assert_eq!(reg.estimator_weights(), [0.]);
        assert_eq!(reg.predict(&x)?, array![2., 2.]);
        Ok(())
    }

    #[test]
    fn r2_excludes_zero_weight_outlier_and_takes_lower_median() -> Result<()> {
        assert_eq!(weighted_median(&mut [(10., 2.), (-1., 1.), (4., 1.)]), 4.);
        let x = Matrix::ones((3, 1));
        let y = array![3., 3., 100.];
        let reg = AdaBoostRegressor::new().with_loss(AdaBoostLoss::Square);
        let m = reg.fit_with_sample_weight(&x, &y, &array![1., 2., 0.])?;
        assert_eq!(m.estimator_errors(), [0.]);
        assert_eq!(
            m.predict(&Matrix::ones((257, 1)))?,
            Vector::from_elem(257, 3.)
        );
        assert!(
            reg.fit_with_sample_weight(&x, &y, &array![1., -1., 1.])
                .is_err()
        );
        assert!(reg.with_learning_rate(f64::NAN).fit(&x, &y).is_err());
        Ok(())
    }
}
