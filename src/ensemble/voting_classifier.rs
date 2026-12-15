use super::{Predictor, Trainer};
use crate::{Array2, Axis, Labels, Matrix, Result, argmax, check, classes};

/// Return one probability row per query, columns in sorted training-label order.
pub type ProbabilityPredictor = Box<dyn Fn(&Matrix) -> Result<Matrix> + Send + Sync>;
/// Fit a probability predictor using the original labels, without recoding.
pub type ProbabilityTrainer = Box<dyn Fn(&Matrix, &Labels) -> Result<ProbabilityPredictor>>;

enum Voters<H, S> {
    Hard(Vec<H>),
    Soft(Vec<S>),
}

/// Weighted hard or soft voting on dense finite rows × features and one
/// `usize` label per row. Trainers run sequentially on the entire input.
/// Voting draws no randomness; seed stochastic trainers individually.
/// Exact ties favor the smallest label. No mixing hard and soft predictors.
pub struct VotingClassifier {
    base: Voters<Trainer<usize>, ProbabilityTrainer>,
    weights: Vec<f64>,
}

pub struct FittedVotingClassifier {
    models: Voters<Predictor<usize>, ProbabilityPredictor>,
    weights: Vec<f64>,
    classes: Vec<usize>,
    width: usize,
}

impl VotingClassifier {
    /// Hard voting (default): one vote per trainer, using original labels.
    pub fn new(base: Vec<Trainer<usize>>) -> Self {
        Self {
            weights: vec![1.; base.len()],
            base: Voters::Hard(base),
        }
    }

    /// Average probability rows, equally weighted by default. Each trainer
    /// must emit **all** classes in sorted order, including absent predictions.
    pub fn soft(base: Vec<ProbabilityTrainer>) -> Self {
        Self {
            weights: vec![1.; base.len()],
            base: Voters::Soft(base),
        }
    }

    /// One finite, possibly signed weight per trainer. Hard votes need no
    /// normalization. Soft prediction requires a nonzero total; signed weights
    /// can extrapolate outside the probability interval.
    pub fn with_weights(mut self, weights: Vec<f64>) -> Self {
        self.weights = weights;
        self
    }

    pub fn fit(&self, x: &Matrix, y: &Labels) -> Result<FittedVotingClassifier> {
        let classes = classes(x, y)?;
        let count = match &self.base {
            Voters::Hard(base) => base.len(),
            Voters::Soft(base) => base.len(),
        };
        validate_weights(count, &self.weights)?;
        let models = match &self.base {
            Voters::Hard(base) => {
                Voters::Hard(base.iter().map(|fit| fit(x, y)).collect::<Result<_>>()?)
            }
            Voters::Soft(base) => {
                Voters::Soft(base.iter().map(|fit| fit(x, y)).collect::<Result<_>>()?)
            }
        };
        Ok(FittedVotingClassifier {
            models,
            weights: self.weights.clone(),
            classes,
            width: x.ncols(),
        })
    }
}

fn validate_weights(count: usize, weights: &[f64]) -> Result<()> {
    if count == 0 || count != weights.len() || !weights.iter().sum::<f64>().is_finite() {
        return Err("expected nonempty voters and one weight per voter with a finite sum");
    }
    Ok(())
}

/// Combine a samples × voters matrix of zero-based class indices.
///
/// As in `argmax(bincount(row, weights))`, the eligible indices run from
/// zero through the largest prediction **in this row**. An unvoted index
/// in that interval scores zero and can beat negative votes. Ties choose
/// the smallest index. The scratch space is one row of class totals.
pub fn hard_vote_indices(
    predictions: &Array2<usize>,
    n_classes: usize,
    weights: &[f64],
) -> Result<Labels> {
    validate_weights(predictions.ncols(), weights)?;
    if n_classes == 0 {
        return Err("expected at least one class");
    }
    let mut scores = vec![0.; n_classes];
    let mut result = Labels::zeros(predictions.nrows());
    for (output, row) in result.iter_mut().zip(predictions.rows()) {
        let mut last = 0;
        for (&code, &weight) in row.iter().zip(weights) {
            *scores.get_mut(code).ok_or("unknown class prediction")? += weight;
            last = last.max(code);
        }
        // Only touched bins can win with a positive total. Otherwise the
        // first zero (if any) wins, including cancellations and unvoted bins.
        let mut best = 0;
        for &code in row {
            if scores[code] > scores[best] || (scores[code] == scores[best] && code < best) {
                best = code;
            }
        }
        if scores[best] <= 0.
            && let Some(zero) = scores[..=last].iter().position(|&s| s == 0.)
        {
            best = zero;
        }
        *output = best;
        for &code in row {
            scores[code] = 0.;
        }
    }
    Ok(result)
}

impl FittedVotingClassifier {
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }

    /// Unweighted hard-vote features, one column per voter. Values index
    /// [`Self::classes`]; `predict` returns original labels instead.
    pub fn transform_hard(&self, x: &Matrix) -> Result<Array2<usize>> {
        let Voters::Hard(models) = &self.models else {
            return Err("transform_hard requires hard voting");
        };
        check(x, self.width)?;
        let mut out = Array2::zeros((x.nrows(), models.len()));
        for (model, mut column) in models.iter().zip(out.columns_mut()) {
            let labels = model(x)?;
            if labels.len() != x.nrows() {
                return Err("voter returned wrong row count");
            }
            for (code, label) in column.iter_mut().zip(&labels) {
                *code = self
                    .classes
                    .binary_search(label)
                    .map_err(|_| "unknown class prediction")?;
            }
        }
        Ok(out)
    }

    /// Unweighted probabilities, one block per voter in sorted class order.
    pub fn transform_soft(&self, x: &Matrix) -> Result<Matrix> {
        let Voters::Soft(models) = &self.models else {
            return Err("transform_soft requires soft voting");
        };
        check(x, self.width)?;
        let k = self.classes.len();
        let mut out = Matrix::zeros((x.nrows(), models.len() * k));
        for (model, mut block) in models.iter().zip(out.axis_chunks_iter_mut(Axis(1), k)) {
            block.assign(&self.probabilities(model, x)?);
        }
        Ok(out)
    }

    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        let scores = match &self.models {
            // For many classes, store one index per voter instead of a
            // samples × classes table. Signed votes also need each row's range.
            Voters::Hard(models)
                if self.classes.len() > models.len() || self.weights.iter().any(|w| *w < 0.) =>
            {
                let indices =
                    hard_vote_indices(&self.transform_hard(x)?, self.classes.len(), &self.weights)?;
                return Ok(indices.mapv_into(|i| self.classes[i]));
            }
            Voters::Hard(models) => {
                check(x, self.width)?;
                let mut votes = Matrix::zeros((x.nrows(), self.classes.len()));
                for (model, &weight) in models.iter().zip(&self.weights) {
                    let labels = model(x)?;
                    if labels.len() != x.nrows() {
                        return Err("voter returned wrong row count");
                    }
                    for (i, label) in labels.iter().enumerate() {
                        let j = self
                            .classes
                            .binary_search(label)
                            .map_err(|_| "unknown class prediction")?;
                        votes[[i, j]] += weight;
                    }
                }
                votes
            }
            Voters::Soft(_) => self.predict_proba(x)?,
        };
        Ok(scores.map_axis(Axis(1), |row| self.classes[argmax(row)]))
    }

    fn probabilities(&self, model: &ProbabilityPredictor, x: &Matrix) -> Result<Matrix> {
        let p = model(x)?;
        if p.dim() != (x.nrows(), self.classes.len())
            || p.iter().any(|v| !(0.0..=1.0).contains(v))
            || p.rows()
                .into_iter()
                .any(|row| (row.sum() - 1.).abs() > 1e-8)
        {
            return Err("expected one probability distribution per query over all classes");
        }
        Ok(p)
    }

    /// Weighted probabilities in sorted class order. Hard voting returns an error.
    pub fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        let Voters::Soft(models) = &self.models else {
            return Err("predict_proba requires soft voting");
        };
        check(x, self.width)?;
        let total = self.weights.iter().sum::<f64>();
        if total == 0. {
            return Err("soft voting requires a nonzero weight sum");
        }
        let mut out = Matrix::zeros((x.nrows(), self.classes.len()));
        for (model, &weight) in models.iter().zip(&self.weights) {
            out.scaled_add(weight, &self.probabilities(model, x)?);
        }
        out /= total;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{array, dummy::DummyClassifier, tree::DecisionTreeClassifier};

    fn majority() -> Trainer<usize> {
        Box::new(|x, y| {
            let m = DummyClassifier::fit(x, y)?;
            Ok(Box::new(move |q| m.predict(q)))
        })
    }

    fn tree() -> Trainer<usize> {
        Box::new(|x, y| {
            let m = DecisionTreeClassifier::new().fit(x, y)?;
            Ok(Box::new(move |q| m.predict(q)))
        })
    }

    #[test]
    fn weights_break_ties_between_heterogeneous_voters() -> Result<()> {
        let x = array![[0.], [1.], [2.]];
        let y = array![11, 11, 2];
        let tied = VotingClassifier::new(vec![majority(), tree()]).fit(&x, &y)?;
        assert_eq!(tied.transform_hard(&x)?, array![[1, 1], [1, 1], [1, 0]]);
        assert!(tied.transform_soft(&x).is_err());
        assert_eq!(tied.predict(&x)?, y);
        assert!(tied.predict_proba(&x).is_err());
        let weighted = VotingClassifier::new(vec![majority(), tree()])
            .with_weights(vec![2., 1.])
            .fit(&x, &y)?;
        assert_eq!(weighted.predict(&x)?, array![11, 11, 11]);
        Ok(())
    }

    #[test]
    fn reject_malformed_voters_and_weights() -> Result<()> {
        let x = array![[0.], [1.]];
        let y = array![3, 7];
        let invalid =
            VotingClassifier::new(vec![Box::new(|_, _| Ok(Box::new(|_| Ok(array![3, 5]))))]);
        assert!(invalid.fit(&x, &y)?.predict(&x).is_err());
        let invalid = VotingClassifier::soft(vec![Box::new(|_, _| {
            Ok(Box::new(|_| Ok(Matrix::ones((2, 2)))))
        })]);
        assert!(invalid.fit(&x, &y)?.predict(&x).is_err());
        for weights in [vec![], vec![1., 2.], vec![f64::INFINITY], vec![f64::NAN]] {
            assert!(
                VotingClassifier::new(vec![majority()])
                    .with_weights(weights)
                    .fit(&x, &y)
                    .is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn signed_votes_include_internal_gaps_but_not_unseen_suffixes() -> Result<()> {
        let votes = array![[0, 2], [0, 1], [1, 2], [0, 0], [2, 2]];
        assert_eq!(
            hard_vote_indices(&votes, 4, &[-2., -1.])?,
            array![1, 1, 0, 0, 0]
        );
        assert_eq!(
            hard_vote_indices(&votes, 4, &[1., -1.])?,
            array![0, 0, 1, 0, 0]
        );
        assert_eq!(hard_vote_indices(&votes, 4, &[0., 0.])?, Labels::zeros(5));
        assert!(hard_vote_indices(&votes, 2, &[1., -1.]).is_err());
        Ok(())
    }

    #[test]
    fn signed_soft_predictions_may_extrapolate_but_features_stay_probabilities() -> Result<()> {
        let x = array![[0.], [1.], [2.], [3.]];
        let y = array![9, 9, 9, 3];
        let q = array![[3.]];
        let vote = |weights| {
            VotingClassifier::soft(vec![
                Box::new(|x, y| {
                    let model = DecisionTreeClassifier::new().fit(x, y)?;
                    Ok(Box::new(move |q| model.predict_proba(q)))
                }),
                Box::new(|x, y| {
                    let model = DummyClassifier::fit(x, y)?;
                    Ok(Box::new(move |q| model.predict_proba(q)))
                }),
            ])
            .with_weights(weights)
            .fit(&x, &y)
        };
        let model = vote(vec![2., -1.])?;
        assert_eq!(model.transform_soft(&q)?, array![[1., 0., 0.25, 0.75]]);
        assert!(model.transform_hard(&q).is_err());
        assert_eq!(model.predict_proba(&q)?, array![[1.75, -0.75]]);
        assert_eq!(model.predict(&q)?, array![3]);
        let cancelled = vote(vec![1., -1.])?;
        assert_eq!(model.transform_soft(&q)?, cancelled.transform_soft(&q)?);
        assert!(cancelled.predict(&q).is_err());
        Ok(())
    }
}
