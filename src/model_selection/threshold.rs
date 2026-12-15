use super::{CandidateResult, Direction, Split, best_candidate, cross_fit};
use crate::{Labels, Matrix, Result, Vector, check, classes};

/// Binary classification with an inclusive cutoff. Defaults to 0.5 and the
/// larger label as positive. Set `threshold` to zero for a signed margin.
/// The response callback must score the chosen positive label, including when
/// `pos_label` selects the smaller label.
#[derive(Clone, Copy, Debug)]
pub struct FixedThresholdClassifier {
    pub threshold: f64,
    pub pos_label: Option<usize>,
}

impl Default for FixedThresholdClassifier {
    fn default() -> Self {
        Self::new(0.5)
    }
}

/// A fitted binary estimator with its response callback and decision rule.
pub struct FittedThresholdClassifier<F, R> {
    pub estimator: F,
    response: R,
    labels: [usize; 2],
    threshold: f64,
    width: usize,
}

fn binary_labels(x: &Matrix, y: &Labels, positive: Option<usize>) -> Result<[usize; 2]> {
    let labels = classes(x, y)?;
    let &[lo, hi] = labels.as_slice() else {
        return Err("thresholding requires two classes");
    };
    match positive.unwrap_or(hi) {
        p if p == hi => Ok([lo, hi]),
        p if p == lo => Ok([hi, lo]),
        _ => Err("positive label is not a training class"),
    }
}

fn validate_scores(scores: &Vector, n: usize) -> Result<()> {
    if scores.len() != n || scores.iter().any(|s| !s.is_finite()) {
        return Err("expected one finite positive-class response per row");
    }
    Ok(())
}

fn classify(scores: &Vector, threshold: f64, labels: [usize; 2]) -> Labels {
    scores.mapv(|s| labels[usize::from(s >= threshold)])
}

impl FixedThresholdClassifier {
    pub fn new(threshold: f64) -> Self {
        Self {
            threshold,
            pos_label: None,
        }
    }

    /// Fit on finite dense rows with one integer label each. `response` returns
    /// one finite probability or decision score per row; no range is inferred.
    pub fn fit<F, R>(
        &self,
        x: &Matrix,
        y: &Labels,
        fit: impl Fn(&Matrix, &Labels) -> Result<F>,
        response: R,
    ) -> Result<FittedThresholdClassifier<F, R>>
    where
        R: Fn(&F, &Matrix) -> Result<Vector>,
    {
        if !self.threshold.is_finite() {
            return Err("threshold must be finite");
        }
        let labels = binary_labels(x, y, self.pos_label)?;
        Ok(FittedThresholdClassifier {
            estimator: fit(x, y)?,
            response,
            labels,
            threshold: self.threshold,
            width: x.ncols(),
        })
    }
}

impl<F, R: Fn(&F, &Matrix) -> Result<Vector>> FittedThresholdClassifier<F, R> {
    pub fn threshold(&self) -> f64 {
        self.threshold
    }

    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        check(x, self.width)?;
        let scores = (self.response)(&self.estimator, x)?;
        validate_scores(&scores, x.nrows())?;
        Ok(classify(&scores, self.threshold, self.labels))
    }
}

/// Tune a binary cutoff over an explicit grid and at least two supplied splits.
/// Uses the same positive-label and response conventions as [`FixedThresholdClassifier`].
/// The grid, scorer and direction are required; no threshold interpolation or
/// implicit score negation is applied. For shuffled folds use [`super::stratified_k_fold`]
/// with a fixed seed, and separately seed any randomized base estimator.
pub struct TunedThresholdClassifierCV {
    pub thresholds: Vec<f64>,
    pub pos_label: Option<usize>,
    pub direction: Direction,
    pub splits: Vec<Split>,
}

/// Fold scores in supplied threshold order, and the all-row refit.
pub struct TunedThresholdResult<F, R> {
    pub candidates: Vec<CandidateResult>,
    pub best_index: usize,
    pub best_estimator: FittedThresholdClassifier<F, R>,
}

impl<F, R: Fn(&F, &Matrix) -> Result<Vector>> TunedThresholdResult<F, R> {
    pub fn best_threshold(&self) -> f64 {
        self.best_estimator.threshold()
    }

    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        self.best_estimator.predict(x)
    }
}

impl TunedThresholdClassifierCV {
    pub fn new(thresholds: Vec<f64>, direction: Direction, splits: Vec<Split>) -> Self {
        Self {
            thresholds,
            pos_label: None,
            direction,
            splits,
        }
    }

    /// Fit a fresh model and preprocessing once per training fold. Score all
    /// cutoffs on that fold's held-out responses using the original labels.
    /// Each fold has equal weight; exact ties favor the first supplied cutoff.
    pub fn fit<F, R>(
        &self,
        x: &Matrix,
        y: &Labels,
        fit: impl Fn(&Matrix, &Labels) -> Result<F>,
        response: R,
        score: impl Fn(&Labels, &Labels) -> Result<f64>,
    ) -> Result<TunedThresholdResult<F, R>>
    where
        R: Fn(&F, &Matrix) -> Result<Vector>,
    {
        let labels = binary_labels(x, y, self.pos_label)?;
        if self.thresholds.is_empty() || self.thresholds.iter().any(|t| !t.is_finite()) {
            return Err("expected a nonempty finite threshold grid");
        }
        let mut candidates: Vec<_> = self
            .thresholds
            .iter()
            .map(|_| CandidateResult::new(self.splits.len()))
            .collect();
        cross_fit(x, y, &self.splits, 2, &fit, |model, test, actual, _| {
            let scores = response(&model, test)?;
            validate_scores(&scores, test.nrows())?;
            for (&threshold, candidate) in self.thresholds.iter().zip(&mut candidates) {
                let predicted = classify(&scores, threshold, labels);
                candidate.record(score(actual, &predicted)?)?;
            }
            Ok(())
        })?;
        let best_index = best_candidate(&mut candidates, self.direction)?;
        Ok(TunedThresholdResult {
            candidates,
            best_index,
            best_estimator: FittedThresholdClassifier {
                estimator: fit(x, y)?,
                response,
                labels,
                threshold: self.thresholds[best_index],
                width: x.ncols(),
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{array, metrics::native::accuracy_score};
    use std::cell::Cell;

    #[test]
    fn inclusive_margin_for_smaller_positive_label() -> Result<()> {
        let x = array![[-1.], [0.], [2.]];
        let y = array![42, 7, 7];
        let mut config = FixedThresholdClassifier::new(0.);
        config.pos_label = Some(7);
        let model = config.fit(&x, &y, |_, _| Ok(()), |_, x| Ok(x.column(0).to_owned()))?;
        assert_eq!(model.predict(&x)?, y);
        config.pos_label = Some(1);
        assert!(
            config
                .fit(&x, &y, |_, _| Ok(()), |_, _| Ok(array![]))
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn one_fit_per_fold_equal_weight_and_first_tie() -> Result<()> {
        let x = array![[0.1], [0.8], [0.2], [0.4], [0.6], [0.9]];
        let y = array![5, 9, 5, 9, 5, 9];
        let mut config = TunedThresholdClassifierCV::new(
            vec![0.8, 0.3, 0.1, 0.5],
            Direction::Maximize,
            vec![
                Split {
                    train: vec![2, 3, 4, 5],
                    test: vec![0, 1],
                },
                Split {
                    train: vec![0, 1],
                    test: vec![2, 3, 4, 5],
                },
            ],
        );
        let calls = Cell::new(0);
        let fit = |train: &Matrix, _: &Labels| {
            calls.set(calls.get() + 1);
            Ok(train.column(0).to_vec())
        };
        let response = |train: &Vec<f64>, test: &Matrix| {
            if train.len() < y.len() {
                assert!(test.iter().all(|v| !train.contains(v)));
            }
            Ok(test.column(0).to_owned())
        };
        let model = config.fit(&x, &y, fit, response, accuracy_score)?;
        assert_eq!(calls.get(), 3);
        assert_eq!(model.best_estimator.estimator.len(), 6);
        assert_eq!(model.candidates[0].fold_scores, [1., 0.75]);
        assert_eq!(model.candidates[1].mean_score, 0.875);
        assert_eq!(model.best_threshold(), 0.8);
        assert_eq!(model.predict(&x)?, array![5, 9, 5, 5, 5, 9]);
        config.direction = Direction::Minimize;
        let worst = config.fit(&x, &y, fit, response, accuracy_score)?;
        assert_eq!(worst.best_threshold(), 0.1);
        assert!(
            config
                .fit(&x, &y, fit, response, |_, _| Ok(f64::NAN))
                .is_err()
        );
        config.splits[0].train.push(1);
        assert!(config.fit(&x, &y, fit, response, accuracy_score).is_err());
        Ok(())
    }
}
