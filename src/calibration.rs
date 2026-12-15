//! Cross-validated calibration of binary and multiclass classifier responses.
//! With `full`, the original FerroLearn classifier and method are available
//! under `calibration::backend`.

use crate::{
    Labels, Matrix, Result, Vector, argmax, check, classes, finite_matrix,
    isotonic::{IsotonicModel, IsotonicRegression, OutOfBounds},
    lbfgs, logit,
    model_selection::{Split, cross_fit},
    reduction::roundoff,
};

#[cfg(feature = "full")]
pub use ferrolearn_model_sel as backend;

/// Independent one-vs-rest calibration curves.
#[derive(Clone, Copy, Debug, Default)]
pub enum CalibrationMethod {
    /// Platt scaling with class-count-smoothed targets.
    #[default]
    Sigmoid,
    /// Nondecreasing least squares, clipping outside the observed score range.
    Isotonic,
}

/// Format returned by the response callback at both fit and prediction time.
#[derive(Clone, Copy, Debug, Default)]
pub enum CalibrationInput {
    /// Class probabilities. Sigmoid calibration uses log-odds, clipping at
    /// machine epsilon; isotonic regression uses the probabilities directly.
    #[default]
    Probabilities,
    /// Finite decision scores, used directly by both methods.
    DecisionScores,
}

/// Calibrate on held-out responses, never the base estimator's training rows.
///
/// Supply at least two train/test splits; for reproducible shuffled folds see
/// [`crate::model_selection::stratified_k_fold`]. Seed the estimator separately.
/// Each training fold must contain every class. Defaults to probability input,
/// sigmoid calibration and averaging separately calibrated fold estimators.
/// Set `ensemble = false` for a single curve per response fitted to pooled
/// out-of-fold scores and a single estimator refitted on all rows. In that mode
/// test sets must partition the input exactly once. No sample weights or
/// prefit mode are supported.
pub struct CalibratedClassifierCV {
    pub method: CalibrationMethod,
    pub input: CalibrationInput,
    pub ensemble: bool,
    pub splits: Vec<Split>,
}

/// Calibrated estimator(s) and their original label order (ascending).
pub struct FittedCalibratedClassifier<F, R> {
    models: Vec<(F, CalibrationMap)>,
    response: R,
    classes: Vec<usize>,
    width: usize,
}

/// A fitted mapping from classifier responses to calibrated probabilities.
/// Use this directly when the base estimator supplies its own held-out scores.
pub struct CalibrationMap {
    curves: Vec<Curve>,
    input: CalibrationInput,
    method: CalibrationMethod,
    classes: usize,
}

enum Curve {
    Sigmoid {
        center: f64,
        scale: f64,
        slope: f64,
        intercept: f64,
    },
    Isotonic(IsotonicModel),
}

impl Curve {
    fn fit(method: CalibrationMethod, scores: &Vector, y: &Labels, label: usize) -> Result<Self> {
        let mut targets = y.mapv(|v| f64::from(v == label));
        if matches!(method, CalibrationMethod::Isotonic) {
            let model = IsotonicRegression {
                out_of_bounds: OutOfBounds::Clip,
                ..Default::default()
            }
            .fit(scores, &targets)?;
            return Ok(Self::Isotonic(model));
        }

        let positives = targets.sum();
        let negatives = y.len() as f64 - positives;
        // Store hard label minus smoothed target. Computing the positive
        // correction directly avoids subtracting two probabilities near 1.
        targets.mapv_inplace(|v| {
            if v == 1. {
                1. / (positives + 2.)
            } else {
                -1. / (negatives + 2.)
            }
        });
        // Keep ordinary logit units. As in the reference, rescale large
        // responses at 30; also amplify narrow spans so the slope gradient
        // does not disappear below the optimizer's absolute tolerance.
        let lo = scores.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let center = lo.midpoint(hi);
        let radius = (hi - center).max(center - lo);
        let scale = if radius == 0. || (1.0..30.0).contains(&radius) {
            1.
        } else {
            radius
        };
        let scaled = scores.mapv(|v| (v - center) / scale);
        let initial = ((positives + 1.) / (negatives + 1.)).ln();
        let solution = lbfgs::minimize(vec![0., initial], 100, 1e-10, |w, g| {
            let mut loss = 0.;
            let mut tail = 0.;
            for (&s, &offset) in scaled.iter().zip(&targets) {
                let z = w[0] * s + w[1];
                let (hard_loss, gradient) = logit::binary_loss(z, usize::from(offset > 0.));
                loss += hard_loss + offset * z;
                let residual = gradient + offset;
                g[0] += residual * s;
                // Opposite margins can cancel exactly. A spurious intercept
                // can break a 50:50 tie even if the loss is unchanged.
                let next = g[1] + residual;
                tail += roundoff(g[1], residual, next);
                g[1] = next;
            }
            g[1] += tail;
            loss
        })?;
        Ok(Self::Sigmoid {
            center,
            scale,
            slope: solution.params[0],
            intercept: solution.params[1],
        })
    }

    fn predict(&self, scores: &Vector) -> Result<Vector> {
        match *self {
            Self::Isotonic(ref model) => model.predict(scores),
            Self::Sigmoid {
                center,
                scale,
                slope,
                intercept,
            } => Ok(scores.mapv(|v| {
                let z = if slope == 0. {
                    intercept
                } else {
                    slope * ((v - center) / scale) + intercept
                };
                logit::binary_probabilities(z)[1]
            })),
        }
    }
}

impl CalibrationInput {
    fn prepare(
        self,
        method: CalibrationMethod,
        scores: Matrix,
        rows: usize,
        classes: usize,
    ) -> Result<Matrix> {
        if rows == 0 || scores.nrows() != rows || !finite_matrix(scores.view()) {
            return Err("expected finite responses aligned with X");
        }
        if matches!(self, Self::Probabilities)
            && (scores.iter().any(|p| !(0.0..=1.0).contains(p))
                || (scores.ncols() > 1
                    && scores
                        .rows()
                        .into_iter()
                        .any(|row| (row.sum() - 1.).abs() > 1e-8)))
        {
            return Err("expected probabilities in [0, 1] with normalized class rows");
        }
        // For binary data only the larger label's response is calibrated.
        let mut scores = match (classes, scores.ncols()) {
            (2, 2) => scores.slice_move(ndarray::s![.., 1..]),
            (2, 1) => scores,
            (n, k) if n == k => scores,
            _ => return Err("expected one response per class or one binary response"),
        };
        if matches!(
            (self, method),
            (Self::Probabilities, CalibrationMethod::Sigmoid)
        ) {
            scores.mapv_inplace(|p| {
                let p = p.clamp(f64::EPSILON, 1. - f64::EPSILON);
                // Match the reference logit: close to even odds avoid
                // subtracting nearly equal logarithms or rounding p/(1-p).
                if (0.3..=0.65).contains(&p) {
                    let d = 2. * (p - 0.5);
                    d.ln_1p() - (-d).ln_1p()
                } else {
                    (p / (1. - p)).ln()
                }
            });
        }
        Ok(scores)
    }
}

impl CalibrationMap {
    /// Fit on responses from rows the base classifier did **not** train on.
    /// `classes` lists the classifier's labels in ascending column order,
    /// including any absent from this holdout. For binary classification a
    /// single response column denotes the larger label.
    pub fn fit(
        method: CalibrationMethod,
        input: CalibrationInput,
        responses: Matrix,
        y: &Labels,
        classes: &[usize],
    ) -> Result<Self> {
        if classes.len() < 2 || classes.windows(2).any(|p| p[0] >= p[1]) {
            return Err("expected at least two distinct classes in ascending order");
        }
        if y.iter().any(|label| classes.binary_search(label).is_err()) {
            return Err("unknown calibration class");
        }
        let scores = input.prepare(method, responses, y.len(), classes.len())?;
        Self::from_scores(method, input, &scores, y, classes)
    }

    // Pooled cross-validation has already prepared each fold's responses.
    fn from_scores(
        method: CalibrationMethod,
        input: CalibrationInput,
        scores: &Matrix,
        y: &Labels,
        classes: &[usize],
    ) -> Result<Self> {
        let labels = if classes.len() == 2 {
            &classes[1..]
        } else {
            classes
        };
        let curves = labels
            .iter()
            .enumerate()
            .map(|(j, &label)| Curve::fit(method, &scores.column(j).to_owned(), y, label))
            .collect::<Result<_>>()?;
        Ok(Self {
            curves,
            input,
            method,
            classes: classes.len(),
        })
    }

    /// Apply the learned curves in training class order. For binary outputs
    /// the first probability is the complement of the second. Multiclass
    /// outputs are normalized per row, using a uniform row if all are zero.
    pub fn predict_proba(&self, responses: Matrix) -> Result<Matrix> {
        let rows = responses.nrows();
        let scores = self
            .input
            .prepare(self.method, responses, rows, self.classes)?;
        let mut probs = Matrix::zeros((rows, self.classes));
        for (j, curve) in self.curves.iter().enumerate() {
            let p = curve.predict(&scores.column(j).to_owned())?;
            if self.classes == 2 {
                for (mut row, value) in probs.rows_mut().into_iter().zip(p) {
                    row[0] = 1. - value;
                    row[1] = value;
                }
                return Ok(probs);
            }
            probs.column_mut(j).assign(&p);
        }
        for mut row in probs.rows_mut() {
            let sum = row.sum();
            if sum == 0. {
                row.fill(1. / self.classes as f64);
            } else {
                row /= sum;
            }
        }
        Ok(probs)
    }
}

impl CalibratedClassifierCV {
    pub fn new(splits: Vec<Split>) -> Self {
        Self {
            method: CalibrationMethod::Sigmoid,
            input: CalibrationInput::Probabilities,
            ensemble: true,
            splits,
        }
    }

    /// `x` is a finite dense sample-by-feature matrix, `y` one integer label
    /// per row. `fit` must build a fresh estimator including preprocessing from
    /// just its arguments. `response` returns a finite dense matrix of decision
    /// scores or probabilities with columns in ascending label order, as set
    /// by `input`. Probability rows must sum to one (tolerance 1e-8), except
    /// that binary classifiers may return only the larger label's column.
    pub fn fit<F, R>(
        &self,
        x: &Matrix,
        y: &Labels,
        fit: impl Fn(&Matrix, &Labels) -> Result<F>,
        response: R,
    ) -> Result<FittedCalibratedClassifier<F, R>>
    where
        R: Fn(&F, &Matrix) -> Result<Matrix>,
    {
        let classes = classes(x, y)?;
        if classes.len() < 2 {
            return Err("calibration requires at least two classes");
        }
        let calibrate = |scores: &Matrix, actual: &Labels| {
            CalibrationMap::from_scores(self.method, self.input, scores, actual, &classes)
        };
        let mut models = Vec::new();
        let width = if classes.len() == 2 { 1 } else { classes.len() };
        let mut pooled = (!self.ensemble).then(|| Matrix::zeros((y.len(), width)));
        let mut seen = vec![false; y.len()];
        cross_fit(
            x,
            y,
            &self.splits,
            classes.len(),
            &fit,
            |model, test, actual, ids| {
                let scores = self.input.prepare(
                    self.method,
                    response(&model, test)?,
                    test.nrows(),
                    classes.len(),
                )?;
                if let Some(oof) = &mut pooled {
                    for (&i, row) in ids.iter().zip(scores.rows()) {
                        if seen[i] {
                            return Err("repeated out-of-fold row");
                        }
                        seen[i] = true;
                        oof.row_mut(i).assign(&row);
                    }
                } else {
                    models.push((model, calibrate(&scores, actual)?));
                }
                Ok(())
            },
        )?;
        if let Some(scores) = pooled {
            if seen.contains(&false) {
                return Err("missing out-of-fold row");
            }
            let curves = calibrate(&scores, y)?;
            models.push((fit(x, y)?, curves));
        }
        Ok(FittedCalibratedClassifier {
            models,
            response,
            classes,
            width: x.ncols(),
        })
    }
}

impl<F, R: Fn(&F, &Matrix) -> Result<Matrix>> FittedCalibratedClassifier<F, R> {
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }

    /// Return probabilities in ascending class order. Multiclass curves are
    /// normalized per estimator; a row of all zeros becomes uniform.
    pub fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.width)?;
        let mut total = Matrix::zeros((x.nrows(), self.classes.len()));
        for (model, calibration) in &self.models {
            let responses = (self.response)(model, x)?;
            if responses.nrows() != x.nrows() {
                return Err("expected responses aligned with X");
            }
            total += &calibration.predict_proba(responses)?;
        }
        Ok(total / self.models.len() as f64)
    }

    /// Return original labels, choosing the smaller label on a probability tie.
    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        let p = self.predict_proba(x)?;
        Ok(Labels::from_iter(
            p.rows().into_iter().map(|row| self.classes[argmax(row)]),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array;

    fn splits() -> Vec<Split> {
        vec![
            Split {
                train: vec![0, 3],
                test: vec![2, 1],
            },
            Split {
                train: vec![1, 2],
                test: vec![3, 0],
            },
        ]
    }

    #[test]
    fn symmetric_margins_keep_the_midpoint_tied_across_scales() -> Result<()> {
        for unit in [1e-200, 1., 10., 1e200] {
            let map = CalibrationMap::fit(
                CalibrationMethod::Sigmoid,
                CalibrationInput::DecisionScores,
                array![[-3.], [-2.], [-1.], [1.], [2.], [3.]] * unit,
                &array![7, 7, 7, 42, 42, 42],
                &[7, 42],
            )?;
            let p = map.predict_proba(array![[-unit], [0.], [unit]])?;
            assert_eq!(p.row(1), array![0.5, 0.5]);
            assert!(p[[0, 1]] < 0.5 && p[[2, 1]] > 0.5);
        }
        Ok(())
    }

    #[test]
    fn calibration_map_uses_training_classes_even_when_the_holdout_has_only_one() -> Result<()> {
        let fit = |classes: &[usize]| {
            CalibrationMap::fit(
                CalibrationMethod::Sigmoid,
                CalibrationInput::Probabilities,
                array![[0.1], [0.9]],
                &array![42, 42],
                classes,
            )
        };
        // Two positives, no negatives: every target is (2 + 1) / (2 + 2).
        let map = fit(&[7, 42])?;
        let p = map.predict_proba(array![[1., 0.], [0., 1.]])?;
        for row in p.rows() {
            assert!((row[1] - 0.75).abs() < 1e-12);
            assert_eq!(row.sum(), 1.);
        }
        assert!(map.predict_proba(array![[0.1, 0.7]]).is_err());
        assert!(fit(&[7, 8]).is_err());
        assert!(fit(&[42, 7]).is_err());
        assert!(fit(&[42, 42]).is_err());
        Ok(())
    }

    #[test]
    fn pooled_sigmoid_uses_unseen_rows_then_refits() -> Result<()> {
        let x = array![[0., -1e200], [1., 1e200], [2., -1e200], [3., 1e200]];
        let y = array![4, 20, 4, 20];
        let mut config = CalibratedClassifierCV::new(splits());
        config.input = CalibrationInput::DecisionScores;
        config.ensemble = false;
        let fit = |train: &Matrix, _: &Labels| Ok(train.column(0).to_owned());
        let response = |train: &Vector, query: &Matrix| {
            for id in query.column(0) {
                assert_eq!(train.iter().any(|v| v == id), train.len() == 4);
            }
            Ok(query.select(crate::Axis(1), &[1]))
        };
        let model = config.fit(&x, &y, fit, response)?;
        assert_eq!(model.classes(), [4, 20]);
        assert_eq!(model.models[0].0.len(), 4);
        let p = model.predict_proba(&x)?;
        // Two distinct scores and two parameters fit both Platt targets exactly.
        for (row, expected) in p.rows().into_iter().zip([0.25, 0.75, 0.25, 0.75]) {
            assert!((row[1] - expected).abs() < 1e-8);
            assert_eq!(row.sum(), 1.);
        }
        assert_eq!(model.predict(&x)?, y);
        config.splits[1] = config.splits[0].clone();
        assert!(config.fit(&x, &y, fit, response).is_err());
        config.splits = splits();
        config.splits[1].test.pop();
        assert!(config.fit(&x, &y, fit, response).is_err());
        Ok(())
    }

    #[test]
    fn sigmoid_uses_log_odds_for_probability_inputs() -> Result<()> {
        let x = array![[0.25], [0.75], [0.25], [0.75]];
        let y = array![4, 20, 4, 20];
        let mut config = CalibratedClassifierCV::new(splits());
        config.ensemble = false;
        let model = config.fit(&x, &y, |_, _| Ok(()), |_, x| Ok(x.clone()))?;
        // The input probabilities already equal the smoothed targets, so
        // calibration must leave probabilities between the two knots intact.
        let query = array![[0.], [0.35], [0.6], [1.]];
        let p = model.predict_proba(&query)?;
        for (actual, expected) in p.column(1).iter().zip(&query) {
            assert!((actual - expected).abs() < 1e-8);
        }
        assert!(model.predict_proba(&array![[1.01]]).is_err());
        Ok(())
    }

    #[test]
    fn isotonic_ensemble_and_pooled_calibration_differ() -> Result<()> {
        let x = array![[0.], [1.], [2.], [3.]];
        let y = array![4, 20, 4, 20];
        let mut config = CalibratedClassifierCV::new(splits());
        config.input = CalibrationInput::DecisionScores;
        config.method = CalibrationMethod::Isotonic;
        let fit = |_: &Matrix, _: &Labels| Ok(());
        let response = |_: &(), x: &Matrix| Ok(x.clone());
        let ensemble = config.fit(&x, &y, fit, response)?;
        // One decreasing pair pools at 1/2. The other interpolates from 0 to 1.
        let p = ensemble.predict_proba(&array![[-1.], [1.5], [4.]])?;
        assert_eq!(p.column(1), array![0.25, 0.5, 0.75]);
        config.ensemble = false;
        let pooled = config.fit(&x, &y, fit, response)?;
        assert_eq!(
            pooled.predict_proba(&x)?.column(1),
            array![0., 0.5, 0.5, 1.]
        );
        assert_eq!(pooled.predict(&x)?, array![4, 4, 4, 20]);
        Ok(())
    }

    #[test]
    fn multiclass_normalization_and_response_validation() -> Result<()> {
        let x = array![
            [0., 0., 1.],
            [1., 0., 0.],
            [0., 1., 0.],
            [0., 0., 1.],
            [1., 0., 0.],
            [0., 1., 0.]
        ];
        let y = array![90, 7, 13, 90, 7, 13];
        let mut config =
            CalibratedClassifierCV::new(crate::model_selection::stratified_k_fold(&y, 2, 15)?);
        config.input = CalibrationInput::DecisionScores;
        config.method = CalibrationMethod::Isotonic;
        let fit = |_: &Matrix, _: &Labels| Ok(());
        let model = config.fit(&x, &y, fit, |_, x| Ok(x.clone()))?;
        let test = array![[0., 0.25, 0.75], [1., 1., 0.], [0., 0., 0.]];
        let p = model.predict_proba(&test)?;
        assert_eq!(p.row(0), array![0., 0.25, 0.75]);
        assert_eq!(p.row(1), array![0.5, 0.5, 0.]);
        assert_eq!(p.row(2), array![1. / 3., 1. / 3., 1. / 3.]);
        assert_eq!(model.predict(&test)?, array![90, 7, 7]);
        assert!(
            config
                .fit(&x, &y, fit, |_, x| Ok(Matrix::zeros((x.nrows(), 2))))
                .is_err()
        );
        assert!(
            config
                .fit(&x, &y, fit, |_, x| Ok(Matrix::from_elem(x.dim(), f64::NAN)))
                .is_err()
        );
        config.splits[0].train.pop();
        assert!(config.fit(&x, &y, fit, |_, x| Ok(x.clone())).is_err());
        Ok(())
    }
}
