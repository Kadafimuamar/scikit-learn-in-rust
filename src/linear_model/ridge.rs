//! Penalized least squares and signed one-vs-rest targets.
use super::{
    LinearModel, LsqrDiagnostics, MultiLinearModel, Ridge, RidgeStats,
    least_squares::{RegressionData, tolerance},
};
use crate::{
    Axis, Labels, Matrix, Result, Vector, argmax,
    csr::{CsrMatrix, Features},
    sample_weight::{self, Rules},
};
use ndarray::ArrayView2;

mod cv;
pub use cv::{RidgeCV, RidgeClassifierCV, RidgeSelection};
mod press;

impl Ridge {
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Vector) -> Result<LinearModel> {
        let x = x.into();
        if let Features::Dense(a) = x
            && a.ncols() <= a.nrows()
            && self.alpha > 0.
        {
            return RidgeStats::from_batch(a, y)?.solve(self.alpha);
        }
        self.solve(x, y.view().insert_axis(Axis(1)), None, true)
            .map(MultiLinearModel::single)
    }

    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Vector,
        w: &Vector,
    ) -> Result<LinearModel> {
        self.solve(x, y.view().insert_axis(Axis(1)), Some(w), true)
            .map(MultiLinearModel::single)
    }

    pub fn fit_multiple<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Matrix,
    ) -> Result<MultiLinearModel> {
        self.solve(x, y.view(), None, true)
    }

    /// Minimize the weighted sum of squared errors plus `alpha * ||coef||²`.
    /// The optional intercept is not penalized. One SVD serves all dense
    /// responses; sparse fits use an implicitly augmented LSQR operator.
    pub fn solve<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: ArrayView2<'_, f64>,
        weights: Option<&Vector>,
        fit_intercept: bool,
    ) -> Result<MultiLinearModel> {
        let data = RegressionData::new(x.into(), y, weights)?;
        let rows: Vec<_> = (0..y.nrows()).collect();
        data.ridge(&rows, fit_intercept, tolerance(data.x), self.alpha)
    }

    /// Sparse Ridge with an explicit relative tolerance and step budget per
    /// target. Returns the last iterate and one report per column of `y`.
    pub fn solve_lsqr(
        &self,
        x: &CsrMatrix,
        y: ArrayView2<'_, f64>,
        weights: Option<&Vector>,
        fit_intercept: bool,
        tol: f64,
        max_iter: usize,
    ) -> Result<(MultiLinearModel, Vec<LsqrDiagnostics>)> {
        if max_iter == 0 {
            return Err("expected a positive LSQR iteration limit");
        }
        let data = RegressionData::new(x.into(), y, weights)?;
        let rows: Vec<_> = (0..y.nrows()).collect();
        data.ridge_with_reports(&rows, fit_intercept, tol, self.alpha, Some(max_iter))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RidgeClassifier {
    pub alpha: f64,
    pub fit_intercept: bool,
    /// Multiply sample weights by inverse class frequencies.
    pub balanced: bool,
}

impl Default for RidgeClassifier {
    fn default() -> Self {
        Self {
            alpha: 1.,
            fit_intercept: true,
            balanced: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct RidgeDecision {
    pub model: MultiLinearModel,
    pub classes: Vec<usize>,
}

fn winner(scores: ndarray::ArrayView1<'_, f64>) -> usize {
    if scores.len() == 1 {
        usize::from(scores[0] > 0.)
    } else {
        argmax(scores)
    }
}

impl RidgeDecision {
    /// One signed margin for two classes; one score per class otherwise.
    pub fn decision_function<'a>(&self, x: impl Into<Features<'a>>) -> Result<Matrix> {
        self.model.predict(x)
    }

    pub fn predict<'a>(&self, x: impl Into<Features<'a>>) -> Result<Labels> {
        Ok(self
            .decision_function(x)?
            .map_axis(Axis(1), |row| self.classes[winner(row)]))
    }
}

struct Signed {
    classes: Vec<usize>,
    targets: Matrix,
    weights: Vector,
}

impl Signed {
    fn new(n: usize, y: &Labels, weights: Option<&Vector>, balanced: bool) -> Result<Self> {
        if y.len() != n {
            return Err("expected one label per row");
        }
        sample_weight::check(weights, n, Rules::POSITIVE)?;
        let mut classes = y.to_vec();
        classes.sort_unstable();
        classes.dedup();
        let k = classes.len();
        if k < 2 {
            return Err("ridge classification requires at least two classes");
        }
        let mut targets = Matrix::from_elem((n, if k == 2 { 1 } else { k }), -1.);
        let mut weights = weights.cloned().unwrap_or_else(|| Vector::ones(n));
        let mut counts = vec![0_usize; k];
        for (i, c) in y.iter().enumerate() {
            let j = classes.binary_search(c).unwrap();
            counts[j] += 1;
            if k > 2 {
                targets[[i, j]] = 1.;
            } else if j == 1 {
                targets[[i, 0]] = 1.;
            }
        }
        if balanced {
            for (w, c) in weights.iter_mut().zip(y) {
                let count = counts[classes.binary_search(c).unwrap()];
                *w *= n as f64 / k as f64 / count as f64;
            }
        }
        Ok(Self {
            classes,
            targets,
            weights,
        })
    }
}

impl RidgeClassifier {
    pub fn new(alpha: f64) -> Self {
        Self {
            alpha,
            ..Self::default()
        }
    }
    pub fn fit<'a>(&self, x: impl Into<Features<'a>>, y: &Labels) -> Result<RidgeDecision> {
        self.train(x.into(), y, None)
    }
    pub fn fit_with_sample_weight<'a>(
        &self,
        x: impl Into<Features<'a>>,
        y: &Labels,
        w: &Vector,
    ) -> Result<RidgeDecision> {
        self.train(x.into(), y, Some(w))
    }
    fn train(&self, x: Features<'_>, y: &Labels, w: Option<&Vector>) -> Result<RidgeDecision> {
        let Signed {
            classes,
            targets,
            weights,
        } = Signed::new(x.shape().0, y, w, self.balanced)?;
        let model =
            Ridge::new(self.alpha).solve(x, targets.view(), Some(&weights), self.fit_intercept)?;
        Ok(RidgeDecision { model, classes })
    }
}
