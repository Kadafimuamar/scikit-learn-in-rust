//! Select L1 and L2 penalties using weighted K-fold or explicit validation.
use super::{CoordinateFit, ElasticNet, MultiTaskFit, Solver, design::weights};
use crate::{
    Axis, Matrix, Result, Vector,
    csr::Features,
    folds::{Partition, Plan},
    model_selection::Split,
    parallel::try_map_bounded,
};
use ndarray::ArrayView2;
use std::num::NonZeroUsize;
use std::ops::Deref;

/// Fixed candidates are evaluated largest first. Automatic grids run
/// from the zero-solution boundary to `eps` times that penalty.
#[derive(Clone, Debug)]
pub enum AlphaGrid {
    Fixed(Vec<f64>),
    Geometric { count: usize, eps: f64 },
}

#[derive(Clone, Debug)]
pub struct PathOptions {
    pub alphas: AlphaGrid,
    pub cv: usize,
    pub fit_intercept: bool,
    pub max_iter: usize,
    pub tol: f64,
    /// Limit simultaneous training workspaces independently of Rayon.
    pub parallel_folds: usize,
}

impl Default for PathOptions {
    fn default() -> Self {
        Self {
            alphas: AlphaGrid::Geometric {
                count: 100,
                eps: 1e-3,
            },
            cv: 5,
            fit_intercept: true,
            max_iter: 1000,
            tol: 1e-4,
            parallel_folds: 2,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct LassoCV {
    pub options: PathOptions,
    pub positive: bool,
}

#[derive(Clone, Debug)]
pub struct ElasticNetCV {
    pub options: PathOptions,
    pub l1_ratios: Vec<f64>,
    pub positive: bool,
}

impl Default for ElasticNetCV {
    fn default() -> Self {
        Self {
            options: PathOptions::default(),
            l1_ratios: vec![0.5],
            positive: false,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct MultiTaskLassoCV {
    pub options: PathOptions,
}

#[derive(Clone, Debug)]
pub struct MultiTaskElasticNetCV {
    pub options: PathOptions,
    pub l1_ratios: Vec<f64>,
}

impl Default for MultiTaskElasticNetCV {
    fn default() -> Self {
        Self {
            options: PathOptions::default(),
            l1_ratios: vec![0.5],
        }
    }
}

#[derive(Debug)]
pub struct PenaltyPath {
    pub l1_ratio: f64,
    pub alphas: Vector,
    /// Rows are descending alpha values, columns are validation folds.
    pub mse: Matrix,
}

#[derive(Debug)]
pub struct CoordinateSelection<F> {
    /// Refit on the entire sample with the selected parameters.
    pub fit: F,
    pub alpha: f64,
    pub l1_ratio: f64,
    pub paths: Vec<PenaltyPath>,
}

impl<F> Deref for CoordinateSelection<F> {
    type Target = F;
    fn deref(&self) -> &F {
        &self.fit
    }
}

impl AlphaGrid {
    fn candidates(&self, boundary: f64, ratio: f64) -> Result<Vector> {
        let values = match self {
            Self::Fixed(v) => {
                let mut v = v.clone();
                v.sort_by(|a, b| b.total_cmp(a));
                Vector::from_vec(v)
            }
            &Self::Geometric { count, eps } => {
                if count == 0 || !(0. < eps && eps <= 1.) || ratio == 0. {
                    return Err(
                        "automatic grids require positive count, l1_ratio and 0 < eps <= 1",
                    );
                }
                let top = boundary / ratio;
                if top <= 1e-15 {
                    Vector::from_elem(count, 1e-15)
                } else {
                    let step = eps.ln() / (count - 1).max(1) as f64;
                    Vector::from_shape_fn(count, |i| top * (i as f64 * step).exp())
                }
            }
        };
        if values.is_empty() || values.iter().any(|a| !a.is_finite() || *a <= 0.) {
            return Err("expected a nonempty grid of positive finite penalties");
        }
        Ok(values)
    }
}

struct Validation<'a> {
    x: Features<'a>,
    y: ArrayView2<'a, f64>,
    weight: Option<Vector>,
    options: &'a PathOptions,
    positive: bool,
}

impl Validation<'_> {
    fn config(&self, alpha: f64, l1_ratio: f64) -> ElasticNet {
        ElasticNet {
            alpha,
            l1_ratio,
            positive: self.positive,
            fit_intercept: self.options.fit_intercept,
            max_iter: self.options.max_iter,
            tol: self.options.tol,
        }
    }

    // Score directly against the held-out rows. Avoid copying the test
    // matrix or retaining one fitted coefficient matrix for every alpha.
    fn loss(&self, solver: &Solver, test: impl Iterator<Item = usize>) -> Result<f64> {
        let intercept = solver.intercept()?;
        let mut pred = Vector::zeros(intercept.len());
        let (mut loss, mut mass) = (0., 0.);
        for i in test {
            let w = self.weight.as_ref().map_or(1., |w| w[i]);
            if w == 0. {
                continue;
            }
            match self.x {
                Features::Dense(x) => {
                    for (t, value) in pred.iter_mut().enumerate() {
                        *value = intercept[t] + x.row(i).dot(&solver.coef.column(t));
                    }
                }
                Features::Sparse(x) => {
                    pred.assign(&intercept);
                    for (j, v) in x.row(i) {
                        pred.scaled_add(v, &solver.coef.row(j));
                    }
                }
            }
            loss += w * crate::distance2(pred.view(), self.y.row(i));
            mass += w;
        }
        if mass == 0. || !loss.is_finite() {
            return Err("validation requires positive mass and finite errors");
        }
        Ok(loss / mass / pred.len() as f64)
    }

    fn fold(
        &self,
        ids: &[usize],
        test: impl Iterator<Item = usize> + Clone,
        grids: &[(f64, Vector)],
    ) -> Result<Vec<f64>> {
        let mut solver = Solver::pack(
            self.x,
            self.y,
            self.weight.as_ref(),
            self.options.fit_intercept,
            Some(ids),
        )?;
        let initial = (grids.len() > 1).then(|| solver.residual.clone());
        let mut errors = Vec::new();
        for (r, (ratio, alphas)) in grids.iter().enumerate() {
            if r > 0 {
                solver.coef.fill(0.);
                solver.residual.assign(initial.as_ref().unwrap());
            }
            for &a in alphas {
                solver.solve(self.config(a, *ratio))?;
                errors.push(self.loss(&solver, test.clone())?);
            }
        }
        Ok(errors)
    }

    fn select(
        self,
        ratios: &[f64],
        splits: Option<&[Split]>,
    ) -> Result<CoordinateSelection<MultiTaskFit>> {
        let cfg = self.options;
        let n = self.y.nrows();
        let plan = Plan::new(n, cfg.cv, splits)?;
        let k = plan.count;
        let invalid = "require positive parallel_folds and l1_ratios in [0,1]";
        let width = NonZeroUsize::new(cfg.parallel_folds).ok_or(invalid)?;
        if ratios.is_empty() || ratios.iter().any(|v| !(0.0..=1.).contains(v)) {
            return Err(invalid);
        }
        // Explicit penalties need no full-data correlations. In that case
        // pack the refit only after the last fold workspace has been freed.
        Solver::check_data(self.x, self.y)?;
        let prepare = || {
            Solver::pack(
                self.x,
                self.y,
                self.weight.as_ref(),
                cfg.fit_intercept,
                None,
            )
        };
        let full = matches!(cfg.alphas, AlphaGrid::Geometric { .. })
            .then(prepare)
            .transpose()?;
        let boundary = full
            .as_ref()
            .map_or(Ok(0.), |s| s.max_penalty(self.positive))?;
        let mut grids = Vec::with_capacity(ratios.len());
        let mut losses = Vec::with_capacity(ratios.len());
        for &l1_ratio in ratios {
            let alphas = cfg.alphas.candidates(boundary, l1_ratio)?;
            losses.push(Matrix::zeros((alphas.len(), k)));
            grids.push((l1_ratio, alphas));
        }
        try_map_bounded(
            k,
            width,
            |f| match plan.partition(f) {
                Partition::Block(test) => {
                    let train: Vec<_> = (0..test.start).chain(test.end..n).collect();
                    self.fold(&train, test, &grids)
                }
                Partition::Indexed(s) => self.fold(&s.train, s.test.iter().copied(), &grids),
            },
            |f, scores| {
                let mut scores = scores.into_iter();
                for mse in &mut losses {
                    for v in mse.column_mut(f) {
                        *v = scores.next().unwrap();
                    }
                }
            },
        )?;
        let mut paths = Vec::with_capacity(ratios.len());
        let mut best = (f64::INFINITY, 0., 0.);
        for ((l1_ratio, alphas), mse) in grids.into_iter().zip(losses) {
            for (&alpha, errors) in alphas.iter().zip(mse.rows()) {
                let mean = errors.mean().unwrap();
                if mean < best.0 {
                    best = (mean, alpha, l1_ratio);
                }
            }
            paths.push(PenaltyPath {
                alphas,
                l1_ratio,
                mse,
            });
        }
        let (_, alpha, l1_ratio) = best;
        let fit = full
            .map_or_else(prepare, Ok)?
            .fit(self.config(alpha, l1_ratio))?;
        Ok(CoordinateSelection {
            fit,
            alpha,
            l1_ratio,
            paths,
        })
    }
}

impl PathOptions {
    fn select(
        &self,
        x: Features<'_>,
        y: ArrayView2<'_, f64>,
        w: Option<&Vector>,
        positive: bool,
        ratios: &[f64],
        splits: Option<&[Split]>,
    ) -> Result<CoordinateSelection<MultiTaskFit>> {
        Validation {
            x,
            y,
            weight: weights(w, y.nrows())?,
            options: self,
            positive,
        }
        .select(ratios, splits)
    }
}

macro_rules! methods {
    ($name:ident,$target:ty,$fit:ty) => {
        impl $name {
            pub fn new() -> Self {
                Self::default()
            }
            pub fn fit<'a>(
                &self,
                x: impl Into<Features<'a>>,
                y: &$target,
            ) -> Result<CoordinateSelection<$fit>> {
                self.train(x.into(), y, None, None)
            }
            pub fn fit_with_sample_weight<'a>(
                &self,
                x: impl Into<Features<'a>>,
                y: &$target,
                w: &Vector,
            ) -> Result<CoordinateSelection<$fit>> {
                self.train(x.into(), y, Some(w), None)
            }
            /// Use the supplied training and validation rows instead of `options.cv`.
            pub fn fit_with_splits<'a>(
                &self,
                x: impl Into<Features<'a>>,
                y: &$target,
                splits: &[Split],
                weights: Option<&Vector>,
            ) -> Result<CoordinateSelection<$fit>> {
                self.train(x.into(), y, weights, Some(splits))
            }
        }
    };
}

methods!(LassoCV, Vector, CoordinateFit);
methods!(ElasticNetCV, Vector, CoordinateFit);
methods!(MultiTaskLassoCV, Matrix, MultiTaskFit);
methods!(MultiTaskElasticNetCV, Matrix, MultiTaskFit);

impl ElasticNetCV {
    fn train(
        &self,
        x: Features<'_>,
        y: &Vector,
        w: Option<&Vector>,
        splits: Option<&[Split]>,
    ) -> Result<CoordinateSelection<CoordinateFit>> {
        let m = self.options.select(
            x,
            y.view().insert_axis(Axis(1)),
            w,
            self.positive,
            &self.l1_ratios,
            splits,
        )?;
        Ok(CoordinateSelection {
            fit: m.fit.single(),
            alpha: m.alpha,
            l1_ratio: m.l1_ratio,
            paths: m.paths,
        })
    }
}

impl LassoCV {
    fn train(
        &self,
        x: Features<'_>,
        y: &Vector,
        w: Option<&Vector>,
        splits: Option<&[Split]>,
    ) -> Result<CoordinateSelection<CoordinateFit>> {
        ElasticNetCV {
            options: self.options.clone(),
            positive: self.positive,
            l1_ratios: vec![1.],
        }
        .train(x, y, w, splits)
    }
}

impl MultiTaskElasticNetCV {
    fn train(
        &self,
        x: Features<'_>,
        y: &Matrix,
        w: Option<&Vector>,
        splits: Option<&[Split]>,
    ) -> Result<CoordinateSelection<MultiTaskFit>> {
        self.options
            .select(x, y.view(), w, false, &self.l1_ratios, splits)
    }
}

impl MultiTaskLassoCV {
    fn train(
        &self,
        x: Features<'_>,
        y: &Matrix,
        w: Option<&Vector>,
        splits: Option<&[Split]>,
    ) -> Result<CoordinateSelection<MultiTaskFit>> {
        self.options.select(x, y.view(), w, false, &[1.], splits)
    }
}
