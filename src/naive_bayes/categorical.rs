use crate::{Axis, Labels, Matrix, Result, Vector, argmax, check, classes};
use rayon::prelude::*;
use std::collections::BTreeMap;

/// One nonnegative integer category code per feature. Smoothing counts
/// unobserved codes below the largest code but only observed codes use storage.
#[derive(Clone)]
pub struct CategoricalNB {
    pub alpha: f64,
    pub fit_prior: bool,
    /// Empty for inference from training data, one value for a common minimum,
    /// or one category count per feature.
    pub min_categories: Vec<usize>,
}
impl Default for CategoricalNB {
    fn default() -> Self {
        Self {
            alpha: 1.,
            fit_prior: true,
            min_categories: Vec::new(),
        }
    }
}

pub struct CategoricalModel {
    alpha: f64,
    fit_prior: bool,
    labels: Vec<usize>,
    class_count: Vector,
    n_categories: Vec<usize>,
    counts: Vec<BTreeMap<usize, Vector>>,
}

impl CategoricalNB {
    pub fn new(alpha: f64) -> Self {
        Self {
            alpha,
            ..Self::default()
        }
    }

    pub fn fit(&self, x: &Matrix, y: &Labels) -> Result<CategoricalModel> {
        self.fit_with_classes(x, y, &classes(x, y)?)
    }

    /// Declare distinct class IDs in any order. Counts and probability
    /// columns follow sorted order, even for classes absent from this batch.
    pub fn fit_with_classes(
        &self,
        x: &Matrix,
        y: &Labels,
        labels: &[usize],
    ) -> Result<CategoricalModel> {
        let labels = super::declared_classes(labels)?;
        if self.alpha <= 0. || !self.alpha.is_finite() {
            return Err("alpha must be finite and positive");
        }
        let n_categories = match self.min_categories.as_slice() {
            [] => vec![0; x.ncols()],
            &[n] => vec![n; x.ncols()],
            ns if ns.len() == x.ncols() => ns.to_vec(),
            _ => return Err("min_categories must be scalar or match the feature count"),
        };
        let mut model = CategoricalModel {
            alpha: self.alpha,
            fit_prior: self.fit_prior,
            class_count: Vector::zeros(labels.len()),
            labels,
            n_categories,
            counts: vec![BTreeMap::new(); x.ncols()],
        };
        model.partial_fit(x, y)?;
        Ok(model)
    }
}

impl CategoricalModel {
    pub fn classes(&self) -> &[usize] {
        &self.labels
    }
    pub fn class_count(&self) -> &Vector {
        &self.class_count
    }
    pub fn n_categories(&self) -> &[usize] {
        &self.n_categories
    }
    pub fn class_log_prior(&self) -> Vector {
        if self.fit_prior {
            let n = self.class_count.sum();
            self.class_count.mapv(|v| (v / n).ln())
        } else {
            Vector::from_elem(self.labels.len(), -(self.labels.len() as f64).ln())
        }
    }

    // `usize` must hold the largest code plus one. Keep integer codes exact in f64.
    fn validate(&self, x: &Matrix) -> Result<()> {
        check(x, self.counts.len())?;
        if x.iter()
            .any(|&v| v < 0. || v.fract() != 0. || v >= 2_f64.powi(53) || v >= usize::MAX as f64)
        {
            return Err("expected nonnegative, exactly representable integer categories");
        }
        Ok(())
    }

    pub fn partial_fit(&mut self, x: &Matrix, y: &Labels) -> Result<()> {
        self.validate(x)?;
        if x.nrows() != y.len() {
            return Err("expected one label per row");
        }
        let encoded: Vec<_> = y
            .iter()
            .map(|label| {
                self.labels
                    .binary_search(label)
                    .map_err(|_| "unknown label")
            })
            .collect::<Result<_>>()?;
        let mut sizes = self.n_categories.clone();
        for (j, col) in x.columns().into_iter().enumerate() {
            sizes[j] = sizes[j].max(col.iter().copied().fold(0., f64::max) as usize + 1);
            if !(self.alpha * sizes[j] as f64).is_finite() {
                return Err("smoothing overflow");
            }
        }
        for (row, k) in x.rows().into_iter().zip(encoded) {
            self.class_count[k] += 1.;
            for (counts, &code) in self.counts.iter_mut().zip(row) {
                counts
                    .entry(code as usize)
                    .or_insert_with(|| Vector::zeros(self.labels.len()))[k] += 1.;
            }
        }
        self.n_categories = sizes;
        Ok(())
    }

    pub fn predict_log_proba(&self, x: &Matrix) -> Result<Matrix> {
        self.validate(x)?;
        let mut bias = self.class_log_prior();
        for &size in &self.n_categories {
            for (b, &n) in bias.iter_mut().zip(&self.class_count) {
                *b -= (n + self.alpha * size as f64).ln();
            }
        }
        let mut out = Matrix::zeros((x.nrows(), self.labels.len()));
        out.axis_iter_mut(Axis(0))
            .into_par_iter()
            .with_min_len(128)
            .enumerate()
            .try_for_each(|(i, mut scores)| {
                scores.assign(&bias);
                for (j, &v) in x.row(i).iter().enumerate() {
                    let code = v as usize;
                    if code >= self.n_categories[j] {
                        return Err("category out of range; reserve codes with min_categories");
                    }
                    if let Some(counts) = self.counts[j].get(&code) {
                        for (s, &c) in scores.iter_mut().zip(counts) {
                            *s += (c + self.alpha).ln();
                        }
                    } else {
                        scores += self.alpha.ln();
                    }
                }
                super::normalize_log(scores)
            })?;
        Ok(out)
    }
    pub fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        Ok(self.predict_log_proba(x)?.mapv_into(f64::exp))
    }
    pub fn predict(&self, x: &Matrix) -> Result<Labels> {
        Ok(self
            .predict_log_proba(x)?
            .map_axis(Axis(1), |row| self.labels[argmax(row)]))
    }
}
