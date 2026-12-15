use super::{RFE, RFECV, SelectFromModel, SequentialFeatureSelector};
use crate::{
    Array1, Axis, Labels, Matrix, Result, Vector, check, folds::Folds, kfold, stratified_kfold,
    supervised,
};

/// A fitted selection. Indices are in original column order; rank 1 is selected.
pub struct FeatureSelection {
    pub indices: Vec<usize>,
    pub ranking: Vec<usize>,
    /// RFECV mean scores in ascending feature-count order; sequential
    /// selection stores the chosen candidate's mean score at each step.
    pub cv_scores: Vec<f64>,
}

impl FeatureSelection {
    /// Select columns from a finite dense matrix with the training width.
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        super::projection::project(x, self.ranking.len(), &self.indices)
    }
}

impl Default for RFE {
    fn default() -> Self {
        Self {
            n_features: None,
            step: 1,
        }
    }
}

fn target(n: Option<usize>, p: usize) -> Result<usize> {
    let n = n.unwrap_or((p / 2).max(1));
    if n == 0 || n > p {
        Err("invalid feature count")
    } else {
        Ok(n)
    }
}

fn eliminate<T, M>(
    x: &Matrix,
    y: &Array1<T>,
    n: usize,
    step: usize,
    fit: &impl Fn(&Matrix, &Array1<T>) -> Result<M>,
    importance: &impl Fn(&M) -> Result<Vector>,
) -> Result<FeatureSelection> {
    if step == 0 {
        return Err("step must be positive");
    }
    let p = x.ncols();
    let mut indices: Vec<_> = (0..p).collect();
    let mut ranking = vec![1; p];
    while indices.len() > n {
        let model = fit(&x.select(Axis(1), &indices), y)?;
        let weights = importance(&model)?;
        let remove = step.min(indices.len() - n);
        prune(&mut indices, &mut ranking, &weights, remove)?;
    }
    Ok(FeatureSelection {
        indices,
        ranking,
        cv_scores: vec![],
    })
}

fn prune(
    indices: &mut Vec<usize>,
    ranking: &mut [usize],
    weights: &Vector,
    remove: usize,
) -> Result<()> {
    if weights.len() != indices.len() || weights.iter().any(|v| !v.is_finite()) {
        return Err("expected one finite importance per feature");
    }
    let mut order: Vec<_> = (0..indices.len()).collect();
    order.sort_by(|&a, &b| {
        weights[a]
            .abs()
            .total_cmp(&weights[b].abs())
            .then(indices[a].cmp(&indices[b]))
    });
    let mut discarded = vec![false; ranking.len()];
    for &i in &order[..remove] {
        discarded[indices[i]] = true;
    }
    for j in 0..ranking.len() {
        if ranking[j] > 1 || discarded[j] {
            ranking[j] += 1;
        }
    }
    indices.retain(|&j| !discarded[j]);
    Ok(())
}

impl RFE {
    /// Fit a fresh model on each dense subset. The importance callback returns
    /// one finite coefficient per current column; only magnitudes are used.
    pub fn fit<M>(
        &self,
        x: &Matrix,
        y: &Vector,
        fit: impl Fn(&Matrix, &Vector) -> Result<M>,
        importance: impl Fn(&M) -> Result<Vector>,
    ) -> Result<FeatureSelection> {
        supervised(x, y)?;
        eliminate(
            x,
            y,
            target(self.n_features, x.ncols())?,
            self.step,
            &fit,
            &importance,
        )
    }
}

impl SelectFromModel {
    /// Fit once and retain columns whose finite absolute importance meets the threshold.
    pub fn fit<M>(
        &self,
        x: &Matrix,
        y: &Vector,
        fit: impl Fn(&Matrix, &Vector) -> Result<M>,
        importance: impl Fn(&M) -> Result<Vector>,
    ) -> Result<FeatureSelection> {
        supervised(x, y)?;
        if !self.threshold.is_finite() || self.threshold < 0. {
            return Err("invalid threshold");
        }
        let weights = importance(&fit(x, y)?)?;
        if weights.len() != x.ncols() || weights.iter().any(|v| !v.is_finite()) {
            return Err("expected one finite importance per feature");
        }
        let indices = (0..x.ncols())
            .filter(|&j| weights[j].abs() >= self.threshold)
            .collect();
        let ranking = weights
            .iter()
            .map(|v| if v.abs() >= self.threshold { 1 } else { 2 })
            .collect();
        Ok(FeatureSelection {
            indices,
            ranking,
            cv_scores: vec![],
        })
    }
}

fn classification_folds(x: &Matrix, y: &Labels, folds: usize) -> Result<Folds> {
    check(x, x.ncols())?;
    if y.len() != x.nrows() {
        return Err("expected one label per sample");
    }
    stratified_kfold(y, folds)
}

fn cv_score<T: Clone, M>(
    x: &Matrix,
    y: &Array1<T>,
    columns: &[usize],
    splits: &Folds,
    fit: &impl Fn(&Matrix, &Array1<T>) -> Result<M>,
    score: &impl Fn(&M, &Matrix, &Array1<T>) -> Result<f64>,
) -> Result<f64> {
    let subset = x.select(Axis(1), columns);
    let mut sum = 0.;
    splits.visit(&subset, y, |fold| {
        let model = fit(&fold.train, &fold.targets)?;
        let value = score(&model, &fold.test, &y.select(Axis(0), &fold.indices))?;
        sum += value;
        if !sum.is_finite() {
            return Err("validation score must be finite");
        }
        Ok(())
    })?;
    Ok(sum / splits.len() as f64)
}

impl Default for RFECV {
    fn default() -> Self {
        Self {
            min_features: 1,
            step: 1,
            folds: 5,
        }
    }
}

impl RFECV {
    /// Fit separately within each contiguous training split. Equal scores
    /// prefer fewer features. Fitting must not use held-out samples.
    pub fn fit<M>(
        &self,
        x: &Matrix,
        y: &Vector,
        fit: impl Fn(&Matrix, &Vector) -> Result<M>,
        importance: impl Fn(&M) -> Result<Vector>,
        score: impl Fn(&M, &Matrix, &Vector) -> Result<f64>,
    ) -> Result<FeatureSelection> {
        supervised(x, y)?;
        self.fit_folds(x, y, kfold(x.nrows(), self.folds)?, fit, importance, score)
    }

    /// Eliminate features independently inside each unshuffled stratified
    /// split. Labels keep their original values. At least one class must have
    /// `folds` samples; a rarer class can be missing from a split.
    pub fn fit_classification<M>(
        &self,
        x: &Matrix,
        y: &Labels,
        fit: impl Fn(&Matrix, &Labels) -> Result<M>,
        importance: impl Fn(&M) -> Result<Vector>,
        score: impl Fn(&M, &Matrix, &Labels) -> Result<f64>,
    ) -> Result<FeatureSelection> {
        let splits = classification_folds(x, y, self.folds)?;
        self.fit_folds(x, y, splits, fit, importance, score)
    }

    fn fit_folds<T: Clone, M>(
        &self,
        x: &Matrix,
        y: &Array1<T>,
        splits: Folds,
        fit: impl Fn(&Matrix, &Array1<T>) -> Result<M>,
        importance: impl Fn(&M) -> Result<Vector>,
        score: impl Fn(&M, &Matrix, &Array1<T>) -> Result<f64>,
    ) -> Result<FeatureSelection> {
        let min = target(Some(self.min_features), x.ncols())?;
        if self.step == 0 {
            return Err("step must be positive");
        }
        let mut counts = vec![x.ncols()];
        while *counts.last().unwrap() > min {
            counts.push(counts.last().unwrap().saturating_sub(self.step).max(min));
        }
        counts.reverse();
        let mut scores = vec![0.; counts.len()];
        splits.visit(x, y, |fold| {
            let yv = y.select(Axis(0), &fold.indices);
            let mut indices: Vec<_> = (0..x.ncols()).collect();
            let mut ranking = vec![1; x.ncols()];
            for i in (0..counts.len()).rev() {
                let model = fit(&fold.train.select(Axis(1), &indices), &fold.targets)?;
                let value = score(&model, &fold.test.select(Axis(1), &indices), &yv)?;
                scores[i] += value;
                if !scores[i].is_finite() {
                    return Err("validation score must be finite");
                }
                if i > 0 {
                    let weights = importance(&model)?;
                    let remove = indices.len() - counts[i - 1];
                    prune(&mut indices, &mut ranking, &weights, remove)?;
                }
            }
            Ok(())
        })?;
        // Compare totals before division, as in RFECV. Rounding each
        // fold's contribution separately can break an exact accuracy tie.
        let mut best = 0;
        for i in 1..scores.len() {
            if scores[i] > scores[best] {
                best = i;
            }
        }
        for value in &mut scores {
            *value /= splits.len() as f64;
        }
        let mut result = eliminate(x, y, counts[best], self.step, &fit, &importance)?;
        result.cv_scores = scores;
        Ok(result)
    }
}

impl Default for SequentialFeatureSelector {
    fn default() -> Self {
        Self {
            n_features: None,
            backward: false,
            folds: 5,
        }
    }
}

impl SequentialFeatureSelector {
    /// Refit each candidate on contiguous splits; equal scores choose the
    /// lowest original candidate index. Fitting must not use held-out samples.
    pub fn fit<M>(
        &self,
        x: &Matrix,
        y: &Vector,
        fit: impl Fn(&Matrix, &Vector) -> Result<M>,
        score: impl Fn(&M, &Matrix, &Vector) -> Result<f64>,
    ) -> Result<FeatureSelection> {
        supervised(x, y)?;
        self.fit_folds(x, y, kfold(x.nrows(), self.folds)?, fit, score)
    }

    /// Reuse the same unshuffled stratified splits for every candidate in
    /// both directions. Labels are passed through unchanged. At least one
    /// class must have `folds` samples.
    pub fn fit_classification<M>(
        &self,
        x: &Matrix,
        y: &Labels,
        fit: impl Fn(&Matrix, &Labels) -> Result<M>,
        score: impl Fn(&M, &Matrix, &Labels) -> Result<f64>,
    ) -> Result<FeatureSelection> {
        let splits = classification_folds(x, y, self.folds)?;
        self.fit_folds(x, y, splits, fit, score)
    }

    fn fit_folds<T: Clone, M>(
        &self,
        x: &Matrix,
        y: &Array1<T>,
        splits: Folds,
        fit: impl Fn(&Matrix, &Array1<T>) -> Result<M>,
        score: impl Fn(&M, &Matrix, &Array1<T>) -> Result<f64>,
    ) -> Result<FeatureSelection> {
        let p = x.ncols();
        let n = target(self.n_features, p)?;
        let mut mask = vec![self.backward; p];
        let mut count = if self.backward { p } else { 0 };
        let mut cv_scores = Vec::new();
        while count != n {
            let mut best = None;
            for candidate in 0..p {
                if mask[candidate] != self.backward {
                    continue;
                }
                mask[candidate] = !self.backward;
                let columns: Vec<_> = (0..p).filter(|&j| mask[j]).collect();
                let value = cv_score(x, y, &columns, &splits, &fit, &score)?;
                mask[candidate] = self.backward;
                if best.is_none_or(|(_, old)| value > old) {
                    best = Some((candidate, value));
                }
            }
            let (chosen, value) = best.ok_or("no candidate features")?;
            mask[chosen] = !self.backward;
            if self.backward {
                count -= 1;
            } else {
                count += 1;
            }
            cv_scores.push(value);
        }
        let indices = (0..p).filter(|&j| mask[j]).collect();
        let ranking = mask.iter().map(|&v| if v { 1 } else { 2 }).collect();
        Ok(FeatureSelection {
            indices,
            ranking,
            cv_scores,
        })
    }
}
