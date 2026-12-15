use super::{RFE, RFECV, SelectFromModel, SequentialFeatureSelector};
use crate::{Axis, Matrix, Result, Vector, supervised};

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

fn eliminate<M>(
    x: &Matrix,
    y: &Vector,
    n: usize,
    step: usize,
    fit: &impl Fn(&Matrix, &Vector) -> Result<M>,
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

fn folds(n: usize, k: usize) -> Result<Vec<(Vec<usize>, Vec<usize>)>> {
    if k < 2 || k > n {
        return Err("invalid fold count");
    }
    let mut result = Vec::with_capacity(k);
    let mut start = 0;
    for f in 0..k {
        let end = start + n / k + usize::from(f < n % k);
        result.push(((0..start).chain(end..n).collect(), (start..end).collect()));
        start = end;
    }
    Ok(result)
}

fn cv_score<M>(
    x: &Matrix,
    y: &Vector,
    columns: &[usize],
    splits: &[(Vec<usize>, Vec<usize>)],
    fit: &impl Fn(&Matrix, &Vector) -> Result<M>,
    score: &impl Fn(&M, &Matrix, &Vector) -> Result<f64>,
) -> Result<f64> {
    let subset = x.select(Axis(1), columns);
    let mut sum = 0.;
    for (train, test) in splits {
        let model = fit(&subset.select(Axis(0), train), &y.select(Axis(0), train))?;
        let value = score(
            &model,
            &subset.select(Axis(0), test),
            &y.select(Axis(0), test),
        )?;
        if !value.is_finite() {
            return Err("validation score must be finite");
        }
        sum += value;
    }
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
    /// Fit separately within each training fold. Equal scores prefer fewer
    /// features. Callbacks must not capture or use held-out samples.
    pub fn fit<M>(
        &self,
        x: &Matrix,
        y: &Vector,
        fit: impl Fn(&Matrix, &Vector) -> Result<M>,
        importance: impl Fn(&M) -> Result<Vector>,
        score: impl Fn(&M, &Matrix, &Vector) -> Result<f64>,
    ) -> Result<FeatureSelection> {
        supervised(x, y)?;
        let min = target(Some(self.min_features), x.ncols())?;
        if self.step == 0 {
            return Err("step must be positive");
        }
        let splits = folds(x.nrows(), self.folds)?;
        let mut counts = vec![x.ncols()];
        while *counts.last().unwrap() > min {
            counts.push(counts.last().unwrap().saturating_sub(self.step).max(min));
        }
        counts.reverse();
        let mut scores = vec![0.; counts.len()];
        for (train, test) in &splits {
            let xt = x.select(Axis(0), train);
            let yt = y.select(Axis(0), train);
            let xv = x.select(Axis(0), test);
            let yv = y.select(Axis(0), test);
            let mut indices: Vec<_> = (0..x.ncols()).collect();
            let mut ranking = vec![1; x.ncols()];
            for i in (0..counts.len()).rev() {
                let model = fit(&xt.select(Axis(1), &indices), &yt)?;
                let value = score(&model, &xv.select(Axis(1), &indices), &yv)?;
                if !value.is_finite() {
                    return Err("validation score must be finite");
                }
                scores[i] += value / splits.len() as f64;
                if i > 0 {
                    let weights = importance(&model)?;
                    let remove = indices.len() - counts[i - 1];
                    prune(&mut indices, &mut ranking, &weights, remove)?;
                }
            }
        }
        let mut best = 0;
        for i in 1..scores.len() {
            if scores[i] > scores[best] {
                best = i;
            }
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
    /// Refit each candidate on training folds; equal scores choose the lowest
    /// original candidate index. Callbacks must not use held-out samples.
    pub fn fit<M>(
        &self,
        x: &Matrix,
        y: &Vector,
        fit: impl Fn(&Matrix, &Vector) -> Result<M>,
        score: impl Fn(&M, &Matrix, &Vector) -> Result<f64>,
    ) -> Result<FeatureSelection> {
        supervised(x, y)?;
        let p = x.ncols();
        let n = target(self.n_features, p)?;
        let splits = folds(x.nrows(), self.folds)?;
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
