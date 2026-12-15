//! Reproducible cross-validation and sequential parameter search.
//!
//! Search fits a fresh estimator on each training partition and refits the
//! winner on all rows. See `docs/model_selection.md` for usage and limitations.

use std::collections::BTreeMap;

use crate::{
    Array1, Array2, Axis, Labels, Result, compose::MixedData, mt19937::Mt19937, reduction::roundoff,
};

mod classification;
mod randomized;
#[path = "model_selection/threshold.rs"]
mod thresholds;
pub(crate) use classification::cross_fit;
pub use randomized::{RandomizedSearchCV, RandomizedSearchResult, sample_parameter_indices};
pub use thresholds::{
    FittedThresholdClassifier, FixedThresholdClassifier, TunedThresholdClassifierCV,
    TunedThresholdResult,
};

// Keep the optional splitters available without importing other estimator
// families (dummy, calibration, multiclass, multioutput and composition).
#[cfg(feature = "full")]
pub use ferrolearn_model_sel::{
    self as backend, CrossValidator, GroupKFold, GroupShuffleSplit, KFold, LeaveOneGroupOut,
    LeaveOneOut, LeavePGroupsOut, LeavePOut, PredefinedSplit, RepeatedKFold,
    RepeatedStratifiedKFold, ShuffleSplit, StratifiedGroupKFold, StratifiedKFold,
    StratifiedShuffleSplit, TimeSeriesSplit, train_test_split,
};

/// Training and validation row indices, in the order supplied by the splitter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Split {
    pub train: Vec<usize>,
    pub test: Vec<usize>,
}

fn from_test_folds(n: usize, folds: Vec<Vec<usize>>) -> Vec<Split> {
    folds
        .into_iter()
        .map(|test| {
            let mut held_out = vec![false; n];
            for &i in &test {
                held_out[i] = true;
            }
            Split {
                train: (0..n).filter(|&i| !held_out[i]).collect(),
                test,
            }
        })
        .collect()
}

/// Seeded stratification, distributing each class across folds.
pub fn stratified_k_fold(y: &Labels, count: usize, seed: u32) -> Result<Vec<Split>> {
    let mut rng = Mt19937::new(seed);
    let ids = crate::stratified_ids(y, count, Some(&mut rng), true)?;
    let mut folds = vec![Vec::new(); count];
    for (i, &fold) in ids.iter().enumerate() {
        folds[fold].push(i);
    }
    Ok(from_test_folds(y.len(), folds))
}

/// Seeded group folds. Whole groups are greedily assigned to the smallest fold;
/// equal-sized groups are shuffled before assignment.
pub fn group_k_fold(groups: &[usize], count: usize, seed: u32) -> Result<Vec<Split>> {
    let mut by_group: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, &group) in groups.iter().enumerate() {
        by_group.entry(group).or_default().push(i);
    }
    if count < 2 || count > by_group.len() {
        return Err("require 2 <= folds <= number of groups");
    }
    let mut grouped: Vec<_> = by_group.into_values().collect();
    Mt19937::new(seed).shuffle(&mut grouped);
    grouped.sort_by_key(|g| std::cmp::Reverse(g.len()));
    let mut folds = vec![Vec::new(); count];
    for group in grouped {
        let fold = (0..count).min_by_key(|&i| (folds[i].len(), i)).unwrap();
        folds[fold].extend(group);
    }
    for fold in &mut folds {
        fold.sort_unstable();
    }
    Ok(from_test_folds(groups.len(), folds))
}

/// Expanding-window time splits with equally sized test windows.
///
/// Timestamps must be finite and strictly increasing, so even equal-time rows
/// cannot straddle a boundary. `gap` rows immediately before each test are
/// excluded from training. The first training window receives the remainder.
pub fn time_series_split(times: &[f64], count: usize, gap: usize) -> Result<Vec<Split>> {
    if count < 2
        || count >= times.len()
        || times.iter().any(|t| !t.is_finite())
        || times.windows(2).any(|w| w[0] >= w[1])
    {
        return Err("require strictly increasing finite times and 2 <= folds < samples");
    }
    let size = times.len() / (count + 1);
    let first = times.len() - count * size;
    if gap >= first {
        return Err("gap leaves an empty training window");
    }
    Ok((0..count)
        .map(|fold| {
            let start = first + fold * size;
            Split {
                train: (0..start - gap).collect(),
                test: (start..start + size).collect(),
            }
        })
        .collect())
}

/// Types with row-wise selection for search. Implementations must preserve order.
pub trait SelectRows: Sized {
    fn nrows(&self) -> usize;
    fn select_rows(&self, indices: &[usize]) -> Result<Self>;
}

impl<T: Clone> SelectRows for Array1<T> {
    fn nrows(&self) -> usize {
        self.len()
    }
    fn select_rows(&self, indices: &[usize]) -> Result<Self> {
        if indices.iter().any(|&i| i >= self.len()) {
            return Err("row index out of range");
        }
        Ok(self.select(Axis(0), indices))
    }
}

impl<T: Clone> SelectRows for Array2<T> {
    fn nrows(&self) -> usize {
        self.nrows()
    }
    fn select_rows(&self, indices: &[usize]) -> Result<Self> {
        if indices.iter().any(|&i| i >= self.nrows()) {
            return Err("row index out of range");
        }
        Ok(self.select(Axis(0), indices))
    }
}

impl<T: Clone> SelectRows for MixedData<T> {
    fn nrows(&self) -> usize {
        self.numerical.nrows()
    }
    fn select_rows(&self, indices: &[usize]) -> Result<Self> {
        if self.numerical.nrows() != self.categorical.nrows() {
            return Err("expected aligned rows");
        }
        if indices.iter().any(|&i| i >= self.numerical.nrows()) {
            return Err("row index out of range");
        }
        Ok(Self {
            numerical: self.numerical.select(Axis(0), indices),
            categorical: self.categorical.select(Axis(0), indices),
        })
    }
}

/// Score optimization direction; scores are never silently negated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    Minimize,
    Maximize,
}

/// Fold scores and their unweighted arithmetic mean, in candidate order.
#[derive(Debug)]
pub struct CandidateResult {
    pub fold_scores: Vec<f64>,
    pub mean_score: f64,
}

impl CandidateResult {
    fn new(folds: usize) -> Self {
        Self {
            fold_scores: Vec::with_capacity(folds),
            mean_score: 0.,
        }
    }

    fn record(&mut self, value: f64) -> Result<()> {
        if !value.is_finite() {
            return Err("scorer must return a finite value");
        }
        self.fold_scores.push(value);
        Ok(())
    }
}

// Dividing each score first can lose a small fold twice: once to rounding
// the division, then to cancellation. Keep low parts through the final divide.
fn fold_mean(scores: &[f64]) -> f64 {
    let n = scores.len() as f64;
    let reduce = |scale: f64| {
        let (mut sum, mut tail) = (0., 0.);
        for &score in scores {
            let term = score * scale;
            let next = sum + term;
            tail += roundoff(sum, term, next);
            sum = next;
        }
        let total = sum + tail;
        let low = roundoff(sum, tail, total);
        let mean = total / n;
        (mean + ((-mean).mul_add(n, total) + low) / n) / scale
    };
    let mean = reduce(1.);
    if mean.is_finite() {
        return mean;
    }
    // A finite mean need not have a representable sum. Only on overflow,
    // retry in power-of-two units with enough headroom for every partial sum.
    reduce(0.5 / scores.len().next_power_of_two() as f64)
}

fn best_candidate(candidates: &mut [CandidateResult], direction: Direction) -> Result<usize> {
    let mut best = 0;
    for i in 0..candidates.len() {
        let mean = fold_mean(&candidates[i].fold_scores);
        if !mean.is_finite() {
            return Err("mean score must be finite");
        }
        candidates[i].mean_score = mean;
        if match direction {
            Direction::Minimize => mean < candidates[best].mean_score,
            Direction::Maximize => mean > candidates[best].mean_score,
        } {
            best = i;
        }
    }
    Ok(best)
}

/// The first candidate wins exact ties. `best_estimator` is refitted on all rows.
pub struct GridSearchResult<F> {
    pub candidates: Vec<CandidateResult>,
    pub best_index: usize,
    pub best_estimator: F,
}

fn validate_splits(n: usize, splits: &[Split]) -> Result<()> {
    if splits.len() < 2 {
        return Err("require at least two splits");
    }
    validate_partitions(n, splits)
}

// A single explicit holdout is also useful to the estimator-specific paths.
// Rows may be omitted (a time gap) or appear in multiple different folds.
pub(crate) fn validate_partitions(n: usize, splits: &[Split]) -> Result<()> {
    if splits.is_empty() {
        return Err("expected at least one validation split");
    }
    let mut seen = vec![false; n];
    for split in splits {
        if split.train.is_empty() || split.test.is_empty() {
            return Err("training and test sets must be nonempty");
        }
        for &i in split.train.iter().chain(&split.test) {
            if i >= n || std::mem::replace(&mut seen[i], true) {
                return Err("split indices must be in range and unique");
            }
        }
        for &i in split.train.iter().chain(&split.test) {
            seen[i] = false;
        }
    }
    Ok(())
}

/// Ordered configurations and cross-validation splits for a grid search.
pub struct GridSearchCV<P> {
    pub candidates: Vec<P>,
    pub direction: Direction,
    pub splits: Vec<Split>,
}

impl<P> GridSearchCV<P> {
    pub fn new(candidates: Vec<P>, direction: Direction, splits: Vec<Split>) -> Self {
        Self {
            candidates,
            direction,
            splits,
        }
    }

    /// Evaluate configurations in order, then refit the best on all rows.
    /// Errors propagate immediately. `fit` must create a fresh model each time.
    pub fn fit<X, Y, F, O>(
        &self,
        x: &X,
        y: &Y,
        fit: impl Fn(&P, &X, &Y) -> Result<F>,
        predict: impl Fn(&F, &X) -> Result<O>,
        score: impl Fn(&Y, &O) -> Result<f64>,
    ) -> Result<GridSearchResult<F>>
    where
        X: SelectRows,
        Y: SelectRows,
    {
        if x.nrows() != y.nrows() || self.candidates.is_empty() {
            return Err("expected aligned rows and nonempty candidates");
        }
        validate_splits(x.nrows(), &self.splits)?;
        let mut results = Vec::with_capacity(self.candidates.len());
        for candidate in &self.candidates {
            let mut result = CandidateResult::new(self.splits.len());
            for split in &self.splits {
                let train_x = x.select_rows(&split.train)?;
                let train_y = y.select_rows(&split.train)?;
                let model = fit(candidate, &train_x, &train_y)?;
                let test_x = x.select_rows(&split.test)?;
                let test_y = y.select_rows(&split.test)?;
                let prediction = predict(&model, &test_x)?;
                result.record(score(&test_y, &prediction)?)?;
            }
            results.push(result);
        }
        let best_index = best_candidate(&mut results, self.direction)?;
        let best_estimator = fit(&self.candidates[best_index], x, y)?;
        Ok(GridSearchResult {
            candidates: results,
            best_index,
            best_estimator,
        })
    }
}
