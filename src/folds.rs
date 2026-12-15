//! Explicit, unshuffled K-fold and stratified K-fold plans shared by estimators.
//!
//! Integer plans follow scikit-learn's `KFold(shuffle=False)` and
//! `StratifiedKFold(shuffle=False)`. Training and validation rows are in
//! input order.
use crate::{
    Labels, Result,
    model_selection::{Split, validate_partitions},
};

mod rows;
pub(crate) use rows::Fold;

/// Borrow an explicit index plan, or generate each ordinary K-fold block
/// on demand. A supplied training set need not be the complement of the test.
#[derive(Clone, Copy)]
pub(crate) struct Plan<'a> {
    rows: usize,
    pub count: usize,
    splits: Option<&'a [Split]>,
}

pub(crate) enum Partition<'a> {
    Block(std::ops::Range<usize>),
    Indexed(&'a Split),
}

impl<'a> Plan<'a> {
    pub fn new(rows: usize, count: usize, splits: Option<&'a [Split]>) -> Result<Self> {
        let count = if let Some(selected) = splits {
            validate_partitions(rows, selected)?;
            selected.len()
        } else {
            check_folds(rows, count)?;
            count
        };
        Ok(Self {
            rows,
            count,
            splits,
        })
    }

    pub fn partition(self, f: usize) -> Partition<'a> {
        match self.splits {
            Some(splits) => Partition::Indexed(&splits[f]),
            None => Partition::Block(validation_range(self.rows, self.count, f)),
        }
    }

    /// Classifiers need noncontiguous test indices even for integer CV.
    /// Only integer plans can infer training rows from the test complement.
    pub fn tests(self, labels: Option<&Labels>) -> Result<TestFolds<'a>> {
        Ok(match (self.splits, labels) {
            (Some(splits), _) => TestFolds::Explicit(splits),
            (None, Some(y)) => TestFolds::Implicit(stratified_folds(y, self.count)?),
            (None, None) => TestFolds::Implicit(
                (0..self.count)
                    .map(|f| validation_range(self.rows, self.count, f).collect())
                    .collect(),
            ),
        })
    }
}

pub(crate) enum TestFolds<'a> {
    Explicit(&'a [Split]),
    Implicit(Vec<Vec<usize>>),
}

impl TestFolds<'_> {
    pub fn rows(&self, f: usize) -> (Option<&[usize]>, &[usize]) {
        match self {
            Self::Explicit(s) => (Some(&s[f].train), &s[f].test),
            Self::Implicit(tests) => (None, &tests[f]),
        }
    }
}

/// A reusable plan. Contiguous folds need just the two sizes. Stratification
/// adds one fold ID per row, rather than a training list for every fold.
#[derive(Debug, PartialEq)]
pub(crate) struct Folds {
    rows: usize,
    count: usize,
    ids: Option<Labels>,
}

pub(crate) fn check_folds(n: usize, count: usize) -> Result<()> {
    if (2..=n).contains(&count) {
        Ok(())
    } else {
        Err("require 2 <= folds <= n_samples")
    }
}

// Contiguous K-fold validation. Remainder rows go to the first few folds.
pub(crate) fn validation_range(n: usize, count: usize, fold: usize) -> std::ops::Range<usize> {
    debug_assert!(fold < count && count <= n);
    let start = fold * (n / count) + fold.min(n % count);
    start..start + n / count + usize::from(fold < n % count)
}

/// Contiguous validation blocks, as in scikit-learn's unshuffled `KFold`.
pub(crate) fn kfold(n: usize, count: usize) -> Result<Folds> {
    check_folds(n, count)?;
    Ok(Folds {
        rows: n,
        count,
        ids: None,
    })
}

/// Unshuffled `StratifiedKFold`. A class may have fewer members than folds
/// as long as some class has at least `count`; scikit-learn only warns there.
pub(crate) fn stratified_kfold(y: &Labels, count: usize) -> Result<Folds> {
    Ok(Folds {
        rows: y.len(),
        count,
        ids: Some(stratified_ids(y, count, None, false)?),
    })
}

// Distribute the sorted class blocks round-robin, then take a contiguous
// slice of each class in original row order. First appearance determines
// the class order, so renaming a label never changes the split.
pub(crate) fn stratified_folds(y: &Labels, count: usize) -> Result<Vec<Vec<usize>>> {
    let ids = stratified_ids(y, count, None, true)?;
    let mut folds = vec![Vec::new(); count];
    for (i, &id) in ids.iter().enumerate() {
        folds[id].push(i);
    }
    Ok(folds)
}

pub(crate) fn stratified_ids(
    y: &Labels,
    count: usize,
    mut shuffle: Option<&mut crate::mt19937::Mt19937>,
    require_two: bool,
) -> Result<Labels> {
    check_folds(y.len(), count)?;
    let mut positions = std::collections::BTreeMap::new();
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (i, &label) in y.iter().enumerate() {
        let j = *positions.entry(label).or_insert_with(|| {
            groups.push(Vec::new());
            groups.len() - 1
        });
        groups[j].push(i);
    }
    if groups.iter().all(|g| g.len() < count) || (require_two && groups.iter().any(|g| g.len() < 2))
    {
        return Err("insufficient observations per class for stratification");
    }
    let mut ids = Labels::zeros(y.len());
    let mut start = 0;
    for group in groups {
        let mut assignments = Vec::with_capacity(group.len());
        if group.len() < count {
            let wrapped = (start + group.len()).saturating_sub(count);
            assignments.extend(0..wrapped);
            assignments.extend(start..(start + group.len()).min(count));
        } else {
            for i in 0..count {
                let extra = (i + count - start) % count < group.len() % count;
                assignments.extend(std::iter::repeat_n(
                    i,
                    group.len() / count + usize::from(extra),
                ));
            }
        }
        if let Some(rng) = &mut shuffle {
            rng.shuffle(&mut assignments);
        }
        start = (start + group.len()) % count;
        for (i, f) in group.into_iter().zip(assignments) {
            ids[i] = f;
        }
    }
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Matrix, array};

    // Verify the actual rows offered to a trainer, including their order.
    fn indices(plan: Folds) -> Vec<(Vec<usize>, Vec<usize>)> {
        let x = Matrix::from_shape_fn((plan.rows, 1), |(i, _)| i as f64);
        let y = Labels::from_iter(0..plan.rows);
        let mut out = vec![];
        plan.visit(&x, &y, |fold| {
            assert_eq!(fold.train.column(0), fold.targets.mapv(|i| i as f64));
            let test = fold.test.column(0).mapv(|v| v as usize).to_vec();
            assert_eq!(test, fold.indices);
            out.push((fold.targets.to_vec(), test));
            Ok(())
        })
        .unwrap();
        out
    }

    #[test]
    fn kfold_matches_scikit_learn_blocks() -> Result<()> {
        // sklearn 1.10.0: [test for _, test in KFold(k).split(np.zeros(n))]
        let cases = [
            (10, 3, vec![vec![0, 1, 2, 3], vec![4, 5, 6], vec![7, 8, 9]]),
            (
                11,
                4,
                vec![vec![0, 1, 2], vec![3, 4, 5], vec![6, 7, 8], vec![9, 10]],
            ),
            (7, 7, (0..7).map(|i| vec![i]).collect()),
        ];
        for (n, count, expected) in cases {
            let folds = indices(kfold(n, count)?);
            for ((train, test), want) in folds.iter().zip(&expected) {
                assert_eq!(test, want);
                let rest: Vec<_> = (0..n).filter(|i| !want.contains(i)).collect();
                assert_eq!(*train, rest);
            }
            assert_eq!(folds.len(), expected.len());
        }
        for (n, count) in [(5, 1), (5, 6)] {
            assert_eq!(kfold(n, count), Err("require 2 <= folds <= n_samples"));
        }
        Ok(())
    }

    #[test]
    fn stratified_kfold_matches_scikit_learn_assignment() -> Result<()> {
        // sklearn 1.10.0: test_folds from StratifiedKFold(k).split(X, y); all
        // but the third case warn that a class has fewer than k members.
        let cases = [
            (
                array![0, 0, 0, 1, 1, 1, 1, 1, 2, 2],
                3,
                vec![0, 1, 2, 0, 0, 1, 1, 2, 0, 2],
            ),
            (
                array![1, 0, 1, 1, 0, 2, 1, 1, 0, 1],
                4,
                vec![0, 0, 0, 1, 2, 1, 1, 2, 3, 3],
            ),
            (
                array![2, 2, 0, 1, 0, 2, 1, 0, 2, 2, 1],
                3,
                vec![0, 0, 0, 0, 1, 1, 1, 2, 1, 2, 2],
            ),
            (
                array![1, 1, 0, 1, 1, 1, 0, 1, 1],
                5,
                vec![0, 0, 2, 1, 1, 2, 3, 3, 4],
            ),
            (
                array![3, 3, 3, 3, 3, 3, 7, 7, 5],
                4,
                vec![0, 0, 1, 1, 2, 3, 2, 3, 0],
            ),
            (
                array![0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0],
                5,
                vec![0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4],
            ),
        ];
        for (y, count, expected) in cases {
            let folds = indices(stratified_kfold(&y, count)?);
            let mut ids = vec![usize::MAX; y.len()];
            for (f, (train, test)) in folds.iter().enumerate() {
                for &i in test {
                    ids[i] = f;
                }
                let rest: Vec<_> = (0..y.len()).filter(|i| !test.contains(i)).collect();
                assert_eq!(*train, rest);
            }
            assert_eq!(ids, expected);
        }
        // sklearn: n_splits=3 cannot be greater than the number of members in each class.
        assert_eq!(
            stratified_kfold(&array![0, 0, 1, 1, 2, 2], 3),
            Err("insufficient observations per class for stratification")
        );
        // sklearn: Cannot have number of splits n_splits=3 greater than the number of samples.
        assert_eq!(
            stratified_kfold(&array![0, 1], 3),
            Err("require 2 <= folds <= n_samples")
        );
        Ok(())
    }

    #[test]
    fn stratified_rows_match_indexing_for_strided_inputs_and_wrapped_classes() -> Result<()> {
        use ndarray::s;
        let base = Matrix::from_shape_fn((43, 9), |(i, j)| (100 * i + j) as f64);
        let x = base.slice_move(s![..;-1, ..;-2]);
        let y = Labels::from_shape_fn(86, |i| i / 2).slice_move(s![..;-2]);
        // Several classes are smaller than a fold count, including
        // classes whose allocation wraps back around to fold zero.
        let labels = y.mapv(|i| if i < 13 { 42 } else { i % 9 });
        for k in 2..=13 {
            let plan = stratified_kfold(&labels, k)?;
            let mut seen = vec![false; x.nrows()];
            plan.visit(&x, &y, |split| {
                let test = &split.indices;
                let train: Vec<_> = (0..y.len()).filter(|i| !test.contains(i)).collect();
                assert_eq!(split.train, x.select(crate::Axis(0), &train));
                assert_eq!(split.targets, y.select(crate::Axis(0), &train));
                assert_eq!(split.test, x.select(crate::Axis(0), test));
                for &i in test {
                    assert!(!std::mem::replace(&mut seen[i], true));
                }
                Ok(())
            })?;
            assert!(seen.into_iter().all(|v| v));
        }
        Ok(())
    }
}
