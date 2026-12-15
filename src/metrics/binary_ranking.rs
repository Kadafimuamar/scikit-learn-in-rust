//! Each distinct score contributes one `[negatives, positives]` pair, whether
//! obtained by sorting a batch or by counting integer levels as they arrive.
use crate::Result;

pub(super) fn average_precision_from_counts(descending: impl Iterator<Item = [usize; 2]>) -> f64 {
    let (mut selected, mut hits) = (0, 0);
    let mut weighted_precision = 0.;
    for [negatives, added] in descending {
        selected += negatives + added;
        if added != 0 {
            hits += added;
            let precision = hits as f64 / selected as f64;
            weighted_precision += added as f64 * precision;
        }
    }
    // Each recall increment is `added / total positives`. Normalize once.
    weighted_precision / hits.max(1) as f64
}

pub(super) fn roc_auc_from_counts(
    rows: usize,
    ascending: impl Iterator<Item = [usize; 2]>,
) -> Result<f64> {
    // Twice the number of positive-negative pairs fits in u128 even when
    // the two class counts sum to usize::MAX on a 64-bit target.
    let (mut twice_wins, mut negatives) = (0_u128, 0_u128);
    for [ties, positives] in ascending {
        twice_wins += positives as u128 * (2 * negatives + ties as u128);
        negatives += ties as u128;
    }
    let positives = rows as u128 - negatives;
    if positives == 0 || negatives == 0 {
        return Err("binary ROC AUC requires exactly two labels");
    }
    Ok(twice_wins as f64 / (2 * positives * negatives) as f64)
}

/// Confusion matrix for predicting class 1 at or above an observed score level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BinaryThreshold {
    pub level: usize,
    pub true_negatives: usize,
    pub false_positives: usize,
    pub false_negatives: usize,
    pub true_positives: usize,
}

/// Exact binary ranking scores for integer levels in `0..levels`, with larger
/// levels favoring label 1. Equal levels share one threshold.
///
/// Stores two counts per level and the total row count. Updates take O(1)
/// time without allocating. Merging and scoring take O(levels) time. Failed
/// updates and merges leave all counts intact.
///
/// With `serde`, loading checks the number of levels and the sum of all
/// counts before accepting a checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct DiscreteBinaryRanking {
    rows: usize,
    levels: Vec<[usize; 2]>,
}

impl DiscreteBinaryRanking {
    pub const MAX_LEVELS: usize = 65_536;

    /// Start an empty stream with 1 through [`Self::MAX_LEVELS`] levels.
    pub fn new(levels: usize) -> Result<Self> {
        if !(1..=Self::MAX_LEVELS).contains(&levels) {
            return Err("expected 1 to 65536 score levels");
        }
        Ok(Self {
            rows: 0,
            levels: vec![[0, 0]; levels],
        })
    }

    // Every individual count is bounded by the total. Check it first.
    fn add_rows(&mut self, rows: usize) -> Result<()> {
        self.rows = self.rows.checked_add(rows).ok_or("sample count overflow")?;
        Ok(())
    }

    /// Record one binary label and its integer score.
    pub fn partial_fit_one(&mut self, actual: usize, level: usize) -> Result<()> {
        if actual > 1 {
            return Err("expected binary labels 0 or 1");
        }
        if level >= self.levels.len() {
            return Err("score level out of range");
        }
        self.add_rows(1)?;
        self.levels[level][actual] += 1;
        Ok(())
    }

    /// Combine counts from another stream on the same score scale.
    pub fn merge(&mut self, other: &Self) -> Result<()> {
        if self.levels.len() != other.levels.len() {
            return Err("incompatible score level counts");
        }
        self.add_rows(other.rows)?;
        for (a, b) in self.levels.iter_mut().zip(&other.levels) {
            a[0] += b[0];
            a[1] += b[1];
        }
        Ok(())
    }

    pub fn count(&self) -> usize {
        self.rows
    }

    /// `[negatives, positives]` at each level in ascending order, including
    /// empty levels. Useful when checking a saved ranking against other scores.
    pub fn class_counts(&self) -> impl ExactSizeIterator<Item = [usize; 2]> + DoubleEndedIterator {
        self.levels.iter().copied()
    }

    /// One confusion matrix per distinct observed level, highest first.
    /// Predict class 1 when `score >= level`, so tied scores enter together.
    /// An empty stream yields nothing. A single observed class is valid.
    ///
    /// Takes O(levels) time and O(1) extra space without allocating.
    ///
    /// ```
    /// use sklearn_rust::metrics::native::DiscreteBinaryRanking;
    ///
    /// let mut ranking = DiscreteBinaryRanking::new(4)?;
    /// for (label, level) in [(1, 3), (0, 1), (1, 1)] {
    ///     ranking.partial_fit_one(label, level)?;
    /// }
    /// // Lowering the threshold to 1 catches another positive but adds a false alarm.
    /// let mut results = ranking.confusion_matrix_at_thresholds()
    ///     .map(|t| (t.level, t.true_positives, t.false_positives));
    /// assert_eq!(results.next(), Some((3, 1, 0)));
    /// assert_eq!(results.next(), Some((1, 2, 1)));
    /// assert_eq!(results.next(), None);
    /// # Ok::<_, sklearn_rust::Error>(())
    /// ```
    pub fn confusion_matrix_at_thresholds(&self) -> impl Iterator<Item = BinaryThreshold> {
        let positives: usize = self.class_counts().map(|counts| counts[1]).sum();
        let negatives = self.rows - positives;
        let (mut false_positives, mut true_positives) = (0, 0);
        self.class_counts()
            .enumerate()
            .rev()
            .filter(|(_, counts)| *counts != [0, 0])
            .map(move |(level, [zeros, ones])| {
                false_positives += zeros;
                true_positives += ones;
                BinaryThreshold {
                    level,
                    true_negatives: negatives - false_positives,
                    false_positives,
                    false_negatives: positives - true_positives,
                    true_positives,
                }
            })
    }

    /// Non-interpolated average precision. Returns zero with no positives
    /// and an error for an empty stream.
    pub fn average_precision_score(&self) -> Result<f64> {
        if self.rows == 0 {
            return Err("cannot score an empty stream");
        }
        Ok(average_precision_from_counts(self.class_counts().rev()))
    }

    /// ROC AUC, giving half credit for ties. Both classes must be present.
    pub fn roc_auc_score(&self) -> Result<f64> {
        roc_auc_from_counts(self.rows, self.class_counts())
    }
}

#[cfg(feature = "serde")]
mod checkpoint {
    use super::DiscreteBinaryRanking;
    use serde::{
        Deserialize, Deserializer,
        de::{Error, SeqAccess, Visitor},
    };
    use std::fmt;

    // Enforce the allocation bound even for formats without a length prefix.
    fn read_levels<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<[usize; 2]>, D::Error> {
        struct Levels;
        impl<'de> Visitor<'de> for Levels {
            type Value = Vec<[usize; 2]>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "1 to {} score levels", DiscreteBinaryRanking::MAX_LEVELS)
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let size = seq.size_hint().unwrap_or(0);
                if size > DiscreteBinaryRanking::MAX_LEVELS {
                    return Err(A::Error::invalid_length(size, &self));
                }
                let mut levels = Vec::with_capacity(size);
                while let Some(counts) = seq.next_element()? {
                    if levels.len() == DiscreteBinaryRanking::MAX_LEVELS {
                        return Err(A::Error::invalid_length(levels.len() + 1, &self));
                    }
                    levels.push(counts);
                }
                if levels.is_empty() {
                    return Err(A::Error::invalid_length(0, &self));
                }
                Ok(levels)
            }
        }
        d.deserialize_seq(Levels)
    }

    impl<'de> Deserialize<'de> for DiscreteBinaryRanking {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            #[derive(Deserialize)]
            #[serde(rename = "DiscreteBinaryRanking", deny_unknown_fields)]
            struct Snapshot {
                rows: usize,
                #[serde(deserialize_with = "read_levels")]
                levels: Vec<[usize; 2]>,
            }
            let Snapshot { rows, levels } = Snapshot::deserialize(d)?;
            let total = levels
                .iter()
                .flatten()
                .copied()
                .try_fold(0, usize::checked_add);
            if total != Some(rows) {
                return Err(D::Error::custom("inconsistent ranking counts"));
            }
            Ok(Self { rows, levels })
        }
    }
}
