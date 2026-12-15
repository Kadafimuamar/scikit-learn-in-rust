//! Streaming single-label scores without storing rows or a square confusion matrix.
use crate::{Labels, Result};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct Counts {
    actual: usize,
    predicted: usize,
    correct: usize,
}

impl Counts {
    fn add(&mut self, other: &Self) {
        self.actual += other.actual;
        self.predicted += other.predicted;
        self.correct += other.correct;
    }

    fn recall(&self) -> f64 {
        self.correct as f64 / self.actual.max(1) as f64
    }

    fn f1(&self) -> f64 {
        // Stored labels occur on at least one side. Cast before adding:
        // the denominator can exceed usize::MAX even for a valid stream.
        2. * self.correct as f64 / (self.actual as f64 + self.predicted as f64)
    }
}

/// Mergeable classification counts, using space proportional to the number
/// of distinct true or predicted labels. Compute scores *after* combining
/// batches: averaging batch F1s gives a different result.
///
/// A default state is empty: count and support are zero and all scores
/// return an error. Otherwise per-class scores use zero for absent labels
/// and zero denominators (`zero_division=0`). Failed updates and merges
/// leave the counts intact.
///
/// The `serde` feature supports resuming from empty or populated counts.
/// Loading checks that the totals and per-label counts describe a possible
/// single-label stream, without reconstructing the individual observations.
#[derive(Clone, Default, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ClassificationStats {
    rows: usize,
    classes: BTreeMap<usize, Counts>,
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for ClassificationStats {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(serde::Deserialize)]
        struct Snapshot {
            rows: usize,
            classes: BTreeMap<usize, Counts>,
        }
        let Snapshot { rows, classes } = Snapshot::deserialize(d)?;
        let mut total = Counts::default();
        for c in classes.values() {
            if (c.actual == 0 && c.predicted == 0)
                || c.correct > c.actual.min(c.predicted)
                || c.actual > rows - total.actual
                || c.predicted > rows - total.predicted
            {
                return Err(serde::de::Error::custom("invalid classification counts"));
            }
            total.add(c);
        }
        if total.actual != rows || total.predicted != rows {
            return Err(serde::de::Error::custom(
                "inconsistent classification totals",
            ));
        }

        // On a mistake a label can be the truth or the prediction, never both.
        // This bound is also sufficient: in the off-diagonal matching, any
        // two distinct true labels together can reach every predicted label.
        let mistakes = rows - total.correct;
        for c in classes.values() {
            let missed = c.actual - c.correct;
            let spurious = c.predicted - c.correct;
            if missed.checked_add(spurious).is_none_or(|n| n > mistakes) {
                return Err(serde::de::Error::custom("impossible classification errors"));
            }
        }
        Ok(Self { rows, classes })
    }
}

impl ClassificationStats {
    pub fn from_batch(actual: &Labels, predicted: &Labels) -> Result<Self> {
        let mut state = Self::default();
        state.partial_fit(actual, predicted)?;
        Ok(state)
    }

    // Every class count is bounded by the row count. Check the whole
    // increment before changing any counts, including for a batch or shard.
    fn add_rows(&mut self, rows: usize) -> Result<()> {
        self.rows = self.rows.checked_add(rows).ok_or("sample count overflow")?;
        Ok(())
    }

    fn record(&mut self, actual: usize, predicted: usize) {
        let counts = self.classes.entry(actual).or_default();
        counts.actual += 1;
        if actual == predicted {
            counts.correct += 1;
            counts.predicted += 1;
        } else {
            self.classes.entry(predicted).or_default().predicted += 1;
        }
    }

    /// Accumulate one observation without constructing singleton arrays.
    pub fn partial_fit_one(&mut self, actual: usize, predicted: usize) -> Result<()> {
        self.add_rows(1)?;
        self.record(actual, predicted);
        Ok(())
    }

    /// Accumulate a nonempty batch with one prediction per true label.
    pub fn partial_fit(&mut self, actual: &Labels, predicted: &Labels) -> Result<()> {
        if actual.is_empty() || actual.len() != predicted.len() {
            return Err("expected two nonempty vectors of equal length");
        }
        self.add_rows(actual.len())?;
        for (&a, &p) in actual.iter().zip(predicted) {
            self.record(a, p);
        }
        Ok(())
    }

    /// Add another stream's exact counts. An empty shard is a no-op.
    pub fn merge(&mut self, other: &Self) -> Result<()> {
        self.add_rows(other.rows)?;
        for (&class, counts) in &other.classes {
            self.classes.entry(class).or_default().add(counts);
        }
        Ok(())
    }

    pub fn count(&self) -> usize {
        self.rows
    }

    /// Number of true observations for a label, including zero for absent labels.
    pub fn support(&self, class: usize) -> usize {
        self.classes.get(&class).map_or(0, |c| c.actual)
    }

    /// Number of predictions of this label, including incorrect calls.
    pub fn predicted_count(&self, class: usize) -> usize {
        self.classes.get(&class).map_or(0, |c| c.predicted)
    }

    /// Number of rows where both the observation and prediction equal this label.
    pub fn true_positives(&self, class: usize) -> usize {
        self.classes.get(&class).map_or(0, |c| c.correct)
    }

    fn require_rows(&self) -> Result<()> {
        if self.rows == 0 {
            return Err("cannot score an empty stream");
        }
        Ok(())
    }

    pub fn accuracy(&self) -> Result<f64> {
        self.require_rows()?;
        let hits = self.classes.values().map(|c| c.correct).sum::<usize>();
        Ok(hits as f64 / self.rows as f64)
    }

    /// Macro recall over labels present in the true observations.
    pub fn balanced_accuracy(&self) -> Result<f64> {
        self.require_rows()?;
        let present = self.classes.values().filter(|c| c.actual != 0);
        let n = present.clone().count();
        Ok(present.map(Counts::recall).sum::<f64>() / n as f64)
    }

    fn class_score(&self, class: usize, score: impl FnOnce(&Counts) -> f64) -> Result<f64> {
        self.require_rows()?;
        Ok(self.classes.get(&class).map_or(0., score))
    }

    /// Fraction of predictions of this label that were correct, or zero
    /// if the label was never predicted.
    pub fn precision(&self, class: usize) -> Result<f64> {
        self.class_score(class, |c| c.correct as f64 / c.predicted.max(1) as f64)
    }

    /// Fraction of true observations of this label correctly predicted,
    /// or zero if the label has no support.
    pub fn recall(&self, class: usize) -> Result<f64> {
        self.class_score(class, Counts::recall)
    }

    /// One-vs-rest F1. A label absent on both sides scores zero.
    pub fn f1(&self, class: usize) -> Result<f64> {
        self.class_score(class, Counts::f1)
    }

    /// Mean F1 over the union of true and predicted labels. Labels seen
    /// only on one side contribute zero and still count in the denominator.
    pub fn macro_f1(&self) -> Result<f64> {
        self.require_rows()?;
        Ok(self.classes.values().map(Counts::f1).sum::<f64>() / self.classes.len() as f64)
    }

    /// Mean F1 over the same union, weighted by true support. Labels seen
    /// only in predictions have weight zero.
    pub fn weighted_f1(&self) -> Result<f64> {
        self.require_rows()?;
        let sum = self.classes.values().map(|c| c.actual as f64 * c.f1());
        Ok(sum.sum::<f64>() / self.rows as f64)
    }
}
