use crate::{Axis, Labels, Matrix, Result, argmax, check, csr::CsrMatrix};
use std::cmp::Ordering;

// Ordinal columns may have no ordinary keys when every entry is missing.
// Only clone the distinct keys, especially for repeated string categories.
pub(super) fn ordered_keys<T: PartialOrd + Clone>(mut keys: Vec<&T>) -> Result<Vec<T>> {
    if keys.iter().any(|v| v.partial_cmp(v).is_none()) {
        return Err("expected ordered categories");
    }
    keys.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    keys.dedup();
    if !keys.is_sorted() {
        return Err("categories must be comparable");
    }
    Ok(keys.into_iter().cloned().collect())
}

pub(super) fn lookup<T: PartialOrd>(keys: &[T], value: &T) -> Result<Option<usize>> {
    if value.partial_cmp(value).is_none() {
        return Err("unordered category");
    }
    Ok(keys
        .binary_search_by(|v| v.partial_cmp(value).unwrap_or(Ordering::Less))
        .ok())
}

/// Sorted, distinct classes. Codes run from zero to `classes().len() - 1`.
/// Accepts strings, integers and ordered floating-point values.
#[derive(Debug, Clone)]
pub struct LabelEncoder<T> {
    classes: Vec<T>,
}

impl<T: PartialOrd + Clone> LabelEncoder<T> {
    pub fn fit(y: &[T]) -> Result<Self> {
        Self::learn(y.iter())
    }

    pub(super) fn learn<'a>(values: impl Iterator<Item = &'a T>) -> Result<Self>
    where
        T: 'a,
    {
        let classes = ordered_keys(values.collect())?;
        if classes.is_empty() {
            return Err("expected nonempty, ordered categories");
        }
        Ok(Self { classes })
    }

    pub fn classes(&self) -> &[T] {
        &self.classes
    }

    pub(super) fn lookup(&self, value: &T) -> Result<Option<usize>> {
        lookup(&self.classes, value)
    }

    pub fn transform(&self, y: &[T]) -> Result<Labels> {
        y.iter()
            .map(|v| self.lookup(v)?.ok_or("unseen label"))
            .collect()
    }

    pub fn inverse_transform(&self, codes: &Labels) -> Result<Vec<T>> {
        codes
            .iter()
            .map(|&i| self.classes.get(i).cloned().ok_or("invalid class code"))
            .collect()
    }
}

/// Store one CSR entry per active column, in ascending order within rows.
pub(super) fn indicators(
    n: usize,
    width: usize,
    value: f64,
    mut append: impl FnMut(usize, &mut Vec<usize>) -> Result<()>,
) -> Result<CsrMatrix> {
    let mut columns = Vec::new();
    let mut offsets = Vec::with_capacity(n + 1);
    offsets.push(0);
    for i in 0..n {
        append(i, &mut columns)?;
        offsets.push(columns.len());
    }
    let data = vec![value; columns.len()];
    CsrMatrix::new((n, width), offsets, columns, data)
}

/// A single indicator for binary targets, or one per class for multiclass.
/// Unseen labels have no positive indicator.
pub struct LabelBinarizer<T> {
    encoder: LabelEncoder<T>,
    neg: f64,
    pos: f64,
}

impl<T: PartialOrd + Clone> LabelBinarizer<T> {
    pub fn fit(y: &[T]) -> Result<Self> {
        Ok(Self {
            encoder: LabelEncoder::fit(y)?,
            neg: 0.,
            pos: 1.,
        })
    }
    pub fn with_labels(mut self, negative: f64, positive: f64) -> Result<Self> {
        if !negative.is_finite() || !positive.is_finite() || negative >= positive {
            return Err("require finite negative label < positive label");
        }
        self.neg = negative;
        self.pos = positive;
        Ok(self)
    }
    pub fn classes(&self) -> &[T] {
        self.encoder.classes()
    }
    fn width(&self) -> usize {
        match self.classes().len() {
            1 | 2 => 1,
            n => n,
        }
    }
    fn positive(&self, v: &T) -> Result<Option<usize>> {
        let id = self.encoder.lookup(v)?;
        Ok(if self.width() == 1 {
            (id == Some(1)).then_some(0)
        } else {
            id
        })
    }
    pub fn transform(&self, y: &[T]) -> Result<Matrix> {
        let mut out = Matrix::from_elem((y.len(), self.width()), self.neg);
        for (i, v) in y.iter().enumerate() {
            if let Some(j) = self.positive(v)? {
                out[[i, j]] = self.pos;
            }
        }
        Ok(out)
    }
    pub fn transform_sparse(&self, y: &[T]) -> Result<CsrMatrix> {
        if self.neg != 0. {
            return Err("CSR requires zero negative label");
        }
        indicators(y.len(), self.width(), self.pos, |i, cols| {
            cols.extend(self.positive(&y[i])?);
            Ok(())
        })
    }
    pub fn inverse_transform(&self, scores: &Matrix) -> Result<Vec<T>> {
        self.inverse_at(scores, self.neg / 2. + self.pos / 2.)
    }
    /// Binary scores strictly above the threshold select the larger class.
    /// For multiclass scores choose the first maximum.
    pub fn inverse_at(&self, scores: &Matrix, threshold: f64) -> Result<Vec<T>> {
        check(scores, self.width())?;
        if !threshold.is_finite() {
            return Err("invalid threshold");
        }
        let codes = scores.map_axis(Axis(1), |row| match self.classes().len() {
            1 => 0,
            2 => usize::from(row[0] > threshold),
            _ => argmax(row),
        });
        self.encoder.inverse_transform(&codes)
    }
}

/// Each row is a set of labels. Duplicates count once and unknown labels
/// are ignored, so the training vocabulary fixes the output width.
pub struct MultiLabelBinarizer<T>(LabelEncoder<T>);

impl<T: PartialOrd + Clone> MultiLabelBinarizer<T> {
    pub fn fit(rows: &[impl AsRef<[T]>]) -> Result<Self> {
        Ok(Self(LabelEncoder::learn(
            rows.iter().flat_map(|r| r.as_ref()),
        )?))
    }
    pub fn classes(&self) -> &[T] {
        self.0.classes()
    }
    pub fn transform_sparse(&self, rows: &[impl AsRef<[T]>]) -> Result<CsrMatrix> {
        let mut ids = Vec::new();
        indicators(rows.len(), self.classes().len(), 1., |i, cols| {
            ids.clear();
            for v in rows[i].as_ref() {
                ids.extend(self.0.lookup(v)?);
            }
            ids.sort_unstable();
            ids.dedup();
            cols.extend_from_slice(&ids);
            Ok(())
        })
    }
    pub fn transform(&self, rows: &[impl AsRef<[T]>]) -> Result<Matrix> {
        Ok(self.transform_sparse(rows)?.to_dense())
    }
    pub fn inverse_transform<'a>(
        &self,
        values: impl Into<crate::csr::Features<'a>>,
    ) -> Result<Vec<Vec<T>>> {
        let x = values.into();
        x.validate(|&v| v == 0. || v == 1.)?;
        if x.shape().1 != self.classes().len() {
            return Err("expected one column per class");
        }
        let mut rows = vec![Vec::new(); x.shape().0];
        for (i, row) in rows.iter_mut().enumerate() {
            x.visit(i, |j, v| {
                if v == 1. {
                    row.push(self.classes()[j].clone());
                }
            });
        }
        Ok(rows)
    }
}
