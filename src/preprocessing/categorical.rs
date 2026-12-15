use super::labels::{indicators, lookup, ordered_keys};
use crate::{
    Array2, Matrix, Result,
    csr::{CsrMatrix, Features},
};

/// Independent, sorted vocabularies, one per input column.
pub struct OrdinalEncoder<T> {
    columns: Vec<Column<T>>,
    unknown: Option<f64>,
    missing: Option<Missing<T>>,
}

struct Missing<T> {
    detect: fn(&T) -> bool,
    code: f64,
}

struct Column<T> {
    // Only the first `known` values participate in binary search. The
    // optional last value is the missing marker, which may be unordered.
    values: Vec<T>,
    known: usize,
}

fn same_code(a: f64, b: f64) -> bool {
    a == b || (a.is_nan() && b.is_nan())
}

fn valid_code(code: f64, known: usize) -> bool {
    code.is_nan() || (code.fract() == 0. && !(0.0..known as f64).contains(&code))
}

impl<T: PartialOrd + Clone> OrdinalEncoder<T> {
    pub fn fit(x: &Array2<T>) -> Result<Self> {
        Self::learn(x, None)
    }

    /// Treat values selected by `detect` as one missing category. Only
    /// columns that saw it during fit reserve `code` (NaN or an unused
    /// integer). In other columns a missing query is an unknown category.
    ///
    /// ```
    /// use sklearn_rust::{array, preprocessing::OrdinalEncoder};
    /// let x = array![[4., 2.], [f64::NAN, 1.]];
    /// let enc = OrdinalEncoder::fit_with_missing(&x, |v| v.is_nan(), -2.)?
    ///     .with_unknown_value(-1.)?;
    /// assert_eq!(enc.transform(&array![[f64::NAN, f64::NAN]])?, array![[-2., -1.]]);
    /// # Ok::<_, &'static str>(())
    /// ```
    pub fn fit_with_missing(x: &Array2<T>, detect: fn(&T) -> bool, code: f64) -> Result<Self> {
        Self::learn(x, Some(Missing { detect, code }))
    }

    fn learn(x: &Array2<T>, missing: Option<Missing<T>>) -> Result<Self> {
        if x.is_empty() {
            return Err("expected nonempty categorical data");
        }
        let mut columns = Vec::with_capacity(x.ncols());
        for col in x.columns() {
            let mut keys = Vec::with_capacity(x.nrows());
            let mut marker = None;
            if let Some(rule) = &missing {
                for v in col {
                    if (rule.detect)(v) {
                        marker.get_or_insert(v);
                    } else {
                        keys.push(v);
                    }
                }
            } else {
                keys.extend(col);
            }
            let mut values = ordered_keys(keys)?;
            let known = values.len();
            if let (Some(v), Some(rule)) = (marker, &missing) {
                if !valid_code(rule.code, known) {
                    return Err("encoded_missing_value must be NaN or an unused integer");
                }
                values.push(v.clone());
            }
            columns.push(Column { values, known });
        }
        Ok(Self {
            columns,
            unknown: None,
            missing,
        })
    }
    /// Ordinary values in sorted order, followed by the first observed
    /// missing marker if the column contained one.
    pub fn categories(&self) -> impl Iterator<Item = &[T]> {
        self.columns.iter().map(|column| column.values.as_slice())
    }
    /// By default new categories are errors. To represent them, reserve
    /// a distinct integer (or NaN) that cannot denote a learned category.
    pub fn with_unknown_value(mut self, value: f64) -> Result<Self> {
        if self.columns.iter().any(|c| !valid_code(value, c.known)) {
            return Err("unknown code must be NaN or an unused integer");
        }
        self.unknown = Some(value);
        Ok(self)
    }
    fn check<U>(&self, x: &Array2<U>) -> Result<()> {
        if x.nrows() == 0 || x.ncols() != self.columns.len() {
            return Err("expected matching categorical feature count");
        }
        Ok(())
    }

    fn code(&self, j: usize, value: &T) -> Result<f64> {
        let col = &self.columns[j];
        let code = match &self.missing {
            Some(rule) if (rule.detect)(value) => {
                (col.known < col.values.len()).then_some(rule.code)
            }
            _ => lookup(&col.values[..col.known], value)?.map(|k| k as f64),
        };
        code.or(self.unknown).ok_or("unknown category")
    }

    pub fn transform(&self, x: &Array2<T>) -> Result<Matrix> {
        self.check(x)?;
        let mut out = Matrix::zeros(x.dim());
        for ((i, j), value) in x.indexed_iter() {
            out[[i, j]] = self.code(j, value)?;
        }
        Ok(out)
    }
    pub fn inverse_transform(&self, z: &Matrix) -> Result<Array2<Option<T>>> {
        self.check(z)?;
        let mut out = Array2::from_elem(z.dim(), None);
        for ((i, j), &v) in z.indexed_iter() {
            let col = &self.columns[j];
            // As in scikit-learn, restore the observed missing position
            // before identifying unknowns. Never modify the caller's codes.
            let index = if col.known < col.values.len()
                && self
                    .missing
                    .as_ref()
                    .is_some_and(|rule| same_code(v, rule.code))
            {
                col.known as f64
            } else {
                v
            };
            if self.unknown.is_some_and(|u| same_code(index, u)) {
                continue;
            }
            if index.fract() != 0. || index < 0. {
                return Err("invalid ordinal code");
            }
            out[[i, j]] = Some(
                col.values
                    .get(index as usize)
                    .ok_or("invalid ordinal code")?
                    .clone(),
            );
        }
        Ok(out)
    }
}

impl OrdinalEncoder<f64> {
    /// Replace a numeric batch by its codes in the same allocation. Taking
    /// ownership keeps partially encoded rows private if a lookup fails.
    pub fn transform_owned(&self, mut x: Matrix) -> Result<Matrix> {
        self.check(&x)?;
        for ((_, j), value) in x.indexed_iter_mut() {
            *value = self.code(j, value)?;
        }
        Ok(x)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DropCategory {
    None,
    First,
    IfBinary,
}

/// Disjoint indicator blocks, one for each input feature. CSR storage
/// needs at most one nonzero per original field, regardless of cardinality.
pub struct OneHotEncoder<T> {
    ordinal: OrdinalEncoder<T>,
    offsets: Vec<usize>,
    ignore_unknown: bool,
}

impl<T: PartialOrd + Clone> OneHotEncoder<T> {
    pub fn fit(x: &Array2<T>) -> Result<Self> {
        Self::fit_with_options(x, DropCategory::None, false)
    }
    pub fn fit_with_options(
        x: &Array2<T>,
        drop: DropCategory,
        ignore_unknown: bool,
    ) -> Result<Self> {
        let ordinal = OrdinalEncoder::fit(x)?;
        let mut offsets = vec![0];
        for categories in ordinal.categories() {
            let skip = drop == DropCategory::First
                || (drop == DropCategory::IfBinary && categories.len() == 2);
            offsets.push(offsets.last().unwrap() + categories.len() - usize::from(skip));
        }
        Ok(Self {
            ordinal,
            offsets,
            ignore_unknown,
        })
    }
    pub fn categories(&self) -> impl Iterator<Item = &[T]> {
        self.ordinal.categories()
    }
    pub fn n_features_out(&self) -> usize {
        *self.offsets.last().unwrap()
    }
    fn skip(&self, j: usize) -> usize {
        self.ordinal.columns[j].known - (self.offsets[j + 1] - self.offsets[j])
    }
    fn encode(&self, row: ndarray::ArrayView1<'_, T>, mut hit: impl FnMut(usize)) -> Result<()> {
        for (j, value) in row.iter().enumerate() {
            match lookup(&self.ordinal.columns[j].values, value)? {
                Some(k) if k >= self.skip(j) => hit(self.offsets[j] + k - self.skip(j)),
                None if !self.ignore_unknown => return Err("unknown category"),
                _ => (),
            }
        }
        Ok(())
    }
    pub fn transform_sparse(&self, x: &Array2<T>) -> Result<CsrMatrix> {
        self.ordinal.check(x)?;
        indicators(x.nrows(), self.n_features_out(), 1., |i, columns| {
            self.encode(x.row(i), |j| columns.push(j))
        })
    }
    pub fn transform(&self, x: &Array2<T>) -> Result<Matrix> {
        self.ordinal.check(x)?;
        let mut out = Matrix::zeros((x.nrows(), self.n_features_out()));
        for (i, row) in x.rows().into_iter().enumerate() {
            self.encode(row, |j| out[[i, j]] = 1.)?;
        }
        Ok(out)
    }
    /// An all-zero block denotes the dropped category, or an unknown value
    /// when no category was dropped and `ignore_unknown` is enabled.
    pub fn inverse_transform<'a>(&self, z: impl Into<Features<'a>>) -> Result<Array2<Option<T>>> {
        let z = z.into();
        let (n, width) = z.shape();
        if n == 0 || width != self.n_features_out() {
            return Err("one-hot feature count mismatch");
        }
        let mut decoded = Array2::from_elem((n, self.ordinal.columns.len()), None);
        for (i, mut row) in decoded.rows_mut().into_iter().enumerate() {
            let mut j = 0;
            let mut invalid = false;
            z.visit(i, |col, v| {
                if v == 0. {
                    return;
                }
                while self.offsets[j + 1] <= col {
                    j += 1;
                }
                invalid |= v != 1. || row[j].is_some();
                let id = col - self.offsets[j] + self.skip(j);
                row[j] = Some(self.ordinal.columns[j].values[id].clone());
            });
            if invalid {
                return Err("expected at most one active indicator per feature");
            }
            for (j, slot) in row.iter_mut().enumerate().filter(|(_, v)| v.is_none()) {
                if self.skip(j) == 1 {
                    *slot = Some(self.ordinal.columns[j].values[0].clone());
                } else if !self.ignore_unknown {
                    return Err("empty indicator block");
                }
            }
        }
        Ok(decoded)
    }
}
