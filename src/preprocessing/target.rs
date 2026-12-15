//! Cross-fitted target encoding. Prefix and suffix moments exclude a
//! validation fold without subtracting large, nearly equal totals.
use super::LabelEncoder;
use crate::{
    Array2, Labels, Matrix, Result, Vector, check_folds, mt19937::Mt19937, stratified_ids,
    validation_range,
};
use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TargetType {
    #[default]
    Auto,
    Continuous,
    Binary,
    Multiclass,
}

/// Encode categories by a smoothed conditional mean or class probability.
/// Use `fit_transform` for training rows: each output excludes its own fold.
/// The returned map uses all rows for future queries. NaNs form a category.
///
/// ```
/// use sklearn_rust::{array, preprocessing::{TargetEncoder, TargetType}};
/// let x = array![["red"],["blue"],["red"],["blue"]];
/// let y = array![2., 8., 4., 6.];
/// let cfg = TargetEncoder { target_type: TargetType::Continuous, cv: 2,
///     shuffle: false, smooth: Some(0.), ..Default::default() };
/// let (model, train) = cfg.fit_transform(&x, &y)?;
/// assert_eq!(train.column(0), array![4., 6., 2., 8.]);
/// assert_eq!(model.transform(&array![["red"],["green"]])?, array![[3.],[5.]]);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct TargetEncoder<T = f64> {
    /// Optional sorted vocabularies. Out-of-vocabulary values use the prior.
    pub categories: Option<Vec<Vec<T>>>,
    pub target_type: TargetType,
    /// Prior count, or `None` for variance-adaptive empirical Bayes.
    pub smooth: Option<f64>,
    pub cv: usize,
    pub shuffle: bool,
    pub seed: u32,
}

impl<T> Default for TargetEncoder<T> {
    fn default() -> Self {
        Self {
            categories: None,
            target_type: TargetType::Auto,
            smooth: None,
            cv: 5,
            shuffle: true,
            seed: 0,
        }
    }
}

pub struct TargetMap<T = f64> {
    categories: Vec<Vec<T>>,
    encodings: Vec<Matrix>,
    means: Vector,
    classes: Vec<f64>,
    target_type: TargetType,
}

// Missing values sort after all observed categories and match each other.
fn compare<T: PartialOrd>(a: &T, b: &T) -> Ordering {
    a.partial_cmp(b)
        .unwrap_or_else(|| a.partial_cmp(a).is_none().cmp(&b.partial_cmp(b).is_none()))
}

#[derive(Clone, Copy, Default)]
struct Stats {
    n: usize,
    mean: f64,
    m2: f64,
}

impl Stats {
    fn merge(self, b: Self) -> Self {
        if self.n == 0 {
            return b;
        }
        if b.n == 0 {
            return self;
        }
        let n = self.n + b.n;
        let r = b.n as f64 / n as f64;
        let delta = b.mean - self.mean;
        Self {
            n,
            mean: self.mean + delta * r,
            m2: self.m2 + b.m2 + delta * delta * (self.n as f64 * r),
        }
    }

    fn estimate(self, prior: Self, smooth: Option<f64>) -> f64 {
        if self.n == 0 {
            return prior.mean;
        }
        let n = self.n as f64;
        let weight = if let Some(s) = smooth {
            n / (n + s)
        } else if prior.m2 == 0. {
            return prior.mean;
        } else {
            let variance = prior.m2 / prior.n as f64;
            variance / (variance + self.m2 / n / n)
        };
        self.mean * weight + prior.mean * (1. - weight)
    }
}

// `rows` is sorted by validation fold. Keep only nonempty groups, so
// a unique identifier needs one group even for leave-one-out encoding.
fn aggregate(
    rows: &[usize],
    folds: &Labels,
    value: impl Fn(usize) -> f64,
    scratch: &mut Vec<(usize, Stats, Stats)>,
    mut exclude: impl FnMut(&[usize], usize, Stats),
) -> Stats {
    scratch.clear();
    let mut all = Stats::default();
    for group in rows.chunk_by(|&i, &j| folds[i] == folds[j]) {
        let mut part = Stats::default();
        for &i in group {
            let v = value(i);
            let delta = v - part.mean;
            part.n += 1;
            part.mean += delta / part.n as f64;
            part.m2 += delta * (v - part.mean);
        }
        scratch.push((group.len(), all, part));
        all = all.merge(part);
    }
    let mut suffix = Stats::default();
    let mut end = rows.len();
    for &(size, before, part) in scratch.iter().rev() {
        let start = end - size;
        exclude(&rows[start..end], folds[rows[start]], before.merge(suffix));
        suffix = part.merge(suffix);
        end = start;
    }
    all
}

struct Targets<'a> {
    y: &'a Vector,
    labels: Option<Labels>,
    classes: Vec<f64>,
    kind: TargetType,
}

impl<'a> Targets<'a> {
    fn new(y: &'a Vector, mut kind: TargetType) -> Result<Self> {
        if y.iter().any(|v| !v.is_finite()) {
            return Err("expected finite targets");
        }
        if kind == TargetType::Continuous
            || (kind == TargetType::Auto && y.iter().any(|v| v.fract() != 0.))
        {
            return Ok(Self {
                y,
                labels: None,
                classes: vec![],
                kind: TargetType::Continuous,
            });
        }
        let encoder = LabelEncoder::learn(y.iter())?;
        let classes = encoder.classes().to_vec();
        if kind == TargetType::Auto {
            kind = if classes.len() <= 2 {
                TargetType::Binary
            } else {
                TargetType::Multiclass
            };
        }
        if kind == TargetType::Binary && classes.len() > 2 {
            return Err("expected binary targets");
        }
        let labels = Labels::from_iter(
            y.iter()
                .map(|v| classes.binary_search_by(|x| compare(x, v)).unwrap()),
        );
        Ok(Self {
            y,
            labels: Some(labels),
            classes,
            kind,
        })
    }

    fn value(&self, i: usize, c: usize) -> f64 {
        match &self.labels {
            None => self.y[i],
            Some(ids) if self.kind == TargetType::Binary => ids[i] as f64,
            Some(ids) => f64::from(ids[i] == c),
        }
    }
}

enum Split<'a> {
    Full,
    Auto,
    Assigned(&'a Labels),
}

impl<T: PartialOrd + Clone> TargetEncoder<T> {
    pub fn fit(&self, x: &Array2<T>, y: &Vector) -> Result<TargetMap<T>> {
        Ok(self.learn(x, y, Split::Full)?.0)
    }

    pub fn fit_transform(&self, x: &Array2<T>, y: &Vector) -> Result<(TargetMap<T>, Matrix)> {
        let (fit, z) = self.learn(x, y, Split::Auto)?;
        Ok((fit, z.unwrap()))
    }

    /// Supply contiguous validation fold IDs starting at zero, e.g. to keep
    /// measurements from the same person together. Overrides `cv` and shuffle.
    pub fn fit_transform_with_folds(
        &self,
        x: &Array2<T>,
        y: &Vector,
        folds: &Labels,
    ) -> Result<(TargetMap<T>, Matrix)> {
        let (fit, z) = self.learn(x, y, Split::Assigned(folds))?;
        Ok((fit, z.unwrap()))
    }

    fn partition(&self, t: &Targets<'_>, split: Split<'_>) -> Result<Labels> {
        let n = t.y.len();
        match split {
            Split::Full => return Ok(Labels::zeros(n)),
            Split::Assigned(ids) => {
                if ids.len() != n || ids.iter().any(|&f| f >= n) {
                    return Err("invalid fold assignments");
                }
                let mut seen = vec![false; ids.iter().max().unwrap() + 1];
                for &f in ids {
                    seen[f] = true;
                }
                if seen.len() < 2 || seen.contains(&false) {
                    return Err("expected at least two nonempty contiguous folds");
                }
                return Ok(ids.clone());
            }
            Split::Auto => (),
        }
        check_folds(n, self.cv)?;
        let mut rng = Mt19937::new(self.seed);
        if let Some(y) = &t.labels {
            return stratified_ids(y, self.cv, self.shuffle.then_some(&mut rng), false);
        }
        let order = if self.shuffle {
            rng.permutation(n)
        } else {
            (0..n).collect()
        };
        let mut ids = Labels::zeros(n);
        for f in 0..self.cv {
            for &i in &order[validation_range(n, self.cv, f)] {
                ids[i] = f;
            }
        }
        Ok(ids)
    }

    fn learn(
        &self,
        x: &Array2<T>,
        y: &Vector,
        split: Split<'_>,
    ) -> Result<(TargetMap<T>, Option<Matrix>)> {
        let (n, p) = x.dim();
        if x.is_empty() || n != y.len() || self.smooth.is_some_and(|s| !s.is_finite() || s < 0.) {
            return Err("expected one target per row and nonnegative finite smoothing");
        }
        if let Some(c) = &self.categories
            && (c.len() != p
                || c.iter().any(|v| {
                    v.is_empty()
                        || !v
                            .iter()
                            .is_sorted_by(|a, b| compare(*a, *b) == Ordering::Less)
                }))
        {
            return Err("expected a sorted, distinct vocabulary per feature");
        }
        let t = Targets::new(y, self.target_type)?;
        let width = if t.kind == TargetType::Multiclass {
            t.classes.len()
        } else {
            1
        };
        let training = !matches!(split, Split::Full);
        let folds = self.partition(&t, split)?;
        let count = folds.iter().max().unwrap() + 1;
        if width > isize::MAX as usize / size_of::<f64>() / p / n {
            return Err("encoded design too wide");
        }
        let mut output = training.then(|| Matrix::zeros((p * width, n)));
        let mut order: Vec<_> = (0..n).collect();
        order.sort_unstable_by_key(|&i| (folds[i], i));
        let mut means = Vector::zeros(width);
        let mut globals = vec![Stats::default(); width];
        let mut priors = vec![Stats::default(); width * count];
        let mut scratch = Vec::new();
        for c in 0..width {
            globals[c] = aggregate(
                &order,
                &folds,
                |i| t.value(i, c),
                &mut scratch,
                |_, f, train| priors[c * count + f] = train,
            );
            means[c] = globals[c].mean;
            if !means[c].is_finite() || !globals[c].m2.is_finite() {
                return Err("target moments overflow");
            }
        }
        let mut categories = Vec::with_capacity(p);
        let mut encodings = Vec::with_capacity(p);
        for (j, col) in x.columns().into_iter().enumerate() {
            order.sort_unstable_by(|&a, &b| {
                compare(&col[a], &col[b]).then_with(|| (folds[a], a).cmp(&(folds[b], b)))
            });
            let groups = order.chunk_by(|&a, &b| compare(&col[a], &col[b]) == Ordering::Equal);
            let keys = match &self.categories {
                Some(v) => v[j].clone(),
                None => groups.clone().map(|g| col[g[0]].clone()).collect(),
            };
            let mut table = Matrix::from_shape_fn((keys.len(), width), |(_, c)| means[c]);
            for (idx, rows) in groups.enumerate() {
                let code = if self.categories.is_some() {
                    keys.binary_search_by(|a| compare(a, &col[rows[0]])).ok()
                } else {
                    Some(idx)
                };
                for c in 0..width {
                    let all = aggregate(
                        rows,
                        &folds,
                        |i| t.value(i, c),
                        &mut scratch,
                        |held, f, train| {
                            if let Some(z) = &mut output {
                                let prior = priors[c * count + f];
                                let estimate = if code.is_some() {
                                    train.estimate(prior, self.smooth)
                                } else {
                                    prior.mean
                                };
                                for &i in held {
                                    z[[j * width + c, i]] = estimate;
                                }
                            }
                        },
                    );
                    if let Some(k) = code {
                        table[[k, c]] = all.estimate(globals[c], self.smooth);
                    }
                }
            }
            categories.push(keys);
            encodings.push(table);
        }
        let fit = TargetMap {
            categories,
            encodings,
            means,
            classes: t.classes,
            target_type: t.kind,
        };
        Ok((fit, output.map(Matrix::reversed_axes)))
    }
}

impl<T: PartialOrd> TargetMap<T> {
    pub fn categories(&self) -> &[Vec<T>] {
        &self.categories
    }
    /// One table per feature, with rows in category order and columns in class order.
    pub fn encodings(&self) -> &[Matrix] {
        &self.encodings
    }
    pub fn target_mean(&self) -> &Vector {
        &self.means
    }
    pub fn classes(&self) -> &[f64] {
        &self.classes
    }
    pub fn target_type(&self) -> TargetType {
        self.target_type
    }

    pub fn transform(&self, x: &Array2<T>) -> Result<Matrix> {
        let width = self.means.len();
        if x.is_empty()
            || x.ncols() != self.categories.len()
            || width > isize::MAX as usize / size_of::<f64>() / x.len()
        {
            return Err("invalid target encoding dimensions");
        }
        let mut z = Matrix::zeros((x.nrows(), x.ncols() * width));
        for ((i, j), v) in x.indexed_iter() {
            let row = match self.categories[j].binary_search_by(|a| compare(a, v)) {
                Ok(k) => self.encodings[j].row(k),
                Err(_) => self.means.view(),
            };
            for (c, &y) in row.iter().enumerate() {
                z[[i, j * width + c]] = y;
            }
        }
        Ok(z)
    }
}
