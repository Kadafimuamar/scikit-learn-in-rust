//! Empirical marginal distributions, with a counted run for implicit CSR zeros.
use crate::{
    Axis, Matrix, Result, Vector,
    csr::{CsrMatrix, Features},
    mt19937::Mt19937,
    reduction::column_sums,
    sample_weight::{self, Rules},
};
use ndarray::ArrayView1;
use rayon::prelude::*;
use statrs::distribution::{ContinuousCDF, Normal};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum QuantileOutput {
    #[default]
    Uniform,
    Normal,
}

/// Fit per-feature quantile landmarks using the averaged inverse CDF.
/// Dense sampling draws whole rows with replacement. A sparse fit samples
/// stored values by column, accounting for missing entries analytically.
///
/// ```
/// use sklearn_rust::{array, preprocessing::QuantileTransformer};
/// let x = array![[1.],[2.],[8.],[50.]];
/// let fit = QuantileTransformer::new(5).fit(&x)?;
/// assert_eq!(fit.transform(&array![[5.]])?[[0,0]],0.5);
/// # Ok::<_, sklearn_rust::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct QuantileTransformer {
    pub n_quantiles: usize,
    pub output_distribution: QuantileOutput,
    pub ignore_implicit_zeros: bool,
    pub subsample: Option<usize>,
    pub seed: u32,
}

impl Default for QuantileTransformer {
    fn default() -> Self {
        Self {
            n_quantiles: 1000,
            output_distribution: QuantileOutput::Uniform,
            ignore_implicit_zeros: false,
            subsample: Some(10_000),
            seed: 0,
        }
    }
}

pub struct QuantileMap {
    quantiles: Matrix,
    references: Vector,
    normal: bool,
    ignore_implicit_zeros: bool,
}

fn dense(x: &Matrix, p: usize) -> Result<()> {
    if x.is_empty() || x.ncols() != p || x.iter().any(|v| v.is_infinite()) {
        return Err("expected a nonempty matrix of matching width without infinities");
    }
    Ok(())
}

// Type 2 sample quantile: take the first order statistic whose cumulative
// mass reaches the requested rank. Average neighbors at a jump boundary.
// `zeros` counts unmaterialized values preceding all the sorted entries.
pub(crate) fn landmark(values: &[f64], zeros: usize, f: f64) -> f64 {
    let n = zeros + values.len();
    if n == 0 {
        return f64::NAN;
    }
    let at = |i: usize| if i < zeros { 0. } else { values[i - zeros] };
    let t = f * n as f64;
    let j = (t as usize).min(n - 1);
    if t.fract() == 0. && t > 0. && t < n as f64 {
        at(j - 1).midpoint(at(j))
    } else {
        at(j)
    }
}

pub(super) fn weighted_cdf(col: ArrayView1<'_, f64>, w: &Vector) -> Vec<(f64, f64)> {
    let mut pairs: Vec<_> = col
        .iter()
        .copied()
        .zip(w.iter().copied())
        .filter(|(v, m)| !v.is_nan() && *m > 0.)
        .collect();
    sort_cdf(&mut pairs);
    pairs
}

pub(crate) fn sort_cdf(pairs: &mut [(f64, f64)]) {
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut mass = 0.;
    for (_, v) in pairs {
        mass += *v;
        *v = mass;
    }
}

pub(crate) fn weighted(values: &[(f64, f64)], f: f64, average: bool) -> f64 {
    let Some(&(_, mass)) = values.last() else {
        return f64::NAN;
    };
    let t = f * mass;
    let i = values
        .partition_point(|&(_, w)| w < t)
        .min(values.len() - 1);
    let (v, w) = values[i];
    if average && w - t <= f64::EPSILON && i + 1 < values.len() {
        v.midpoint(values[i + 1].0)
    } else {
        v
    }
}

// All dense columns see the same resampled rows. Weights are used only
// once, either for the draws here or for the exact empirical CDF.
pub(super) fn sample(
    n: usize,
    limit: Option<usize>,
    weights: Option<&Vector>,
    rng: &mut Mt19937,
) -> Result<Option<Vec<usize>>> {
    sample_weight::check(weights, n, Rules::FINITE_MASS)?;
    let Some(m) = limit.filter(|&m| m < n) else {
        return Ok(None);
    };
    if m == 0 {
        return Err("subsample size must be positive");
    }
    resample(n, m, weights.map(|w| w.to_vec()), rng).map(Some)
}

// Draw from a validated training partition with replacement. As in
// RandomState.choice, omitted weights draw bounded integers; explicit
// weights (even all ones) draw uniforms against a normalized CDF.
pub(crate) fn resample(
    n: usize,
    m: usize,
    weights: Option<Vec<f64>>,
    rng: &mut Mt19937,
) -> Result<Vec<usize>> {
    let Some(mut cdf) = weights else {
        return Ok((0..m).map(|_| rng.interval(n - 1)).collect());
    };
    let [total] = column_sums((&cdf[..]).into(), |v| [v]);
    if !total.is_finite() || total <= 0. {
        return Err("expected positive finite resampling mass");
    }
    let mut mass = 0.;
    for v in &mut cdf {
        mass += *v / total;
        *v = mass;
    }
    for v in &mut cdf {
        *v /= mass;
    }
    Ok((0..m)
        .map(|_| {
            let t = rng.uniform();
            cdf.partition_point(|&v| v <= t)
        })
        .collect())
}

impl QuantileTransformer {
    pub fn new(n_quantiles: usize) -> Self {
        Self {
            n_quantiles,
            ..Default::default()
        }
    }

    pub fn fit<'a>(&self, x: impl Into<Features<'a>>) -> Result<QuantileMap> {
        self.learn(x.into(), None)
    }

    pub fn fit_with_sample_weight(&self, x: &Matrix, weights: &Vector) -> Result<QuantileMap> {
        self.learn(x.into(), Some(weights))
    }

    fn learn(&self, x: Features<'_>, weights: Option<&Vector>) -> Result<QuantileMap> {
        let (n, p) = x.shape();
        let k = self.n_quantiles;
        if p == 0
            || k == 0
            || self.subsample.is_some_and(|m| k > m)
            || k > (isize::MAX as usize / 8) / p
        {
            return Err("invalid quantile count or subsample size");
        }
        match x {
            Features::Dense(a) => dense(a, p)?,
            Features::Sparse(_) => x.validate(|&v| self.ignore_implicit_zeros || v >= 0.)?,
        }
        let step = 1. / k.saturating_sub(1).max(1) as f64;
        let references = Vector::from_shape_fn(k, |i| {
            if k > 1 && i + 1 == k {
                1.
            } else {
                i as f64 * step
            }
        });
        // Match percentile-rank arithmetic at exact jump boundaries.
        let fractions = references.mapv(|v| v * 100. / 100.);
        let mut columns = Matrix::zeros((p, k));
        let mut rng = Mt19937::new(self.seed);
        match x {
            Features::Dense(a) => {
                let ids = sample(n, self.subsample, weights, &mut rng)?;
                columns
                    .axis_iter_mut(Axis(0))
                    .into_par_iter()
                    .enumerate()
                    .for_each(|(j, mut dst)| {
                        let col = a.column(j);
                        if let Some(w) = weights.filter(|_| ids.is_none()) {
                            let pairs = weighted_cdf(col, w);
                            for (out, &f) in dst.iter_mut().zip(&fractions) {
                                *out = weighted(&pairs, f, true);
                            }
                        } else {
                            let mut values: Vec<_> = match &ids {
                                Some(ids) => ids.iter().map(|&i| col[i]).collect(),
                                None => col.to_vec(),
                            };
                            values.retain(|v| !v.is_nan());
                            values.sort_unstable_by(f64::total_cmp);
                            for (out, &f) in dst.iter_mut().zip(&fractions) {
                                *out = landmark(&values, 0, f);
                            }
                        }
                    });
            }
            Features::Sparse(a) => {
                let transposed = a.transpose();
                let mut values = Vec::new();
                for (j, mut dst) in columns.rows_mut().into_iter().enumerate() {
                    values.clear();
                    values.extend(transposed.row(j).map(|(_, v)| v));
                    let mut total = if self.ignore_implicit_zeros {
                        values.len()
                    } else {
                        n
                    };
                    if let Some(m) = self.subsample.filter(|&m| m < values.len()) {
                        let count = ((m as u128 * values.len() as u128) / total as u128) as usize;
                        values = rng
                            .permutation(values.len())
                            .into_iter()
                            .take(count)
                            .map(|i| values[i])
                            .collect();
                        total = m;
                    }
                    if total == 0 {
                        continue;
                    }
                    values.sort_unstable_by(f64::total_cmp);
                    for (out, &f) in dst.iter_mut().zip(&fractions) {
                        *out = landmark(&values, total - values.len(), f);
                    }
                }
            }
        }
        Ok(QuantileMap {
            references,
            quantiles: columns.reversed_axes(),
            normal: self.output_distribution == QuantileOutput::Normal,
            ignore_implicit_zeros: self.ignore_implicit_zeros,
        })
    }
}

// Interpolate between distinct neighbors; a repeated landmark maps to
// the midpoint of its reference interval.
fn interpolate(x: f64, from: &[f64], to: &[f64]) -> f64 {
    let i = from.partition_point(|&v| v < x);
    if i == 0 {
        return to[0];
    }
    if i == from.len() {
        return to[i - 1];
    }
    if from[i] == x {
        let end = from.partition_point(|&v| v <= x);
        return to[i].midpoint(to[end - 1]);
    }
    let (a, b) = (from[i - 1], from[i]);
    let fraction = if (b - a).is_finite() {
        (x - a) / (b - a)
    } else {
        (0.5 * x - 0.5 * a) / (0.5 * b - 0.5 * a)
    };
    (1. - fraction) * to[i - 1] + fraction * to[i]
}

impl QuantileMap {
    pub fn quantiles(&self) -> &Matrix {
        &self.quantiles
    }
    pub fn references(&self) -> &Vector {
        &self.references
    }

    fn map(&self, j: usize, mut v: f64, inverse: bool) -> f64 {
        const EPS: f64 = 1e-7;
        const CLIP: f64 = EPS - f64::EPSILON;
        let col = self.quantiles.column(j);
        let values = col.as_slice().unwrap();
        if v.is_nan() || values[0].is_nan() {
            return f64::NAN;
        }
        let ranks = self.references.as_slice().unwrap();
        let (from, to) = if inverse {
            (ranks, values)
        } else {
            (values, ranks)
        };
        if self.normal && inverse {
            v = Normal::standard().cdf(v);
        }
        let last = from.len() - 1;
        let y = if v <= from[0] || (self.normal && v - EPS < from[0]) {
            to[0]
        } else if self.normal && !inverse && v + EPS > from[last] {
            1.
        } else if v >= from[last] || (self.normal && v + EPS > from[last]) {
            to[last]
        } else {
            interpolate(v, from, to)
        };
        if self.normal && !inverse {
            Normal::standard().inverse_cdf(y.clamp(CLIP, 1. - CLIP))
        } else {
            y
        }
    }

    fn apply(&self, x: &Matrix, inverse: bool) -> Result<Matrix> {
        dense(x, self.quantiles.ncols())?;
        let mut out = x.clone();
        out.axis_iter_mut(Axis(0))
            .into_par_iter()
            .with_min_len(128)
            .for_each(|mut row| {
                for (j, v) in row.iter_mut().enumerate() {
                    *v = self.map(j, *v, inverse);
                }
            });
        Ok(out)
    }

    fn sparse(&self, x: &CsrMatrix, inverse: bool) -> Result<CsrMatrix> {
        if x.shape().1 != self.quantiles.ncols() {
            return Err("feature count mismatch");
        }
        let mut out = x.clone();
        for i in 0..x.shape().0 {
            let (indices, values) = out.row_mut(i);
            for (&j, v) in indices.iter().zip(values) {
                if !inverse && !self.ignore_implicit_zeros && *v < 0. {
                    return Err("negative CSR values require ignoring implicit zeros");
                }
                *v = self.map(j, *v, inverse);
                if !v.is_finite() {
                    return Err("missing quantile for stored value");
                }
            }
        }
        Ok(out)
    }

    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        self.apply(x, false)
    }
    pub fn inverse_transform(&self, x: &Matrix) -> Result<Matrix> {
        self.apply(x, true)
    }
    /// Only stored entries are transformed; implicit zeros stay implicit.
    pub fn transform_sparse(&self, x: &CsrMatrix) -> Result<CsrMatrix> {
        self.sparse(x, false)
    }
    pub fn inverse_transform_sparse(&self, x: &CsrMatrix) -> Result<CsrMatrix> {
        self.sparse(x, true)
    }
}
