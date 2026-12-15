//! Numeric cut estimation and feature-major byte storage.
use crate::{Matrix, Result, Vector, mt19937::Mt19937, preprocessing::quantiles};

pub(super) const MISSING: u8 = u8::MAX;
const SAMPLE_LIMIT: usize = 200_000;
// Keep +infinity available as the tree's observed-vs-missing sentinel.
const MAX_CUT: f64 = 1e300;

fn percentile(values: &[f64], q: f64) -> f64 {
    // Called only with more distinct values than bins, so the requested
    // rank always has two neighbors. NumPy interpolates from the upper
    // neighbor even at a non-integer rank (zero times infinity is NaN).
    let rank = q * values.len() as f64;
    let j = rank as usize;
    let (a, b) = (values[j - 1], values[j]);
    if a.is_infinite() || b.is_infinite() {
        let fraction = if rank.fract() == 0. { 0.5 } else { 0. };
        return b - (b - a) * fraction;
    }
    quantiles::landmark(values, 0, q)
}

fn thresholds<T>(
    sorted: &[T],
    limit: usize,
    value: impl Fn(&T) -> f64,
    percentile: impl Fn(f64) -> f64,
) -> Vec<f64> {
    let mut cuts = Vec::new();
    for pair in sorted.windows(2) {
        let (lo, hi) = (value(&pair[0]), value(&pair[1]));
        if lo == hi {
            continue;
        }
        if cuts.len() == limit - 1 {
            // More distinct values than bins. Preserve linspace's order
            // of operations: one ULP can turn a jump into an interior rank.
            let step = 100. / limit as f64;
            cuts.clear();
            cuts.extend(
                (1..limit)
                    .map(|j| percentile(j as f64 * step / 100.))
                    .filter(|v| !v.is_nan()),
            );
            cuts.dedup();
            break;
        }
        // Adjacent floats still have to fall on opposite sides of <=.
        let mid = lo.midpoint(hi);
        if !mid.is_nan() {
            cuts.push(if mid == hi && hi.is_finite() { lo } else { mid });
        }
    }
    // Match the reference order: deduplicate first, then clip.
    for cut in &mut cuts {
        *cut = cut.min(MAX_CUT);
    }
    cuts
}

pub(super) struct Bins {
    pub thresholds: Vec<Vec<f64>>,
    // Original row indices, so derivatives need no second copy of X.
    pub columns: Vec<Vec<u8>>,
}

impl Bins {
    pub fn fit(
        x: &Matrix,
        weights: Option<&Vector>,
        rows: &[usize],
        limit: usize,
        seed: u32,
    ) -> Result<Self> {
        // Apply weights exactly once when learning cuts: as frequencies
        // in one shared draw, or as masses in each column's exact CDF.
        let mut sample;
        let (fit_rows, weights) = if rows.len() > SAMPLE_LIMIT {
            let mass = weights.map(|w| rows.iter().map(|&i| w[i]).collect());
            sample = quantiles::resample(rows.len(), SAMPLE_LIMIT, mass, &mut Mt19937::new(seed))?;
            for id in &mut sample {
                *id = rows[*id];
            }
            (&sample[..], None)
        } else {
            (rows, weights)
        };
        let mut values = Vec::with_capacity(if weights.is_none() { fit_rows.len() } else { 0 });
        let mut pairs = Vec::with_capacity(if weights.is_some() { fit_rows.len() } else { 0 });
        let mut edges = Vec::with_capacity(x.ncols());
        let mut columns = Vec::with_capacity(x.ncols());
        for col in x.columns() {
            let cuts = if let Some(w) = weights {
                pairs.clear();
                pairs.extend(fit_rows.iter().filter_map(|&i| {
                    let v = col[i];
                    (!v.is_nan() && w[i] > 0.).then_some((v, w[i]))
                }));
                quantiles::sort_cdf(&mut pairs);
                thresholds(
                    &pairs,
                    limit,
                    |p| p.0,
                    |q| quantiles::weighted(&pairs, q, true),
                )
            } else {
                values.clear();
                values.extend(fit_rows.iter().map(|&i| col[i]).filter(|v| !v.is_nan()));
                values.sort_unstable_by(f64::total_cmp);
                thresholds(&values, limit, |&v| v, |q| percentile(&values, q))
            };
            // Growth counts every row, including those with zero mass.
            let mut bins = vec![MISSING; x.nrows()];
            for &i in rows {
                let v = col[i];
                if !v.is_nan() {
                    bins[i] = cuts.partition_point(|&c| c < v) as u8;
                }
            }
            edges.push(cuts);
            columns.push(bins);
        }
        Ok(Self {
            thresholds: edges,
            columns,
        })
    }
}
