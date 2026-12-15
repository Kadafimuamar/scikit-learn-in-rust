//! An experimental, community-driven Rust library for studying machine learning
//! algorithms. Developed with AI assistance to support scientific learning,
//! exploration, and collaboration.
//!
//! Explore the [interactive playbook](https://dmoliveira.github.io/scikit-learn-in-rust/)
//! or try a fitted model on your own data:
//! ```
//! use sklearn_rust::{array, linear_model::Ridge};
//! let x = array![[0.], [1.], [2.]];
//! let fit = Ridge::new(0.5).fit(&x, &array![1., 3., 5.])?;
//! assert!((fit.predict(&array![[3.]])?[0] - 6.2).abs() < 1e-10);
//! # Ok::<_, sklearn_rust::Error>(())
//! ```

pub use ndarray::{Array1, Array2, Axis, array};
pub type Matrix = Array2<f64>;
pub type Vector = Array1<f64>;
pub type Labels = Array1<usize>;
pub type Error = &'static str;
pub type Result<T> = std::result::Result<T, Error>;

pub mod calibration;
pub mod cluster;
pub mod compose;
pub mod covariance;
pub mod cross_decomposition;
pub mod csr;
pub mod decomposition;
pub mod discriminant_analysis;
pub mod dummy;
pub mod ensemble;
pub mod feature_extraction;
pub mod feature_selection;
pub mod frozen;
pub mod gaussian_process;
pub mod impute;
pub mod isotonic;
pub mod kernel_approximation;
pub mod kernel_ridge;
mod lbfgs;
pub mod linear_model;
mod logit;
pub mod manifold;
pub mod metrics;
pub mod mixture;
pub mod model_selection;
mod mt19937;
pub mod multiclass;
pub mod multioutput;
pub mod naive_bayes;
pub mod neighbors;
pub mod neural_network;
mod parallel;
pub mod pipeline;
pub mod preprocessing;
pub mod random_projection;
mod sample_weight;
pub mod semi_supervised;
pub mod svm;
pub mod tree;
pub mod workflow;

#[cfg(feature = "full")]
mod catalog;
#[cfg(feature = "full")]
pub use catalog::*;

// Check packed values in blocks so the inner loop can compare several
// values at a time. Only the block boundary needs a short-circuit branch.
fn finite_matrix(x: ndarray::ArrayView2<'_, f64>) -> bool {
    if let Some(values) = x.as_slice_memory_order() {
        values
            .chunks(256)
            .all(|block| block.iter().fold(true, |ok, v| ok & v.is_finite()))
    } else {
        x.iter().all(|v| v.is_finite())
    }
}

fn check(x: &Matrix, width: usize) -> Result<()> {
    if x.is_empty() || x.ncols() != width {
        return Err("expected non-empty X with matching feature count");
    }
    if !finite_matrix(x.view()) {
        return Err("X must be finite");
    }
    Ok(())
}

fn supervised(x: &Matrix, y: &Vector) -> Result<()> {
    check(x, x.ncols())?;
    if x.nrows() != y.len() || y.iter().any(|v| !v.is_finite()) {
        return Err("expected one finite target per sample");
    }
    Ok(())
}

fn distance2(a: ndarray::ArrayView1<f64>, b: ndarray::ArrayView1<f64>) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum()
}

fn euclidean(a: ndarray::ArrayView1<f64>, b: ndarray::ArrayView1<f64>) -> f64 {
    let squared = distance2(a, b);
    if squared.is_normal() {
        squared.sqrt()
    } else {
        // Squaring can overflow or erase a small nonzero separation.
        a.iter()
            .zip(b)
            .fold(0.0_f64, |norm, (x, y)| norm.hypot(x - y))
    }
}

fn classes(x: &Matrix, y: &Labels) -> Result<Vec<usize>> {
    check(x, x.ncols())?;
    if x.nrows() != y.len() {
        return Err("expected one label per sample");
    }
    let mut labels = y.to_vec();
    labels.sort_unstable();
    labels.dedup();
    Ok(labels)
}

fn argmax(scores: ndarray::ArrayView1<f64>) -> usize {
    (1..scores.len()).fold(0, |best, j| if scores[j] > scores[best] { j } else { best })
}

// Contiguous K-fold validation. Remainder rows go to the first few folds.
fn validation_range(n: usize, count: usize, fold: usize) -> std::ops::Range<usize> {
    debug_assert!(fold < count && count <= n);
    let start = fold * (n / count) + fold.min(n % count);
    start..start + n / count + usize::from(fold < n % count)
}

// Distribute the sorted class blocks round-robin, then take a contiguous
// slice of each class in original row order. First appearance determines
// the class order, so renaming a label never changes the split.
fn stratified_folds(y: &Labels, count: usize) -> Result<Vec<Vec<usize>>> {
    let ids = stratified_ids(y, count, None, true)?;
    let mut folds = vec![Vec::new(); count];
    for (i, &id) in ids.iter().enumerate() {
        folds[id].push(i);
    }
    Ok(folds)
}

fn stratified_ids(
    y: &Labels,
    count: usize,
    mut shuffle: Option<&mut mt19937::Mt19937>,
    require_two: bool,
) -> Result<Labels> {
    if !(2..=y.len()).contains(&count) {
        return Err("require 2 <= folds <= n_samples");
    }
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

fn folds(n: usize, count: usize) -> Result<Vec<(Vec<usize>, Vec<usize>)>> {
    if count < 2 || count > n {
        return Err("require 2 <= folds <= n_samples");
    }
    Ok((0..count)
        .map(|f| (0..n).partition(|&i| i % count != f))
        .collect())
}
