#![cfg(feature = "reference")]

//! Compare six fitted rules on the same count data. Training and query
//! matrices each have a dense and a CSR representation.
use anyhow::{Error, Result, ensure};
use numpy::ToPyArray;
use pyo3::{prelude::*, types::PyDict};
use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{
    Labels, Matrix, Vector, array,
    csr::Features,
    feature_selection::{
        GenericUnivariateSelect, SelectFdr, SelectFpr, SelectFwe, SelectKBest, SelectPercentile,
        Selected, chi2,
    },
};

fn counts(rows: usize, seed: u64) -> (Matrix, Labels) {
    let mut rng = StdRng::seed_from_u64(seed);
    let labels = Labels::from_shape_fn(rows, |i| [2, 7, 11][i % 3]);
    let x = Matrix::from_shape_fn((rows, 37), |(i, j)| {
        let extra = if j < 9 && i % 3 == j % 3 { 9 - j } else { 0 };
        if rng.random_range(0..100) < 4 + extra {
            rng.random_range(1..=3) as f64
        } else {
            0.
        }
    });
    (x, labels)
}

fn compare(
    name: &str,
    fit: impl Fn(Features<'_>, &Labels) -> sklearn_rust::Result<Selected>,
) -> Result<()> {
    let (train, y) = counts(4_097, 912);
    let (test, _) = counts(5_003, 913);
    let sparse = Features::from(&train).to_csr().map_err(Error::msg)?;
    let queries = Features::from(&test).to_csr().map_err(Error::msg)?;
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let selection = py.import("sklearn.feature_selection")?;
        let options = PyDict::new(py);
        match name {
            "GenericUnivariateSelect" => {
                options.set_item("mode", "k_best")?;
                options.set_item("param", 7)?;
            }
            "SelectKBest" => options.set_item("k", 5)?,
            "SelectPercentile" => options.set_item("percentile", 20)?,
            _ => options.set_item("alpha", 0.05)?,
        }
        let csr = py.import("scipy.sparse")?.getattr("csr_matrix")?;
        let checks = py.import("numpy.testing")?;
        let equal = checks.getattr("assert_array_equal")?;
        let tolerance = PyDict::new(py);
        tolerance.set_item("rtol", 1e-11)?;
        tolerance.set_item("atol", 1e-13)?;
        for x in [Features::from(&train), Features::from(&sparse)] {
            let model = fit(x, &y).map_err(Error::msg)?;
            ensure!(!model.indices.is_empty() && model.indices.len() < train.ncols());
            let input = match x {
                Features::Dense(_) => train.to_pyarray(py).into_any(),
                Features::Sparse(_) => csr.call1((train.to_pyarray(py),))?,
            };
            let reference = selection
                .getattr(name)?
                .call((selection.getattr("chi2")?,), Some(&options))?;
            reference.call_method1("fit", (input, y.to_pyarray(py)))?;
            for (key, actual) in [("scores_", &model.scores), ("pvalues_", &model.pvalues)] {
                checks.call_method(
                    "assert_allclose",
                    (actual.to_pyarray(py), reference.getattr(key)?),
                    Some(&tolerance),
                )?;
            }
            equal.call1((
                &model.indices,
                reference.call_method1("get_support", (true,))?,
            ))?;
            let projected = model.transform(&test).map_err(Error::msg)?;
            let expected = reference.call_method1("transform", (test.to_pyarray(py),))?;
            equal.call1((projected.to_pyarray(py), &expected))?;
            let restored = model.inverse_transform(&projected).map_err(Error::msg)?;
            equal.call1((
                restored.to_pyarray(py),
                reference.call_method1("inverse_transform", (&expected,))?,
            ))?;
            let compressed = model.transform_sparse(&queries).map_err(Error::msg)?;
            let projected_csr =
                reference.call_method1("transform", (csr.call1((test.to_pyarray(py),))?,))?;
            equal.call1((
                compressed.to_dense().to_pyarray(py),
                projected_csr.call_method0("toarray")?,
            ))?;
            let decoded = model
                .inverse_transform_sparse(&compressed)
                .map_err(Error::msg)?;
            equal.call1((
                decoded.to_dense().to_pyarray(py),
                reference
                    .call_method1("inverse_transform", (&projected_csr,))?
                    .call_method0("toarray")?,
            ))?;
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn generic_k_best_count_features() -> Result<()> {
    compare("GenericUnivariateSelect", |x, y| {
        GenericUnivariateSelect::KBest(7).fit(x, y, chi2)
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn top_five_count_features() -> Result<()> {
    compare("SelectKBest", |x, y| SelectKBest(5).fit(x, y, chi2))
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn top_fifth_count_features() -> Result<()> {
    compare("SelectPercentile", |x, y| {
        SelectPercentile(20.).fit(x, y, chi2)
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn unadjusted_count_features() -> Result<()> {
    compare("SelectFpr", |x, y| SelectFpr(0.05).fit(x, y, chi2))
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn step_up_count_features() -> Result<()> {
    compare("SelectFdr", |x, y| SelectFdr(0.05).fit(x, y, chi2))
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn bonferroni_count_features() -> Result<()> {
    compare("SelectFwe", |x, y| SelectFwe(0.05).fit(x, y, chi2))
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn step_up_includes_exact_ties_but_excludes_the_next_float() -> Result<()> {
    let alpha = 0.05_f64;
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let select = py
            .import("sklearn.feature_selection")?
            .getattr("SelectFdr")?;
        // Isolate the mask rule: supply identical, already computed statistics
        // so different chi-square implementations cannot move a boundary.
        let compare = |alpha: f64, p: Vector| -> Result<()> {
            let options = PyDict::new(py);
            options.set_item("alpha", alpha)?;
            let reference = select.call((), Some(&options))?;
            let scores = Vector::ones(p.len());
            reference.setattr("scores_", scores.to_pyarray(py))?;
            reference.setattr("pvalues_", p.to_pyarray(py))?;
            let model = GenericUnivariateSelect::Fdr(alpha)
                .select(scores, p)
                .map_err(Error::msg)?;
            let expected: Vec<usize> = reference
                .call_method1("get_support", (true,))?
                .call_method0("tolist")?
                .extract()?;
            assert_eq!(
                model.indices, expected,
                "alpha={alpha}, p={}",
                model.pvalues
            );
            Ok(())
        };
        for last in [alpha.next_down(), alpha, alpha.next_up()] {
            compare(alpha, array![0.01, 0.02, last])?;
        }
        compare(alpha, array![0.02, f64::NAN, 0.02, 0.04])?;
        compare(0., array![f64::NAN, -0., 0., 1.])?;
        compare(1., array![1., 0.9, 0.9, 0.9])?;
        compare(0.5, Vector::from_elem(3, f64::NAN))?;
        // Each tightening initially eliminates only one candidate.
        compare(
            0.5,
            Vector::from_shape_fn(128, |j| {
                let rank = 1 + (j * 37) % 128;
                if rank < 10 {
                    0.
                } else {
                    (rank as f64 + 0.5) / 256.
                }
            }),
        )?;
        // Exercise rounding on either side of an interior rank, with a
        // family size that is not a power of two and late undefined tests.
        for width in [7, 31, 127, 1025] {
            let rank = width / 2;
            let cut = (alpha / width as f64) * rank as f64;
            for value in [cut.next_down(), cut, cut.next_up()] {
                let mut p = Vector::from_elem(width, f64::NAN);
                for j in 0..rank {
                    p[j * 2] = value;
                }
                compare(alpha, p)?;
            }
        }
        Ok(())
    })
}
