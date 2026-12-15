#![cfg(feature = "reference")]

use anyhow::{Result, anyhow};
use numpy::IntoPyArray;
use pyo3::{
    prelude::*,
    types::{PyDict, PyList},
};
use sklearn_rust::{
    Matrix, Vector, array,
    compose::{Column, ColumnTransformer, MixedData, Output},
    csr::Features,
    impute::Strategy,
    linear_model::{AlphaGrid, LassoCV, PathOptions, Ridge},
    model_selection::{Direction, GridSearchCV, Split, group_k_fold, time_series_split},
    pipeline::Pipeline,
    preprocessing::DropCategory,
};

fn native_columns() -> ColumnTransformer {
    ColumnTransformer::new(
        vec![
            Column::Numerical {
                columns: vec![0],
                impute: Some(Strategy::Mean),
                scale: true,
            },
            Column::Categorical {
                columns: vec![0],
                drop: DropCategory::None,
                ignore_unknown: true,
            },
        ],
        Output::Dense,
    )
}

fn reference_pipeline<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
    let preprocessing = py.import("sklearn.preprocessing")?;
    let numeric_steps = vec![
        (
            "impute",
            py.import("sklearn.impute")?
                .getattr("SimpleImputer")?
                .call0()?,
        ),
        ("scale", preprocessing.getattr("StandardScaler")?.call0()?),
    ];
    let pipeline_class = py.import("sklearn.pipeline")?.getattr("Pipeline")?;
    let numeric = pipeline_class.call1((numeric_steps,))?;
    let encoder_args = PyDict::new(py);
    encoder_args.set_item("handle_unknown", "ignore")?;
    encoder_args.set_item("sparse_output", false)?;
    let encoder = preprocessing
        .getattr("OneHotEncoder")?
        .call((), Some(&encoder_args))?;
    let branches = vec![("num", numeric, vec![0]), ("cat", encoder, vec![1])];
    let columns = py
        .import("sklearn.compose")?
        .getattr("ColumnTransformer")?
        .call1((branches,))?;
    let ridge = py
        .import("sklearn.linear_model")?
        .getattr("Ridge")?
        .call0()?;
    pipeline_class.call1((vec![("columns", columns), ("ridge", ridge)],))
}

fn reference_data<'py>(py: Python<'py>, rows: &[(f64, &str)]) -> PyResult<Bound<'py, PyAny>> {
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", "object")?;
    let rows = PyList::new(py, rows.iter().copied())?;
    py.import("numpy")?
        .getattr("array")?
        .call((rows,), Some(&kwargs))
}

fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= 1e-9 * (1. + b.abs()),
            "index {index}: native {a}, sklearn {b}"
        );
    }
}

fn native<T>(result: sklearn_rust::Result<T>) -> Result<T> {
    result.map_err(|e| anyhow!(e))
}

#[test]
#[ignore = "requires the benchmark reference Python environment"]
fn weighted_sparse_paths_match_grouped_and_gapped_windows() -> Result<()> {
    use rand::{Rng, SeedableRng, rngs::StdRng};
    let mut rng = StdRng::seed_from_u64(156);
    let mut features = |n| {
        Matrix::from_shape_fn((n, 8), |_| {
            let v = rng.random_range(-1_f64..1.);
            if v.abs() < 0.65 { 0. } else { v }
        })
    };
    let n = 16_387;
    let x = features(n);
    let query = features(513);
    let csr = native(Features::from(&x).to_csr())?;
    let y = Vector::from_shape_fn(n, |i| {
        x[[i, 2]] - 0.4 * x[[i, 6]] + rng.random_range(-0.3..0.3)
    });
    let w = Vector::from_shape_fn(n, |i| (i % 7) as f64);
    let times: Vec<_> = (0..n).map(|i| i as f64).collect();
    let groups: Vec<_> = (0..n).map(|i| i / 29).collect();
    let alphas = vec![0.1, 0.03, 0.005];
    let cfg = LassoCV {
        options: PathOptions {
            alphas: AlphaGrid::Fixed(alphas.clone()),
            tol: 1e-11,
            ..Default::default()
        },
        ..Default::default()
    };
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let inputs = (x.into_pyarray(py), y.clone().into_pyarray(py));
        let query_py = query.clone().into_pyarray(py);
        let fit_args = PyDict::new(py);
        fit_args.set_item("sample_weight", w.clone().into_pyarray(py))?;
        for splits in [
            native(group_k_fold(&groups, 4, 7))?,
            native(time_series_split(&times, 3, 37))?,
        ] {
            let fit = native(cfg.fit_with_splits(&csr, &y, &splits, Some(&w)))?;
            let cv: Vec<_> = splits
                .into_iter()
                .map(|s| (s.train.into_pyarray(py), s.test.into_pyarray(py)))
                .collect();
            let kwargs = PyDict::new(py);
            kwargs.set_item("cv", cv)?;
            kwargs.set_item("alphas", &alphas)?;
            kwargs.set_item("tol", cfg.options.tol)?;
            let reference = py
                .import("sklearn.linear_model")?
                .getattr("LassoCV")?
                .call((), Some(&kwargs))?
                .call_method("fit", (&inputs.0, &inputs.1), Some(&fit_args))?;
            let mse: Vec<f64> = reference
                .getattr("mse_path_")?
                .call_method0("ravel")?
                .extract()?;
            let predictions: Vec<f64> =
                reference.call_method1("predict", (&query_py,))?.extract()?;
            assert_eq!(fit.alpha, reference.getattr("alpha_")?.extract::<f64>()?);
            close(fit.paths[0].mse.as_slice().unwrap(), &mse);
            close(&native(fit.predict(&query))?.to_vec(), &predictions);
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the benchmark reference Python environment"]
fn mixed_columns_and_pipeline_match_sklearn() -> Result<()> {
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let train = MixedData {
            numerical: array![[1.], [3.], [f64::NAN], [7.]],
            categorical: array![["b"], ["a"], ["b"], ["a"]],
        };
        let test = MixedData {
            numerical: array![[f64::NAN], [10.]],
            categorical: array![["new"], ["a"]],
        };
        let y = array![1., 4., 2., 8.];
        let reference_train =
            reference_data(py, &[(1., "b"), (3., "a"), (f64::NAN, "b"), (7., "a")])?;
        let reference_test = reference_data(py, &[(f64::NAN, "new"), (10., "a")])?;
        let reference = reference_pipeline(py)?;
        reference.call_method1("fit", (&reference_train, y.clone().into_pyarray(py)))?;
        let columns = reference.getattr("named_steps")?.get_item("columns")?;
        let fitted = native(Pipeline::new(native_columns(), Ridge::new(1.)).fit(&train, &y))?;
        for (rust, input) in [(&train, &reference_train), (&test, &reference_test)] {
            let actual = native(fitted.transformer.transform(rust))?.to_dense();
            let expected: Vec<Vec<f64>> = columns
                .call_method1("transform", (input,))?
                .call_method0("tolist")?
                .extract()?;
            assert_eq!(actual.nrows(), expected.len());
            for (row, expected) in actual.rows().into_iter().zip(expected) {
                close(&row.to_vec(), &expected);
            }
            let actual = native(fitted.predict(rust))?;
            let expected: Vec<f64> = reference
                .call_method1("predict", (input,))?
                .call_method0("tolist")?
                .extract()?;
            close(&actual.to_vec(), &expected);
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires the benchmark reference Python environment"]
fn mixed_grid_search_matches_sklearn() -> Result<()> {
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        let x = MixedData {
            numerical: array![[1.], [2.], [f64::NAN], [4.], [6.], [7.], [8.], [10.]],
            categorical: array![["a"], ["b"], ["a"], ["c"], ["b"], ["a"], ["c"], ["b"]],
        };
        let y = array![1., 3., 2., 5., 7., 6., 10., 9.];
        let test = MixedData {
            numerical: array![[3.], [f64::NAN], [11.]],
            categorical: array![["new"], ["a"], ["c"]],
        };
        let splits = vec![
            Split {
                train: vec![2, 3, 4, 5, 6, 7],
                test: vec![0, 1],
            },
            Split {
                train: vec![0, 1, 4, 5, 6, 7],
                test: vec![2, 3],
            },
            Split {
                train: vec![0, 1, 2, 3, 6, 7],
                test: vec![4, 5],
            },
            Split {
                train: vec![0, 1, 2, 3, 4, 5],
                test: vec![6, 7],
            },
        ];
        let alphas = [0.1, 1., 10.];
        let result = native(
            GridSearchCV::new(alphas.to_vec(), Direction::Maximize, splits.clone()).fit(
                &x,
                &y,
                |alpha, x, y| Pipeline::new(native_columns(), Ridge::new(*alpha)).fit(x, y),
                |model, x| model.predict(x),
                |y: &Vector, pred: &Vector| {
                    Ok(-y
                        .iter()
                        .zip(pred)
                        .map(|(a, b)| (a - b).powi(2))
                        .sum::<f64>()
                        / y.len() as f64)
                },
            ),
        )?;
        let kwargs = PyDict::new(py);
        let params = PyDict::new(py);
        params.set_item("ridge__alpha", alphas.to_vec())?;
        kwargs.set_item("param_grid", params)?;
        kwargs.set_item("scoring", "neg_mean_squared_error")?;
        kwargs.set_item(
            "cv",
            splits
                .iter()
                .map(|s| (s.train.clone(), s.test.clone()))
                .collect::<Vec<_>>(),
        )?;
        kwargs.set_item("n_jobs", 1)?;
        let search = py
            .import("sklearn.model_selection")?
            .getattr("GridSearchCV")?
            .call((reference_pipeline(py)?,), Some(&kwargs))?;
        let reference_train = reference_data(
            py,
            &[
                (1., "a"),
                (2., "b"),
                (f64::NAN, "a"),
                (4., "c"),
                (6., "b"),
                (7., "a"),
                (8., "c"),
                (10., "b"),
            ],
        )?;
        search.call_method1("fit", (reference_train, y.into_pyarray(py)))?;
        let cv = search.getattr("cv_results_")?;
        for fold in 0..splits.len() {
            let scores: Vec<f64> = cv
                .get_item(format!("split{fold}_test_score"))?
                .call_method0("tolist")?
                .extract()?;
            let actual: Vec<_> = result
                .candidates
                .iter()
                .map(|candidate| candidate.fold_scores[fold])
                .collect();
            close(&actual, &scores);
        }
        let expected_index: usize = search.getattr("best_index_")?.extract()?;
        assert_eq!(result.best_index, expected_index);
        let best_alpha: f64 = search
            .getattr("best_params_")?
            .get_item("ridge__alpha")?
            .extract()?;
        assert_eq!(alphas[result.best_index], best_alpha);
        let expected: Vec<f64> = search
            .call_method1(
                "predict",
                (reference_data(
                    py,
                    &[(3., "new"), (f64::NAN, "a"), (11., "c")],
                )?,),
            )?
            .call_method0("tolist")?
            .extract()?;
        close(
            &native(result.best_estimator.predict(&test))?.to_vec(),
            &expected,
        );
        Ok(())
    })
}
