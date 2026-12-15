use sklearn_rust::{
    Axis, Labels, Matrix, Result, Vector, array,
    csr::Features,
    linear_model::{
        AlphaGrid, LassoCV, LogisticRegression, LogisticRegressionCV, LogisticScore, PathOptions,
        RidgeCV,
    },
    model_selection::{Split, time_series_split},
};

#[test]
fn gap_and_future_rows_change_the_full_refit_but_not_the_window() -> Result<()> {
    let times: Vec<_> = (0..12).map(f64::from).collect();
    let splits = time_series_split(&times, 2, 1)?;
    let x = Matrix::from_shape_fn((12, 2), |(i, j)| (i % (j + 3)) as f64);
    let y = Vector::from_shape_fn(12, |i| 1. + 2. * x[[i, 0]] - x[[i, 1]]);
    let cfg = LassoCV {
        options: PathOptions {
            alphas: AlphaGrid::Fixed(vec![0.5, 0.05]),
            ..Default::default()
        },
        ..Default::default()
    };
    let mut changed = y.clone();
    changed[3] += 500.; // gap
    changed[11] -= 200.; // after the first test
    let sparse = Features::from(&x).to_csr()?;
    for design in [Features::from(&x), Features::from(&sparse)] {
        let a = cfg.fit_with_splits(design, &y, &splits[..1], None)?;
        let b = cfg.fit_with_splits(design, &changed, &splits, None)?;
        assert_eq!(a.paths[0].mse.dim(), (2, 1));
        assert_eq!(a.paths[0].mse.column(0), b.paths[0].mse.column(0));
        assert_ne!(a.coef, b.coef);
    }
    Ok(())
}

#[test]
fn ordered_window_crosses_parallel_logit_shards() -> Result<()> {
    let x = Matrix::from_shape_fn((10_031, 5), |(i, j)| ((1 + i * (j + 2)) as f64).sin());
    let y = Labels::from_shape_fn(x.nrows(), |i| {
        usize::from(x[[i, 1]] + (i as f64).cos() > 0.2)
    });
    let train: Vec<_> = (0..9_500).rev().step_by(2).collect();
    let test: Vec<_> = (9_700..x.nrows()).rev().collect();
    let independent = LogisticRegression::new()
        .with_alpha(3.)
        .with_tol(1e-9)
        .fit(&x.select(Axis(0), &train), &y.select(Axis(0), &train))?;
    let score = independent.score(
        &x.select(Axis(0), &test),
        &y.select(Axis(0), &test),
        None,
        LogisticScore::NegLogLoss,
    )?;
    let cfg = LogisticRegressionCV {
        alphas: vec![3.],
        refit: false,
        scoring: LogisticScore::NegLogLoss,
        tol: 1e-9,
        ..Default::default()
    };
    let model = cfg.fit_with_splits(&x, &y, &[Split { train, test }], None)?;
    assert_eq!(model.weight_matrix(), independent.weight_matrix());
    assert_eq!(model.intercept_vec(), independent.intercept_vec());
    assert!((model.scores[[0, 0, 0]] - score).abs() < 1e-14);
    Ok(())
}

#[test]
fn explicit_ridge_reuses_holdouts_but_rejects_leaks_and_deleted_errors() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.], [4.]];
    let y = array![0., 1., 2., 3., 4.];
    let mut cfg = RidgeCV::new([0., 1.]);
    let split = Split {
        train: vec![4, 0],
        test: vec![1, 2],
    };
    let repeated = vec![split.clone(); 7];
    let fit = cfg.fit_with_splits(&x, &y, &repeated, None)?;
    assert_eq!(fit.alpha[0], 0.);
    assert!((fit.best_score[0] - 1.).abs() < 1e-12);
    assert!(cfg.fit_with_splits(&x, &y, &[], None).is_err());
    for test in [vec![], vec![2], vec![1, 1], vec![4, 3], vec![1, usize::MAX]] {
        let bad = Split {
            test,
            ..split.clone()
        };
        assert!(
            cfg.fit_with_splits(&x, &y, &[split.clone(), bad], None)
                .is_err()
        );
    }
    cfg.store_cv_results = true;
    assert!(cfg.fit_with_splits(&x, &y, &repeated, None).is_err());
    Ok(())
}
