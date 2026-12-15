use sklearn_rust::{
    Axis, Matrix, Result, Vector, array,
    csr::Features,
    linear_model::{
        AlphaGrid, ElasticNet, ElasticNetCV, Lasso, LassoCV, MultiTaskElasticNet,
        MultiTaskElasticNetCV, MultiTaskLasso, MultiTaskLassoCV, PathOptions,
    },
    model_selection::Split,
};

fn data() -> (Matrix, Matrix, Vector) {
    let x = Matrix::from_shape_fn((75, 12), |(i, j)| {
        if j == 1 {
            1.
        } else if (i + 3 * j) % 7 < 4 {
            0.
        } else {
            (0.113 * ((i + 2) * (j + 3)) as f64).sin() + 0.34
        }
    });
    let y = Matrix::from_shape_fn((75, 3), |(i, t)| {
        5. - t as f64 + 3. * x[[i, 5]] - 2. * x[[i, 2 * t]] + 0.03 * ((i * 7 + t) as f64).cos()
    });
    let w = Vector::from_shape_fn(75, |i| (i % 5) as f64);
    (x, y, w)
}

#[test]
fn weighted_joint_fit_keeps_small_variations_in_features_and_targets() -> Result<()> {
    use ndarray::s;
    let n = 4097;
    let mut x = Matrix::from_shape_fn((n, 4), |(i, j)| {
        if j == 2 {
            0.
        } else {
            ((i * (j + 1)) % 31) as f64 / 16.
        }
    })
    .slice_move(s![..;-1, ..;2]);
    let mut y = Matrix::from_shape_fn((n, 2), |(i, j)| {
        (3. - 5. * j as f64) * x[[i, 0]] + (i % 7) as f64 / 32.
    })
    .slice_move(s![.., ..;-1]);
    let w = Vector::from_shape_fn(n, |i| ((n - 1 - i) % 5) as f64).slice_move(s![..;-1]);
    let cfg = MultiTaskElasticNet::new().with_alpha(0.05).with_tol(1e-11);
    let expected = cfg.fit_with_sample_weight(&x, &y, &w)?;
    x += 1e12;
    y -= 1e12;
    // The first row is masked. Its extreme values must neither select the
    // origin nor enter any subtraction before scaling by zero.
    x.row_mut(0).fill(f64::MAX);
    y.row_mut(0).fill(-f64::MAX);
    x.row_mut(5).fill(0.);
    let sparse = Features::from(&x).to_csr()?;
    for input in [Features::from(&x), Features::from(&sparse)] {
        let fit = cfg.fit_with_sample_weight(input, &y, &w)?;
        assert!(fit.converged);
        assert!((&fit.coef - &expected.coef).mapv(f64::abs).sum() < 1e-11);
        assert_eq!(fit.coef.column(1), array![0., 0.]);
    }
    Ok(())
}

#[test]
fn block_threshold_depends_on_length_not_individual_coordinates() -> Result<()> {
    let x = array![[-1., 1.], [-1., -1.], [1., 1.], [1., -1.]];
    let y = x.dot(&array![[3., 4.], [0.4, -0.1]]) + array![7., 10.];
    let model = MultiTaskLasso::new().with_alpha(4.).fit(&x, &y)?;
    assert!(model.converged && model.dual_gap < 1e-12);
    assert!(
        (&model.coef - &array![[0.6, 0.], [0.8, 0.]])
            .mapv(f64::abs)
            .sum()
            < 1e-12
    );
    assert_eq!(model.intercept, array![7., 10.]);
    let independent = Lasso::new()
        .with_alpha(4.)
        .fit(&x, &y.column(0).to_owned())?;
    assert_eq!(independent.coef, array![0., 0.]);
    Ok(())
}

#[test]
fn weighted_sparse_updates_equal_replicating_rows_and_obey_group_stationarity() -> Result<()> {
    let (x, y, w) = data();
    let ids: Vec<_> = w
        .iter()
        .enumerate()
        .flat_map(|(i, &n)| std::iter::repeat_n(i, n as usize))
        .collect();
    let csr = Features::from(&x).to_csr()?;
    for ratio in [0., 0.37, 1.] {
        let cfg = MultiTaskElasticNet::new()
            .with_alpha(0.087)
            .with_l1_ratio(ratio)
            .with_tol(1e-12);
        let fit = cfg.fit_with_sample_weight(&csr, &y, &w)?;
        let dense = cfg.fit(&x.select(Axis(0), &ids), &y.select(Axis(0), &ids))?;
        assert!(fit.converged && fit.dual_gap >= 0.);
        assert!((&fit.coef - &dense.coef).mapv(f64::abs).sum() < 1e-9);
        let pred = fit.predict(&csr)?;
        assert!((&pred - dense.predict(&x)?).mapv(f64::abs).sum() < 1e-8);
        let r = (y.clone() - pred) * w.view().insert_axis(Axis(1)).to_owned() / w.sum();
        assert!(r.sum_axis(Axis(0)).mapv(f64::abs).sum() < 1e-10);
        let g = x.t().dot(&r) - fit.coef.t().to_owned() * (0.087 * (1. - ratio));
        for (j, b) in fit.coef.columns().into_iter().enumerate() {
            let len = b.dot(&b).sqrt();
            if len == 0. {
                assert!(g.row(j).dot(&g.row(j)).sqrt() <= 0.087 * ratio + 1e-9);
            } else {
                let diff = &g.row(j) - &(&b * (0.087 * ratio / len));
                assert!(diff.dot(&diff).sqrt() < 1e-9);
            }
        }
    }
    Ok(())
}

#[test]
fn joint_regression_commutes_with_orthogonal_target_rotation() -> Result<()> {
    let (x, y, _) = data();
    let rot = array![[0.6, 0.8, 0.], [-0.8, 0.6, 0.], [0., 0., 1.]];
    let cfg = MultiTaskLasso::new()
        .with_alpha(0.07)
        .with_fit_intercept(false)
        .with_tol(1e-12);
    let a = cfg.fit(&x, &y)?;
    let b = cfg.fit(&x, &y.dot(&rot))?;
    assert!((b.coef - rot.t().dot(&a.coef)).mapv(f64::abs).sum() < 1e-9);
    Ok(())
}

#[test]
fn single_output_weight_scale_and_nonconvergence() -> Result<()> {
    let (x, y, w) = data();
    let target = y.column(0).to_owned();
    let csr = Features::from(&x).to_csr()?;
    let cfg = ElasticNet::new()
        .with_positive(true)
        .with_alpha(0.06)
        .with_tol(1e-10);
    let a = cfg.fit_with_sample_weight(&x, &target, &w)?;
    let b = cfg.fit_with_sample_weight(&csr, &target, &(&w * 1e200))?;
    assert!(a.coef.iter().all(|&v| v >= 0.));
    assert!((&a.coef - &b.coef).mapv(f64::abs).sum() < 1e-9);
    let stopped = MultiTaskLasso::new()
        .with_alpha(0.01)
        .with_max_iter(1)
        .fit(&x, &y)?;
    assert!(!stopped.converged && stopped.dual_gap > 0.);
    assert!(cfg.fit_with_sample_weight(&x, &target, &(-&w)).is_err());
    assert!(
        cfg.fit_with_sample_weight(&x, &target, &Vector::zeros(x.nrows()))
            .is_err()
    );
    assert!(stopped.predict(&y).is_err());
    Ok(())
}

#[test]
fn unequal_folds_use_training_only_means_and_weighted_test_errors() -> Result<()> {
    let (x, y, w) = data();
    let x = &x + 8.;
    let y = y.column(1).to_owned();
    let csr = Features::from(&x).to_csr()?;
    let options = PathOptions {
        cv: 4,
        alphas: AlphaGrid::Fixed(vec![0.08, 0.004, 0.5]),
        tol: 1e-11,
        ..Default::default()
    };
    let cfg = ElasticNetCV {
        options,
        l1_ratios: vec![0.25, 1.],
        positive: false,
    };
    let fit = cfg.fit_with_sample_weight(&csr, &y, &w)?;
    let mut expected = (f64::INFINITY, 0., 0.);
    for path in &fit.paths {
        assert_eq!(path.alphas, array![0.5, 0.08, 0.004]);
        for (i, &alpha) in path.alphas.iter().enumerate() {
            let mut total = 0.;
            for (f, test) in [0..19, 19..38, 38..57, 57..75].into_iter().enumerate() {
                let train: Vec<_> = (0..75).filter(|i| !test.contains(i)).collect();
                let independent = ElasticNet::new()
                    .with_alpha(alpha)
                    .with_l1_ratio(path.l1_ratio)
                    .with_tol(1e-12)
                    .fit_with_sample_weight(
                        &x.select(Axis(0), &train),
                        &y.select(Axis(0), &train),
                        &w.select(Axis(0), &train),
                    )?;
                let predictions = independent.predict(&x)?;
                let mass = test.clone().map(|i| w[i]).sum::<f64>();
                let error = test
                    .map(|i| w[i] * (predictions[i] - y[i]).powi(2))
                    .sum::<f64>()
                    / mass;
                assert!((error - path.mse[[i, f]]).abs() < 1e-9);
                total += error;
            }
            if total < expected.0 {
                expected = (total, alpha, path.l1_ratio);
            }
        }
    }
    assert_eq!((fit.alpha, fit.l1_ratio), (expected.1, expected.2));
    let direct = ElasticNet::new()
        .with_alpha(fit.alpha)
        .with_l1_ratio(fit.l1_ratio)
        .with_tol(1e-11)
        .fit_with_sample_weight(&x, &y, &w)?;
    assert!((&fit.coef - &direct.coef).mapv(f64::abs).sum() < 1e-9);
    Ok(())
}

#[test]
fn reversed_sparse_window_preserves_local_zero_weights_and_implicit_rows() -> Result<()> {
    use ndarray::s;
    let (x, y, w) = data();
    let mut x = x.slice_move(s![..;-1, ..;2]);
    let y = y.slice_move(s![.., ..;-1]);
    let w = w.slice_move(s![..;-1]);
    // The first column is complete only among rows with positive weight.
    for (i, value) in x.column_mut(0).iter_mut().enumerate() {
        *value = if w[i] == 0. { 0. } else { 10. + *value };
    }
    let rows = Split {
        train: (0..60).rev().step_by(2).collect(),
        test: vec![73, 65, 62, 70, 69],
    };
    let cfg = MultiTaskLassoCV {
        options: PathOptions {
            alphas: AlphaGrid::Fixed(vec![0.03]),
            tol: 1e-11,
            ..Default::default()
        },
    };
    let independent = MultiTaskLasso::new()
        .with_alpha(0.03)
        .with_tol(1e-11)
        .fit_with_sample_weight(
            &x.select(Axis(0), &rows.train),
            &y.select(Axis(0), &rows.train),
            &w.select(Axis(0), &rows.train),
        )?;
    let residual = independent.predict(&x)? - &y;
    let expected = rows
        .test
        .iter()
        .map(|&i| w[i] * residual.row(i).dot(&residual.row(i)))
        .sum::<f64>()
        / rows.test.iter().map(|&i| w[i]).sum::<f64>()
        / y.ncols() as f64;
    let csr = Features::from(&x).to_csr()?;
    for design in [Features::from(&x), Features::from(&csr)] {
        let fit = cfg.fit_with_splits(design, &y, std::slice::from_ref(&rows), Some(&w))?;
        assert!((fit.paths[0].mse[[0, 0]] - expected).abs() < 1e-9);
    }
    Ok(())
}

#[test]
fn automatic_paths_begin_at_joint_zero_bound_and_ignore_worker_order() -> Result<()> {
    let (x, y, w) = data();
    let csr = Features::from(&x).to_csr()?;
    let mut cfg = MultiTaskElasticNetCV {
        options: PathOptions {
            cv: 3,
            alphas: AlphaGrid::Geometric {
                count: 9,
                eps: 0.01,
            },
            tol: 1e-9,
            parallel_folds: 1,
            ..Default::default()
        },
        l1_ratios: vec![0.25, 1.],
    };
    let a = cfg.fit_with_sample_weight(&csr, &y, &w)?;
    cfg.options.parallel_folds = 2;
    let b = cfg.fit_with_sample_weight(&csr, &y, &w)?;
    assert_eq!((a.alpha, a.l1_ratio), (b.alpha, b.l1_ratio));
    assert_eq!(a.coef, b.coef);
    for (u, v) in a.paths.iter().zip(&b.paths) {
        assert_eq!(u.mse, v.mse);
        let top = u.alphas[0];
        assert!((u.alphas[8] / top - 0.01).abs() < 1e-13);
        let model = MultiTaskElasticNet::new().with_l1_ratio(u.l1_ratio);
        let at = model.with_alpha(top).fit_with_sample_weight(&x, &y, &w)?;
        let below = model
            .with_alpha(top * 0.999)
            .fit_with_sample_weight(&x, &y, &w)?;
        assert!(at.coef.mapv(f64::abs).sum() < 1e-11);
        assert!(below.coef.mapv(f64::abs).sum() > 1e-6);
    }
    cfg.options.parallel_folds = 3;
    let lasso = MultiTaskLassoCV {
        options: cfg.options,
    }
    .fit_with_sample_weight(&csr, &y, &w)?;
    assert_eq!(lasso.paths[0].mse, b.paths[1].mse);
    Ok(())
}

#[test]
fn penalty_path_ties_invalid_grids_and_empty_folds() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.], [4.]];
    let y = array![4., 3., 2., 1., 0.];
    let mut cfg = LassoCV {
        positive: true,
        options: PathOptions {
            cv: 2,
            alphas: AlphaGrid::Fixed(vec![0.1, 0.5, 0.3]),
            ..Default::default()
        },
    };
    let fit = cfg.fit(&x, &y)?;
    assert_eq!(fit.alpha, 0.5);
    assert_eq!(fit.coef, array![0.]);
    cfg.options.parallel_folds = 0;
    assert!(cfg.fit(&x, &y).is_err());
    // Fold 0 has no validation mass; fold 1 has no training mass.
    for width in [1, 2] {
        cfg.options.parallel_folds = width;
        assert_eq!(
            cfg.fit_with_sample_weight(&x, &y, &array![0., 0., 0., 1., 1.])
                .unwrap_err(),
            "validation requires positive mass and finite errors"
        );
    }
    assert_eq!(
        cfg.fit_with_sample_weight(&x, &y, &array![1., 1., 1., 0., 0.])
            .unwrap_err(),
        "sample weights must have positive mass"
    );
    cfg.options.alphas = AlphaGrid::Fixed(vec![0.01, f64::NAN]);
    assert!(cfg.fit(&x, &y).is_err());
    let pure_l2 = ElasticNetCV {
        l1_ratios: vec![0.],
        ..Default::default()
    };
    assert!(pure_l2.fit(&x, &y).is_err());
    Ok(())
}
