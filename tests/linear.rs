use sklearn_rust::{linear_model::*, *};

#[test]
fn lasso_centers_even_when_the_mean_is_between_floats() -> Result<()> {
    // At 2^53, the step is 2. The exact mean shift 4/3 rounds to 2.
    // Centered sum of squares = 8/3, cross-product = 4, n*alpha = 4/3.
    let origin = 2_f64.powi(53);
    let x = array![[0.], [2.], [2.]] + origin;
    let fit = Lasso::new()
        .with_alpha(4. / 9.)
        .fit(&x, &array![0., 3., 3.])?;
    assert!(fit.converged && (fit.coef[0] - 1.).abs() < 1e-13, "{fit:?}");
    Ok(())
}

#[test]
fn fully_stored_csr_offsets_do_not_pollute_other_coordinates() -> Result<()> {
    // One dense sensor and one sparse indicator share the residual.
    let local = array![[0., 0.], [1., 1.], [2., 0.], [3., 0.], [4., 1.]];
    let x = &local + array![1e12, 0.];
    let y = array![0., 1., 6., 9., 10.];
    let cfg = ElasticNet::new().with_alpha(0.1).with_tol(1e-11);
    let expected = cfg.fit(&local, &y)?;
    let csr = csr::Features::from(&x).to_csr()?;
    let fit = cfg.fit(&csr, &y)?;
    assert!(fit.converged && fit.dual_gap < 1e-9, "{fit:?}");
    assert!((&fit.coef - &expected.coef).mapv(f64::abs).sum() < 1e-10);
    assert!(
        (fit.predict(&csr)? - expected.predict(&local)?)
            .mapv(f64::abs)
            .sum()
            < 0.005
    );
    Ok(())
}

#[test]
fn lasso_threshold_and_sparse_intercept() -> Result<()> {
    let x = array![[-1., 3., 0.], [0., 3., 0.], [1., 3., 0.]];
    let y = array![-2., 1., 4.];
    let csr = csr::Features::from(&x).to_csr()?;
    let model = Lasso::new().with_alpha(0.4).fit(&csr, &y)?;
    assert!(model.converged && model.dual_gap < 1e-12);
    assert!((model.coef[0] - 2.4).abs() < 1e-12);
    assert_eq!(model.coef[1], 0.);
    assert_eq!(model.intercept, 1.);
    assert_eq!(model.predict(&csr)?, model.predict(&x)?);
    let zero = Lasso::new().with_alpha(2.).fit(&x, &y)?;
    assert_eq!(zero.coef, Vector::zeros(3));
    let positive = ElasticNet::new().with_positive(true).fit(&x, &(-y))?;
    assert_eq!(positive.coef, Vector::zeros(3));
    Ok(())
}

#[test]
fn elastic_net_certifies_convergence_on_shifted_sparse_features() -> Result<()> {
    let x = array![
        [4., 0., 1.],
        [5., 1., 0.],
        [6., 0., 0.],
        [7., 1., 0.],
        [8., 0., 1.]
    ];
    let y = array![3., 5., 4., 10., 9.];
    let config = ElasticNet::new().with_alpha(0.02).with_tol(1e-11);
    let sparse = csr::Features::from(&x).to_csr()?;
    let fit = config.fit(&sparse, &y)?;
    assert!(fit.converged);
    let dense = config.fit(&x, &y)?;
    assert!(
        (fit.predict(&sparse)? - dense.predict(&x)?)
            .mapv(f64::abs)
            .sum()
            < 1e-9
    );
    let short = config.with_max_iter(1).fit(&x, &y)?;
    assert!(!short.converged && short.dual_gap > 0.);
    assert!(config.with_l1_ratio(1.1).fit(&x, &y).is_err());
    Ok(())
}

#[test]
fn robust_slope_ignores_single_outlier() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.], [4.], [5.], [6.]];
    let y = array![1., 3., 5., 7., 9., 11., 1000.];
    let model = TheilSenRegressor::default().fit(&x, &y)?;
    assert!((model.coef[0] - 2.).abs() < 1e-6);
    Ok(())
}

#[test]
fn theil_sen_exhaustive_scalar_and_subsampled_fits() -> Result<()> {
    let x = array![[1.], [2.], [3.], [4.], [5.]];
    let y = array![2., 6., 15., 28., 500.];
    let opts = TheilSenOptions {
        fit_intercept: false,
        ..Default::default()
    };
    let one = TheilSenRegressor::default().fit_with_options(&x, &y, opts)?;
    assert_eq!(one.n_subpopulation, 5);
    assert_eq!(one.coef, array![5.]);
    assert_eq!(one.intercept, 0.);
    let all = TheilSenRegressor::default().fit_with_options(
        &x,
        &y,
        TheilSenOptions {
            n_subsamples: Some(5),
            ..Default::default()
        },
    )?;
    assert_eq!(all.n_subpopulation, 1);
    let ordinary = LinearRegression.fit(&x, &y)?;
    assert!((ordinary.coef[0] - all.coef[0]).abs() < 1e-10);
    let cfg = TheilSenRegressor {
        max_subpopulation: 7,
        seed: 12,
    };
    let options = TheilSenOptions {
        permutation: true,
        ..Default::default()
    };
    let fit = |n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
            .install(|| cfg.fit_with_options(&x, &y, options))
    };
    let (a, b) = (fit(1)?, fit(3)?);
    assert_eq!(a.n_subpopulation, 7);
    assert_eq!(a.coef, b.coef);
    assert_eq!(a.intercept, b.intercept);
    assert!(a.breakdown > 0. && a.breakdown < 0.5);
    Ok(())
}

#[test]
fn theil_sen_permutation_rejects_seeds_that_do_not_fit_in_32_bits() -> Result<()> {
    let x = array![[1.], [2.], [3.], [4.], [5.]];
    let y = array![2., 6., 15., 28., 500.];
    // max_subpopulation below the 10 combinations forces sampled subsets.
    let cfg = TheilSenRegressor {
        max_subpopulation: 7,
        seed: 1_u64 << 32,
    };
    let permutation = TheilSenOptions {
        permutation: true,
        ..Default::default()
    };
    assert_eq!(
        cfg.fit_with_options(&x, &y, permutation).err(),
        Some("expected 32-bit seed")
    );
    // The default sampler seeds from all 64 bits, and exhaustive
    // enumeration uses no seed, so both keep accepting this seed.
    assert_eq!(
        cfg.fit_with_options(&x, &y, TheilSenOptions::default())?
            .n_subpopulation,
        7
    );
    let exhaustive = TheilSenRegressor {
        seed: 1_u64 << 32,
        ..Default::default()
    };
    assert_eq!(
        exhaustive
            .fit_with_options(&x, &y, permutation)?
            .n_subpopulation,
        10
    );
    Ok(())
}

#[test]
fn sparse_model_selection_recovers_signal() -> Result<()> {
    let x = array![
        [0., 1.],
        [1., -1.],
        [2., 0.],
        [3., 2.],
        [4., 0.],
        [5., 1.],
        [6., -1.],
        [7., 0.]
    ];
    let y = x.column(0).to_owned() * 3. + 1.;
    let alphas = vec![100., 0.001];
    for model in [
        LarsCV { cv: 4 }.fit(&x, &y)?,
        OrthogonalMatchingPursuitCV { cv: 4 }.fit(&x, &y)?,
        LassoLarsCV {
            cv: 4,
            alphas: alphas.clone(),
        }
        .fit(&x, &y)?,
        LassoLarsIC {
            alphas,
            noise_variance: 1.,
            bic: true,
        }
        .fit(&x, &y)?,
    ] {
        assert!((model.coef[0] - 3.).abs() < 0.01, "{model:?}");
    }
    Ok(())
}
