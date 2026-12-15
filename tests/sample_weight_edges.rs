use sklearn_rust::{
    Matrix, Result, Vector, array,
    csr::Features,
    linear_model::{LogisticRegression, RANSACRegressor},
};

#[test]
fn logistic_keeps_observed_classes_when_one_has_zero_weight() -> Result<()> {
    let x = array![[-2.], [-1.], [1.], [2.]];
    let y = array![7, 7, 29, 29];
    let w = array![1., 1., 0., 0.];
    let sparse = Features::from(&x).to_csr()?;
    let config = LogisticRegression::new()
        .with_fit_intercept(false)
        .with_tol(1e-10);
    let dense = config.fit_with_sample_weight(&x, &y, &w)?;
    let csr = config.fit_with_sample_weight(&sparse, &y, &w)?;
    assert_eq!(dense.classes(), &[7, 29]);
    assert!(
        (dense.predict_proba(&x)? - csr.predict_proba(&x)?)
            .mapv(f64::abs)
            .sum()
            < 1e-12
    );
    assert!(
        config
            .fit_with_sample_weight(&x, &y, &Vector::zeros(4))
            .is_err()
    );
    assert!(
        config
            .fit_with_sample_weight(&x, &y, &array![1., -1., 1., 1.])
            .is_err()
    );
    let balanced = LogisticRegression {
        balanced: true,
        ..config
    };
    assert!(balanced.fit_with_sample_weight(&x, &y, &w).is_err());
    Ok(())
}

#[test]
fn ransac_zero_mass_draw_is_an_error_not_a_skip() -> Result<()> {
    let x = Matrix::from_shape_fn((12, 1), |(i, _)| i as f64);
    let y = x.column(0).mapv(|v| 2. * v + 1.);
    let mut w = Vector::zeros(12);
    w[0] = 1.;
    let sparse = Features::from(&x).to_csr()?;
    let config = RANSACRegressor::new()
        .with_random_state(0)
        .with_min_samples(2);
    assert!(config.fit_with_sample_weight(&x, &y, &w).is_err());
    assert!(config.fit_with_sample_weight(&sparse, &y, &w).is_err());
    // A single positive weight is not itself invalid: every full-size draw
    // includes it, so the underlying estimator fit has positive mass.
    let fit = config
        .with_min_samples(12)
        .with_max_trials(3)
        .fit_with_sample_weight(&x, &y, &w)?;
    assert_eq!(fit.n_skips_invalid_data, 0);
    assert!(fit.predict(&x)?.iter().all(|v| v.is_finite()));
    Ok(())
}
