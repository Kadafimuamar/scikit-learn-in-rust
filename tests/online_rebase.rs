use sklearn_rust::{
    Matrix, Result, Vector, array, linear_model::LinearModel, preprocessing::StandardScaler,
};

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-11 * (1. + expected.abs()),
        "{actual} vs {expected}"
    );
}

#[test]
fn repeated_rebases_keep_the_same_raw_function_across_level_shifts() -> Result<()> {
    // Means (10, 1, 2.5) and scales (2, 4, 0.5) give a known raw predictor.
    let mut scaler = StandardScaler::fit(&array![[8., -3., 2.], [12., 5., 3.]])?;
    let initial = LinearModel {
        coef: array![3., -2., 1.],
        intercept: 5.,
    };
    let grid = Matrix::from_shape_fn((77, 3), |(i, j)| match j {
        0 => (i % 11) as f64 + 4.,
        1 => (i / 11) as f64 - 3.,
        _ => (i % 5) as f64 + 0.25,
    });
    let expected = grid.dot(&array![1.5, -0.5, 2.]) - 14.5;
    let mut model = initial.clone();
    for i in 0..96_usize {
        let level = [0., 300., -80.][i / 32];
        let row = [level + (i % 11) as f64, 3. - level, (i % 7) as f64];
        let mut next = scaler.clone();
        next.partial_fit_one(&row)?;
        model = scaler.rebase_linear_model(&model, &next)?;
        scaler = next;
        let predictions = model.predict(&scaler.transform(&grid)?)?;
        for (&a, &b) in predictions.iter().zip(&expected) {
            close(a, b);
        }
        close(
            model.predict_one(scaler.transform_one(&row)?.view())?,
            1.5 * row[0] - 0.5 * row[1] + 2. * row[2] - 14.5,
        );
    }
    let naive = initial.predict(&scaler.transform(&grid)?)?;
    assert!((naive[0] - expected[0]).abs() > 1.);
    Ok(())
}

#[test]
fn constant_features_use_unit_scale_even_when_their_means_change() -> Result<()> {
    let old = StandardScaler::fit(&array![[1., 5., 7.], [5., 5., 7.]])?;
    let next = StandardScaler::fit(&array![[8., -1., 12.], [8., 5., 12.]])?;
    let model = LinearModel {
        coef: array![4., -2., 3.],
        intercept: -7.,
    };
    let converted = old.rebase_linear_model(&model, &next)?;
    assert_eq!(converted.coef, array![2., -6., 3.]);
    assert_eq!(converted.intercept, 24.);
    let queries = array![[1., 10., 4.], [8., 2., 12.], [-1., 3., 6.]];
    assert_eq!(
        model.predict(&old.transform(&queries)?)?,
        converted.predict(&next.transform(&queries)?)?
    );
    let restored = next.rebase_linear_model(&converted, &old)?;
    assert_eq!(restored.coef, model.coef);
    assert_eq!(restored.intercept, model.intercept);
    Ok(())
}

#[test]
fn small_mean_changes_survive_a_large_common_offset() -> Result<()> {
    let offset = 2_f64.powi(52);
    let old = StandardScaler::fit_one(&[offset, -offset])?;
    let next = StandardScaler::fit_one(&[offset + 1., -offset + 2.])?;
    let model = LinearModel {
        coef: array![3., -2.],
        intercept: 0.25,
    };
    let converted = old.rebase_linear_model(&model, &next)?;
    assert_eq!(converted.intercept, -0.75);
    let query = [offset + 4., -offset - 3.];
    assert_eq!(
        model.predict_one(old.transform_one(&query)?.view())?,
        converted.predict_one(next.transform_one(&query)?.view())?
    );
    Ok(())
}

#[test]
fn predictions_survive_a_numerically_constant_feature_becoming_variable() -> Result<()> {
    let m = 1e15;
    let before = StandardScaler::fit(&array![[m - 0.25], [m + 0.25]])?;
    let mut after = before.clone();
    after.partial_fit_one(&[m + 6.])?;
    let model = LinearModel {
        coef: array![3.],
        intercept: -1.,
    };
    let rebased = before.rebase_linear_model(&model, &after)?;
    assert_eq!(rebased.intercept, 5.);
    assert_eq!(rebased.coef, after.scale() * 3.);
    let reversed = after.rebase_linear_model(&rebased, &before)?;
    for d in [-2., 0., 0.5, 10.] {
        let probe = [m + d];
        for (fit, scaler) in [(&rebased, &after), (&reversed, &before)] {
            close(
                fit.predict_one(scaler.transform_one(&probe)?.view())?,
                3. * d - 1.,
            );
        }
    }
    Ok(())
}

#[test]
fn opposing_shifts_preserve_a_smaller_intercept_term() -> Result<()> {
    let old = StandardScaler::fit_one(&[0., 0., 0.])?;
    let next = StandardScaler::fit_one(&[1e16, 1., -1e16])?;
    let model = LinearModel {
        coef: array![1., 1., 1.],
        intercept: 0.25,
    };
    let converted = old.rebase_linear_model(&model, &next)?;
    let probe = [0., 1., 0.];
    assert_eq!(
        model.predict_one(old.transform_one(&probe)?.view())?,
        converted.predict_one(next.transform_one(&probe)?.view())?
    );
    Ok(())
}

#[test]
fn identity_and_representable_extreme_ratios_are_preserved() -> Result<()> {
    let small = StandardScaler::fit(&array![[-1e-160], [1e-160]])?;
    let large = StandardScaler::fit(&array![[-1e153], [1e153]])?;
    let extreme = LinearModel {
        coef: array![f64::MAX],
        intercept: -2.,
    };
    let same = small.rebase_linear_model(&extreme, &small)?;
    assert_eq!(same.coef, extreme.coef);
    assert_eq!(same.intercept, extreme.intercept);

    // The scale ratio overflows, but both prediction snapshots are finite.
    let model = LinearModel {
        coef: small.scale(),
        intercept: 0.25,
    };
    let converted = small.rebase_linear_model(&model, &large)?;
    let restored = large.rebase_linear_model(&converted, &small)?;
    for (scaler, snapshot) in [(&large, converted), (&small, restored)] {
        close(
            snapshot.predict_one(scaler.transform_one(&[2.])?.view())?,
            2.25,
        );
    }
    Ok(())
}

#[test]
fn rejects_width_mismatches_and_nonfinite_parameters() -> Result<()> {
    let old = StandardScaler::fit_one(&[0., 1.])?;
    let next = StandardScaler::fit_one(&[1., 2.])?;
    let short = StandardScaler::fit_one(&[1.])?;
    let mut model = LinearModel {
        coef: array![1., 2.],
        intercept: 1.,
    };
    assert!(old.rebase_linear_model(&model, &short).is_err());
    assert!(short.rebase_linear_model(&model, &next).is_err());
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        model.coef[1] = bad;
        assert!(old.rebase_linear_model(&model, &next).is_err());
        model.coef[1] = 2.;
        model.intercept = bad;
        assert!(old.rebase_linear_model(&model, &next).is_err());
        model.intercept = 1.;
    }
    for width in [0, 1, 3] {
        model.coef = Vector::zeros(width);
        assert!(old.rebase_linear_model(&model, &next).is_err());
    }
    Ok(())
}

#[test]
fn rejects_unrepresentable_coefficients_and_intercepts() -> Result<()> {
    let unit = StandardScaler::fit_one(&[0.])?;
    let wide = StandardScaler::fit(&array![[-2.], [2.]])?;
    let shifted = StandardScaler::fit_one(&[1.])?;
    let mut model = LinearModel {
        coef: array![f64::MAX],
        intercept: f64::MAX,
    };
    assert!(unit.rebase_linear_model(&model, &wide).is_err());
    assert!(unit.rebase_linear_model(&model, &shifted).is_err());
    model.coef[0] = f64::from_bits(1);
    assert!(wide.rebase_linear_model(&model, &unit).is_err());

    model.coef[0] = 1.;
    model.intercept = 0.;
    let low = StandardScaler::fit_one(&[-f64::MAX])?;
    let high = StandardScaler::fit_one(&[f64::MAX])?;
    assert!(low.rebase_linear_model(&model, &high).is_err());
    Ok(())
}

#[test]
fn a_variance_that_rounds_to_zero_never_divides_by_zero() -> Result<()> {
    // Nonzero scatter, but the population variance rounds down to zero.
    let tiny = f64::from_bits(1).sqrt();
    let fit = StandardScaler::fit(&array![[tiny], [0.], [0.], [0.]])?;
    let unit = StandardScaler::fit_one(&[0.])?;
    assert_eq!(fit.variance(), array![0.]);
    assert_eq!(fit.scale(), array![1.]);
    assert_eq!(
        fit.transform(&array![[0.], [tiny]])?,
        array![[-tiny / 4.], [3. * tiny / 4.]]
    );
    let model = LinearModel {
        coef: array![2.],
        intercept: 0.,
    };
    let next = unit.rebase_linear_model(&model, &fit)?;
    assert_eq!(next.intercept, tiny / 2.);
    assert_eq!(
        next.predict_one(fit.transform_one(&[tiny])?.view())?,
        2. * tiny
    );
    let restored = fit.rebase_linear_model(&next, &unit)?;
    assert_eq!(restored.coef, model.coef);
    assert_eq!(restored.intercept, model.intercept);
    Ok(())
}
