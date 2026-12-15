use sklearn_rust::{
    Axis, Matrix, Result, Vector, array,
    metrics::native::{
        RegressionMetric::*, RegressionStats, mean_absolute_percentage_error, r2_score,
    },
};

#[test]
fn weighted_shards_match_repeated_rows_with_large_offsets() -> Result<()> {
    let y = Matrix::from_shape_fn((127, 3), |(i, j)| 1e14 + ((i * (j + 5)) % 29) as f64 / 16.);
    let pred = Matrix::from_shape_fn(y.dim(), |(i, j)| {
        y[[i, j]] + ((i + j) % 7) as f64 / 8. - 0.25
    });
    let w = Vector::from_shape_fn(y.nrows(), |i| (i % 6) as f64);
    let mut stats = RegressionStats::default();
    for start in (0..127).step_by(9) {
        let rows: Vec<_> = (start..(start + 9).min(127)).collect();
        stats.partial_fit_with_sample_weight(
            &y.select(Axis(0), &rows),
            &pred.select(Axis(0), &rows),
            &w.select(Axis(0), &rows),
        )?;
    }
    let ids: Vec<_> = w
        .iter()
        .enumerate()
        .flat_map(|(i, &v)| std::iter::repeat_n(i, v as usize))
        .collect();
    let y = y.select(Axis(0), &ids);
    let pred = pred.select(Axis(0), &ids);
    assert_eq!(stats.count(), 127);
    assert_eq!(stats.weight_sum(), ids.len() as f64);
    let repeated = RegressionStats::from_batch(&y, &pred)?;
    for metric in [Mae, Pinball(0.93), Mse, Rmse, Mape, R2, ExplainedVariance] {
        let a = stats.raw_values(metric, true)?;
        let b = repeated.raw_values(metric, true)?;
        assert!((&a - &b).mapv(f64::abs).sum() < 1e-13 * b.mapv(f64::abs).sum());
    }
    // Compute the denominator independently, after removing the shared offset.
    let y0 = &y - 1e14;
    let centered = &y0 - &y0.mean_axis(Axis(0)).unwrap();
    let expected = 1. - (&y - &pred).mapv(|v| v * v).sum() / centered.mapv(|v| v * v).sum();
    assert!((stats.variance_weighted(R2, true)? - expected).abs() < 1e-14);
    Ok(())
}

#[test]
fn strided_one_target_keeps_the_same_weighted_history_as_a_column() -> Result<()> {
    use ndarray::s;
    let n = 1027;
    let y = Matrix::from_shape_fn((n, 2), |(i, j)| 1e14 + ((i + j) % 17) as f64 / 8.);
    let p = Matrix::from_shape_fn(y.dim(), |(i, j)| y[[i, j]] + ((3 * i + j) % 7) as f64 / 16.);
    let w = Vector::from_shape_fn(2 * n - 1, |i| match i % 2 {
        0 => ((i / 2) % 9) as f64 / 3.,
        _ => f64::NAN,
    })
    .slice_move(s![..;-2]);
    let both = RegressionStats::from_weighted(&y, &p, &w)?;
    let one = y.slice_move(s![.., 1..]);
    let predicted = p.slice_move(s![.., 1..]).as_standard_layout().into_owned();
    assert_eq!(w[n - 1], 0.);
    for mut target in [one.as_standard_layout().into_owned(), one] {
        let single = RegressionStats::from_weighted(&target, &predicted, &w)?;
        assert_eq!(single.weight_sum(), both.weight_sum());
        for metric in [Mae, Pinball(0.93), Mse, Rmse, Mape, R2, ExplainedVariance] {
            assert_eq!(single.score(metric)?, both.raw_values(metric, true)?[1]);
        }
        target[[n - 1, 0]] = f64::NAN;
        assert!(RegressionStats::from_weighted(&target, &predicted, &w).is_err());
    }
    Ok(())
}

#[test]
fn one_at_a_time_scores_can_continue_weighted_summaries() -> Result<()> {
    let mut stats = RegressionStats::from_weighted(&array![[3.]], &array![[1.]], &array![2.])?;
    stats.partial_fit_one(4., 5.)?;
    assert!(stats.partial_fit_one(f64::NAN, 1.).is_err());
    assert!(stats.partial_fit_one(8., f64::INFINITY).is_err());
    stats.partial_fit_one(6., 6.)?;
    assert_eq!(stats.count(), 3);
    assert_eq!(stats.weight_sum(), 4.);
    let batch = RegressionStats::from_vectors(&array![3., 3., 4., 6.], &array![1., 1., 5., 6.])?;
    for metric in [Mae, Pinball(0.9), Mse, Rmse, Mape, R2, ExplainedVariance] {
        assert!((stats.score(metric)? - batch.score(metric)?).abs() < 1e-14);
    }
    let mut multi = RegressionStats::from_batch(&array![[1., 2.]], &array![[1., 1.]])?;
    assert!(multi.partial_fit_one(3., 0.).is_err());
    assert_eq!(multi.count(), 1);
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn scalar_updates_match_one_row_batches_at_every_checkpoint() -> Result<()> {
    let snapshot = |s: &RegressionStats| serde_json::to_vec(s).unwrap();
    let one = |scalar: &mut RegressionStats, batch: &mut RegressionStats, y, p| -> Result<()> {
        scalar.partial_fit_one(y, p)?;
        batch.partial_fit(&array![[y]], &array![[p]])?;
        assert_eq!(snapshot(scalar), snapshot(batch));
        Ok(())
    };
    let mut scalar = RegressionStats::default();
    let mut batch = RegressionStats::default();
    let y = array![[f64::MAX], [1e14 + 0.25], [1e14 - 0.125]];
    let p = array![[-f64::MAX], [1e14], [1e14 + 0.125]];
    for w in [array![0., 0., 0.], array![0., 0.25, 1.5]] {
        scalar.partial_fit_with_sample_weight(&y, &p, &w)?;
        batch.merge(&RegressionStats::from_weighted(&y, &p, &w)?)?;
        assert_eq!(snapshot(&scalar), snapshot(&batch));
        one(&mut scalar, &mut batch, 1e14, 1e14 - 0.25)?;
        one(&mut scalar, &mut batch, 1e14 - 0.125, 1e14 + 0.375)?;
    }

    let y = array![[-0.], [3.]];
    let p = array![[1.], [2.]];
    scalar.merge(&RegressionStats::from_batch(&y, &p)?)?;
    batch.partial_fit(&y, &p)?;
    assert_eq!(snapshot(&scalar), snapshot(&batch));
    scalar = serde_json::from_slice(&snapshot(&scalar)).unwrap();

    one(&mut scalar, &mut batch, 1e154, 0.)?;
    for (y, p) in [
        (f64::NAN, 0.),
        (0., f64::INFINITY),
        (f64::MAX, -f64::MAX),
        (1e154, 0.),      // sum of squares
        (-1e154, -1e154), // target scatter
    ] {
        assert!(scalar.partial_fit_one(y, p).is_err());
        assert_eq!(snapshot(&scalar), snapshot(&batch));
    }
    one(&mut scalar, &mut batch, 1e154, 1e154)?;
    one(&mut scalar, &mut batch, -0., f64::MIN_POSITIVE)
}

#[cfg(feature = "serde")]
#[test]
fn scalar_count_overflow_preserves_a_resumed_summary() -> Result<()> {
    let mut stats = RegressionStats::from_vectors(&array![2.], &array![3.])?;
    let mut saved = serde_json::to_value(&stats).unwrap();
    saved["rows"] = usize::MAX.into();
    stats = serde_json::from_value(saved).unwrap();
    let before = serde_json::to_vec(&stats).unwrap();
    assert_eq!(stats.partial_fit_one(4., 1.), Err("sample count overflow"));
    assert_eq!(serde_json::to_vec(&stats).unwrap(), before);
    Ok(())
}

#[test]
fn finite_inputs_can_overflow_stored_regression_totals() {
    let err = RegressionStats::from_vectors(&array![1e200], &array![0.]).unwrap_err();
    assert!(err.contains("overflow"));
    // Even perfect predictions can overflow the target scatter.
    let y = array![[1., 0.], [2., 1e200]];
    assert!(RegressionStats::from_batch(&y, &y).is_err());
    // Only the relative error overflows when dividing by epsilon.
    assert!(RegressionStats::from_weighted(&array![[0.]], &array![[1.]], &array![1e300]).is_err());
    let zeros = array![[0.], [0.]];
    assert!(RegressionStats::from_weighted(&zeros, &zeros, &array![f64::MAX, f64::MAX]).is_err());
}

#[test]
fn scalar_overflow_preserves_the_last_good_summary() -> Result<()> {
    let mut stats = RegressionStats::default();
    assert!(stats.partial_fit_one(1e200, 0.).is_err());
    assert_eq!((stats.count(), stats.weight_sum()), (0, 0.));

    stats.partial_fit_one(1e154, 0.)?;
    // Both new observations are valid alone. The first overflows the sum
    // of squares, the second the scatter between the two targets.
    assert!(stats.partial_fit_one(1e154, 0.).is_err());
    assert!(stats.partial_fit_one(-1e154, -1e154).is_err());
    assert_eq!((stats.count(), stats.weight_sum()), (1, 1.));
    stats.partial_fit_one(1e154, 1e154)?;
    assert_eq!(stats.score(Mse)?, 1e154 * 1e154 / 2.);
    assert_eq!(stats.score(Mape)?, 0.5);
    Ok(())
}

#[test]
fn late_target_overflow_rolls_back_every_column() -> Result<()> {
    let mut stats = RegressionStats::from_batch(&array![[1., 0.]], &array![[0., 0.]])?;
    let y = array![[3., 1e200]];
    let p = array![[0., 1e200]];
    let shard = RegressionStats::from_batch(&y, &p)?;
    assert!(stats.merge(&shard).is_err());
    assert!(stats.partial_fit(&y, &p).is_err());
    assert!(
        stats
            .partial_fit_with_sample_weight(&y, &p, &array![2.])
            .is_err()
    );
    assert_eq!((stats.count(), stats.weight_sum()), (1, 1.));
    assert_eq!(stats.raw_values(Mse, true)?, array![1., 0.]);

    let next = array![[3., 2.]];
    stats.partial_fit(&next, &next)?;
    assert_eq!(stats.raw_values(R2, true)?, array![0.5, 1.]);
    assert_eq!(stats.raw_values(ExplainedVariance, true)?, array![0.75, 1.]);
    Ok(())
}

#[test]
fn zero_and_small_weights_can_keep_extreme_observations_finite() -> Result<()> {
    let y = array![[f64::MAX], [1e200]];
    let p = array![[-f64::MAX], [0.]];
    let mut stats = RegressionStats::from_weighted(&y, &p, &array![0., 0.])?;
    assert!(stats.partial_fit_one(1e200, 0.).is_err());
    stats.partial_fit_with_sample_weight(&y, &p, &array![0., 1e-200])?;
    assert_eq!((stats.count(), stats.weight_sum()), (4, 1e-200));
    assert_eq!(stats.score(Mape)?, 1.);
    Ok(())
}

#[test]
fn price_each_direction_after_merging() -> Result<()> {
    let mut stats = RegressionStats::from_vectors(&array![1e18], &array![0.])?;
    stats.merge(&RegressionStats::from_vectors(&array![0.], &array![2.])?)?;
    assert_eq!(stats.score(Pinball(0.))?, 1.);
    assert_eq!(stats.score(Pinball(1.))?, 5e17);
    assert_eq!(stats.score(Pinball(0.5))?, stats.score(Mae)? / 2.);
    assert!(stats.score(Pinball(f64::NAN)).is_err());
    Ok(())
}

#[test]
fn additive_bias_changes_r2_but_not_explained_variance() -> Result<()> {
    let y = array![[0., 3.], [2., 3.], [4., 3.]];
    let pred = &y + &array![1., -3.];
    let stats = RegressionStats::from_batch(&y, &pred)?;
    assert_eq!(stats.raw_values(ExplainedVariance, true)?, array![1., 1.]);
    assert_eq!(stats.raw_values(R2, true)?, array![0.625, 0.]);
    assert_eq!(stats.raw_values(R2, false)?[1], f64::NEG_INFINITY);
    assert!(stats.raw_values(ExplainedVariance, false)?[1].is_nan());
    assert_eq!(stats.variance_weighted(R2, true)?, 0.625);
    assert_eq!(stats.score(Rmse)?, 2.);
    assert_eq!(stats.score(Mse)?, 5.);
    assert_eq!(stats.average(Rmse, true, Some(&array![1., 3.]))?, 2.5);
    assert_eq!(
        mean_absolute_percentage_error(&array![0., -1.], &array![1., -2.])?,
        (1. / f64::EPSILON + 1.) / 2.
    );
    assert!(r2_score(&array![1.], &array![1.])?.is_nan());
    Ok(())
}

#[test]
fn zero_weight_shards_and_rejected_updates_preserve_state() -> Result<()> {
    let y = array![[2., 3.], [3., 6.]];
    let mut stats = RegressionStats::from_weighted(&y, &(-&y), &array![0., 0.])?;
    assert!(stats.score(Mae).is_err());
    stats.partial_fit(&y, &y)?;
    assert!(
        stats
            .partial_fit_with_sample_weight(&y, &y, &array![-1., 1.])
            .is_err()
    );
    assert!(
        stats
            .partial_fit(&y.t().to_owned(), &(&y * f64::NAN))
            .is_err()
    );
    assert!(
        stats
            .merge(&RegressionStats::from_vectors(&array![1.], &array![1.])?)
            .is_err()
    );
    assert_eq!(stats.count(), 4);
    assert_eq!(stats.weight_sum(), 2.);
    assert_eq!(stats.score(R2)?, 1.);
    assert_eq!(stats.score(Mae)?, 0.);
    assert!(stats.average(R2, true, Some(&array![1.])).is_err());
    Ok(())
}
