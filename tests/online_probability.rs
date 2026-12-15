use sklearn_rust::{
    Labels, Result, Vector, array,
    metrics::native::{BinaryCalibration, BrierDecomposition, ReliabilityBin, brier_score_loss},
};

fn snapshot(
    state: &BinaryCalibration,
) -> (
    usize,
    Result<f64>,
    Result<BrierDecomposition>,
    Vec<ReliabilityBin>,
) {
    (
        state.count(),
        state.brier_score_loss(),
        state.decomposition(),
        state.bins().collect(),
    )
}

#[test]
fn raw_forecasts_determine_loss_even_for_identical_diagrams() -> Result<()> {
    let y = array![0, 1];
    for (p, expected, within_bin) in [
        (array![0., 1.], 0., -0.25),
        (array![0.5, 0.5], 0.25, 0.),
        (array![1., 0.], 1., 0.75),
    ] {
        let state = BinaryCalibration::from_batch(&y, &p, 1)?;
        assert_eq!(state.brier_score_loss()?, expected);
        assert_eq!(brier_score_loss(&y, &p)?, expected);
        assert_eq!(
            state.decomposition()?,
            BrierDecomposition {
                uncertainty: 0.25,
                resolution: 0.,
                reliability: 0.,
                grouped_brier: 0.25,
                within_bin,
            }
        );
        assert_eq!(
            state.bins().next(),
            Some(ReliabilityBin {
                count: 2,
                mean_prediction: Some(0.5),
                observed_fraction: Some(0.5),
            })
        );
    }
    assert_eq!(brier_score_loss(&array![1], &array![0.25])?, 0.5625);
    assert_eq!(brier_score_loss(&array![0], &array![0.25])?, 0.0625);
    Ok(())
}

#[test]
fn empty_bins_stay_in_order_and_have_no_averages() -> Result<()> {
    let mut state = BinaryCalibration::new(4)?;
    let empty = ReliabilityBin {
        count: 0,
        mean_prediction: None,
        observed_fraction: None,
    };
    assert_eq!(state.count(), 0);
    assert!(state.brier_score_loss().is_err());
    assert!(state.decomposition().is_err());
    assert_eq!(state.bins().collect::<Vec<_>>(), [empty; 4]);
    state.partial_fit(&array![1, 0, 1, 1], &array![0., 0.25, 0.875, 1.])?;
    assert_eq!(state.brier_score_loss()?, 69. / 256.);
    assert_eq!(
        state.decomposition()?,
        BrierDecomposition {
            uncertainty: 3. / 16.,
            resolution: 1. / 16.,
            reliability: 37. / 512.,
            grouped_brier: 101. / 512.,
            within_bin: 37. / 512.,
        }
    );
    assert_eq!(
        state.bins().collect::<Vec<_>>(),
        [
            ReliabilityBin {
                count: 2,
                mean_prediction: Some(0.125),
                observed_fraction: Some(0.5)
            },
            empty,
            empty,
            ReliabilityBin {
                count: 2,
                mean_prediction: Some(0.9375),
                observed_fraction: Some(1.)
            },
        ]
    );
    Ok(())
}

#[test]
fn pure_bins_preserve_perfect_and_near_perfect_forecasts() -> Result<()> {
    // The last two forecasts average to 1 after rounding, but their
    // compensated sum still records the shortfall of one forecast.
    for (last, expected) in [(1., 0.), (1_f64.next_down(), 2_f64.powi(-107) / 5.)] {
        let state = BinaryCalibration::from_batch(
            &array![0, 0, 0, 1, 1],
            &array![0., 0., 0., 1., last],
            2,
        )?;
        let parts = state.decomposition()?;
        assert_eq!(parts.uncertainty, 6. / 25.);
        assert!((parts.resolution - parts.uncertainty).abs() < f64::EPSILON);
        assert_eq!(parts.reliability, expected);
        assert_eq!(parts.grouped_brier, expected);
        assert_eq!(parts.within_bin, expected);
    }
    Ok(())
}

#[cfg(target_pointer_width = "64")]
#[test]
fn a_single_negative_survives_rounded_positive_fractions() -> Result<()> {
    let mut mixed = BinaryCalibration::new(2)?;
    let mut pure = BinaryCalibration::new(2)?;
    pure.partial_fit_one(1, 0.5)?;
    for _ in 0..54 {
        mixed.merge(&mixed.clone())?;
        mixed.partial_fit_one(1, 1.)?;
        pure.merge(&pure.clone())?;
    }
    mixed.partial_fit_one(0, 1.)?;
    let rare = 2_f64.powi(-54);
    assert_eq!(mixed.bins().last().unwrap().observed_fraction, Some(1.));
    assert_eq!(
        mixed.decomposition()?,
        BrierDecomposition {
            uncertainty: rare,
            resolution: 0.,
            reliability: rare * rare,
            grouped_brier: rare,
            within_bin: 0.,
        }
    );

    // The two equal-sized bins differ in positive fraction by exactly 2^-54.
    mixed.merge(&pure)?;
    assert_eq!(mixed.decomposition()?.resolution, (rare / 2.).powi(2));
    Ok(())
}

#[test]
fn exact_linspace_ties_go_left_and_the_next_float_goes_right() -> Result<()> {
    // NumPy's multiplication by a rounded step can move an edge one ULP
    // above or below the value obtained by dividing the index by the bin count.
    for (bins, i, edge) in [(10, 3, 0.3_f64.next_up()), (7, 5, (5_f64 / 7.).next_down())] {
        let p = array![edge.next_down(), edge, edge.next_up()];
        let state = BinaryCalibration::from_batch(&array![0, 1, 0], &p, bins)?;
        let counts: Vec<_> = state.bins().map(|b| b.count).collect();
        assert_eq!(counts.len(), bins);
        assert_eq!(counts[i - 1], 2);
        assert_eq!(counts[i], 1);
    }
    // 49 * (1 / 49) rounds below one, but the endpoint is still included.
    let endpoints = BinaryCalibration::from_batch(&array![0, 1], &array![-0., 1.], 49)?;
    assert_eq!(endpoints.bins().next().unwrap().count, 1);
    assert_eq!(endpoints.bins().last().unwrap().count, 1);
    Ok(())
}

#[test]
fn shards_batches_and_scalar_updates_can_continue_after_each_merge() -> Result<()> {
    let mut ordered = BinaryCalibration::new(8)?;
    let mut batched = ordered.clone();
    let mut merged = ordered.clone();
    for (y, p) in [
        (array![0, 1, 0], array![0.125, 0.5, 0.125]),
        (array![1], array![0.75]),
        (array![0, 0, 1, 0, 1], array![0.75, 0., 0.25, 0.5, 1.]),
    ] {
        for (&label, &probability) in y.iter().zip(&p) {
            ordered.partial_fit_one(label, probability)?;
        }
        batched.partial_fit(&y, &p)?;
        merged.merge(&BinaryCalibration::from_batch(&y, &p, 8)?)?;
        assert_eq!(snapshot(&ordered), snapshot(&batched));
        assert_eq!(snapshot(&ordered), snapshot(&merged));
    }
    merged.merge(&BinaryCalibration::new(8)?)?;
    merged.partial_fit_one(0, 1.)?;
    ordered.partial_fit_one(0, 1.)?;
    assert_eq!(snapshot(&ordered), snapshot(&merged));
    Ok(())
}

#[test]
fn small_squared_errors_survive_a_large_first_error() -> Result<()> {
    let tiny = 2_f64.powi(-27);
    let mut state = BinaryCalibration::new(2)?;
    state.partial_fit_one(0, 1.)?;
    for _ in 0..16 {
        state.partial_fit_one(0, tiny)?;
    }
    let expected = (1. + 16. * tiny * tiny) / 17.;
    assert_eq!(state.brier_score_loss()?, expected);
    assert_eq!(
        state.decomposition()?,
        BrierDecomposition {
            uncertainty: 0.,
            resolution: 0.,
            reliability: expected,
            grouped_brier: expected,
            within_bin: 0.,
        }
    );
    Ok(())
}

#[test]
fn invalid_inputs_and_incompatible_shards_are_transactional() -> Result<()> {
    for bins in [0, BinaryCalibration::MAX_BINS + 1, usize::MAX] {
        assert!(BinaryCalibration::new(bins).is_err());
    }
    let mut state = BinaryCalibration::from_batch(&array![0, 1], &array![0.6, 0.8], 3)?;
    let before = snapshot(&state);
    for (label, probability) in [
        (2, 0.3),
        (usize::MAX, 1.),
        (0, f64::NAN),
        (0, f64::INFINITY),
        (1, f64::NEG_INFINITY),
        (1, 0_f64.next_down()),
        (1, 1_f64.next_up()),
    ] {
        assert!(state.partial_fit_one(label, probability).is_err());
        let y = array![0, 1, label];
        let p = array![0.1, 0.9, probability];
        assert!(state.partial_fit(&y, &p).is_err());
        assert!(brier_score_loss(&y, &p).is_err());
        assert_eq!(snapshot(&state), before);
    }
    for (y, p) in [
        (Labels::zeros(0), Vector::zeros(0)),
        (array![1], array![0., 1.]),
    ] {
        assert!(state.partial_fit(&y, &p).is_err());
        assert!(brier_score_loss(&y, &p).is_err());
    }
    assert!(state.merge(&BinaryCalibration::new(2)?).is_err());
    let incompatible = BinaryCalibration::from_batch(&array![1], &array![0.5], 4)?;
    assert!(state.merge(&incompatible).is_err());
    assert_eq!(snapshot(&state), before);
    Ok(())
}

#[test]
fn overflow_rejects_the_whole_update() -> Result<()> {
    let mut state = BinaryCalibration::new(2)?;
    for _ in 1..usize::BITS {
        state.partial_fit_one(1, 0.25)?;
        state.merge(&state.clone())?;
    }
    assert_eq!(state.count(), usize::MAX - 1);
    let before = snapshot(&state);
    let (y, p) = (array![1, 0], array![0.25, 0.75]);
    assert!(state.partial_fit(&y, &p).is_err());
    assert!(
        state
            .merge(&BinaryCalibration::from_batch(&y, &p, 2)?)
            .is_err()
    );
    assert_eq!(snapshot(&state), before);
    state.partial_fit_one(1, 0.25)?;
    let full = snapshot(&state);
    assert_eq!(state.count(), usize::MAX);
    assert!(state.partial_fit_one(1, 0.75).is_err());
    assert_eq!(snapshot(&state), full);
    Ok(())
}
