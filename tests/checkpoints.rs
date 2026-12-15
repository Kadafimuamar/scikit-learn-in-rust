#![cfg(feature = "serde")]
use serde_json::{from_slice, from_value, json, to_value, to_vec};
use sklearn_rust::{
    array,
    cluster::{CentroidInit, MiniBatchClusters, MiniBatchKMeans},
    csr::Features,
    linear_model::{
        RidgeStats, SGDRegressor, SgdLoss, SgdOptions, SgdPenalty, SgdRate, SgdRegressorFit,
    },
    metrics::native::{RegressionMetric, RegressionStats},
    naive_bayes::GaussianNB,
    preprocessing::StandardScaler,
};

#[test]
fn continue_sgd_from_the_last_iterate_while_predicting_with_the_average()
-> Result<(), Box<dyn std::error::Error>> {
    let rows = array![[1., 2.], [0., -0.5], [0.5, 0.]];
    let sparse = Features::from(&rows).to_csr()?;
    let y = array![-1., 1., 0.25];
    for options in [
        SgdOptions {
            average: Some(4),
            shuffle: false,
            ..SGDRegressor::default().options
        },
        SgdOptions {
            penalty: SgdPenalty::None,
            learning_rate: SgdRate::Constant(0.05),
            ..Default::default()
        },
    ] {
        let cfg = SGDRegressor {
            options,
            ..Default::default()
        };
        let mut control = cfg.partial_fit_one(rows.row(0), y[0])?;
        let mut restored = control.clone();
        for i in 0..6 {
            // Reload before the threshold, exactly on it and after averaging
            // has made the visible and most recent iterates different.
            let bytes = to_vec(&restored)?;
            restored = from_slice(&bytes)?;
            assert_eq!(restored.config(), &cfg);
            for m in [&mut control, &mut restored] {
                if i % 2 == 0 {
                    m.partial_fit(&sparse, &y, Some(&array![1., 0.25, 2.]))?;
                } else {
                    m.partial_fit_one(rows.row(1), y[1])?;
                }
            }
            assert_eq!(restored.predict(&rows)?, control.predict(&rows)?);
            assert_eq!(to_vec(&restored)?, to_vec(&control)?);
        }
        assert_eq!(restored.samples_seen(), 13);
    }
    Ok(())
}

#[test]
fn frozen_bias_and_deferred_average_survive_regression_restart()
-> Result<(), Box<dyn std::error::Error>> {
    let mut cfg = SGDRegressor {
        options: SgdOptions {
            penalty: SgdPenalty::None,
            learning_rate: SgdRate::Constant(0.25),
            shuffle: false,
            ..Default::default()
        },
        ..Default::default()
    };
    let (x, y) = (array![[1.], [0.]], array![2., 4.]);
    let mut model = cfg.partial_fit(&x, &y, None)?;
    cfg.options.fit_intercept = false;
    model.partial_fit_with_config(&x, &y, None, &cfg)?;
    assert_eq!((model.coef[0], model.intercept), (0.53125, 1.375));
    let saved = to_value(&model)?;
    for invalid in [json!(0.), json!(null), json!(1.)] {
        let mut bad = saved.clone();
        bad["state"]["frozen_intercept"] = invalid;
        assert!(from_value::<SgdRegressorFit>(bad).is_err());
    }
    let mut loaded: SgdRegressorFit = from_value(saved)?;
    loaded.partial_fit_one(&[1.], 1.)?;
    assert_eq!(loaded.intercept, 1.375);
    cfg.options.fit_intercept = true;
    loaded.partial_fit_with_config(&x, &y, None, &cfg)?;
    assert!(
        to_value(&loaded)?["state"]
            .get("frozen_intercept")
            .is_none()
    );
    assert_ne!(loaded.intercept, 1.375);

    cfg.options.average = Some(1);
    let mut fit = cfg.partial_fit(&x, &y, None)?;
    cfg.options.average = Some(6);
    fit.partial_fit_with_config(&x, &y, None, &cfg)?;
    // The waiting slope buffer is hidden until the sixth sample. On that
    // sample the pinned lazy sum adds the new slope to the old 0.5.
    assert_eq!((fit.coef[0], fit.intercept), (0.53125, 2.0546875));
    let mut restored: SgdRegressorFit = from_slice(&to_vec(&fit)?)?;
    restored.partial_fit(&x, &y, None)?;
    assert_eq!(
        (restored.coef[0], restored.intercept),
        (0.884765625, 2.43115234375)
    );
    cfg.options.average = None;
    restored.partial_fit_with_config(&x, &y, None, &cfg)?;
    let saved = to_vec(&restored)?;
    cfg.options.average = Some(0);
    assert!(
        restored
            .partial_fit_with_config(&x, &y, None, &cfg)
            .is_err()
    );
    assert_eq!(to_vec(&restored)?, saved);
    Ok(())
}

#[test]
fn resume_sgd_from_either_side_of_the_averaging_start() -> Result<(), Box<dyn std::error::Error>> {
    let (x, y) = (array![[1.], [0.]], array![2., 4.]);
    for (start, slope, bias) in [
        (1, 3.625 / 6., 7.2109375 / 6.),
        (5, 1.109375 / 6., 3.447265625 / 6.),
    ] {
        let mut cfg = SGDRegressor {
            options: SgdOptions {
                average: Some(start),
                penalty: SgdPenalty::None,
                learning_rate: SgdRate::Constant(0.25),
                shuffle: false,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut fit = cfg.partial_fit(&x, &y, None)?;
        cfg.options.average = None;
        fit.partial_fit_with_config(&array![[1.]], &array![2.], None, &cfg)?;
        let mut loaded: SgdRegressorFit = from_slice(&to_vec(&fit)?)?;
        loaded.partial_fit_one(&[0.], 4.)?;
        if start == 1 {
            assert_eq!((loaded.coef[0], loaded.intercept), (0.640625, 1.80859375));
            let mut bad = to_value(&loaded)?;
            bad["state"]["saved"]["Average"]["standard"]["coef"] = to_value(array![1., 2.])?;
            assert!(from_value::<SgdRegressorFit>(bad).is_err());
        }
        cfg.options.average = Some(1);
        let saved = to_vec(&loaded)?;
        assert!(
            loaded
                .partial_fit_with_config(&x, &array![2.], None, &cfg)
                .is_err()
        );
        assert_eq!(to_vec(&loaded)?, saved);
        loaded.partial_fit_with_config(&x, &y, None, &cfg)?;
        assert!((loaded.coef[0] - slope).abs() < 1e-14);
        assert!((loaded.intercept - bias).abs() < 1e-14);
        assert!(to_value(&loaded)?["state"].get("saved").is_none());
    }
    Ok(())
}

#[test]
fn reject_inconsistent_sgd_state_without_relying_on_a_saved_fast_path_flag()
-> Result<(), Box<dyn std::error::Error>> {
    let cfg = SGDRegressor {
        options: SgdOptions {
            average: Some(2),
            max_iter: 3,
            tol: None,
            shuffle: false,
            ..SGDRegressor::default().options
        },
        ..Default::default()
    };
    let model = cfg.fit(&array![[1., 0.], [0., 1.]], &array![2., 3.])?;
    let saved = to_value(&model)?;
    assert!(saved.get("coefficients_bounded").is_none());
    assert_eq!(from_value::<SgdRegressorFit>(saved.clone())?.n_iter(), 3);
    for (path, bad) in [
        ("/config/loss", json!("Hinge")),
        ("/config/options/learning_rate", json!({"Constant":-0.1})),
        ("/config/options/average", json!(0)),
        ("/config/options/fit_intercept", json!(false)),
        ("/state/mean/coef", to_value(array![0.])?),
        ("/state/mean", json!(null)),
        ("/state/averaged", json!(4)),
        ("/state/iterations", json!(0)),
        ("/state/stop_reason", json!("PartialFit")),
        ("/state/seen", json!(0)),
    ] {
        let mut edited = saved.clone();
        *edited.pointer_mut(path).unwrap() = bad;
        assert!(from_value::<SgdRegressorFit>(edited).is_err(), "{path}");
    }
    let mut edited = saved;
    edited["coefficients_bounded"] = json!(true);
    assert!(from_value::<SgdRegressorFit>(edited).is_err());

    // PA-I can see samples without accumulating an iterate on zero-norm rows.
    let mut pa = cfg;
    pa.loss = SgdLoss::EpsilonInsensitive(0.1);
    pa.options.learning_rate = SgdRate::Pa1(0.2);
    let fit = pa.partial_fit(&array![[0.], [0.], [1.]], &array![1., 2., 3.], None)?;
    let mut resumed: SgdRegressorFit = from_slice(&to_vec(&fit)?)?;
    resumed.partial_fit_one(&[1.], 0.5)?;
    assert_eq!(resumed.samples_seen(), 4);
    let before = to_vec(&resumed)?;
    let mut changed = pa;
    changed.options.average = Some(1);
    for rate in [pa.options.learning_rate, SgdRate::Constant(0.1)] {
        changed.options.learning_rate = rate;
        assert!(
            resumed
                .partial_fit_with_config(&array![[1.]], &array![0.5], None, &changed)
                .is_err()
        );
        assert_eq!(to_vec(&resumed)?, before);
    }
    Ok(())
}

#[test]
fn weighted_regression_scores_continue_across_empty_and_nonempty_snapshots()
-> Result<(), Box<dyn std::error::Error>> {
    let y = array![[1e12, -1.], [1e12 + 1., 3.]];
    let p = array![[1e12 - 0.5, 2.], [1e12 + 2., -1.]];
    let mut original = RegressionStats::default();
    let mut loaded = RegressionStats::default();
    for weights in [array![0., 0.], array![0.5, 1.], array![2., 3.]] {
        loaded = from_slice(&to_vec(&loaded)?)?;
        for stats in [&mut original, &mut loaded] {
            stats.partial_fit_with_sample_weight(&y, &p, &weights)?;
        }
    }
    let extreme = array![[0., 1e200]];
    assert!(loaded.partial_fit(&extreme, &extreme).is_err());
    assert_eq!(to_vec(&loaded)?, to_vec(&original)?);
    loaded = from_slice(&to_vec(&loaded)?)?;
    for metric in [
        RegressionMetric::Mae,
        RegressionMetric::Rmse,
        RegressionMetric::R2,
        RegressionMetric::ExplainedVariance,
        RegressionMetric::Pinball(0.1),
    ] {
        assert_eq!(
            loaded.raw_values(metric, true)?,
            original.raw_values(metric, true)?
        );
    }
    assert_eq!(loaded.count(), 6);
    for (path, bad) in [
        ("/rows", json!(0)),
        ("/mass", json!(0.)),
        ("/outputs", json!([])),
        ("/outputs/1/squared", json!(-1.)),
        ("/outputs/0/truth/scatter", json!(-2.)),
    ] {
        let mut saved = to_value(&loaded)?;
        *saved.pointer_mut(path).unwrap() = bad;
        assert!(from_value::<RegressionStats>(saved).is_err(), "{path}");
    }
    Ok(())
}

#[test]
fn checkpoints_resume_training_and_accept_new_classes() -> Result<(), Box<dyn std::error::Error>> {
    let a = array![[0.1, 3.], [1., 4.], [2., 1.], [0.7, 3.]];
    let b = array![[2., 1.], [1., -1.]];
    let mut stats = RidgeStats::from_batch(&a, &array![2., 5., 6., 1.])?;
    let mut loaded: RidgeStats = from_slice(&to_vec(&stats)?)?;
    for state in [&mut stats, &mut loaded] {
        state.partial_fit(&b, &array![-2., 1.])?;
    }
    assert_eq!(
        stats.solve(0.17)?.predict(&a)?,
        loaded.solve(0.17)?.predict(&a)?
    );
    let mut nb = GaussianNB::fit(&a, &array![3, 3, 8, 8])?;
    let mut loaded: GaussianNB = from_slice(&to_vec(&nb)?)?;
    for state in [&mut nb, &mut loaded] {
        state.partial_fit(&b, &array![12, 12])?;
    }
    assert_eq!(nb.predict_proba(&a)?, loaded.predict_proba(&a)?);
    assert_eq!(loaded.classes(), [3, 8, 12]);
    let scale = StandardScaler::fit(&a)?;
    let loaded: StandardScaler = from_slice(&to_vec(&scale)?)?;
    assert_eq!(loaded.transform(&b)?, scale.transform(&b)?);
    Ok(())
}

#[test]
fn reject_inconsistent_checkpoint_shapes_and_counts() -> Result<(), Box<dyn std::error::Error>> {
    let a = array![[0., 1.], [2., 3.]];
    let mut ridge = to_value(RidgeStats::from_batch(&a, &array![1., 2.])?)?;
    ridge["rhs"] = to_value(array![1.])?;
    assert!(from_value::<RidgeStats>(ridge).is_err());
    let mut nb = to_value(GaussianNB::fit(&a, &array![3, 4])?)?;
    nb["all"]["count"] = json!(4);
    assert!(from_value::<GaussianNB>(nb).is_err());
    let mut scale = to_value(StandardScaler::fit(&a)?)?;
    scale["m2"] = to_value(array![-3., 1.])?;
    assert!(from_value::<StandardScaler>(scale).is_err());
    Ok(())
}

#[test]
fn resume_low_count_center_reassignments_with_the_same_random_sequence()
-> Result<(), Box<dyn std::error::Error>> {
    let cfg = MiniBatchKMeans {
        init: CentroidInit::Centers(array![[0.], [10.], [500.]]),
        seed: 42,
        reassignment_ratio: 0.9,
        batch_size: 6,
        ..MiniBatchKMeans::new(3)
    };
    let mut fit = cfg.partial_fit(&array![[0.], [1.], [2.], [3.], [4.], [10.]])?;
    let saved = to_vec(&fit)?;
    let mut loaded: MiniBatchClusters = from_slice(&saved)?;
    for i in 0..13 {
        let batch = array![[0.], [0.], [1.], [i as f64]];
        fit.partial_fit(&batch)?;
        loaded.partial_fit(&batch)?;
        assert_eq!(fit.centers(), loaded.centers());
        assert_eq!(fit.counts(), loaded.counts());
        assert_eq!(fit.labels, loaded.labels);
    }
    assert_eq!(to_vec(&fit)?, to_vec(&loaded)?);
    for (key, bad) in [
        ("rng", json!([[], 0, null])),
        ("counts", to_value(array![-2., 0., 1.])?),
        ("since", json!(30)),
        ("labels", to_value(array![3usize])?),
    ] {
        let mut state: serde_json::Value = from_slice(&saved)?;
        state[key] = bad;
        assert!(from_value::<MiniBatchClusters>(state).is_err());
    }
    Ok(())
}
