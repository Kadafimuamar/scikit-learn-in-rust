#![cfg(feature = "serde")]

use serde_json::{Value, from_slice, from_value, json, to_value, to_vec};
use sklearn_rust::{
    array,
    csr::Features,
    linear_model::{
        SGDClassifier, SgdClassWeight, SgdClassifierFit, SgdLoss, SgdOptions, SgdPenalty, SgdRate,
        SolverStop,
    },
};

type Test = Result<(), Box<dyn std::error::Error>>;

fn restart(fit: &SgdClassifierFit) -> serde_json::Result<SgdClassifierFit> {
    let bytes = to_vec(fit)?;
    let loaded: SgdClassifierFit = from_slice(&bytes)?;
    assert_eq!(loaded.config(), fit.config());
    assert_eq!(loaded.classes(), fit.classes());
    assert_eq!(loaded.n_iter(), fit.n_iter());
    assert_eq!(loaded.stop_reason(), fit.stop_reason());
    assert_eq!(loaded.samples_seen(), fit.samples_seen());
    assert_eq!(to_vec(&loaded)?, bytes);
    Ok(loaded)
}

fn reject(saved: &Value, edits: &[(&str, Value)]) {
    let mut bad = saved.clone();
    for (path, value) in edits {
        *bad.pointer_mut(path).unwrap() = value.clone();
    }
    assert!(from_value::<SgdClassifierFit>(bad).is_err(), "{edits:?}");
}

#[test]
fn restore_before_and_after_averaging_with_late_classes_and_mixed_storage() -> Test {
    let rows = array![[1., 0.], [0., -0.5], [0.75, 0.2]];
    let sparse = Features::from(&rows).to_csr()?;
    let y = array![73, 5, 73];
    for classes in [&[73, 5][..], &[73, 5, 19]] {
        let cfg = SGDClassifier {
            loss: SgdLoss::LogLoss,
            class_weight: SgdClassWeight::Values([0.5, 1.75, 0.25][..classes.len()].to_vec()),
            options: SgdOptions {
                average: Some(4),
                learning_rate: SgdRate::InvScaling {
                    eta0: 0.12,
                    power: 0.4,
                },
                seed: 42,
                ..Default::default()
            },
        };
        let mut reference = cfg.partial_fit_one(rows.row(0), 73, classes)?;
        let mut loaded = reference.clone();
        for step in 0..6 {
            loaded = restart(&loaded)?;
            assert_eq!(loaded.config(), &cfg);
            assert_eq!(
                loaded.predict_proba(&rows)?,
                reference.predict_proba(&rows)?
            );
            let saved = to_vec(&loaded)?;
            assert!(loaded.partial_fit_one(rows.row(0), 99).is_err());
            assert!(loaded.partial_fit_one(&[1.], 5).is_err());
            assert!(
                loaded
                    .partial_fit(&sparse, &y, Some(&array![1., -1., 1.]))
                    .is_err()
            );
            assert_eq!(to_vec(&loaded)?, saved);
            for fit in [&mut reference, &mut loaded] {
                match step % 3 {
                    0 => fit.partial_fit(&sparse, &y, Some(&array![1., 0.25, 2.]))?,
                    1 => fit.partial_fit_one(rows.row(2), *classes.last().unwrap())?,
                    _ => fit.partial_fit(&rows, &y, None)?,
                }
            }
            // Includes the hidden last iterate as well as the prediction average.
            assert_eq!(to_vec(&loaded)?, to_vec(&reference)?);
        }
        assert_eq!(loaded.samples_seen(), 15);
    }
    Ok(())
}

#[test]
fn binary_and_multiclass_restarts_keep_in_place_updates_atomic() -> Test {
    let cfg = SGDClassifier {
        loss: SgdLoss::LogLoss,
        options: SgdOptions {
            learning_rate: SgdRate::Constant(2.),
            penalty: SgdPenalty::None,
            fit_intercept: false,
            ..Default::default()
        },
        ..Default::default()
    };
    for classes in [&[5, 19][..], &[5, 19, 73]] {
        let mut control = cfg.partial_fit_one(&[1., 0.], 5, classes)?;
        let mut fit = restart(&control)?;
        let saved = to_value(&fit)?;
        assert_eq!(saved["fit_rows"], 0);
        assert!(saved.get("coefficients_bounded").is_none());
        assert!(fit.partial_fit_one(&[0., 1e200], 19).is_err());
        assert_eq!(to_value(&fit)?, saved);
        fit.partial_fit_one(&[0., 1.], 19)?;
        control.partial_fit_one(&[0., 1.], 19)?;
        assert_eq!(to_vec(&restart(&fit)?)?, to_vec(&control)?);
        let mut extra = saved.clone();
        extra["coefficients_bounded"] = json!(true);
        assert!(from_value::<SgdClassifierFit>(extra).is_err());
        let mut extra = saved.clone();
        extra["states"]
            .as_array_mut()
            .unwrap()
            .push(saved["states"][0].clone());
        assert!(from_value::<SgdClassifierFit>(extra).is_err());
    }
    Ok(())
}

#[test]
fn reject_invalid_configuration_layout_models_and_clocks() -> Test {
    let cfg = SGDClassifier {
        loss: SgdLoss::LogLoss,
        class_weight: SgdClassWeight::Values(vec![0., 1., 2.]),
        options: SgdOptions {
            learning_rate: SgdRate::Constant(0.05),
            average: Some(2),
            shuffle: false,
            ..Default::default()
        },
    };
    assert_eq!(from_value::<SGDClassifier>(to_value(&cfg)?)?, cfg);
    let mut invalid = to_value(&cfg)?;
    invalid["options"]["average"] = json!(0);
    assert!(from_value::<SGDClassifier>(invalid).is_err());
    for weights in [json!([]), json!([1.]), json!([1., -1.])] {
        assert!(from_value::<SgdClassWeight>(json!({"Values":weights})).is_err());
    }
    let x = array![[1., 0.], [0., 1.], [1., 2.]];
    let fit = cfg.partial_fit(&x, &array![19, 5, 19], &[73, 19, 5], None)?;
    let saved = to_value(&restart(&fit)?)?;
    assert_eq!(saved["classes"], json!([5, 19, 73]));
    for (path, value) in [
        ("/classes", json!([5])),
        ("/classes", json!([19, 5, 73])),
        ("/classes", json!([5, 5, 73])),
        ("/states", json!([])),
        ("/fit_rows", json!(usize::MAX)),
        ("/config/class_weight", json!("Balanced")),
        ("/config/class_weight", json!({"Values":[1., 2.]})),
        ("/config/options/learning_rate", json!({"Pa1":0.5})),
        ("/config/options/fit_intercept", json!(false)),
        ("/config/options/average", json!(null)),
        ("/states/2/last/coef", to_value(array![0.])?),
        ("/states/1/mean/coef", to_value(array![0.])?),
        ("/states/1/mean", json!(null)),
        ("/states/2/averaged", json!(1)),
        ("/states/1/iterations", json!(0)),
        ("/states/1/stop_reason", json!("Stalled")),
        ("/states/2/seen", json!(0)),
    ] {
        reject(&saved, &[(path, value)]);
    }
    // Each edited binary solver would be internally consistent on its own.
    reject(
        &saved,
        &[
            ("/states/2/last/coef", to_value(array![0.])?),
            ("/states/2/mean/coef", to_value(array![0.])?),
        ],
    );
    reject(
        &saved,
        &[
            ("/states/1/seen", json!(4)),
            ("/states/1/averaged", json!(3)),
        ],
    );
    reject(
        &saved,
        &[
            ("/config/options/max_iter", json!(1)),
            ("/states/1/stop_reason", json!("IterationLimit")),
        ],
    );
    Ok(())
}

#[test]
fn independent_early_stops_preserve_clock_offsets_through_online_updates() -> Test {
    // The first two one-vs-rest problems have conflicting targets on equal
    // rows. They converge after two epochs; the third keeps improving.
    let cfg = SGDClassifier {
        loss: SgdLoss::SquaredError,
        options: SgdOptions {
            learning_rate: SgdRate::Constant(0.25),
            penalty: SgdPenalty::None,
            fit_intercept: false,
            shuffle: false,
            max_iter: 3,
            tol: Some(0.01),
            n_iter_no_change: 1,
            average: Some(8),
            ..Default::default()
        },
        ..Default::default()
    };
    let mut control = cfg.fit(&array![[1.], [1.], [0.]], &array![0, 1, 2])?;
    let mut resumed = restart(&control)?;
    let saved = to_value(&resumed)?;
    assert_eq!(saved["states"][0]["seen"], 6);
    assert_eq!(saved["states"][2]["seen"], 9);
    assert_eq!(saved["fit_rows"], 3);
    reject(&saved, &[("/fit_rows", json!(0))]);
    assert_eq!(resumed.stop_reason(), SolverStop::IterationLimit);
    reject(
        &saved,
        &[
            ("/states/2/seen", json!(12)),
            ("/states/2/averaged", json!(5)),
        ],
    );
    for i in 0..4 {
        control.partial_fit_one(&[0.5], i % 3)?;
        resumed.partial_fit_one(&[0.5], i % 3)?;
        resumed = restart(&resumed)?;
        assert_eq!(to_vec(&resumed)?, to_vec(&control)?);
        assert_eq!(resumed.stop_reason(), SolverStop::PartialFit);
    }
    reject(&to_value(&resumed)?, &[("/fit_rows", json!(4))]);
    reject(&to_value(&resumed)?, &[("/fit_rows", json!(0))]);
    reject(
        &to_value(&resumed)?,
        &[
            ("/states/2/seen", json!(15)),
            ("/states/2/averaged", json!(8)),
        ],
    );
    // The first fit ran 2/2/3 epochs. A new one-epoch limit must not
    // invalidate that history, even when serializing a second continuation.
    let mut next = cfg.clone();
    next.options.max_iter = 1;
    next.options.alpha = 0.5;
    next.options.penalty = SgdPenalty::L2;
    for batch in [array![[1.]], array![[2.]]] {
        for fit in [&mut resumed, &mut control] {
            fit.partial_fit_with_config(&batch, &array![2], None, &next)?;
        }
        resumed = restart(&resumed)?;
        assert_eq!(to_vec(&resumed)?, to_vec(&control)?);
    }
    let saved = to_value(&resumed)?;
    for invalid in [
        json!([0, 1]),
        json!([3, 2]),
        json!([1, usize::MAX]),
        json!(null),
    ] {
        reject(&saved, &[("/fit_limits", invalid)]);
    }
    Ok(())
}

#[test]
fn pa1_skips_and_balanced_full_fit_have_distinct_restart_rules() -> Test {
    let mut cfg = SGDClassifier {
        class_weight: SgdClassWeight::Balanced,
        options: SgdOptions {
            learning_rate: SgdRate::Pa1(0.5),
            average: Some(2),
            max_iter: 3,
            tol: None,
            ..Default::default()
        },
        ..Default::default()
    };
    let x = array![[0., 0.], [1., 0.], [0., 0.], [0., 1.]];
    let y = array![5, 19, 5, 73];
    let mut full = restart(&cfg.fit(&x, &y)?)?;
    assert_eq!(full.samples_seen(), 12);
    assert_eq!(full.stop_reason(), SolverStop::FixedEpochs);
    let saved = to_value(&full)?;
    assert_eq!(saved["states"][0]["averaged"], 5);
    reject(&saved, &[("/states/2/averaged", json!(2))]);
    assert!(full.partial_fit_one(x.row(1), 19).is_err());
    assert_eq!(to_value(&full)?, saved);

    cfg.class_weight = SgdClassWeight::Uniform;
    let mut partial = restart(&cfg.partial_fit(&x, &y, &[19, 73, 5], None)?)?;
    partial.partial_fit_one(x.row(0), 73)?;
    let saved = to_value(restart(&partial)?)?;
    assert_eq!(saved["states"][0]["averaged"], 1);
    reject(&saved, &[("/states/1/averaged", json!(2))]);
    Ok(())
}
