#![cfg(feature = "serde")]

use rand::{Rng, SeedableRng, rngs::StdRng};
use serde_json::{Value, from_slice, from_value, json, to_value, to_vec};
use sklearn_rust::{Result, Vector, array, metrics::native::BinaryCalibration};

fn restart(state: &BinaryCalibration) -> BinaryCalibration {
    let bytes = to_vec(state).unwrap();
    let loaded: BinaryCalibration = from_slice(&bytes).unwrap();
    assert_eq!(to_vec(&loaded).unwrap(), bytes);
    assert_eq!(loaded.brier_score_loss(), state.brier_score_loss());
    assert_eq!(loaded.decomposition(), state.decomposition());
    assert!(loaded.bins().eq(state.bins()));
    loaded
}

#[test]
fn ordered_restarts_preserve_both_low_components() -> Result<()> {
    let mut control = BinaryCalibration::new(1)?;
    let mut resumed = restart(&control);
    for p in [1., 2_f64.powi(-27), 2_f64.powi(-54)] {
        control.partial_fit_one(0, p)?;
        resumed.partial_fit_one(0, p)?;
        resumed = restart(&resumed);
    }
    let saved = to_value(&resumed).unwrap();
    assert!(saved.get("edges").is_none());
    for path in ["/loss/correction", "/bins/0/probability/correction"] {
        assert_ne!(saved.pointer(path).unwrap().as_f64().unwrap(), 0.);
    }
    for i in 0..64 {
        let p = if i % 3 == 0 { 0.9 } else { 2_f64.powi(-27) };
        control.partial_fit_one(i % 2, p)?;
        resumed.partial_fit_one(i % 2, p)?;
        resumed = restart(&resumed);
        assert_eq!(to_vec(&resumed).unwrap(), to_vec(&control).unwrap());
    }
    Ok(())
}

#[test]
fn uninterrupted_and_restarted_mixed_shards_match_byte_for_byte() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(85);
    for bins in [1, 7, 49, 128] {
        let mut control = BinaryCalibration::new(bins)?;
        let mut resumed = restart(&control);
        for (i, rows) in [3, 71, 1, 43, 1025, 19].into_iter().enumerate() {
            let p = Vector::from_shape_fn(rows, |_| rng.random::<f64>().powi(3));
            let y = p.mapv(|v| usize::from(rng.random_bool(v)));
            match i % 3 {
                0 => {
                    control.partial_fit(&y, &p)?;
                    resumed.partial_fit(&y, &p)?;
                }
                1 => {
                    let shard = BinaryCalibration::from_batch(&y, &p, bins)?;
                    control.merge(&shard)?;
                    resumed.merge(&restart(&shard))?;
                }
                _ => {
                    for (&label, &probability) in y.iter().zip(&p) {
                        control.partial_fit_one(label, probability)?;
                        resumed.partial_fit_one(label, probability)?;
                    }
                }
            }
            resumed = restart(&resumed);
            assert_eq!(to_vec(&resumed).unwrap(), to_vec(&control).unwrap());
        }
    }
    Ok(())
}

#[test]
fn rounded_means_can_cross_edges_but_new_ties_still_go_left() -> Result<()> {
    for label in [0, 1] {
        let mut state = BinaryCalibration::new(10)?;
        for _ in 0..3 {
            state.partial_fit_one(label, 0.1)?;
        }
        // Although all three forecasts equal the upper edge, dividing their
        // rounded sum by three rounds up to its successor.
        assert!(state.bins().next().unwrap().mean_prediction.unwrap() > 0.1);
        state = restart(&state);
        let edge = 0.3_f64.next_up();
        state.partial_fit_one(label, edge)?;
        state.partial_fit_one(label, edge.next_up())?;
        state = restart(&state);
        let counts: Vec<_> = state.bins().map(|b| b.count).collect();
        assert_eq!(&counts[..4], &[3, 0, 1, 1]);
    }
    Ok(())
}

#[test]
fn near_perfect_scores_include_subnormal_and_underflowed_residuals() -> Result<()> {
    // The rounded sum exceeds 1 by a full ulp but the excess belongs to
    // the negative example and is only slightly larger than half an ulp.
    let almost = BinaryCalibration::from_batch(&array![1, 0], &array![1., 1.2e-16], 1)?;
    assert_eq!(
        restart(&almost).brier_score_loss()?,
        1.2e-16_f64.powi(2) / 2.
    );
    let mut state = BinaryCalibration::new(2)?;
    for p in [0., f64::from_bits(1), 1e-163, 2e-162, 3e-161] {
        state.partial_fit_one(0, p)?;
        state = restart(&state);
    }
    assert!(state.brier_score_loss()?.is_subnormal());
    for p in [1., 1_f64.next_down(), 1.] {
        state.partial_fit_one(1, p)?;
        state = restart(&state);
    }
    Ok(())
}

#[test]
fn resumed_updates_are_atomic_through_the_count_limit() -> Result<()> {
    let mut state = BinaryCalibration::new(4)?;
    for _ in 1..usize::BITS {
        state.partial_fit_one(0, 1.)?;
        state.merge(&state.clone())?;
    }
    state = restart(&state);
    assert_eq!(state.count(), usize::MAX - 1);
    let before = to_vec(&state).unwrap();
    assert!(state.partial_fit_one(0, f64::NAN).is_err());
    assert!(state.partial_fit_one(2, 1.).is_err());
    assert!(state.merge(&BinaryCalibration::new(1)?).is_err());
    let (y, p) = (array![1, 0], array![0.9, 0.1]);
    assert!(state.partial_fit(&y, &p).is_err());
    assert!(
        state
            .merge(&BinaryCalibration::from_batch(&y, &p, 4)?)
            .is_err()
    );
    assert_eq!(to_vec(&state).unwrap(), before);
    state.partial_fit_one(0, 1.)?;
    state = restart(&state);
    assert_eq!(state.count(), usize::MAX);
    let full = to_vec(&state).unwrap();
    assert!(state.partial_fit_one(1, 0.).is_err());
    assert_eq!(to_vec(&state).unwrap(), full);
    Ok(())
}

fn reject_edit(saved: &Value, path: &str, edit: Value) {
    let mut bad = saved.clone();
    *bad.pointer_mut(path).unwrap() = edit;
    assert!(from_value::<BinaryCalibration>(bad).is_err(), "{path}");
}

#[test]
fn malformed_counts_widths_and_compensated_sums_are_rejected() -> Result<()> {
    let state = BinaryCalibration::from_batch(&array![0, 0, 1, 1], &array![0.1, 0.2, 0.8, 0.9], 4)?;
    let mut saved = to_value(&state).unwrap();
    for (path, invalid) in [
        ("/rows", json!(0)),
        ("/rows", json!(5)),
        ("/bins", json!([])),
        ("/bins/3/count", json!(usize::MAX)),
        ("/bins/0/positives", json!(3)),
        ("/bins/0/probability/value", json!(0.7)),
        ("/bins/3/probability/value", json!(1.4)),
        ("/bins/1/probability/value", json!(f64::MIN_POSITIVE)),
        ("/bins/1/probability/correction", json!(1e-100)),
        ("/bins/0/probability/correction", json!(-0.01)),
        ("/loss/value", json!(-0.1)),
        ("/loss/value", json!(4.1)),
        ("/loss/correction", json!(0.01)),
        ("/loss/correction", Value::Null),
        ("/loss", json!({"value": f64::MAX, "correction": f64::MAX})),
        ("/loss", json!({"value": f64::MAX, "correction": -f64::MAX})),
    ] {
        reject_edit(&saved, path, invalid);
    }
    saved["edges"] = json!([0.1, 0.2, 0.3]);
    assert!(from_value::<BinaryCalibration>(saved).is_err());
    let empty = to_value(BinaryCalibration::new(1)?).unwrap();
    reject_edit(&empty, "/loss", json!({"value": 1., "correction": -1.}));
    let bin = empty["bins"][0].to_string();
    let prefix = format!("{bin},").repeat(BinaryCalibration::MAX_BINS);
    let oversized = format!(
        r#"{{"rows":0,"loss":{},"bins":[{prefix}{bin}]}}"#,
        empty["loss"]
    );
    assert!(from_slice::<BinaryCalibration>(oversized.as_bytes()).is_err());
    Ok(())
}

#[test]
fn reject_misplaced_edge_ties_and_impossible_binary_losses() -> Result<()> {
    let mut state = BinaryCalibration::new(4)?;
    for _ in 0..2 {
        state.partial_fit_one(0, 0.25)?;
        let mut bad = to_value(&state).unwrap();
        bad["bins"].as_array_mut().unwrap().swap(0, 1);
        assert!(from_value::<BinaryCalibration>(bad).is_err());
    }

    // Sum of forecasts 1.5, two negatives, one positive. The extrema are
    // (0.25, 0.25, 1) and (1, 0.5, 0), including one fractional endpoint.
    let y = array![0, 0, 1];
    for p in [array![0.25, 0.25, 1.], array![1., 0.5, 0.]] {
        let valid = restart(&BinaryCalibration::from_batch(&y, &p, 1)?);
        let saved = to_value(&valid).unwrap();
        reject_edit(&saved, "/loss/value", json!(0.1));
        reject_edit(&saved, "/loss/value", json!(2.4));
    }
    // A valid global positive count can still put the errors in the wrong bins.
    let state =
        BinaryCalibration::from_batch(&array![0, 0, 1, 1], &array![0.125, 0.125, 0.875, 0.875], 2)?;
    let mut bad = to_value(&state).unwrap();
    bad["bins"][0]["positives"] = json!(2);
    bad["bins"][1]["positives"] = json!(0);
    assert!(from_value::<BinaryCalibration>(bad).is_err());
    Ok(())
}
