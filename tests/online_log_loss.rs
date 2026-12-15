use ndarray::s;
use sklearn_rust::{
    Labels, Result, Vector, array,
    metrics::native::{BinaryLogLoss, binary_log_loss},
};

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 8. * f64::EPSILON * expected,
        "{actual} vs {expected}"
    );
}

#[test]
fn empty_stream_has_no_score_but_one_class_is_enough() -> Result<()> {
    let mut state = BinaryLogLoss::new();
    assert_eq!(state, BinaryLogLoss::default());
    state.merge(&BinaryLogLoss::default())?;
    assert_eq!(state.count(), 0);
    assert!(state.log_loss().is_err());
    let p = array![0.25, 0.5];
    for (label, expected) in [(0, -0.375_f64.ln() / 2.), (1, -0.125_f64.ln() / 2.)] {
        let y = array![label, label];
        close(binary_log_loss(&y, &p)?, expected);
        let mut one_class = BinaryLogLoss::new();
        one_class.partial_fit(&y, &p)?;
        close(one_class.log_loss()?, expected);
    }
    Ok(())
}

#[test]
fn endpoints_and_their_neighbors_clip_to_float64_epsilon() -> Result<()> {
    let eps = f64::EPSILON;
    for p in [-0., 0., f64::from_bits(1), eps / 2., eps.next_down(), eps] {
        for (y, expected) in [(0, -(1. - eps).ln()), (1, -eps.ln())] {
            assert_eq!(binary_log_loss(&array![y], &array![p])?, expected);
            let mut state = BinaryLogLoss::new();
            state.partial_fit_one(1 - y, 1. - p)?;
            assert_eq!(state.log_loss()?, expected);
        }
    }
    for p in [2. * eps, 0.5, 1. - 2. * eps] {
        assert_eq!(binary_log_loss(&array![1], &array![p])?, -p.ln());
        assert_eq!(binary_log_loss(&array![0], &array![p])?, -(1. - p).ln());
    }
    Ok(())
}

#[test]
fn a_confident_error_can_outweigh_three_more_confident_hits() -> Result<()> {
    let y = array![0, 0, 1, 1];
    let moderate = binary_log_loss(&y, &array![0.25, 0.25, 0.75, 0.25])?;
    let confident = binary_log_loss(&y, &array![0.01, 0.01, 0.99, 0.01])?;
    close(moderate, -(0.75_f64.powi(3) * 0.25).ln() / 4.);
    close(confident, -(0.99_f64.powi(3) * 0.01).ln() / 4.);
    assert!(confident > moderate);
    Ok(())
}

#[test]
fn uneven_shards_in_different_orders_weight_each_row_equally() -> Result<()> {
    let y = array![1, 0, 0, 0, 0, 0, 1, 0, 1];
    let p = array![0., 0.1, 0.05, 0.2, 0.15, 0., 1., 0.99, 0.45];
    let expected = binary_log_loss(&y, &p)?;
    let mut scalar = BinaryLogLoss::new();
    let mut batched = BinaryLogLoss::new();
    let mut shards = [BinaryLogLoss::new(); 3];
    for (shard, range) in shards.iter_mut().zip([0..1, 1..6, 6..9]) {
        let labels = y.slice(s![range.clone()]).to_owned();
        let forecasts = p.slice(s![range]).to_owned();
        for (&label, &probability) in labels.iter().zip(&forecasts) {
            scalar.partial_fit_one(label, probability)?;
        }
        batched.partial_fit(&labels, &forecasts)?;
        shard.partial_fit(&labels, &forecasts)?;
        assert_eq!(batched, scalar);
    }
    assert_eq!(scalar.log_loss()?, expected);
    scalar.partial_fit_one(1, 0.73)?;
    for order in [[0, 1, 2], [2, 1, 0], [1, 0, 2]] {
        let mut merged = BinaryLogLoss::new();
        for i in order {
            merged.merge(&shards[i])?;
        }
        merged.merge(&BinaryLogLoss::new())?;
        assert_eq!(merged.count(), y.len());
        close(merged.log_loss()?, expected);
        merged.partial_fit_one(1, 0.73)?;
        close(merged.log_loss()?, scalar.log_loss()?);
    }
    Ok(())
}

#[test]
fn merging_a_shard_preserves_small_losses_after_a_large_error() -> Result<()> {
    let mut shard = BinaryLogLoss::new();
    shard.partial_fit_one(1, 0.)?;
    for _ in 0..15 {
        shard.partial_fit_one(1, 1.)?;
    }
    // The 15 correct predictions together contribute less than half an ulp
    // of the first loss. Eight more move the total to the next float.
    let mut state = BinaryLogLoss::new();
    state.partial_fit(&Labels::zeros(8), &Vector::zeros(8))?;
    state.merge(&shard)?;
    let large = -f64::EPSILON.ln();
    assert_eq!(state.log_loss()?, large.next_up() / 24.);
    Ok(())
}

#[test]
fn bad_rows_and_shapes_never_commit_a_prefix() -> Result<()> {
    let mut state = BinaryLogLoss::new();
    state.partial_fit(&array![0, 1], &array![1., 1.])?;
    let before = state;
    for (label, probability) in [
        (2, 0.5),
        (usize::MAX, 0.),
        (1, f64::NAN),
        (0, f64::INFINITY),
        (1, f64::NEG_INFINITY),
        (0, 0_f64.next_down()),
        (1, 1_f64.next_up()),
    ] {
        assert!(state.partial_fit_one(label, probability).is_err());
        assert_eq!(state, before);
        let y = array![1, 0, label];
        let p = array![0.6, 0.1, probability];
        assert!(binary_log_loss(&y, &p).is_err());
        assert!(state.partial_fit(&y, &p).is_err());
        assert_eq!(state, before);
    }
    for (y, p) in [
        (Labels::zeros(0), Vector::zeros(0)),
        (array![0], array![0.1, 0.2]),
        (array![1, 0], array![0.8]),
    ] {
        assert!(binary_log_loss(&y, &p).is_err());
        assert!(state.partial_fit(&y, &p).is_err());
        assert_eq!(state, before);
    }
    Ok(())
}

#[test]
fn count_overflow_rejects_whole_batches_shards_and_scalars() -> Result<()> {
    let (y, p) = (array![1, 0], array![0.1, 0.9]);
    let mut pair = BinaryLogLoss::new();
    pair.partial_fit(&y, &p)?;
    for probability in [0., 1.] {
        let mut state = BinaryLogLoss::new();
        for _ in 1..usize::BITS {
            state.partial_fit_one(1, probability)?;
            let shard = state;
            state.merge(&shard)?;
        }
        assert_eq!(state.count(), usize::MAX - 1);
        let before = state;
        assert!(state.partial_fit(&y, &p).is_err());
        assert!(state.merge(&pair).is_err());
        assert_eq!(state, before);
        state.partial_fit_one(1, probability)?;
        assert_eq!(state.count(), usize::MAX);
        #[cfg(feature = "serde")]
        {
            state = restart(&state);
        }
        let full = state;
        assert!(state.partial_fit_one(0, 0.5).is_err());
        assert_eq!(state, full);
    }
    Ok(())
}

#[cfg(feature = "serde")]
fn restart(state: &BinaryLogLoss) -> BinaryLogLoss {
    let bytes = serde_json::to_vec(state).unwrap();
    let restored = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(serde_json::to_vec(&restored).unwrap(), bytes);
    restored
}

#[cfg(feature = "serde")]
#[test]
fn ordered_restarts_preserve_the_correction_and_future_updates() -> Result<()> {
    let mut shard = BinaryLogLoss::new();
    shard.partial_fit(&array![1, 1], &array![0., 1.])?;
    let saved = serde_json::to_value(shard).unwrap();
    assert_ne!(saved["correction"].as_f64().unwrap(), 0.);
    let mut control = BinaryLogLoss::new();
    let mut resumed = restart(&control);
    for i in 0..48 {
        for state in [&mut control, &mut resumed] {
            match i % 3 {
                0 => state.merge(&shard)?,
                1 => state.partial_fit_one(i % 2, 0.01 * i as f64)?,
                _ => state.partial_fit(&array![0, 1, 0], &array![0., 0.8, 0.31])?,
            }
        }
        resumed = restart(&resumed);
        assert_eq!(resumed, control);
        assert_eq!(resumed.log_loss()?, control.log_loss()?);
    }
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn snapshots_reject_impossible_counts_totals_and_corrections() {
    use serde_json::{from_value, json};
    for bad in [
        json!({"rows": 0, "sum": 1., "correction": -1.}),
        json!({"rows": 0, "sum": 0., "correction": 1e-100}),
        json!({"rows": 1, "sum": 0., "correction": 0.}),
        json!({"rows": 1, "sum": 0.5, "correction": 1e-18}),
        json!({"rows": 2, "sum": f64::EPSILON, "correction": 0.}),
        json!({"rows": 2, "sum": 73., "correction": 0.}),
        json!({"rows": 2, "sum": -0.1, "correction": 0.}),
        json!({"rows": 2, "sum": 0.5, "correction": 0.001}),
        json!({"rows": 2, "sum": f64::MAX, "correction": -f64::MAX}),
        json!({"rows": 2, "sum": 0.5, "correction": null}),
        json!({"rows": 2, "sum": 0.5}),
        json!({"rows": 2, "sum": 0.5, "correction": 0., "extra": 1}),
    ] {
        assert!(from_value::<BinaryLogLoss>(bad.clone()).is_err(), "{bad}");
    }
}
