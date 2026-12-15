use rand::{Rng, SeedableRng, rngs::StdRng};
use sklearn_rust::{Result, metrics::native::RollingErrorRank};

#[test]
fn configuration_bounds_and_single_error_windows() -> Result<()> {
    for (window, rank) in [
        (0, 1),
        (65_537, 1),
        (usize::MAX, 1),
        (3, 0),
        (3, 4),
        (1, usize::MAX),
    ] {
        assert!(RollingErrorRank::new(window, rank).is_err());
    }
    let largest = RollingErrorRank::new(65_536, 65_536)?;
    assert_eq!((largest.window(), largest.rank()), (65_536, 65_536));
    let mut state = RollingErrorRank::new(1, 1)?;
    assert_eq!(state.value(), None);
    assert_eq!(state.count(), 0);
    assert_eq!(state.errors().len(), 0);
    for error in [f64::MAX, 0., -0., f64::from_bits(1)] {
        state.partial_fit_one(error)?;
        assert_eq!(state.value().map(f64::to_bits), Some(error.to_bits()));
    }
    assert_eq!(state.count(), 4);
    assert_eq!(state.errors().len(), 1);
    Ok(())
}

#[test]
fn each_tie_has_a_rank_and_expires_in_arrival_order() -> Result<()> {
    for rank in 1..=4 {
        let mut state = RollingErrorRank::new(4, rank)?;
        for error in [9., 2., 2.] {
            state.partial_fit_one(error)?;
            assert_eq!(state.value(), None);
        }
        assert!(state.errors().eq([9., 2., 2.]));
        for (error, expected) in [
            (0., [0., 2., 2., 9.]),
            (8., [0., 2., 2., 8.]),
            (10., [0., 2., 8., 10.]),
            (1., [0., 1., 8., 10.]),
            (4., [1., 4., 8., 10.]),
            (4., [1., 4., 4., 10.]),
        ] {
            state.partial_fit_one(error)?;
            assert_eq!(state.value(), Some(expected[rank - 1]));
        }
        assert_eq!(state.count(), 9);
        assert!(state.errors().eq([10., 1., 4., 4.]));
    }
    Ok(())
}

#[test]
fn rejected_errors_never_advance_or_evict() -> Result<()> {
    let mut state = RollingErrorRank::new(3, 2)?;
    for next in [4., 0., 7., 1., 1., 3.] {
        let before = state.clone();
        for bad in [
            0_f64.next_down(),
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ] {
            assert!(state.partial_fit_one(bad).is_err());
            assert_eq!(state, before);
        }
        state.partial_fit_one(next)?;
    }
    assert_eq!(state.value(), Some(1.));
    assert!(state.errors().eq([1., 1., 3.]));
    Ok(())
}

fn mixed_errors(rows: usize) -> Vec<f64> {
    let mut rng = StdRng::seed_from_u64(89);
    (0..rows)
        .map(|i| match i % 11 {
            0 => -0.,
            1 => 0.,
            2..=5 => rng.random_range(0..5) as f64,
            _ => rng.random::<f64>() * 5.,
        })
        .collect()
}

#[test]
fn every_prefix_matches_a_freshly_sorted_raw_slice() -> Result<()> {
    let input = mixed_errors(20_000);
    let (window, rank) = (63, 57);
    let mut state = RollingErrorRank::new(window, rank)?;
    for (i, &error) in input.iter().enumerate() {
        state.partial_fit_one(error)?;
        let tail = &input[(i + 1).saturating_sub(window)..=i];
        assert_eq!(state.count(), i + 1);
        assert!(
            state
                .errors()
                .map(f64::to_bits)
                .eq(tail.iter().map(|x| x.to_bits()))
        );
        let mut sorted = tail.to_vec();
        sorted.sort_unstable_by(f64::total_cmp);
        let expected = (tail.len() == window).then(|| sorted[rank - 1].to_bits());
        assert_eq!(state.value().map(f64::to_bits), expected, "row {i}");
    }
    Ok(())
}

#[test]
fn oldest_extreme_expires_on_every_update_at_the_window_limit() -> Result<()> {
    let window = RollingErrorRank::MAX_WINDOW;
    let mut min = RollingErrorRank::new(window, 1)?;
    let mut max = RollingErrorRank::new(window, window)?;
    for i in 0..2 * window {
        min.partial_fit_one(i as f64)?;
        max.partial_fit_one((2 * window - i) as f64)?;
        let first = (i + 1).checked_sub(window);
        assert_eq!(min.value(), first.map(|j| j as f64));
        assert_eq!(max.value(), first.map(|j| (2 * window - j) as f64));
    }
    Ok(())
}

#[test]
fn tied_signed_zeros_trade_places_at_the_large_window_median() -> Result<()> {
    let window = 8193;
    let mut state = RollingErrorRank::new(window, 4097)?;
    for (i, error) in [-0., 0.].into_iter().cycle().take(2 * window).enumerate() {
        state.partial_fit_one(error)?;
        // With odd length the newest sign always has one extra copy.
        if i + 1 >= window {
            assert_eq!(state.value().unwrap().to_bits(), error.to_bits(), "row {i}");
        }
    }
    Ok(())
}

#[test]
fn large_window_and_clones_match_selection_across_wraps() -> Result<()> {
    let (window, rank) = (8193, 7374);
    let input = mixed_errors(3 * window + 1);
    let mut state = RollingErrorRank::new(window, rank)?;
    let mut copy = state.clone();
    for (i, &error) in input.iter().enumerate() {
        if i == window / 2 || i == window + 7 {
            copy = state.clone();
            assert!(state.partial_fit_one(f64::NAN).is_err());
            assert_eq!(state, copy);
        }
        state.partial_fit_one(error)?;
        copy.partial_fit_one(error)?;
        let actual = state.value().map(f64::to_bits);
        assert_eq!(copy.value().map(f64::to_bits), actual, "row {i}");
        let Some(start) = (i + 1).checked_sub(window) else {
            assert_eq!(actual, None);
            continue;
        };
        if start.is_multiple_of(1024) || start == 1 || i + 1 == input.len() {
            let tail = &input[start..=i];
            let mut scratch = tail.to_vec();
            let (_, selected, _) = scratch.select_nth_unstable_by(rank - 1, f64::total_cmp);
            assert_eq!(actual, Some(selected.to_bits()), "row {i}");
            assert_eq!(state.errors().len(), window);
            assert!(
                state
                    .errors()
                    .rev()
                    .map(f64::to_bits)
                    .eq(tail.iter().rev().map(|x| x.to_bits()))
            );
        }
    }
    assert_eq!(state, copy);
    Ok(())
}

#[cfg(feature = "serde")]
mod checkpoint {
    use super::*;
    use serde_json::{from_slice, from_value, json, to_value, to_vec};

    #[test]
    fn empty_partial_and_wrapped_checkpoints_continue_exactly() -> Result<()> {
        let mut control = RollingErrorRank::new(5, 2)?;
        let mut resumed = control.clone();
        let stream = [
            0.,
            -0.,
            0.1,
            0.1_f64.next_up(),
            f64::MAX,
            f64::from_bits(1),
            0.1,
        ];
        for error in stream.into_iter().cycle().take(100) {
            let saved = to_vec(&resumed).unwrap();
            resumed = from_slice(&saved).unwrap();
            assert_eq!(to_vec(&resumed).unwrap(), saved);
            assert_eq!(
                to_value(&resumed).unwrap(),
                json!({
                    "window": 5, "rank": 2, "count": control.count(),
                    "errors": control.errors().collect::<Vec<_>>()
                })
            );
            control.partial_fit_one(error)?;
            resumed.partial_fit_one(error)?;
            assert_eq!(resumed, control);
            assert_eq!(
                resumed.value().map(f64::to_bits),
                control.value().map(f64::to_bits)
            );
        }
        Ok(())
    }

    #[test]
    fn large_checkpoints_store_only_the_raw_suffix_and_resume_across_a_wrap() -> Result<()> {
        let (window, rank) = (8193, 4097);
        let input = mixed_errors(2 * window + 50);
        let mut control = RollingErrorRank::new(window, rank)?;
        let mut resumed = control.clone();
        for (i, &error) in input.iter().enumerate() {
            if i == window / 2 || i == window + 37 {
                let errors = serde_json::to_string(&input[i.saturating_sub(window)..i]).unwrap();
                let expected =
                    format!(r#"{{"window":{window},"rank":{rank},"count":{i},"errors":{errors}}}"#);
                let saved = to_vec(&resumed).unwrap();
                assert_eq!(saved, expected.as_bytes());
                resumed = from_slice(&saved).unwrap();
                assert_eq!(resumed, control);
                assert_eq!(to_vec(&resumed).unwrap(), saved);
            }
            control.partial_fit_one(error)?;
            resumed.partial_fit_one(error)?;
            assert_eq!(
                resumed.value().map(f64::to_bits),
                control.value().map(f64::to_bits),
                "row {i}"
            );
        }
        assert_eq!(resumed, control);
        Ok(())
    }

    #[test]
    fn impossible_histories_and_untrusted_indexes_are_rejected() {
        for bad in [
            json!({"window":0,"rank":1,"count":0,"errors":[]}),
            json!({"window":65_537,"rank":1,"count":0,"errors":[]}),
            json!({"window":2,"rank":0,"count":0,"errors":[]}),
            json!({"window":2,"rank":3,"count":0,"errors":[]}),
            json!({"window":2,"rank":1,"count":0,"errors":[1.]}),
            json!({"window":2,"rank":1,"count":1,"errors":[]}),
            json!({"window":2,"rank":1,"count":1,"errors":[-1.]}),
            json!({"window":2,"rank":1,"count":3,"errors":[1.]}),
            json!({"window":2,"rank":1,"count":3,"errors":[1.,2.,3.]}),
            json!({"window":2,"rank":1,"count":2,"errors":[2.,1.],"sorted":[0.,1.]}),
        ] {
            assert!(from_value::<RollingErrorRank>(bad).is_err());
        }
    }

    #[test]
    fn errors_are_bounded_during_both_sized_and_streaming_decode() {
        let oversized = json!({
            "errors": vec![0.; 65_537], "window": 65_536, "rank": 1, "count": 65_537
        });
        let bytes = to_vec(&oversized).unwrap();
        for result in [
            from_value::<RollingErrorRank>(oversized),
            from_slice(&bytes),
        ] {
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains("at most 65536 errors")
            );
        }
    }

    #[test]
    fn restored_total_can_reach_but_never_wrap_the_count_limit() -> Result<()> {
        let mut state: RollingErrorRank = from_value(json!({
            "window": 2, "rank": 1, "count": usize::MAX - 1, "errors": [1., 5.]
        }))
        .unwrap();
        state.partial_fit_one(3.)?;
        assert_eq!(state.count(), usize::MAX);
        assert_eq!(state.value(), Some(3.));
        let before = state.clone();
        assert!(state.partial_fit_one(2.).is_err());
        assert_eq!(state, before);
        Ok(())
    }
}
