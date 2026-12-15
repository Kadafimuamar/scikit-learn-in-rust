use sklearn_rust::{
    Labels, Result, Vector,
    metrics::native::{
        BinaryThreshold, DiscreteBinaryRanking, average_precision_score, roc_auc_score,
    },
};

fn threshold(level: usize, counts: [[usize; 2]; 2]) -> BinaryThreshold {
    let [
        [true_negatives, false_positives],
        [false_negatives, true_positives],
    ] = counts;
    BinaryThreshold {
        level,
        true_negatives,
        false_positives,
        false_negatives,
        true_positives,
    }
}

#[test]
fn one_level_has_prevalence_ap_and_half_credit_auc() -> Result<()> {
    for (first, positives) in [(0, 1.), (1, 31.)] {
        let mut state = DiscreteBinaryRanking::new(1)?;
        assert_eq!(state.count(), 0);
        assert_eq!(state.confusion_matrix_at_thresholds().next(), None);
        assert!(state.average_precision_score().is_err());
        assert!(state.roc_auc_score().is_err());
        for _ in 0..31 {
            state.partial_fit_one(first, 0)?;
        }
        assert_eq!(state.average_precision_score()?, first as f64);
        assert!(state.roc_auc_score().is_err());
        state.partial_fit_one(1 - first, 0)?;
        assert_eq!(state.count(), 32);
        assert_eq!(state.average_precision_score()?, positives / 32.);
        assert_eq!(state.roc_auc_score()?, 0.5);
    }
    Ok(())
}

#[test]
fn every_four_row_three_level_ranking_matches_both_sorts_and_direct_recounts() -> Result<()> {
    let mut actual = Labels::zeros(4);
    let mut scores = Vector::zeros(4);
    for mut code in 0..6_usize.pow(4) {
        let mut state = DiscreteBinaryRanking::new(3)?;
        for i in 0..4 {
            let (label, level) = (code % 2, code / 2 % 3);
            code /= 6;
            actual[i] = label;
            scores[i] = level as f64;
            state.partial_fit_one(label, level)?;
        }
        assert_eq!(
            state.average_precision_score()?,
            average_precision_score(&actual, &scores)?
        );
        assert_eq!(
            state.roc_auc_score().ok(),
            roc_auc_score(&actual, &scores).ok()
        );

        let mut matrices = state.confusion_matrix_at_thresholds();
        for level in (0..3).rev() {
            if !scores.iter().any(|&score| score == level as f64) {
                continue;
            }
            let mut counts = [[0; 2]; 2];
            for (&label, &score) in actual.iter().zip(&scores) {
                let predicted = usize::from(score >= level as f64);
                counts[label][predicted] += 1;
            }
            assert_eq!(matrices.next(), Some(threshold(level, counts)));
        }
        assert_eq!(matrices.next(), None);
    }
    Ok(())
}

#[test]
fn class_shards_share_ties_across_sparse_levels() -> Result<()> {
    let mut negatives = DiscreteBinaryRanking::new(65_536)?;
    let mut positives = negatives.clone();
    negatives.merge(&positives)?;
    for level in [0, 1, 400, 65_535] {
        negatives.partial_fit_one(0, level)?;
    }
    for level in [1, 65_535, 65_535] {
        positives.partial_fit_one(1, level)?;
    }
    negatives.merge(&positives)?;
    assert_eq!(negatives.count(), 7);
    assert_eq!(
        negatives
            .confusion_matrix_at_thresholds()
            .collect::<Vec<_>>(),
        [
            threshold(65_535, [[3, 1], [1, 2]]),
            threshold(400, [[2, 2], [1, 2]]),
            threshold(1, [[1, 3], [0, 3]]),
            threshold(0, [[0, 4], [0, 3]]),
        ]
    );
    // Two positives enter at precision 2/3, one at 3/6. Of 12 pairs,
    // seven are strict wins and three are ties.
    assert!((negatives.average_precision_score()? - 11. / 18.).abs() < 1e-15);
    assert_eq!(negatives.roc_auc_score()?, 17. / 24.);
    Ok(())
}

#[test]
fn invalid_inputs_and_incompatible_shards_preserve_the_state() -> Result<()> {
    for levels in [0, 65_537, usize::MAX] {
        assert!(DiscreteBinaryRanking::new(levels).is_err());
    }
    let mut state = DiscreteBinaryRanking::new(3)?;
    state.partial_fit_one(0, 2)?;
    state.partial_fit_one(1, 0)?;
    let before = state.clone();
    for (label, level) in [(2, 0), (usize::MAX, 1), (1, 3), (0, usize::MAX)] {
        assert!(state.partial_fit_one(label, level).is_err());
        assert_eq!(state, before);
    }
    let mut shard = DiscreteBinaryRanking::new(2)?;
    assert!(state.merge(&shard).is_err());
    shard.partial_fit_one(1, 1)?;
    assert!(state.merge(&shard).is_err());
    assert_eq!(state, before);
    assert_eq!(state.average_precision_score()?, 0.5);
    assert_eq!(state.roc_auc_score()?, 0.);
    Ok(())
}

#[test]
fn large_pair_counts_and_atomic_overflow() -> Result<()> {
    let mut state = DiscreteBinaryRanking::new(2)?;
    let mut pair = state.clone();
    pair.partial_fit_one(0, 0)?;
    pair.partial_fit_one(1, 1)?;
    for _ in 1..usize::BITS {
        state.merge(&state.clone())?;
        state.merge(&pair)?;
    }
    assert_eq!(state.count(), usize::MAX - 1);
    let before = state.clone();
    assert!(state.merge(&pair).is_err());
    assert_eq!(state, before);
    state.partial_fit_one(1, 1)?;
    assert_eq!(state.count(), usize::MAX);
    let full = state.clone();
    assert!(state.partial_fit_one(0, 1).is_err());
    assert_eq!(state, full);
    assert_eq!(state.average_precision_score()?, 1.);
    assert_eq!(state.roc_auc_score()?, 1.);
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn thresholds_count_every_positive_at_usize_max() {
    let max = usize::MAX;
    let checkpoint = format!(r#"{{"rows":{max},"levels":[[0,1],[0,{}]]}}"#, max - 1);
    let state: DiscreteBinaryRanking = serde_json::from_str(&checkpoint).unwrap();
    assert_eq!(
        state.confusion_matrix_at_thresholds().collect::<Vec<_>>(),
        [
            threshold(1, [[0, 0], [1, max - 1]]),
            threshold(0, [[0, 0], [0, max]]),
        ]
    );
    assert_eq!(serde_json::to_string(&state).unwrap(), checkpoint);
}

#[cfg(feature = "serde")]
#[test]
fn restarts_preserve_empty_levels_and_merged_counts() -> Result<()> {
    let restart = |state: &DiscreteBinaryRanking| -> DiscreteBinaryRanking {
        serde_json::from_slice(&serde_json::to_vec(state).unwrap()).unwrap()
    };
    let mut whole = DiscreteBinaryRanking::new(33)?;
    let mut resumed = restart(&whole);
    for rows in [1, 19, 2, 301] {
        let mut shard = DiscreteBinaryRanking::new(33)?;
        for i in 0_usize..rows {
            let (label, level) = (usize::from(i.is_multiple_of(17)), (i * 7) % 33);
            whole.partial_fit_one(label, level)?;
            shard.partial_fit_one(label, level)?;
        }
        resumed.merge(&restart(&shard))?;
        resumed = restart(&resumed);
        assert_eq!(resumed, whole);
    }
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn malformed_snapshots_cannot_replace_valid_counts() -> Result<()> {
    use serde::Deserialize;
    use serde_json::{Deserializer, json};

    let mut state = DiscreteBinaryRanking::new(2)?;
    state.partial_fit_one(1, 1)?;
    state.partial_fit_one(0, 0)?;
    let before = state.clone();
    for invalid in [
        json!({"rows": 0, "levels": []}),
        json!({"rows": 1, "levels": [[0]]}),
        json!({"rows": 1, "levels": [[1, 0, 0]]}),
        json!({"rows": 0, "levels": [[1, 0]]}),
        json!({"rows": 2, "levels": [[1, 0]]}),
        json!({"rows": 0, "levels": [[usize::MAX, 1]]}),
        json!({"rows": 0, "levels": [[0, usize::MAX], [1, 0]]}),
        json!({"rows": 0, "levels": [[0, 0]], "scores": []}),
    ] {
        assert!(DiscreteBinaryRanking::deserialize_in_place(invalid, &mut state).is_err());
        assert_eq!(state, before);
    }
    let prefix = "[0,0],".repeat(65_536);
    let oversized = format!(r#"{{"rows":0,"levels":[{prefix}[0,0]]}}"#);
    let mut decoder = Deserializer::from_str(&oversized);
    assert!(DiscreteBinaryRanking::deserialize_in_place(&mut decoder, &mut state).is_err());
    assert_eq!(state, before);
    Ok(())
}
