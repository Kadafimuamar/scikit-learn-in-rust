use sklearn_rust::{Labels, Result, array, metrics::native::ClassificationStats};

#[test]
fn empty_stream_has_counts_but_no_scores() {
    let stats = ClassificationStats::default();
    assert_eq!(stats.count(), 0);
    assert_eq!(stats.support(7), 0);
    for score in [
        stats.accuracy(),
        stats.balanced_accuracy(),
        stats.precision(7),
        stats.recall(7),
        stats.f1(7),
        stats.macro_f1(),
        stats.weighted_f1(),
    ] {
        assert!(score.is_err());
    }
}

#[test]
fn sparse_labels_include_true_only_and_predicted_only_in_macro_f1() -> Result<()> {
    let high = usize::MAX;
    let stats = ClassificationStats::from_batch(
        &array![3, 3, 3, 3, 3, high, high, 43],
        &array![3, 3, 3, high, 99, high, high, high],
    )?;
    assert_eq!(stats.support(3), 5);
    assert_eq!(stats.precision(3)?, 1.);
    assert_eq!(stats.recall(3)?, 3. / 5.);
    assert_eq!(stats.f1(3)?, 3. / 4.);
    assert_eq!(stats.support(high), 2);
    assert_eq!(stats.predicted_count(high), 4);
    assert_eq!(stats.true_positives(high), 2);
    assert_eq!(stats.predicted_count(99), 1);
    assert_eq!(stats.predicted_count(43), 0);
    assert_eq!(stats.precision(high)?, 0.5);
    assert_eq!(stats.recall(high)?, 1.);
    assert_eq!(stats.f1(high)?, 2. / 3.);
    for (class, support) in [(43, 1), (99, 0), (7, 0)] {
        assert_eq!(stats.support(class), support);
        assert_eq!(stats.true_positives(class), 0);
        assert_eq!(stats.precision(class)?, 0.);
        assert_eq!(stats.recall(class)?, 0.);
        assert_eq!(stats.f1(class)?, 0.);
    }
    assert_eq!(stats.accuracy()?, 5. / 8.);
    assert!((stats.balanced_accuracy()? - 8. / 15.).abs() < 1e-15);
    assert!((stats.macro_f1()? - 17. / 48.).abs() < 1e-15);
    assert!((stats.weighted_f1()? - 61. / 96.).abs() < 1e-15);
    Ok(())
}

#[test]
fn uneven_shards_and_batches_match_ordered_scalar_counts_exactly() -> Result<()> {
    let high = usize::MAX;
    let mut ordered = ClassificationStats::default();
    let mut batched = ClassificationStats::default();
    let mut shards = Vec::new();
    for (actual, predicted) in [
        (array![0, 0, 0, 0, 0], array![0, 0, high, 0, 27]),
        (array![high], array![high]),
        (array![27, 3, high], array![3, 0, high - 1]),
    ] {
        for (&a, &p) in actual.iter().zip(&predicted) {
            ordered.partial_fit_one(a, p)?;
        }
        batched.partial_fit(&actual, &predicted)?;
        assert_eq!(batched, ordered);
        shards.push(ClassificationStats::from_batch(&actual, &predicted)?);
    }
    let mut merged = ClassificationStats::default();
    for shard in shards.iter().rev() {
        merged.merge(shard)?;
    }
    merged.merge(&ClassificationStats::default())?;
    assert_eq!(merged, ordered);
    Ok(())
}

#[test]
fn overflow_and_bad_batches_never_commit_a_prefix() -> Result<()> {
    let mut stats = ClassificationStats::default();
    for _ in 1..usize::BITS {
        stats.partial_fit_one(7, 7)?;
        stats.merge(&stats.clone())?;
    }
    assert_eq!(stats.count(), usize::MAX - 1);
    let before = stats.clone();
    let pair = array![1, 2];
    assert!(
        stats
            .partial_fit(&Labels::zeros(0), &Labels::zeros(0))
            .is_err()
    );
    assert!(stats.partial_fit(&pair, &array![1]).is_err());
    assert!(stats.partial_fit(&pair, &pair).is_err());
    assert!(
        stats
            .merge(&ClassificationStats::from_batch(&pair, &pair)?)
            .is_err()
    );
    assert_eq!(stats, before);

    stats.partial_fit_one(7, 7)?;
    let full = stats.clone();
    assert!(stats.partial_fit_one(8, 9).is_err());
    assert_eq!(stats, full);
    assert_eq!(stats.count(), usize::MAX);
    assert_eq!(stats.macro_f1()?, 1.);
    assert_eq!(stats.weighted_f1()?, 1.);
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn checkpoints_resume_with_new_labels_batches_and_merges() -> Result<()> {
    let resume = |state: &ClassificationStats| -> ClassificationStats {
        serde_json::from_slice(&serde_json::to_vec(state).unwrap()).unwrap()
    };
    let high = usize::MAX;
    let mut stats = resume(&ClassificationStats::default());
    stats.partial_fit_one(1, high)?;
    stats = resume(&stats);
    stats.partial_fit(&array![1, high, 7], &array![1, 1, 7])?;
    stats = resume(&stats);
    stats.merge(&ClassificationStats::from_batch(
        &array![8, 8],
        &array![7, high],
    )?)?;
    let whole = ClassificationStats::from_batch(
        &array![1, 1, high, 7, 8, 8],
        &array![high, 1, 1, 7, 7, high],
    )?;
    assert_eq!(resume(&stats), whole);
    Ok(())
}

#[cfg(feature = "serde")]
#[test]
fn checkpoints_reject_inconsistent_totals_and_impossible_assignments() {
    use serde_json::{from_value, json};

    let load = |rows: usize, classes: &[[usize; 3]]| {
        let mut snapshot = json!({"rows": rows, "classes": {}});
        for (label, &[actual, predicted, correct]) in classes.iter().enumerate() {
            snapshot["classes"][label.to_string()] =
                json!({"actual": actual, "predicted": predicted, "correct": correct});
        }
        from_value::<ClassificationStats>(snapshot)
    };
    let reject = |rows, classes: &[[usize; 3]]| {
        assert!(load(rows, classes).is_err(), "{rows} rows, {classes:?}");
    };
    reject(1, &[]);
    reject(0, &[[0, 0, 0]]);
    reject(1, &[[1, 1, 1], [0, 0, 0]]);
    reject(2, &[[1, 2, 1]]);
    reject(2, &[[2, 1, 1]]);
    reject(2, &[[1, 2, 2], [1, 0, 0]]);
    reject(2, &[[2, 1, 2], [0, 1, 0]]);
    // All local bounds and both totals hold, but the other two labels
    // leave only three mistakes for four disjoint errors of label zero.
    reject(6, &[[3, 3, 1], [2, 2, 2], [1, 1, 0]]);
    let max = usize::MAX;
    reject(max, &[[max, max, max], [1, 1, 1]]);
    reject(max, &[[max, max, 0]]);
    // Every row can be a mistake if its two labels differ, even at capacity.
    let mut full = load(max, &[[max, 0, 0], [0, max, 0]]).unwrap();
    assert_eq!(full.weighted_f1(), Ok(0.));
    assert!(full.partial_fit_one(0, 1).is_err());
    assert_eq!(full.support(0), max);
}
