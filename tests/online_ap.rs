use sklearn_rust::{Labels, Result, Vector, array, metrics::native::average_precision_score};

#[test]
fn every_four_row_ranking_matches_direct_threshold_counts() -> Result<()> {
    for mask in 0_usize..16 {
        let actual = Labels::from_shape_fn(4, |i| (mask >> i) & 1);
        let positives = actual.sum();
        for code in 0_usize..256 {
            let scores = Vector::from_shape_fn(4, |i| [-3., -0., 0., 2.][(code >> (2 * i)) & 3]);
            let (mut expected, mut recall) = (0., 0.);
            for threshold in [2., 0., -3.] {
                let (mut selected, mut hits) = (0, 0);
                for (&label, &score) in actual.iter().zip(&scores) {
                    if score >= threshold {
                        selected += 1;
                        hits += label;
                    }
                }
                if positives > 0 && selected > 0 {
                    let next = hits as f64 / positives as f64;
                    expected += (next - recall) * hits as f64 / selected as f64;
                    recall = next;
                }
            }
            let ap = average_precision_score(&actual, &scores)?;
            assert!((ap - expected).abs() < 1e-15, "{actual:?}, {scores:?}");
        }
    }
    Ok(())
}

#[test]
fn mixed_ties_share_one_precision_under_increasing_transforms() -> Result<()> {
    let actual = array![0, 1, 1, 0, 1, 0];
    let scores = array![5., 2., 0., -0., -0., -4.];
    // One positive enters at 2 (precision 1/2), then two at 0 (precision 3/5).
    let ap = average_precision_score(&actual, &scores)?;
    assert!((ap - (1. / 3. * 0.5 + 2. / 3. * 0.6)).abs() < 1e-15);
    for transformed in [scores.mapv(|x| 4. * x + 9.), scores.mapv(|x| x.powi(3))] {
        assert_eq!(average_precision_score(&actual, &transformed)?, ap);
    }
    Ok(())
}

#[test]
fn adjacent_finite_scores_are_distinct_even_at_the_extremes() -> Result<()> {
    let actual = array![0, 1];
    for low in [f64::MIN, 0_f64.next_down(), 0., 1., f64::MAX.next_down()] {
        let high = low.next_up();
        assert_eq!(average_precision_score(&actual, &array![low, high])?, 1.);
        assert_eq!(average_precision_score(&actual, &array![high, low])?, 0.5);
    }
    Ok(())
}

#[test]
fn constant_scores_recover_prevalence_even_with_rare_positives() -> Result<()> {
    let mut actual = Labels::zeros(4096);
    actual[1] = 1;
    actual[4094] = 1;
    let mut scores = Vector::from_elem(actual.len(), -7.);
    let prevalence = 2. / 4096.;
    assert_eq!(average_precision_score(&actual, &scores)?, prevalence);
    scores[1] = 4.;
    scores[4094] = -8.;
    assert_eq!(
        average_precision_score(&actual, &scores)?,
        (1. + prevalence) / 2.
    );
    Ok(())
}

#[test]
fn one_class_is_valid_but_still_requires_finite_scores() -> Result<()> {
    for label in [0, 1] {
        for scores in [array![-1.], array![2., -0., -1., 0., 2.]] {
            let actual = Labels::from_elem(scores.len(), label);
            assert_eq!(average_precision_score(&actual, &scores)?, label as f64);
        }
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(average_precision_score(&array![label, label], &array![0., bad]).is_err());
        }
    }
    Ok(())
}

#[test]
fn rejects_empty_mismatched_and_nonbinary_inputs() {
    assert!(average_precision_score(&Labels::zeros(0), &Vector::zeros(0)).is_err());
    assert!(average_precision_score(&array![1], &array![0., 1.]).is_err());
    assert!(average_precision_score(&array![1, 0], &array![0.]).is_err());
    for bad in [2, usize::MAX] {
        assert!(average_precision_score(&array![1, bad], &array![0., 1.]).is_err());
    }
}
