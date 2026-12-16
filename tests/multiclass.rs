use sklearn_rust::{
    Labels, Matrix, Result, array,
    dummy::DummyClassifier,
    linear_model::{LogisticRegression, RidgeClassifier},
    multiclass::{
        BinaryModel, ClassifierModel, OneVsOneClassifier, OneVsRestClassifier,
        OutputCodeClassifier, PairwiseVotes,
    },
    neighbors::KNeighborsClassifier,
};

#[test]
fn rest_binary_threshold_multiclass_tie_and_singleton() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.]];
    let q = array![[1.]];
    let ovr = OneVsRestClassifier::new(DummyClassifier::fit);
    let binary = ovr.fit(&x, &array![7, 2, 7, 2])?;
    assert_eq!(binary.classes(), [2, 7]);
    assert_eq!(binary.decision_function(&q)?, array![[0.5]]);
    assert_eq!(binary.predict_proba(&q)?, array![[0.5, 0.5]]);
    assert_eq!(binary.predict(&q)?, array![2]);

    let multi = ovr.fit(&x, &array![7, 9, 1, 2])?;
    assert_eq!(multi.classes(), [1, 2, 7, 9]);
    assert_eq!(multi.predict_proba(&q)?, Matrix::from_elem((1, 4), 0.25));
    assert_eq!(multi.predict(&q)?, array![1]);
    assert_eq!(multi.score(&x, &array![1, 2, 7, 9])?, 0.25);

    // A partial tie that excludes the first class still goes to the
    // first of the tied maxima (7, not 9), and a unique maximum wins.
    let partial = ovr.fit(
        &array![[0.], [1.], [2.], [3.], [4.]],
        &array![1, 7, 7, 9, 9],
    )?;
    assert_eq!(partial.classes(), [1, 7, 9]);
    assert_eq!(partial.predict(&q)?, array![7]);
    let unique = ovr.fit(&x, &array![7, 9, 9, 1])?;
    assert_eq!(unique.predict(&q)?, array![9]);

    // At the origin all four logits are zero, so independent .5
    // probabilities must be normalized to .25.
    let logits = OneVsRestClassifier::new(LogisticRegression::new().with_fit_intercept(false))
        .fit(&x, &array![7, 9, 1, 2])?;
    assert_eq!(
        logits.predict_proba(&array![[0.]])?,
        Matrix::from_elem((1, 4), 0.25)
    );

    let single = ovr.fit(&q, &array![88])?;
    assert_eq!(single.predict(&q)?, array![88]);
    assert_eq!(single.predict_proba(&q)?, array![[1.]]);
    Ok(())
}

#[test]
fn multilabel_memberships_are_independent_and_allow_constant_columns() -> Result<()> {
    let x = array![[-1.], [1.]];
    let y = array![[1, 0, 0], [1, 1, 0]];
    let ovr = OneVsRestClassifier::new(LogisticRegression::default());
    let m = ovr.fit_multilabel(&x, &y)?;
    assert_eq!(m.predict(&x)?, y);
    assert_eq!(m.predict_proba(&array![[0.]])?, array![[1., 0.5, 0.]]);
    assert_eq!(m.score(&x, &array![[1, 0, 0], [1, 0, 0]])?, 0.5);
    assert!(ovr.fit_multilabel(&x, &array![[0], [2]]).is_err());
    assert!(m.predict(&array![[0., 1.]]).is_err());
    Ok(())
}

struct Margin(f64);
impl ClassifierModel for Margin {
    const HAS_DECISION_FUNCTION: bool = true;
    fn predict(&self, x: &Matrix) -> Result<Labels> {
        Ok(Labels::from_elem(x.nrows(), usize::from(self.0 > 0.)))
    }
    fn decision_function(&self, x: &Matrix) -> Result<Matrix> {
        Ok(Matrix::from_elem((x.nrows(), 1), self.0))
    }
}

#[test]
fn pairwise_cycle_broken_by_signed_confidences() -> Result<()> {
    // A loses to B by 2, beats C by 4; B loses to C by 1.
    let ovo = OneVsOneClassifier::new(|x: &Matrix, y: &Labels| {
        let value = match (x[[0, 0]], x[[1, 0]]) {
            (2., 1.) => 2.,
            (3., 1.) => -4.,
            (2., 3.) => 1.,
            _ => panic!("unexpected pair or row order"),
        };
        assert_eq!(
            y,
            &array![usize::from(value != 1.), usize::from(value == 1.)]
        );
        Ok(Margin(value))
    });
    let model = ovo.fit(&array![[2.], [3.], [1.]], &array![20, 30, 10])?;
    let q = array![[0.]];
    // Each gets one vote. Net margins are +2, +1, -3.
    assert_eq!(
        model.decision_function(&q)?,
        array![[1. + 2. / 9., 1. + 1. / 6., 0.75]]
    );
    assert_eq!(model.predict(&q)?, array![10]);
    Ok(())
}

#[test]
fn streamed_votes_validate_pairs_before_accepting_them() -> Result<()> {
    assert!(PairwiseVotes::new(1, 1).is_err());
    assert!(PairwiseVotes::new(usize::MAX, 2).is_err());
    let mut votes = PairwiseVotes::new(1, 2)?;
    assert!(votes.push(array![2].view(), array![1.].view()).is_err());
    assert!(votes.push(array![1].view(), array![0., 1.].view()).is_err());
    votes.push(array![0].view(), array![0.5].view())?;
    assert!(votes.push(array![1].view(), array![1.].view()).is_err());
    assert_eq!(votes.finish()?, array![[1. / 9.]]);
    let mut missing = PairwiseVotes::new(1, 3)?;
    missing.push(array![1].view(), array![1.].view())?;
    assert!(missing.finish().is_err());
    let mut invalid = PairwiseVotes::new(1, 2)?;
    invalid.push(array![0].view(), array![f64::NAN].view())?;
    assert!(invalid.finish().is_err());
    Ok(())
}

#[test]
fn pairwise_binary_uses_votes_even_with_positive_losing_probability() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.]];
    let ovo = OneVsOneClassifier::new(KNeighborsClassifier::new().with_n_neighbors(3));
    let model = ovo.fit(&x, &array![9, 9, 2, 2])?;
    let q = array![[0.], [3.]];
    let s = model.decision_function(&q)?;
    assert!((s[[0, 0]] - (1. + 2. / 15.)).abs() < 1e-14);
    assert!((s[[1, 0]] - 1. / 12.).abs() < 1e-14);
    assert_eq!(model.predict(&q)?, array![9, 2]);
    assert!(ovo.fit(&x, &array![9, 9, 9, 9]).is_err());
    Ok(())
}

#[test]
fn random_state_zero_codes_constant_bits_and_euclidean_ties() -> Result<()> {
    let x = Matrix::zeros((4, 1));
    let y = array![8, 1, 8, 5];
    let q = array![[0.]];
    // RandomState(0).uniform(size=(3, 4)) > .5 in sorted class order.
    let book = array![[1., 1., 1., 1.], [0., 1., 0., 1.], [1., 0., 1., 1.]];
    let model = OutputCodeClassifier::new(DummyClassifier::fit).fit(&x, &y)?;
    assert_eq!(model.code_book(), &book);
    assert!(matches!(model.estimators()[3], BinaryModel::Constant(true)));
    assert_eq!(model.code_scores(&q)?, array![[0.75, 0.5, 0.75, 1.]]);
    // Squared distances: 3/8, 11/8, 3/8.
    assert_eq!(model.predict(&q)?, array![1]);

    let signed = OutputCodeClassifier::new(RidgeClassifier::default()).fit(&x, &y)?;
    assert_eq!(signed.code_book(), &(book * 2. - 1.));
    assert_eq!(signed.code_scores(&q)?, array![[0.5, 0., 0.5, 1.]]);
    assert_eq!(signed.score(&x, &y)?, 0.25);
    Ok(())
}

#[test]
fn reject_invalid_code_sizes_data_and_base_outputs() -> Result<()> {
    let x = array![[0.], [1.], [2.]];
    let y = array![1, 2, 3];
    let mut ecoc = OutputCodeClassifier::new(DummyClassifier::fit);
    for size in [0.2, -1., f64::NAN, f64::INFINITY, f64::MAX] {
        ecoc.code_size = size;
        assert!(ecoc.fit(&x, &y).is_err());
    }
    ecoc.code_size = 0.5;
    ecoc.random_state = 1;
    let model = ecoc.fit(&x, &y)?;
    assert_eq!(model.code_book(), &array![[0.], [1.], [0.]]);
    assert_eq!(model.predict(&x)?, array![1, 1, 1]);
    let bad = OneVsRestClassifier::new(|_: &Matrix, _: &Labels| Ok(Margin(f64::NAN)));
    assert!(bad.fit(&x, &y)?.predict(&x).is_err());
    assert!(bad.fit(&x, &array![1]).is_err());
    assert!(bad.fit(&array![[f64::NAN]], &array![1]).is_err());
    Ok(())
}
