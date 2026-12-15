use sklearn_rust::{
    Axis, Labels, Matrix, Result, Vector, array,
    feature_selection::{RFE, RFECV, SelectFromModel, SequentialFeatureSelector},
};

#[test]
fn elimination_ranking_ties_and_transform() -> Result<()> {
    let x = array![[1., 2., 3., 4.], [5., 6., 7., 8.]];
    let y = array![0., 1.];
    let fit = |x: &Matrix, _: &Vector| Ok(Vector::ones(x.ncols()));
    let importance = |m: &Vector| Ok(m.clone());
    let r = RFE {
        n_features: Some(2),
        step: 1,
    }
    .fit(&x, &y, fit, importance)?;
    assert_eq!(r.indices, [2, 3]);
    assert_eq!(r.ranking, [3, 2, 1, 1]);
    assert_eq!(r.transform(&x)?, array![[3., 4.], [7., 8.]]);
    assert!(r.transform(&array![[1., 2.]]).is_err());
    let model = SelectFromModel { threshold: 1. }.fit(&x, &y, fit, importance)?;
    assert_eq!(model.indices, [0, 1, 2, 3]);
    let model = SelectFromModel { threshold: 2. }.fit(
        &x,
        &y,
        |_: &Matrix, _: &Vector| Ok(array![-3., 1., 2., 0.]),
        importance,
    )?;
    assert_eq!(model.indices, [0, 2]);
    assert_eq!(model.transform(&x)?, array![[1., 3.], [5., 7.]]);
    let stepped = RFE {
        n_features: Some(1),
        step: 2,
    }
    .fit(&x, &y, fit, importance)?;
    assert_eq!(stepped.ranking, [3, 3, 2, 1]);
    assert!(
        RFE {
            n_features: Some(1),
            step: 0
        }
        .fit(&x, &y, fit, importance)
        .is_err()
    );
    Ok(())
}

#[test]
fn cv_is_deterministic_and_fits_only_training_rows() -> Result<()> {
    let x = array![
        [0., 10., 1.],
        [1., 11., 1.],
        [2., 12., 1.],
        [3., 13., 1.],
        [4., 14., 1.],
        [5., 15., 1.]
    ];
    let y = array![0., 1., 2., 3., 4., 5.];
    let fit = |x: &Matrix, y: &Vector| {
        assert_eq!(x.nrows(), y.len());
        Ok(y.clone())
    };
    let importance = |_: &Vector| Ok(array![1., 1., 1.]);
    let score = |trained: &Vector, _: &Matrix, test: &Vector| {
        assert!(test.iter().all(|v| !trained.iter().any(|t| t == v)));
        Ok(1.)
    };
    let s = SequentialFeatureSelector {
        n_features: Some(2),
        backward: false,
        folds: 3,
    };
    assert_eq!(s.fit(&x, &y, fit, score)?.indices, [0, 1]);
    assert_eq!(s.fit(&x, &y, fit, score)?.indices, [0, 1]);
    let backward = SequentialFeatureSelector {
        backward: true,
        ..s
    };
    assert_eq!(backward.fit(&x, &y, fit, score)?.indices, [1, 2]);
    // Use a width-aware importance callback; the final full-data refit is not scored.
    let fit_width = |x: &Matrix, y: &Vector| Ok((x.ncols(), y.clone()));
    let importance_width = |m: &(usize, Vector)| Ok(Vector::ones(m.0));
    let score_width = |m: &(usize, Vector), _: &Matrix, test: &Vector| {
        assert!(test.iter().all(|v| !m.1.iter().any(|t| t == v)));
        Ok(1.)
    };
    let r = RFECV {
        min_features: 1,
        step: 1,
        folds: 3,
    }
    .fit(&x, &y, fit_width, importance_width, score_width)?;
    assert_eq!(r.indices, [2]);
    assert_eq!(r.cv_scores, [1., 1., 1.]);
    assert!(RFE::default().fit(&x, &y, fit, importance).is_err());
    Ok(())
}

#[test]
fn stratified_selection_preserves_labels_and_row_order_for_every_candidate() -> Result<()> {
    // The first two IDs would coincide if routed through f64. The singleton
    // class lands in the last fold, balancing the two extra rows of class A.
    let (a, b) = (usize::MAX, usize::MAX - 1);
    let y = array![a, a, a, a, a, b, b, b, 3];
    let x = Matrix::from_shape_fn((9, 4), |(i, j)| (10 * i + j) as f64);
    let rows = |x: &Matrix, labels: &Labels| {
        let ids: Vec<_> = x.column(0).iter().map(|&v| v as usize / 10).collect();
        assert_eq!(*labels, y.select(Axis(0), &ids));
        ids
    };
    let fit = |x: &Matrix, labels: &Labels| Ok((rows(x, labels), x.ncols()));
    let score = |(train, width): &(Vec<usize>, usize), test: &Matrix, labels: &Labels| {
        let held = rows(test, labels);
        assert!(matches!(held.as_slice(), [0, 1, 5] | [2, 3, 6] | [4, 7, 8]));
        assert!(
            train
                .iter()
                .copied()
                .eq((0..9).filter(|i| !held.contains(i)))
        );
        assert_eq!(*width, test.ncols());
        Ok(1.)
    };
    let r = RFECV {
        min_features: 1,
        step: 2,
        folds: 3,
    }
    .fit_classification(&x, &y, fit, |m| Ok(Vector::ones(m.1)), score)?;
    assert_eq!(r.cv_scores, [1.; 3]); // widths 1, 2, 4
    assert_eq!(r.indices, [3]);
    for backward in [false, true] {
        let s = SequentialFeatureSelector {
            n_features: Some(2),
            backward,
            folds: 3,
        }
        .fit_classification(&x, &y, fit, score)?;
        assert_eq!(s.cv_scores, [1.; 2]);
        assert_eq!(s.indices, if backward { [2, 3] } else { [0, 1] });
    }
    Ok(())
}

#[test]
fn invalid_classification_folds_fail_before_fitting() {
    let fit = |_: &Matrix, _: &Labels| -> Result<()> { panic!("invalid data reached fit") };
    let score = |_: &(), _: &Matrix, _: &Labels| Ok(0.);
    let mut x = Matrix::zeros((6, 2));
    let invalid = |x: &Matrix, y: &Labels| {
        assert!(
            RFECV::default()
                .fit_classification(x, y, fit, |_| Ok(Vector::ones(2)), score)
                .is_err()
        );
        assert!(
            SequentialFeatureSelector::default()
                .fit_classification(x, y, fit, score)
                .is_err()
        );
    };
    invalid(&x, &Labels::zeros(5));
    invalid(&x, &array![0, 0, 0, 1, 1, 1]);
    x[[5, 1]] = f64::NAN;
    invalid(&x, &array![0, 0, 0, 0, 0, 1]);
}

#[test]
fn equal_total_accuracy_prefers_the_narrower_path() -> Result<()> {
    // Both widths score six correct out of twenty. Dividing each fold by
    // five before summing rounds the second path up by one ulp.
    let x = Matrix::from_shape_fn((20, 2), |(i, _)| i as f64);
    let y = Labels::from_shape_fn(20, |i| i / 10);
    let selection = RFECV::default().fit_classification(
        &x,
        &y,
        |train, _| Ok(train.ncols()),
        |&width| Ok(Vector::ones(width)),
        |&width, test, _| {
            let bonus = if width == 1 { 0. } else { 8. };
            Ok(if test[[0, 0]] == bonus { 0.5 } else { 0.25 })
        },
    )?;
    assert_eq!(selection.indices, [1]);
    assert_eq!(selection.cv_scores, [0.3, 0.3]);
    Ok(())
}

#[test]
fn classification_selection_propagates_failed_callbacks() {
    let x = Matrix::zeros((10, 3));
    let y = Labels::from_shape_fn(10, |i| i % 2);
    let failed = RFECV::default().fit_classification(
        &x,
        &y,
        |_, _| Ok(()),
        |_| Err("no importances"),
        |_, _, _| Ok(1.),
    );
    assert!(matches!(failed, Err("no importances")));
    let failed = SequentialFeatureSelector::default().fit_classification(
        &x,
        &y,
        |_, _| Ok(()),
        |_, _, _| Ok(f64::NAN),
    );
    assert!(matches!(failed, Err("validation score must be finite")));
    let overflow = RFECV::default().fit_classification(
        &x,
        &y,
        |train, _| Ok(train.ncols()),
        |&width| Ok(Vector::ones(width)),
        |_, _, _| Ok(f64::MAX),
    );
    assert!(matches!(overflow, Err("validation score must be finite")));
}
