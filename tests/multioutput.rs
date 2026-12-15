use sklearn_rust::{
    Array2, Matrix, Result, Vector, array,
    compose::{StandardTargetScaler, TransformedTargetRegressor},
    dummy::DummyClassifier,
    linear_model::{LinearRegression, Ridge},
    multiclass::OneVsRestClassifier,
    multioutput::{MultiOutputClassifier, MultiOutputRegressor, RegressorModel},
};

#[test]
fn independent_ridge_and_uniform_r2() -> Result<()> {
    let x = array![[-1.], [1.]];
    let y = array![[-2., 3.], [2., 3.]];
    let fit = MultiOutputRegressor::new(Ridge::new(2.)).fit(&x, &y)?;
    // Slope = 4 / (2 + alpha) = 1; the second target is constant.
    let p = fit.predict(&x)?;
    assert!((p[[0, 0]] + 1.).abs() < 1e-14);
    assert!((p[[1, 0]] - 1.).abs() < 1e-14);
    assert_eq!(p.column(1), array![3., 3.]);
    // (1 - 2/8 + 1) / 2, or (1 - 2/8 + 0) / 2 for a wrong constant.
    assert!((fit.score(&x, &y)? - 0.875).abs() < 1e-14);
    assert!((fit.score(&x, &array![[-2., 4.], [2., 4.]])? - 0.375).abs() < 1e-14);
    assert!(fit.score(&x, &Matrix::zeros((2, 1))).is_err());
    Ok(())
}

#[test]
fn nested_classifier_preserves_label_spaces_and_scores_whole_rows() -> Result<()> {
    let x = Matrix::zeros((4, 1));
    let y = array![[9, 3, 7], [9, 5, 7], [9, 3, 7], [2, 1, 7]];
    let learner = OneVsRestClassifier::new(DummyClassifier::fit);
    let model = MultiOutputClassifier::new(learner).fit(&x, &y)?;
    assert_eq!(model.classes(), &[vec![2, 9], vec![1, 3, 5], vec![7]]);
    assert_eq!(model.predict(&array![[3.]])?, array![[9, 3, 7]]);
    let p = model.predict_proba(&array![[3.]])?;
    assert_eq!(
        p,
        [
            array![[0.25, 0.75]],
            array![[0.25, 0.5, 0.25]],
            array![[1.]]
        ]
    );
    assert_eq!(model.score(&x, &y)?, 0.5);
    assert!(model.predict_proba(&Matrix::zeros((1, 2))).is_err());
    assert!(model.score(&x, &Array2::zeros((4, 2))).is_err());
    Ok(())
}

#[test]
fn invalid_shapes_and_nonfinite_predictions_are_errors() -> Result<()> {
    struct Bad;
    impl RegressorModel for Bad {
        fn predict(&self, x: &Matrix) -> Result<Vector> {
            Ok(Vector::from_elem(x.nrows(), f64::INFINITY))
        }
    }
    let x = array![[0.], [1.]];
    let learner = MultiOutputRegressor::new(|_: &Matrix, _: &Vector| Ok(Bad));
    assert!(learner.fit(&x, &array![[1.], [f64::NAN]]).is_err());
    assert!(learner.fit(&x, &x)?.predict(&x).is_err());
    let c = MultiOutputClassifier::new(DummyClassifier::fit);
    assert!(c.fit(&x, &Array2::zeros((2, 0))).is_err());
    assert!(c.fit(&x, &array![[1, 2]]).is_err());
    assert!(c.fit(&array![[f64::NAN]], &array![[1]]).is_err());
    Ok(())
}

#[test]
fn target_transformed_outputs_match_separate_fits() -> Result<()> {
    let x = array![
        [-2.4, -1.1],
        [-2.2, 1.6],
        [0.8, 1.9],
        [1.7, -2.2],
        [-0.9, -0.5],
        [-1.6, 0.4],
        [2.3, 0.7],
        [0.7, -1.4],
        [-1.9, -2.0],
        [-0.6, 2.2],
    ];
    let y = array![
        [-1.3, 1012.],
        [0.4, 1047.],
        [1.6, 995.],
        [-0.7, 903.],
        [-0.2, 986.],
        [0.1, 1021.],
        [1.2, 940.],
        [-0.4, 951.],
        [-1.5, 975.],
        [1.1, 1068.],
    ];
    let test = array![[1.5, 1.2], [2.6, -0.9], [-1.7, -1.2]];
    let config = || TransformedTargetRegressor::new(StandardTargetScaler, LinearRegression);
    let model = MultiOutputRegressor::new(config()).fit(&x, &y)?;
    let p = model.predict(&test)?;
    for (j, column) in y.columns().into_iter().enumerate() {
        let single = config().fit(&x, &column.to_owned())?;
        let fitted = &model.estimators()[j].transformer;
        assert_eq!(
            (fitted.mean, fitted.scale),
            (single.transformer.mean, single.transformer.scale)
        );
        assert_eq!(p.column(j), single.predict(&test)?);
    }
    assert!(model.predict(&array![[1.5, 1.2, 0.]]).is_err());
    Ok(())
}
