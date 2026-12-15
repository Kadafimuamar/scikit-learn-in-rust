use sklearn_rust::{
    Array2, Axis, Matrix, Result, Vector, array,
    compose::{
        Column, ColumnTransformer, InverseTransform, MixedData, Output, StandardTargetScaler,
        TransformedTargetRegressor,
    },
    linear_model::{LinearRegression, Ridge},
    multioutput::MultiOutputRegressor,
    pipeline::{FeatureUnion, FitEstimator, FitTransform, Pipeline, Predict, Transform},
};

fn branch(column: usize, scale: bool) -> ColumnTransformer {
    ColumnTransformer::new(
        vec![Column::Numerical {
            columns: vec![column],
            impute: None,
            scale,
        }],
        Output::Dense,
    )
}

#[test]
fn union_order_training_only_and_pipeline() {
    let train = MixedData {
        numerical: array![[1., 10.], [3., 20.], [5., 30.]],
        categorical: Array2::<u8>::zeros((3, 0)),
    };
    let test = MixedData {
        numerical: array![[7., 40.]],
        categorical: Array2::<u8>::zeros((1, 0)),
    };
    let union = FeatureUnion::new(
        branch(1, false),
        FeatureUnion::new(branch(0, true), branch(0, false)),
    );
    let fitted = union.fit(&train).unwrap();
    let z = fitted.transform(&test).unwrap();
    assert_eq!(z[[0, 0]], 40.);
    assert!((z[[0, 1]] - 2.449489742783178).abs() < 1e-12);
    assert_eq!(z[[0, 2]], 7.);
    let pipeline = Pipeline::new(
        union,
        TransformedTargetRegressor::new(StandardTargetScaler, Ridge::new(1.)),
    );
    let fitted = pipeline.fit(&train, &array![2., 4., 6.]).unwrap();
    assert!(fitted.predict(&test).unwrap()[0].is_finite());
}

#[test]
fn linear_regression_and_multioutput_end_pipelines() {
    let mixed = |numerical: Matrix| MixedData {
        categorical: Array2::<u8>::zeros((numerical.nrows(), 0)),
        numerical,
    };
    let train = mixed(array![[1., 4.], [2., -1.], [4., 3.], [7., 0.]]);
    let test = mixed(array![[3., 2.], [10., -5.]]);
    let y = array![[5., 120.], [8., 80.], [14., 140.], [23., 20.]];
    let target = || TransformedTargetRegressor::new(StandardTargetScaler, LinearRegression);

    let single = Pipeline::new(branch(0, true), target())
        .fit(&train, &y.column(0).to_owned())
        .unwrap();
    let p = single.predict(&test).unwrap();
    assert!((p[0] - 11.).abs() < 1e-12 && (p[1] - 32.).abs() < 1e-12);

    let union = || FeatureUnion::new(branch(0, true), branch(1, false));
    let fitted = Pipeline::new(union(), MultiOutputRegressor::new(target()))
        .fit(&train, &y)
        .unwrap();
    let steps = union().fit(&train).unwrap();
    let explicit = MultiOutputRegressor::new(target())
        .fit(&steps.transform(&train).unwrap(), &y)
        .unwrap()
        .predict(&steps.transform(&test).unwrap())
        .unwrap();
    assert_eq!(fitted.predict(&test).unwrap(), explicit);
}

#[test]
fn target_units_distinguish_rounding_from_real_variation() -> Result<()> {
    let a = 1e15_f64;
    let x = array![[0.], [1.]];
    let y = array![[a, 0.], [a.next_up(), 0.125]];
    let target = TransformedTargetRegressor::new(StandardTargetScaler, LinearRegression);
    let fitted = MultiOutputRegressor::new(target).fit(&x, &y)?;
    let models = fitted.estimators();
    assert_eq!(models[0].transformer.scale, 1.);
    assert_eq!(models[1].transformer.scale, 0.0625);
    // In original units both responses rise by 0.125. The transformed
    // regressor sees a different slope in each set of training units.
    assert!((models[0].regressor.coef[0] - 0.125).abs() < 1e-14);
    assert!((models[1].regressor.coef[0] - 2.).abs() < 1e-14);
    let out = fitted.predict(&array![[2.]])?;
    assert_eq!(out[[0, 0]], a + 0.25);
    assert!((out[[0, 1]] - 0.25).abs() < 1e-14);

    let b = 1e12_f64;
    let last = f64::from_bits(b.to_bits() + 9);
    let above_bound = StandardTargetScaler.fit(&array![b, last])?;
    assert_eq!(above_bound.scale, (last - b) / 2.);
    assert_eq!(StandardTargetScaler.fit(&array![0.1, 0.1, 0.1])?.scale, 1.);
    Ok(())
}

#[test]
fn target_scaling_respects_strides_and_checks_both_directions() -> Result<()> {
    let mut y = Matrix::from_shape_fn((8193, 2), |(i, j)| {
        if j == 0 {
            (i % 23) as f64 / 4.
        } else {
            f64::NAN
        }
    })
    .remove_axis(Axis(1));
    y.invert_axis(Axis(0));
    let packed = Vector::from_iter(y.iter().copied());
    let fit = StandardTargetScaler.fit(&y)?;
    let control = StandardTargetScaler.fit(&packed)?;
    assert_eq!((fit.mean, fit.scale), (control.mean, control.scale));
    assert_eq!(fit.transform(&y)?, control.transform(&packed)?);
    assert_eq!(
        fit.inverse_transform(&y)?,
        control.inverse_transform(&packed)?
    );
    y[8192] = f64::INFINITY;
    assert!(StandardTargetScaler.fit(&y).is_err());
    assert!(fit.transform(&y).is_err());
    assert!(fit.inverse_transform(&y).is_err());
    assert!(fit.inverse_transform(&array![f64::MAX]).is_err());
    let tiny = StandardTargetScaler.fit(&array![-0.125, 0.125])?;
    assert!(tiny.transform(&array![f64::MAX]).is_err());
    for bad in [
        Vector::zeros(0),
        array![f64::NAN],
        array![f64::MAX, f64::MAX],
        array![-1e200, 1e200],
    ] {
        assert!(StandardTargetScaler.fit(&bad).is_err());
    }
    Ok(())
}

struct Bad;
struct BadFitted;
impl FitTransform<Matrix> for Bad {
    type Output = Matrix;
    type Fitted = BadFitted;
    fn fit(&self, _: &Matrix) -> Result<BadFitted> {
        Ok(BadFitted)
    }
}
impl Transform<Matrix> for BadFitted {
    type Output = Matrix;
    fn transform(&self, _: &Matrix) -> Result<Matrix> {
        Ok(Matrix::zeros((1, 1)))
    }
}
struct BadRegressor;
impl FitEstimator<Matrix, Vector> for BadRegressor {
    type Fitted = BadRegressor;
    fn fit(&self, _: &Matrix, _: &Vector) -> Result<Self> {
        Ok(BadRegressor)
    }
}
impl Predict<Matrix> for BadRegressor {
    type Output = Vector;
    fn predict(&self, _: &Matrix) -> Result<Vector> {
        Ok(array![0.])
    }
}
#[test]
fn rejects_row_mismatches_and_invalid_targets() {
    let x = array![[1.], [2.]];
    assert!(FeatureUnion::new(Bad, Bad).fit(&x).is_err());
    let one = array![[1.]];
    let union = FeatureUnion::new(Bad, Bad).fit(&one).unwrap();
    assert!(union.transform(&x).is_err());
    let config = TransformedTargetRegressor::new(StandardTargetScaler, BadRegressor);
    assert!(config.fit(&x, &array![1.]).is_err());
    assert!(config.fit(&x, &array![1., f64::NAN]).is_err());
    assert!(
        config
            .fit(&x, &array![1., 2.])
            .unwrap()
            .predict(&x)
            .is_err()
    );
    let constant = config.fit(&x, &array![5., 5.]).unwrap();
    assert_eq!(constant.transformer.scale, 1.);
    assert_eq!(constant.transformer.mean, 5.);
}
