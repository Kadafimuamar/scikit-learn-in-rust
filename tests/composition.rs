use sklearn_rust::{
    Array2, Matrix, Result, Vector, array,
    compose::{
        Column, ColumnTransformer, MixedData, Output, StandardTargetScaler,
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
