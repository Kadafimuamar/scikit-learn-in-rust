use sklearn_rust::{
    Labels, Matrix, Result, array,
    linear_model::{LogisticRegression, RidgeClassifier},
    multiclass::{Classifier, ClassifierModel},
    multioutput::MultiOutputClassifier,
    neighbors::{FittedKNeighborsClassifier, KNeighborsClassifier},
    pipeline::{ClassifierStep, FitEstimator, FitTransform, Pipeline, Predict, Transform},
    preprocessing::StandardScaler,
    tree::DecisionTreeClassifier,
};
use std::{cell::Cell, rc::Rc};

struct Scale;
struct Scaled(StandardScaler);

impl FitTransform<Matrix> for Scale {
    type Output = Matrix;
    type Fitted = Scaled;
    fn fit(&self, x: &Matrix) -> Result<Scaled> {
        Ok(Scaled(StandardScaler::fit(x)?))
    }
}
impl Transform<Matrix> for Scaled {
    type Output = Matrix;
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        self.0.transform(x)
    }
}

fn data() -> (Matrix, Labels, Matrix) {
    (
        array![
            [-3., 10.],
            [-2., 14.],
            [-1., 20.],
            [1., 30.],
            [2., 40.],
            [3., 50.]
        ],
        array![7, 7, 7, 42, 42, 42],
        array![[-4., 6.], [4., 55.], [0.5, 25.]],
    )
}

fn check_native<C, M>(config: C) -> Result<()>
where
    C: Classifier + FitEstimator<Matrix, Labels, Fitted = M>,
    M: Predict<Matrix, Output = Labels>,
{
    let (x, y, query) = data();
    let scaler = StandardScaler::fit(&x)?;
    let explicit = Classifier::fit(&config, &scaler.transform(&x)?, &y)?;
    let expected = ClassifierModel::predict(&explicit, &scaler.transform(&query)?)?;
    let pipeline = Pipeline::new(Scale, config).fit(&x, &y)?;
    assert_eq!(pipeline.predict(&query)?, expected);
    assert!(pipeline.predict(&Matrix::zeros((2, 3))).is_err());
    Ok(())
}

#[test]
fn native_classifiers_end_dense_pipelines() -> Result<()> {
    check_native(LogisticRegression::new())?;
    check_native(RidgeClassifier::default())?;
    check_native(KNeighborsClassifier::new().with_n_neighbors(1))?;
    check_native(DecisionTreeClassifier::new())?;
    Ok(())
}

// This model intentionally implements labels only and is not Send or Sync.
struct HardOnly {
    model: FittedKNeighborsClassifier,
    fits: Rc<Cell<usize>>,
}
impl ClassifierModel for HardOnly {
    fn predict(&self, x: &Matrix) -> Result<Labels> {
        assert!(self.fits.get() > 0);
        self.model.predict(x)
    }
}

fn assert_labels_only<M: ClassifierModel>(model: &M, query: &Matrix) {
    assert!(!M::HAS_DECISION_FUNCTION);
    assert!(model.decision_function(query).is_err());
    assert!(model.predict_proba(query).is_err());
}

#[test]
fn hard_prediction_closure_pipeline_nests_in_multioutput_without_thread_bounds() -> Result<()> {
    let (x, y, query) = data();
    let targets = sklearn_rust::Array2::from_shape_fn((x.nrows(), 2), |(i, j)| {
        if j == 0 {
            y[i]
        } else if y[i] == 7 {
            99
        } else {
            3
        }
    });
    let fits = Rc::new(Cell::new(0));
    let fit_count = Rc::clone(&fits);
    let train = move |x: &Matrix, y: &Labels| {
        fit_count.set(fit_count.get() + 1);
        Ok(HardOnly {
            model: KNeighborsClassifier::new().with_n_neighbors(1).fit(x, y)?,
            fits: Rc::clone(&fit_count),
        })
    };
    let pipeline = Pipeline::new(Scale, ClassifierStep::new(train));
    let model = MultiOutputClassifier::new(pipeline).fit(&x, &targets)?;
    assert_eq!(fits.get(), 2);
    let scaler = StandardScaler::fit(&x)?;
    let train = scaler.transform(&x)?;
    let held_out = scaler.transform(&query)?;
    let actual = model.predict(&query)?;
    for j in 0..2 {
        let explicit = KNeighborsClassifier::new()
            .with_n_neighbors(1)
            .fit(&train, &targets.column(j).to_owned())?;
        assert_eq!(actual.column(j), explicit.predict(&held_out)?);
        assert_labels_only(&model.estimators()[j], &query);
    }
    assert!(model.predict_proba(&query).is_err());
    assert!(model.predict(&Matrix::zeros((2, 3))).is_err());
    Ok(())
}

#[test]
fn probabilistic_final_step_does_not_implicitly_advertise_pipeline_probabilities() -> Result<()> {
    let (x, y, query) = data();
    let pipeline = Pipeline::new(Scale, LogisticRegression::new()).fit(&x, &y)?;
    assert!(
        pipeline
            .estimator
            .predict_proba(&pipeline.transformer.transform(&query)?)
            .is_ok()
    );
    assert_labels_only(&pipeline, &query);
    Ok(())
}
