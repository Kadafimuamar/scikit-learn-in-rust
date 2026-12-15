use crate::{
    Axis, Labels, Matrix, Result, Vector, check,
    dummy::DummyClassifier,
    linear_model::{LogisticModel, LogisticRegression, RidgeClassifier, RidgeDecision},
    naive_bayes::GaussianNB,
    neighbors::{FittedKNeighborsClassifier, KNeighborsClassifier},
    tree::{DecisionTreeClassifier, FittedDecisionTreeClassifier},
};

/// Train a fresh single-output model. Also implemented by fit functions
/// such as `GaussianNB::fit` and closures returning a [`ClassifierModel`].
pub trait Classifier {
    type Model: ClassifierModel;
    fn fit(&self, x: &Matrix, y: &Labels) -> Result<Self::Model>;
}

impl<M: ClassifierModel, F: Fn(&Matrix, &Labels) -> Result<M>> Classifier for F {
    type Model = M;
    fn fit(&self, x: &Matrix, y: &Labels) -> Result<M> {
        self(x, y)
    }
}

/// Return original class IDs from `predict`. For binary reductions the
/// preferred response is a one-column signed margin for the larger ID;
/// otherwise supply probabilities in increasing class-ID order.
pub trait ClassifierModel {
    /// Set this when implementing `decision_function`. Determines the
    /// coding alphabet before the first output-code model is trained.
    const HAS_DECISION_FUNCTION: bool = false;

    fn predict(&self, x: &Matrix) -> Result<Labels>;

    fn decision_function(&self, _x: &Matrix) -> Result<Matrix> {
        Err("classifier does not provide decision scores")
    }

    fn predict_proba(&self, _x: &Matrix) -> Result<Matrix> {
        Err("classifier does not provide probabilities")
    }
}

macro_rules! classifier {
    ($config:ty, $model:ty) => {
        impl Classifier for $config {
            type Model = $model;
            fn fit(&self, x: &Matrix, y: &Labels) -> Result<Self::Model> {
                self.fit(x, y)
            }
        }
        impl crate::pipeline::FitEstimator<Matrix, Labels> for $config {
            type Fitted = $model;
            fn fit(&self, x: &Matrix, y: &Labels) -> Result<Self::Fitted> {
                Classifier::fit(self, x, y)
            }
        }
        impl crate::pipeline::Predict<Matrix> for $model {
            type Output = Labels;
            fn predict(&self, x: &Matrix) -> Result<Labels> {
                ClassifierModel::predict(self, x)
            }
        }
    };
}

classifier!(LogisticRegression, LogisticModel);
classifier!(RidgeClassifier, RidgeDecision);
classifier!(KNeighborsClassifier, FittedKNeighborsClassifier);
classifier!(DecisionTreeClassifier, FittedDecisionTreeClassifier);

macro_rules! probabilistic {
    ($model:ty) => {
        impl ClassifierModel for $model {
            fn predict(&self, x: &Matrix) -> Result<Labels> {
                self.predict(x)
            }
            fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
                self.predict_proba(x)
            }
        }
    };
}

probabilistic!(DummyClassifier);
probabilistic!(GaussianNB);
probabilistic!(FittedDecisionTreeClassifier);
probabilistic!(FittedKNeighborsClassifier);

impl ClassifierModel for LogisticModel {
    const HAS_DECISION_FUNCTION: bool = true;
    fn predict(&self, x: &Matrix) -> Result<Labels> {
        self.predict(x)
    }
    fn decision_function(&self, x: &Matrix) -> Result<Matrix> {
        self.decision_function(x)
    }
    fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        self.predict_proba(x)
    }
}

impl ClassifierModel for RidgeDecision {
    const HAS_DECISION_FUNCTION: bool = true;
    fn predict(&self, x: &Matrix) -> Result<Labels> {
        self.predict(x)
    }
    fn decision_function(&self, x: &Matrix) -> Result<Matrix> {
        self.decision_function(x)
    }
}

pub(crate) fn probabilities<M: ClassifierModel>(
    model: &M,
    x: &Matrix,
    count: usize,
) -> Result<Matrix> {
    let p = model.predict_proba(x)?;
    if p.dim() != (x.nrows(), count) || p.iter().any(|v| !(0.0..=1.0).contains(v)) {
        return Err("invalid classifier probabilities");
    }
    Ok(p)
}

pub(crate) fn margin<M: ClassifierModel>(model: &M, x: &Matrix) -> Result<Vector> {
    let scores = model.decision_function(x)?;
    check(&scores, 1)?;
    if scores.nrows() != x.nrows() {
        return Err("expected one binary score per sample");
    }
    Ok(scores.index_axis_move(Axis(1), 0))
}

/// A constant indicator/code column needs no base fit.
pub enum BinaryModel<M> {
    Constant(bool),
    Fitted(M),
}

impl<M: ClassifierModel> BinaryModel<M> {
    pub(crate) fn fit(base: &impl Classifier<Model = M>, x: &Matrix, y: &Labels) -> Result<Self> {
        if y.iter().all(|&v| v == y[0]) {
            Ok(Self::Constant(y[0] == 1))
        } else {
            base.fit(x, y).map(Self::Fitted)
        }
    }

    pub(crate) fn response(&self, x: &Matrix, probability: bool) -> Result<Vector> {
        match self {
            Self::Constant(value) => {
                let low = if probability { 0. } else { -1. };
                Ok(Vector::from_elem(x.nrows(), if *value { 1. } else { low }))
            }
            Self::Fitted(model) if probability => {
                Ok(probabilities(model, x, 2)?.index_axis_move(Axis(1), 1))
            }
            Self::Fitted(model) => margin(model, x),
        }
    }
}
