// Check the migration paths as an external user of `full`. The native
// imports are compiled independently in `cargo xtask catalog`.
#[cfg(feature = "full")]
#[allow(unused_imports)]
use sklearn_rust::{
    calibration::backend::{CalibratedClassifierCV, CalibrationMethod},
    compose::{BackendTransformedTargetRegressor, backend::ColumnTransformer},
    covariance::backend::{EmpiricalCovariance, ledoit_wolf},
    decomposition::backend::{PLSRegression, Umap},
    ensemble::backend::{
        AdaBoostClassifier, AdaBoostRegressor, BaggingClassifier, BaggingRegressor,
        HistGradientBoostingClassifier, HistGradientBoostingRegressor, IsolationForest,
        RandomForestClassifier, RandomTreesEmbedding, VotingClassifier,
    },
    feature_selection::backend::{RFE, RFECV, SelectFromModel, SequentialFeatureSelector},
    gaussian_process::backend::{GaussianProcessClassifier, GaussianProcessRegressor},
    metrics::backend::{Average, f1_score as backend_f1_score},
    mixture::backend::{BayesianGaussianMixture, GaussianMixture},
    model_selection::backend::{
        FixedThresholdClassifier, GridSearchCV, KFold, RandomizedSearchCV,
        TunedThresholdClassifierCV,
    },
    multiclass::backend::{OneVsOneClassifier, OneVsRestClassifier, OutputCodeClassifier},
    multioutput::backend::{
        ClassifierChain, MultiOutputClassifier, MultiOutputRegressor, RegressorChain,
    },
    neighbors::backend::{KNeighborsClassifier, balltree, kdtree},
    neural_network::backend::{BernoulliRBM, MLPClassifier, MLPRegressor},
    pipeline::{BackendFeatureUnion, backend::Pipeline},
    svm::backend::{LinearSVC, LinearSVR, NuSVC, NuSVR, OneClassSVM, SVC, SVR},
    tree::backend::{DecisionTreeClassifier, ExtraTreeRegressor},
};

#[test]
fn project_then_classify_held_out_rows() -> std::result::Result<(), Box<dyn std::error::Error>> {
    // Combining these two globs used to make both classifier names ambiguous
    // with `full`. The native F1 signature takes a positive class label.
    use sklearn_rust::{
        array, decomposition::PCA, ensemble::*, linear_model::LogisticRegression, metrics::*,
        tree::*,
    };
    let x = array![
        [-4., -4.],
        [-3., -3.],
        [-2., -2.],
        [2., 2.],
        [3., 3.],
        [4., 4.]
    ];
    let y = array![0usize, 0, 0, 1, 1, 1];
    let pca = PCA::new(1).fit(&x, &())?;
    let z = pca.transform(&x)?;
    let test = pca.transform(&array![[-2.5, -2.5], [2.5, 2.5]])?;
    let forest = RandomForestClassifier::new()
        .with_n_estimators(32)
        .with_random_state(19);
    let expected = array![0usize, 1];
    assert_eq!(forest.fit(&z, &y)?.predict(&test)?, expected);
    let tree = DecisionTreeClassifier::new().fit(&z, &y)?;
    assert_eq!(f1_score(&expected, &tree.predict(&test)?, 1)?, 1.);
    assert_eq!(
        LogisticRegression::new().fit(&z, &y)?.predict(&test)?,
        expected
    );
    Ok(())
}
