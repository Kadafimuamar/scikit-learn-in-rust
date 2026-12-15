"""Estimator protocol checks: parameters, tags and label validation against scikit-learn."""
import inspect
import subprocess
import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import sklearn_rust as rust

pytest.importorskip("sklearn")
from sklearn import ensemble, linear_model, multioutput, naive_bayes, preprocessing
from sklearn.base import get_tags
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_val_score
from sklearn.utils import all_estimators

REFERENCE = dict(all_estimators())


def _build(cls, inner, scaler):
    args = {}
    for p in inspect.signature(cls).parameters.values():
        if p.name in ("estimator", "base_estimator"):
            args[p.name] = inner()
        elif p.default is not p.empty or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        elif p.name in ("estimators", "steps"):
            args[p.name] = [("inner", inner())]
        elif p.name == "transformer_list":
            args[p.name] = [("scale", scaler())]
        elif p.name == "transformers":
            args[p.name] = [("keep", "passthrough", [0])]
        elif p.name in ("param_grid", "param_distributions"):
            args[p.name] = {}
        else:
            args[p.name] = None
    return cls(**args)


def test_import_does_not_load_sklearn():
    code = "import sys, sklearn_rust; print('sklearn' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


# Tracked in #162 and #165.
PORT_GAPS = {
    "sparse": frozenset("""
        AdaBoostClassifier AdaBoostRegressor BaggingClassifier BaggingRegressor BernoulliRBM Binarizer
        CalibratedClassifierCV ClassifierChain ColumnTransformer DBSCAN DecisionTreeClassifier
        DecisionTreeRegressor DummyClassifier DummyRegressor ExtraTreeClassifier ExtraTreeRegressor
        ExtraTreesClassifier ExtraTreesRegressor GradientBoostingClassifier GradientBoostingRegressor
        GridSearchCV IsolationForest KNeighborsClassifier KNeighborsRegressor KNeighborsTransformer LinearSVC
        LinearSVR LocalOutlierFactor MaxAbsScaler MissingIndicator MLPClassifier MLPRegressor
        MultiOutputClassifier MultiOutputRegressor NearestCentroid NearestNeighbors Normalizer NuSVC NuSVR
        OneClassSVM OneVsOneClassifier OneVsRestClassifier OutputCodeClassifier PCA RadiusNeighborsClassifier
        RadiusNeighborsRegressor RadiusNeighborsTransformer RandomForestClassifier RandomForestRegressor
        RandomizedSearchCV RandomTreesEmbedding RegressorChain RFE RFECV SelectFromModel
        SequentialFeatureSelector SimpleImputer StackingClassifier StackingRegressor SVC SVR
        TransformedTargetRegressor TSNE TunedThresholdClassifierCV VarianceThreshold VotingClassifier
        VotingRegressor
    """.split()),
    "allow_nan": frozenset(
        "IsolationForest MaxAbsScaler MinMaxScaler RobustScaler StandardScaler VarianceThreshold".split()),
    "transformer": frozenset({"VotingClassifier", "VotingRegressor"}),
}


def _capabilities(estimator):
    tags = get_tags(estimator)
    return {
        "estimator_type": tags.estimator_type,
        "target_required": tags.target_tags.required,
        "transformer": tags.transformer_tags is not None,
        "classifier": tags.classifier_tags is not None,
        "regressor": tags.regressor_tags is not None,
        "sparse": tags.input_tags.sparse,
        "allow_nan": tags.input_tags.allow_nan,
    }


@pytest.mark.parametrize("name", sorted(n for n in rust.__all__ if n in REFERENCE))
def test_tags_match_reference(name):
    for inner in ("LogisticRegression", "Ridge"):
        ours = _capabilities(_build(getattr(rust, name), getattr(rust, inner), rust.StandardScaler))
        expected = _capabilities(_build(REFERENCE[name], getattr(linear_model, inner), preprocessing.StandardScaler))
        for field, names in PORT_GAPS.items():
            if name in names:
                assert expected[field], f"scikit-learn no longer declares {field} for {name}"
                expected[field] = False
        assert ours == expected, inner


@pytest.mark.parametrize("wrap", [
    lambda inner: rust.Pipeline([("model", inner)]),
    lambda inner: rust.FrozenEstimator(inner),
    lambda inner: rust.SelfTrainingClassifier(inner),
    lambda inner: rust.FixedThresholdClassifier(inner),
], ids=["Pipeline", "FrozenEstimator", "SelfTrainingClassifier", "FixedThresholdClassifier"])
def test_meta_estimators_report_inner_sparse_support(wrap):
    assert get_tags(wrap(rust.LogisticRegression())).input_tags.sparse
    assert not get_tags(wrap(rust.DecisionTreeClassifier())).input_tags.sparse


@pytest.mark.parametrize("selector", ["RFE", "RFECV"])
@pytest.mark.parametrize("model", ["LogisticRegression", "Ridge"])
def test_recursive_selectors_predict_and_score_held_out_rows(selector, model):
    x = np.array([[0., -2.], [0., -1.], [0., 1.], [0., 2.]] * 2)
    query = np.array([[3., -1.5], [-2., 1.5]])
    classifier = model == "LogisticRegression"
    y = np.where(x[:, 1] > 0, "high", "low") if classifier else 2 * x[:, 1]
    target = ["low", "low"] if classifier else [-3., 3.]
    opts = {"cv": 2} if selector == "RFECV" else {"n_features_to_select": 1}
    expected = REFERENCE[selector](getattr(linear_model, model)(), **opts).fit(x, y)
    actual = getattr(rust, selector)(getattr(rust, model)(), **opts)
    with pytest.raises(ValueError, match="fit"):
        actual.predict(query)
    actual.fit(x, y)
    assert_array_equal(actual.get_support(), [False, True])
    if classifier:
        assert_array_equal(actual.classes_, expected.classes_)
        assert_array_equal(actual.predict(query), expected.predict(query))
    else:
        assert not hasattr(actual, "classes_")
        assert_allclose(actual.predict(query), expected.predict(query))
    assert_allclose(actual.score(query, target), expected.score(query, target))
    with pytest.raises(ValueError):
        actual.predict(query[:, :1])


def test_grid_search_does_not_stratify_multioutput_targets():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(30, 3))
    y = np.column_stack([x[:, 0] > 0, x[:, 1] > 0]).astype(int)
    for ours, ref in ((rust.MultiOutputClassifier(rust.LogisticRegression()),
                       multioutput.MultiOutputClassifier(rust.LogisticRegression())),
                      (rust.ClassifierChain(rust.LogisticRegression()),
                       multioutput.ClassifierChain(rust.LogisticRegression()))):
        search = rust.GridSearchCV(ours, {}, cv=3).fit(x, y)
        expected = cross_val_score(ref, x, y, cv=KFold(3))
        assert_allclose(search.cv_results_["mean_test_score"], [expected.mean()])


def test_cross_val_score_stratifies_classifiers():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 3))
    y = np.repeat([0, 1], 30)
    x[y == 1] += 1.5
    model = rust.LogisticRegression()
    assert_array_equal(cross_val_score(model, x, y, cv=3),
                       cross_val_score(model, x, y, cv=StratifiedKFold(3)))


def _stack_members():
    return [("small", rust.Ridge(alpha=0.1)), ("large", rust.Ridge(alpha=10.0))]


def test_stacking_params_match_reference():
    members, final = _stack_members(), rust.Ridge()
    ours = rust.StackingRegressor(members, final, cv=3)
    ref = ensemble.StackingRegressor(members, final, cv=3)
    for deep in (False, True):
        expected = ref.get_params(deep=deep)
        for key in ("n_jobs", "passthrough", "verbose"):
            del expected[key]
        assert ours.get_params(deep=deep) == expected


def test_stacking_grid_search_matches_reference():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(45, 4))
    y = x @ np.array([1.0, -2.0, 0.5, 0.0]) + rng.normal(scale=0.3, size=45)
    grid = {"final_estimator__alpha": [0.01, 1.0, 100.0], "small__alpha": [0.1, 5.0]}
    ref = GridSearchCV(ensemble.StackingRegressor(_stack_members(), rust.Ridge(), cv=3), grid, cv=3).fit(x, y)
    for search in (rust.GridSearchCV, GridSearchCV):
        ours = search(rust.StackingRegressor(_stack_members(), rust.Ridge(), cv=3), grid, cv=3).fit(x, y)
        assert list(ours.cv_results_["params"]) == list(ref.cv_results_["params"])
        assert_allclose(ours.cv_results_["mean_test_score"], ref.cv_results_["mean_test_score"], rtol=1e-10)
        assert ours.best_params_ == ref.best_params_


@pytest.mark.parametrize("fit", [
    lambda m, x: m.fit(x, [0.5, 1.5] * 3),
    lambda m, x: m.partial_fit(x, [0.5] * 6, classes=[0.5, 1.5]),
    lambda m, x: m.partial_fit(x, [0, 1, 2] * 2, classes=[0, 1]),
], ids=["continuous-fit", "continuous-classes", "unknown-label"])
def test_gaussian_nb_rejects_labels_like_reference(fit):
    x = np.random.default_rng(2).normal(size=(6, 2))
    with pytest.raises(ValueError):
        fit(naive_bayes.GaussianNB(), x)
    with pytest.raises(ValueError):
        fit(rust.GaussianNB(), x)


def test_gaussian_nb_accepts_integral_float_labels():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(20, 2))
    y = np.where(x[:, 0] > 0, 2.0, 1.0)
    ours, ref = rust.GaussianNB().fit(x, y), naive_bayes.GaussianNB().fit(x, y)
    assert_array_equal(ours.classes_, ref.classes_)
    assert_array_equal(ours.predict(x), ref.predict(x))
