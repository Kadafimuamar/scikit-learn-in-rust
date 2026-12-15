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
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.utils import all_estimators
from sklearn.utils.validation import check_is_fitted

REFERENCE = dict(all_estimators())


@pytest.mark.parametrize("name", [
    "LogisticRegression", "LogisticRegressionCV", "RidgeClassifier", "RidgeClassifierCV",
    "DecisionTreeClassifier", "ExtraTreeClassifier", "RandomForestClassifier",
    "ExtraTreesClassifier", "SGDClassifier", "Perceptron",
])
def test_class_weight_keys_use_original_labels_and_allow_partial_coverage(name):
    x = np.arange(36.).reshape(-1, 1)
    y = np.repeat([7, 29, 103], 12)
    opts = {"random_state": 7} if name.startswith(("Decision", "Extra", "Random", "SGD", "Perceptron")) else {}
    if name in ("RandomForestClassifier", "ExtraTreesClassifier"):
        opts["n_estimators"] = 3
    if name == "LogisticRegressionCV":
        opts.update(alphas=[1.], cv=2, max_iter=500)
    for cls in (REFERENCE[name], getattr(rust, name)):
        for weights, missing in [({"7": 2., "29": 3.}, [7, 29, 103]), ({29: 3., 19: 2.}, [7, 103])]:
            with pytest.raises(ValueError, match="class_weight") as err:
                cls(class_weight=weights, **opts).fit(x, y)
            assert str(missing) in str(err.value)
        partial = cls(class_weight={29: 3.}, **opts).fit(x, y)
        # Extra keys are ignored when every observed class already has a weight.
        complete = cls(class_weight={7: 1., 29: 3., 103: 1., 19: 0.}, **opts).fit(x, y)
        assert_array_equal(partial.predict(x), complete.predict(x))


@pytest.mark.parametrize("name", ["SGDClassifier", "Perceptron"])
def test_incremental_class_weights_use_declaration_even_when_a_class_is_absent(name):
    x = [[1.], [-1.], [2.]]
    for cls in (REFERENCE[name], getattr(rust, name)):
        model = cls(class_weight={"late": 3.}, shuffle=False)
        model.partial_fit(x, ["now"] * 3, classes=["now", "late"])
        assert_array_equal(model.classes_, ["late", "now"])
        before = model.decision_function(x).copy()
        model.set_params(class_weight={"typo": 3.})
        with pytest.raises(ValueError, match="class_weight"):
            model.partial_fit(x, ["late"] * 3)
        assert_array_equal(model.decision_function(x), before)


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


def test_shared_scalar_defaults_match_reference():
    """Check public defaults, including sentinels resolved only during fit."""
    scalar = (type(None), str, int, float)
    differences = []
    for name in sorted(set(rust.__all__) & REFERENCE.keys()):
        ours = _build(getattr(rust, name), rust.Ridge, rust.StandardScaler).get_params(deep=False)
        ref = _build(REFERENCE[name], linear_model.Ridge, preprocessing.StandardScaler).get_params(deep=False)
        for key in sorted(ours.keys() & ref.keys()):
            a, b = ours[key], ref[key]
            if isinstance(a, scalar) and isinstance(b, scalar) and not np.array_equal(a, b):
                if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
                    continue
                differences.append(f"{name}.{key}: {a!r} vs {b!r}")
    assert not differences, "\n".join(differences)


@pytest.mark.parametrize("name", ["MinCovDet", "EllipticEnvelope", "NeighborhoodComponentsAnalysis"])
def test_seed_checked_before_initialization(name):
    x = np.random.default_rng(174).normal(size=(64, 3))
    y = np.arange(len(x)) % 2
    model = getattr(rust, name)()
    for seed in (-1, 2**32, 5.5):
        with pytest.raises(ValueError):
            REFERENCE[name](random_state=seed).fit(x, y)
        with pytest.raises(ValueError, match="random_state|32-bit seed"):
            model.set_params(random_state=seed).fit(x, y)


def test_native_random_state_advances_on_fit_and_is_cloned_independently():
    from sklearn.base import clone
    x = np.random.default_rng(174).normal(size=(512, 8))
    y = x[:, 0] - x[:, 3]
    stream = np.random.RandomState(20)
    control = np.random.RandomState(20)
    tree = rust.ExtraTreeRegressor(max_depth=3, random_state=stream)
    independent = clone(tree)
    first = tree.fit(x, y).apply(x)
    second = tree.fit(x, y).apply(x)
    assert not np.array_equal(first, second)
    assert_array_equal(independent.fit(x, y).apply(x), first)
    control.randint(2**32, size=2, dtype=np.int64)
    assert stream.randint(2**32) == control.randint(2**32)


def test_import_does_not_load_sklearn():
    code = "import sys, sklearn_rust; print('sklearn' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


# Tracked in #162.
PORT_GAPS = {
    "sparse": frozenset("""
        AdaBoostClassifier AdaBoostRegressor BaggingClassifier BaggingRegressor Binarizer
        CalibratedClassifierCV ClassifierChain ColumnTransformer DBSCAN DecisionTreeClassifier
        DecisionTreeRegressor DummyClassifier DummyRegressor ExtraTreeClassifier ExtraTreeRegressor
        ExtraTreesClassifier ExtraTreesRegressor GradientBoostingClassifier GradientBoostingRegressor
        GridSearchCV IsolationForest KNeighborsClassifier KNeighborsRegressor KNeighborsTransformer LinearSVC
        LinearSVR LocalOutlierFactor MaxAbsScaler MissingIndicator
        MultiOutputClassifier MultiOutputRegressor NearestCentroid NearestNeighbors Normalizer NuSVC NuSVR
        OneClassSVM OneVsOneClassifier OneVsRestClassifier OutputCodeClassifier RadiusNeighborsClassifier
        RadiusNeighborsRegressor RadiusNeighborsTransformer RandomForestClassifier RandomForestRegressor
        RandomizedSearchCV RandomTreesEmbedding RegressorChain RFE RFECV SelectFromModel
        SequentialFeatureSelector SimpleImputer StackingClassifier StackingRegressor SVC SVR
        TransformedTargetRegressor TunedThresholdClassifierCV
    """.split()),
    "allow_nan": frozenset(
        "IsolationForest MaxAbsScaler MinMaxScaler RobustScaler StandardScaler".split()),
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


def test_multioutput_classifier_pipeline_keeps_input_width_and_label_sets():
    from sklearn.feature_selection import VarianceThreshold
    from sklearn.neighbors import KNeighborsClassifier

    x = [[0., 5.], [1., 5.], [2., 5.], [3., 5.]]
    y = [[7, 2], [7, 8], [42, 2], [42, 8]]
    q = [[0.9, 1e6], [2.2, -1e6]]
    pipeline = rust.Pipeline([("keep", rust.VarianceThreshold()),
                              ("vote", rust.KNeighborsClassifier(1))])
    assert not hasattr(pipeline, "classes_")
    ref = multioutput.MultiOutputClassifier(
        make_pipeline(VarianceThreshold(), KNeighborsClassifier(1))
    ).fit(x, y)
    model = rust.MultiOutputClassifier(pipeline).fit(x, y)
    assert_array_equal(model.predict(q), ref.predict(q))
    for i, fitted in enumerate(model.estimators_):
        assert_array_equal(fitted.classes_, ref.classes_[i])
        assert fitted.n_features_in_ == 2
        assert fitted.named_steps["vote"].n_features_in_ == 1
    assert_array_equal(model.predict_proba(q), ref.predict_proba(q))
    assert not hasattr(pipeline, "classes_")


def test_pipeline_and_frozen_status_follow_the_wrapped_estimator():
    classifier = rust.RidgeClassifier()
    pipeline = rust.Pipeline([("model", classifier), ("skip", "passthrough")])
    frozen = rust.FrozenEstimator(pipeline)
    for wrapper in (pipeline, frozen):
        with pytest.raises(NotFittedError):
            check_is_fitted(wrapper)
    classifier.fit([[0.], [1.]], [3, 7])
    check_is_fitted(frozen)
    check_is_fitted(pipeline)
    check_is_fitted(rust.Pipeline([("skip", "passthrough")]))
    assert not hasattr(pipeline, "classes_")
    assert not hasattr(rust.Pipeline([]), "n_features_in_")
    assert not hasattr(rust.Pipeline([("reg", rust.Ridge())]), "classes_")


def test_missing_fit_is_catchable_and_learned_bayes_attributes_are_absent():
    with pytest.raises(NotFittedError):
        rust.Ridge().predict([[1.]])
    with pytest.raises(NotFittedError):
        rust.TSNE().get_feature_names_out()
    with pytest.raises(NotFittedError):
        rust.DictionaryLearning().transform([[1.]])
    for cls in (rust.BernoulliNB, rust.CategoricalNB, rust.ComplementNB, rust.MultinomialNB):
        model = cls()
        fields = ["class_count_", "class_log_prior_"]
        fields += ["n_categories_"] if cls is rust.CategoricalNB else ["feature_log_prob_", "feature_count_"]
        assert not any(hasattr(model, field) for field in fields)
        model.fit([[1, 0], [0, 1]], [5, 9])
        assert all(hasattr(model, field) for field in fields)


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
