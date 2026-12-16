import itertools
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn import model_selection as ref
from sklearn.ensemble import StackingRegressor
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import TargetEncoder

import sklearn_rust as rust
from sklearn_rust.model_selection import _kfold_splits


@pytest.mark.parametrize("positive", [None, "left"])
@pytest.mark.parametrize("method", ["auto", "predict_proba", "decision_function"])
def test_fixed_threshold_uses_the_selected_response_and_positive_label(positive, method):
    x = np.array([[-2.], [-1.], [1.], [2.]])
    y = np.array(["left", "left", "right", "right"])
    q = np.linspace(-1., 1., 257)[:, None]
    base = rust.LogisticRegression(fit_intercept=False).fit(x, y)
    opts = dict(pos_label=positive, response_method=method)
    for classifier in (rust.FixedThresholdClassifier, ref.FixedThresholdClassifier):
        wrapped = classifier(base, **opts)
        # The middle score is exactly on both automatic cutoffs.
        assert wrapped.predict(q)[128] == (positive or "right")
    model = rust.FixedThresholdClassifier(base, **opts).fit(x, y)
    expected = ref.FixedThresholdClassifier(base, **opts).fit(x, y)
    assert model.estimator_ is not base
    assert_array_equal(model.predict(q), expected.predict(q))
    model.set_params(threshold=0.2)
    expected.set_params(threshold=0.2)
    assert_array_equal(model.predict(q), expected.predict(q))
    assert_array_equal(model.predict_proba(q), base.predict_proba(q))


@pytest.mark.parametrize("base", [
    rust.RidgeClassifier(), rust.SGDClassifier(random_state=7), rust.Perceptron(),
])
def test_fixed_threshold_auto_falls_back_to_a_pipeline_margin(base):
    x = np.array([[-2.], [-1.], [1.], [2.]])
    y = [4, 4, 9, 9]
    pipeline = rust.Pipeline([("scale", rust.StandardScaler()), ("model", base)])
    model = rust.FixedThresholdClassifier(pipeline, pos_label=4).fit(x, y)
    assert not hasattr(model, "predict_proba")
    assert not hasattr(model, "predict_log_proba")
    assert model.best_threshold_ == 0.
    assert_array_equal(model.predict(x), np.where(model.decision_function(x) <= 0., 4, 9))
    assert not hasattr(base, "classes_")


def _assert_same_splits(actual, expected):
    assert len(actual) == len(expected)
    for (train, test), (ref_train, ref_test) in zip(actual, expected):
        assert_array_equal(train, ref_train)
        assert_array_equal(test, ref_test)


def _messages(record):
    return [str(w.message) for w in record if issubclass(w.category, UserWarning)]


@pytest.mark.parametrize("y,k", [
    ([0, 0, 0, 1, 1, 1, 1, 1, 2, 2], 3),
    ([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], 3),
    ([1, 0, 1, 1, 0, 2, 1, 1, 0, 1], 4),
    ([2, 2, 0, 1, 0, 2, 1, 0, 2, 2, 1], 3),
    (["b", "b", "a", "b", "b", "b", "a", "b", "b"], 5),
    ([3, 3, 3, 3, 3, 3, 7, 7, 5], 4),
])
def test_stratified_splits_match_stratified_kfold(y, k):
    y = np.asarray(y)
    with warnings.catch_warnings(record=True) as expected_warnings:
        warnings.simplefilter("always")
        expected = list(ref.StratifiedKFold(k).split(np.zeros(len(y)), y))
    with warnings.catch_warnings(record=True) as actual_warnings:
        warnings.simplefilter("always")
        actual = _kfold_splits(len(y), k, y=y, stratified=True)
    _assert_same_splits(actual, expected)
    assert _messages(actual_warnings) == _messages(expected_warnings)


def test_stratified_splits_raise_like_stratified_kfold():
    with pytest.raises(ValueError, match="cannot be greater than the number of members in each class"):
        _kfold_splits(6, 3, y=np.array([0, 0, 1, 1, 2, 2]), stratified=True)
    with pytest.raises(ValueError, match="greater than the number of samples"):
        _kfold_splits(2, 3, y=np.array([0, 1]), stratified=True)


@pytest.mark.parametrize("n,k", [(10, 3), (11, 4), (7, 7)])
def test_plain_splits_match_kfold(n, k):
    expected = list(ref.KFold(k).split(np.zeros(n)))
    _assert_same_splits(_kfold_splits(n, k), expected)
    continuous = np.linspace(0., 1., n) ** 2
    _assert_same_splits(_kfold_splits(n, k, y=continuous, stratified=True), expected)


def test_grid_search_scores_match_stratified_folds():
    rng = np.random.RandomState(0)
    x = rng.normal(size=(30, 2))
    y = np.repeat([0, 1, 2], [18, 8, 4])
    x[y == 1] += 1.2
    x[y == 2] -= 1.2
    grid = {"n_neighbors": [1, 3, 5, 7]}
    expected = ref.GridSearchCV(KNeighborsClassifier(), grid, cv=4).fit(x, y)
    actual = rust.GridSearchCV(rust.KNeighborsClassifier(), grid, cv=4).fit(x, y)
    assert_array_equal(actual.cv_results_["mean_test_score"], expected.cv_results_["mean_test_score"])


def _search(name, base, grid, **options):
    if name == "RandomizedSearchCV":
        options.update(n_iter=3, random_state=0)
    return getattr(rust, name)(base, grid, cv=2, **options)


@pytest.mark.parametrize("name", ["GridSearchCV", "RandomizedSearchCV"])
@pytest.mark.parametrize("classifier", [False, True])
def test_search_only_delegates_to_the_current_refit(name, classifier):
    x = np.arange(12.)[:, None]
    query = [[1.5], [9.5]]
    if classifier:
        base, grid = rust.KNeighborsClassifier(), {"n_neighbors": [1, 3, 5]}
        y = (x[:, 0] >= 6).astype(int)
        other = 1 - y
    else:
        base, grid = rust.Ridge(), {"alpha": [.1, 1., 10.]}
        y = x[:, 0]
        other = -y

    model = _search(name, base, grid).fit(x, y)
    old = model.predict(query)
    predict = model.predict
    assert hasattr(model, "predict_proba") == classifier
    initial = _search(name, base, grid, refit=False).fit(x, other)
    model.set_params(refit=False).fit(x, other)
    with pytest.raises(AttributeError, match="refit"):
        predict(query)
    fresh = _search(name, base, grid).fit(x, other)
    for search in (initial, model):
        assert search.best_params_ == fresh.best_params_
        assert search.best_score_ == fresh.best_score_
        assert_array_equal(search.cv_results_["mean_test_score"], fresh.cv_results_["mean_test_score"])
        assert not hasattr(search, "best_estimator_")
        assert not hasattr(search, "predict")
        assert not hasattr(search, "predict_proba")
        with pytest.raises(AttributeError, match="refit"):
            search.score(x, other)
        search.set_params(refit=True)
        with pytest.raises((AttributeError, ValueError)):
            search.predict(query)
        search.fit(x, other)
        assert_array_equal(search.predict(query), fresh.predict(query))
        assert not np.array_equal(search.predict(query), old)
        if classifier:
            assert_array_equal(search.predict_proba(query), fresh.predict_proba(query))
    assert_array_equal(predict(query), fresh.predict(query))


@pytest.mark.parametrize("name", ["GridSearchCV", "RandomizedSearchCV"])
def test_rejected_search_refit_preserves_both_results_and_predictions(name):
    class RejectFinalFit(Ridge):
        def fit(self, X, y):
            if len(X) == 12 and y[0] < 0:
                raise ValueError("rejected final fit")
            return super().fit(X, y)

    x = np.arange(12.)[:, None]
    model = _search(name, RejectFinalFit(), {"alpha": [.1, 1., 10.]}).fit(x, x[:, 0])
    results, params, score = model.cv_results_, model.best_params_, model.best_score_
    before = model.predict(x)
    with pytest.raises(ValueError, match="rejected final fit"):
        model.fit(x, np.tile([-1., 1.], 6))
    assert model.cv_results_ is results
    assert model.best_params_ == params and model.best_score_ == score
    assert_array_equal(model.predict(x), before)


@pytest.mark.parametrize("space,draws,seed", [
    ({"alpha": [.1, 1., 10.]}, 3, 0),
    ({"fit_intercept": [False, True], "alpha": np.array([.1, 1., 10.])}, 4, 42),
    ([{"alpha": [.1, .1]}, {"fit_intercept": [False, True], "alpha": [1., 10.]}], 6, 2),
    ({"alpha": range(1, 1_000_001)}, 3, 17),
    ({"alpha": range(1, 101)}, 99, 7),
])
def test_finite_randomized_search_draws_scores_and_refit(space, draws, seed):
    x = np.arange(12.)[:, None]
    y = 2 * x[:, 0] + 1
    query = np.array([[-2.], [3.5], [16.]])
    opts = dict(n_iter=draws, random_state=seed)
    params = list(ref.ParameterSampler(space, **opts))
    expected = ref.RandomizedSearchCV(Ridge(), space, cv=3, **opts).fit(x, y)
    actual = rust.RandomizedSearchCV(rust.Ridge(), space, cv=3, **opts).fit(x, y)
    assert actual.cv_results_["params"] == params
    assert_allclose(actual.cv_results_["mean_test_score"], expected.cv_results_["mean_test_score"], atol=1e-12)
    assert actual.best_params_ == expected.best_params_
    assert_allclose(actual.predict(query), expected.predict(query), atol=1e-12)


def test_randomized_search_caps_budget_and_rejects_empty_values():
    x = np.arange(12.)[:, None]
    y = 2 * x[:, 0] + 1
    space = {"alpha": [.1, 1., 10.]}
    model = rust.RandomizedSearchCV(rust.Ridge(), space, cv=3, n_iter=5, random_state=0)
    with pytest.warns(UserWarning, match="smaller than n_iter=5"):
        model.fit(x, y)
    assert model.cv_results_["params"] == list(ref.ParameterGrid(space))
    assert model.best_params_ == {"alpha": .1}
    for invalid in ([], {"alpha": []}, [{"alpha": []}, space]):
        with pytest.raises(ValueError, match="empty"):
            model.set_params(param_distributions=invalid).fit(x, y)


@pytest.mark.parametrize("alphas", [
    [1., 1., 10.],   # tie for first place
    [1., 10., 10.],  # tie for a later place
    [1., 1., 1.],    # every candidate tied
    [.1, 1., 10.],   # untied control
])
def test_search_ranks_tied_scores_equally(alphas):
    x = np.arange(12.)[:, None]
    y = 2 * x[:, 0] + 1
    grid = {"alpha": alphas}
    expected = ref.GridSearchCV(Ridge(), grid, cv=3).fit(x, y)
    actual = rust.GridSearchCV(rust.Ridge(), grid, cv=3).fit(x, y)
    assert actual.cv_results_["params"] == [{"alpha": a} for a in alphas]
    assert_array_equal(actual.cv_results_["rank_test_score"],
                       expected.cv_results_["rank_test_score"])
    # The first candidate with the best score is the one refit.
    assert actual.best_params_ == {"alpha": alphas[int(np.argmin(
        actual.cv_results_["rank_test_score"]))]}
    opts = dict(n_iter=len(alphas), random_state=0)
    expected = ref.RandomizedSearchCV(Ridge(), grid, cv=3, **opts).fit(x, y)
    actual = rust.RandomizedSearchCV(rust.Ridge(), grid, cv=3, **opts).fit(x, y)
    assert actual.cv_results_["params"] == expected.cv_results_["params"]
    assert_array_equal(actual.cv_results_["rank_test_score"],
                       expected.cv_results_["rank_test_score"])
    assert actual.best_params_ == expected.best_params_


def test_search_ranks_nan_scores_as_tied_for_last_place():
    class NanScore(rust.Ridge):
        def score(self, X, y):
            return float("nan") if self.alpha > 5. else super().score(X, y)

    x = np.arange(12.)[:, None]
    y = 2 * x[:, 0] + 1
    # NaN scores (e.g. R2 on one-row folds) tie at the worst rank
    # instead of each taking a separate one.
    actual = rust.GridSearchCV(
        NanScore(), {"alpha": [1., 10., 10.]}, cv=3, refit=False).fit(x, y)
    assert np.isnan(actual.cv_results_["mean_test_score"][1:]).all()
    assert_array_equal(actual.cv_results_["rank_test_score"], [1, 2, 2])
    actual = rust.GridSearchCV(
        NanScore(), {"alpha": [10., 10.]}, cv=3, refit=False).fit(x, y)
    assert_array_equal(actual.cv_results_["rank_test_score"], [1, 1])


def test_randomized_search_distributions_still_draw_with_replacement():
    from scipy.stats import uniform
    space = {"alpha": uniform(.1, 2.), "fit_intercept": [True]}
    x = np.arange(12.)[:, None]
    model = rust.RandomizedSearchCV(rust.Ridge(), space, n_iter=5, cv=3, random_state=0)
    params = model.fit(x, x[:, 0]).cv_results_["params"]
    assert len({p["alpha"] for p in params}) == 5
    assert all(p["fit_intercept"] for p in params)
    assert model.fit(x, x[:, 0]).cv_results_["params"] == params


def _classes():
    rng = np.random.RandomState(0)
    x = rng.normal(size=(30, 3))
    y = np.repeat([0, 1], [18, 12])
    x[y == 1, :2] += 1.2
    return x, y


def test_none_and_split_lists_match_scikit_learn():
    x, y = _classes()
    grid = {"n_neighbors": [1, 3, 5, 7]}
    splits = list(ref.StratifiedKFold(3).split(x, y))[::-1]
    for cv in [None, splits]:
        expected = ref.GridSearchCV(KNeighborsClassifier(), grid, cv=cv).fit(x, y)
        actual = rust.GridSearchCV(rust.KNeighborsClassifier(), grid, cv=cv).fit(x, y)
        assert_array_equal(actual.cv_results_["mean_test_score"], expected.cv_results_["mean_test_score"])
        expected = SequentialFeatureSelector(KNeighborsClassifier(3), n_features_to_select=1, cv=cv).fit(x, y)
        actual = rust.SequentialFeatureSelector(rust.KNeighborsClassifier(3), n_features_to_select=1, cv=cv).fit(x, y)
        assert_array_equal(actual.support_, expected.support_)


@pytest.mark.parametrize("make,result", [
    (lambda cv: rust.RandomizedSearchCV(rust.KNeighborsClassifier(), {"n_neighbors": [1, 3, 5]}, n_iter=3,
                                        random_state=0, cv=cv), lambda m, x: m.cv_results_["mean_test_score"]),
    (lambda cv: rust.RFECV(rust.LogisticRegression(), cv=cv), lambda m, x: m.ranking_),
    (lambda cv: rust.CalibratedClassifierCV(rust.GaussianNB(), cv=cv), lambda m, x: m.predict_proba(x)),
    (lambda cv: rust.TunedThresholdClassifierCV(rust.GaussianNB(), cv=cv), lambda m, x: m.best_threshold_),
    (lambda cv: rust.StackingClassifier([("nb", rust.GaussianNB())], cv=cv), lambda m, x: m.transform(x)),
], ids=["randomized_search", "rfecv", "calibration", "threshold", "stacking"])
def test_none_means_five_folds(make, result):
    x, y = _classes()
    assert_array_equal(result(make(None).fit(x, y), x), result(make(5).fit(x, y), x))


def test_target_encoder_accepts_none_and_split_lists():
    x = np.repeat([["a"], ["b"], ["c"]], 10, axis=0).astype(object)
    y = np.random.RandomState(1).normal(size=30)
    splits = list(ref.KFold(3).split(x))
    for cv, options in [(None, {"shuffle": False}), (splits, {})]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            expected = TargetEncoder(cv=cv, **options).fit_transform(x, y)
        actual = rust.TargetEncoder(cv=cv, **options).fit_transform(x, y)
        assert_allclose(actual, expected, atol=1e-12)


@pytest.mark.parametrize("splits", [
    [([2, 3, 4, 5], [0, 1])],
    [([3, 4, 5], [0, 1, 2]), ([0, 1], [2, 3, 4, 5])],
    [([3, 4, 5], [0, 1, 2]), ([0, 1, 5], [2, 3, 4])],
], ids=["missing", "repeated", "repeated-and-missing"])
def test_stacking_requires_a_validation_partition(splits):
    x = np.arange(6.)[:, None]
    y = x[:, 0] + 1
    for stack, ridge in [(StackingRegressor, Ridge), (rust.StackingRegressor, rust.Ridge)]:
        with pytest.raises(ValueError, match="partition"):
            stack([("ridge", ridge())], cv=splits).fit(x, y)


def test_stacking_aligns_probabilities_when_a_fold_lacks_the_middle_class():
    class RecordInputs(rust.LogisticRegression):
        def fit(self, X, y):
            self.inputs_ = X.copy()
            return super().fit(X, y)

    x = (np.arange(9.) ** 2)[:, None]
    y = np.repeat([1, 9, 5], [4, 4, 1])
    with pytest.warns(UserWarning, match="least populated"), pytest.warns(RuntimeWarning, match="classes"):
        expected = ref.cross_val_predict(KNeighborsClassifier(1), x, y, cv=3, method="predict_proba")
    with pytest.warns(UserWarning, match="least populated"), pytest.warns(RuntimeWarning, match="classes"):
        actual = rust.StackingClassifier(
            [("knn", rust.KNeighborsClassifier(1))], final_estimator=RecordInputs(), cv=3,
        ).fit(x, y)
    assert_array_equal(actual.final_estimator_.inputs_, expected)
    assert_array_equal(actual.transform(x), KNeighborsClassifier(1).fit(x, y).predict_proba(x))


@pytest.mark.parametrize("refit", [True, False])
def test_threshold_scores_only_the_single_holdout(refit):
    x = np.array([-2., -1., 1., 2., -1.5, 1.5])[:, None]
    y = np.array([0, 0, 1, 1, 0, 1])
    opts = dict(cv=[(np.arange(4), np.arange(4, 6))], thresholds=5, scoring="accuracy", refit=refit)
    expected = ref.TunedThresholdClassifierCV(KNeighborsClassifier(1), **opts).fit(x, y)
    actual = rust.TunedThresholdClassifierCV(rust.KNeighborsClassifier(1), **opts).fit(x, y)
    assert actual.best_score_ == expected.best_score_ == 1.
    assert actual.best_threshold_ == expected.best_threshold_ == .25
    assert_array_equal(actual.predict(x), expected.predict(x))


def test_threshold_averages_overlapping_folds_with_equal_weight():
    x = np.array([-2., -1., 1., 2., -1.5, 1.5, 1.1])[:, None]
    y = np.array([0, 0, 1, 1, 0, 1, 0])
    cv = [(np.arange(4), np.array([4, 5])), (np.arange(4), np.array([4, 5, 6]))]
    opts = dict(cv=cv, thresholds=[.25, .75], scoring="accuracy")
    expected = ref.TunedThresholdClassifierCV(KNeighborsClassifier(1), **opts).fit(x, y)
    actual = rust.TunedThresholdClassifierCV(rust.KNeighborsClassifier(1), **opts).fit(x, y)
    assert_allclose(actual.best_score_, (1. + 2. / 3.) / 2.)
    assert actual.best_score_ == expected.best_score_
    assert actual.best_threshold_ == expected.best_threshold_


def test_explicit_thresholds_score_the_same_candidates_in_any_order():
    # The 1.10.0 reference also interpolates descending grids incorrectly.
    # Count correct predictions directly, with each probability held out.
    x = np.array([-2., -1., 1., 2., -1.5, -.5, .5, 1.5])[:, None]
    y = np.array([0, 0, 1, 1] * 2)
    splits = list(ref.StratifiedKFold(2).split(x, y))
    folds = [(rust.LogisticRegression().fit(x[a], y[a]).predict_proba(x[b])[:, 1], y[b])
             for a, b in splits]
    for grid in itertools.permutations([.01, .5, .99]):
        scores = [np.mean([np.mean((p >= t) == truth) for p, truth in folds]) for t in grid]
        model = rust.TunedThresholdClassifierCV(rust.LogisticRegression(), cv=splits,
                                                scoring="accuracy", thresholds=grid).fit(x, y)
        assert model.best_threshold_ == grid[np.argmax(scores)] == .5
        assert model.best_score_ == max(scores) == 1.


def test_explicit_threshold_ties_use_caller_order_and_keep_the_selected_holdout():
    x = np.array([-2., -1., 1., 2., -1.5, 1.5, 1.1])[:, None]
    y = np.array([0, 0, 1, 1, 0, 1, 0])
    cv = [(np.arange(4), np.array([4, 5, 6]))]
    model = rust.TunedThresholdClassifierCV(rust.KNeighborsClassifier(1), cv=cv,
                                            scoring="accuracy", refit=False)
    for grid in ([.75, .25, .75], [.25, .75, .25]):
        model.set_params(thresholds=grid).fit(x, y)
        assert model.best_threshold_ == grid[0]
        assert model.best_score_ == 2 / 3
        assert_array_equal(model.predict(x[4:]), [0, 1, 1])
    for invalid in [np.nan, np.inf, -np.inf]:
        with pytest.raises(ValueError, match="finite"):
            model.set_params(thresholds=[.1, invalid, .9]).fit(x, y)
        assert_array_equal(model.predict(x[4:]), [0, 1, 1])


def test_threshold_interpolates_different_probability_ranges():
    x, y = _classes()
    opts = dict(cv=3, thresholds=7, scoring="accuracy")
    expected = ref.TunedThresholdClassifierCV(KNeighborsClassifier(5), **opts).fit(x, y)
    actual = rust.TunedThresholdClassifierCV(rust.KNeighborsClassifier(5), **opts).fit(x, y)
    assert_allclose(actual.best_threshold_, expected.best_threshold_)
    assert_allclose(actual.best_score_, expected.best_score_)
