"""Explicit folds must use both index arrays, even if they omit rows."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import covariance, linear_model as lm
from sklearn.model_selection import GroupKFold, KFold, TimeSeriesSplit

import sklearn_rust as rust


@pytest.fixture
def data():
    rng = np.random.default_rng(156)
    x = rng.standard_normal((191, 18))[:, ::2]
    x[abs(x) < .55] = 0.
    y = x[:, 1] - .6 * x[:, 7] + .65 * rng.standard_normal(len(x))
    w = rng.uniform(.1, 3., size=len(x))
    return x, y, w


def windows(x):
    # Neither the future nor the gap belongs to the training fold.
    return [(a[::-1], b[::-1]) for a, b in TimeSeriesSplit(3, gap=7, max_train_size=87).split(x)]


@pytest.mark.parametrize("name", ["LassoCV", "ElasticNetCV", "MultiTaskLassoCV", "MultiTaskElasticNetCV"])
def test_weighted_one_shot_paths_and_refit(name, data):
    x, y, w = data
    if name.startswith("Multi"):
        y = np.column_stack([y, x[:, 2] + .3 * y])
    args = dict(alphas=(.35, .07, .005), tol=1e-10, max_iter=3000)
    if "Elastic" in name:
        args["l1_ratio"] = [.35, .85]
    splits = windows(x)
    expected = getattr(lm, name)(cv=splits, **args).fit(x, y, sample_weight=w)
    for design in (x, sparse.csc_array(x)):
        fit = getattr(rust, name)(cv=iter(splits), n_jobs=-1, **args).fit(design, y, sample_weight=w)
        assert_allclose(fit.mse_path_, expected.mse_path_, rtol=3e-8, atol=1e-9)
        assert fit.alpha_ == expected.alpha_
        assert_allclose(fit.predict(x), expected.predict(x), atol=2e-8)


@pytest.mark.parametrize("name", ["LarsCV", "LassoLarsCV", "OrthogonalMatchingPursuitCV"])
def test_active_columns_follow_window_order(name, data):
    x, y, _ = data
    splits = windows(x)
    expected = getattr(lm, name)(cv=splits).fit(x, y)
    for design in (x, sparse.csr_array(x)):
        fit = getattr(rust, name)(cv=splits).fit(design, y)
        if name.startswith("Orthogonal"):
            assert fit.n_nonzero_coefs_ == expected.n_nonzero_coefs_
            for fold, (a, b) in enumerate(splits):
                for k, loss in enumerate(fit.mse_path_[:, fold], start=1):
                    model = lm.OrthogonalMatchingPursuit(n_nonzero_coefs=k).fit(x[a], y[a])
                    assert_allclose(loss, np.mean((model.predict(x[b]) - y[b])**2), atol=2e-11)
        else:
            for attr in ("alpha_", "cv_alphas_", "mse_path_", "coef_path_"):
                assert_allclose(getattr(fit, attr), getattr(expected, attr), atol=2e-11, rtol=1e-9)
        assert_allclose(fit.predict(x), expected.predict(x), atol=2e-11)


@pytest.mark.parametrize("name", ["RidgeCV", "RidgeClassifierCV", "LogisticRegressionCV"])
def test_grouped_weighted_selection_with_original_targets(name, data):
    x, y, w = data
    groups = np.arange(len(x)) // 13
    if name != "RidgeCV":
        y = np.where(y > .7, "warm", np.where(y < -.8, "cold", "mild"))
    opts = dict(alphas=(30., 3., .3))
    if name == "LogisticRegressionCV":
        opts.update(scoring="neg_log_loss", tol=1e-9, max_iter=500)
    splits = list(GroupKFold(4).split(x, y, groups))
    expected = getattr(lm, name)(cv=splits, **opts).fit(x, y, sample_weight=w)
    for design in (x, sparse.csr_matrix(x)):
        class Inspect:
            calls = 0

            def split(self, X, target, *, groups):
                assert X is design and target is y
                self.calls += 1
                return GroupKFold(4).split(X, target, groups)

        cv = Inspect()
        fit = getattr(rust, name)(cv=cv, **opts).fit(design, y, sample_weight=w, groups=groups)
        assert cv.calls == 1
        assert_allclose(fit.alpha_, expected.alpha_)
        if name == "LogisticRegressionCV":
            assert_allclose(fit.coefs_paths_, expected.coefs_paths_, atol=2e-5)
            assert_allclose(fit.scores_, expected.scores_, atol=3e-6)
        else:
            assert_allclose(fit.best_score_, expected.best_score_, atol=1e-9)
        if name == "RidgeCV":
            assert_allclose(fit.predict(x), expected.predict(x), atol=1e-9)
        else:
            assert_array_equal(fit.predict(x), expected.predict(x))


def test_overlapping_holdouts_and_reused_boolean_buffers(data):
    x, y, w = data
    labels = (y >= 0).astype(int)
    splits = [(np.arange(80), np.arange(95, n)) for n in (124, 177)]

    def masks():
        train, test = np.zeros((2, len(x)), dtype=bool)
        for a, b in splits:
            train.fill(False)
            test.fill(False)
            train[a], test[b] = True, True
            yield train, test

    opts = dict(alphas=(10., 1.), scoring="neg_log_loss", refit=False, tol=1e-9, max_iter=500)
    expected = lm.LogisticRegressionCV(cv=splits, **opts).fit(x, labels, sample_weight=w)
    fit = rust.LogisticRegressionCV(cv=masks(), n_jobs=-1, **opts).fit(x, labels, sample_weight=w)
    assert_allclose(fit.scores_, expected.scores_, atol=3e-6)
    assert_allclose(fit.coefs_paths_, expected.coefs_paths_, atol=2e-5)
    assert_allclose(fit.predict_proba(x), expected.predict_proba(x), atol=1e-5)


def test_shuffled_and_single_holdout_ridge(data):
    x, y, w = data
    y = np.column_stack((y, x[:, 3] + .1 * y))
    for cv in (KFold(4, shuffle=True, random_state=11), windows(x)[:1]):
        expected = lm.RidgeCV(cv=cv).fit(x, y, sample_weight=w)
        fit = rust.RidgeCV(cv=cv).fit(x, y, sample_weight=w)
        assert_allclose(fit.best_score_, expected.best_score_, atol=1e-9)
        assert_allclose(fit.predict(x), expected.predict(x), atol=1e-9)


@pytest.mark.parametrize("alphas", [4, (.15, .05, .01)])
def test_graphical_reuses_one_generator_for_all_refinements(alphas, data):
    x, _, _ = data
    args = dict(alphas=alphas, n_refinements=2, tol=1e-9, enet_tol=1e-10, max_iter=300)
    splits = windows(x)
    expected = covariance.GraphicalLassoCV(cv=splits, **args).fit(x)
    fit = rust.GraphicalLassoCV(cv=iter(splits), **args).fit(x)
    for key, values in expected.cv_results_.items():
        assert_allclose(fit.cv_results_[key], values, atol=1e-8)
    assert_allclose(fit.alpha_, expected.alpha_)
    assert_allclose(fit.precision_, expected.precision_, atol=1e-8)


@pytest.mark.parametrize("bad", [
    [], [None], [(0, 1, 2)], [([], [2])], [([1], [])], [([0, 1], [1, 3])],
    [([0, 0], [1])], [([0], [1, 1])], [([-1], [1])], [([0], [191])],
    [([.5], [1])], [([0], [[1]])], [([True], [2])],
])
def test_rejected_refit_keeps_previous_model_and_scores(bad, data):
    x, y, _ = data
    model = rust.LassoCV(cv=3, alphas=(.1, .01)).fit(x, y)
    pred, path = model.predict(x), model.mse_path_.copy()
    with pytest.raises(ValueError):
        model.set_params(cv=bad).fit(x, y)
    assert_array_equal(model.predict(x), pred)
    assert_array_equal(model.mse_path_, path)


def test_group_routing_for_search_stacking_and_encoding(data):
    x, y, _ = data
    groups = np.arange(len(x)) // 12
    splits = list(GroupKFold(3).split(x, y, groups))
    for make, result in [
        (lambda cv: rust.GridSearchCV(rust.Ridge(), {"alpha": [.1, 1.]}, cv=cv),
         lambda m: m.cv_results_["mean_test_score"]),
        (lambda cv: rust.StackingRegressor([("ridge", rust.Ridge())], cv=cv),
         lambda m: m.predict(x)),
    ]:
        expected = make(splits).fit(x, y)
        fit = make(GroupKFold(3)).fit(x, y, groups=groups)
        assert_allclose(result(fit), result(expected))
    categories = np.round(x[:, :2])
    expected = rust.TargetEncoder(cv=splits).fit_transform(categories, y)
    fit = rust.TargetEncoder(cv=GroupKFold(3)).fit_transform(categories, y, groups=groups)
    assert_allclose(fit, expected)
    with pytest.raises(ValueError, match="group"):
        rust.RidgeCV(cv=GroupKFold(3)).fit(x, y, groups=groups[:-1])
