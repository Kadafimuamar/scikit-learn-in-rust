"""Independent optimization and held-out prediction checks."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import sparse
from sklearn import linear_model
from sklearn.base import clone
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import sklearn_rust as rust


@pytest.fixture
def regression():
    rng = np.random.default_rng(331)
    x = rng.normal(size=(500, 28))
    x[x < 0.75] = 0
    x[:, 0] = 4
    x[:, 2] = x[:, 1] + 0.2*x[:, 2]
    y = 0.8 + x[:, 1]*2 - x[:, 4]*3 + 0.02*rng.normal(size=len(x))
    return x[:-50], y[:-50], x[-50:]


@pytest.mark.parametrize("name,kw", [
    ("Lasso", {}),
    ("ElasticNet", {"l1_ratio": 0.25}),
    ("ElasticNet", {"fit_intercept": False, "l1_ratio": 0.9}),
    ("ElasticNet", {"positive": True}),
])
@pytest.mark.parametrize("compressed", [False, True])
def test_coordinate_fit_and_duality_gap(regression, name, kw, compressed):
    x, y, query = regression
    opts = dict(alpha=0.04, max_iter=5000, tol=1e-10, **kw)
    model = getattr(rust, name)(**opts).fit(sparse.csr_array(x) if compressed else x, y)
    ref = getattr(linear_model, name)(**opts).fit(x, y)
    assert model.converged_ and 0 <= model.dual_gap_ <= opts["tol"] * np.mean(y**2)
    assert clone(model).get_params() == model.get_params()
    assert_allclose(model.coef_, ref.coef_, atol=1e-8)
    assert_allclose(model.intercept_, ref.intercept_, atol=1e-9)
    assert_allclose(model.predict(sparse.csc_matrix(query)), ref.predict(query), atol=1e-8)


def test_matching_ridge_objective_and_failed_refit(regression):
    x, y, test = regression
    fit = rust.ElasticNet(0.2, l1_ratio=0, tol=1e-12).fit(x, y)
    # The elastic-net loss divides by n; the ridge loss does not.
    ref = linear_model.Ridge(alpha=0.2 * len(x)).fit(x, y)
    assert_allclose(fit.predict(test), ref.predict(test), atol=1e-9)
    with pytest.raises(ValueError):
        fit.set_params(alpha=-1).fit(x, y)
    assert_allclose(fit.predict(test), ref.predict(test), atol=1e-9)
    with pytest.warns(RuntimeWarning, match="dual gap"):
        stopped = rust.Lasso(0.02, max_iter=1).fit(x, y)
    assert stopped.n_iter_ == 1 and not stopped.converged_


def test_sparse_linear_prediction_after_dense_fit(regression):
    x, y, test = regression
    for estimator in (rust.Ridge(), rust.LinearRegression()):
        estimator.fit(x, y)
        assert_allclose(estimator.predict(sparse.csr_matrix(test)), estimator.predict(test), atol=1e-11)


@pytest.mark.parametrize("balanced,intercept", [(True, True), (False, True), (False, False)])
def test_logistic_weighted_binary(balanced, intercept):
    rng = np.random.default_rng(9)
    x = rng.normal(size=(510, 8))
    x[x < 0.25] = 0.
    y = np.where(x[:, 2] - x[:, 3] + rng.normal(size=len(x)) > 0.8, "high", "low")
    w = rng.uniform(0.2, 2., size=len(x))
    params = dict(alpha=0.7, tol=1e-9, fit_intercept=intercept, max_iter=500,
                  class_weight="balanced" if balanced else None)
    model = rust.LogisticRegression(**params).fit(sparse.csr_matrix(x), y, sample_weight=w)
    ref = linear_model.LogisticRegression(**params, solver="lbfgs").fit(x, y, sample_weight=w)
    query = rng.normal(size=(40, 8))
    assert model.converged_ and model.gradient_norm_ <= params["tol"]
    assert clone(model).get_params() == params | {"C": ref.get_params()["C"]}
    assert_allclose(model.coef_, ref.coef_, atol=2e-6)
    assert_allclose(model.intercept_, ref.intercept_, atol=2e-6)
    assert_allclose(model.decision_function(query), ref.decision_function(query), atol=1e-5)
    assert_allclose(model.predict_log_proba(query), ref.predict_log_proba(query), atol=1e-5)
    assert np.isfinite(model.predict_log_proba(query * 1e5)).all()


def test_multinomial_logistic_on_held_out_iris():
    x, y = load_iris(return_X_y=True)
    train, test, labels, truth = train_test_split(x, y * 17 - 30, random_state=7, stratify=y)
    scale = StandardScaler().fit(train)
    train, test = scale.transform(train), scale.transform(test)
    model = rust.LogisticRegression(C=2., max_iter=500, tol=1e-8).fit(train, labels)
    ref = linear_model.LogisticRegression(alpha=0.5, solver="lbfgs", max_iter=500, tol=1e-10).fit(train, labels)
    assert model.converged_ and model.coef_.shape == (3, 4)
    assert_allclose(model.predict_proba(sparse.csr_array(test)), ref.predict_proba(test), atol=1e-5)
    assert_allclose(model.predict_log_proba(test), ref.predict_log_proba(test), atol=2e-5)
    assert model.score(test, truth) == ref.score(test, truth) > 0.9
    np.testing.assert_array_equal(model.predict(test), ref.predict(test))


def test_logistic_invalid_refit_and_iteration_limit():
    x = [[-2.], [-1.], [1.], [2.]]
    y = [0, 0, 1, 1]
    with pytest.warns(RuntimeWarning, match="L-BFGS"):
        model = rust.LogisticRegression(max_iter=1, tol=1e-10).fit(x, y)
    assert not model.converged_ and model.n_iter_[0] == 1
    before = model.predict_proba(x)
    with pytest.raises(ValueError):
        model.fit(x, y, sample_weight=[0., 0., 0., 0.])
    with pytest.raises(ValueError):
        model.fit(x, ["same"] * 4)
    assert_allclose(model.predict_proba(x), before)


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("intercept", [False, True])
@pytest.mark.parametrize("compressed", [False, True])
def test_logistic_retains_zero_weight_class(n_classes, intercept, compressed):
    rng = np.random.default_rng(154)
    codes = np.repeat(np.arange(n_classes), 10)
    labels = np.array([7, 29, 103])[codes]
    x = rng.normal(size=(len(labels), 4))
    x[:, 0] += 2 * codes
    w = rng.uniform(.2, 2., len(labels))
    w[labels == 29] = 0
    query = rng.normal(size=(9, 4))
    query[:, 0] += np.linspace(-1, 5, len(query))
    params = dict(alpha=.7, fit_intercept=intercept, tol=1e-10, max_iter=1000)
    expected = linear_model.LogisticRegression(**params).fit(x, labels, sample_weight=w)
    data = sparse.csr_matrix(x) if compressed else x
    model = rust.LogisticRegression(**params).fit(data, labels, sample_weight=w)
    np.testing.assert_array_equal(model.classes_, expected.classes_)
    np.testing.assert_array_equal(model.predict(query), expected.predict(query))
    for held_out in [query, sparse.csr_array(query)]:
        assert_allclose(model.predict_proba(held_out), expected.predict_proba(query), atol=2e-6)
    if not intercept:
        assert_allclose(model.coef_, expected.coef_, atol=2e-6)
    assert np.isfinite(model.coef_).all()
    assert np.isfinite(model.intercept_).all()


def test_logistic_zero_class_weight_dictionary_matches_sample_weights():
    x = np.array([[-2.], [-1.], [1.], [2.]])
    y = np.array([7, 7, 29, 29])
    params = dict(class_weight={7: 1., 29: 0.}, fit_intercept=False, tol=1e-10)
    expected = linear_model.LogisticRegression(**params).fit(x, y)
    model = rust.LogisticRegression(**params).fit(x, y)
    assert_allclose(model.predict_proba([[0.], [3.]]), expected.predict_proba([[0.], [3.]]), atol=1e-7)
