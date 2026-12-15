"""Transduction on training rows is distinct from prediction on unseen rows."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import csr_matrix
from sklearn import semi_supervised as ref
from sklearn.base import clone
from sklearn.naive_bayes import GaussianNB, MultinomialNB

import sklearn_rust as rust


@pytest.mark.parametrize("name", ["LabelPropagation", "LabelSpreading"])
@pytest.mark.parametrize("unit", [1e-200, 1e200])
def test_sparse_knn_matches_reference_in_safe_units(name, unit):
    rng = np.random.default_rng(169)
    x = rng.normal(size=(128, 6))
    x[np.abs(x) < .4] = 0.
    q = rng.normal(size=(31, 6))
    y = np.full(len(x), -1)
    y[::4] = np.resize([2, 7, 9], len(y[::4]))
    options = dict(kernel="knn", n_neighbors=9, tol=1e-8, max_iter=1000)
    expected = getattr(ref, name)(**options).fit(x, y)
    for train in (csr_matrix(unit * x), unit * x):
        actual = getattr(rust, name)(**options).fit(train, y)
        assert_array_equal(actual.transduction_, expected.transduction_)
        assert_allclose(actual.label_distributions_, expected.label_distributions_, atol=1e-11)
        for query in (unit * q, csr_matrix(unit * q)):
            assert_allclose(actual.predict_proba(query), expected.predict_proba(q), atol=1e-11)
            assert_array_equal(actual.predict(query), expected.predict(q))


@pytest.mark.parametrize("name", ["LabelPropagation", "LabelSpreading"])
@pytest.mark.parametrize("kernel", ["knn", "rbf"])
@pytest.mark.parametrize("sparse", [False, True])
def test_graph_fit_and_mixed_queries(name, kernel, sparse):
    rng = np.random.default_rng(721)
    x = rng.normal(size=(128, 5))
    x[np.abs(x) < .5] = 0.
    q = rng.normal(size=(31, 5))[:, ::-1]
    y = np.full(len(x), -1)
    y[::8] = np.resize([-5, 8, 23], len(y[::8]))
    options = dict(kernel=kernel, gamma=.35, n_neighbors=11, tol=1e-8, max_iter=1000)
    if name == "LabelSpreading":
        options.update(alpha=.63)
    expected = getattr(ref, name)(**options).fit(x, y)
    model = clone(getattr(rust, name)(**options)).fit(csr_matrix(x) if sparse else x, y)
    assert model.converged_ and model.n_iter_ == expected.n_iter_
    assert_array_equal(model.classes_, expected.classes_)
    assert_array_equal(model.transduction_, expected.transduction_)
    assert_allclose(model.label_distributions_, expected.label_distributions_, atol=1e-11)
    for query in (q, csr_matrix(q)):
        assert_allclose(model.predict_proba(query), expected.predict_proba(q), atol=1e-11)
        assert_array_equal(model.predict(query), expected.predict(q))


def test_unreachable_and_early_stop():
    x = [[0], [.1], [2], [2.1]]
    y = [9, 3, -1, -1]
    fit = rust.LabelSpreading(kernel="knn", n_neighbors=2).fit(x, y)
    assert_array_equal(fit.label_distributions_[2:], np.zeros((2, 2)))
    assert np.isnan(fit.predict_proba([[2.3]])).all()
    fit = rust.LabelPropagation(max_iter=1).fit(x, y)
    assert not fit.converged_ and fit.n_iter_ == 1
    assert_array_equal(fit.transduction_[:2], y[:2])
    for options in [dict(alpha=1.), dict(alpha=None), dict(kernel="knn"), dict(gamma=-1)]:
        with pytest.raises(ValueError):
            rust.LabelSpreading(**options).fit(x, y)
    with pytest.raises(ValueError):
        rust.LabelPropagation().fit(x, [-1]*4)


@pytest.mark.parametrize("params", [
    dict(criterion="k_best", k_best=5, max_iter=3),
    dict(criterion="k_best", k_best=9, max_iter=None),
    dict(threshold=.85, max_iter=None),
    dict(max_iter=0),
])
def test_self_training_refits_and_tracks_rounds(params):
    rng = np.random.default_rng(280)
    x = rng.normal(size=(95, 3))
    y = np.where(x[:, 0] + .8*x[:, 1] > 0, 12, 3)
    y[18:] = -1
    base = rust.GaussianNB()
    fit = rust.SelfTrainingClassifier(base, **params).fit(x, y)
    expected = ref.SelfTrainingClassifier(GaussianNB(), **params).fit(x, y)
    assert not hasattr(base, "classes_")
    assert fit.n_iter_ == expected.n_iter_
    assert fit.termination_condition_ == expected.termination_condition_
    assert_array_equal(fit.labeled_iter_, expected.labeled_iter_)
    assert_array_equal(fit.transduction_, expected.transduction_)
    assert_allclose(fit.predict_proba(x), expected.predict_proba(x), atol=1e-10)


def test_sparse_self_training_preserves_objects_and_callback_errors():
    x = csr_matrix([[8., 0.], [6., 1.], [0., 9.], [2., 7.], [1., 1.]])
    y = np.array(["a", -1, "b", -1, -1], dtype=object)
    fit = rust.SelfTrainingClassifier(rust.MultinomialNB()).fit(x, y)
    expected = ref.SelfTrainingClassifier(MultinomialNB()).fit(x, y)
    assert_array_equal(fit.transduction_, expected.transduction_)
    assert_array_equal(fit.predict(x), expected.predict(x))
    with pytest.raises(ValueError):
        rust.SelfTrainingClassifier(rust.MultinomialNB()).fit(-x, y)
