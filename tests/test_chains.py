import numpy as np
import pytest
from sklearn import linear_model, multioutput

import sklearn_rust as rust


X = np.arange(6.)[:, None]
Y = np.c_[X, 10 + X]
LABELS = np.c_[X >= 2, X < 4].astype(int)


@pytest.mark.parametrize("order", [None, [1, 0], np.array([1, 0]), "random"])
def test_chain_predictions_in_original_column_order(order):
    params = dict(order=order, random_state=0)
    expected_order = [0, 1] if order is None else [1, 0]
    query = np.array([[0.25], [2.5], [4.75]])

    reg = rust.RegressorChain(rust.Ridge(), **params).fit(X, Y)
    ref = multioutput.RegressorChain(linear_model.Ridge(), **params).fit(X, Y)
    np.testing.assert_array_equal(reg.order_, expected_order)
    np.testing.assert_array_equal(reg.order_, ref.order_)
    # Allow double-precision roundoff from the two Ridge solves.
    np.testing.assert_allclose(reg.predict(query), ref.predict(query), rtol=0, atol=1e-12)

    clf = rust.ClassifierChain(rust.RidgeClassifier(), **params).fit(X, LABELS)
    ref = multioutput.ClassifierChain(linear_model.RidgeClassifier(), **params).fit(X, LABELS)
    np.testing.assert_array_equal(clf.order_, expected_order)
    np.testing.assert_array_equal(clf.order_, ref.order_)
    np.testing.assert_array_equal(clf.predict(query), ref.predict(query))


def test_random_order_uses_callers_stream_across_refits():
    targets = np.c_[Y, -Y]
    chain = rust.RegressorChain(rust.Ridge(), order="random", random_state=np.random.RandomState(0))
    ref = multioutput.RegressorChain(
        linear_model.Ridge(), order="random", random_state=np.random.RandomState(0)
    )
    for _ in range(2):
        chain.fit(X, targets)
        ref.fit(X, targets)
        np.testing.assert_array_equal(chain.order_, ref.order_)


def test_invalid_order_rejected_before_first_estimator_fit(monkeypatch):
    def unexpected_fit(*args, **kwargs):
        pytest.fail("base estimator fit before order validation")

    monkeypatch.setattr(rust.Ridge, "fit", unexpected_fit)
    chain = rust.RegressorChain(rust.Ridge(), order=[0, 2])
    with pytest.raises(ValueError, match="order"):
        chain.fit(X, Y)
    assert not hasattr(chain, "order_")
    assert not hasattr(chain, "estimators_")


@pytest.mark.parametrize("order", [
    [0], [0, 1, 2], [0, 0], [-1, 0], [0, 2], [0, 1.5], [0., 1.],
    [False, 1], ["0", "1"], np.array([[0, 1]]), "unknown",
])
@pytest.mark.parametrize("classifier", [False, True])
def test_invalid_order_preserves_fitted_chain(order, classifier):
    if classifier:
        chain = rust.ClassifierChain(rust.RidgeClassifier())
        targets = LABELS
    else:
        chain = rust.RegressorChain(rust.Ridge())
        targets = Y
    chain.order = np.array([1, 0])
    chain.fit(X, targets)
    estimators = tuple(chain.estimators_)
    before = chain.predict(X)

    chain.order = order
    with pytest.raises(ValueError, match="order"):
        chain.fit(X, targets)
    np.testing.assert_array_equal(chain.order_, [1, 0])
    assert tuple(chain.estimators_) == estimators
    np.testing.assert_array_equal(chain.predict(X), before)
