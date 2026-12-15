"""Compare the individual binary responses as well as the decoded labels."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.linear_model import RidgeClassifier
from sklearn.multiclass import OneVsOneClassifier

import sklearn_rust as sr


X = np.array([[1, 3], [1, 2], [-1, 3], [-2, 0], [0, 2], [3, -2]])
Y = np.array([10, 10, 20, 20, 30, 30])


@pytest.mark.parametrize("base", [sr.RidgeClassifier, RidgeClassifier])
def test_pairwise_cycle_matches_each_margin_and_the_winning_label(base):
    q = [[0., 0.], [4., 0.], [-1., 2.]]
    model = sr.OneVsOneClassifier(base()).fit(X, Y)
    ref = OneVsOneClassifier(base()).fit(X, Y)
    assert_array_equal(model.classes_, [10, 20, 30])
    for actual, expected in zip(model.estimators_, ref.estimators_, strict=True):
        assert_array_equal(actual.predict(q), expected.predict(q))
        assert_allclose(actual.decision_function(q), expected.decision_function(q), atol=1e-13)
    # The (10,20), (10,30), (20,30) winners are 10, 30, 20 respectively.
    assert_array_equal([m.predict(q)[0] for m in model.estimators_], [0, 1, 0])
    assert model.predict(q)[0] == 30
    assert_array_equal(model.predict(q), ref.predict(q))
    assert_allclose(model.decision_function(q), ref.decision_function(q), atol=1e-13)


@pytest.mark.parametrize("base", [sr.RidgeClassifier(), sr.LogisticRegression(),
                                  sr.KNeighborsClassifier(n_neighbors=3)])
@pytest.mark.parametrize("binary", [True, False])
def test_pairwise_decisions_use_margins_then_probabilities(base, binary):
    x = np.arange(6)[:, None]
    y = np.array(["z", "z", "a", "a", "b", "b"])
    if binary:
        x, y = x[:4], y[:4]
    q = [[0.], [3.], [5.]]
    model = sr.OneVsOneClassifier(base).fit(x, y)
    ref = OneVsOneClassifier(base).fit(x, y)
    assert_array_equal(model.predict(q), ref.predict(q))
    scores = model.decision_function(q)
    assert scores.shape == ((3,) if binary else (3, 3))
    assert_allclose(scores, ref.decision_function(q), atol=1e-13)
    if binary and isinstance(base, sr.KNeighborsClassifier):
        # Class z loses the second vote despite P(z) = 1/3 > 0.
        assert_allclose(scores[:2], [1. + 2./15., 1./12.])
        assert_array_equal(model.predict(q)[:2], ["z", "a"])


def test_equal_cycle_and_strict_vote_lead():
    class Pair:
        def __init__(self, column):
            self.column = column

        def decision_function(self, x):
            return x[:, self.column]

        def predict(self, x):
            return self.decision_function(x) > 0

    model = sr.OneVsOneClassifier(sr.RidgeClassifier()).fit(np.eye(3), [30, 10, 20])
    model.estimators_ = [Pair(i) for i in range(3)]
    # A perfectly balanced cycle, then a huge (20,30) margin against a 2-vote leader.
    q = [[1., -1., 1.], [-1., -1., 1e200]]
    scores = model.decision_function(q)
    assert_array_equal(scores[0], [1., 1., 1.])
    assert scores[1, 0] > scores[1, 2]
    assert_array_equal(model.predict(q), [10, 10])


def test_rejected_single_class_keeps_previous_pairs():
    model = sr.OneVsOneClassifier(sr.RidgeClassifier()).fit(X, Y)
    before = model.predict(X)
    with pytest.raises(ValueError, match="class"):
        model.fit(X, np.zeros(len(Y)))
    assert_array_equal(model.predict(X), before)
