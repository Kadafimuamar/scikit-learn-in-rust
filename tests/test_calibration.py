"""Compare calibrated probabilities with the same base models and held-out rows."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV as Reference
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.neighbors import KNeighborsClassifier

import sklearn_rust as rust


def test_sigmoid_on_identical_logistic_folds():
    x = np.array([-3., -2., -1., 1., 2., 3.] * 2)[:, None]
    y = np.array((["no"] * 3 + ["yes"] * 3) * 2)
    q = np.array([[-2.5], [0.], [2.5]])
    model = rust.CalibratedClassifierCV(LogisticRegression(), cv=2).fit(x, y)
    ref = Reference(LogisticRegression(), cv=2).fit(x, y)
    assert_array_equal(model.classes_, ref.classes_)
    assert_allclose(model.predict_proba(q), ref.predict_proba(q), rtol=0, atol=1e-6)
    assert_array_equal(model.predict(q), ref.predict(q))


@pytest.mark.parametrize("base", [LogisticRegression(), KNeighborsClassifier(5), RidgeClassifier()])
@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_calibrated_multiclass_columns_and_normalization(base, method):
    rng = np.random.default_rng(220)
    x = rng.normal(size=(153, 3))
    y = np.array(["pear", "apple", "lime"])[(x + rng.normal(size=x.shape)).argmax(axis=1)]
    q = rng.normal(size=(37, 3))
    model = rust.CalibratedClassifierCV(base, cv=3, method=method).fit(x, y)
    ref = Reference(base, cv=3, method=method).fit(x, y)
    assert not hasattr(base, "classes_")
    assert_array_equal(model.classes_, ref.classes_)
    p = model.predict_proba(q)
    assert_allclose(p.sum(axis=1), 1., rtol=0, atol=1e-14)
    # Different optimizers: the pin stops at a 1e-6 gradient, Rust at 1e-10.
    # Compare probabilities to the native reference test's absolute tolerance.
    assert_allclose(p, ref.predict_proba(q), rtol=0, atol=1e-6 if method == "sigmoid" else 1e-12)
    assert_array_equal(model.predict(q), ref.predict(q))


class _ReportedProbability(ClassifierMixin, BaseEstimator):
    def __init__(self, reverse=False):
        self.reverse = reverse

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        if self.reverse:
            self.classes_ = self.classes_[::-1]
        return self

    def predict_proba(self, X):
        p = np.column_stack([1. - X[:, 0], X[:, 0]])
        return p[:, ::-1] if self.reverse else p

    def decision_function(self, X):
        raise AssertionError("1.10 prefers predict_proba when both responses exist")


@pytest.mark.parametrize("reverse", [False, True])
def test_platt_targets_use_only_held_out_counts_and_probability_log_odds(reverse):
    # Two examples per class on the holdout give Platt targets 1/4 and 3/4.
    # Those equal the reported probabilities, so the correct map is the
    # identity even between the two knots. Training counts would change it.
    x = np.array([.9, .1, .25, .75, .25, .75])[:, None]
    y = np.array([11, 37] * 3)
    cv = [([0, 1], [2, 3, 4, 5])]
    q = np.array([[.1], [.35], [.6], [.9]])
    model = rust.CalibratedClassifierCV(_ReportedProbability(reverse), cv=cv).fit(x, y)
    assert_allclose(model.predict_proba(q)[:, 1], q[:, 0], rtol=0, atol=1e-8)
    assert_array_equal(model.predict(q), [11, 11, 37, 37])


def test_invalid_calibration_folds_leave_the_previous_model_usable():
    x = np.arange(8.)[:, None]
    y = np.array(["a", "b"] * 4)
    base = rust.LogisticRegression().fit(x, y[::-1])
    original = base.predict_proba(x)
    model = rust.CalibratedClassifierCV(base, cv=2).fit(x, y)
    before = model.predict_proba(x)
    for cv, message in [
        ([], "at least one"),
        ([([0, 2, 4, 6], [1, 3])], "every class"),
        ([([0, 1, 2, 3], [3, 4])], "disjoint"),
    ]:
        with pytest.raises(ValueError, match=message):
            model.set_params(cv=cv).fit(x, y)
        assert_array_equal(model.predict_proba(x), before)
    assert_array_equal(base.predict_proba(x), original)
