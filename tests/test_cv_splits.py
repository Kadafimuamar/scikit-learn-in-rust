import warnings

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from sklearn import model_selection as ref
from sklearn.neighbors import KNeighborsClassifier

import sklearn_rust as rust
from sklearn_rust.model_selection import _kfold_splits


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
    # check_cv only stratifies binary or multiclass targets.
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
