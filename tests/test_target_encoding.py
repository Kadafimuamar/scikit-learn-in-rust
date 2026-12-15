"""Compare cross-fitting, category statistics and new-row inference."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import clone
from sklearn.model_selection import KFold
from sklearn.preprocessing import TargetEncoder as Reference

from sklearn_rust import TargetEncoder


@pytest.mark.parametrize("start,dtype", [
    (7, np.int32), (-(2**63), np.int64), (2**53, np.uint64), (2**63, np.uint64),
])
@pytest.mark.parametrize("explicit", [False, True])
def test_integer_keys_survive_cross_fitting_and_unseen_neighbors(start, dtype, explicit):
    keys = [start, start + 1]
    x = np.array(keys * 2, dtype=dtype)[:, None]
    q = np.array([start + 1, start + 2, start], dtype=dtype)[:, None]
    y = np.array([0., 10., 2., 8.])
    opts = dict(target_type="continuous", smooth=0., cv=KFold(2))
    if explicit:
        opts["categories"] = [np.array(keys + [start + 3], dtype=dtype)]
    ref = Reference(**opts)
    oof = ref.fit_transform(x, y)
    assert_array_equal(oof[:, 0], [2., 8., 0., 10.])
    assert_array_equal(ref.transform(q)[:, 0], [9., 5., 1.])
    for train, query in [(x, q.tolist()), (x.tolist(), q)]:
        model = TargetEncoder(**opts)
        assert_array_equal(model.fit_transform(train, y), oof)
        # Compare Python integers: a float-promoted array comparison can hide the bug.
        assert model.categories_[0].tolist() == ref.categories_[0].tolist()
        assert_array_equal(model.encodings_[0], ref.encodings_[0])
        assert_array_equal(model.transform(query), ref.transform(q))
        assert_array_equal(model.fit(train, y).transform(x)[:, 0], [1., 9., 1., 9.])


@pytest.mark.parametrize("start", [2**53, 2**63, 2**64 - 3])
@pytest.mark.parametrize("kind", ["binary", "auto", "multiclass"])
def test_discrete_target_ids_are_encoded_before_float_conversion(start, kind):
    count = 3 if kind == "multiclass" else 2
    x = np.tile(np.arange(count), 2)[:, None]
    y = np.array(list(range(start, start + count)) * 2, dtype=np.uint64)
    opts = dict(target_type=kind, cv=KFold(2), smooth=0.)
    ref = Reference(**opts)
    expected = ref.fit_transform(x, y)
    assert_array_equal(expected, np.eye(count)[x[:, 0]] if count == 3 else x)
    for labels in [y, y.tolist()]:
        model = TargetEncoder(**opts)
        assert_array_equal(model.fit_transform(x, labels), expected)
        assert_array_equal(model.classes_, np.unique(labels), strict=True)
        assert model.classes_.tolist() == ref.classes_.tolist()
        assert_array_equal(model.transform(x), expected)
        assert_array_equal(model.get_feature_names_out(), ref.get_feature_names_out())


def test_exact_boundary_is_not_the_next_integer_and_continuous_targets_stay_numeric():
    key = 2**53
    x = np.array([[key], [7], [key], [7]], dtype=np.int64)
    y = np.array([key, key + 8, key, key + 8], dtype=np.int64)
    model = TargetEncoder(target_type="continuous", smooth=0., cv=KFold(2))
    assert_array_equal(model.fit_transform(x, y)[:, 0], y)
    assert_array_equal(model.transform([[key], [key + 1]])[:, 0], [key, key + 4])
    with pytest.raises(ValueError, match="sorted"):
        TargetEncoder(categories=[[key + 1, key]]).fit(x, y)


def test_python_integer_labels_crossing_the_signed_limit():
    labels = [1, 2**63, 2**63 + 1]
    x = np.tile(np.arange(3), 2)[:, None]
    model = TargetEncoder(smooth=0., cv=KFold(2))
    assert_array_equal(model.fit_transform(x, labels * 2), np.eye(3)[x[:, 0]])
    assert model.classes_.tolist() == labels


@pytest.mark.parametrize("kind", ["continuous", "binary", "multiclass"])
@pytest.mark.parametrize("smooth", ["auto", 0., 5.2])
@pytest.mark.parametrize("shuffle", [True, False])
def test_training_and_inference(kind, smooth, shuffle):
    rng = np.random.default_rng(75)
    x = rng.integers(0, 18, size=(133, 3)).astype(float)
    x[::7, 0] = np.nan
    x[:, 1] %= 3
    x[:, 2] = np.arange(len(x))
    if kind == "continuous":
        y = rng.normal(4, 1.1, len(x))
    else:
        y = rng.choice(["tea", "pear", "milk", "bread"][:2 if kind == "binary" else 4], len(x))
    cfg = dict(cv=4, smooth=smooth, shuffle=shuffle, random_state=723 if shuffle else None)
    model, ref = clone(TargetEncoder(**cfg)), Reference(**cfg)
    z, expected = model.fit_transform(x, y), ref.fit_transform(x, y)
    assert model.target_type_ == ref.target_type_ == kind
    assert_array_equal(model.classes_, ref.classes_)
    assert_array_equal(model.get_feature_names_out(), ref.get_feature_names_out())
    assert_allclose(model.target_mean_, ref.target_mean_, atol=1e-13)
    for a, b in zip(model.categories_, ref.categories_, strict=True):
        assert_array_equal(a, b)
    for a, b in zip(model.encodings_, ref.encodings_, strict=True):
        assert_allclose(a, b, atol=1e-13)
    assert_allclose(z, expected, atol=1e-12)
    query = np.vstack((x[::11], [np.nan, 15, 200]))
    assert_allclose(model.transform(query), ref.transform(query), atol=1e-12)
    assert_allclose(model.fit(x, y).transform(x), ref.fit(x, y).transform(x), atol=1e-12)


@pytest.mark.parametrize("categories", ["auto", [["cc", "bb", "aa", "dd"], ["w", "x", "y", "z"]]])
def test_object_categories_and_external_splitter(categories):
    x = np.asarray([["bb", "x"], ["cc", "w"], ["bb", "y"], ["aa", "w"]] * 5, dtype=object)
    y = np.arange(len(x)) % 7
    cfg = dict(categories=categories, target_type="continuous", smooth=3.,
               cv=KFold(5, shuffle=True, random_state=61))
    model, ref = TargetEncoder(**cfg), Reference(**cfg)
    assert_allclose(model.fit_transform(x, y), ref.fit_transform(x, y), atol=1e-13)
    for a, b in zip(model.categories_, ref.categories_, strict=True):
        assert_array_equal(a, b)
    query = [["bb", "w"], ["cc", "z"], ["other", "x"]]
    assert_allclose(model.transform(query), ref.transform(query), atol=1e-13)


def test_missing_objects_and_leakage_guards():
    x = np.array([["red"], [None], [np.nan], ["red"], [np.nan], [None]], dtype=object)
    y = np.array([3., 2., 7., 5., 9., 4.])
    cfg = dict(target_type="continuous", smooth=0., cv=2, shuffle=False)
    model, ref = TargetEncoder(**cfg), Reference(**cfg)
    assert_allclose(model.fit_transform(x, y), ref.fit_transform(x, y))
    assert_allclose(model.transform(x), ref.transform(x))

    class Overlap:
        def split(self, X, y):
            yield np.arange(3), np.arange(3, 6)
            yield np.arange(4, 6), np.arange(4)

    with pytest.raises(ValueError):
        TargetEncoder(cv=Overlap()).fit_transform(x, y)
    with pytest.raises(ValueError):
        TargetEncoder(smooth=-1).fit(x, y)
