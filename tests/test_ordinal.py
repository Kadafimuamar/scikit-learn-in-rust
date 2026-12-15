"""Distinguish an observed missing value from an unseen category per feature."""
import numpy as np
import pytest
from numpy.testing import assert_array_equal
from sklearn.base import clone
from sklearn.preprocessing import OrdinalEncoder as Reference

from sklearn_rust import OrdinalEncoder


@pytest.mark.parametrize("dtype,missing,unknown", [
    (np.float64, np.nan, -1), (np.float32, -7, np.nan),
    (np.float64, np.nan, np.nan), (np.int32, -7, -1), (np.int16, -1, -1),
])
def test_per_feature_missing_and_unknown_codes_round_trip(dtype, missing, unknown):
    train = np.array([[1., 1., np.nan], [np.nan, 2., np.nan], [2., 3., np.nan]])
    query = np.array([[np.nan, np.nan, np.nan], [1., 3., 7.], [7., 4., np.nan]])
    opts = dict(handle_unknown="use_encoded_value", unknown_value=unknown,
                encoded_missing_value=missing, dtype=dtype)
    ours, ref = OrdinalEncoder(**opts), Reference(**opts)
    assert clone(ours).get_params() == ours.get_params()
    actual = ours.fit_transform(train)
    assert_array_equal(actual, ref.fit_transform(train), strict=True)
    for a, b in zip(ours.categories_, ref.categories_, strict=True):
        assert_array_equal(a, b, strict=True)
    assert_array_equal(ours.get_feature_names_out(), ref.get_feature_names_out())
    codes = ours.transform(query)
    expected = ref.transform(query)
    assert_array_equal(codes, expected, strict=True)
    saved = codes.copy()
    inverse = ours.inverse_transform(codes)
    reference = ref.inverse_transform(expected.copy())
    for a, b in zip(inverse.flat, reference.flat, strict=True):
        assert_array_equal(a, b)
    assert_array_equal(codes, saved, strict=True)


def test_default_ordinal_missing_needs_a_training_example_in_that_column():
    x = [[1.], [np.nan], [2.]]
    model = OrdinalEncoder()
    assert_array_equal(model.fit_transform(x), [[0.], [np.nan], [1.]])
    assert_array_equal(model.categories_[0], [1., 2., np.nan])
    assert_array_equal(model.inverse_transform([[np.nan], [1.]]), [[np.nan], [2.]])
    model.fit([[1.], [2.]])
    with pytest.raises(ValueError):
        model.transform([[np.nan]])


def test_string_none_and_nan_are_three_different_categories():
    x = np.array([["red"], [None], [np.nan], ["blue"]], dtype=object)
    params = dict(encoded_missing_value=-2, handle_unknown="use_encoded_value", unknown_value=-1)
    model, ref = OrdinalEncoder(**params).fit(x), Reference(**params).fit(x)
    q = [["green"], [None], ["red"], [np.nan]]
    assert_array_equal(model.transform(q), ref.transform(np.asarray(q, dtype=object)))
    assert model.categories_[0].tolist()[:3] == ["blue", "red", None]
    assert np.isnan(model.categories_[0][-1])
    original = model.inverse_transform(model.transform(x))
    assert original[1, 0] is None and np.isnan(original[2, 0])


@pytest.mark.parametrize("opts", [
    {"encoded_missing_value": 0}, {"encoded_missing_value": 1},
    {"encoded_missing_value": "nan"}, {"dtype": np.int32},
    {"handle_unknown": "use_encoded_value", "unknown_value": 1},
    {"handle_unknown": "use_encoded_value", "unknown_value": np.nan,
     "encoded_missing_value": -1, "dtype": np.int32},
])
def test_conflicting_codes_and_unrepresentable_nan_fail_at_fit(opts):
    for cls in (Reference, OrdinalEncoder):
        with pytest.raises((ValueError, TypeError)):
            cls(**opts).fit([[1.], [2.], [np.nan]])


def test_missing_code_is_reserved_only_in_columns_with_missing_training_values():
    x = [[1., 7.], [np.nan, 8.], [1., 9.]]
    model = OrdinalEncoder(encoded_missing_value=1, dtype=np.int16)
    assert_array_equal(model.fit_transform(x), np.array([[0, 0], [1, 1], [0, 2]], dtype=np.int16),
                       strict=True)
    with pytest.raises(ValueError):
        model.fit([[1.], [2.], [np.nan]])
    assert_array_equal(model.transform(x), [[0., 0.], [1., 1.], [0., 2.]])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_strided_numeric_vocabulary_matches_reference_and_preserves_input(dtype):
    rng = np.random.default_rng(164)
    x = rng.integers(-17, 11, size=(8192, 9)).astype(dtype)[::-1, ::2]
    x[::3, ::2] = np.nan
    q = rng.integers(-19, 13, size=(5, 4097)).astype(dtype).T
    q[::7] = np.nan
    saved = q.copy()
    opts = dict(unknown_value=-1, handle_unknown="use_encoded_value")
    ours, ref = OrdinalEncoder(**opts).fit(x), Reference(**opts).fit(x)
    for a, b in zip(ours.categories_, ref.categories_, strict=True):
        assert_array_equal(a, b, strict=True)
    assert_array_equal(ours.transform(q), ref.transform(q), strict=True)
    assert_array_equal(q, saved, strict=True)
