import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import csr_matrix, issparse
from sklearn import feature_selection as ref
from sklearn.base import clone

from sklearn_rust import VarianceThreshold
from sklearn_rust import feature_selection as rust


@pytest.fixture
def data():
    rng = np.random.default_rng(81)
    x = rng.poisson(.31, size=(387, 73)).astype(float)
    classes = np.where(x[:, 3] > 0, "red", np.where(x[:, 2] > 1, "blue", "green"))
    target = x[:, 4] - .2 * x[:, 11] + rng.normal(size=len(x))
    return x[:, ::-1], classes, target


@pytest.mark.parametrize("name", ["f_regression", "r_regression", "chi2", "f_classif"])
@pytest.mark.parametrize("sparse", [False, True])
def test_column_statistics_match_scipy_tails(data, name, sparse):
    x, classes, target = data
    y = target if "regression" in name else classes
    expected = getattr(ref, name)(x, y)
    actual = getattr(rust, name)(csr_matrix(x) if sparse else x, y)
    assert_allclose(actual, expected, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("name,options", [
    ("SelectKBest", dict(k=7)), ("SelectKBest", dict(k="all")),
    ("SelectPercentile", dict(percentile=11)), ("SelectFpr", dict(alpha=.1)),
    ("SelectFwe", dict(alpha=.1)), ("SelectFdr", dict(alpha=.1)),
    ("GenericUnivariateSelect", dict(mode="fdr", param=.1)),
])
def test_sparse_held_out_selection_and_inverse(data, name, options):
    x, y, _ = data
    train, test = csr_matrix(x[:300]), csr_matrix(x[300:])
    expected = getattr(ref, name)(ref.chi2, **options).fit(train, y[:300])
    model = clone(getattr(rust, name)(rust.chi2, **options)).fit(train, y[:300])
    assert_array_equal(model.get_support(), expected.get_support())
    assert_array_equal(model.get_support(True), expected.get_support(True))
    z = model.transform(test)
    assert issparse(z)
    assert_array_equal(z.toarray(), expected.transform(test).toarray())
    assert_array_equal(model.inverse_transform(z).toarray(),
                       expected.inverse_transform(z).toarray())
    assert_array_equal(model.transform(test.toarray()), z.toarray())


def test_invalid_counts_constants_and_score_only_callbacks():
    x = [[0., 1.], [0., 2.], [0., 3.], [0., 5.]]
    y = [0, 0, 1, 1]
    score, p = rust.f_classif(x, y)
    assert np.isnan(score[0]) and np.isnan(p[0])
    assert_array_equal(rust.SelectKBest(rust.r_regression, k=1).fit(x, y).get_support(), [False, True])
    with pytest.raises(ValueError):
        rust.SelectFdr(rust.r_regression).fit(x, y)
    with pytest.raises(ValueError):
        rust.chi2(-np.asarray(x), y)


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("name,options", [("SelectKBest", dict(k=1)), ("SelectFdr", {})])
def test_callback_pairs_match_the_reference(sparse, name, options):
    x = np.eye(2)
    if sparse:
        x = csr_matrix(x)
    y = [0, 1]
    scores = np.array([3., 2.])
    p = np.array([.001, .7])
    for result in [[scores.tolist(), p.tolist()], [scores, p], (scores, p)]:
        def paired(X, y):
            return result

        model = getattr(rust, name)(paired, **options).fit(x, y)
        control = getattr(ref, name)(paired, **options).fit(x, y)
        assert_array_equal(model.scores_, control.scores_)
        assert_array_equal(model.pvalues_, control.pvalues_)
        assert_array_equal(model.get_support(True), control.get_support(True))
    assert_array_equal(scores, [3., 2.])
    assert_array_equal(p, [.001, .7])
    with pytest.raises(ValueError):
        getattr(rust, name)(lambda X, y: [scores, p[:1]], **options).fit(x, y)


def test_two_flat_scores_are_not_mistaken_for_a_pair():
    x = np.eye(2)
    model = rust.SelectKBest(lambda X, y: [3., 2.], k=1).fit(x)
    expected = ref.SelectKBest(lambda X, y: np.array([3., 2.]), k=1).fit(x)
    assert_array_equal(model.get_support(), expected.get_support())
    assert model.pvalues_ is None
    with pytest.raises(ValueError, match="requires p-values"):
        rust.SelectFdr(lambda X, y: [3., 2.]).fit(x)


@pytest.mark.parametrize("layout", ["dense", "csr", "csc"])
def test_variance_threshold_reuses_the_training_mask(layout):
    assert VarianceThreshold is rust.VarianceThreshold
    x = np.array([[-10., 7., 1.], [10., 7., 2.]])
    if layout != "dense":
        x = csr_matrix(x).asformat(layout)
    model = clone(rust.VarianceThreshold())
    control = ref.VarianceThreshold()
    z = model.fit_transform(x)
    expected = control.fit_transform(x)
    assert issparse(z) == (layout != "dense")
    if issparse(z):
        z, expected = z.toarray(), expected.toarray()
    assert_array_equal(z, expected)
    assert_array_equal(model.variances_, control.variances_)
    assert model.n_features_in_ == 3
    for indices in [True, False]:
        assert_array_equal(model.get_support(indices), control.get_support(indices))
    model.get_support(True)[:] = 0  # Editing a returned array must not change the mask.
    query = np.array([[0., 99., 4.], [-2., 1., 0.], [0., 0., 0.]])
    for held in [query, csr_matrix(query)]:
        z = model.transform(held)
        restored = model.inverse_transform(z)
        assert issparse(held) == issparse(z) == issparse(restored)
        expected = control.transform(held)
        inverse = control.inverse_transform(expected)
        if issparse(held):
            z, expected = z.toarray(), expected.toarray()
            restored, inverse = restored.toarray(), inverse.toarray()
        assert_array_equal(z, expected)
        assert_array_equal(restored, inverse)
    with pytest.raises(ValueError):
        model.transform(query[:, :2])
    with pytest.raises(ValueError):
        model.inverse_transform(csr_matrix(query))


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("padded", [False, True])
def test_dense_variance_uses_logical_order_for_strided_training_rows(order, padded):
    n = 100_000
    step = 2 if padded else 1
    x = np.full((n * step, 3), np.inf, order=order)[::step]
    x[:, 0] = 0.1
    x[:, 1] = 1e12 + np.arange(n) % 2
    x[:, 2] = 2 * (np.arange(n) % 2)
    for train in (x, x[::-1]):
        for cutoff in (1e-26, 0.4):
            expected = ref.VarianceThreshold(cutoff).fit(train)
            actual = rust.VarianceThreshold(cutoff).fit(train)
            assert_array_equal(actual.variances_, expected.variances_)
            assert_array_equal(actual.get_support(), expected.get_support())


def test_sparse_variance_canonicalizes_duplicates_on_a_copy():
    # The first row is unsorted and repeats the third column.
    x = csr_matrix(([1., 3., -1., 2.], [2, 0, 2, 0], [0, 3, 4, 4]), shape=(3, 4))
    original = x.copy()
    fit = rust.VarianceThreshold().fit(x)
    expected = ref.VarianceThreshold().fit(x.toarray())
    assert_allclose(fit.variances_, expected.variances_)
    assert_array_equal(fit.get_support(True), [0])
    assert_array_equal(x.data, original.data)
    assert_array_equal(x.indices, original.indices)


def test_variance_missing_columns_and_nonfinite_inverse():
    x = [[np.nan, -10., -10., 7.], [np.nan, 10., 10., np.nan],
         [np.nan, np.nan, -10., np.nan], [np.nan, np.nan, 10., np.nan]]
    with pytest.warns(RuntimeWarning):
        control = ref.VarianceThreshold().fit(x)
    model = rust.VarianceThreshold().fit(x)
    assert_array_equal(model.variances_, control.variances_)
    assert_array_equal(model.get_support(True), [1, 2])
    held = [[np.nan, 42., np.nan, 3.]]
    assert_array_equal(model.transform(held), control.transform(held))
    for value in [np.nan, np.inf, -np.inf]:
        with pytest.raises(ValueError):
            model.inverse_transform([[value, 2.]])
        with pytest.raises(ValueError):
            model.fit([[value, np.nan], [1., 3.]])
    assert_array_equal(model.get_support(True), [1, 2])


@pytest.mark.parametrize("layout", ["csr", "csc"])
def test_variance_distinguishes_stored_nans_from_absent_zeros(layout):
    x = csr_matrix([[np.nan, 2., 0., -10.], [4., 1., 3., 10.], [0., 0., 0., np.nan]])
    train = x.asformat(layout)
    original = train.data.copy()
    held = csr_matrix([[np.nan, 1., 0., 4.], [0., 0., 0., 0.], [3., 0., 0., np.nan]])
    for cutoff in [0., 2.]:
        model = rust.VarianceThreshold(cutoff)
        control = ref.VarianceThreshold(cutoff)
        z = model.fit_transform(train)
        expected = control.fit_transform(train)
        assert issparse(z)
        assert_array_equal(model.variances_, control.variances_)
        assert_array_equal(model.get_support(), control.get_support())
        assert_array_equal(z.toarray(), expected.toarray())
        projected, expected = model.transform(held), control.transform(held)
        restored = model.inverse_transform(projected)
        inverse = control.inverse_transform(expected).tocsr()
        for actual, target in [(projected, expected.tocsr()), (restored, inverse)]:
            assert issparse(actual)
            assert actual.shape == target.shape
            assert_array_equal(actual.indptr, target.indptr)
            assert_array_equal(actual.indices, target.indices)
            assert_array_equal(actual.data, target.data)
    assert_array_equal(train.data, original)
    with pytest.raises(ValueError, match="finite"):
        rust.f_regression(train, [1., 2., 3.])
    for value in [np.inf, -np.inf]:
        bad = csr_matrix([[value, 1.], [np.nan, 2.]])
        for cls in [rust.VarianceThreshold, ref.VarianceThreshold]:
            with pytest.raises(ValueError):
                cls().fit(bad)
