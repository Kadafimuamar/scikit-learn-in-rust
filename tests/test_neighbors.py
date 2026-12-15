"""Independent checks for Euclidean search, sparse graphs and novelty scores."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn import neighbors
from sklearn.base import clone

import sklearn_rust as rust


@pytest.mark.parametrize("width", [3, 17])
def test_exact_queries_and_training_self_exclusion(width):
    rng = np.random.default_rng(73)
    x = rng.normal(size=(330, width))
    query = rng.normal(size=(24, width))[:, ::-1]
    args = dict(n_neighbors=11, radius=.8*np.sqrt(width))
    index = rust.NearestNeighbors(**args).fit(x)
    ref = neighbors.NearestNeighbors(**args, algorithm="brute").fit(x)
    for q in (None, query):
        distances, ids = index.kneighbors(q)
        expected, expected_ids = ref.kneighbors(q)
        assert_array_equal(ids, expected_ids)
        assert_allclose(distances, expected, atol=1e-12)
        assert_array_equal(index.kneighbors(q, 2, False), ids[:, :2])
        d, j = index.radius_neighbors(q, sort_results=True)
        rd, rj = ref.radius_neighbors(q, sort_results=True)
        assert d.ndim == j.ndim == 1 and j.dtype == object
        for a, b, c, e in zip(d, j, rd, rj, strict=True):
            assert_array_equal(b, e)
            assert_allclose(a, c, atol=1e-12)
    assert_allclose(index.kneighbors_graph().toarray(), ref.kneighbors_graph().toarray())
    assert_allclose(index.radius_neighbors_graph(query, mode="distance").toarray(),
                    ref.radius_neighbors_graph(query, mode="distance").toarray(), atol=1e-12)


def test_duplicate_zero_distance_edges_are_explicit():
    x = [[1.], [1.], [4.]]
    index = rust.NearestNeighbors(radius=0.).fit(x)
    assert_array_equal(index.kneighbors(None, 1, False), [[1], [0], [0]])
    assert_array_equal(index.radius_neighbors(return_distance=False)[0], [1])
    assert_array_equal(index.radius_neighbors(x, return_distance=False)[0], [0, 1])
    graph = index.radius_neighbors_graph(mode="distance")
    assert graph.nnz == 2 and graph.data.sum() == 0.
    with pytest.raises(ValueError):
        index.kneighbors(n_neighbors=len(x))
    with pytest.raises(ValueError):
        index.radius_neighbors(radius=-.5)


@pytest.mark.parametrize("width", [3, 17])
def test_radius_neighbors_includes_exact_boundary(width):
    # Keep the query at the origin so subtraction preserves the one-ULP gaps.
    x = np.zeros((330, width))
    x[:, 0] = np.arange(len(x)) + 2.
    x[:3, 0] = [np.nextafter(1., 2.), 1., np.nextafter(1., 0.)]
    query = np.zeros((1, width))
    model = rust.NearestNeighbors(radius=1.).fit(x)
    ref = neighbors.NearestNeighbors(radius=1., algorithm="brute").fit(x)

    distances, ids = model.radius_neighbors(query, sort_results=True)
    expected, expected_ids = ref.radius_neighbors(query, sort_results=True)
    assert_array_equal(ids[0], [2, 1])
    assert_array_equal(ids[0], expected_ids[0])
    assert_array_equal(distances[0], expected[0])


@pytest.mark.parametrize("name", ["KNeighborsTransformer", "RadiusNeighborsTransformer"])
@pytest.mark.parametrize("mode", ["distance", "connectivity"])
def test_graph_transformers(name, mode):
    rng = np.random.default_rng(5)
    x = rng.normal(size=(131, 3))
    model = getattr(rust, name)(mode=mode)
    ref = getattr(neighbors, name)(mode=mode)
    actual = model.fit_transform(x)
    expected = ref.fit_transform(x)
    assert clone(model).get_params() == model.get_params()
    assert actual.format == "csr" and actual.nnz == expected.nnz
    assert_allclose(actual.toarray(), expected.toarray(), atol=1e-12)
    q = rng.normal(size=(25, 3))
    assert_allclose(model.transform(q).toarray(), ref.transform(q).toarray(), atol=1e-12)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_radius_supervision_and_outliers(weights):
    x = [[0.], [0.], [1.], [3.], [4.]]
    y = ["a", "b", "b", "c", "b"]
    query = [[0.], [.6], [1.5], [3.1], [20.]]
    args = dict(radius=1., weights=weights, outlier_label="most_frequent")
    cls = rust.RadiusNeighborsClassifier(**args).fit(x, y)
    ref = neighbors.RadiusNeighborsClassifier(**args).fit(x, y)
    assert_array_equal(cls.predict(query), ref.predict(query))
    assert_allclose(cls.predict_proba(query), ref.predict_proba(query))
    with pytest.raises(ValueError, match="no neighbors"):
        rust.RadiusNeighborsClassifier().fit(x, y).predict(query)
    cls.set_params(outlier_label="unknown").fit(x, y)
    assert cls.predict(query)[-1] == "unknown"
    with pytest.warns(UserWarning, match="zero probabilities"):
        assert cls.predict_proba(query)[-1].sum() == 0.
    values = [1., 2., 4., 7., 11.]
    actual = rust.RadiusNeighborsRegressor(weights=weights).fit(x, values)
    expected = neighbors.RadiusNeighborsRegressor(weights=weights).fit(x, values)
    assert_allclose(actual.predict(query[:-1]), expected.predict(query[:-1]))
    with pytest.warns(UserWarning, match="NaN"):
        assert np.isnan(actual.predict(query)[-1])


@pytest.mark.parametrize("fraction", ["auto", .12])
def test_local_outlier_factor_and_novelty_are_distinct(fraction):
    rng = np.random.default_rng(870)
    x = rng.normal(size=(400, 4))
    x[::21] *= 4.
    query = rng.normal(size=(103, 4))
    args = dict(n_neighbors=13, contamination=fraction)
    model = rust.LocalOutlierFactor(**args)
    ref = neighbors.LocalOutlierFactor(**args)
    assert_array_equal(model.fit_predict(x), ref.fit_predict(x))
    assert_allclose(model.negative_outlier_factor_, ref.negative_outlier_factor_, atol=1e-12)
    assert_allclose(model.offset_, ref.offset_, atol=1e-12)
    with pytest.raises(AttributeError):
        model.predict(query)
    model = clone(model).set_params(novelty=True).fit(x)
    ref = clone(ref).set_params(novelty=True).fit(x)
    with pytest.raises(AttributeError):
        model.fit_predict(x)
    assert_allclose(model.score_samples(query), ref.score_samples(query), atol=1e-12)
    assert_allclose(model.decision_function(x), ref.decision_function(x), atol=1e-12)
    assert_array_equal(model.predict(query), ref.predict(query))


@pytest.mark.parametrize("rank", [2, 3, 4])
def test_nca_automatic_starting_metric(rank):
    from sklearn.datasets import load_iris
    x, y = load_iris(return_X_y=True)
    # Stop before the first update to isolate LDA, PCA and identity initialization.
    args = dict(n_components=rank, tol=1e9)
    a = rust.NeighborhoodComponentsAnalysis(**args).fit(x, y).components_
    b = neighbors.NeighborhoodComponentsAnalysis(**args).fit(x, y).components_
    assert_allclose(a.T @ a, b.T @ b, atol=1e-10)


def test_nca_seeded_start_and_warm_start_stream_consumption():
    x = np.random.default_rng(174).normal(size=(56, 4))
    y = np.arange(len(x)) % 3
    state = np.random.RandomState(42)
    reference_state = np.random.RandomState(42)
    opts = dict(n_components=2, tol=1e9, init="random", warm_start=True)
    model = rust.NeighborhoodComponentsAnalysis(**opts, random_state=state)
    ref = neighbors.NeighborhoodComponentsAnalysis(**opts, random_state=reference_state)
    for _ in range(2):
        assert_allclose(model.fit(x, y).components_, ref.fit(x, y).components_)
        assert state.randint(2**32) == reference_state.randint(2**32)
    with pytest.raises(ValueError, match="seed"):
        model.set_params(random_state=2**32).fit(x, y)


def test_nca_first_step_and_leave_one_out_objective():
    rng = np.random.default_rng(908)
    x = rng.normal(size=(125, 4))
    y = np.where(x[:, 0] > x[:, 2], "left", "right")
    params = dict(n_components=2, init="identity", max_iter=1)
    # The reference accepts numeric class IDs only; NCA uses equality alone.
    ref = neighbors.NeighborhoodComponentsAnalysis(**params).fit(x, (y == "left").astype(int))
    model = rust.NeighborhoodComponentsAnalysis(**params).fit(x, y)
    assert_allclose(model.components_, ref.components_, atol=1e-10)
    score = model.objective_
    z = model.set_params(warm_start=True, max_iter=15).fit_transform(x, y)
    assert model.objective_ > score
    assert_allclose(z, x @ model.components_.T, atol=1e-10)
    # The independent dense definition materializes pairwise weights for this small case.
    logp = -np.sum((z[:, None] - z[None, :])**2, axis=2)
    np.fill_diagonal(logp, -np.inf)
    weights = np.exp(logp - logp.max(1, keepdims=True))
    expected = ((weights / weights.sum(1, keepdims=True)) * (y[:, None] == y)).sum()
    assert_allclose(model.objective_, expected, atol=1e-10)
    with pytest.raises(ValueError):
        model.fit(x[:, :3], y)
