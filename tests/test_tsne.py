"""Check t-SNE affinities, objective, and neighborhoods independently of axis choices."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import csr_matrix
from scipy.spatial.distance import pdist, squareform
from sklearn import manifold
from sklearn.base import clone
from sklearn.datasets import load_digits
from sklearn.manifold import _t_sne
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import kneighbors_graph

import sklearn_rust as rust
from sklearn_rust.manifold import trustworthiness


@pytest.mark.parametrize("method", ["exact", "barnes_hut"])
@pytest.mark.parametrize("masked", [False, True])
def test_seeded_map_is_independent_of_layout(method, masked):
    rng = np.random.default_rng(0)
    x = rng.integers(0, 4, (40, 4)).astype(float) + rng.random((40, 4)) * .01
    # Jitter fills every zero in the reported input. Also test actual gaps.
    if masked:
        x[rng.random(x.shape) < .4] = 0.
    sparse = csr_matrix(x)
    opts = dict(method=method, init="random", random_state=0, perplexity=5)
    dense = rust.TSNE(**opts).fit(x)
    other = rust.TSNE(**opts).fit(sparse)
    assert_array_equal(dense.joint_probabilities(x).toarray(),
                       other.joint_probabilities(sparse).toarray())
    assert_array_equal(dense.embedding_, other.embedding_)
    assert dense.kl_divergence_ == other.kl_divergence_
    assert dense.n_iter_ == other.n_iter_


@pytest.mark.parametrize("metric,params", [
    ("euclidean", None), ("manhattan", None), ("minkowski", {"p": 3}), ("cosine", None),
])
def test_sparse_affinities_preserve_floating_point_order(metric, params):
    rng = np.random.default_rng(163)
    x = rng.normal(size=(103, 9))
    x[rng.random(x.shape) < .6] = 0.
    x[:, 0] = rng.normal(size=len(x))
    model = rust.TSNE(metric=metric, metric_params=params, init="random", perplexity=6)
    expected = model.joint_probabilities(x).toarray()
    assert_array_equal(model.joint_probabilities(csr_matrix(x)).toarray(), expected)


def test_sparse_tsne_explicit_start():
    rng = np.random.default_rng(16)
    x = rng.normal(size=(40, 6))
    x[np.abs(x) < .8] = 0.
    start = rng.normal(scale=1e-4, size=(len(x), 2))
    model = rust.TSNE(init=start, perplexity=5, max_iter=300)
    assert_array_equal(model.fit_transform(x), clone(model).fit_transform(csr_matrix(x)))


@pytest.mark.parametrize("method", ["exact", "barnes_hut"])
def test_sparse_tsne_default_pca_initialization(method):
    x = np.random.default_rng(16).normal(size=(40, 6))
    x[np.abs(x) < .8] = 0
    data = csr_matrix(x)
    params = dict(perplexity=5, random_state=16, method=method)
    model = rust.TSNE(**params)
    z = model.fit_transform(data)
    ref = manifold.TSNE(**params).fit_transform(data)
    quality = manifold.trustworthiness(x, z, n_neighbors=5)
    reference_quality = manifold.trustworthiness(x, ref, n_neighbors=5)
    assert z.shape == (40, 2)
    assert np.isfinite(z).all()
    assert np.isfinite(model.kl_divergence_)
    assert quality > .8
    assert quality > reference_quality - .1


def test_precomputed_distances_reject_pca_initialization():
    x = np.random.default_rng(16).normal(size=(40, 6))
    # PCA on precomputed distances remains undefined.
    with pytest.raises(ValueError):
        rust.TSNE(perplexity=5, metric="precomputed").fit(csr_matrix(pairwise_distances(x)))


@pytest.mark.parametrize("method", ["exact", "barnes_hut"])
def test_affinities_match_sklearn_binary_search(method):
    x = np.random.default_rng(582).normal(size=(105, 7))
    model = rust.TSNE(method=method, perplexity=10, init="random")
    if method == "exact":
        distances = pairwise_distances(x, squared=True)
        ref = squareform(_t_sne._joint_probabilities(distances, 10, 0))
    else:
        distances = kneighbors_graph(x, n_neighbors=31, mode="distance")
        distances.data **= 2
        ref = _t_sne._joint_probabilities_nn(distances, 10, 0).toarray()
    p = model.joint_probabilities(csr_matrix(x)).toarray()
    # Compare at the 1e-5 entropy tolerance, then feed the solver the same
    # rounded squared distances as scikit-learn to isolate arithmetic error.
    assert_allclose(p, ref, rtol=1e-5, atol=2e-8)
    rounded = np.sqrt(pairwise_distances(x, squared=True).astype(np.float32).astype(float))
    matched = model.set_params(metric="precomputed").joint_probabilities(rounded).toarray()
    assert_allclose(matched, ref, atol=1e-13, rtol=1e-12)
    assert_allclose(p.sum(), 1., atol=1e-14)
    assert_array_equal(p, p.T)
    assert_array_equal(p.diagonal(), 0.)


@pytest.mark.parametrize("metric", ["euclidean", "cosine", "manhattan", "precomputed"])
def test_trustworthiness_uses_original_space_ranks(metric):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(87, 5))
    z = x[:, 2:4] + rng.normal(scale=.1, size=(87, 2))
    if metric == "precomputed":
        x = pairwise_distances(x)
    for k in (1, 7, 43):
        ref = manifold.trustworthiness(x, z, n_neighbors=k, metric=metric)
        assert_allclose(trustworthiness(x, z, n_neighbors=k, metric=metric), ref, atol=1e-14)


@pytest.mark.parametrize("method", ["exact", "barnes_hut"])
def test_reported_divergence_is_kl_at_returned_positions(method):
    rng = np.random.default_rng(592)
    x = rng.normal(size=(64, 4))
    cfg = rust.TSNE(method=method, angle=0, perplexity=6, max_iter=315, learning_rate=20.,
                    init=rng.normal(scale=.001, size=(64, 2)))
    p = squareform(cfg.joint_probabilities(x).toarray())
    z = cfg.fit_transform(x)
    q = 1 / (1 + pdist(z, "sqeuclidean"))
    q /= 2 * q.sum()
    expected = 2 * np.sum(p[p > 0] * np.log(p[p > 0] / q[p > 0]))
    assert_allclose(cfg.kl_divergence_, expected, atol=1e-12)
    assert cfg.n_iter_ == 314


@pytest.mark.parametrize("method", ["exact", "barnes_hut"])
def test_digit_neighborhood_quality(method):
    x = load_digits(n_class=5).data[:240]
    settings = dict(method=method, perplexity=16, random_state=80, max_iter=500)
    fit = rust.TSNE(**settings).fit(x)
    ref = manifold.TSNE(**settings).fit(x)
    ours = manifold.trustworthiness(x, fit.embedding_, n_neighbors=7)
    baseline = manifold.trustworthiness(x, ref.embedding_, n_neighbors=7)
    assert ours > .95 and ours >= baseline - .03
    assert fit.learning_rate_ == ref.learning_rate_
    assert_array_equal(fit.get_feature_names_out(), ref.get_feature_names_out())
    assert clone(fit).get_params() == fit.get_params()


def test_tsne_rejects_invalid_geometry():
    data = np.eye(8)
    with pytest.raises(ValueError):
        rust.TSNE(perplexity=8).fit(data)
    with pytest.raises(ValueError):
        rust.TSNE(4, perplexity=3, method="barnes_hut").fit(data)
    with pytest.raises(ValueError):
        rust.TSNE(perplexity=3, metric="precomputed", init="pca").fit(data)
    with pytest.raises(ValueError):
        trustworthiness(data, data, n_neighbors=4)
