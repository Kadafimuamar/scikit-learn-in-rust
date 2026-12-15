"""Density connectivity, weighted centroid fits and streaming updates."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import cluster
from sklearn.base import clone
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score

import sklearn_rust as rust
from sklearn_rust import cluster as native


@pytest.mark.parametrize("weighted", [True, False])
def test_dbscan_nonconvex_partition_and_outliers(weighted):
    x, _ = make_moons(n_samples=900, noise=0.045, random_state=201)
    x = np.vstack([x, x[:5], [8, 12], [-4, 6]])[::-1, ::-1]
    w = None if not weighted else np.random.default_rng(8).integers(-1, 4, size=len(x))
    kwargs = dict(eps=0.105, min_samples=8)
    model = rust.DBSCAN(**kwargs)
    ref = DBSCAN(**kwargs).fit(x, sample_weight=w)
    pred = model.fit_predict(x, sample_weight=w)
    assert clone(model).get_params() == kwargs
    assert adjusted_rand_score(ref.labels_, pred) == 1
    assert_array_equal(pred == -1, ref.labels_ == -1)
    assert_array_equal(model.core_sample_indices_, ref.core_sample_indices_)
    assert_array_equal(model.components_, ref.components_)
    assert model.n_clusters_ == len(set(ref.labels_) - {-1})


def test_dbscan_border_tie_and_inhibitory_weights():
    x = np.array([[0], [1], [1.5], [1.5], [1.5], [-1], [-1.5], [-1.5], [-1.5]])
    model = rust.DBSCAN(eps=1, min_samples=4)
    ref = DBSCAN(eps=1, min_samples=4)
    for batch in [x, -x, x[::-1]]:
        assert_array_equal(model.fit_predict(batch), ref.fit_predict(batch))
    assert_array_equal(model.fit_predict([[1], [1], [10]], sample_weight=[4, -1, 5]), [-1, -1, 0])
    with pytest.raises(ValueError):
        model.fit(x, sample_weight=[1])
    assert_array_equal(model.labels_, [-1, -1, 0])
    model.fit(x[:1])
    assert model.components_.shape == (0, 1)
    assert model.n_clusters_ == 0


def test_dbscan_scalar_weights_and_failed_refit():
    x = [[0.], [1.], [2.], [8.]]
    fit = rust.DBSCAN(eps=1, min_samples=3)
    for w in (1., 2, -.5, np.float32(1.5), [2., 1., -3., 0.]):
        ref = DBSCAN(eps=1, min_samples=3).fit(x, sample_weight=w)
        assert_array_equal(fit.fit_predict(x, sample_weight=w), ref.labels_)
        assert_array_equal(fit.core_sample_indices_, ref.core_sample_indices_)
    for w, error in [(0, ValueError), (-0., ValueError), ([0., 0., -0., 0.], ValueError),
                     (np.array(1.), TypeError), (np.ones((4, 1)), ValueError)]:
        with pytest.raises(error):
            DBSCAN().fit(x, sample_weight=w)
        with pytest.raises(error):
            fit.fit(x, sample_weight=w)
        assert_array_equal(fit.labels_, [0, 0, -1, -1])
        assert_array_equal(fit.core_sample_indices_, [0])


def cloud():
    rng = np.random.default_rng(791)
    x = rng.normal(size=(537, 13))
    x[np.abs(x) < .96] = 0
    x[:, :3] += rng.normal(size=(5, 3))[np.arange(len(x)) % 5]
    w = rng.uniform(.2, 2.8, len(x))
    w[::13] = 0
    return x, w


@pytest.mark.parametrize("name", ["KMeans", "MiniBatchKMeans"])
@pytest.mark.parametrize("init", ["k-means++", "random", "explicit"])
@pytest.mark.parametrize("compressed", [False, True])
def test_weighted_clusters_and_unseen_distances(name, init, compressed):
    x, w = cloud()
    settings = dict(n_clusters=5, random_state=13, max_iter=25, n_init=3,
                    tol=1e-5, init=init)
    if init == "explicit":
        settings.update(init=x[1:6].copy(), n_init=1)
    if name == "MiniBatchKMeans":
        settings.update(batch_size=48, init_size=113, max_no_improvement=15)
    if compressed:
        x = sparse.csc_matrix(x)
    query = x[463:]
    train = x[:463]
    actual = getattr(rust, name)(**settings)
    ref = getattr(cluster, name)(**settings).fit(train, sample_weight=w[:463])
    labels = actual.fit_predict(train, sample_weight=w[:463])
    assert clone(actual).n_clusters == 5
    assert_allclose(actual.cluster_centers_, ref.cluster_centers_, atol=1e-12)
    assert_array_equal(labels, ref.labels_)
    assert_allclose(actual.inertia_, ref.inertia_, rtol=1e-12)
    assert actual.n_iter_ == ref.n_iter_
    if name == "MiniBatchKMeans":
        assert actual.n_steps_ == ref.n_steps_
        assert_allclose(actual._counts, ref._counts, atol=1e-13)
    assert_array_equal(actual.get_feature_names_out(), ref.get_feature_names_out())
    assert_array_equal(actual.predict(query), ref.predict(query))
    assert_allclose(actual.transform(query), ref.transform(query), atol=1e-12)
    assert_allclose(actual.score(query, sample_weight=w[463:]),
                    ref.score(query, sample_weight=w[463:]), rtol=1e-12)


@pytest.mark.parametrize("reassignment_ratio", [0., .5])
@pytest.mark.parametrize("init", ["k-means++", "random", "explicit"])
def test_online_assignment_counts_inertia_and_reassignment(reassignment_ratio, init):
    x, w = cloud()
    if init == "explicit":
        init = x[5:10].copy()
        init[0] += 1000  # deliberately leave one centroid with no neighbors
    settings = dict(n_clusters=5, init=init, batch_size=28, random_state=118,
                    reassignment_ratio=reassignment_ratio)
    actual = rust.MiniBatchKMeans(**settings)
    ref = cluster.MiniBatchKMeans(**settings)
    for i, part in enumerate(np.array_split(np.arange(len(x)), [81, 82, 99, 153, 311, 401])):
        batch = sparse.csr_matrix(x[part]) if i % 2 else x[part]
        for model in [actual, ref]:
            model.partial_fit(batch, sample_weight=w[part])
        assert actual.n_steps_ == ref.n_steps_
        assert_allclose(actual.cluster_centers_, ref.cluster_centers_, atol=1e-12)
        assert_allclose(actual._counts, ref._counts, atol=1e-12)
        assert_array_equal(actual.labels_, ref.labels_)
        assert_allclose(actual.inertia_, ref.inertia_, rtol=1e-12)
    before = actual.cluster_centers_.copy()
    with pytest.raises(ValueError):
        actual.partial_fit(x[:, :-1])
    assert_array_equal(actual.cluster_centers_, before)
    assert_array_equal(actual.predict(x), ref.predict(x))


@pytest.mark.parametrize("tol", [0., .02])
def test_minibatch_smoothed_inertia_and_stopping(tol):
    x, _ = cloud()
    opts = dict(n_clusters=4, random_state=19, compute_labels=False, max_iter=8,
                max_no_improvement=None, tol=tol, batch_size=47)
    ours = rust.MiniBatchKMeans(**opts).fit(x)
    ref = cluster.MiniBatchKMeans(**opts).fit(x)
    assert ours.n_steps_ == ref.n_steps_
    assert not hasattr(ours, "labels_")
    assert_allclose(ours.inertia_, ref.inertia_, rtol=1e-12)
    assert_allclose(ours.cluster_centers_, ref.cluster_centers_, atol=1e-12)
    assert_allclose(ours.score(x), ref.score(x), rtol=1e-12)


@pytest.mark.parametrize("strategy", ["biggest_inertia", "largest_cluster"])
@pytest.mark.parametrize("init", ["k-means++", "random"])
@pytest.mark.parametrize("compressed", [False, True])
def test_bisection_tree_routes_and_flat_distances(strategy, init, compressed):
    x, w = cloud()
    if compressed:
        x = sparse.csr_matrix(x)
    opts = dict(n_clusters=9, n_init=3, init=init, random_state=24, bisecting_strategy=strategy)
    ours = rust.BisectingKMeans(**opts)
    ref = cluster.BisectingKMeans(**opts).fit(x[:400], sample_weight=w[:400])
    distances = ours.fit_transform(x[:400], sample_weight=w[:400])
    assert clone(ours).bisecting_strategy == strategy
    assert_allclose(ours.cluster_centers_, ref.cluster_centers_, atol=1e-12)
    assert_allclose(distances, ref.transform(x[:400]), atol=1e-12)
    assert_allclose(ours.inertia_, ref.inertia_, rtol=1e-12)
    assert_array_equal(ours.labels_, ref.labels_)
    query = x[400:]
    assert_array_equal(ours.predict(query), ref.predict(query))
    assert np.any(ours.predict(query) != ours.transform(query).argmin(axis=1))
    assert_allclose(ours.score(query, sample_weight=w[400:]),
                    ref.score(query, sample_weight=w[400:]), rtol=1e-12)


@pytest.mark.parametrize("settings", [
    {}, {"bandwidth": .43, "bin_seeding": True, "min_bin_freq": 4, "cluster_all": False},
    {"bandwidth": .5, "seeds": [[-1., 0.], [1., 0.], [0., 2.], [20., -30.]], "max_iter": 2},
    {"bandwidth": .6, "max_iter": 0},
])
def test_mean_shift_density_order_and_orphans(settings):
    rng = np.random.default_rng(291)
    centers = np.array([[-1., 0.], [1., 0.], [0., 2.]])
    x = centers[rng.integers(3, size=217)] + rng.normal(size=(217, 2)) * .29
    x[-1] = [8, 6]
    ref = cluster.MeanShift(**settings).fit(x)
    fit = rust.MeanShift(**settings)
    assert_array_equal(fit.fit_predict(x), ref.labels_)
    assert_allclose(fit.cluster_centers_, ref.cluster_centers_, atol=1e-12)
    assert ref.n_iter_ == fit.n_iter_
    assert_array_equal(fit.predict(centers), ref.predict(centers))
    assert_array_equal(fit.predict(x[-1:]), ref.predict(x[-1:]))
    assert clone(fit).get_params() == fit.get_params()


def test_bandwidth_subsampling_grid_and_empty_neighborhood():
    x, _ = cloud()
    for size in [None, 125, 12]:
        opts = dict(n_samples=size, quantile=.21, random_state=36)
        assert_allclose(native.estimate_bandwidth(x, **opts), cluster.estimate_bandwidth(x, **opts))
    assert_allclose(native.get_bin_seeds(x[:, :2], .5, 4), cluster.get_bin_seeds(x[:, :2], .5, 4))
    with pytest.raises(ValueError):
        rust.MeanShift(bandwidth=1., seeds=[[100, 100]]).fit(x[:, :2])


@pytest.mark.parametrize("kind", ["dense", "csr", "precomputed"])
@pytest.mark.parametrize("preference", ["median", "scalar", "vector"])
def test_affinity_messages_exemplars_and_convergence(kind, preference):
    x = np.random.default_rng(15).normal(size=(73, 4))
    train, query = x[:64], x[64:]
    opts = dict(random_state=79, damping=.72, convergence_iter=11, max_iter=300,
                preference={"median": None, "scalar": -4., "vector": np.linspace(-7, -1, 64)}[preference])
    if kind == "csr":
        train, query = sparse.csr_matrix(train), sparse.csr_matrix(query)
    if kind == "precomputed":
        opts["affinity"] = "precomputed"
        train = -(np.abs(train[:, None] - train[None, :])).sum(axis=2)
        train[:, 2] *= .7  # asymmetric similarities are valid
    ref = cluster.AffinityPropagation(**opts).fit(train)
    fit = rust.AffinityPropagation(**opts)
    assert_array_equal(fit.fit_predict(train), ref.labels_)
    assert fit.converged_ and fit.n_iter_ == ref.n_iter_
    assert_allclose(fit.affinity_matrix_, ref.affinity_matrix_, atol=1e-12)
    assert_array_equal(fit.cluster_centers_indices_, ref.cluster_centers_indices_)
    if kind == "precomputed":
        assert not hasattr(fit, "cluster_centers_")
        with pytest.raises(ValueError):
            fit.predict(train)
    else:
        if kind == "csr":
            assert sparse.issparse(fit.cluster_centers_)
            assert_array_equal(fit.cluster_centers_.toarray(), ref.cluster_centers_.toarray())
        else:
            assert_array_equal(fit.cluster_centers_, ref.cluster_centers_)
        assert_array_equal(fit.predict(query), ref.predict(query))


def test_precomputed_refit_clears_centers_and_failed_convergence_is_visible():
    x = np.array([[0.], [2.], [5.]])
    m = rust.AffinityPropagation(max_iter=1, preference=-1e5, random_state=0).fit(x)
    assert not m.converged_
    assert m.cluster_centers_.shape == (0, 1)
    assert_array_equal(m.predict(x), [-1, -1, -1])
    m.set_params(affinity="precomputed", preference=1.).fit(np.zeros((3, 3)))
    assert not hasattr(m, "cluster_centers_")
    assert_array_equal(m.labels_, [0, 1, 2])
