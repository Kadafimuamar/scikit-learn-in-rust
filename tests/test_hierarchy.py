"""Compare actual merges, labels, pooled columns and incremental CF trees."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import cluster
from sklearn.base import clone
from sklearn.metrics import pairwise_distances

import sklearn_rust as rust


@pytest.mark.parametrize("unit,rows", [(1e200, [0, 1, 3]), (1e-200, [0, 3, 4])])
def test_sparse_linkage_matches_dendrogram_in_safe_units(unit, rows):
    x = np.asarray(rows, dtype=float)[:, None]
    options = dict(linkage="single", compute_distances=True)
    expected = cluster.AgglomerativeClustering(**options).fit(x)
    actual = rust.AgglomerativeClustering(**options).fit(sparse.csr_matrix(x * unit))
    assert_array_equal(actual.children_, expected.children_)
    assert_array_equal(actual.labels_, expected.labels_)
    assert_allclose(actual.distances_ / unit, expected.distances_, rtol=1e-14)


@pytest.mark.parametrize("linkage,metric", [("ward", "euclidean")] + [
    (link, metric) for link in ("single", "average", "complete")
    for metric in ("euclidean", "manhattan", "cosine", "precomputed")
])
def test_dendrogram_merges_and_repeated_cuts(linkage, metric):
    x = np.random.default_rng(8).normal(size=(92, 6))
    if metric == "precomputed":
        x = pairwise_distances(x)
    opts = dict(n_clusters=11, linkage=linkage, metric=metric, compute_distances=True)
    ref = cluster.AgglomerativeClustering(**opts).fit(x)
    ours = rust.AgglomerativeClustering(**opts)
    labels = ours.fit_predict(x)
    assert clone(ours).get_params() == ours.get_params()
    assert ours.n_connected_components_ == ref.n_connected_components_
    assert ours.n_leaves_ == ref.n_leaves_
    assert ours.n_clusters_ == ref.n_clusters_
    assert_array_equal(ours.children_, ref.children_)
    assert_allclose(ours.distances_, ref.distances_, atol=1e-12)
    assert_array_equal(labels, ref.labels_)
    for k in [1, 2, 7, len(x)]:
        ref.set_params(n_clusters=k).fit(x)
        assert_array_equal(ours.cut(k), ref.labels_)
    t = float(.5 * (ref.distances_[47] + ref.distances_[48]))
    ref.set_params(n_clusters=None, distance_threshold=t).fit(x)
    assert_array_equal(ours.cut(distance_threshold=t), ref.labels_)
    ours.set_params(n_clusters=None, distance_threshold=t, compute_distances=False).fit(x)
    assert_array_equal(ours.labels_, ref.labels_)
    assert_allclose(ours.distances_, ref.distances_, atol=1e-12)


@pytest.mark.parametrize("linkage", ["ward", "single", "complete", "average"])
def test_feature_agglomeration_pooling_and_inverse(linkage):
    x = np.random.default_rng(98).normal(size=(65, 23))
    x[abs(x) < .5] = 0.
    ref = cluster.FeatureAgglomeration(7, linkage=linkage).fit(x[:48])
    ours = rust.FeatureAgglomeration(7, linkage=linkage)
    assert_allclose(ours.fit_transform(sparse.csr_matrix(x[:48])), ref.transform(x[:48]))
    assert_array_equal(ours.labels_, ref.labels_)
    assert_array_equal(ours.get_feature_names_out(), ref.get_feature_names_out())
    held = ours.transform(sparse.csr_matrix(x[48:]))
    assert_allclose(held, ref.transform(x[48:]))
    for z in (held, held[0]):
        assert_allclose(ours.inverse_transform(z), ref.inverse_transform(z))


def test_invalid_tree_settings_and_unfitted_access():
    x = np.arange(10).reshape(5, 2)
    for settings in [dict(n_clusters=6), dict(distance_threshold=1.), dict(n_clusters=None),
                     dict(metric="cosine"), dict(linkage="bad")]:
        with pytest.raises(ValueError):
            rust.AgglomerativeClustering(**settings).fit(x)
    with pytest.raises(ValueError):
        rust.Birch().partial_fit()
    with pytest.raises(ValueError):
        rust.FeatureAgglomeration().transform(x)


def align_leaves(ours, ref):
    # The farthest pair can appear in either orientation in the reference
    # distance matrix, depending on BLAS rounding. Match complete leaf
    # vectors, then require a bijection between their global labels.
    def order(centers):
        return np.lexsort(centers.T[::-1])

    i, j = order(ours.subcluster_centers_), order(ref.subcluster_centers_)
    assert_allclose(ours.subcluster_centers_[i], ref.subcluster_centers_[j], atol=1e-13)
    left, right = ours.subcluster_labels_[i], ref.subcluster_labels_[j]
    assert_array_equal(left[:, None] == left, right[:, None] == right)
    mapping = np.empty(left.max() + 1, dtype=np.intp)
    mapping[left] = right
    return mapping, i, j


def test_reconfigure_birch_existing_nodes_keep_their_split_rules():
    settings = dict(threshold=.1, branching_factor=2, n_clusters=None)
    ours, ref = rust.Birch(**settings), cluster.Birch(**settings)
    # The old leaf must split on 3. Its replacements can absorb 4 under
    # the new threshold. Further splits inherit their parent's settings.
    for values, changes in [
        ([0., 10.], {}),
        ([3., 4.], dict(threshold=1., branching_factor=3)),
        ([12.5, 19., 24., 25., 2., 7., 8.], dict(threshold=.05, branching_factor=5)),
        ([3.1, 24.4, 10.5, 12., 36., 50.], {}),
    ]:
        batch = np.asarray(values)[:, None]
        for est in (ref, ours):
            est.set_params(**changes).partial_fit(batch)
        mapping, _, _ = align_leaves(ours, ref)
        assert_array_equal(mapping[ours.labels_], ref.labels_)
    with pytest.raises(ValueError):
        ours.set_params(threshold=-1.).partial_fit(batch)
    align_leaves(ours, ref)


@pytest.mark.parametrize("branching_factor", [2, 5, 50])
@pytest.mark.parametrize("groups", [None, 6])
def test_birch_stream_preserves_leaf_centers_and_predicts_by_subcluster(branching_factor, groups):
    rng = np.random.default_rng(900)
    x = rng.normal(size=(276, 3))
    x[::7, 0] = 0.
    settings = dict(threshold=.61, branching_factor=branching_factor, n_clusters=groups)
    ours, ref = rust.Birch(**settings), cluster.Birch(**settings)
    count = 0
    for i, rows in enumerate(np.array_split(x[:244], [63, 97, 131, 180])):
        batch = sparse.csr_matrix(rows) if i % 2 else rows
        count += len(rows)
        ours.partial_fit(batch)
        ref.partial_fit(batch)
        assert ours.subcluster_sizes_.sum() == count == ours.n_samples_seen_
        assert np.all(ours.subcluster_radii_ <= .61)
        mapping, _, _ = align_leaves(ours, ref)
        assert_array_equal(mapping[ours.labels_], ref.labels_)
    for model in (ours, ref):
        model.set_params(n_clusters=4).partial_fit()
    mapping, i, j = align_leaves(ours, ref)
    assert_array_equal(mapping[ours.predict(x[244:])], ref.predict(x[244:]))
    assert_allclose(ours.transform(sparse.csr_matrix(x[244:]))[:, i], ref.transform(x[244:])[:, j], atol=1e-12)
    assert_array_equal(ours.get_feature_names_out(), ref.get_feature_names_out())
    with pytest.raises(ValueError):
        ours.partial_fit(x[:, :2])
    assert ours.n_samples_seen_ == 244
    assert_array_equal(mapping[ours.predict(x)], ref.predict(x))
