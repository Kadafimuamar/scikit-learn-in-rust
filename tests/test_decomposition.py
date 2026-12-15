"""Check spectra, projectors and held-out reconstructions against scikit-learn."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import decomposition
from sklearn.base import clone
from sklearn.datasets import load_digits

import sklearn_rust as rust


@pytest.mark.parametrize("kernel", ["linear", "rbf", "poly", "cosine", "precomputed"])
def test_kernel_pca_centering_and_reconstruction(kernel):
    from sklearn.metrics.pairwise import rbf_kernel
    rng = np.random.default_rng(729)
    train = rng.normal(size=(68, 8)) + np.arange(8)/4
    query = rng.normal(size=(347, 8))
    inverse = kernel != "precomputed"
    if not inverse:
        query, train = rbf_kernel(query, train), rbf_kernel(train)
    opts = dict(kernel=kernel, n_components=5, fit_inverse_transform=inverse, alpha=.4)
    ref = decomposition.KernelPCA(**opts)
    model = rust.KernelPCA(**opts)
    z = model.fit_transform(train)
    assert_allclose(z, ref.fit_transform(train), atol=1e-9)
    assert_allclose(model.eigenvalues_, ref.eigenvalues_, atol=1e-10)
    assert_allclose(model.eigenvectors_, ref.eigenvectors_, atol=1e-10)
    assert_allclose(model.transform(train), z, atol=1e-9)
    expected = ref.transform(query)
    assert_allclose(model.transform(sparse.csr_array(query)), expected, atol=1e-9)
    if inverse:
        assert_allclose(model.dual_coef_, ref.dual_coef_, atol=1e-8)
        assert_allclose(model.inverse_transform(expected), ref.inverse_transform(expected), atol=1e-8)
    model.set_params(fit_inverse_transform=False).fit(sparse.csr_matrix(train))
    assert_allclose(model.transform(query), expected, atol=1e-9)
    assert not hasattr(model, "dual_coef_")
    with pytest.raises(ValueError):
        model.inverse_transform(z)


def test_kernel_pca_null_directions_and_non_psd_input():
    x = np.arange(10).reshape(-1, 1)
    assert rust.KernelPCA().fit_transform(x).shape == (10, 1)
    fit = rust.KernelPCA(4).fit(x)
    assert_allclose(fit.transform(x)[:, 1:], 0.)
    assert rust.KernelPCA(4, remove_zero_eig=True).fit_transform(x).shape == (10, 1)
    with pytest.raises(ValueError):
        rust.KernelPCA(kernel="precomputed").fit(-np.eye(4))
    with pytest.raises(ValueError):
        rust.KernelPCA(kernel="precomputed", fit_inverse_transform=True).fit(np.eye(4))


@pytest.mark.parametrize("k,whiten", [(5, False), (8, True), (0.91, False)])
def test_pca_held_out_digits(k, whiten):
    x = load_digits().data[:, ::-1]
    train, test = x[:1400], x[1400:]
    pca = rust.PCA(k, whiten=whiten).fit(train)
    ref = decomposition.PCA(k, whiten=whiten, svd_solver="full").fit(train)
    assert clone(pca).get_params() == pca.get_params()
    assert pca.n_components_ == ref.n_components_
    for attr in ["mean_", "components_", "explained_variance_", "explained_variance_ratio_",
                 "noise_variance_", "singular_values_"]:
        assert_allclose(getattr(pca, attr), getattr(ref, attr), atol=1e-9)
    z = pca.transform(test)
    assert_allclose(z, ref.transform(test), atol=1e-8)
    assert_allclose(pca.transform(sparse.csr_array(test)), z, atol=1e-10)
    assert_allclose(pca.inverse_transform(z), ref.inverse_transform(z), atol=1e-9)
    if whiten:
        assert_allclose(np.cov(pca.transform(train).T), np.eye(k), atol=1e-10)


def test_pca_wide_low_rank_matrix_and_invalid_fit():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(10, 4)) @ rng.normal(size=(4, 51))
    model = rust.PCA().fit(x)
    assert model.n_components_ == 10
    assert_allclose(model.inverse_transform(model.transform(x)), x, atol=1e-11)
    for k in [0, 11, True, 1.5, -1]:
        with pytest.raises(ValueError):
            rust.PCA(k).fit(x)
    with pytest.raises(ValueError):
        model.fit(x[:1])
    with pytest.raises(ValueError):
        model.transform(x[:, :-1])
    assert model.n_samples_ == len(x)


@pytest.mark.parametrize("shape,k,whiten", [
    ((40, 6), None, False), ((289, 67), 5, True), ((97, 215), 4, False),
])
def test_sparse_pca_centered_axes_and_new_rows(shape, k, whiten):
    rng = np.random.default_rng(183)
    n, p = shape
    x = rng.normal(size=(n + 37, p))
    x[np.abs(x) < 1.4] = 0.
    x[:, :5] *= [8, 6, 5, 4, 3]
    x[:, -1] += 16.
    train = sparse.csc_array(x[:n])
    query = sparse.csr_matrix(x[n:])
    opts = dict(n_components=k, whiten=whiten, random_state=17)
    expected = decomposition.PCA(**opts).fit(train)
    ours = rust.PCA(**opts).fit(train)
    assert ours.n_samples_ == n and ours.n_features_in_ == p
    assert ours.n_components_ == expected.n_components_
    assert clone(ours).get_params() == ours.get_params()
    for attr in ("mean_", "singular_values_", "explained_variance_", "explained_variance_ratio_",
                 "noise_variance_", "components_"):
        assert_allclose(getattr(ours, attr), getattr(expected, attr), atol=1e-9, rtol=1e-9)
    scores = ours.transform(query)
    assert_allclose(scores, expected.transform(query), atol=1e-8)
    assert_allclose(scores, ours.transform(x[n:]), atol=1e-10)
    assert_allclose(ours.inverse_transform(scores), expected.inverse_transform(scores), atol=1e-8)
    if whiten:
        assert_allclose(np.cov(ours.transform(train).T), np.eye(k), atol=1e-10)


@pytest.mark.parametrize("shape", [(40, 6), (6, 40)])
def test_sparse_pca_component_boundary(shape):
    x = sparse.csr_array(np.random.default_rng(16).normal(size=shape))
    limit = min(shape)
    assert rust.PCA().fit(x).n_components_ == limit - 1
    assert rust.PCA(limit - 1).fit(x).n_components_ == limit - 1
    for k in [0, limit, limit + 1, .9]:
        for cls in [rust.PCA, decomposition.PCA]:
            with pytest.raises(ValueError):
                cls(k).fit(x)


def test_sparse_pca_requires_truncation_and_keeps_previous_fit_on_failure():
    x = sparse.csr_matrix([[1., 0., 5.], [1., 1., 0.], [1., 2., 3.], [1., 4., 0.]])
    model = rust.PCA(1).fit(x)
    before = model.transform(x)
    for k in (0, .8, 3, 4):
        for estimator in (model, decomposition.PCA()):
            with pytest.raises(ValueError):
                estimator.set_params(n_components=k).fit(x)
        assert_array_equal(model.transform(x), before)


@pytest.mark.parametrize("compressed", [False, True])
def test_project_sparse_queries_with_large_shared_means(compressed):
    # Fit the reference in ordinary coordinates to isolate cancellation.
    x = np.array([[1., 4., 0.], [2., -1., 0.], [-1., -1., 2.], [-2., -2., -2.]])
    shift = np.array([1e12, 0., 0.])
    test = np.array([[3., 0., 5.], [0., -1., 0.], [-2., 1., 1.]])
    expected = decomposition.PCA(2, whiten=True).fit(x).transform(test)
    train = sparse.csr_matrix(x + shift) if compressed else x + shift
    fit = rust.PCA(2, whiten=True).fit(train)
    assert_allclose(fit.transform(sparse.csr_matrix(test + shift)), expected, atol=1e-10, rtol=0)


@pytest.mark.parametrize("name", ["PCA", "IncrementalPCA", "TruncatedSVD", "KernelPCA"])
def test_projection_output_names_use_the_fitted_count(name):
    x = np.random.default_rng(167).normal(size=(40, 7))
    model = getattr(rust, name)(2)
    with pytest.raises(ValueError):
        model.get_feature_names_out()
    expected = getattr(decomposition, name)(2).fit(x)
    model.fit(x)
    assert_array_equal(model.get_feature_names_out(), expected.get_feature_names_out())
    with pytest.raises(ValueError):
        model.get_feature_names_out(["wrong", "width"])


@pytest.mark.parametrize("compressed", [False, True])
def test_uncentered_svd_rotated_signal_and_offset(compressed):
    rng = np.random.default_rng(9)
    x = rng.normal(size=(400, 37))
    x[x < 1.2] = 0
    x[:, :4] *= [30, 20, 15, 12]
    x[:, -1] += 5.0
    train, query = x[:300], x[300:]
    fit_x = sparse.csr_matrix(train) if compressed else train
    model = rust.TruncatedSVD(5, random_state=17).fit(fit_x)
    ref = decomposition.TruncatedSVD(5, algorithm="arpack", random_state=17).fit(fit_x)
    a, b = model.components_, ref.components_
    assert_allclose(a.T @ a, b.T @ b, atol=1e-7)
    for attr in ["singular_values_", "explained_variance_", "explained_variance_ratio_"]:
        assert_allclose(getattr(model, attr), getattr(ref, attr), atol=1e-7)
    z = model.transform(sparse.csr_array(query))
    assert_allclose(z, ref.transform(query), atol=1e-6)
    assert_allclose(model.inverse_transform(z), ref.inverse_transform(z), atol=1e-6)


def test_sparse_svd_uses_a_reproducible_range_for_text():
    rng = np.random.default_rng(97)
    train = sparse.random(125, 310, density=0.035, random_state=rng, format="csr")
    model = rust.TruncatedSVD(5, n_iter=3, random_state=5)
    a = model.fit_transform(train)
    b = clone(model).fit_transform(train)
    assert_allclose(a, b)
    assert_allclose(model.components_ @ model.components_.T, np.eye(5), atol=1e-10)
    optimum = np.linalg.svd(train.toarray(), compute_uv=False)[:5]
    assert np.sum(a ** 2) > 0.95 * np.sum(optimum ** 2)


@pytest.mark.parametrize("whiten", [False, True])
def test_incremental_pca_shifted_batches_and_tiny_tail(whiten):
    rng = np.random.default_rng(93)
    x = rng.normal(size=(303, 15))
    x[100:250] += np.linspace(-7., 8., 15)
    query = rng.normal(size=(21, 15))
    params = dict(n_components=7, batch_size=50, whiten=whiten)
    model = rust.IncrementalPCA(**params).fit(x)
    ref = decomposition.IncrementalPCA(**params).fit(x)
    assert model.n_samples_seen_ == len(x)
    sparse_fit = rust.IncrementalPCA(**params).fit(sparse.csc_matrix(x))
    assert_allclose(sparse_fit.transform(query), ref.transform(query), atol=1e-9)
    for attr in ["var_", "mean_", "components_", "explained_variance_ratio_", "singular_values_", "noise_variance_"]:
        assert_allclose(getattr(model, attr), getattr(ref, attr), atol=1e-9)
    assert_allclose(model.transform(query), ref.transform(query), atol=1e-9)
    before = model.transform(query)
    with pytest.raises(ValueError):
        model.partial_fit(np.ones((4, 16)))
    assert_allclose(model.transform(query), before)
    for fit in [ref, model]:
        fit.partial_fit(x[-1:])
    assert_allclose(model.transform(query), ref.transform(query), atol=1e-9)


def test_reconfigure_whitening_changes_readout_not_incremental_basis():
    x = np.random.default_rng(174).normal(size=(267, 11)) * np.arange(1, 12)
    model, ref = rust.IncrementalPCA(5), decomposition.IncrementalPCA(5)
    for est in (ref, model):
        est.partial_fit(x[:69])
    for whiten, batch in [(True, x[69:149]), (False, x[149:237])]:
        for est in (ref, model):
            est.set_params(whiten=whiten)
        assert_allclose(model.transform(x[237:]), ref.transform(x[237:]), atol=1e-9)
        for est in (ref, model):
            est.partial_fit(batch)
        assert_allclose(model.components_, ref.components_, atol=1e-9)
        codes = ref.transform(x[237:])
        assert_allclose(model.transform(x[237:]), codes, atol=1e-9)
        assert_allclose(model.inverse_transform(codes), ref.inverse_transform(codes), atol=1e-9)
    with pytest.raises(ValueError):
        model.set_params(n_components=4).partial_fit(x[237:])
    assert model.n_samples_seen_ == 237


def test_truncated_svd_accepts_none_random_state():
    x = np.arange(20., dtype=float).reshape(5, 4)
    z = rust.TruncatedSVD(n_components=2, random_state=None).fit_transform(x)
    assert z.shape == (5, 2)
    with pytest.raises(ValueError):
        rust.TruncatedSVD(n_components=2, random_state=-1).fit(x)
