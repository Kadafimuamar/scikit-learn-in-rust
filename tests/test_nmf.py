"""Compare factor trajectories, held-out codes and discounted updates with sklearn."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import sparse
from sklearn import decomposition as ref
from sklearn.base import clone

import sklearn_rust as rust


def counts(n=47, p=19, positive=False):
    rng = np.random.default_rng(751)
    values = rng.gamma(1.6, 1., size=(n, p))
    if not positive:
        values[rng.random(size=values.shape) < .6] = 0.
    return values[:, ::-1]


def compare(model, expected, train, query, **kwargs):
    model = clone(model)
    w = model.fit_transform(train, **kwargs)
    target = expected.fit_transform(train, **{k: v.copy() for k, v in kwargs.items()})
    assert model.n_components_ == expected.n_components_
    assert model.n_features_in_ == expected.n_features_in_
    assert model.n_iter_ == expected.n_iter_
    if hasattr(expected, "n_steps_"):
        assert model.n_steps_ == expected.n_steps_
    assert_allclose(model.reconstruction_err_, expected.reconstruction_err_, atol=1e-8)
    assert_allclose(model.components_, expected.components_, atol=1e-8)
    assert_allclose(w, target, atol=1e-8)
    z = model.transform(query)
    z_ref = expected.transform(query)
    assert_allclose(z, z_ref, atol=1e-8)
    assert_allclose(model.inverse_transform(z), expected.inverse_transform(z_ref), atol=1e-8)
    assert list(model.get_feature_names_out()) == list(expected.get_feature_names_out())


@pytest.mark.parametrize("init", [None, "random", "nndsvd", "nndsvda", "nndsvdar"])
@pytest.mark.parametrize("shape", [(61, 7), (89, 32), (27, 67)])
@pytest.mark.parametrize("shuffle", [False, True])
def test_coordinate_initializations_and_projected_gradient(init, shape, shuffle):
    x = counts(*shape)
    cfg = dict(n_components=3, init=init, max_iter=75, tol=1e-3, random_state=87,
               shuffle=shuffle, alpha_W=.015, alpha_H=.025, l1_ratio=.23)
    train = sparse.csr_matrix(x[:-4]) if shuffle else x[:-4]
    compare(rust.NMF(**cfg), ref.NMF(**cfg), train, sparse.csc_array(x[-4:]))


@pytest.mark.parametrize("beta", [0., .5, "kullback-leibler", 1.5, "frobenius", 3.])
@pytest.mark.parametrize("compressed", [False, True])
def test_multiplicative_custom_factors_and_transform(beta, compressed):
    x = counts(57, 23, beta == 0.)
    if compressed:
        x = sparse.csr_array(x)
    # Fixed-H KL with a nonzero L1 term has a separate analytical check below.
    cfg = dict(init="custom", solver="mu", beta_loss=beta, max_iter=40, tol=1e-4,
               alpha_W=.012, alpha_H="same", l1_ratio=0. if beta == "kullback-leibler" else .65)
    rng = np.random.default_rng(37)
    w, h = rng.random((49, 3)), rng.random((3, 23))
    copies = w.copy(), h.copy()
    compare(rust.NMF(**cfg), ref.NMF(**cfg), x[:49], x[49:], W=w, H=h)
    assert_allclose(w, copies[0])
    assert_allclose(h, copies[1])


@pytest.mark.parametrize("iterations", [1, 7, 40])
def test_kl_transform_charges_l1_once_per_weight(iterations):
    # For one component the stationarity equation has an exact solution.
    # sklearn 1.10 modifies its cached sum(H) in place, adding L1 each step.
    x = counts(38, 9, positive=True)
    cfg = dict(n_components=1, solver="mu", beta_loss="kullback-leibler", init="random",
               alpha_W=.05, alpha_H=0., l1_ratio=1., tol=0., max_iter=iterations, random_state=18)
    model = rust.NMF(**cfg).fit(x[:34])
    expected = ref.NMF(**cfg).fit(x[:34])
    assert_allclose(model.components_, expected.components_, atol=1e-12)
    weight = x[34:].sum(axis=1) / (expected.components_.sum() + .05*x.shape[1])
    for query in [x[34:], sparse.csr_array(x[34:])]:
        assert_allclose(model.transform(query)[:, 0], weight, atol=1e-12)


@pytest.mark.parametrize("beta", ["itakura-saito", "kullback-leibler", 1.45, 2., 2.5])
@pytest.mark.parametrize("restart", [True, False])
def test_minibatch_stopping_and_partial_last_batch(beta, restart):
    x = counts(64, 18, beta == "itakura-saito")
    cfg = dict(n_components=3, init="random", beta_loss=beta, max_iter=12, tol=1e-3,
               batch_size=12, random_state=48, max_no_improvement=6, fresh_restarts=restart,
               fresh_restarts_max_iter=7, transform_max_iter=21, forget_factor=.52,
               alpha_W=.003, alpha_H=.001, l1_ratio=.25)
    train = sparse.csr_array(x[:53]) if restart else x[:53]
    compare(rust.MiniBatchNMF(**cfg), ref.MiniBatchNMF(**cfg), train, x[53:])


@pytest.mark.parametrize("beta", [0., 1., 2., 2.8])
@pytest.mark.parametrize("forget", [0., .43, 1.])
def test_streaming_trajectory_with_different_batch_lengths(beta, forget):
    x = counts(69, 13, True)
    args = dict(n_components=2, batch_size=8, beta_loss=beta, random_state=5,
                forget_factor=forget, fresh_restarts_max_iter=9, transform_max_iter=10)
    model, expected = rust.MiniBatchNMF(**args), ref.MiniBatchNMF(**args)
    for batch in np.split(x, [25, 26, 47, 53]):
        assert model.partial_fit(sparse.csr_array(batch)) is model
        expected.partial_fit(batch)
        assert model.n_steps_ == expected.n_steps_
        assert_allclose(model.components_, expected.components_, atol=1e-8)
        assert_allclose(model.transform(x[-5:]), expected.transform(x[-5:]), atol=1e-8)


def test_reconfigure_online_nmf_keeps_initial_discount_and_updates_penalties():
    x = counts(109, 19, True)
    params = dict(n_components=3, random_state=5, init="random", batch_size=9,
                  forget_factor=.37, max_iter=11, fresh_restarts_max_iter=6)
    model, expected = rust.MiniBatchNMF(**params), ref.MiniBatchNMF(**params)
    for a, b, changes in [
        (0, 32, {}),
        (32, 62, dict(random_state=33, max_iter=4, batch_size=2, forget_factor=.9,
                      beta_loss=1., transform_max_iter=3)),
        (62, 86, dict(alpha_W=.04, alpha_H=.012, l1_ratio=.6, tol=.12,
                      fresh_restarts_max_iter=3)),
    ]:
        for est in (expected, model):
            est.set_params(**changes).partial_fit(sparse.csr_array(x[a:b]))
        assert model.n_steps_ == expected.n_steps_
        assert_allclose(model.components_, expected.components_, atol=1e-8)
        assert_allclose(model.transform(x[86:]), expected.transform(x[86:]), atol=1e-8)
    with pytest.raises(ValueError):
        model.set_params(alpha_W=.97).partial_fit(-x)
    assert model.n_steps_ == 3
    assert_allclose(model.transform(x[86:]), expected.transform(x[86:]), atol=1e-8)


def test_negative_data_invalid_factors_and_failed_update():
    x = counts(21, 5)
    model = rust.MiniBatchNMF(2, random_state=4).fit(x)
    before = model.transform(x)
    for invalid in [x[:, :4], -x, np.full_like(x, np.inf)]:
        with pytest.raises(ValueError):
            model.partial_fit(sparse.csr_array(invalid))
        assert_allclose(model.transform(x), before)
    for args in [dict(init="custom"), dict(solver="mu", beta_loss=0),
                 dict(beta_loss=1.), dict(solver="bad"), dict(l1_ratio=2.)]:
        with pytest.raises(ValueError):
            rust.NMF(2, **args).fit(x)
