"""Both compiled configurations must expose the native neural estimators."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import neural_network as ref
from sklearn.exceptions import NotFittedError

import sklearn_rust as rust


def compare_mlp(a, b, q):
    assert type(a._model).__name__ == "Mlp"
    for key in ("n_layers_", "n_outputs_", "out_activation_", "n_iter_", "t_"):
        assert getattr(a, key) == getattr(b, key), key
    for name in ("loss_curve_", "best_loss_", "loss_", "validation_scores_", "best_validation_score_"):
        if getattr(b, name) is None:
            assert getattr(a, name) is None
        else:
            assert_allclose(getattr(a, name), getattr(b, name), rtol=0, atol=1e-10, err_msg=name)
    for wa, wb in zip(a.coefs_ + a.intercepts_, b.coefs_ + b.intercepts_, strict=True):
        assert_allclose(wa, wb, atol=1e-10, rtol=0)
    if hasattr(b, "classes_"):
        assert_array_equal(a.classes_, b.classes_)
        assert_array_equal(a.predict(q), b.predict(q))
        assert_allclose(a.predict_proba(q), b.predict_proba(q), atol=1e-10, rtol=0)
        assert_allclose(a.predict_log_proba(q), b.predict_log_proba(q), atol=1e-10, rtol=0)
    else:
        assert_allclose(a.predict(q), b.predict(q), atol=1e-10, rtol=0)


@pytest.mark.parametrize("storage", [np.asarray, sparse.csr_array])
@pytest.mark.parametrize("out", ["binary", "multiclass", "regression"])
@pytest.mark.parametrize("settings", [
    dict(),
    dict(solver="adam", beta_1=.7, beta_2=.93, epsilon=1e-5, early_stopping=True),
    dict(solver="sgd", learning_rate="invscaling", power_t=.3, momentum=.7, shuffle=False),
    dict(solver="sgd", learning_rate="adaptive", nesterovs_momentum=False, tol=1e3),
])
def test_mlp_weighted_minibatches_and_validation(out, storage, settings):
    rng = np.random.default_rng(158)
    x = rng.normal(size=(269, 17))
    x[rng.random(x.shape) < .72] = 0
    q = storage(rng.normal(size=(89, x.shape[1])))
    y = x[:, 1] - .3 * x[:, 5] + rng.normal(size=len(x))
    name = "MLPRegressor" if out == "regression" else "MLPClassifier"
    if out == "binary":
        y = np.where(y > .2, "wet", "dry")
    if out == "multiclass":
        y = np.where(y < -.4, 9, np.where(y < .2, -1, 42))
    weights = rng.uniform(.25, 2., len(x))
    x = storage(x)
    kw = dict(hidden_layer_sizes=(9, 4), activation="tanh", max_iter=9,
              n_iter_no_change=2, batch_size=31, random_state=41, **settings)
    a, b = (getattr(lib, name)(**kw).fit(x, y, sample_weight=weights) for lib in (rust, ref))
    compare_mlp(a, b, q)


@pytest.mark.parametrize("solver", ["sgd", "adam"])
@pytest.mark.parametrize("name", ["MLPRegressor", "MLPClassifier"])
@pytest.mark.parametrize("warm", [True, False])
def test_mlp_continuation_restores_optimizer_only_for_partial_fit(solver, name, warm):
    rng = np.random.default_rng(501)
    x = rng.normal(size=(117, 6))
    q = rng.normal(size=(51, 6))
    kw = dict(hidden_layer_sizes=8, solver=solver, batch_size=11, warm_start=warm,
              max_iter=3, random_state=8, learning_rate_init=.008)
    a, b = (getattr(lib, name)(**kw) for lib in (rust, ref))
    y = x[:, 0] + x[:, 1]
    classifier = name == "MLPClassifier"
    if classifier:
        y = np.where(y > .3, 9, np.where(y < -.3, 7, 2))
        if not warm:
            y[:29] = 7
    with pytest.raises(NotFittedError):
        a.predict(q)
    for i, j in [(0, 29), (29, 69), (69, 117)]:
        for model in (a, b):
            if warm:
                model.fit(x[i:j], y[i:j])
            else:
                extra = dict(classes=[9, 2, 7]) if classifier and i == 0 else {}
                model.partial_fit(sparse.csr_matrix(x[i:j]), y[i:j], **extra)
        compare_mlp(a, b, q)
        before = a.predict(q)
        with pytest.raises(ValueError):
            a.partial_fit(x[i:j], y[i:j], sample_weight=np.zeros(j - i))
        assert_array_equal(before, a.predict(q))


def test_mlp_plateau_first_loss_and_rejected_class():
    x = np.zeros((4, 2))
    y = np.array([1., 3., 1., 3.])
    kw = dict(hidden_layer_sizes=(), solver="sgd", momentum=0., learning_rate_init=1.,
              max_iter=12, alpha=0., shuffle=False, random_state=7, tol=.1, n_iter_no_change=2)
    a = rust.MLPRegressor(**kw).fit(x, y)
    assert a.n_iter_ == 5
    compare_mlp(a, ref.MLPRegressor(**kw).fit(x, y), x)
    c = rust.MLPClassifier(**kw)
    with pytest.raises(ValueError, match="classes"):
        c.partial_fit(x, y)
    c.partial_fit(x, y, classes=[3, 1])
    with pytest.raises(ValueError):
        c.partial_fit(x, [1, 1, 3, 2])
    with pytest.raises(ValueError):
        c.set_params(early_stopping=True).partial_fit(x, y)
    assert c.t_ == 4


@pytest.mark.parametrize("storage", [np.asarray, sparse.csr_matrix, sparse.csc_array])
@pytest.mark.parametrize("initial", ["fit", "partial_fit"])
def test_rbm_keeps_chain_and_has_independent_scores(initial, storage):
    rng = np.random.default_rng(158)
    x = storage((rng.random((129, 35)) < 0.18).astype(float))
    q = storage((rng.random((37, 35)) < 0.14).astype(float))
    kw = dict(n_components=9, n_iter=3, batch_size=16, random_state=14)
    a, b = rust.BernoulliRBM(**kw), ref.BernoulliRBM(**kw)
    assert not hasattr(a, "components_")
    with pytest.raises(NotFittedError):
        a.gibbs(x)
    for model in (a, b):
        assert getattr(model, initial)(x) is model
    assert type(a._model).__name__ == "Rbm"
    for batch in [None, x[:19], x[19:]]:
        if batch is not None:
            for model in (a, b):
                model.set_params(batch_size=7, learning_rate=0.035).partial_fit(batch)
        for name in ("components_", "intercept_hidden_", "intercept_visible_", "h_samples_"):
            assert_allclose(getattr(a, name), getattr(b, name), atol=1e-12, rtol=0)
        assert_array_equal(a.get_feature_names_out(), b.get_feature_names_out())
        assert_allclose(a.transform(q), b.transform(q), atol=1e-12, rtol=0)
        scores = a.score_samples(q)
        assert_allclose(scores, b.score_samples(q), atol=1e-11, rtol=0)
        assert_array_equal(scores, a.score_samples(q))
        with pytest.raises(ValueError):
            a.partial_fit(np.ones((2, 34)))
        draw = a.gibbs(q)
        assert draw.dtype == np.bool_
        assert_array_equal(draw, b.gibbs(q))


def test_rbm_zero_epochs_initializes_even_single_bit_inputs():
    x = np.array([[0.], [1.], [0.]])
    kw = dict(n_components=3, n_iter=0, random_state=39)
    a = rust.BernoulliRBM(**kw).fit(x)
    b = ref.BernoulliRBM(**kw).fit(x)
    assert_allclose(a.components_, b.components_, atol=1e-15)
    assert_allclose(a.score_samples(x), b.score_samples(x), atol=1e-14)
    with pytest.raises(ValueError):
        a.set_params(learning_rate=-1.).partial_fit(x)
    assert_array_equal(a.gibbs(x), b.gibbs(x))
