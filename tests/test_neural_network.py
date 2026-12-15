"""Both compiled configurations must expose the native neural estimators."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import neural_network as ref
from sklearn.exceptions import NotFittedError

import sklearn_rust as rust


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
