"""Seeded variational Bayes reference and held-out corpus checks."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import sparse
from sklearn.base import clone
from sklearn.decomposition import LatentDirichletAllocation as Reference

from sklearn_rust import CountVectorizer, LatentDirichletAllocation as Topics


def corpus():
    rng = np.random.default_rng(178)
    x = rng.poisson(.08, size=(333, 27)).astype(float)
    for i, row in enumerate(x):
        row[i % 3::3] += rng.poisson(1.8, 9)
    x[::29] = 0.
    return x[:, ::-1]


def check(model, expected, query):
    assert model.n_iter_ == expected.n_iter_
    assert model.n_batch_iter_ == expected.n_batch_iter_
    assert model.doc_topic_prior_ == expected.doc_topic_prior_
    assert model.topic_word_prior_ == expected.topic_word_prior_
    assert_allclose(model.components_, expected.components_, atol=1e-8, rtol=2e-8)
    assert_allclose(model.exp_dirichlet_component_, expected.exp_dirichlet_component_, atol=1e-9)
    assert_allclose(model.transform(query), expected.transform(query), atol=1e-9)
    assert_allclose(model.transform(query, normalize=False),
                    expected.transform(query, normalize=False), atol=1e-8)
    assert_allclose(model.score(query), expected.score(query), rtol=1e-9)
    for scale in (False, True):
        assert_allclose(model.perplexity(query, sub_sampling=scale),
                        expected.perplexity(query, sub_sampling=scale), rtol=1e-9)


@pytest.mark.parametrize("method", ["batch", "online"])
@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("epochs,interval", [(0, -1), (4, -1), (9, 2)])
def test_seeded_counts_and_subsampled_evidence(method, compressed, epochs, interval):
    x = corpus()
    train = sparse.csc_matrix(x[:291]) if compressed else x[:291]
    cfg = dict(n_components=3, learning_method=method, max_iter=epochs, batch_size=54,
               random_state=32, learning_offset=11., learning_decay=.61, evaluate_every=interval,
               perp_tol=100., mean_change_tol=1e-5, max_doc_update_iter=24, total_samples=1730.)
    model, expected = clone(Topics(**cfg)), Reference(**cfg)
    raw = model.fit_transform(train, normalize=False)
    target = expected.fit_transform(train, normalize=False)
    assert_allclose(raw, target, atol=1e-7)
    assert_allclose(model.bound_, expected.bound_, rtol=1e-9)
    assert list(model.get_feature_names_out()) == list(expected.get_feature_names_out())
    check(model, expected, sparse.csr_array(x[291:]))


@pytest.mark.parametrize("decay", [0., .7, 1.])
def test_multiple_updates_per_call_and_rejected_batch(decay):
    x = corpus()
    cfg = dict(n_components=4, batch_size=13, random_state=754, total_samples=509.,
               doc_topic_prior=.29, topic_word_prior=.51, learning_decay=decay)
    model, expected = Topics(**cfg), Reference(**cfg)
    for batch in np.split(x[:133], [17, 31, 48, 95]):
        assert model.partial_fit(sparse.csr_array(batch)) is model
        expected.partial_fit(batch)
        check(model, expected, x[133:150])
        for bad in [-x[1:3], x[:2, :-1]]:
            with pytest.raises(ValueError):
                model.partial_fit(bad)


def test_reconfigure_topics_keeps_initial_priors_and_random_stream():
    x = corpus()
    params = dict(n_components=4, random_state=33, batch_size=9, total_samples=700.)
    model, expected = Topics(**params), Reference(**params)
    for a, b, changes in [
        (0, 27, {}),
        (27, 54, dict(max_iter=1, doc_topic_prior=.5, topic_word_prior=.6, random_state=37)),
        (54, 97, dict(batch_size=7, total_samples=413., learning_decay=.4,
                      learning_offset=21., max_doc_update_iter=4, mean_change_tol=.09)),
    ]:
        for est in (expected, model):
            est.set_params(**changes).partial_fit(sparse.csr_array(x[a:b]))
        check(model, expected, x[97:133])
    with pytest.raises(ValueError):
        model.set_params(total_samples=0.).partial_fit(x[:19])
    check(model, expected, x[97:133])


def test_fixed_vocabulary_empty_document_and_held_out_mixture():
    docs = ["guitar bass drums", "moon orbit stars", "stars moon moon",
            "bass guitar drums", "guitar guitar bass", "moon orbit moon"]
    words = CountVectorizer(sparse_output=True)
    train = words.fit_transform(docs)
    query = words.transform(["moon stars orbit", "bass drums", "unknown", "moon guitar"])
    model = Topics(2, random_state=3).fit(train)
    expected = Reference(2, random_state=3).fit(train)
    check(model, expected, query)
    probs = model.transform(query)
    assert_allclose(probs.sum(axis=1), 1.)
    assert_allclose(probs[2], [.5, .5])
    for params in [dict(batch_size=0), dict(doc_topic_prior=0.), dict(learning_offset=.3),
                   dict(n_components=0), dict(total_samples=0.), dict(learning_method="bad")]:
        with pytest.raises(ValueError):
            Topics(**params).fit(train)
