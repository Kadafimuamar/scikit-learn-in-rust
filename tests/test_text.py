"""Independent reference cases for text features and sparse matrices."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import naive_bayes
from sklearn.base import clone
from sklearn.datasets import load_digits
from sklearn.feature_extraction import DictVectorizer, text

import sklearn_rust as rust


def test_dictionary_preserves_stored_zeros_and_unseen_rows():
    train = [{"right": 1.}, {"left": 2.}]
    rows = [{"right": -0., "left": 3.}, {"typo": 100.}, {}, {"left": 0.}]
    actual = rust.DictVectorizer(sparse=True).fit(train).transform(rows)
    expected = DictVectorizer().fit(train).transform(rows)
    assert_array_equal(actual.indptr, expected.indptr)
    assert_array_equal(actual.indices, expected.indices)
    assert_array_equal(actual.data.view(np.uint64), expected.data.view(np.uint64))


def test_dictionary_fit_transform_reads_a_generator_once():
    rows = [{"b": 4.}, {}, {"a": 1., "c": 3.}]
    ref = DictVectorizer(sparse=False).fit_transform(iter(rows))
    model = rust.DictVectorizer(sparse=False)
    assert_array_equal(model.fit_transform(iter(rows)), ref)
    assert_array_equal(model.transform({"c": 1., "d": 2.}), [[0., 0., 1.]])

    def records():
        row = {}
        for i in range(4):
            row["a"] = i
            yield row

    assert_array_equal(model.fit_transform(records())[:, 0], np.arange(4))


@pytest.mark.parametrize("sort", [True, False])
@pytest.mark.parametrize("compressed", [True, False])
def test_dictionary_mixed_records_and_categorical_counts(sort, compressed):
    opts = dict(dtype=np.float32, separator=":", sparse=compressed, sort=sort)
    rows = [{"sky": "clear", "tags": ["wind", "rain", "wind"], "height": 5.},
            {"height": None, "sky": "fog"}, {"sky": "fog", "tags": []}, {}]
    query = [{"sky": "new", "tags": ["wind", "snow"]}, {"height": 3.}, {"tags": ["rain"]}]
    ref = DictVectorizer(**opts)
    model = rust.DictVectorizer(**opts)
    for actual, expected in [(model.fit_transform(iter(rows)), ref.fit_transform(iter(rows))),
                             (model.transform(query), ref.transform(query)),
                             (clone(model).fit(rows).transform(query), ref.transform(query))]:
        assert actual.dtype == expected.dtype
        if compressed:
            assert actual.has_canonical_format
            actual, expected = actual.toarray(), expected.toarray()
        assert_allclose(actual, expected)
    assert_array_equal(model.get_feature_names_out(), ref.get_feature_names_out())
    assert model.vocabulary_ == ref.vocabulary_
    with pytest.raises(TypeError):
        model.fit_transform([{"tags": ["first", 2]}])
    assert model.vocabulary_ == ref.vocabulary_


def test_dictionary_empty_features_and_wide_output():
    assert rust.DictVectorizer().fit_transform([{}, {}]).shape == (2, 0)
    with pytest.raises(ValueError, match="empty"):
        rust.DictVectorizer().fit_transform(iter([]))
    n = 32_769
    x = rust.DictVectorizer().fit_transform({f"sensor{i}": i} for i in range(n))
    assert x.shape == (n, n) and sparse.issparse(x)
    assert x.nnz == n
    assert_array_equal(x.data, np.arange(n))


@pytest.mark.parametrize("name", ["CountVectorizer", "TfidfVectorizer"])
@pytest.mark.parametrize("compressed", [False, True])
def test_vocabulary_and_held_out_documents(name, compressed):
    docs = ["Red, red blue", "a blue café", "a_b BOOK_2", "", "café · 東京"]
    test = ["BLUE red red", "green", "book_2", "", "東京"]
    model = getattr(rust, name)(sparse_output=compressed)
    ref = getattr(text, name)()
    actual = model.fit_transform(iter(docs))
    expected = ref.fit_transform(docs)
    assert_array_equal(model.get_feature_names_out(), ref.get_feature_names_out())
    assert model.vocabulary_ == ref.vocabulary_
    assert sparse.issparse(actual) == compressed
    if compressed:
        assert actual.has_canonical_format and actual.nnz == expected.nnz
    assert_allclose(actual.toarray() if compressed else actual, expected.toarray())
    out = model.transform(test)
    assert_allclose(out.toarray() if compressed else out, ref.transform(test).toarray())
    if name == "TfidfVectorizer":
        assert_allclose(model.idf_, ref.idf_)
    with pytest.raises(ValueError):
        model.fit(["x", "!"])
    with pytest.raises(ValueError):
        model.transform("one document")


def test_transformer_canonicalizes_sparse_counts_without_mutating_input():
    # Unsorted columns and duplicate entries in one document.
    counts = sparse.csr_matrix(([2., 1., 4., 1.], [2, 0, 2, 1], [0, 3, 3, 4]), shape=(3, 4))
    original = counts.data.copy()
    ref = text.TfidfTransformer().fit(counts.toarray())
    model = rust.TfidfTransformer(sparse_output=True).fit(counts)
    assert_allclose(model.idf_, ref.idf_)
    assert_array_equal(counts.data, original)
    for x in [counts, counts.tocsc(), counts.toarray()]:
        z = model.transform(x)
        assert sparse.isspmatrix_csr(z)
        assert_allclose(z.toarray(), ref.transform(counts.toarray()).toarray())
    with pytest.raises(ValueError):
        model.transform([[1, -1, 0, 0]])


def test_sparse_text_stays_proportional_to_stored_terms():
    # Dense output would need 1.15 GB. No toarray in the sparse path.
    n = 12_000
    x = rust.CountVectorizer(sparse_output=True).fit_transform(f"token{i}" for i in range(n))
    z = rust.TfidfTransformer(sparse_output=True).fit_transform(x)
    assert z.shape == (n, n) and z.nnz == n
    assert_allclose(z.data, np.ones(n))


@pytest.mark.parametrize("name,params", [
    ("BernoulliNB", {"binarize": 3.5, "fit_prior": False}),
    ("MultinomialNB", {"fit_prior": True}),
    ("ComplementNB", {"norm": False}),
    ("ComplementNB", {"norm": True}),
])
def test_mixed_sparse_batches_on_held_out_digits(name, params):
    x, digits = load_digits(return_X_y=True)
    y = digits * 100 - 41
    train, query = x[:1400], x[1400:]
    labels = y[:1400]
    model = getattr(rust, name)(alpha=0.25, **params)
    ref = getattr(naive_bayes, name)(alpha=0.25, **params).fit(train, labels)
    assert clone(model).get_params() == model.get_params()
    model.partial_fit(sparse.csr_array(train[:5]), labels[:5], classes=np.unique(labels))
    model.partial_fit(train[5:], labels[5:])
    for attr in ["classes_", "class_count_", "feature_count_", "feature_log_prob_", "class_log_prior_"]:
        assert_allclose(getattr(model, attr), getattr(ref, attr), atol=1e-12)
    assert_array_equal(model.predict(query), ref.predict(query))
    assert_allclose(model.predict_log_proba(sparse.csc_matrix(query)), ref.predict_log_proba(query), atol=1e-10)
    assert_allclose(model.predict_proba(query), ref.predict_proba(query), atol=1e-10)


def test_train_only_text_pipeline_and_invalid_updates():
    docs = ["garden rose", "rose soil", "goal goal ball", "score goal"]
    labels = ["plant", "plant", "sport", "sport"]
    test = ["rose bloom", "goal ball", "unseen", "score " * 5000]
    words = rust.TfidfVectorizer(sparse_output=True).fit(docs)
    model = rust.MultinomialNB().fit(words.transform(docs), labels)
    ref_words = text.TfidfVectorizer().fit(docs)
    ref = naive_bayes.MultinomialNB().fit(ref_words.transform(docs), labels)
    query = words.transform(test)
    assert_allclose(model.predict_proba(query), ref.predict_proba(ref_words.transform(test)))
    assert_array_equal(model.predict(query)[:2], labels[::2])
    before = model.feature_count_
    with pytest.raises(ValueError):
        model.partial_fit(-query, labels)
    with pytest.raises(ValueError):
        model.partial_fit(query, ["new"] * 4)
    assert_array_equal(model.feature_count_, before)
    with pytest.raises(ValueError):
        rust.BernoulliNB(binarize=None).fit(query, labels)
    with pytest.raises(ValueError):
        rust.MultinomialNB(alpha=0).fit(query, labels)


def test_log_probabilities_survive_probability_underflow():
    x = [[1., 100.], [100., 1.]]
    query = [[1e6, 0.]]
    model = rust.MultinomialNB().fit(x, ["a", "b"])
    logp = model.predict_log_proba(query)
    assert np.isfinite(logp).all() and logp[0, 0] < -1e6
    assert_array_equal(model.predict_proba(query), [[0., 1.]])


@pytest.mark.parametrize("name", ["BernoulliNB", "MultinomialNB", "ComplementNB", "CategoricalNB"])
def test_first_declaration_distinguishes_unsorted_and_duplicate_classes(name):
    x, y = [[1, 0], [0, 1]], [41, 7]
    for lib in (rust, naive_bayes):
        with pytest.raises(ValueError):
            getattr(lib, name)().partial_fit(x, y, classes=[41, 7, 12, 7])
        model = getattr(lib, name)().partial_fit(x, y, classes=[41, 7, 12])
        assert_array_equal(model.classes_, [7, 12, 41])
        assert_array_equal(model.class_count_, [1., 0., 1.])
        model.partial_fit(x, [12, 12], classes=[7, 12, 41])
        assert_array_equal(model.class_count_, [1., 2., 1.])


@pytest.mark.parametrize("name,change", [
    ("MultinomialNB", dict(alpha=.21, fit_prior=False)),
    ("BernoulliNB", dict(alpha=.43, fit_prior=False, binarize=2.)),
    ("ComplementNB", dict(alpha=.32, norm=True)),
    ("CategoricalNB", dict(alpha=.24, fit_prior=False, min_categories=[9, 7])),
])
def test_reconfigure_likelihood_keeps_counts(name, change):
    first = np.array([[0, 3], [7, 1], [2, 1], [1, 3]])
    second = np.array([[1, 1], [2, 1], [0, 4]])
    query = np.array([[7, 3], [1, 0], [0, 4], [1, 2]])
    model, ref = getattr(rust, name)(), getattr(naive_bayes, name)()
    for est in (ref, model):
        est.partial_fit(first, [1, 0, 1, 1], classes=[0, 1])
        est.set_params(**change).partial_fit(
            second if name == "CategoricalNB" else sparse.csr_array(second), [0, 0, 1])
    assert_array_equal(model.class_count_, ref.class_count_)
    assert_allclose(model.class_log_prior_, ref.class_log_prior_)
    if name == "CategoricalNB":
        assert_array_equal(model.n_categories_, ref.n_categories_)
    else:
        assert_array_equal(model.feature_count_, ref.feature_count_)
        assert_allclose(model.feature_log_prob_, ref.feature_log_prob_)
    assert_allclose(model.predict_proba(query), ref.predict_proba(query), atol=1e-12)
    with pytest.raises(ValueError):
        model.set_params(alpha=-1.).partial_fit(second, [0, 0, 1])
    assert_array_equal(model.class_count_, ref.class_count_)
    assert_allclose(model.predict_proba(query), ref.predict_proba(query), atol=1e-12)


def test_reconfigure_categories_reports_batch_width_but_keeps_old_codes():
    model, ref = rust.CategoricalNB(), naive_bayes.CategoricalNB()
    for est in (ref, model):
        est.partial_fit([[7], [2]], [0, 1], classes=[0, 1])
        est.set_params(min_categories=4).partial_fit([[0], [1]], [1, 1])
    assert_array_equal(model.n_categories_, ref.n_categories_)
    assert_allclose(model.predict_proba([[7], [3]]), ref.predict_proba([[7], [3]]))


@pytest.mark.parametrize("prior", [False, True])
def test_categorical_minimum_sizes_and_new_categories(prior):
    x = np.array([[0, 0], [0, 3], [2, 2], [1, 2], [1, 2]])
    y = np.array(["sun", "sun", "rain", "rain", "snow"])
    query = [[4, 2], [3, 0], [0, 0], [2, 3]]
    params = dict(alpha=0.7, fit_prior=prior, min_categories=[5, 2])
    ref = naive_bayes.CategoricalNB(**params).fit(x, y)
    model = rust.CategoricalNB(**params).partial_fit(x[:1], y[:1], classes=np.unique(y))
    model.partial_fit(x[1:], y[1:])
    assert_array_equal(model.n_categories_, ref.n_categories_)
    assert_allclose(model.predict_log_proba(query), ref.predict_log_proba(query))
    assert_array_equal(model.predict(query), ref.predict(query))
    with pytest.raises(ValueError):
        model.predict([[5, 0]])
    for invalid in [[[-1, 0]], [[0.5, 1]], [[0, np.nan]]]:
        with pytest.raises(ValueError):
            model.partial_fit(invalid, ["sun"])
    assert_allclose(model.predict_proba(query), ref.predict_proba(query))
