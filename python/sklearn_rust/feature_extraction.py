"""Word unigrams and smoothed TF-IDF. Dense by default, optional SciPy CSR output."""
import numpy as np

from . import _native
from ._base import _features, _Transformer, _unpack


def _documents(docs):
    if isinstance(docs, (str, bytes)):
        raise ValueError("Pass an iterable of documents, not a single string")
    return docs if isinstance(docs, list) else list(docs)


def _output(model, x, sparse):
    return _unpack(model.transform(x, sparse))


class _Text(_Transformer):
    _transformer = False
    _params = ("sparse_output",)

    def __init__(self, *, sparse_output=False):
        self.sparse_output = sparse_output

    def fit(self, raw_documents, y=None):
        model = _native.Vocabulary(_documents(raw_documents), self._weighted)
        self.vocabulary_ = {term: i for i, term in enumerate(model.terms())}
        if self._weighted:
            self.idf_ = np.asarray(model.idf())
        self._model = model
        return self

    def transform(self, raw_documents):
        return _output(self._fitted(), _documents(raw_documents), self.sparse_output)

    def fit_transform(self, raw_documents, y=None):
        docs = _documents(raw_documents)
        return self.fit(docs).transform(docs)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self._fitted().terms(), dtype=object)


class CountVectorizer(_Text):
    """Count lowercase words of at least two characters in a fitted vocabulary."""
    _weighted = False


class TfidfVectorizer(_Text):
    """Smoothed IDF with raw counts, lowercase word unigrams and L2 normalization."""
    _weighted = True


class TfidfTransformer(_Transformer):
    """Weight a nonnegative count matrix using training document frequencies."""
    _sparse_input = True
    _params = ("sparse_output",)

    def __init__(self, *, sparse_output=False):
        self.sparse_output = sparse_output

    def fit(self, X, y=None):
        x = _features(X)
        model = _native.Tfidf(x)
        self.idf_ = np.asarray(model.idf())
        return self._store(model, x)

    def transform(self, X):
        return _output(self._fitted(), _features(X), self.sparse_output)


def _records(X):
    return [{str(k): float(v) for k, v in row.items()} for row in X]


class DictVectorizer(_Transformer):
    """Transform lists of feature-value mappings to NumPy arrays."""
    _params = ("sparse",)

    def __init__(self, *, sparse=False):
        self.sparse = sparse

    def fit(self, X, y=None):
        rows = _records(X)
        model = _native.DictVec(rows)
        self.feature_names_ = model.vocabulary()
        self.vocabulary_ = {name: i for i, name in enumerate(self.feature_names_)}
        self._model = model
        self.n_features_in_ = len(self.feature_names_)
        return self

    def transform(self, X):
        out = self._fitted().transform(_records(X))
        if self.sparse:
            from scipy.sparse import csr_matrix
            return csr_matrix(out)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_, dtype=object)


class FeatureHasher(_Transformer):
    """Implements feature hashing (hashing trick) on mapping inputs."""
    _params = ("n_features", "sparse_output")

    def __init__(self, n_features=2**20, *, sparse_output=True):
        self.n_features = n_features
        self.sparse_output = sparse_output

    def fit(self, X, y=None):
        return self

    def transform(self, raw_X):
        return _unpack(_native.hash_features(_records(raw_X), int(self.n_features), bool(self.sparse_output)))


class HashingVectorizer(_Transformer):
    """Convert a collection of text documents to a matrix of token occurrences."""
    _params = ("n_features", "sparse_output")

    def __init__(self, *, n_features=2**20, sparse_output=True):
        self.n_features = n_features
        self.sparse_output = sparse_output

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return _unpack(_native.hash_text(_documents(X), int(self.n_features), bool(self.sparse_output)))


class PatchExtractor(_Transformer):
    """Extract 2D patches from a single-channel image."""
    _params = ("patch_size",)

    def __init__(self, *, patch_size=None):
        self.patch_size = patch_size

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        img = np.asarray(X, dtype=np.float64)
        if img.ndim == 3 and img.shape[0] == 1:
            img = img[0]
        if img.ndim != 2:
            raise ValueError("Expected a 2D image")
        if self.patch_size is None:
            h, w = max(1, img.shape[0] // 2), max(1, img.shape[1] // 2)
        else:
            h, w = int(self.patch_size[0]), int(self.patch_size[1])
        return _native.extract_patches(img, (h, w))
