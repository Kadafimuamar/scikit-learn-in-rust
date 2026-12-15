"""Word unigrams, smoothed TF-IDF and sparse feature dictionaries."""
from collections.abc import Iterable, Mapping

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


def _expanded_record(row, separator):
    """Map categorical values to numeric indicators; repeated tags count."""
    result = {}
    for key, value in row.items():
        if isinstance(value, Mapping):
            raise TypeError(f"Nested mappings are not supported for {key}")
        if isinstance(value, str) or isinstance(value, Iterable):
            for item in [value] if isinstance(value, str) else value:
                if not isinstance(item, str):
                    raise TypeError(f"Expected strings in the values for {key}")
                name = f"{key}{separator}{item}"
                result[name] = result.get(name, 0.) + 1.
        else:
            name = str(key)
            number = np.nan if value is None else float(value)
            result[name] = result[name] + number if name in result else number
    return result


class DictVectorizer(_Transformer):
    """Encode numeric features, categories and lists of tags. CSR by default."""
    _params = ("dtype", "separator", "sparse", "sort")

    def __init__(self, *, dtype=np.float64, separator="=", sparse=True, sort=True):
        self.dtype = dtype
        self.separator = separator
        self.sparse = sparse
        self.sort = sort

    def _encode(self, X, method, *args, fitting=False):
        if isinstance(X, Mapping):
            rows = [X]
        elif isinstance(X, (list, tuple)):
            rows = X
        else:
            # An iterator may refill and yield the same mapping each time.
            rows = [dict(row) for row in X]
        if not self.sort and fitting:
            rows = [_expanded_record(row, self.separator) for row in rows]
            names = list(dict.fromkeys(key for row in rows for key in row))
            return method(rows, *args), names
        try:
            # Let PyO3 unpack ordinary numeric dictionaries directly.
            return method(rows, *args), None
        except TypeError:
            expanded = [_expanded_record(row, self.separator) for row in rows]
            return method(expanded, *args), None

    def _finish(self, model, names, encoded=None):
        ordered = model.vocabulary()
        columns = None
        if names is None:
            names = ordered
        else:
            index = {key: j for j, key in enumerate(ordered)}
            columns = np.asarray([index[key] for key in names], dtype=np.intp)
        if encoded is not None:
            result = self._output(encoded, columns)
        self._model, self._columns = model, columns
        self.feature_names_ = names
        self.vocabulary_ = {name: i for i, name in enumerate(names)}
        self.n_features_in_ = len(names)
        return self if encoded is None else result

    def _output(self, encoded, columns):
        out = _unpack(encoded)
        if columns is not None:
            out = out[:, columns]
            if self.sparse:
                out.sort_indices()
        return out.astype(self.dtype, copy=False)

    def fit(self, X, y=None):
        model, names = self._encode(X, _native.DictVec, fitting=True)
        return self._finish(model, names)

    def fit_transform(self, X, y=None):
        (model, encoded), names = self._encode(X, _native.DictVec.fit_transform, self.sparse, fitting=True)
        return self._finish(model, names, encoded)

    def transform(self, X):
        encoded, _ = self._encode(X, self._fitted().transform, self.sparse)
        return self._output(encoded, self._columns)

    def get_feature_names_out(self, input_features=None):
        self._fitted()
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
