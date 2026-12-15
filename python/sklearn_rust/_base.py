"""Shared estimator conventions and dense input conversion."""
from numbers import Number

import numpy as np

from . import _native, metrics


def _array(x):
    return np.asarray(x, dtype=np.float64)


def _weight_vector(value, rows):
    """Broadcast a number without allocating a second vector before Rust copies it."""
    if value is None:
        return None
    if isinstance(value, Number):
        return None if value == 1 else np.broadcast_to(_array(value), (rows,))
    weights = _array(value)
    if weights.ndim == 0:
        raise TypeError("Sample weight arrays must have at least one dimension")
    if weights.ndim != 1:
        raise ValueError("Sample weights must be a 1D array or scalar")
    return weights


def _require_full(name):
    if not hasattr(_native, "FerroSvc"):
        raise RuntimeError(
            f"{name} requires the 'full' feature (OpenBLAS). "
            "Rebuild with `maturin develop --release --features full`."
        )


def _integer(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _seed(value):
    if value is None:
        return int(np.random.randint(2**32, dtype=np.int64))
    seed = _integer(value, "random_state", 0)
    if seed >= 2**32:
        raise ValueError("Expected a 32-bit seed")
    return seed


def _parallel_limit(n_jobs, count):
    """Bound simultaneous fits: None keeps two workspaces, -1 permits all jobs.

    Positive integers set an explicit limit, independent of the Rayon pool.
    Other negative values are unsupported, as in the coordinate CV estimators.
    """
    if n_jobs is None:
        return 2
    if isinstance(n_jobs, (int, np.integer)) and n_jobs == -1:
        return count
    return _integer(n_jobs, "n_jobs", 1)


def _unpack(result):
    """Convert native CSR parts without importing SciPy for dense output."""
    if not isinstance(result, tuple):
        return result
    from scipy.sparse import csr_matrix
    (data, indices, offsets), shape = result
    return csr_matrix((data, indices.view(np.intp), offsets.view(np.intp)), shape=shape)


def _features(x, *, allow_nan=False):
    """Accept dense arrays or SciPy sparse objects without densifying them."""
    storage = _native.MissingInput if allow_nan else _native.Input
    if not hasattr(x, "tocsr"):
        return storage(_array(x))
    if x.ndim != 2:
        raise ValueError("Expected a two-dimensional sparse input")
    csr = x.astype(np.float64, copy=False).tocsr()
    if not csr.has_canonical_format:
        csr = csr.copy()
        csr.sum_duplicates()
    return storage.csr(csr.shape, csr.indptr.astype(np.uintp, copy=False),
                       csr.indices.astype(np.uintp, copy=False), csr.data)


def _estimator_type_of(estimator):
    """Estimator type of a wrapped estimator from this package or scikit-learn."""
    if isinstance(estimator, _Estimator) or not hasattr(estimator, "__sklearn_tags__"):
        # Before 1.6, scikit-learn exposed the type only as `_estimator_type`.
        return getattr(estimator, "_estimator_type", None)
    return estimator.__sklearn_tags__().estimator_type


class _Estimator:
    # Read by `__sklearn_tags__` and, before scikit-learn 1.6, by `is_classifier`.
    _estimator_type = None
    _params = ()

    def __sklearn_tags__(self):
        # scikit-learn >= 1.6 reads tags only through this method; it is not a
        # runtime dependency, so import it only when scikit-learn asks.
        from sklearn.utils import ClassifierTags, RegressorTags, Tags, TargetTags, TransformerTags
        kind = self._estimator_type
        return Tags(
            estimator_type=kind,
            target_tags=TargetTags(required=isinstance(self, (_Classifier, _Regressor))),
            transformer_tags=TransformerTags() if isinstance(self, _Transformer) else None,
            classifier_tags=ClassifierTags() if kind == "classifier" else None,
            regressor_tags=RegressorTags() if kind == "regressor" else None,
        )

    @staticmethod
    def _named_items(val):
        if not isinstance(val, (list, tuple)):
            return None
        items = []
        for entry in val:
            if isinstance(entry, tuple) and len(entry) >= 2 and isinstance(entry[0], str):
                items.append((entry[0], entry[1]))
            else:
                return None
        return items

    def get_params(self, deep=True):
        out = {}
        for key in self._params:
            val = getattr(self, key)
            out[key] = val
            if not deep:
                continue
            if hasattr(val, "get_params"):
                for sub_k, sub_v in val.get_params(deep=True).items():
                    out[f"{key}__{sub_k}"] = sub_v
            elif (items := self._named_items(val)) is not None:
                for name, est in items:
                    out[name] = est
                    if hasattr(est, "get_params"):
                        for sub_k, sub_v in est.get_params(deep=True).items():
                            out[f"{name}__{sub_k}"] = sub_v
        return out

    def _replace_named(self, target_name, new_est):
        for key in self._params:
            val = getattr(self, key)
            if (items := self._named_items(val)) is not None:
                for idx, (name, _) in enumerate(items):
                    if name == target_name:
                        updated = list(val)
                        entry = list(updated[idx])
                        entry[1] = new_est
                        updated[idx] = tuple(entry)
                        setattr(self, key, tuple(updated) if isinstance(val, tuple) else updated)
                        return True
        return False

    def _resolve_named(self, target_name):
        if target_name in self._params:
            return getattr(self, target_name)
        for key in self._params:
            val = getattr(self, key)
            if (items := self._named_items(val)) is not None:
                for name, est in items:
                    if name == target_name:
                        return est
        raise ValueError(f"Unknown parameter: {target_name}")

    def set_params(self, **params):
        if not params:
            return self
        nested = {}
        for key, value in params.items():
            if "__" in key:
                head, _, rest = key.partition("__")
                nested.setdefault(head, {})[rest] = value
            elif key in self._params:
                setattr(self, key, value)
            elif not self._replace_named(key, value):
                raise ValueError(f"Unknown parameter: {key}")
        for head, sub_params in nested.items():
            target = self._resolve_named(head)
            if not hasattr(target, "set_params"):
                raise ValueError(f"Parameter '{head}' does not support nested parameters")
            target.set_params(**sub_params)
        return self

    def _fitted(self):
        if not hasattr(self, "_model"):
            raise ValueError("Call fit first")
        return self._model

    def _store(self, model, x):
        self._model = model
        self.n_features_in_ = x.shape[1]
        return self


class _Transformer(_Estimator):
    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)

    def transform(self, X):
        return self._fitted().transform(_array(X))


class _Regressor(_Estimator):
    _estimator_type = "regressor"

    def predict(self, X):
        return self._fitted().predict(_array(X))

    def score(self, X, y, sample_weight=None):
        return metrics.r2_score(y, self.predict(X), sample_weight=sample_weight)


class _Classifier(_Estimator):
    _estimator_type = "classifier"

    @staticmethod
    def _labels(y):
        labels = np.asarray(y)
        if labels.ndim != 1:
            raise ValueError("Expected one label per row")
        if labels.dtype.kind == "f" and (
            not np.isfinite(labels).all() or not np.equal(labels, np.floor(labels)).all()
        ):
            raise ValueError("Expected finite, discrete class labels")
        classes, encoded = np.unique(labels, return_inverse=True)
        return classes, encoded.astype(np.uintp, copy=False)

    @staticmethod
    def _known_labels(y, classes):
        """Encode `y` against `classes`, which must be sorted as `_labels` returns them."""
        labels = np.asarray(y)
        if labels.ndim != 1 or not np.isin(labels, classes).all():
            raise ValueError("Expected a vector of known labels")
        return np.searchsorted(classes, labels).astype(np.uintp)

    def predict(self, X):
        codes = self._fitted().predict(_array(X))
        return self.classes_[codes]

    def score(self, X, y):
        return metrics.accuracy_score(y, self.predict(X))
