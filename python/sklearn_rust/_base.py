"""Shared estimator conventions and dense input conversion."""
from __future__ import annotations

import copy
from numbers import Number
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native, metrics

if TYPE_CHECKING:
    from sklearn.utils import Tags  # type: ignore[import-untyped]

_E = TypeVar("_E", bound="_Estimator")


def _array(x: ArrayLike) -> NDArray[np.float64]:
    return np.asarray(x, dtype=np.float64)


def _responses(y: ArrayLike) -> tuple[NDArray[np.float64], bool]:
    """Return a samples-by-targets matrix and whether the input was a vector."""
    values = _array(y)
    if values.ndim == 1:
        return values[:, None], True
    if values.ndim != 2 or not values.shape[1]:
        raise ValueError("Expected a target vector or matrix")
    return values, False


def _weight_vector(value: ArrayLike | None, rows: int, *, preserve_unit: bool = False) -> NDArray[np.float64] | None:
    """Broadcast a number without allocating a second vector before Rust copies it."""
    if value is None:
        return None
    if isinstance(value, Number):
        return None if value == 1 and not preserve_unit else np.broadcast_to(_array(value), (rows,))
    weights = _array(value)
    if weights.ndim == 0:
        raise TypeError("Sample weight arrays must have at least one dimension")
    if weights.ndim != 1:
        raise ValueError("Sample weights must be a 1D array or scalar")
    return weights


def _class_factors(classes: NDArray[Any], weights: dict[Any, float]) -> list[float]:
    """Match a dictionary to original labels before indexing by class code."""
    factors = []
    missing = []
    for label in classes:
        if label in weights:
            factors.append(weights[label])
        else:
            factors.append(1.)
            missing.append(label)
    # A subset defaults to unit weights; a superset covers every label.
    # Missing labels *and* unused keys together indicate a mismatched mapping.
    if missing and len(weights) > len(classes) - len(missing):
        raise ValueError(f"The classes, {np.asarray(missing).tolist()}, are not in class_weight")
    return factors


def _require_full(name: str) -> None:
    if not hasattr(_native, "FerroSvc"):
        raise RuntimeError(
            f"{name} requires the 'full' feature (OpenBLAS). "
            "Rebuild with `maturin develop --release --features full`."
        )


def _integer(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _seed(value: Any) -> int:
    """Draw one seed for native solvers from the caller's stream or NumPy's global stream."""
    if value is None or isinstance(value, np.random.RandomState):
        rng = np.random if value is None else value
        return int(rng.randint(2**32, dtype=np.int64))
    seed = _integer(value, "random_state", 0)
    if seed >= 2**32:
        raise ValueError("Expected a 32-bit seed")
    return seed


def _parallel_limit(n_jobs: int | None, count: int) -> int:
    """Bound simultaneous fits: None keeps two workspaces, -1 permits all jobs.

    Positive integers set an explicit limit, independent of the Rayon pool.
    Other negative values are unsupported, as in the coordinate CV estimators.
    """
    if n_jobs is None:
        return 2
    if isinstance(n_jobs, (int, np.integer)) and n_jobs == -1:
        return count
    return _integer(n_jobs, "n_jobs", 1)


def _unpack(result: Any) -> Any:
    """Convert native CSR parts without importing SciPy for dense output."""
    if not isinstance(result, tuple):
        return result
    from scipy.sparse import csr_matrix  # type: ignore[import-untyped]
    (data, indices, offsets), shape = result
    return csr_matrix((data, indices.view(np.intp), offsets.view(np.intp)), shape=shape)


def _feature_block(values: Any) -> Any:
    """Keep sparse branch results out of NumPy's scalar object conversion."""
    if not hasattr(values, "tocsr"):
        values = np.asarray(values)
    if values.ndim == 1:
        return values.reshape(-1, 1)
    if values.ndim != 2:
        raise ValueError("Expected a vector or matrix from each transformer")
    return values


def _stack_blocks(blocks: list[Any], rows: int, *, sparse: bool | None = None) -> Any:
    """A union follows any sparse branch; a column transformer supplies its fitted policy."""
    if not blocks:
        return np.empty((rows, 0))
    if any(block.shape[0] != rows for block in blocks):
        raise ValueError("Expected one output row per sample from each transformer")
    if sparse is None:
        sparse = any(hasattr(block, "tocsr") for block in blocks)
    if sparse:
        from scipy.sparse import csr_matrix, hstack  # type: ignore[import-untyped]
        return hstack([csr_matrix(block) for block in blocks], format="csr")
    return np.hstack([block.toarray() if hasattr(block, "tocsr") else block for block in blocks])


def _features(x: Any, *, allow_nan: bool = False) -> Any:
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


def _estimator_type_of(estimator: Any) -> str | None:
    """Estimator type of a wrapped estimator from this package or scikit-learn."""
    if isinstance(estimator, _Estimator) or not hasattr(estimator, "__sklearn_tags__"):
        return getattr(estimator, "_estimator_type", None)
    return estimator.__sklearn_tags__().estimator_type


def _tags_of(estimator: Any) -> Tags:
    from sklearn.utils import get_tags  # type: ignore[import-untyped]
    return get_tags(estimator)


def _fresh_estimator(estimator: Any) -> Any:
    """Clone configuration without trying to pickle fitted native state."""
    # Pipeline steps and ensemble members are themselves estimator templates.
    if type(estimator) in (tuple, list):
        return type(estimator)(_fresh_estimator(item) for item in estimator)
    if type(estimator) is dict:
        return {key: _fresh_estimator(value) for key, value in estimator.items()}
    if hasattr(estimator, "__sklearn_clone__"):
        return estimator.__sklearn_clone__()
    if isinstance(estimator, _Estimator):
        return type(estimator)(**_fresh_estimator(estimator.get_params(deep=False)))
    return copy.deepcopy(estimator)


class _MissingFit(ValueError, AttributeError):
    """Keep learned attributes absent under hasattr even without scikit-learn."""


def _not_fitted() -> ValueError:
    try:
        from sklearn.exceptions import NotFittedError  # type: ignore[import-untyped]
    except ImportError:
        return _MissingFit("Call fit first")
    return NotFittedError("Call fit first")


def _wrapped_is_fitted(estimator: Any) -> bool:
    """For scikit-learn's fitted-state hook, including third-party steps."""
    from sklearn.exceptions import NotFittedError  # type: ignore[import-untyped]
    from sklearn.utils.validation import check_is_fitted  # type: ignore[import-untyped]
    try:
        check_is_fitted(estimator)
    except NotFittedError:
        return False
    return True


class _Estimator:
    _estimator_type: str | None = None
    _requires_y: bool | None = None
    _transformer: bool | None = None
    _sparse_input: bool = False
    _allow_nan: bool = False
    _params: tuple[str, ...] = ()

    if TYPE_CHECKING:
        # Type-only: a runtime `fit` would make hasattr(est, "fit") true on incomplete subclasses.
        def fit(self: _E, X: Any, y: Any = None, **kwargs: Any) -> _E: ...

    def __sklearn_tags__(self) -> Tags:
        # Lazy: scikit-learn is not a runtime dependency.
        from sklearn.utils import (  # type: ignore[import-untyped]
            ClassifierTags, RegressorTags, Tags, TargetTags, TransformerTags,
        )
        kind = self._estimator_type
        required = self._requires_y
        if required is None:
            required = isinstance(self, (_Classifier, _Regressor))
        transformer = self._transformer
        if transformer is None:
            transformer = hasattr(self, "fit_transform")
        tags = Tags(
            estimator_type=kind,
            target_tags=TargetTags(required=required),
            transformer_tags=TransformerTags() if transformer else None,
            classifier_tags=ClassifierTags() if kind == "classifier" else None,
            regressor_tags=RegressorTags() if kind == "regressor" else None,
        )
        tags.input_tags.sparse = self._sparse_input
        tags.input_tags.allow_nan = self._allow_nan
        return tags

    @staticmethod
    def _named_items(val: Any) -> list[tuple[str, Any]] | None:
        if not isinstance(val, (list, tuple)):
            return None
        items = []
        for entry in val:
            if isinstance(entry, tuple) and len(entry) >= 2 and isinstance(entry[0], str):
                items.append((entry[0], entry[1]))
            else:
                return None
        return items

    def get_params(self, deep: bool = True) -> dict[str, Any]:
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

    def _replace_named(self, target_name: str, new_est: Any) -> bool:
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

    def _resolve_named(self, target_name: str) -> Any:
        if target_name in self._params:
            return getattr(self, target_name)
        for key in self._params:
            val = getattr(self, key)
            if (items := self._named_items(val)) is not None:
                for name, est in items:
                    if name == target_name:
                        return est
        raise ValueError(f"Unknown parameter: {target_name}")

    def set_params(self: _E, **params: Any) -> _E:
        if not params:
            return self
        nested: dict[str, dict[str, Any]] = {}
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

    def _fitted(self) -> Any:
        if not hasattr(self, "_model"):
            raise _not_fitted()
        return self._model

    def _store(self: _E, model: Any, x: Any) -> _E:
        self._model = model
        self.n_features_in_: int = x.shape[1]
        return self


class _Transformer(_Estimator):
    def fit_transform(self, X: Any, y: Any = None) -> Any:
        return self.fit(X, y).transform(X)

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        return self._fitted().transform(_array(X))


class _Regressor(_Estimator):
    _estimator_type = "regressor"

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        return self._fitted().predict(_array(X))

    def score(self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float:
        return metrics.r2_score(y, self.predict(X), sample_weight=sample_weight)


class _Classifier(_Estimator):
    _estimator_type = "classifier"

    @staticmethod
    def _labels(y: ArrayLike) -> tuple[NDArray[Any], NDArray[np.uintp]]:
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
    def _known_labels(y: ArrayLike, classes: NDArray[Any]) -> NDArray[np.uintp]:
        """Encode `y` against `classes`, which must be sorted as `_labels` returns them."""
        labels = np.asarray(y)
        if labels.ndim != 1 or not np.isin(labels, classes).all():
            raise ValueError("Expected a vector of known labels")
        return np.searchsorted(classes, labels).astype(np.uintp)

    def predict(self, X: ArrayLike) -> NDArray[Any]:
        codes = self._fitted().predict(_array(X))
        classes: NDArray[Any] = getattr(self, "classes_")
        return classes[codes]

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        return metrics.accuracy_score(y, self.predict(X))
