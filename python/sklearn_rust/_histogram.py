"""Dense numeric histogram boosting backed by the core Rust estimators."""
from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._base import (_array, _Classifier, _Estimator, _integer, _Regressor,
                    _seed, _weight_vector)
from .tree import _class_weights


def _target(y: ArrayLike, rows: int) -> NDArray[Any]:
    values = np.asarray(y)
    if values.shape == (rows, 1):
        return values[:, 0]
    if values.shape != (rows,):
        raise ValueError("Expected one target per training row")
    return values


class _Histogram(_Estimator):
    _allow_nan = True
    _params = ("loss", "learning_rate", "max_iter", "max_leaf_nodes", "max_depth",
               "min_samples_leaf", "l2_regularization", "max_features", "max_bins",
               "early_stopping", "scoring", "validation_fraction", "n_iter_no_change",
               "tol", "random_state")
    _loss = "squared_error"

    def __init__(self, *, loss: str = "squared_error", learning_rate: float = 0.1,
                 max_iter: int = 100, max_leaf_nodes: int | None = 31,
                 max_depth: int | None = None, min_samples_leaf: int = 20,
                 l2_regularization: float = 0., max_features: float = 1., max_bins: int = 255,
                 early_stopping: bool | str = "auto", scoring: str = "loss",
                 validation_fraction: float | int | None = 0.1, n_iter_no_change: int = 10,
                 tol: float = 1e-7, random_state: int | None = None) -> None:
        self.loss, self.learning_rate, self.max_iter = loss, learning_rate, max_iter
        self.max_leaf_nodes, self.max_depth = max_leaf_nodes, max_depth
        self.min_samples_leaf, self.l2_regularization = min_samples_leaf, l2_regularization
        self.max_features, self.max_bins = max_features, max_bins
        self.early_stopping, self.scoring = early_stopping, scoring
        self.validation_fraction, self.n_iter_no_change = validation_fraction, n_iter_no_change
        self.tol, self.random_state = tol, random_state

    def _settings(self, x: NDArray[np.float64]) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        if x.ndim != 2 or not x.size:
            raise ValueError("Expected a nonempty dense matrix")
        if self.loss != self._loss or self.scoring != "loss":
            raise ValueError(f"Expected loss='{self._loss}' and scoring='loss'")
        if not isinstance(self.max_features, (float, np.floating)):
            raise ValueError("max_features must be a fraction in (0, 1]")
        if self.early_stopping == "auto":
            stopping = None
        elif isinstance(self.early_stopping, (bool, np.bool_)):
            stopping = bool(self.early_stopping)
        else:
            raise ValueError("early_stopping must be a boolean or 'auto'")
        fraction = self.validation_fraction
        if isinstance(fraction, (int, np.integer)):
            count = _integer(fraction, "validation_fraction", 1)
            # Rust rounds up. Aim halfway inside the requested row's interval.
            fraction = (count - .5) / len(x) if count < len(x) else 1.
        depth = None if self.max_depth is None else _integer(self.max_depth, "max_depth", 1)
        leaves = None if self.max_leaf_nodes is None else _integer(self.max_leaf_nodes, "max_leaf_nodes", 2)
        tree = (_integer(self.max_iter, "max_iter", 1), self.learning_rate, leaves, depth,
                _integer(self.min_samples_leaf, "min_samples_leaf", 1), self.l2_regularization,
                self.max_features, _integer(self.max_bins, "max_bins", 2), _seed(self.random_state))
        return tree, (stopping, fraction, _integer(self.n_iter_no_change, "n_iter_no_change", 1), self.tol)

    def _finish(self, model: Any, x: NDArray[np.float64]) -> None:
        self.n_iter_, self.n_trees_per_iteration_, self.train_score_, self.validation_score_ = model.stats()
        self.do_early_stopping_ = self.train_score_.size > 0
        self.is_categorical_ = None
        self._store(model, x)


class HistGradientBoostingRegressor(_Regressor, _Histogram):
    """Fit half squared error on numeric features, with learned NaN directions."""

    def fit(self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> HistGradientBoostingRegressor:
        x = _array(X)
        settings = self._settings(x)
        w = _weight_vector(sample_weight, len(x), preserve_unit=True)
        model = _native.HistBoost.regressor(x, _array(_target(y, len(x))), settings, w)
        self._finish(model, x)
        return self

    def staged_predict(self, X: ArrayLike) -> Iterator[NDArray[np.float64]]:
        return (raw[:, 0] for raw in self._fitted().stages(_array(X), False))


class HistGradientBoostingClassifier(_Classifier, _Histogram):
    """Fit log loss on numeric features. Weights do not remove class labels."""

    _loss = "log_loss"
    _params = _Histogram._params + ("class_weight",)
    classes_: NDArray[Any]

    def __init__(self, *, loss: str = "log_loss", learning_rate: float = 0.1,
                 max_iter: int = 100, max_leaf_nodes: int | None = 31,
                 max_depth: int | None = None, min_samples_leaf: int = 20,
                 l2_regularization: float = 0., max_features: float = 1., max_bins: int = 255,
                 early_stopping: bool | str = "auto", scoring: str = "loss",
                 validation_fraction: float | int | None = 0.1, n_iter_no_change: int = 10,
                 tol: float = 1e-7, random_state: int | None = None,
                 class_weight: dict[Any, float] | str | None = None) -> None:
        super().__init__(loss=loss, learning_rate=learning_rate, max_iter=max_iter,
                         max_leaf_nodes=max_leaf_nodes, max_depth=max_depth,
                         min_samples_leaf=min_samples_leaf, l2_regularization=l2_regularization,
                         max_features=max_features, max_bins=max_bins, early_stopping=early_stopping,
                         scoring=scoring, validation_fraction=validation_fraction,
                         n_iter_no_change=n_iter_no_change, tol=tol, random_state=random_state)
        self.class_weight = class_weight

    def fit(self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> HistGradientBoostingClassifier:
        x = _array(X)
        settings = self._settings(x)
        classes, codes = self._labels(_target(y, len(x)))
        w = _weight_vector(sample_weight, len(x), preserve_unit=True)
        # Histogram boosting in sklearn 1.10 computes class weights *after*
        # encoding y, so dictionary keys refer to sorted class indices.
        if self.class_weight is not None:
            w = _class_weights(np.arange(len(classes), dtype=float), codes, self.class_weight, w)
        model = _native.HistBoost.classifier(x, codes, settings, w)
        self._finish(model, x)
        self.classes_ = classes
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        return self._fitted().scores(_array(X), True)

    def decision_function(self, X: ArrayLike) -> NDArray[np.float64]:
        raw = self._fitted().scores(_array(X), False)
        return raw[:, 0] if raw.shape[1] == 1 else raw

    def staged_predict_proba(self, X: ArrayLike) -> Iterator[NDArray[np.float64]]:
        return self._fitted().stages(_array(X), True)

    def staged_decision_function(self, X: ArrayLike) -> Iterator[NDArray[np.float64]]:
        stages = self._fitted().stages(_array(X), False)
        return (raw[:, 0] if raw.shape[1] == 1 else raw for raw in stages)

    def staged_predict(self, X: ArrayLike) -> Iterator[NDArray[Any]]:
        stages = self.staged_decision_function(X)
        classes = self.classes_
        return (classes[(raw > 0).astype(np.intp) if raw.ndim == 1 else raw.argmax(1)]
                for raw in stages)
