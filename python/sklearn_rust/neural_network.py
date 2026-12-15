"""Feed-forward networks and persistent Bernoulli models."""
from __future__ import annotations

from typing import Any, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._base import _array, _Classifier, _Estimator, _features, _integer, _Regressor, _require_full, _seed, _Transformer

_R = TypeVar("_R", bound="BernoulliRBM")


class _MlpBase(_Estimator):
    _params = (
        "hidden_layer_sizes", "activation", "solver", "alpha", "batch_size",
        "learning_rate_init", "max_iter", "tol", "momentum",
        "early_stopping", "validation_fraction", "random_state",
    )

    def __init__(self, hidden_layer_sizes=(100,), activation="relu", *, solver="adam",
                 alpha=1e-4, batch_size="auto", learning_rate_init=1e-3, max_iter=200,
                 tol=1e-4, momentum=0.9, early_stopping=False, validation_fraction=0.1,
                 random_state=None):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.solver = solver
        self.alpha = alpha
        self.batch_size = batch_size
        self.learning_rate_init = learning_rate_init
        self.max_iter = max_iter
        self.tol = tol
        self.momentum = momentum
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.random_state = random_state

    def _batch(self, n):
        if self.batch_size == "auto":
            return min(200, n)
        return _integer(self.batch_size, "batch_size", 1)

    def _layers(self):
        if isinstance(self.hidden_layer_sizes, int):
            return [self.hidden_layer_sizes]
        return [int(h) for h in self.hidden_layer_sizes]


class MLPClassifier(_Classifier, _MlpBase):
    """Multi-layer Perceptron classifier."""
    def fit(self, X, y):
        _require_full("MLPClassifier")
        x = _array(X)
        classes, codes = self._labels(y)
        model = _native.FerroMlpClassifier(
            x, codes, self._layers(), self.activation, self.solver,
            float(self.alpha), self._batch(len(x)), float(self.learning_rate_init),
            float(self.momentum), _integer(self.max_iter, "max_iter", 1),
            float(self.tol), bool(self.early_stopping), float(self.validation_fraction),
            _seed(self.random_state),
        )
        self.classes_ = classes
        return self._store(model, x)

    def predict_proba(self, X):
        return self._fitted().predict_proba(_array(X))


class MLPRegressor(_Regressor, _MlpBase):
    """Multi-layer Perceptron regressor."""
    def fit(self, X, y):
        _require_full("MLPRegressor")
        x = _array(X)
        model = _native.FerroMlpRegressor(
            x, _array(y), self._layers(), self.activation, self.solver,
            float(self.alpha), self._batch(len(x)), float(self.learning_rate_init),
            float(self.momentum), _integer(self.max_iter, "max_iter", 1),
            float(self.tol), bool(self.early_stopping), float(self.validation_fraction),
            _seed(self.random_state),
        )
        return self._store(model, x)


class BernoulliRBM(_Transformer):
    """Bernoulli restricted Boltzmann machine with a persistent sampling chain."""
    _sparse_input = True
    _params = ("n_components", "learning_rate", "batch_size", "n_iter", "random_state")

    def __init__(self, n_components=256, *, learning_rate=0.1, batch_size=10, n_iter=10, random_state=None):
        self.n_components = n_components
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.n_iter = n_iter
        self.random_state = random_state

    def _train(self: _R, X: Any, partial: bool) -> _R:
        x = _features(X)
        options = (
            _integer(self.n_components, "n_components", 1),
            float(self.learning_rate), _integer(self.batch_size, "batch_size", 1),
            _integer(self.n_iter, "n_iter", 0),
        )
        if partial and hasattr(self, "_model"):
            self._model.update(x, options[1])
            return self
        return self._store(_native.Rbm(x, (*options, _seed(self.random_state)), partial), x)

    def fit(self: _R, X: Any, y: Any = None) -> _R:
        return self._train(X, False)

    def partial_fit(self: _R, X: Any, y: Any = None) -> _R:
        """Process every supplied row in one update, keeping the original chain size."""
        return self._train(X, True)

    def transform(self, X: Any) -> NDArray[np.float64]:
        return self._fitted().transform(_features(X))

    def gibbs(self, v: Any) -> NDArray[np.bool_]:
        return self._fitted().gibbs(_features(v))

    def score_samples(self, X: Any) -> NDArray[np.float64]:
        return self._fitted().score_samples(_features(X), _seed(self.random_state))

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        width = self._fitted().width
        if input_features is not None and len(np.asarray(input_features)) != self.n_features_in_:
            raise ValueError("Expected one name per feature")
        return np.asarray([f"bernoullirbm{i}" for i in range(width)], dtype=object)

    @property
    def components_(self) -> NDArray[np.float64]:
        return self._fitted().components

    @property
    def intercept_hidden_(self) -> NDArray[np.float64]:
        return self._fitted().hidden

    @property
    def intercept_visible_(self) -> NDArray[np.float64]:
        return self._fitted().visible

    @property
    def h_samples_(self) -> NDArray[np.float64]:
        return self._fitted().chain
