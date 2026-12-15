"""Rust imputers for dense numeric inputs where NaN denotes a missing value."""
from collections import namedtuple

import numpy as np

from . import _native
from ._base import _array, _integer, _seed, _Transformer
from .linear_model import LinearRegression


class MissingIndicator(_Transformer):
    """Boolean flags for all columns or just those missing values at fit time."""
    _allow_nan = True
    _params = ("features", "error_on_new")

    def __init__(self, *, features="missing-only", error_on_new=True):
        self.features = features
        self.error_on_new = error_on_new

    def fit(self, X, y=None):
        if self.features not in ("all", "missing-only"):
            raise ValueError("features must be 'all' or 'missing-only'")
        x = _array(X)
        model = _native.Indicator(x, self.features == "all", self.error_on_new)
        self.features_ = np.asarray(model.features(), dtype=np.intp)
        return self._store(model, x)


class SimpleImputer(_Transformer):
    """Fill numeric NaNs with training means or medians."""
    _allow_nan = True
    _params = ("strategy", "keep_empty_features")

    def __init__(self, *, strategy="mean", keep_empty_features=False):
        self.strategy = strategy
        self.keep_empty_features = keep_empty_features

    def fit(self, X, y=None):
        x = _array(X)
        model = _native.Impute(x, self.strategy, self.keep_empty_features)
        self.statistics_ = np.asarray(model.statistics())
        return self._store(model, x)


class KNNImputer(_Transformer):
    """Impute each feature from neighbors with a known value for that feature."""
    _allow_nan = True
    _params = ("n_neighbors", "weights", "keep_empty_features", "add_indicator")

    def __init__(self, *, n_neighbors=5, weights="uniform", keep_empty_features=False,
                 add_indicator=False):
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.keep_empty_features = keep_empty_features
        self.add_indicator = add_indicator

    def fit(self, X, y=None):
        x = _array(X)
        k = _integer(self.n_neighbors, "n_neighbors", 1)
        model = _native.NeighborFill(x, k, self.weights, self.keep_empty_features, self.add_indicator)
        self.indicator_ = MissingIndicator(error_on_new=False).fit(x) if self.add_indicator else None
        return self._store(model, x)


_Step = namedtuple("_Step", "feat_idx neighbor_feat_idx estimator")


class IterativeImputer(_Transformer):
    """Chained Bayesian ridge means with a reproducible order and predictor sampling."""
    _allow_nan = True
    _params = ("max_iter", "tol", "n_nearest_features", "initial_strategy", "imputation_order",
               "skip_complete", "min_value", "max_value", "random_state", "add_indicator",
               "keep_empty_features")

    def __init__(self, *, max_iter=10, tol=1e-3, n_nearest_features=None, initial_strategy="mean",
                 imputation_order="ascending", skip_complete=False, min_value=-np.inf,
                 max_value=np.inf, random_state=None, add_indicator=False, keep_empty_features=False):
        self.max_iter, self.tol = max_iter, tol
        self.n_nearest_features, self.initial_strategy = n_nearest_features, initial_strategy
        self.imputation_order, self.skip_complete = imputation_order, skip_complete
        self.min_value, self.max_value = min_value, max_value
        self.random_state = random_state
        self.add_indicator, self.keep_empty_features = add_indicator, keep_empty_features

    def fit_transform(self, X, y=None):
        x = _array(X)
        k = self.n_nearest_features
        if k is not None:
            k = _integer(k, "n_nearest_features", 1)
        seed = _seed(self.random_state)
        settings = (_integer(self.max_iter, "max_iter", 0), self.tol, k, seed)
        flags = (self.skip_complete, self.keep_empty_features, self.add_indicator)
        model, z = _native.Chain.fit(x, self.initial_strategy, self.imputation_order,
                                     settings, (self.min_value, self.max_value), flags)
        self.n_iter_, self.converged_, count, stats = model.diagnostics()
        self.n_features_with_missing_ = count // max(self.n_iter_, 1)
        self.initial_statistics_ = np.asarray(stats)
        self.indicator_ = MissingIndicator(error_on_new=False).fit(x) if self.add_indicator else None
        self._store(model, x)
        return z

    def fit(self, X, y=None):
        self.fit_transform(X)
        return self

    @property
    def imputation_sequence_(self):
        """Expose the linear mean predictors without retaining intermediate covariances."""
        if not hasattr(self, "_model"):
            raise AttributeError("Call fit before inspecting the sequence")
        steps = []
        for target, ids, model in self._model.steps():
            predictor = LinearRegression()._linear(model, np.empty((0, len(ids))))
            steps.append(_Step(target, np.asarray(ids, dtype=np.intp), predictor))
        return steps
