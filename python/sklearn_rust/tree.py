"""Weighted dense decision trees. Missing feature values follow learned branches."""
import math
import numpy as np

from . import _native
from ._base import _array, _class_factors, _Classifier, _Estimator, _integer, _Regressor, _seed


def _feature_count(value, p):
    if value is None:
        return p
    if value == "sqrt":
        return max(1, math.isqrt(p))
    if value == "log2":
        return max(1, p.bit_length() - 1)
    if isinstance(value, (float, np.floating)) and 0 < value <= 1:
        return max(1, int(p * value))
    return _integer(value, "max_features", 1)


def _minimum(value, name, minimum, n):
    if isinstance(value, (float, np.floating)) and 0 < value <= 1:
        return max(minimum, math.ceil(n * value))
    return _integer(value, name, minimum)


def _class_weights(classes, codes, class_weight, sample_weight):
    weights = None if sample_weight is None else _array(sample_weight)
    if weights is not None and weights.shape != codes.shape:
        raise ValueError("Expected one weight per training row")
    if class_weight is None:
        return weights
    if class_weight == "balanced":
        factors = len(codes) / (len(classes) * np.bincount(codes.astype(np.intp)))
    elif isinstance(class_weight, dict):
        factors = _array(_class_factors(classes, class_weight))
    else:
        raise ValueError("class_weight must be None, 'balanced' or a dictionary")
    return factors[codes] if weights is None else weights * factors[codes]


class _TreeSettings(_Estimator):
    _params = ("criterion", "splitter", "max_depth", "min_samples_split", "min_samples_leaf",
               "max_features", "random_state", "min_impurity_decrease")
    _splitter = "best"
    _features = None

    def __init__(self, *, criterion=None, splitter=None, max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, max_features=..., random_state=None, min_impurity_decrease=0.0):
        self.criterion = self._criterion if criterion is None else criterion
        self.splitter = self._splitter if splitter is None else splitter
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = self._features if max_features is ... else max_features
        self.random_state = random_state
        self.min_impurity_decrease = min_impurity_decrease

    def _settings(self, x, weights):
        if x.ndim != 2 or not x.size:
            raise ValueError("Expected a nonempty dense matrix")
        if self.splitter not in ("best", "random"):
            raise ValueError("splitter must be 'best' or 'random'")
        depth = None if self.max_depth is None else _integer(self.max_depth, "max_depth", 1)
        return (depth, _minimum(self.min_samples_split, "min_samples_split", 2, len(x)),
                _minimum(self.min_samples_leaf, "min_samples_leaf", 1, len(x)),
                self.min_impurity_decrease, _feature_count(self.max_features, x.shape[1]),
                _seed(self.random_state))

    def apply(self, X):
        return self._fitted().apply(_array(X)).astype(np.intp, copy=False)


class _Tree(_TreeSettings):
    _allow_nan = True
    _factory = _native.Branches

    def _finish(self, model, x, settings):
        self._depth, self._leaves, importance = model.stats()
        self.feature_importances_ = np.asarray(importance)
        self.max_features_, self.n_outputs_ = settings[4], 1
        return self._store(model, x)

    def get_depth(self):
        self._fitted()
        return self._depth

    def get_n_leaves(self):
        self._fitted()
        return self._leaves

class _TreeClassification(_Classifier):
    _criterion = "gini"

    def __init__(self, *args, class_weight=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weight = class_weight

    def fit(self, X, y, sample_weight=None):
        x = _array(X)
        classes, codes = self._labels(y)
        w = _class_weights(classes, codes, self.class_weight, sample_weight)
        settings = self._settings(x, w)
        model = self._factory.classifier(x, codes, settings, self.splitter == "random",
                                         self.criterion, w)
        self._finish(model, x, settings)
        self.classes_, self.n_classes_ = classes, len(classes)
        return self

    def predict_proba(self, X):
        return self._fitted().probabilities(_array(X), False)

    def predict_log_proba(self, X):
        return self._fitted().probabilities(_array(X), True)


class _TreeRegression(_Regressor):
    _criterion = "squared_error"

    def fit(self, X, y, sample_weight=None):
        if self.criterion != "squared_error":
            raise ValueError("Expected criterion='squared_error'")
        x = _array(X)
        w = None if sample_weight is None else _array(sample_weight)
        settings = self._settings(x, w)
        model = self._factory.regressor(x, _array(y), settings, self.splitter == "random", w)
        return self._finish(model, x, settings)


class DecisionTreeClassifier(_TreeClassification, _Tree):
    """Class probabilities from weighted leaf frequencies. Ties favor the smallest label."""
    _params = _Tree._params + ("class_weight",)


class DecisionTreeRegressor(_TreeRegression, _Tree):
    """Fit a constant response per leaf by minimizing squared error."""


class ExtraTreeClassifier(DecisionTreeClassifier):
    """Random thresholds with square-root feature sampling by default."""
    _splitter = "random"
    _features = "sqrt"


class ExtraTreeRegressor(DecisionTreeRegressor):
    """Draw one threshold per candidate feature using a seeded Rust RNG."""
    _splitter = "random"
    _features = 1.0
