"""Multioutput regression, classification, and chained predictions."""
import copy
import numpy as np

from ._base import _array, _Estimator, _Regressor, _seed


class MultiOutputRegressor(_Regressor, _Estimator):
    """Multi target regression."""
    _params = ("estimator",)

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        x = _array(X)
        y_arr = _array(y)
        if y_arr.ndim != 2:
            raise ValueError("y must be at least two-dimensional for multi-output regression")
        self.estimators_ = [
            copy.deepcopy(self.estimator).fit(x, y_arr[:, j])
            for j in range(y_arr.shape[1])
        ]
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, X):
        x = _array(X)
        return np.column_stack([m.predict(x) for m in self.estimators_])


def _subset_accuracy(pred, y):
    return float(np.mean(np.all(pred == np.asarray(y), axis=1)))


class MultiOutputClassifier(_Estimator):
    """Multi target classification."""
    _estimator_type = "classifier"
    _requires_y = True
    _params = ("estimator",)

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, Y):
        x = _array(X)
        y_arr = np.asarray(Y)
        if y_arr.ndim != 2:
            raise ValueError("Y must be two-dimensional")
        self.estimators_ = [
            copy.deepcopy(self.estimator).fit(x, y_arr[:, j])
            for j in range(y_arr.shape[1])
        ]
        self.classes_ = [m.classes_ for m in self.estimators_]
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, X):
        x = _array(X)
        return np.column_stack([m.predict(x) for m in self.estimators_])

    def predict_proba(self, X):
        x = _array(X)
        return [m.predict_proba(x) for m in self.estimators_]

    def score(self, X, y):
        return _subset_accuracy(self.predict(X), y)


class _ChainBase(_Estimator):
    _params = ("base_estimator", "order", "random_state")

    def __init__(self, base_estimator, *, order=None, random_state=None):
        self.base_estimator = base_estimator
        self.order = order
        self.random_state = random_state

    def _order(self, n_targets):
        if self.order is None:
            return np.arange(n_targets)
        if isinstance(self.order, str) and self.order == "random":
            rng = self.random_state
            if rng is None:
                rng = np.random
            elif not isinstance(rng, np.random.RandomState):
                rng = np.random.RandomState(_seed(rng))
            return rng.permutation(n_targets)

        # Preserve mixed types (e.g. [False, 1]) until every index is checked.
        order = np.asarray(self.order, dtype=object)
        if (
            order.shape != (n_targets,)
            or any(isinstance(j, bool) or not isinstance(j, (int, np.integer)) for j in order)
            or set(order) != set(range(n_targets))
        ):
            raise ValueError("invalid order: expected a permutation of output indices")
        return order.astype(np.intp)

    def fit(self, X, Y):
        x = _array(X)
        y_arr = np.asarray(Y)
        if y_arr.ndim != 2:
            raise ValueError("Y must be 2D")
        self.order_ = self._order(y_arr.shape[1])
        self.estimators_ = []
        aug = x
        for j in self.order_:
            m = copy.deepcopy(self.base_estimator).fit(aug, y_arr[:, j])
            self.estimators_.append(m)
            aug = np.column_stack([aug, y_arr[:, j]])
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, X):
        x = _array(X)
        out = np.zeros((len(x), len(self.order_)), dtype=np.float64)
        aug = x
        for j, m in zip(self.order_, self.estimators_):
            pred = m.predict(aug)
            out[:, j] = pred
            aug = np.column_stack([aug, pred])
        return out


class ClassifierChain(_ChainBase):
    """A multi-label model that arranges binary classifiers into a chain."""
    _estimator_type = "classifier"
    _requires_y = True

    def score(self, X, y):
        return _subset_accuracy(self.predict(X), y)


class RegressorChain(_ChainBase, _Regressor):
    """A multi-target model that arranges regressors into a chain."""
