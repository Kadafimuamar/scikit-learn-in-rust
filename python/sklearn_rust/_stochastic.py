"""Streaming wrappers. The Rust optimizer owns both last and averaged weights."""
import numpy as np

from . import _native
from ._base import _array, _class_factors, _Classifier, _Estimator, _features, _integer, _Regressor, _seed


class _Online(_Estimator):
    _params = ("loss", "penalty", "alpha", "l1_ratio", "fit_intercept", "max_iter", "tol",
               "shuffle", "epsilon", "random_state", "learning_rate", "eta0", "power_t",
               "n_iter_no_change", "average")
    _offset = False

    def _update(self, X, y, weights, partial, classes=None):
        x = _features(X)
        w = None if weights is None else _array(weights)
        if w is not None and w.shape != (x.shape[0],):
            raise ValueError("Expected one weight per row")
        previous = getattr(self, "_model", None) if partial else None
        params = self.get_params()
        if isinstance(params.get("class_weight"), dict):
            params["class_weight"] = dict(params["class_weight"])
        labels = spec = None
        if classes is not None:
            labels, y = y, None
            factors = None
            if isinstance(self.class_weight, dict):
                factors = _class_factors(classes, self.class_weight)
            elif self.class_weight not in (None, "balanced"):
                raise ValueError("class_weight must be None, 'balanced' or a dictionary")
            spec = (len(classes), self.class_weight == "balanced", factors)
        elif not self._offset:
            y = _array(y)
            if y.ndim == 2 and y.shape[1] == 1:
                y = y[:, 0]
            if y.ndim != 1:
                raise ValueError("Expected a target vector")
        if previous is not None:
            if self._trained != params:
                raise ValueError("Refit after changing model parameters")
            previous.update(x, y, labels, w)
            model = previous
        else:
            avg = self.average
            if isinstance(avg, (bool, np.bool_)):
                avg = 1 if avg else None
            else:
                avg = _integer(avg, "average", 1)
            schedule = (self.fit_intercept, self.shuffle, _seed(self.random_state), avg,
                        _integer(self.max_iter, "max_iter", 1), self.tol,
                        _integer(self.n_iter_no_change, "n_iter_no_change", 1))
            rate = (self.learning_rate, self.eta0, self.power_t)
            if self._offset:
                objective = ("one_class", 0., "l2", self.nu, 0.)
            else:
                objective = (self.loss, self.epsilon, self.penalty, self.alpha, self.l1_ratio)
            model = _native.Online(x, (objective, rate, schedule, spec, partial), y, labels, w)
        self.coef_, bias, self.n_iter_, seen = model.parameters()
        if self._offset:
            self.offset_ = bias
        else:
            self.intercept_ = bias
        if classes is not None:
            self.classes_ = classes
        self.t_, self._trained = float(seen + 1), params
        return self._store(model, x)

    def predict(self, X):
        return self._fitted().predict(_features(X))


class SGDRegressor(_Online, _Regressor):
    """Weighted linear regression with one pass per partial_fit call."""
    _sparse_input = True
    def __init__(self, loss="squared_error", *, penalty="l2", alpha=.0001, l1_ratio=.15,
                 fit_intercept=True, max_iter=1000, tol=.001, shuffle=True, epsilon=.1,
                 random_state=None, learning_rate="invscaling", eta0=.01, power_t=.25,
                 n_iter_no_change=5, average=False):
        self.loss, self.penalty, self.alpha, self.l1_ratio = loss, penalty, alpha, l1_ratio
        self.fit_intercept, self.max_iter, self.tol = fit_intercept, max_iter, tol
        self.shuffle, self.epsilon, self.random_state = shuffle, epsilon, random_state
        self.learning_rate, self.eta0, self.power_t = learning_rate, eta0, power_t
        self.n_iter_no_change, self.average = n_iter_no_change, average

    def fit(self, X, y, sample_weight=None):
        return self._update(X, y, sample_weight, False)

    def partial_fit(self, X, y, sample_weight=None):
        return self._update(X, y, sample_weight, True)


class SGDClassifier(_Online, _Classifier):
    """Binary and one-vs-rest SGD. Declare all classes on the first partial_fit."""
    _sparse_input = True
    _params = _Online._params + ("class_weight",)

    def __init__(self, loss="hinge", *, penalty="l2", alpha=.0001, l1_ratio=.15,
                 fit_intercept=True, max_iter=1000, tol=.001, shuffle=True, epsilon=.1,
                 random_state=None, learning_rate="optimal", eta0=.01, power_t=.5,
                 n_iter_no_change=5, class_weight=None, average=False):
        self.loss, self.penalty, self.alpha, self.l1_ratio = loss, penalty, alpha, l1_ratio
        self.fit_intercept, self.max_iter, self.tol = fit_intercept, max_iter, tol
        self.shuffle, self.epsilon, self.random_state = shuffle, epsilon, random_state
        self.learning_rate, self.eta0, self.power_t = learning_rate, eta0, power_t
        self.n_iter_no_change, self.average = n_iter_no_change, average
        self.class_weight = class_weight

    def fit(self, X, y, sample_weight=None):
        classes, codes = self._labels(y)
        return self._update(X, codes, sample_weight, False, classes)

    def partial_fit(self, X, y, classes=None, sample_weight=None):
        known = getattr(self, "classes_", None)
        if classes is not None:
            supplied, _ = self._labels(classes)
            if known is not None and not np.array_equal(supplied, known):
                raise ValueError("Classes cannot change during partial_fit")
            known = supplied
        if known is None:
            raise ValueError("Supply classes for the first batch")
        codes = self._known_labels(y, known)
        return self._update(X, codes, sample_weight, True, known)

    def predict(self, X):
        codes = super().predict(X)
        return self.classes_[codes]

    def decision_function(self, X):
        scores = self._fitted().scores(_features(X), False)
        return scores[:, 0] if scores.shape[1] == 1 else scores

    def _predict_proba(self, X):
        return self._fitted().scores(_features(X), True)

    @property
    def predict_proba(self):
        if self.loss not in ("log_loss", "modified_huber"):
            raise AttributeError(f"Probability estimates are not available for loss={self.loss!r}")
        return self._predict_proba

    def _predict_log_proba(self, X):
        with np.errstate(divide="ignore"):
            return np.log(self.predict_proba(X))

    @property
    def predict_log_proba(self):
        if not hasattr(self, "predict_proba"):
            raise AttributeError(f"Log probabilities are not available for loss={self.loss!r}")
        return self._predict_log_proba


class Perceptron(SGDClassifier):
    """Perceptron loss with constant learning rate."""
    _params = ("penalty", "alpha", "l1_ratio", "fit_intercept", "max_iter", "tol", "shuffle",
               "eta0", "random_state", "n_iter_no_change", "class_weight")

    def __init__(self, *, penalty=None, alpha=.0001, l1_ratio=.15, fit_intercept=True,
                 max_iter=1000, tol=.001, shuffle=True, eta0=1., random_state=0,
                 n_iter_no_change=5, class_weight=None):
        super().__init__("perceptron", penalty=penalty, alpha=alpha, l1_ratio=l1_ratio,
                         fit_intercept=fit_intercept, max_iter=max_iter, tol=tol, shuffle=shuffle,
                         learning_rate="constant", eta0=eta0, random_state=random_state,
                         n_iter_no_change=n_iter_no_change, class_weight=class_weight)


class SGDOneClassSVM(_Online):
    """Linear outlier detector with a learned offset."""
    _estimator_type = "outlier_detector"
    _sparse_input = True
    _offset = True
    _params = ("nu", "fit_intercept", "max_iter", "tol", "shuffle", "random_state",
               "learning_rate", "eta0", "power_t", "average")
    n_iter_no_change = 5

    def __init__(self, nu=.5, fit_intercept=True, max_iter=1000, tol=.001, shuffle=True,
                 random_state=None, learning_rate="optimal", eta0=.01, power_t=.5, average=False):
        self.nu, self.fit_intercept, self.max_iter, self.tol = nu, fit_intercept, max_iter, tol
        self.shuffle, self.random_state, self.average = shuffle, random_state, average
        self.learning_rate, self.eta0, self.power_t = learning_rate, eta0, power_t

    def fit(self, X, y=None, sample_weight=None):
        return self._update(X, None, sample_weight, False)

    def partial_fit(self, X, y=None, sample_weight=None):
        return self._update(X, None, sample_weight, True)

    def fit_predict(self, X, y=None, sample_weight=None):
        return self.fit(X, sample_weight=sample_weight).predict(X)

    def decision_function(self, X):
        return self._fitted().novelty(_features(X), False)

    def score_samples(self, X):
        return self._fitted().novelty(_features(X), True)
