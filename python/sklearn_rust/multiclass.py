"""Multiclass meta-estimators: OneVsRest, OneVsOne, and OutputCode."""
import copy
import itertools
import numpy as np

from . import _native
from ._base import _array, _Classifier, _Estimator, _fresh_estimator, _not_fitted, _seed


def _binary_response(model, x):
    """Prefer signed margins; a probability is already in the [0, 1] space."""
    try:
        scores = _array(model.decision_function(x))
    except (AttributeError, NotImplementedError):
        scores = _array(model.predict_proba(x))[:, 1]
    if scores.shape == (len(x), 1):
        scores = scores[:, 0]
    if scores.shape != (len(x),):
        raise ValueError("Expected one binary score per sample")
    return scores


class OneVsRestClassifier(_Classifier, _Estimator):
    """One-vs-the-rest (OvR) multiclass strategy."""
    _params = ("estimator",)

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        x = _array(X)
        y_arr = np.asarray(y)
        self.classes_, codes = self._labels(y_arr)
        self.estimators_ = [
            copy.deepcopy(self.estimator).fit(x, (codes == k).astype(np.intp))
            for k in range(len(self.classes_))
        ]
        self.n_features_in_ = x.shape[1]
        return self

    def predict_proba(self, X):
        x = _array(X)
        probs = np.column_stack([m.predict_proba(x)[:, 1] for m in self.estimators_])
        denom = probs.sum(axis=1, keepdims=True)
        denom[denom == 0] = 1.0
        return probs / denom

    def predict(self, X):
        x = _array(X)
        if hasattr(self.estimators_[0], "predict_proba"):
            scores = np.column_stack([m.predict_proba(x)[:, 1] for m in self.estimators_])
        elif hasattr(self.estimators_[0], "decision_function"):
            scores = np.column_stack([m.decision_function(x) for m in self.estimators_])
        else:
            scores = np.column_stack([m.predict(x) for m in self.estimators_])
        return self.classes_[scores.argmax(axis=1)]


class OneVsOneClassifier(_Classifier, _Estimator):
    """Vote in sorted pair order, with class 1 denoting the larger label.

    Each margin (or positive probability) adds confidence to the larger
    class and subtracts it from the smaller. A bounded correction breaks
    vote ties without overturning a strict lead.
    """
    _params = ("estimator",)

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        x = _array(X)
        classes, codes = self._labels(y)
        if x.ndim != 2 or len(codes) != len(x):
            raise ValueError("Expected a feature matrix and one label per row")
        if len(classes) < 2:
            raise ValueError("OneVsOneClassifier requires at least two classes")
        estimators = []
        for i, j in itertools.combinations(range(len(classes)), 2):
            mask = (codes == i) | (codes == j)
            yb = (codes[mask] == j).astype(np.intp)
            estimators.append(_fresh_estimator(self.estimator).fit(x[mask], yb))
        self.classes_, self.estimators_ = classes, estimators
        self.n_features_in_ = x.shape[1]
        return self

    def decision_function(self, X):
        """Adjusted votes per class, or just the larger class for binary data."""
        if not hasattr(self, "estimators_"):
            raise _not_fitted()
        x = _array(X)
        if x.ndim != 2 or x.shape[1] != self.n_features_in_:
            raise ValueError("Expected a matrix with the fitted feature count")

        def responses():
            for model in self.estimators_:
                labels = np.asarray(model.predict(x))
                if labels.shape != (len(x),) or (labels.dtype.kind not in "biu"
                                                and not np.all((labels == 0) | (labels == 1))):
                    raise ValueError("Expected one binary prediction per sample")
                yield labels.astype(np.uintp, copy=False), _binary_response(model, x)

        scores = _native.pairwise_decisions(len(x), len(self.classes_), responses())
        return scores[:, 0] if scores.shape[1] == 1 else scores

    def predict(self, X):
        scores = self.decision_function(X)
        indices = (scores > .5).astype(np.intp) if scores.ndim == 1 else scores.argmax(axis=1)
        return self.classes_[indices]


class OutputCodeClassifier(_Classifier, _Estimator):
    """(Error-Correcting) Output-Code multiclass strategy."""
    _params = ("estimator", "code_size", "random_state")

    def __init__(self, estimator, *, code_size=1.5, random_state=None):
        self.estimator = estimator
        self.code_size = code_size
        self.random_state = random_state

    def fit(self, X, y):
        x = _array(X)
        y_arr = np.asarray(y)
        self.classes_, codes = self._labels(y_arr)
        n_classes = len(self.classes_)
        n_bits = max(1, int(round(n_classes * float(self.code_size))))
        rng = np.random.default_rng(_seed(self.random_state))
        self.code_book_ = rng.choice([-1.0, 1.0], size=(n_classes, n_bits))
        self.estimators_ = []
        for b in range(n_bits):
            yb = (self.code_book_[codes, b] > 0).astype(np.intp)
            if len(np.unique(yb)) < 2:
                self.estimators_.append(None)
            else:
                self.estimators_.append(copy.deepcopy(self.estimator).fit(x, yb))
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, X):
        x = _array(X)
        preds = np.zeros((len(x), len(self.estimators_)), dtype=np.float64)
        for b, m in enumerate(self.estimators_):
            if m is None:
                preds[:, b] = self.code_book_[0, b]
            elif hasattr(m, "predict_proba"):
                preds[:, b] = 2.0 * m.predict_proba(x)[:, 1] - 1.0
            else:
                preds[:, b] = 2.0 * m.predict(x) - 1.0
        dists = ((preds[:, None, :] - self.code_book_[None, :, :]) ** 2).sum(axis=2)
        return self.classes_[dists.argmin(axis=1)]
