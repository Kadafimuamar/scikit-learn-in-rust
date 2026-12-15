"""Probability calibration with isotonic regression or Platt scaling."""
import copy
import numpy as np

from ._base import _array, _Classifier, _Estimator
from .isotonic import IsotonicRegression
from .linear_model import LogisticRegression
from .model_selection import _cv_splits


class CalibratedClassifierCV(_Classifier, _Estimator):
    """Probability calibration with isotonic regression or logistic regression."""
    _params = ("estimator", "method", "cv")

    def __init__(self, estimator=None, *, method="sigmoid", cv=None):
        self.estimator = estimator
        self.method = method
        self.cv = cv

    def fit(self, X, y, *, groups=None):
        x = _array(X)
        y_arr = np.asarray(y)
        classes, codes = self._labels(y_arr)
        base = LogisticRegression() if self.estimator is None else self.estimator
        splits = _cv_splits(self.cv, x, y_arr, classifier=True, groups=groups)
        calibrated = []
        for train, test in splits:
            m = copy.deepcopy(base).fit(x[train], y_arr[train])
            scores = m.predict_proba(x[test]) if hasattr(m, "predict_proba") else m.decision_function(x[test])
            if scores.ndim == 1:
                scores = np.column_stack([-scores, scores])
            calibrators = []
            for k in range(len(classes)):
                yk = (codes[test] == k).astype(np.float64)
                if self.method == "isotonic":
                    cal = IsotonicRegression(out_of_bounds="clip").fit(scores[:, k], yk)
                elif self.method == "sigmoid":
                    cal = LogisticRegression().fit(scores[:, k:k + 1], yk.astype(np.intp))
                else:
                    raise ValueError("method must be 'sigmoid' or 'isotonic'")
                calibrators.append(cal)
            calibrated.append((m, calibrators))
        self.classes_, self.calibrated_classifiers_ = classes, calibrated
        self.n_features_in_ = x.shape[1]
        return self

    def predict_proba(self, X):
        x = _array(X)
        probs = np.zeros((len(x), len(self.classes_)), dtype=np.float64)
        for m, calibrators in self.calibrated_classifiers_:
            scores = m.predict_proba(x) if hasattr(m, "predict_proba") else m.decision_function(x)
            if scores.ndim == 1:
                scores = np.column_stack([-scores, scores])
            fold_p = np.zeros_like(probs)
            for k, cal in enumerate(calibrators):
                if self.method == "isotonic":
                    fold_p[:, k] = cal.predict(scores[:, k])
                else:
                    fold_p[:, k] = cal.predict_proba(scores[:, k:k + 1])[:, 1]
            row_sum = fold_p.sum(axis=1, keepdims=True)
            row_sum[row_sum == 0] = 1.0
            probs += fold_p / row_sum
        return probs / len(self.calibrated_classifiers_)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
