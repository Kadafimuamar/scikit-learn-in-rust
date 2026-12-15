"""Probability calibration with isotonic regression or Platt scaling."""
import numpy as np

from . import _native
from ._base import _array, _Classifier, _Estimator, _fresh_estimator, _not_fitted
from .linear_model import LogisticRegression
from .model_selection import _cv_splits, _row_indices


def _responses(model, x, classes):
    # scikit-learn 1.10 prefers probabilities. The native calibration map
    # converts them to clipped log-odds only for sigmoid calibration.
    probabilities = hasattr(model, "predict_proba")
    scores = _array(model.predict_proba(x) if probabilities else model.decision_function(x))
    if scores.ndim == 1:
        scores = scores[:, None]
    if scores.ndim != 2 or len(scores) != len(x):
        raise ValueError("Expected one row of classifier responses per sample")
    labels = np.asarray(model.classes_)
    if not np.array_equal(labels, classes):
        order = np.argsort(labels)
        if not np.array_equal(labels[order], classes):
            raise ValueError("Expected the fitted classifier to expose every class")
        if len(classes) == 2 and scores.shape[1] == 1:
            scores = 1. - scores if probabilities else -scores
        elif scores.shape[1] == len(classes):
            scores = scores[:, order]
    return scores, probabilities


def _holdout(train, test, n):
    train, test = (_row_indices(rows, n).view(np.intp) for rows in (train, test))
    rows = np.concatenate((train, test))
    if rows.min() < 0 or rows.max() >= n or np.bincount(rows).max() > 1:
        raise ValueError("Calibration needs disjoint, unique, in-range training and validation rows")
    return train, test


class CalibratedClassifierCV(_Classifier, _Estimator):
    """Average classifiers calibrated on their own held-out responses.

    Sigmoid calibration fits Platt's class-count-smoothed targets. Isotonic
    calibration fits a nondecreasing curve. The default base is logistic
    regression; a supplied classifier must expose probabilities or margins.
    """
    _params = ("estimator", "method", "cv")

    def __init__(self, estimator=None, *, method="sigmoid", cv=None):
        self.estimator = estimator
        self.method = method
        self.cv = cv

    def fit(self, X, y, *, groups=None):
        x = _array(X)
        y_arr = np.asarray(y)
        classes, codes = self._labels(y_arr)
        if x.ndim != 2 or len(x) != len(codes) or len(classes) < 2:
            raise ValueError("Expected aligned features and at least two classes")
        base = LogisticRegression() if self.estimator is None else self.estimator
        splits = _cv_splits(self.cv, x, y_arr, classifier=True, groups=groups)
        if not splits:
            raise ValueError("Expected at least one calibration split")
        calibrated = []
        class_ids = list(range(len(classes)))
        for train, test in splits:
            train, test = _holdout(train, test, len(x))
            if not np.bincount(codes[train].view(np.intp), minlength=len(classes)).all():
                raise ValueError("Each training fold must contain every class")
            model = _fresh_estimator(base).fit(x[train], y_arr[train])
            scores, probabilities = _responses(model, x[test], classes)
            calibration = _native.CalibrationMap(scores, codes[test], class_ids, self.method, probabilities)
            calibrated.append((model, calibration))
        self.classes_, self.calibrated_classifiers_ = classes, calibrated
        self.n_features_in_ = x.shape[1]
        return self

    def predict_proba(self, X):
        if not hasattr(self, "calibrated_classifiers_"):
            raise _not_fitted()
        x = _array(X)
        if x.ndim != 2 or x.shape[1] != self.n_features_in_:
            raise ValueError("Expected the training feature count")
        probs = np.zeros((len(x), len(self.classes_)), dtype=np.float64)
        for model, calibration in self.calibrated_classifiers_:
            scores, _ = _responses(model, x, self.classes_)
            probs += calibration.predict_proba(scores)
        probs /= len(self.calibrated_classifiers_)
        return probs

    def predict(self, X):
        best = self.predict_proba(X).argmax(axis=1)
        return self.classes_[best]
