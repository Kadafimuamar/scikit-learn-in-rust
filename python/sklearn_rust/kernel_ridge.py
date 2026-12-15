"""Kernel ridge for dense, CSR and precomputed kernel matrices."""
import numpy as np

from . import _native, metrics
from ._base import _array, _features, _integer, _Estimator, _weight_vector


class KernelRidge(_Estimator):
    """Fit in kernel space and project held-out observations in bounded blocks."""
    _estimator_type = "regressor"
    _sparse_input = True
    _requires_y = True
    _params = ("alpha", "kernel", "gamma", "degree", "coef0")

    def __init__(self, alpha=1., *, kernel="linear", gamma=None, degree=3, coef0=1.):
        self.alpha = alpha
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0

    def fit(self, X, y, sample_weight=None):
        x = X.tocsr() if hasattr(X, "tocsr") else _array(X)
        targets = _array(y)
        alpha = np.atleast_1d(_array(self.alpha))
        if targets.ndim not in (1, 2) or alpha.ndim != 1:
            raise ValueError("Expected vector or matrix targets and scalar or vector alpha")
        single = targets.ndim == 1
        if single:
            targets = targets[:, None]
        # sklearn sends Python floats directly to the solver, including
        # 0.0. Integer zero goes through the all-zero vector check.
        w = (sample_weight if isinstance(sample_weight, float)
             else _weight_vector(sample_weight, len(targets)))
        opts = (self.kernel, self.gamma, _integer(self.degree, "degree", 0), self.coef0)
        model = _native.DualRidge(_features(x), targets, opts, alpha.tolist(), w)
        coef = model.coefficients()
        self.dual_coef_ = coef[:, 0] if single else coef
        self.X_fit_ = x
        return self._store(model, x)

    def predict(self, X):
        y = self._fitted().predict(_features(X))
        return y[:, 0] if self.dual_coef_.ndim == 1 else y

    def score(self, X, y):
        actual, pred = _array(y), self.predict(X)
        if actual.shape != pred.shape:
            raise ValueError("Mismatched target shape")
        if actual.ndim == 1:
            return metrics.r2_score(actual, pred)
        return float(np.mean([metrics.r2_score(a, b) for a, b in zip(actual.T, pred.T)]))
