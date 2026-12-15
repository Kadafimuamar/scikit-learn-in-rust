"""Support Vector Machines with native and FerroLearn pair solvers."""
import warnings

import numpy as np

from . import _native
from ._base import _array, _Classifier, _Estimator, _integer, _Regressor, _require_full


def _gamma_args(gamma):
    if isinstance(gamma, str):
        return None, gamma
    return float(gamma), "scale"


def _one_vs_one_coef(dual_coef, n_support, support_vectors):
    """Reconstruct one-vs-one linear coefficients in (0v1, 0v2, ..., 1v2, ...) order."""
    n_classes = len(n_support)
    if n_classes <= 2:
        return dual_coef @ support_vectors
    starts = np.concatenate(([0], np.cumsum(n_support)[:-1]))
    ends = np.cumsum(n_support)
    rows = []
    for i in range(n_classes):
        for j in range(i + 1, n_classes):
            w = (
                dual_coef[j - 1, starts[i]:ends[i]] @ support_vectors[starts[i]:ends[i]]
                + dual_coef[i, starts[j]:ends[j]] @ support_vectors[starts[j]:ends[j]]
            )
            rows.append(w)
    return np.vstack(rows)


class _KernelSvm(_Estimator):
    _params = ("C", "kernel", "degree", "gamma", "coef0", "shrinking", "tol", "max_iter")

    def _max_iter(self):
        return 0 if self.max_iter < 0 else _integer(self.max_iter, "max_iter", 0)


class SVC(_Classifier, _KernelSvm):
    """C-Support Vector Classification."""
    _params = _KernelSvm._params + ("probability", "decision_function_shape", "break_ties")

    def __init__(self, *, C=1.0, kernel="rbf", degree=3, gamma="scale", coef0=0.0,
                 shrinking=True, probability=False, tol=1e-3, max_iter=-1,
                 decision_function_shape="ovr", break_ties=False):
        self.C, self.kernel, self.degree, self.gamma, self.coef0 = C, kernel, degree, gamma, coef0
        self.shrinking, self.probability, self.tol, self.max_iter = shrinking, probability, tol, max_iter
        self.decision_function_shape, self.break_ties = decision_function_shape, break_ties

    def fit(self, X, y):
        _require_full("SVC")
        if self.kernel == "sigmoid" and self.max_iter <= 0:
            raise ValueError(
                "SVC(kernel='sigmoid') requires a positive max_iter "
                "(upstream solver can stall with max_iter <= 0)"
            )
        x = _array(X)
        classes, codes = self._labels(y)
        g_val, g_mode = _gamma_args(self.gamma)
        model = _native.FerroSvc(
            x, codes, self.kernel, float(self.C), _integer(self.degree, "degree", 1),
            g_val, g_mode, float(self.coef0), bool(self.shrinking), bool(self.probability),
            float(self.tol), self._max_iter(), self.decision_function_shape, bool(self.break_ties),
        )
        self.classes_ = classes
        self.support_ = model.support()
        self.support_vectors_ = model.support_vectors()
        self.dual_coef_ = model.dual_coef()
        self.intercept_ = model.intercept()
        self.n_support_ = model.n_support()
        return self._store(model, x)

    @property
    def coef_(self):
        if self.kernel != "linear":
            raise AttributeError("coef_ is only available when using a linear kernel")
        self._fitted()
        return _one_vs_one_coef(self.dual_coef_, self.n_support_, self.support_vectors_)

    def _predict_proba(self, X):
        return self._fitted().predict_proba(_array(X))

    @property
    def predict_proba(self):
        if not self.probability:
            raise AttributeError("predict_proba is not available when probability=False")
        return self._predict_proba

    def decision_function(self, X):
        return self._fitted().decision_function(_array(X))


class SVR(_Regressor, _KernelSvm):
    """Epsilon-Support Vector Regression."""
    _params = _KernelSvm._params + ("epsilon",)

    def __init__(self, *, kernel="rbf", degree=3, gamma="scale", coef0=0.0, tol=1e-3,
                 C=1.0, epsilon=0.1, shrinking=True, max_iter=-1):
        self.kernel, self.degree, self.gamma, self.coef0 = kernel, degree, gamma, coef0
        self.tol, self.C, self.epsilon, self.shrinking, self.max_iter = tol, C, epsilon, shrinking, max_iter

    def fit(self, X, y):
        _require_full("SVR")
        if self.kernel in ("linear", "poly") and self.max_iter <= 0:
            raise ValueError(
                f"SVR(kernel={self.kernel!r}) requires a positive max_iter "
                "(upstream solver does not converge with max_iter <= 0)"
            )
        x = _array(X)
        g_val, g_mode = _gamma_args(self.gamma)
        model = _native.FerroSvr(
            x, _array(y), self.kernel, float(self.C), float(self.epsilon),
            _integer(self.degree, "degree", 1), g_val, g_mode, float(self.coef0),
            bool(self.shrinking), float(self.tol), self._max_iter(),
        )
        return self._store(model, x)


class LinearSVC(_Classifier, _Estimator):
    """Linear Support Vector Classification."""
    _params = ("penalty", "loss", "tol", "C", "fit_intercept", "intercept_scaling", "max_iter")

    def __init__(self, *, penalty="l2", loss="squared_hinge", tol=1e-4, C=1.0,
                 fit_intercept=True, intercept_scaling=1.0, max_iter=1000):
        self.penalty, self.loss, self.tol, self.C = penalty, loss, tol, C
        self.fit_intercept, self.intercept_scaling, self.max_iter = fit_intercept, intercept_scaling, max_iter

    def fit(self, X, y):
        _require_full("LinearSVC")
        x = _array(X)
        classes, codes = self._labels(y)
        model = _native.FerroLinearSvc(
            x, codes, float(self.C), self.loss, self.penalty,
            bool(self.fit_intercept), float(self.intercept_scaling),
            float(self.tol), _integer(self.max_iter, "max_iter", 1),
        )
        self.classes_ = classes
        self.coef_ = model.coef()
        self.intercept_ = model.intercept()
        return self._store(model, x)

    def decision_function(self, X):
        return self._fitted().decision_function(_array(X))


class LinearSVR(_Regressor, _Estimator):
    """Linear Support Vector Regression."""
    _params = ("epsilon", "tol", "C", "loss", "fit_intercept", "intercept_scaling", "max_iter")

    def __init__(self, *, epsilon=0.0, tol=1e-4, C=1.0, loss="epsilon_insensitive",
                 fit_intercept=True, intercept_scaling=1.0, max_iter=1000):
        self.epsilon, self.tol, self.C, self.loss = epsilon, tol, C, loss
        self.fit_intercept, self.intercept_scaling, self.max_iter = fit_intercept, intercept_scaling, max_iter

    def fit(self, X, y):
        _require_full("LinearSVR")
        x = _array(X)
        model = _native.FerroLinearSvr(
            x, _array(y), float(self.C), float(self.epsilon), self.loss,
            bool(self.fit_intercept), float(self.intercept_scaling),
            float(self.tol), _integer(self.max_iter, "max_iter", 1),
        )
        self.coef_ = model.coef()
        self.intercept_ = model.intercept()
        return self._store(model, x)


class NuSVC(_Classifier, _KernelSvm):
    """Nu-Support Vector Classification."""
    _params = ("nu", "kernel", "degree", "gamma", "coef0", "probability", "tol", "max_iter")

    def __init__(self, *, nu=0.5, kernel="rbf", degree=3, gamma="scale", coef0=0.0,
                 probability=False, tol=1e-3, max_iter=-1):
        self.nu, self.kernel, self.degree, self.gamma, self.coef0 = nu, kernel, degree, gamma, coef0
        self.probability, self.tol, self.max_iter = probability, tol, max_iter

    def fit(self, X, y):
        _require_full("NuSVC")
        x = _array(X)
        classes, codes = self._labels(y)
        g_val, g_mode = _gamma_args(self.gamma)
        model = _native.FerroNuSvc(
            x, codes, self.kernel, float(self.nu), _integer(self.degree, "degree", 1),
            g_val, g_mode, float(self.coef0), bool(self.probability),
            float(self.tol), self._max_iter(),
        )
        self.classes_ = classes
        self.support_ = model.support()
        self.support_vectors_ = model.support_vectors()
        self.dual_coef_ = model.dual_coef()
        self.intercept_ = model.intercept()
        self.n_support_ = model.n_support()
        return self._store(model, x)

    @property
    def coef_(self):
        if self.kernel != "linear":
            raise AttributeError("coef_ is only available when using a linear kernel")
        self._fitted()
        return _one_vs_one_coef(self.dual_coef_, self.n_support_, self.support_vectors_)

    def _predict_proba(self, X):
        return self._fitted().predict_proba(_array(X))

    @property
    def predict_proba(self):
        if not self.probability:
            raise AttributeError("predict_proba is not available when probability=False")
        return self._predict_proba

    def decision_function(self, X):
        return self._fitted().decision_function(_array(X))


class NuSVR(_Regressor, _KernelSvm):
    """Nu-Support Vector Regression."""
    _params = ("nu", "C", "kernel", "degree", "gamma", "coef0", "tol", "max_iter")

    def __init__(self, *, nu=0.5, C=1.0, kernel="rbf", degree=3, gamma="scale", coef0=0.0,
                 tol=1e-3, max_iter=-1):
        self.nu, self.C, self.kernel, self.degree = nu, C, kernel, degree
        self.gamma, self.coef0, self.tol, self.max_iter = gamma, coef0, tol, max_iter

    def fit(self, X, y):
        _require_full("NuSVR")
        if self.kernel in ("linear", "poly") and self.max_iter <= 0:
            raise ValueError(
                f"NuSVR(kernel={self.kernel!r}) requires a positive max_iter "
                "(upstream solver does not converge with max_iter <= 0)"
            )
        x = _array(X)
        g_val, g_mode = _gamma_args(self.gamma)
        model = _native.FerroNuSvr(
            x, _array(y), self.kernel, float(self.nu), float(self.C),
            _integer(self.degree, "degree", 1), g_val, g_mode, float(self.coef0),
            float(self.tol), self._max_iter(),
        )
        return self._store(model, x)


class OneClassSVM(_KernelSvm):
    """Unsupervised Outlier Detection with Support Vector Machines."""
    _estimator_type = "outlier_detector"
    _params = ("kernel", "degree", "gamma", "coef0", "tol", "nu", "shrinking", "max_iter")

    def __init__(self, *, kernel="rbf", degree=3, gamma="scale", coef0=0.0, tol=1e-3,
                 nu=0.5, shrinking=True, max_iter=-1):
        self.kernel, self.degree, self.gamma, self.coef0 = kernel, degree, gamma, coef0
        self.tol, self.nu, self.shrinking, self.max_iter = tol, nu, shrinking, max_iter

    def fit(self, X, y=None):
        _require_full("OneClassSVM")
        x = _array(X)
        g_val, g_mode = _gamma_args(self.gamma)
        model = _native.FerroOneClassSvm(
            x, self.kernel, float(self.nu), _integer(self.degree, "degree", 1),
            g_val, g_mode, float(self.coef0), float(self.tol),
            _integer(self.max_iter, "max_iter", -1), bool(self.shrinking),
        )
        status = model.status()
        if status is not None:
            iterations, converged = status
            limited = not converged or iterations == self.max_iter
            if limited:
                warnings.warn(f"Solver terminated early (max_iter={self.max_iter})",
                              RuntimeWarning, stacklevel=2)
            self.n_iter_, self.fit_status_ = iterations, int(limited)
        else:
            self.__dict__.pop("n_iter_", None)
            self.__dict__.pop("fit_status_", None)
        self.support_ = model.support()
        self.support_vectors_ = x[self.support_]
        self.n_support_ = np.array([len(self.support_)], dtype=np.int32)
        self.dual_coef_ = model.dual_coef()
        self.offset_ = np.array([model.offset()])
        self.intercept_ = -self.offset_
        return self._store(model, x)

    def predict(self, X):
        return self._fitted().predict(_array(X))

    def decision_function(self, X):
        return self._fitted().decision_function(_array(X))

    def score_samples(self, X):
        return self.decision_function(X) + self.offset_
