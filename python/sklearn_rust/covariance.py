"""Covariance, precision and Gaussian likelihoods. Distances are squared."""
import warnings
import numpy as np

from . import _native
from ._base import _Estimator, _array, _integer


class _Covariance(_Estimator):
    store_precision = True

    def _store(self, model, x):
        self.location_ = model.location()
        self.covariance_ = model.covariance()
        self.precision_ = model.precision() if self.store_precision else None
        return super()._store(model, x)

    def get_precision(self):
        model = self._fitted()
        return model.precision() if self.precision_ is None else self.precision_

    def mahalanobis(self, X):
        """Squared Mahalanobis distances from the training location."""
        return self._fitted().mahalanobis(_array(X))

    def score(self, X, y=None):
        """Mean Gaussian log-likelihood, or -inf for a singular covariance."""
        return self._fitted().score(_array(X))

    def error_norm(self, comp_cov, norm="frobenius", scaling=True, squared=True):
        if norm not in ("frobenius", "spectral"):
            raise NotImplementedError("Expected a Frobenius or spectral norm")
        return self._fitted().error_norm(_array(comp_cov), norm, scaling, squared)


class EmpiricalCovariance(_Covariance):
    """Maximum likelihood covariance. partial_fit merges batch statistics."""
    _params = ("store_precision", "assume_centered")
    _method = "fixed"
    shrinkage = 0.
    block_size = 4096

    def __init__(self, *, store_precision=True, assume_centered=False):
        self.store_precision = store_precision
        self.assume_centered = assume_centered

    def _update(self, X, previous):
        x = _array(X)
        block = _integer(self.block_size, "block_size", 1)
        stats = _native.Moments(x, self.assume_centered, block, previous)
        model = stats.estimate(self._method, self.shrinkage, self.store_precision)
        if self._method != "fixed":
            self.shrinkage_ = model.shrinkage()
        self._stats = stats
        self.n_samples_seen_ = stats.count()
        return self._store(model, x)

    def fit(self, X, y=None):
        return self._update(X, None)

    def partial_fit(self, X, y=None):
        return self._update(X, getattr(self, "_stats", None))


class ShrunkCovariance(EmpiricalCovariance):
    """Move the empirical covariance toward the average variance times I."""
    _params = EmpiricalCovariance._params + ("shrinkage",)

    def __init__(self, *, store_precision=True, assume_centered=False, shrinkage=.1):
        super().__init__(store_precision=store_precision, assume_centered=assume_centered)
        self.shrinkage = shrinkage


class LedoitWolf(EmpiricalCovariance):
    """Estimate shrinkage from centered fourth moments. block_size limits rows."""
    _params = EmpiricalCovariance._params + ("block_size",)
    _method = "lw"

    def __init__(self, *, store_precision=True, assume_centered=False, block_size=1000):
        super().__init__(store_precision=store_precision, assume_centered=assume_centered)
        self.block_size = block_size


class OAS(EmpiricalCovariance):
    """Oracle approximating shrinkage for Gaussian observations."""
    _method = "oas"


class MinCovDet(_Covariance):
    """Fast minimum covariance determinant with Gaussian consistency corrections."""
    _params = ("store_precision", "assume_centered", "support_fraction", "random_state")
    contamination = None

    def __init__(self, *, store_precision=True, assume_centered=False, support_fraction=None,
                 random_state=None):
        self.store_precision = store_precision
        self.assume_centered = assume_centered
        self.support_fraction = support_fraction
        self.random_state = random_state

    def fit(self, X, y=None):
        x = _array(X)
        seed = (np.random.randint(2**32) if self.random_state is None
                else _integer(self.random_state, "random_state", 0))
        if seed >= 2**32:
            raise ValueError("Expected a 32-bit random seed")
        settings = (self.assume_centered, self.store_precision, seed)
        (model, self.raw_location_, self.raw_covariance_, self.raw_support_,
         self.support_, self.dist_, offset) = _native.Covariance.robust(
            x, settings, self.support_fraction, self.contamination)
        if offset is not None:
            self.offset_ = offset
        return self._store(model, x)


class EllipticEnvelope(MinCovDet):
    """Flag outliers by thresholding robust squared Mahalanobis distances."""
    _estimator_type = "outlier_detector"
    _params = MinCovDet._params + ("contamination",)

    def __init__(self, *, store_precision=True, assume_centered=False, support_fraction=None,
                 contamination=.1, random_state=None):
        super().__init__(store_precision=store_precision, assume_centered=assume_centered,
                         support_fraction=support_fraction, random_state=random_state)
        self.contamination = contamination

    def fit(self, X, y=None):
        if self.contamination is None:
            raise ValueError("Expected contamination in (0, 0.5]")
        return super().fit(X, y)

    def score_samples(self, X):
        return -self.mahalanobis(X)

    def decision_function(self, X):
        return self.score_samples(X) - self.offset_

    def predict(self, X):
        return np.where(self.decision_function(X) < 0., -1, 1)

    def fit_predict(self, X, y=None):
        self.fit(X, y)
        return np.where(-self.dist_ < self.offset_, -1, 1)

    def score(self, X, y, sample_weight=None):
        labels = self.predict(X)
        if labels.shape != np.shape(y):
            raise ValueError("Expected one outlier label per row")
        return float(np.average(labels == y, weights=sample_weight))


class _Graphical(_Covariance):
    _params = ("mode", "tol", "enet_tol", "max_iter", "assume_centered")

    def __init__(self, mode, tol, enet_tol, max_iter, assume_centered):
        self.mode = mode
        self.tol = tol
        self.enet_tol = enet_tol
        self.max_iter = max_iter
        self.assume_centered = assume_centered

    def _options(self):
        if self.mode != "cd":
            raise ValueError("Expected mode='cd' for coordinate descent")
        return self.tol, self.enet_tol, _integer(self.max_iter, "max_iter", 1), self.assume_centered

    def _finish(self, result, x):
        model, self.costs_, self.n_iter_, self.converged_ = result
        if not self.converged_:
            warnings.warn("Graphical lasso did not converge; inspect costs_ for the dual gap",
                          stacklevel=3)
        return self._store(model, x)


class GraphicalLasso(_Graphical):
    """Sparse inverse covariance by block coordinate descent."""
    _params = _Graphical._params + ("alpha", "covariance")

    def __init__(self, alpha=.01, *, mode="cd", covariance=None, tol=1e-4, enet_tol=1e-4,
                 max_iter=100, assume_centered=False):
        super().__init__(mode, tol, enet_tol, max_iter, assume_centered)
        self.alpha = alpha
        self.covariance = covariance

    def fit(self, X, y=None):
        x = _array(X)
        if self.covariance not in (None, "precomputed"):
            raise ValueError("Expected covariance=None or 'precomputed'")
        result = _native.Covariance.graphical(x, self.alpha, self.covariance is not None,
                                              self._options())
        return self._finish(result, x)


class GraphicalLassoCV(_Graphical):
    """Select a penalty by K-fold likelihood on a fixed or refined grid."""
    _params = _Graphical._params + ("alphas", "n_refinements", "cv")

    def __init__(self, *, alphas=4, n_refinements=4, cv=None, tol=1e-4, enet_tol=1e-4,
                 max_iter=100, mode="cd", assume_centered=False):
        super().__init__(mode, tol, enet_tol, max_iter, assume_centered)
        self.alphas = alphas
        self.n_refinements = n_refinements
        self.cv = cv

    def fit(self, X, y=None):
        x = _array(X)
        cv = 5 if self.cv is None else _integer(self.cv, "cv", 2)
        rounds = _integer(self.n_refinements, "n_refinements", 1)
        if np.isscalar(self.alphas):
            count, fixed = _integer(self.alphas, "alphas", 2), None
        else:
            count, fixed = 0, list(self.alphas)
        result, self.alpha_, alphas, scores = _native.Covariance.graphical_cv(
            x, self._options(), cv, count, rounds, fixed)
        with np.errstate(invalid="ignore"):
            self.cv_results_ = {"alphas": alphas, "mean_test_score": scores.mean(axis=1),
                                "std_test_score": scores.std(axis=1)}
        for i in range(cv):
            self.cv_results_[f"split{i}_test_score"] = scores[:, i]
        return self._finish(result, x)
