"""Paired latent projections. Rust owns the fitted factors and copies inputs on entry."""
from functools import cached_property

import numpy as np

from . import _native
from ._base import _array, _Estimator, _integer


def _block(a, *, vector=False):
    a = _array(a)
    if vector and a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2:
        raise ValueError("Expected a matrix" + (" or target vector" if vector else ""))
    return a


class _Paired(_Estimator):
    def fit(self, X, y):
        x, target = _block(X), _array(y)
        settings = (_integer(self.n_components, "n_components", 1), self.scale,
                    _integer(getattr(self, "max_iter", 500), "max_iter", 1),
                    getattr(self, "tol", 1e-6))
        m = _native.Paired(x, _block(target, vector=True), self._kind, settings,
                           getattr(self, "algorithm", "nipals"))
        self.__dict__.update(m.attributes())
        if self._kind != "svd":
            self.intercept_ = self._y_mean
            self._predict_1d = target.ndim == 1
            for name in ("coef_", "x_scores_", "y_scores_"):
                self.__dict__.pop(name, None)
        return self._store(m, x)

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X, y)

    def transform(self, X, y=None, copy=True):
        m = self._fitted()
        z = m.transform(_block(X), False)
        return z if y is None else (z, m.transform(_block(y, vector=True), True))

    def get_feature_names_out(self, input_features=None):
        self._fitted()
        if input_features is not None and len(input_features) != self.n_features_in_:
            raise ValueError("Expected one name per input feature")
        prefix = type(self).__name__.lower()
        return np.asarray([f"{prefix}{i}" for i in range(self.x_weights_.shape[1])], dtype=object)


class PLSSVD(_Paired):
    """Find paired axes with a single cross-product SVD."""
    _kind = "svd"
    _params = ("n_components", "scale", "copy")

    def __init__(self, n_components=2, *, scale=True, copy=True):
        self.n_components, self.scale, self.copy = n_components, scale, copy


class _Deflated(_Paired):
    _estimator_type = "regressor"
    _params = ("n_components", "scale", "max_iter", "tol", "copy")

    def __init__(self, n_components=2, *, scale=True, max_iter=500, tol=1e-6, copy=True):
        self.n_components, self.scale, self.copy = n_components, scale, copy
        self.max_iter, self.tol = max_iter, tol

    @cached_property
    def coef_(self):
        """Materialize targets × features only when requested."""
        return self._fitted().coefficients()

    def inverse_transform(self, X, y=None):
        m = self._fitted()
        x = m.inverse(_block(X), False)
        return x if y is None else (x, m.inverse(_block(y), True))

    def predict(self, X, copy=True):
        pred = self._fitted().predict(_block(X))
        return pred.ravel() if self._predict_1d else pred

    def score(self, X, y):
        return self._fitted().score(_block(X), _block(y, vector=True))


class PLSRegression(_Deflated):
    """Partial least squares with predictor-score deflation of both blocks."""
    _kind = "regression"

    @cached_property
    def x_scores_(self):
        return self._fitted().scores(False)

    @cached_property
    def y_scores_(self):
        return self._fitted().scores(True)


class CCA(_Deflated):
    """Mode-B canonical correlation analysis."""
    _kind = "cca"


class PLSCanonical(_Deflated):
    """Canonical partial least squares with power iteration or SVD."""
    _kind = "canonical"
    _params = _Deflated._params + ("algorithm",)

    def __init__(self, n_components=2, *, scale=True, algorithm="nipals",
                 max_iter=500, tol=1e-6, copy=True):
        super().__init__(n_components, scale=scale, max_iter=max_iter, tol=tol, copy=copy)
        self.algorithm = algorithm
