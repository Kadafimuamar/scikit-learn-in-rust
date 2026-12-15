"""Random linear maps with seeded generation and sparse multiplication in Rust."""
import warnings
import numpy as np

from . import _native
from ._base import _Transformer, _features, _integer, _seed, _unpack


def johnson_lindenstrauss_min_dim(n_samples, *, eps=0.1):
    """Conservative target dimension for a sample count and squared-distance tolerance."""
    return _native.jl_dimension(_integer(n_samples, "n_samples", 1), eps)


class _Projection(_Transformer):
    _params = ("n_components", "eps", "compute_inverse_components", "random_state")
    _sparse = False
    dense_output = True

    def __init__(self, n_components="auto", *, eps=.1, compute_inverse_components=False,
                 random_state=None):
        self.n_components = n_components
        self.eps = eps
        self.compute_inverse_components = compute_inverse_components
        self.random_state = random_state

    def _fit(self, x):
        k = None if self.n_components == "auto" else _integer(self.n_components, "n_components", 1)
        density = None
        if self._sparse and self.density != "auto":
            if self.density is None:
                raise ValueError("Expected a density in (0, 1] or 'auto'")
            density = self.density
        if k is not None and k > x.shape[1]:
            warnings.warn("The projection increases the feature count", UserWarning, stacklevel=3)
        model = _native.RandomAxes(x, k, self.eps, _seed(self.random_state), self._sparse, density)
        if self.compute_inverse_components:
            self.inverse_components_ = model.inverse_components()
        else:
            self.__dict__.pop("inverse_components_", None)
        self.n_components_, density = model.dimensions()
        if self._sparse:
            self.density_ = density
        return self._store(model, x)

    @property
    def components_(self):
        if not hasattr(self, "_model"):
            raise AttributeError("Call fit before reading components_")
        return _unpack(self._model.components())

    def fit(self, X, y=None):
        return self._fit(_features(X))

    def fit_transform(self, X, y=None):
        x = _features(X)
        self._fit(x)
        return _unpack(self._model.transform(x, self.dense_output))

    def transform(self, X):
        return _unpack(self._fitted().transform(_features(X), self.dense_output))

    def inverse_transform(self, X):
        return self._fitted().inverse_transform(_features(X))

    def get_feature_names_out(self, input_features=None):
        self._fitted()
        if input_features is not None and len(input_features) != self.n_features_in_:
            raise ValueError("Expected one name per feature")
        prefix = type(self).__name__.lower()
        return np.asarray([f"{prefix}{i}" for i in range(self.n_components_)], dtype=object)


class GaussianRandomProjection(_Projection):
    """Reduce feature count using Gaussian axes scaled by the target dimension."""
    _sparse_input = True


class SparseRandomProjection(_Projection):
    """Signed sparse random map. CSR inputs retain sparse output for density < 1."""
    _sparse_input = True
    _params = _Projection._params + ("density", "dense_output")
    _sparse = True

    def __init__(self, n_components="auto", *, density="auto", eps=.1, dense_output=False,
                 compute_inverse_components=False, random_state=None):
        super().__init__(n_components, eps=eps, compute_inverse_components=compute_inverse_components,
                         random_state=random_state)
        self.density, self.dense_output = density, dense_output
