"""Reproducible kernel approximations for dense and CSR observations."""
import warnings
import numpy as np
from . import _native
from ._base import _Transformer, _features, _integer, _seed, _unpack


class _Map(_Transformer):
    def fit(self, X, y=None):
        if not hasattr(X, "shape"):
            X = np.asarray(X)
        model = self._fit_map(_features(X))
        self.__dict__.update(model.attributes())
        return self._store(model, X)

    def transform(self, X):
        model = self._fitted()
        x = X if hasattr(X, "shape") else np.asarray(X)
        if x.ndim != 2 or x.shape[1] != self.n_features_in_:
            raise ValueError("Expected a matrix with matching feature count")
        return model.transform(_features(x))

    def get_feature_names_out(self, input_features=None):
        self._fitted()
        n = getattr(self, "_n_features_out", getattr(self, "n_components", self.n_features_in_))
        prefix = type(self).__name__.lower()
        return np.asarray([f"{prefix}{i}" for i in range(n)], dtype=object)


class Nystroem(_Map):
    """Learn a low-rank kernel map from a seeded sample of landmark rows."""
    _sparse_input = True
    _params = ("kernel", "gamma", "coef0", "degree", "n_components", "random_state")

    def __init__(self, kernel="rbf", *, gamma=None, coef0=None, degree=None,
                 n_components=100, random_state=None):
        self.kernel = kernel
        self.gamma = gamma
        self.coef0 = coef0
        self.degree = degree
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X, y=None):
        x = X.tocsr() if hasattr(X, "tocsr") else np.asarray(X, dtype=np.float64)
        super().fit(x)
        self.component_indices_ = self.component_indices_.view(np.intp)
        self.components_ = x[self.component_indices_]
        self._n_features_out = len(self.component_indices_)
        if self._n_features_out < self.n_components:
            warnings.warn("n_components exceeds training size; using all rows", stacklevel=2)
        return self

    def _fit_map(self, x):
        m = _integer(self.n_components, "n_components", 1)
        degree = 3 if self.degree is None else _integer(self.degree, "degree", 0)
        opts = (self.kernel, self.gamma, degree, 1. if self.coef0 is None else self.coef0)
        return _native.FeatureMap.landmarks(x, m, _seed(self.random_state), opts)


class RBFSampler(_Map):
    """Random Fourier features for exp(-gamma * squared_distance)."""
    _sparse_input = True
    _params = ("gamma", "n_components", "random_state")

    def __init__(self, *, gamma=1., n_components=100, random_state=None):
        self.gamma = gamma
        self.n_components = n_components
        self.random_state = random_state

    def _fit_map(self, x):
        m = _integer(self.n_components, "n_components", 1)
        if self.gamma is None or (isinstance(self.gamma, str) and self.gamma != "scale"):
            raise ValueError("Expected gamma='scale' or nonnegative gamma")
        gamma = None if self.gamma == "scale" else self.gamma
        return _native.FeatureMap.sample(x, m, _seed(self.random_state), gamma, None)


class SkewedChi2Sampler(_Map):
    """Random Fourier features in log(X + skewedness) coordinates."""
    _params = ("skewedness", "n_components", "random_state")

    def __init__(self, *, skewedness=1., n_components=100, random_state=None):
        self.skewedness = skewedness
        self.n_components = n_components
        self.random_state = random_state

    def _fit_map(self, x):
        m = _integer(self.n_components, "n_components", 1)
        if self.skewedness is None:
            raise ValueError("Expected a numeric skewedness")
        return _native.FeatureMap.sample(x, m, _seed(self.random_state), None, self.skewedness)


class PolynomialCountSketch(_Map):
    """Approximate a polynomial kernel by FFT convolution of signed hashes."""
    _sparse_input = True
    _params = ("gamma", "degree", "coef0", "n_components", "random_state")

    def __init__(self, *, gamma=1., degree=2, coef0=0., n_components=100, random_state=None):
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.n_components = n_components
        self.random_state = random_state

    def _fit_map(self, x):
        m = _integer(self.n_components, "n_components", 1)
        d = _integer(self.degree, "degree", 1)
        return _native.FeatureMap.polynomial(x, m, _seed(self.random_state), d, self.gamma, self.coef0)


class AdditiveChi2Sampler(_Map):
    """Map each nonnegative coordinate to square-root and sinusoidal bands."""
    _sparse_input = True
    _params = ("sample_steps", "sample_interval")

    def __init__(self, *, sample_steps=2, sample_interval=None):
        self.sample_steps = sample_steps
        self.sample_interval = sample_interval

    def _fit_map(self, x):
        steps = _integer(self.sample_steps, "sample_steps", 1)
        interval = self.sample_interval
        if interval is None:
            if steps > 3:
                raise ValueError("Provide sample_interval when sample_steps exceeds three")
            interval = (0.8, 0.5, 0.4)[steps-1]
        return _native.FeatureMap.histogram(x, steps, interval)

    def transform(self, X):
        if not hasattr(self, "_model"):
            self.fit(X)
        return _unpack(super().transform(X))

    def get_feature_names_out(self, input_features=None):
        self._fitted()
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        if len(input_features) != self.n_features_in_:
            raise ValueError("Expected one name per feature")
        bands = ["sqrt"] + [f"{f}{i}" for i in range(1, self.sample_steps) for f in ("cos", "sin")]
        return np.asarray([f"additivechi2sampler_{x}_{b}" for b in bands for x in input_features],
                          dtype=object)


class KernelCenterer(_Map):
    """Center training and test Gram matrices using the training mean."""

    def _fit_map(self, x):
        return _native.FeatureMap.center(x)
