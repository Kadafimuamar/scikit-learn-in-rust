"""Exact Euclidean neighborhoods. Only the graph methods require SciPy."""
import warnings
import numpy as np

from . import _native
from ._base import _array, _Classifier, _Estimator, _integer, _Regressor, _seed, _Transformer


def _rows(values, ptr):
    result = np.empty(len(ptr) - 1, dtype=object)
    result[:] = np.split(values, ptr[1:-1])
    return result


class _Neighbors(_Estimator):
    def _store(self, model, x):
        self.n_samples_fit_ = len(x)
        self.effective_metric_ = "euclidean"
        return super()._store(model, x)

    def _query(self, X, *, k=None, radius=None, sort=True):
        x = None if X is None else _array(X)
        d, j, ptr = self._fitted().query(x, k, radius, sort)
        return d, j.view(np.intp), ptr.view(np.intp)

    def _graph(self, X, mode, **kwargs):
        from scipy.sparse import csr_matrix
        if mode not in ("connectivity", "distance"):
            raise ValueError("Expected mode='connectivity' or 'distance'")
        d, j, ptr = self._query(X, **kwargs)
        if mode == "connectivity":
            d.fill(1.)
        return csr_matrix((d, j, ptr), shape=(len(ptr)-1, self.n_samples_fit_))


class _KQuery(_Neighbors):
    def _k(self, k=None):
        return _integer(self.n_neighbors if k is None else k, "n_neighbors", 1)

    def kneighbors(self, X=None, n_neighbors=None, return_distance=True):
        """Omit X to exclude each training row from its own neighborhood."""
        k = self._k(n_neighbors)
        d, j, _ = self._query(X, k=k)
        ids = j.reshape(-1, k)
        return (d.reshape(-1, k), ids) if return_distance else ids

    def kneighbors_graph(self, X=None, n_neighbors=None, mode="connectivity"):
        return self._graph(X, mode, k=self._k(n_neighbors))


class _RadiusQuery(_Neighbors):
    def radius_neighbors(self, X=None, radius=None, return_distance=True, sort_results=False):
        if sort_results and not return_distance:
            raise ValueError("sort_results requires return_distance=True")
        d, j, ptr = self._query(X, radius=radius, sort=sort_results)
        ids = _rows(j, ptr)
        return (_rows(d, ptr), ids) if return_distance else ids

    def radius_neighbors_graph(self, X=None, radius=None, mode="connectivity", sort_results=False):
        return self._graph(X, mode, radius=radius, sort=sort_results)


class NearestNeighbors(_KQuery, _RadiusQuery):
    """Find a fixed count of neighbors or all neighbors within a closed ball."""
    _params = ("n_neighbors", "radius")

    def __init__(self, *, n_neighbors=5, radius=1.):
        self.n_neighbors = n_neighbors
        self.radius = radius

    def fit(self, X, y=None):
        x = _array(X)
        return self._store(_native.NeighborIndex(x, self._k(), self.radius), x)


class KNeighborsTransformer(_KQuery, _Transformer):
    """Sparse distance graphs include one extra neighbor for the diagonal."""
    _params = ("n_neighbors", "mode")

    def __init__(self, *, n_neighbors=5, mode="distance"):
        self.n_neighbors = n_neighbors
        self.mode = mode

    def fit(self, X, y=None):
        x = _array(X)
        return self._store(_native.NeighborIndex(x, self._k(), 1.), x)

    def transform(self, X):
        return self.kneighbors_graph(X, self._k() + (self.mode == "distance"), self.mode)


class RadiusNeighborsTransformer(_RadiusQuery, _Transformer):
    """Sparse radius graphs with each row sorted by distance."""
    _params = ("radius", "mode")

    def __init__(self, *, radius=1., mode="distance"):
        self.radius = radius
        self.mode = mode

    def fit(self, X, y=None):
        x = _array(X)
        return self._store(_native.NeighborIndex(x, 5, self.radius), x)

    def transform(self, X):
        return self.radius_neighbors_graph(X, mode=self.mode, sort_results=True)


class _KNeighbors(_KQuery):
    _params = ("n_neighbors", "weights")

    def __init__(self, n_neighbors=5, *, weights="uniform"):
        self.n_neighbors = n_neighbors
        self.weights = weights

    def _settings(self):
        return self._k(), 1.


class _RadiusNeighbors(_RadiusQuery):
    _params = ("radius", "weights")

    def __init__(self, radius=1., *, weights="uniform"):
        self.radius = radius
        self.weights = weights

    def _settings(self):
        return None, self.radius


class _Votes(_Classifier):
    outlier_label = None

    def fit(self, X, y):
        x = _array(X)
        classes, encoded = self._labels(y)
        labels = classes
        outlier = self.outlier_label
        fallback = None
        if outlier == "most_frequent" and len(classes):
            fallback = int(np.bincount(encoded.view(np.intp)).argmax())
            outlier = classes[fallback]
        elif outlier is not None:
            if not np.isscalar(outlier):
                raise ValueError("Expected a scalar outlier label")
            lookup = {label: i for i, label in enumerate(classes)}
            fallback = lookup.get(outlier, len(classes))
            if fallback == len(classes):
                labels = np.append(classes, outlier)
        model = _native.NeighborIndex.classifier(x, encoded, self._settings(), self.weights, fallback)
        self.classes_, self._labels_with_outlier = classes, labels
        if isinstance(self, _RadiusQuery):
            self.outlier_label_ = None if outlier is None else [outlier]
        return self._store(model, x)

    def predict(self, X):
        codes = self._fitted().predict(_array(X))
        return self._labels_with_outlier[codes]

    def predict_proba(self, X):
        p = self._fitted().probabilities(_array(X))
        if len(self._labels_with_outlier) > len(self.classes_) and np.any(p.sum(axis=1) == 0):
            warnings.warn("Outlier label is not in training classes; assigning zero probabilities",
                          stacklevel=2)
        return p


class _Mean(_Regressor):
    def fit(self, X, y):
        x = _array(X)
        model = _native.NeighborIndex.regressor(x, _array(y), self._settings(), self.weights)
        return self._store(model, x)


class KNeighborsClassifier(_Votes, _KNeighbors):
    """Euclidean k-NN. Equal-distance neighbors are ordered by training row."""


class KNeighborsRegressor(_Mean, _KNeighbors):
    """Euclidean k-NN regression with uniform or inverse-distance weights."""


class RadiusNeighborsClassifier(_Votes, _RadiusNeighbors):
    """For empty balls, raise or use an explicit label or 'most_frequent'."""
    _params = _RadiusNeighbors._params + ("outlier_label",)

    def __init__(self, radius=1., *, weights="uniform", outlier_label=None):
        super().__init__(radius, weights=weights)
        self.outlier_label = outlier_label


class RadiusNeighborsRegressor(_Mean, _RadiusNeighbors):
    """An empty neighborhood produces a NaN prediction."""

    def predict(self, X):
        values = super().predict(X)
        if np.isnan(values).any():
            warnings.warn("No neighbors within specified radius; predicting NaN", stacklevel=2)
        return values


class LocalOutlierFactor(_KQuery):
    """Detect outliers in training data or score new observations with novelty=True."""
    _estimator_type = "outlier_detector"
    _params = ("n_neighbors", "contamination", "novelty")

    def __init__(self, n_neighbors=20, *, contamination="auto", novelty=False):
        self.n_neighbors = n_neighbors
        self.contamination = contamination
        self.novelty = novelty

    def fit(self, X, y=None):
        x = _array(X)
        fraction = None if self.contamination == "auto" else self.contamination
        if self.contamination is None:
            raise ValueError("Expected contamination='auto' or a fraction in (0, .5]")
        k = self._k()
        model = _native.NeighborIndex.outlier(x, k, fraction)
        if k > len(x):
            warnings.warn("n_neighbors exceeds training size; using n_samples - 1", stacklevel=2)
        self.n_neighbors_, self.offset_, self.negative_outlier_factor_ = model.outlier_stats()
        return self._store(model, x)

    def fit_predict(self, X, y=None):
        if self.novelty:
            raise AttributeError("fit_predict requires novelty=False")
        self.fit(X)
        return np.where(self.negative_outlier_factor_ < self.offset_, -1, 1)

    def score_samples(self, X):
        if not self.novelty:
            raise AttributeError("Set novelty=True to score new observations")
        return self._fitted().score_samples(_array(X))

    def decision_function(self, X):
        return self.score_samples(X) - self.offset_

    def predict(self, X):
        return np.where(self.decision_function(X) < 0, -1, 1)


class NeighborhoodComponentsAnalysis(_Transformer):
    """Supervised linear embedding. 'auto' chooses LDA, PCA or identity by rank."""
    _requires_y = True
    _params = ("n_components", "init", "warm_start", "max_iter", "tol", "random_state")

    def __init__(self, n_components=None, *, init="auto", warm_start=False,
                 max_iter=50, tol=1e-5, random_state=None):
        self.n_components = n_components
        self.init = init
        self.warm_start = warm_start
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, X, y):
        x = _array(X)
        if x.ndim != 2 or not x.size:
            raise ValueError("Expected a nonempty feature matrix")
        classes, labels = _Classifier._labels(y)
        p = x.shape[1]
        k = p if self.n_components is None else _integer(self.n_components, "n_components", 1)
        if k > p:
            raise ValueError("n_components exceeds the number of features")
        # Validate even on deterministic starts. Only random initialization
        # draws from the caller's stream, directly in the requested shape.
        rng = np.random if self.random_state is None else self.random_state
        if rng is not np.random and not isinstance(rng, np.random.RandomState):
            rng = np.random.RandomState(_seed(rng))
        init = self.components_ if self.warm_start and hasattr(self, "components_") else self.init
        if isinstance(init, str):
            if init == "auto":
                if k <= len(classes) - 1:
                    init = "lda"
                else:
                    init = "pca" if k < min(x.shape) else "identity"
            if init == "identity":
                init = np.eye(k, p)
            elif init == "lda":
                from .discriminant_analysis import LinearDiscriminantAnalysis
                init = LinearDiscriminantAnalysis(n_components=k).fit(x, labels).scalings_.T[:k]
            elif init == "pca":
                from .decomposition import PCA
                init = PCA(k).fit(x).components_
            elif init == "random":
                init = rng.standard_normal((k, p))
            else:
                raise ValueError("Expected init='auto', 'lda', 'identity', 'pca', 'random' or a matrix")
        else:
            init = _array(init)
            if init.ndim != 2 or init.shape[1] != p or (
                self.n_components is not None and len(init) != k
            ):
                raise ValueError("Initial transformation shape does not match X and n_components")
        model = _native.Nca(x, labels, init, _integer(self.max_iter, "max_iter", 1), self.tol)
        self.components_, self.n_iter_, self.objective_, self.gradient_norm_ = model.stats()
        return self._store(model, x)


class NearestCentroid(_Classifier, _Estimator):
    """Euclidean class means, uniform priors and no shrinkage."""

    def fit(self, X, y):
        x = _array(X)
        classes, codes = self._labels(y)
        model = _native.ClassMeans(x, codes)
        self.classes_, self.centroids_ = classes, model.centroids()
        return self._store(model, x)


class KernelDensity(_Estimator):
    """Gaussian kernel density with a scalar bandwidth."""
    _params = ("bandwidth",)

    def __init__(self, bandwidth=1.0):
        self.bandwidth = bandwidth

    def fit(self, X, y=None):
        x = _array(X)
        return self._store(_native.Density(x, self.bandwidth), x)

    def score_samples(self, X):
        return self._fitted().score_samples(_array(X))
