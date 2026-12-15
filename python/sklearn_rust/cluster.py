"""Euclidean clustering, including weighted dense and CSR centroid updates."""
import numpy as np

from . import _native
from ._base import _array, _Estimator, _features, _integer, _seed, _unpack, _weight_vector
from .manifold import _spectral


def _names(model, input_features, size):
    if input_features is not None and len(input_features) != model.n_features_in_:
        raise ValueError("Expected one name per feature")
    prefix = type(model).__name__.lower()
    return np.asarray([f"{prefix}{i}" for i in range(size)], dtype=object)


def _clusters(k):
    return None if k is None else _integer(k, "n_clusters", 1)


class _Centroids(_Estimator):
    _estimator_type = "clusterer"
    _params = ("n_clusters", "init", "max_iter", "random_state", "n_init", "tol")

    def _train(self, X, sample_weight, online):
        x = _features(X)
        weights = None if sample_weight is None else _array(sample_weight)
        if online and hasattr(self, "_model"):
            model = self._model
            model.update(x, weights)
        else:
            runs = None if self.n_init == "auto" else _integer(self.n_init, "n_init", 1)
            initial = (self.init, None) if isinstance(self.init, str) else ("centers", _array(self.init))
            settings = (_integer(self.n_clusters, "n_clusters", 1),
                        _integer(self.max_iter, "max_iter", 1), _seed(self.random_state), runs, self.tol)
            model = _native.Centroids(x, settings, initial, weights, *self._options(online))
        self.cluster_centers_ = model.centers()
        inertia, iterations, steps = model.diagnostics()
        labels = model.labels()
        if labels is not None:
            labels = labels.view(np.intp)
        for name, value in (("inertia_", inertia), ("n_iter_", iterations), ("n_steps_", steps),
                            ("labels_", labels), ("_counts", model.counts())):
            if value is None:
                self.__dict__.pop(name, None)
            else:
                setattr(self, name, value)
        return self._store(model, x)

    def fit(self, X, y=None, sample_weight=None):
        return self._train(X, sample_weight, False)

    def predict(self, X):
        # Keep mixed lists of labels and NumPy argmin results usable as indices.
        return self._fitted().predict(_features(X)).view(np.intp)

    def transform(self, X):
        return self._fitted().transform(_features(X))

    def score(self, X, y=None, sample_weight=None):
        """Negative weighted sum of squared distances to the closest center."""
        w = None if sample_weight is None else _array(sample_weight)
        return self._fitted().score(_features(X), w)

    def fit_predict(self, X, y=None, sample_weight=None):
        self.fit(X, sample_weight=sample_weight)
        return self.labels_ if hasattr(self, "labels_") else self.predict(X)

    def fit_transform(self, X, y=None, sample_weight=None):
        return self.fit(X, sample_weight=sample_weight).transform(X)

    def get_feature_names_out(self, input_features=None):
        self._fitted()
        return _names(self, input_features, len(self.cluster_centers_))


class KMeans(_Centroids):
    """Weighted Lloyd iterations with greedy k-means++, random or explicit centers."""
    _sparse_input = True
    _params = _Centroids._params + ("algorithm",)

    def __init__(self, n_clusters=8, max_iter=300, random_state=None, *, init="k-means++",
                 n_init="auto", tol=1e-4, algorithm="lloyd"):
        self.n_clusters, self.init, self.max_iter = n_clusters, init, max_iter
        self.random_state, self.n_init, self.tol = random_state, n_init, tol
        self.algorithm = algorithm

    def _options(self, online):
        if self.algorithm != "lloyd":
            raise ValueError("Expected algorithm='lloyd'")
        return None, None


class BisectingKMeans(KMeans):
    """Split one group at a time. Predict along the fitted binary tree."""
    _sparse_input = True
    _params = KMeans._params + ("bisecting_strategy",)

    def __init__(self, n_clusters=8, *, init="random", n_init=1, random_state=None,
                 max_iter=300, tol=1e-4, algorithm="lloyd", bisecting_strategy="biggest_inertia"):
        super().__init__(n_clusters, max_iter, random_state, init=init, n_init=n_init,
                         tol=tol, algorithm=algorithm)
        self.bisecting_strategy = bisecting_strategy

    def _options(self, online):
        super()._options(online)
        if self.bisecting_strategy not in ("biggest_inertia", "largest_cluster"):
            raise ValueError("Expected 'biggest_inertia' or 'largest_cluster'")
        return None, self.bisecting_strategy


class MiniBatchKMeans(_Centroids):
    """Draw weighted batches in fit, or process one supplied batch per partial_fit."""
    _sparse_input = True
    _params = _Centroids._params + ("batch_size", "compute_labels", "max_no_improvement",
                                    "init_size", "reassignment_ratio")

    def __init__(self, n_clusters=8, *, init="k-means++", max_iter=100, batch_size=1024,
                 compute_labels=True, random_state=None, tol=0., max_no_improvement=10,
                 init_size=None, n_init="auto", reassignment_ratio=.01):
        self.n_clusters, self.init, self.max_iter = n_clusters, init, max_iter
        self.random_state, self.n_init, self.tol = random_state, n_init, tol
        self.batch_size, self.compute_labels = batch_size, compute_labels
        self.init_size, self.max_no_improvement = init_size, max_no_improvement
        self.reassignment_ratio = reassignment_ratio

    def _options(self, online):
        size = None if self.init_size is None else _integer(self.init_size, "init_size", 1)
        limit = self.max_no_improvement
        if limit is not None:
            limit = _integer(limit, "max_no_improvement", 0)
        return (_integer(self.batch_size, "batch_size", 1), size, limit,
                self.reassignment_ratio, self.compute_labels, online), None

    def partial_fit(self, X, y=None, sample_weight=None):
        return self._train(X, sample_weight, True)


class DBSCAN(_Estimator):
    """Cluster dense rows within eps, including the point itself. Noise has label -1."""
    _estimator_type = "clusterer"
    _params = ("eps", "min_samples")

    def __init__(self, eps=0.5, *, min_samples=5):
        self.eps = eps
        self.min_samples = min_samples

    def fit(self, X, y=None, sample_weight=None):
        x = _array(X)
        if x.ndim != 2:
            raise ValueError("Expected a two-dimensional input")
        weights = _weight_vector(sample_weight, len(x))
        minimum = _integer(self.min_samples, "min_samples", 1)
        labels, core, centers, count = _native.dbscan(x, self.eps, minimum, weights)
        self.labels_, self.components_, self.n_clusters_ = labels, centers, count
        self.core_sample_indices_ = core.astype(np.intp, copy=False)
        self.n_features_in_ = x.shape[1]
        return self

    def fit_predict(self, X, y=None, sample_weight=None):
        return self.fit(X, sample_weight=sample_weight).labels_


def _optics_size(value, n, name):
    if isinstance(value, (float, np.floating)) and 0 <= value <= 1:
        if name == "min_cluster_size" and value == 0:
            raise ValueError("min_cluster_size must be positive")
        return max(2, int(n * value))
    return _integer(value, name, 2)


class OPTICS(_Estimator):
    """Order samples by density and reuse the graph for Xi and radius cuts."""
    _estimator_type = "clusterer"
    _params = ("min_samples", "max_eps", "metric", "p", "cluster_method", "eps",
               "xi", "predecessor_correction", "min_cluster_size")

    def __init__(self, *, min_samples=5, max_eps=np.inf, metric="minkowski", p=2,
                 cluster_method="xi", eps=None, xi=.05, predecessor_correction=True,
                 min_cluster_size=None):
        self.min_samples, self.max_eps, self.metric, self.p = min_samples, max_eps, metric, p
        self.cluster_method, self.eps, self.xi = cluster_method, eps, xi
        self.predecessor_correction, self.min_cluster_size = predecessor_correction, min_cluster_size

    def fit(self, X, y=None):
        x = _features(X)
        if self.cluster_method not in ("xi", "dbscan"):
            raise ValueError("Expected xi or dbscan")
        count = _optics_size(self.min_samples, x.shape[0], "min_samples")
        size = self.min_cluster_size
        if size is not None:
            size = _optics_size(size, x.shape[0], "min_cluster_size")
        model = _native.Reachability(x, count, self.max_eps, self.metric, self.p)
        attrs = model.attributes()
        attrs["ordering_"] = attrs["ordering_"].view(np.intp)
        if self.cluster_method == "xi":
            labels, spans = model.xi(self.xi, size, self.predecessor_correction)
            attrs["cluster_hierarchy_"] = spans.view(np.intp)
        else:
            labels = model.dbscan(self.max_eps if self.eps is None else self.eps)
        self.__dict__.pop("cluster_hierarchy_", None)
        self.__dict__.update(attrs, labels_=labels)
        return self._store(model, x)

    def fit_predict(self, X, y=None):
        return self.fit(X).labels_

    def dbscan_clustering(self, eps):
        return self._fitted().dbscan(eps)

    def xi_clustering(self, xi=.05, min_cluster_size=None, predecessor_correction=True):
        model = self._fitted()
        if min_cluster_size is not None:
            min_cluster_size = _optics_size(min_cluster_size, len(self.labels_), "min_cluster_size")
        labels, spans = model.xi(xi, min_cluster_size, predecessor_correction)
        return labels, spans.view(np.intp)


class HDBSCAN(_Estimator):
    """Select stable density branches and optionally compute weighted centers."""
    _estimator_type = "clusterer"
    _sparse_input = True
    _allow_nan = True
    _params = ("min_cluster_size", "min_samples", "cluster_selection_epsilon", "max_cluster_size",
               "metric", "metric_params", "alpha", "cluster_selection_method",
               "allow_single_cluster", "store_centers")

    def __init__(self, min_cluster_size=5, min_samples=None, cluster_selection_epsilon=0.,
                 max_cluster_size=None, metric="euclidean", metric_params=None, alpha=1.,
                 cluster_selection_method="eom", allow_single_cluster=False, store_centers=None):
        self.min_cluster_size, self.min_samples = min_cluster_size, min_samples
        self.cluster_selection_epsilon, self.max_cluster_size = cluster_selection_epsilon, max_cluster_size
        self.metric, self.metric_params, self.alpha = metric, metric_params, alpha
        self.cluster_selection_method = cluster_selection_method
        self.allow_single_cluster, self.store_centers = allow_single_cluster, store_centers

    def fit(self, X, y=None):
        x = _features(X)
        minimum = _integer(self.min_cluster_size, "min_cluster_size", 2)
        k, limit = self.min_samples, self.max_cluster_size
        if k is not None:
            k = _integer(k, "min_samples", 1)
        if limit is not None:
            limit = _integer(limit, "max_cluster_size", 1)
        params = self.metric_params or {}
        if set(params) - {"p"} or (params and self.metric != "minkowski"):
            raise ValueError("Only Minkowski p is supported in metric_params")
        dist = (self.metric, params.get("p", 2), self.alpha)
        selection = (self.cluster_selection_method, self.cluster_selection_epsilon,
                     self.allow_single_cluster)
        model = _native.DensityTree(x, (minimum, k, limit), dist, selection, self.store_centers)
        self.__dict__.pop("centroids_", None)
        self.__dict__.pop("medoids_", None)
        self.__dict__.update(model.attributes())
        return self._store(model, x)

    def fit_predict(self, X, y=None):
        return self.fit(X).labels_

    def dbscan_clustering(self, cut_distance, min_cluster_size=5):
        return self._fitted().cut(cut_distance, _integer(min_cluster_size, "min_cluster_size", 1))


def estimate_bandwidth(X, *, quantile=.3, n_samples=None, random_state=0):
    """Mean distance to the selected neighbor, including each row itself."""
    n = None if n_samples is None else _integer(n_samples, "n_samples", 1)
    return _native.estimate_bandwidth(_array(X), quantile, n, _seed(random_state))


def get_bin_seeds(X, bin_size, min_bin_freq=1):
    return _native.bin_seeds(_array(X), bin_size, _integer(min_bin_freq, "min_bin_freq", 1))


class MeanShift(_Estimator):
    """Find density peaks by repeatedly averaging points in a ball."""
    _estimator_type = "clusterer"
    _params = ("bandwidth", "seeds", "bin_seeding", "min_bin_freq", "cluster_all", "max_iter")

    def __init__(self, *, bandwidth=None, seeds=None, bin_seeding=False,
                 min_bin_freq=1, cluster_all=True, max_iter=300):
        self.bandwidth, self.seeds = bandwidth, seeds
        self.bin_seeding, self.min_bin_freq = bin_seeding, min_bin_freq
        self.cluster_all, self.max_iter = cluster_all, max_iter

    def fit(self, X, y=None):
        x = _array(X)
        seeds = None if self.seeds is None else _array(self.seeds)
        settings = (self.bandwidth, self.bin_seeding, _integer(self.min_bin_freq, "min_bin_freq", 1),
                    self.cluster_all, _integer(self.max_iter, "max_iter", 0))
        model = _native.Modes(x, seeds, settings)
        self.__dict__.update(model.attributes())
        return self._store(model, x)

    def fit_predict(self, X, y=None):
        return self.fit(X).labels_

    def predict(self, X):
        return self._fitted().predict(_array(X)).view(np.intp)


class AffinityPropagation(_Estimator):
    """Exchange damped messages over the full graph to choose exemplar rows."""
    _estimator_type = "clusterer"
    _sparse_input = True
    _params = ("damping", "max_iter", "convergence_iter", "preference", "affinity", "random_state")

    def __init__(self, *, damping=.5, max_iter=200, convergence_iter=15, preference=None,
                 affinity="euclidean", random_state=None):
        self.damping, self.max_iter, self.convergence_iter = damping, max_iter, convergence_iter
        self.preference, self.affinity, self.random_state = preference, affinity, random_state

    def fit(self, X, y=None):
        if self.affinity not in ("euclidean", "precomputed"):
            raise ValueError("Expected 'euclidean' or 'precomputed' affinity")
        x = _features(X)
        settings = (self.damping, _integer(self.max_iter, "max_iter", 1),
                    _integer(self.convergence_iter, "convergence_iter", 1),
                    _seed(self.random_state), self.affinity == "precomputed")
        common = values = None
        if self.preference is not None:
            p = _array(self.preference)
            if p.ndim == 0:
                common = p.item()
            else:
                values = p
        model, attrs = _native.Exemplars.fit(x, settings, common, values)
        attrs["cluster_centers_indices_"] = attrs["cluster_centers_indices_"].view(np.intp)
        if "cluster_centers_" in attrs:
            attrs["cluster_centers_"] = _unpack(attrs["cluster_centers_"])
        elif self.affinity == "euclidean":
            attrs["cluster_centers_"] = X.tocsr()[:0] if hasattr(X, "tocsr") else _array(X)[:0].copy()
        else:
            self.__dict__.pop("cluster_centers_", None)
        self.__dict__.update(attrs)
        return self._store(model, x)

    def fit_predict(self, X, y=None):
        return self.fit(X).labels_

    def predict(self, X):
        return self._fitted().predict(_features(X))


class _Hierarchy(_Estimator):
    _estimator_type = "clusterer"
    _params = ("n_clusters", "metric", "linkage", "distance_threshold", "compute_distances")
    _columns = False

    def __init__(self, n_clusters=2, *, metric="euclidean", linkage="ward",
                 distance_threshold=None, compute_distances=False):
        self.n_clusters, self.metric, self.linkage = n_clusters, metric, linkage
        self.distance_threshold, self.compute_distances = distance_threshold, compute_distances

    def fit(self, X, y=None):
        x = _features(X)
        model = _native.Hierarchy(x, self._columns, self.linkage, self.metric,
                                  _clusters(self.n_clusters), self.distance_threshold)
        attrs = model.attributes(self.compute_distances or self.distance_threshold is not None)
        self.__dict__.pop("distances_", None)
        for attr in ("labels_", "children_"):
            attrs[attr] = attrs[attr].view(np.intp)
        self.__dict__.update(attrs)
        return self._store(model, x)

    def cut(self, n_clusters=None, *, distance_threshold=None):
        """Get another partition from this dendrogram without refitting."""
        return self._fitted().cut(_clusters(n_clusters), distance_threshold).view(np.intp)


class AgglomerativeClustering(_Hierarchy):
    """Build a full dendrogram with Ward, complete, average or single linkage."""

    def fit_predict(self, X, y=None):
        return self.fit(X).labels_


class FeatureAgglomeration(_Hierarchy):
    """Group columns by linkage and average each group on new samples."""
    _columns = True

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)

    def transform(self, X):
        return self._fitted().transform(_features(X))

    def inverse_transform(self, X):
        x = _array(X)
        if x.ndim == 1:
            return self._fitted().inverse_transform(x[None, :])[0]
        return self._fitted().inverse_transform(x)

    def get_feature_names_out(self, input_features=None):
        self._fitted()
        return _names(self, input_features, self.n_clusters_)


class Birch(_Estimator):
    """Grow a tree of subclusters and optionally group its centers with Ward."""
    _estimator_type = "clusterer"
    _sparse_input = True
    _params = ("threshold", "branching_factor", "n_clusters", "compute_labels")

    def __init__(self, *, threshold=.5, branching_factor=50, n_clusters=3, compute_labels=True):
        self.threshold, self.branching_factor = threshold, branching_factor
        self.n_clusters, self.compute_labels = n_clusters, compute_labels

    def _train(self, X, online):
        k = _clusters(self.n_clusters)
        x = None if X is None else _features(X)
        if online and hasattr(self, "_model"):
            model = self._model
            if (self.threshold, self.branching_factor) != self._tree_settings:
                raise ValueError("Changing threshold or branching_factor requires a fresh fit")
            model.update(x, k, self.compute_labels)
        else:
            if x is None:
                raise ValueError("An initial batch is required")
            limit = _integer(self.branching_factor, "branching_factor", 2)
            model = _native.SummaryTree(x, self.threshold, limit, k, self.compute_labels)
            self._tree_settings = (self.threshold, limit)
        attrs = model.attributes()
        self.__dict__.pop("labels_", None)
        for attr in ("labels_", "subcluster_labels_", "subcluster_sizes_"):
            if attr in attrs:
                attrs[attr] = attrs[attr].view(np.intp)
        self.__dict__.update(attrs)
        return self if x is None else self._store(model, x)

    def fit(self, X, y=None):
        return self._train(X, False)

    def partial_fit(self, X=None, y=None):
        """With no batch, perform only the final clustering of the summaries."""
        return self._train(X, True)

    def predict(self, X):
        return self._fitted().predict(_features(X)).view(np.intp)

    def transform(self, X):
        return self._fitted().transform(_features(X))

    def fit_predict(self, X, y=None):
        self.fit(X)
        return self.labels_ if self.compute_labels else self.predict(X)

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)

    def get_feature_names_out(self, input_features=None):
        self._fitted()
        return _names(self, input_features, len(self.subcluster_centers_))


class SpectralClustering(_Estimator):
    """Partition a normalized affinity graph using K-means, QR or discretization."""
    _estimator_type = "clusterer"
    _sparse_input = True
    _params = ("n_clusters", "n_components", "random_state", "n_init", "gamma", "affinity",
               "n_neighbors", "assign_labels", "degree", "coef0")

    def __init__(self, n_clusters=8, *, n_components=None, random_state=None, n_init=10,
                 gamma=1., affinity="rbf", n_neighbors=10, assign_labels="kmeans",
                 degree=3, coef0=1.):
        self.n_clusters, self.n_components = n_clusters, n_components
        self.random_state, self.n_init = random_state, n_init
        self.gamma, self.affinity, self.n_neighbors = gamma, affinity, n_neighbors
        self.assign_labels, self.degree, self.coef0 = assign_labels, degree, coef0

    def fit(self, X, y=None):
        x = _features(X)
        k = _integer(self.n_clusters, "n_clusters", 1)
        components = k if self.n_components is None else self.n_components
        options = (self.affinity, self.gamma, _integer(self.degree, "degree", 0), self.coef0)
        mode = (k, _integer(self.n_init, "n_init", 1), self.assign_labels)
        attrs = _spectral(x, options, self.n_neighbors, components, self.random_state, mode)
        attrs["labels_"] = attrs["labels_"].view(np.intp)
        self.__dict__.update(attrs)
        self.n_features_in_ = x.shape[1]
        return self

    def fit_predict(self, X, y=None):
        return self.fit(X).labels_


class _Biclusters(_Estimator):
    _params = ("n_clusters", "mini_batch", "init", "n_init", "random_state")

    def __init__(self, n_clusters=3, *, mini_batch=False, init="k-means++", n_init=10, random_state=None):
        self.n_clusters, self.mini_batch = n_clusters, mini_batch
        self.init, self.n_init, self.random_state = init, n_init, random_state

    def _fit(self, X, rows, columns, selection):
        x = _features(X)
        settings = (self.init, _integer(self.n_init, "n_init", 1), self.mini_batch, _seed(self.random_state))
        attrs = _native.bicluster(x, (rows, columns), selection, settings)
        self.row_labels_ = attrs["row_labels_"].view(np.intp)
        self.column_labels_ = attrs["column_labels_"].view(np.intp)
        row_ids = col_ids = np.arange(rows)
        if columns is not None:
            row_ids, col_ids = row_ids.repeat(columns), np.tile(np.arange(columns), rows)
        self.rows_ = row_ids[:, None] == self.row_labels_
        self.columns_ = col_ids[:, None] == self.column_labels_
        self.n_features_in_ = x.shape[1]
        return self

    @property
    def biclusters_(self):
        return self.rows_, self.columns_

    def get_indices(self, i):
        return np.flatnonzero(self.rows_[i]), np.flatnonzero(self.columns_[i])

    def get_shape(self, i):
        return tuple(map(len, self.get_indices(i)))

    def get_submatrix(self, i, data):
        rows, columns = self.get_indices(i)
        if not hasattr(data, "shape"):
            data = np.asarray(data)
        return data[rows][:, columns]


class SpectralCoclustering(_Biclusters):
    """Partition rows and columns jointly, pairing each row group with a column group."""
    _sparse_input = True

    def fit(self, X, y=None):
        return self._fit(X, _integer(self.n_clusters, "n_clusters", 2), None, ("scale", 1, 1))


class SpectralBiclustering(_Biclusters):
    """Learn a checkerboard of row and column groups."""
    _sparse_input = True
    _params = _Biclusters._params + ("method", "n_components", "n_best")

    def __init__(self, n_clusters=3, *, method="bistochastic", n_components=6, n_best=3,
                 mini_batch=False, init="k-means++", n_init=10, random_state=None):
        super().__init__(n_clusters, mini_batch=mini_batch, init=init, n_init=n_init, random_state=random_state)
        self.method, self.n_components, self.n_best = method, n_components, n_best

    def fit(self, X, y=None):
        groups = self.n_clusters
        if isinstance(groups, (int, np.integer)):
            groups = (groups, groups)
        rows, cols = (_integer(k, "n_clusters", 1) for k in groups)
        selection = (self.method, _integer(self.n_components, "n_components", 1),
                     _integer(self.n_best, "n_best", 1))
        return self._fit(X, rows, cols, selection)
