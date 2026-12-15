"""Mark unknown classes with -1. The Rust core uses the maximum usize."""
import numpy as np

from . import _native
from ._base import _Classifier, _Estimator, _array, _features, _integer, _tags_of


def _partial_labels(y, n):
    y = np.asarray(y)
    if y.shape != (n,) or y.dtype.kind in "US":
        raise ValueError("Expected one label per row, with -1 for unknown (use object for strings)")
    known = y != -1
    classes, labels = _Classifier._labels(y[known])
    codes = np.full(n, np.iinfo(np.uintp).max, dtype=np.uintp)
    codes[known] = labels
    return classes, codes


class LabelPropagation(_Classifier, _Estimator):
    """Diffuse labels across an RBF or nearest-neighbor graph, fixing known labels."""
    _sparse_input = True
    _params = ("kernel", "gamma", "n_neighbors", "max_iter", "tol")
    alpha = None

    def __init__(self, kernel="rbf", *, gamma=20., n_neighbors=7, max_iter=1000, tol=1e-3):
        self.kernel = kernel
        self.gamma = gamma
        self.n_neighbors = n_neighbors
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y):
        x = _features(X)
        classes, codes = _partial_labels(y, x.shape[0])
        opts = (self.kernel, self.gamma, _integer(self.n_neighbors, "n_neighbors", 1),
                self.alpha, _integer(self.max_iter, "max_iter", 1), self.tol)
        model = _native.Diffusion(x, codes, opts)
        self.__dict__.update(model.attributes())
        self.classes_ = classes
        self.transduction_ = classes[self.label_distributions_.argmax(axis=1)]
        return self._store(model, x)

    def predict_proba(self, X):
        return self._fitted().probabilities(_features(X))

    def predict(self, X):
        p = self.predict_proba(X)
        return self.classes_[p.argmax(axis=1)]


class LabelSpreading(LabelPropagation):
    """Diffuse labels on the normalized graph with soft clamping."""
    _sparse_input = True
    _params = LabelPropagation._params + ("alpha",)

    def __init__(self, kernel="rbf", *, gamma=20., n_neighbors=7, alpha=.2,
                 max_iter=30, tol=1e-3):
        super().__init__(kernel, gamma=gamma, n_neighbors=n_neighbors, max_iter=max_iter, tol=tol)
        self.alpha = alpha

    def fit(self, X, y):
        if self.alpha is None:
            raise ValueError("Expected 0 < alpha < 1")
        return super().fit(X, y)


class SelfTrainingClassifier(_Classifier, _Estimator):
    """Refit a probabilistic classifier using high-confidence pseudo-labels."""
    _sparse_input = property(lambda self: _tags_of(self.estimator).input_tags.sparse)
    _params = ("estimator", "threshold", "criterion", "k_best", "max_iter")

    def __init__(self, estimator, *, threshold=.75, criterion="threshold", k_best=10, max_iter=10):
        self.estimator = estimator
        self.threshold = threshold
        self.criterion = criterion
        self.k_best = k_best
        self.max_iter = max_iter

    def fit(self, X, y):
        x = X.tocsr() if hasattr(X, "tocsr") else _array(X)
        if x.ndim != 2 or not x.shape[1]:
            raise ValueError("Expected a nonempty feature matrix")
        classes, codes = _partial_labels(y, x.shape[0])
        limit = None if self.max_iter is None else _integer(self.max_iter, "max_iter", 0)
        opts = self.criterion, self.threshold, _integer(self.k_best, "k_best", 1), limit
        estimator = type(self.estimator)(**self.estimator.get_params(deep=False))

        def train(rows, labels):
            return estimator.fit(x[rows], classes[labels])

        def predict(model, rows):
            if not np.array_equal(model.classes_, classes):
                raise ValueError("Expected probabilities in sorted class order")
            return _array(model.predict_proba(x[rows]))

        attrs = _native.self_train(codes, opts, train, predict)
        labeled = attrs["labeled_iter_"] >= 0
        result = np.array(y, copy=True)
        result[labeled] = classes[attrs["transduction_"][labeled]]
        attrs["transduction_"] = result
        self.__dict__.update(attrs)
        self.classes_ = classes
        return self._store(self.estimator_, x)

    def predict(self, X):
        return self._fitted().predict(X)

    def predict_proba(self, X):
        return self._fitted().predict_proba(X)
