"""Dense and sparse feature scoring and selection."""
import numpy as np

from . import _native
from ._base import _array, _estimator_type_of, _features, _integer, _unpack, _Classifier, _Transformer


def f_classif(X, y):
    return _native.class_scores(_features(X), _Classifier._labels(y)[1], False)


def chi2(X, y):
    return _native.class_scores(_features(X), _Classifier._labels(y)[1], True)


def f_regression(X, y):
    return _native.regression_scores(_features(X), _array(y), False)


def r_regression(X, y):
    return _native.regression_scores(_features(X), _array(y), True)


def _matrix(X):
    x = X.tocsr() if hasattr(X, "tocsr") else _array(X)
    if x.ndim != 2:
        raise ValueError("Expected a feature matrix")
    return x


class VarianceThreshold(_Transformer):
    """Ignore missing observations while counting implicit sparse zeros."""
    _sparse_input = True
    _allow_nan = True
    _params = ("threshold",)

    def __init__(self, threshold=0.0):
        self.threshold = threshold

    def _fit(self, x):
        model = _native.Variance(x, self.threshold)
        self.variances_ = model.variances()
        return self._store(model, x)

    def fit(self, X, y=None):
        return self._fit(_features(X, allow_nan=True))

    def fit_transform(self, X, y=None):
        x = _features(X, allow_nan=True)
        self._fit(x)
        return _unpack(self._model.transform(x, False))

    def get_support(self, indices=False):
        kept = self._fitted().indices().view(np.intp)
        if indices:
            return kept
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[kept] = True
        return mask

    def transform(self, X):
        return _unpack(self._fitted().transform(_features(X, allow_nan=True), False))

    def inverse_transform(self, X):
        """Restore the training width with zeros in discarded columns."""
        return _unpack(self._fitted().transform(_features(X, allow_nan=True), True))


class GenericUnivariateSelect(_Transformer):
    """Rank or test columns once, then reuse the learned mask on held-out rows."""
    _sparse_input = True
    _requires_y = True
    _params = ("score_func", "mode", "param")
    _parameter = "param"

    def __init__(self, score_func=f_classif, *, mode="percentile", param=1e-5):
        self.score_func = score_func
        self.mode = mode
        self.param = param

    def fit(self, X, y=None):
        x = _matrix(X)
        result = self.score_func(x, y)
        # A flat list is still a score vector, even with exactly two features.
        paired_list = isinstance(result, list) and len(result) == 2 and not np.isscalar(result[0])
        if isinstance(result, tuple) or paired_list:
            scores, p = map(_array, result)
        elif self.mode in ("percentile", "k_best"):
            scores, p = _array(result), None
        else:
            raise ValueError("This rule requires p-values")
        if scores.shape != (x.shape[1],) or (p is not None and p.shape != scores.shape):
            raise ValueError("Expected one score and p-value per feature")
        param = getattr(self, self._parameter)
        if self.mode == "k_best":
            param = len(scores) if param == "all" else _integer(param, "k", 0)
        indices = _native.select_columns(self.mode, param, scores, np.ones_like(scores) if p is None else p)
        self.scores_, self.pvalues_ = scores, p
        return self._store(indices.view(np.intp), x)

    def get_support(self, indices=False):
        columns = self._fitted()
        if indices:
            return columns.copy()
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[columns] = True
        return mask

    def transform(self, X):
        columns = self._fitted()
        x = _matrix(X)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("Feature count changed")
        return x[:, columns]

    def inverse_transform(self, X):
        columns = self._fitted()
        x = _matrix(X)
        if x.shape[1] != len(columns):
            raise ValueError("Expected one column per selected feature")
        shape = x.shape[0], self.n_features_in_
        if hasattr(x, "tocoo"):
            from scipy.sparse import csr_matrix
            z = x.tocoo()
            return csr_matrix((z.data, (z.row, columns[z.col])), shape=shape)
        result = np.zeros(shape)
        result[:, columns] = x
        return result


class SelectKBest(GenericUnivariateSelect):
    _requires_y = False
    _params = ("score_func", "k")
    _parameter, mode = "k", "k_best"

    def __init__(self, score_func=f_classif, *, k=10):
        self.score_func, self.k = score_func, k


class SelectPercentile(GenericUnivariateSelect):
    _requires_y = False
    _params = ("score_func", "percentile")
    _parameter = mode = "percentile"

    def __init__(self, score_func=f_classif, *, percentile=10):
        self.score_func, self.percentile = score_func, percentile


class SelectFpr(GenericUnivariateSelect):
    _params = ("score_func", "alpha")
    _parameter, mode = "alpha", "fpr"

    def __init__(self, score_func=f_classif, *, alpha=.05):
        self.score_func, self.alpha = score_func, alpha


class SelectFwe(SelectFpr):
    mode = "fwe"


class SelectFdr(SelectFpr):
    mode = "fdr"


def _feature_importance(est):
    if hasattr(est, "coef_"):
        c = np.asarray(est.coef_)
        return np.abs(c).sum(axis=0) if c.ndim > 1 else np.abs(c)
    if hasattr(est, "feature_importances_"):
        return np.asarray(est.feature_importances_)
    raise ValueError("Estimator must expose coef_ or feature_importances_")


class _MaskSelector(_Transformer):
    def get_support(self, indices=False):
        mask = self._fitted()
        return np.flatnonzero(mask) if indices else mask.copy()

    def transform(self, X):
        mask = self._fitted()
        x = _matrix(X)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("Feature count changed")
        return x[:, mask]


class RFE(_MaskSelector):
    """Feature ranking with recursive feature elimination."""
    _estimator_type = property(lambda self: _estimator_type_of(self.estimator))
    _requires_y = True
    _params = ("estimator", "n_features_to_select", "step")

    def __init__(self, estimator, *, n_features_to_select=None, step=1):
        self.estimator = estimator
        self.n_features_to_select = n_features_to_select
        self.step = step

    def fit(self, X, y):
        import copy
        x = _array(X)
        y_arr = np.asarray(y)
        n_features = x.shape[1]
        target = n_features // 2 if self.n_features_to_select is None else _integer(self.n_features_to_select, "n_features_to_select", 1)
        support = np.ones(n_features, dtype=bool)
        ranking = np.ones(n_features, dtype=np.intp)
        step = max(1, int(self.step * n_features)) if isinstance(self.step, float) and self.step < 1 else _integer(self.step, "step", 1)
        while support.sum() > target:
            features = np.flatnonzero(support)
            est = copy.deepcopy(self.estimator).fit(x[:, features], y_arr)
            imp = _feature_importance(est)
            drop = min(step, int(support.sum()) - target)
            worst = features[np.argsort(imp)[:drop]]
            support[worst] = False
            ranking[~support] += 1
        final_features = np.flatnonzero(support)
        self.estimator_ = copy.deepcopy(self.estimator).fit(x[:, final_features], y_arr)
        self.support_ = support
        self.ranking_ = ranking
        self.n_features_ = int(support.sum())
        return self._store(support, x)

    @property
    def classes_(self):
        return self.estimator_.classes_

    def predict(self, X):
        selected = self.transform(X)
        return self.estimator_.predict(selected)

    def score(self, X, y):
        selected = self.transform(X)
        return self.estimator_.score(selected, y)


class RFECV(RFE):
    """Recursive feature elimination with cross-validation."""
    _params = ("estimator", "step", "min_features_to_select", "cv")

    def __init__(self, estimator, *, step=1, min_features_to_select=1, cv=5):
        self.estimator = estimator
        self.step = step
        self.min_features_to_select = min_features_to_select
        self.cv = cv

    def fit(self, X, y):
        import copy
        from .model_selection import _kfold_splits
        x = _array(X)
        y_arr = np.asarray(y)
        n_features = x.shape[1]
        min_f = _integer(self.min_features_to_select, "min_features_to_select", 1)
        splits = (
            list(self.cv.split(x, y_arr))
            if hasattr(self.cv, "split")
            else _kfold_splits(len(x), _integer(self.cv, "cv", 2), y=y_arr, stratified=_estimator_type_of(self.estimator) == "classifier")
        )
        best_score, best_k = -np.inf, n_features
        for k in range(min_f, n_features + 1):
            rfe = RFE(self.estimator, n_features_to_select=k, step=self.step)
            scores = []
            for train, test in splits:
                rfe.fit(x[train], y_arr[train])
                scores.append(float(rfe.score(x[test], y_arr[test])))
            m = float(np.mean(scores))
            if m > best_score:
                best_score, best_k = m, k
        final = RFE(self.estimator, n_features_to_select=best_k, step=self.step).fit(x, y_arr)
        self.estimator_ = final.estimator_
        self.support_ = final.support_
        self.ranking_ = final.ranking_
        self.n_features_ = final.n_features_
        return self._store(self.support_, x)


class SelectFromModel(_MaskSelector):
    """Meta-transformer for selecting features based on importance weights."""
    _params = ("estimator", "threshold", "max_features")

    def __init__(self, estimator, *, threshold=None, max_features=None):
        self.estimator = estimator
        self.threshold = threshold
        self.max_features = max_features

    def fit(self, X, y=None):
        import copy
        x = _array(X)
        self.estimator_ = copy.deepcopy(self.estimator).fit(x, y) if y is not None else copy.deepcopy(self.estimator).fit(x)
        imp = _feature_importance(self.estimator_)
        thresh = float(np.mean(imp)) if self.threshold in (None, "mean") else (
            float(np.median(imp)) if self.threshold == "median" else float(self.threshold)
        )
        mask = imp >= thresh
        if self.max_features is not None and mask.sum() > self.max_features:
            keep = np.argsort(-imp)[:int(self.max_features)]
            mask = np.zeros_like(mask)
            mask[keep] = True
        self.threshold_ = thresh
        return self._store(mask, x)


class SequentialFeatureSelector(_MaskSelector):
    """Transformer that performs Sequential Feature Selection."""
    _params = ("estimator", "n_features_to_select", "direction", "cv")

    def __init__(self, estimator, *, n_features_to_select="auto", direction="forward", cv=5):
        self.estimator = estimator
        self.n_features_to_select = n_features_to_select
        self.direction = direction
        self.cv = cv

    def fit(self, X, y=None):
        import copy
        from .model_selection import _kfold_splits
        x = _array(X)
        y_arr = None if y is None else np.asarray(y)
        n_features = x.shape[1]
        target = n_features // 2 if self.n_features_to_select == "auto" else _integer(self.n_features_to_select, "n_features_to_select", 1)
        splits = (
            list(self.cv.split(x, y_arr))
            if hasattr(self.cv, "split")
            else _kfold_splits(len(x), _integer(self.cv, "cv", 2), y=y_arr, stratified=_estimator_type_of(self.estimator) == "classifier")
        )
        selected = np.zeros(n_features, dtype=bool) if self.direction == "forward" else np.ones(n_features, dtype=bool)
        while selected.sum() != target:
            candidates = np.flatnonzero(~selected if self.direction == "forward" else selected)
            best_score, best_idx = -np.inf, candidates[0]
            for c in candidates:
                trial = selected.copy()
                trial[c] = self.direction == "forward"
                cols = np.flatnonzero(trial)
                scores = []
                for train, test in splits:
                    est = copy.deepcopy(self.estimator).fit(x[train][:, cols], y_arr[train])
                    scores.append(float(est.score(x[test][:, cols], y_arr[test])))
                m = float(np.mean(scores))
                if m > best_score:
                    best_score, best_idx = m, c
            selected[best_idx] = self.direction == "forward"
        self.support_ = selected
        self.n_features_to_select_ = int(selected.sum())
        return self._store(selected, x)
