"""Model selection, hyperparameter search, and decision threshold tuning."""
import copy
import itertools
import math
import numbers
import warnings
from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
import numpy as np

from . import _native, metrics
from ._base import (_array, _Classifier, _Estimator, _estimator_type_of, _fresh_estimator,
                    _integer, _not_fitted, _seed, _tags_of)


def _class_target(y):
    """Whether ``check_cv`` would stratify: a binary or multiclass target."""
    y = np.asarray(y)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y.ravel()
    if y.ndim != 1:
        return False
    return not (y.dtype.kind == "f" and np.any(y != np.round(y)))


def _stratified_test_folds(y, k):
    _, first, inverse = np.unique(y, return_index=True, return_inverse=True)
    _, order = np.unique(first, return_inverse=True)
    codes = order[inverse.ravel()]
    counts = np.bincount(codes)
    if np.all(counts < k):
        raise ValueError(f"n_splits={k} cannot be greater than the number of members in each class.")
    if counts.min() < k:
        warnings.warn(
            f"The least populated class in y has only {counts.min()} members, which is less than n_splits={k}.",
            UserWarning,
        )
    ranked = np.sort(codes)
    allocation = np.array([np.bincount(ranked[i::k], minlength=len(counts)) for i in range(k)])
    folds = np.empty(len(codes), dtype=np.intp)
    for c in range(len(counts)):
        folds[codes == c] = np.arange(k).repeat(allocation[:, c])
    return folds


def _kfold_splits(n, cv, y=None, stratified=False):
    k = _integer(cv, "cv", 2)
    if k > n:
        raise ValueError(
            f"Cannot have number of splits n_splits={k} greater than the number of samples: n_samples={n}."
        )
    all_idx = np.arange(n)
    if stratified and y is not None and _class_target(y):
        folds = _stratified_test_folds(np.asarray(y).ravel(), k)
        return [(all_idx[folds != f], all_idx[folds == f]) for f in range(k)]
    fold_sizes = np.full(k, n // k, dtype=np.intp)
    fold_sizes[:n % k] += 1
    current = 0
    splits = []
    for size in fold_sizes:
        test = all_idx[current:current + size]
        train = np.concatenate([all_idx[:current], all_idx[current + size:]])
        splits.append((train, test))
        current += size
    return splits


def _split_source(cv, x, y, groups):
    """Call a splitter only once, before feature conversion or label encoding."""
    if hasattr(cv, "split"):
        if groups is None:
            return cv.split(x, y)
        n = x.shape[0] if hasattr(x, "shape") else len(x)
        if np.shape(groups) != (n,):
            raise ValueError("Expected one group per row")
        return cv.split(x, y, groups=groups)
    if groups is not None:
        raise ValueError("groups requires a cv splitter with a split method")
    if isinstance(cv, str) or not isinstance(cv, Iterable):
        raise ValueError(f"Expected cv as an integer, cross-validation object or an iterable. Got {cv!r}.")
    return cv


def _cv_splits(cv, x, y=None, classifier=False, *, groups=None):
    """Resolve ``cv`` like ``check_cv``: None means 5 folds."""
    if cv is None:
        cv = 5
    if isinstance(cv, numbers.Integral) and groups is None:
        return _kfold_splits(len(x), cv, y=y, stratified=classifier)
    return list(_split_source(cv, x, y, groups))


def _row_indices(rows, n):
    rows = np.asarray(rows)
    if rows.dtype.kind == "b" and rows.shape == (n,):
        rows = np.flatnonzero(rows)
    if rows.ndim != 1 or rows.dtype.kind not in "iu" or not rows.size:
        raise ValueError("Expected nonempty integer row indices or one boolean per row")
    # Common splitter output is signed intp. A view avoids an extra copy;
    # negative indices become out of range in the native bounds check.
    if rows.dtype == np.intp:
        return rows.view(np.uintp)
    if rows.dtype.itemsize > np.dtype(np.uintp).itemsize and (rows.min() < 0 or rows.max() >= n):
        raise ValueError("Split indices out of range")
    return rows.astype(np.uintp, copy=False)


def _native_cv(cv, x, y, groups, *, default=5):
    """Keep integer plans compact; snapshot generator buffers one split at a time."""
    if cv is None:
        cv = default
    if groups is None:
        if cv is None:
            return None  # Ridge leave-one-out
        if isinstance(cv, numbers.Integral):
            return _integer(cv, "cv", 2)
    pairs = _split_source(cv, x, y, groups)
    n = x.shape[0] if hasattr(x, "shape") else len(x)

    def indices():
        for pair in pairs:
            try:
                train, test = pair
            except (ValueError, TypeError) as exc:
                raise ValueError("Expected (train, test) index pairs") from exc
            yield _row_indices(train, n), _row_indices(test, n)

    return _native.Splits(indices())


class _BaseSearchCV(_Estimator):
    _estimator_type = property(lambda self: _estimator_type_of(self.estimator))
    _params = ("estimator", "cv", "refit")

    def _run_search(self, X, y, candidates, groups):
        x = np.asarray(X)
        y_arr = np.asarray(y)
        splits = _cv_splits(self.cv, x, y_arr, classifier=_estimator_type_of(self.estimator) == "classifier",
                            groups=groups)
        results = {"params": [], "mean_test_score": [], "rank_test_score": []}
        best_score = -np.inf
        best_params = None
        for params in candidates:
            scores = []
            for train, test in splits:
                est = copy.deepcopy(self.estimator).set_params(**params)
                est.fit(x[train], y_arr[train])
                scores.append(float(est.score(x[test], y_arr[test])))
            mean_score = float(np.mean(scores))
            results["params"].append(params)
            results["mean_test_score"].append(mean_score)
            if mean_score > best_score:
                best_score = mean_score
                best_params = params
        scores = np.asarray(results["mean_test_score"])
        order = np.argsort(-scores, kind="stable")
        ranks = np.empty(len(order), dtype=np.intp)
        if len(order):
            # Tied scores share the best rank they span, like rankdata's
            # "min" method: a rank is one plus the number of strictly
            # better scores. The stable sort keeps tied candidates in
            # their original order, so the first best set still wins.
            # NaN scores sort last and tie with each other (NaN != NaN),
            # so they share the worst rank instead of taking one each.
            ranked = scores[order]
            first = np.r_[True, (ranked[1:] != ranked[:-1])
                          & ~(np.isnan(ranked[1:]) & np.isnan(ranked[:-1]))]
            ranks[order] = np.maximum.accumulate(
                np.where(first, np.arange(1, len(order) + 1), 0))
        results["rank_test_score"] = ranks
        # Publish results only once the requested full-data fit succeeds.
        # A search without refitting has scores, but no prediction model.
        if self.refit:
            self.best_estimator_ = copy.deepcopy(self.estimator).set_params(**best_params).fit(x, y_arr)
        else:
            self.__dict__.pop("best_estimator_", None)
        self.cv_results_ = results
        self.best_params_ = best_params
        self.best_score_ = best_score
        return self

    def _refitted(self):
        if not self.refit:
            raise AttributeError("Prediction and scoring are unavailable with refit=False")
        if not hasattr(self, "best_estimator_"):
            raise _not_fitted()
        return self.best_estimator_

    def _response(self, name):
        # Before fit the template determines availability, but calls must
        # always resolve the latest refit, even for a saved bound method.
        if not self.refit:
            raise AttributeError(f"{name} is unavailable with refit=False")
        getattr(getattr(self, "best_estimator_", self.estimator), name)
        return lambda X: getattr(self._refitted(), name)(X)

    @property
    def predict(self):
        return self._response("predict")

    @property
    def predict_proba(self):
        return self._response("predict_proba")

    def score(self, X, y):
        return self._refitted().score(X, y)


class GridSearchCV(_BaseSearchCV):
    """Exhaustive search over specified parameter values for an estimator."""
    _params = ("estimator", "param_grid", "cv", "refit")

    def __init__(self, estimator, param_grid, *, cv=None, refit=True):
        self.estimator = estimator
        self.param_grid = param_grid
        self.cv = cv
        self.refit = refit

    def fit(self, X, y, *, groups=None):
        grids = self.param_grid if isinstance(self.param_grid, list) else [self.param_grid]
        candidates = []
        for g in grids:
            keys = list(g.keys())
            for vals in itertools.product(*(g[k] for k in keys)):
                candidates.append(dict(zip(keys, vals)))
        return self._run_search(X, y, candidates, groups)


def _parameter_samples(space, n_iter, random_state):
    """Decode just the sampled grid positions, or draw distributions with replacement."""
    grids = [space] if isinstance(space, Mapping) else list(space)
    if not grids:
        raise ValueError("Expected a nonempty parameter space")
    finite = True
    for grid in grids:
        if not isinstance(grid, Mapping):
            raise TypeError("Expected a parameter dictionary or list of dictionaries")
        for key, values in grid.items():
            if hasattr(values, "rvs"):
                finite = False
            elif isinstance(values, (str, bytes)) or not isinstance(values, (Sequence, np.ndarray)):
                raise TypeError(f"Expected a sequence or distribution for {key}")
            elif getattr(values, "ndim", 1) != 1 or not len(values):
                raise ValueError(f"Expected a nonempty one-dimensional sequence for {key}")

    seed = _seed(random_state)
    if not finite:
        rng = np.random.default_rng(seed)
        for _ in range(n_iter):
            grid = grids[0] if len(grids) == 1 else grids[int(rng.integers(len(grids)))]
            yield {k: v.rvs(random_state=int(rng.integers(2**31))) if hasattr(v, "rvs")
                   else v[int(rng.integers(len(v)))] for k, v in grid.items()}
        return

    # Each dictionary contributes one contiguous block of the Cartesian product.
    # In sorted key order the last parameter varies fastest, like ParameterGrid.
    offsets = [0]
    blocks = []
    for grid in grids:
        blocks.append(sorted(grid.items(), reverse=True))
        offsets.append(offsets[-1] + math.prod(len(v) for v in grid.values()))
    size = offsets[-1]
    if n_iter > size:
        warnings.warn(f"The total space of parameters {size} is smaller than n_iter={n_iter}. "
                      f"Running {size} iterations. For exhaustive searches, use GridSearchCV.",
                      UserWarning, stacklevel=4)
    for position in _native.sample_parameter_indices(size, min(size, n_iter), seed):
        block = bisect_right(offsets, position) - 1
        index = position - offsets[block]
        sample = {}
        for key, values in blocks[block]:
            index, digit = divmod(index, len(values))
            sample[key] = values[digit]
        yield sample


class RandomizedSearchCV(_BaseSearchCV):
    """Sample finite grid positions once each, or draw with replacement if any value has ``rvs``."""
    _params = ("estimator", "param_distributions", "n_iter", "cv", "refit", "random_state")

    def __init__(self, estimator, param_distributions, *, n_iter=10, cv=None, refit=True, random_state=None):
        self.estimator = estimator
        self.param_distributions = param_distributions
        self.n_iter = n_iter
        self.cv = cv
        self.refit = refit
        self.random_state = random_state

    def fit(self, X, y, *, groups=None):
        candidates = _parameter_samples(self.param_distributions, _integer(self.n_iter, "n_iter", 1),
                                        self.random_state)
        return self._run_search(X, y, candidates, groups)


class FixedThresholdClassifier(_Classifier, _Estimator):
    """Threshold a binary probability (default 0.5) or signed margin (default 0)."""
    _sparse_input = property(lambda self: _tags_of(self.estimator).input_tags.sparse)
    _params = ("estimator", "threshold", "pos_label", "response_method")

    def __init__(self, estimator, *, threshold="auto", pos_label=None, response_method="auto"):
        self.estimator = estimator
        self.threshold = threshold
        self.pos_label = pos_label
        self.response_method = response_method

    @property
    def _delegate(self):
        # A fitted classifier may also be wrapped directly, without refitting.
        return getattr(self, "estimator_", self.estimator)

    @property
    def classes_(self):
        return self._delegate.classes_

    @property
    def n_features_in_(self):
        return self._delegate.n_features_in_

    @property
    def predict_proba(self):
        return self._delegate.predict_proba

    @property
    def predict_log_proba(self):
        return self._delegate.predict_log_proba

    @property
    def decision_function(self):
        return self._delegate.decision_function

    def _positive(self, classes):
        if len(classes) != 2:
            raise ValueError("FixedThresholdClassifier supports binary classification only")
        if self.pos_label is None:
            return 1
        matches = np.flatnonzero(classes == self.pos_label)
        if not len(matches):
            raise ValueError(f"pos_label={self.pos_label!r} is not a valid label: {classes.tolist()!r}")
        return int(matches[0])

    def _rule(self, model):
        method = self.response_method
        if method == "auto":
            method = "predict_proba" if hasattr(model, "predict_proba") else "decision_function"
        if method not in ("predict_proba", "decision_function"):
            raise ValueError("Expected response_method='auto', 'predict_proba' or 'decision_function'")
        if not hasattr(model, method):
            raise AttributeError(f"{type(model).__name__} has no {method}")
        if self.threshold == "auto":
            return method, 0.5 if method == "predict_proba" else 0.
        if not isinstance(self.threshold, numbers.Real):
            raise ValueError("Expected a real threshold or 'auto'")
        return method, self.threshold

    def fit(self, X, y, **fit_params):
        classes, _ = self._labels(y)
        self._positive(classes)
        model = _fresh_estimator(self.estimator).fit(X, y, **fit_params)
        _, threshold = self._rule(model)
        positive = self._positive(model.classes_)
        self.estimator_ = model
        self.pos_label_ = model.classes_[positive]
        self.best_threshold_ = threshold
        return self

    def predict(self, X):
        if not hasattr(self, "classes_"):
            raise _not_fitted()
        pos = self._positive(self.classes_)
        method, threshold = self._rule(self._delegate)
        if method == "predict_proba":
            scores = self.predict_proba(X)[:, pos]
        else:
            scores = self.decision_function(X)
            if pos == 0:
                scores = -scores
        return np.where(scores >= threshold, self.classes_[pos], self.classes_[1 - pos])


class TunedThresholdClassifierCV(_Classifier, _Estimator):
    """Tune a probability threshold by averaging validation fold scores.

    Explicit thresholds are scored in the supplied order; the first maximum
    wins a tie. An integer requests interpolated, fold-specific grids.
    """
    _params = ("estimator", "scoring", "cv", "thresholds", "refit")

    def __init__(self, estimator, *, scoring="balanced_accuracy", cv=None, thresholds=100, refit=True):
        self.estimator = estimator
        self.scoring = scoring
        self.cv = cv
        self.thresholds = thresholds
        self.refit = refit

    def _score_fn(self, positive):
        if callable(self.scoring):
            return self.scoring
        if self.scoring == "accuracy":
            return metrics.accuracy_score
        if self.scoring == "balanced_accuracy":
            return metrics.balanced_accuracy_score
        if self.scoring == "f1":
            return lambda yt, yp: metrics.f1_score(yt, yp, pos_label=positive)
        raise ValueError(f"Unsupported scoring: {self.scoring}")

    def fit(self, X, y, *, groups=None):
        x = np.asarray(X)
        y_arr = np.asarray(y)
        classes, _ = self._labels(y_arr)
        if len(classes) != 2:
            raise ValueError("TunedThresholdClassifierCV supports binary classification only")
        splits = _cv_splits(self.cv, x, y_arr, classifier=True, groups=groups)
        if not splits:
            raise ValueError("Expected at least one validation split")
        if not self.refit and len(splits) > 1:
            raise ValueError("When cv has several folds, refit cannot be False.")
        score_fn = self._score_fn(classes[1])
        automatic = isinstance(self.thresholds, numbers.Integral)
        if automatic:
            count = _integer(self.thresholds, "thresholds", 2)
            curves = []
        else:
            grid = np.asarray(self.thresholds, dtype=np.float64)
            if grid.ndim != 1 or grid.size < 2 or not np.isfinite(grid).all():
                raise ValueError("Expected at least two finite thresholds")
            total = np.zeros_like(grid)

        # Unlike stacking, holdouts may omit rows or reuse them across folds.
        for train, test in splits:
            m = copy.deepcopy(self.estimator).fit(x[train], y_arr[train])
            if len(m.classes_) != 2:
                raise ValueError("Each training fold must contain both classes")
            prob = m.predict_proba(x[test])[:, 1]
            if automatic:
                grid = np.linspace(prob.min(), prob.max(), count)
                if np.isclose(grid[0], grid[-1]):
                    raise ValueError("Cannot optimize the decision threshold with constant predictions")
            held_out = y_arr[test]
            scores = [score_fn(held_out, np.where(prob >= t, classes[1], classes[0])) for t in grid]
            if automatic:
                curves.append((grid, scores))
            else:
                # Explicit cutoffs are already aligned. Interpolating them
                # would assume increasing order and corrupt descending grids.
                total += scores

        if automatic:
            grid = np.linspace(min(g[0] for g, _ in curves), max(g[-1] for g, _ in curves), count)
            mean = np.mean([np.interp(grid, g, scores) for g, scores in curves], axis=0)
        else:
            mean = total / len(splits)
        best = np.argmax(mean)
        self.estimator_ = copy.deepcopy(self.estimator).fit(x, y_arr) if self.refit else m
        self.classes_ = classes
        self.best_threshold_ = float(grid[best])
        self.best_score_ = float(mean[best])
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        pos_score = self.predict_proba(X)[:, 1]
        return np.where(pos_score >= self.best_threshold_, self.classes_[1], self.classes_[0])
