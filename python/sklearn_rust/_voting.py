"""Fit member clones and expose their outputs in declaration order."""
from numbers import Integral
import os
from time import perf_counter

import numpy as np

from . import _native
from ._base import (_array, _Classifier, _estimator_type_of, _fresh_estimator,
                    _not_fitted, _Regressor, _tags_of, _Transformer)
from .preprocessing import LabelEncoder


class _NamedEstimators(dict):
    """Support both mapping and attribute lookup without importing sklearn."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


class _Voting(_Transformer):
    _params = ("estimators", "weights", "n_jobs", "verbose")

    def __init__(self, estimators, *, weights=None, n_jobs=None, verbose=False):
        self.estimators = estimators
        self.weights = weights
        self.n_jobs = n_jobs
        self.verbose = verbose

    @property
    def named_estimators(self):
        return _NamedEstimators(self.estimators)

    @property
    def n_features_in_(self):
        return self.estimators_[0].n_features_in_

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        try:
            inputs = [_tags_of(est).input_tags for _, est in self.estimators if est != "drop"]
        except (AttributeError, TypeError, ValueError):
            return tags  # Invalid member configurations are diagnosed at fit.
        tags.input_tags.sparse = all(t.sparse for t in inputs)
        tags.input_tags.allow_nan = all(t.allow_nan for t in inputs)
        return tags

    def _active_weights(self, members):
        if self.weights is None:
            return None
        weights = _array(self.weights)
        if weights.shape != (len(members),):
            raise ValueError("Expected one weight per estimator, including dropped estimators")
        weights = weights[[est != "drop" for est in members.values()]]
        if not np.isfinite(weights).all():
            raise ValueError("Expected finite voting weights")
        return weights

    def _validate_members(self):
        if not isinstance(self.estimators, (list, tuple)) or not self.estimators:
            raise ValueError("Expected a nonempty list of (name, estimator) pairs")
        active = []
        names = set()
        for item in self.estimators:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError("Expected a (name, estimator) pair")
            name, est = item
            if not isinstance(name, str) or "__" in name or name in names or name in self._params:
                raise ValueError(f"Duplicate or invalid estimator name: {name!r}")
            names.add(name)
            if est == "drop":
                continue
            kind = _estimator_type_of(est)
            if (kind not in (None, self._estimator_type) or not callable(getattr(est, "fit", None))
                    or not callable(getattr(est, "predict", None))):
                raise ValueError(f"Expected a {self._estimator_type} for {name!r}")
            active.append((name, est))
        if not active:
            raise ValueError("At least one estimator must be active")
        self._active_weights(self.named_estimators)
        return active

    def _fit_members(self, X, y, sample_weight):
        active = self._validate_members()
        jobs = 1 if self.n_jobs is None else self.n_jobs
        if not isinstance(jobs, Integral) or jobs == 0:
            raise ValueError("n_jobs must be a nonzero integer or None")
        if jobs < 0:
            jobs = max(1, (os.cpu_count() or 1) + 1 + jobs)
        params = {} if sample_weight is None else {"sample_weight": sample_weight}

        def train(item):
            name, est = item
            start = perf_counter()
            fitted = _fresh_estimator(est).fit(X, y, **params)
            if self.verbose:
                print(f"[Voting] {name}: {perf_counter() - start:.3f}s")
            return fitted

        # Native fits release the GIL. Map preserves declaration order even
        # when the slowest member finishes last. Commit only after all succeed.
        if jobs == 1 or len(active) == 1:
            fitted = list(map(train, active))
        else:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=min(jobs, len(active))) as pool:
                fitted = list(pool.map(train, active))
        named = self.named_estimators
        names = None
        for (name, _), model in zip(active, fitted):
            named[name] = model
            names = getattr(model, "feature_names_in_", names)
        self.estimators_, self.named_estimators_ = fitted, named
        if names is None:
            self.__dict__.pop("feature_names_in_", None)
        else:
            self.feature_names_in_ = names

    def _members(self):
        if not hasattr(self, "estimators_"):
            raise _not_fitted()
        return self.estimators_

    def fit_transform(self, X, y=None, *, sample_weight=None):
        return self.fit(X, y, sample_weight=sample_weight).transform(X)

    def transform(self, X):
        """One unweighted prediction column per active estimator."""
        return np.column_stack([est.predict(X) for est in self._members()])

    def get_feature_names_out(self, input_features=None):
        self._members()
        if input_features is not None:
            if np.shape(input_features) != (self.n_features_in_,):
                raise ValueError("Expected one name per input feature")
            if hasattr(self, "feature_names_in_") and not np.array_equal(input_features, self.feature_names_in_):
                raise ValueError("input_features does not match feature_names_in_")
        prefix = type(self).__name__.lower()
        return np.asarray([f"{prefix}_{name}" for name, est in self.named_estimators_.items()
                           if est != "drop"], dtype=object)


class VotingClassifier(_Classifier, _Voting):
    """Hard votes in encoded class space or a weighted mean of probabilities."""
    _params = _Voting._params + ("voting", "flatten_transform")

    def __init__(self, estimators, *, voting="hard", weights=None, n_jobs=None,
                 flatten_transform=True, verbose=False):
        super().__init__(estimators, weights=weights, n_jobs=n_jobs, verbose=verbose)
        self.voting = voting
        self.flatten_transform = flatten_transform

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.transformer_tags.preserves_dtype = []
        return tags

    def fit(self, X, y, *, sample_weight=None):
        if self.voting not in ("hard", "soft"):
            raise ValueError("voting must be 'hard' or 'soft'")
        if not isinstance(self.flatten_transform, (bool, np.bool_)):
            raise ValueError("flatten_transform must be boolean")
        y = np.asarray(y)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y[:, 0]
        if y.ndim > 1:
            raise NotImplementedError("Voting requires a single target")
        classes, codes = self._labels(y)
        # Only the vocabulary crosses the Python-object encoder boundary.
        encoder = LabelEncoder().fit(classes)
        self._fit_members(X, codes.view(np.intp), sample_weight)
        self.classes_, self.le_ = classes, encoder
        return self

    def _probabilities(self, X):
        return [est.predict_proba(X) for est in self._members()]

    @property
    def predict_proba(self):
        if self.voting != "soft":
            raise AttributeError("predict_proba requires soft voting")
        return self._predict_proba

    def _predict_proba(self, X):
        return np.average(self._probabilities(X), axis=0, weights=self._active_weights(self.named_estimators_))

    def predict(self, X):
        if self.voting == "soft":
            indices = self.predict_proba(X).argmax(axis=1)
        else:
            votes = self.transform(X)
            if votes.dtype.kind not in "iu":
                raise ValueError("Expected integer class indices from each voter")
            weights = self._active_weights(self.named_estimators_)
            if weights is None:
                weights = np.ones(len(self.estimators_))
            indices = _native.hard_vote_indices(votes.astype(np.uintp, copy=False), len(self.classes_), weights)
        return self.classes_[indices]

    def transform(self, X):
        """Return encoded hard votes, flat probability blocks or a member-first tensor."""
        if self.voting == "hard":
            return super().transform(X)
        blocks = self._probabilities(X)
        return np.hstack(blocks) if self.flatten_transform else np.stack(blocks)

    def get_feature_names_out(self, input_features=None):
        names = super().get_feature_names_out(input_features)
        if self.voting == "hard":
            return names
        if not self.flatten_transform:
            raise ValueError("Feature names are unavailable with flatten_transform=False")
        return np.asarray([f"{name}{j}" for name in names for j in range(len(self.classes_))], dtype=object)


class VotingRegressor(_Regressor, _Voting):
    """Average the predictions of independently fitted regressors."""

    def fit(self, X, y, *, sample_weight=None):
        target = _array(y)
        if target.ndim == 2 and target.shape[1] == 1:
            target = target[:, 0]
        if target.ndim != 1:
            raise ValueError("Expected one response per sample")
        self._fit_members(X, target, sample_weight)
        return self

    def predict(self, X):
        return np.average(self.transform(X), axis=1, weights=self._active_weights(self.named_estimators_))
