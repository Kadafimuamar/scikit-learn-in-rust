"""Parallel forests with deterministic prediction order and optional out-of-bag scores."""
import warnings
import numpy as np

from . import _native
from ._base import _array, _Classifier, _Estimator, _integer, _Regressor, _require_full, _seed, _Transformer
from .tree import _TreeClassification, _TreeRegression, _TreeSettings


class _Forest(_TreeSettings):
    _factory = _native.Grove
    _params = ("n_estimators", "bootstrap", "oob_score", "max_samples") + tuple(
        p for p in _TreeSettings._params if p != "splitter"
    )

    def __init__(self, n_estimators=100, *, bootstrap=None, oob_score=False, max_samples=None, **kwargs):
        super().__init__(splitter=self._splitter, **kwargs)
        self.n_estimators = n_estimators
        self.bootstrap = self._splitter == "best" if bootstrap is None else bootstrap
        self.oob_score = oob_score
        self.max_samples = max_samples

    def _settings(self, x, weights):
        base = super()._settings(x, weights)
        draws = self.max_samples
        if isinstance(draws, (float, np.floating)) and 0 < draws <= 1:
            mass = len(x) if weights is None else weights.sum()
            if not np.isfinite(mass):
                raise ValueError("Expected finite total sample weight")
            draws = max(1, int(draws * mass))
        elif draws is not None:
            draws = _integer(draws, "max_samples", 1)
        return (base, _integer(self.n_estimators, "n_estimators", 1), self.bootstrap, draws, self.oob_score)

    def _finish(self, model, x, settings):
        oob = model.oob()
        if oob is not None and not oob[1].all():
            warnings.warn("Some rows have no out-of-bag predictions; increase n_estimators",
                          RuntimeWarning, stacklevel=3)
        for name in ("oob_score_", "oob_counts_", "oob_decision_function_", "oob_prediction_"):
            self.__dict__.pop(name, None)
        if oob is not None:
            self.oob_score_, self.oob_counts_, values = oob
            if isinstance(self, _TreeClassification):
                self.oob_decision_function_ = values
            else:
                self.oob_prediction_ = values[:, 0]
        self.feature_importances_ = np.asarray(model.importance())
        self.n_outputs_ = 1
        return self._store(model, x)


class RandomForestClassifier(_TreeClassification, _Forest):
    """Average class probabilities across bootstrapped CART trees."""
    _features = "sqrt"
    _params = _Forest._params + ("class_weight",)


class RandomForestRegressor(_TreeRegression, _Forest):
    """Average squared-error regression trees fitted on bootstrap draws."""
    _features = 1.0


class ExtraTreesClassifier(RandomForestClassifier):
    """Average randomized classification trees, by default without bootstrapping."""
    _splitter = "random"


class ExtraTreesRegressor(RandomForestRegressor):
    """Average randomized regression trees, by default without bootstrapping."""
    _splitter = "random"


class _Boosting(_TreeSettings):
    _criterion = "squared_error"
    _params = ("loss", "learning_rate", "n_estimators", "subsample", "init") + tuple(
        p for p in _TreeSettings._params if p not in ("splitter", "criterion")
    )

    def __init__(self, *, loss=None, learning_rate=.1, n_estimators=100, subsample=1.,
                 max_depth=3, init=None, **kwargs):
        super().__init__(max_depth=max_depth, splitter="best", criterion="squared_error", **kwargs)
        self.loss = self._loss if loss is None else loss
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.subsample = subsample
        self.init = init

    def fit(self, X, y, sample_weight=None):
        if self.loss != self._loss or self.init not in (None, "zero"):
            raise ValueError(f"Expected loss='{self._loss}' and init=None or 'zero'")
        x = _array(X)
        w = None if sample_weight is None else _array(sample_weight)
        base = self._settings(x, w)
        settings = (base, _integer(self.n_estimators, "n_estimators", 1), self.learning_rate,
                    self.subsample, self.init == "zero")
        if isinstance(self, _Classifier):
            classes, codes = self._labels(y)
            model = _native.Boost.classifier(x, codes, settings, w)
            self.classes_, self.n_classes_ = classes, len(classes)
        else:
            model = _native.Boost.regressor(x, _array(y), settings, w)
        self.n_trees_per_iteration_, importance, train, oob = model.stats()
        self.n_estimators_ = len(train)
        self.max_features_ = base[4]
        self.feature_importances_, self.train_score_ = np.asarray(importance), np.asarray(train)
        if oob is not None:
            self.oob_scores_, self.oob_improvement_ = map(np.asarray, oob)
            self.oob_score_ = self.oob_scores_[-1]
        else:
            for key in ("oob_score_", "oob_scores_", "oob_improvement_"):
                self.__dict__.pop(key, None)
        return self._store(model, x)


class GradientBoostingRegressor(_Regressor, _Boosting):
    """Fit shallow regression trees to successive residuals."""
    _loss = "squared_error"

    def predict(self, X):
        return self._fitted().raw(_array(X))[:, 0]

    def staged_predict(self, X):
        for raw in self._fitted().stages(_array(X), False):
            yield raw[:, 0]


class GradientBoostingClassifier(_Classifier, _Boosting):
    """Learn binary or multiclass log odds with Newton updates in each leaf."""
    _loss = "log_loss"

    def apply(self, X):
        leaves = super().apply(X)
        return leaves.reshape(len(leaves), self.n_estimators_, self.n_trees_per_iteration_)

    def decision_function(self, X):
        scores = self._fitted().raw(_array(X))
        return scores[:, 0] if self.n_classes_ == 2 else scores

    def predict(self, X):
        scores = self._fitted().raw(_array(X))
        return self._decode(scores, self.classes_)

    @staticmethod
    def _decode(scores, classes):
        codes = (scores[:, 0] >= 0).astype(np.intp) if len(classes) == 2 else scores.argmax(1)
        return classes[codes]

    def predict_proba(self, X):
        return self._fitted().probabilities(_array(X), False)

    def predict_log_proba(self, X):
        return self._fitted().probabilities(_array(X), True)

    def staged_decision_function(self, X):
        return self._fitted().stages(_array(X), False)

    def staged_predict_proba(self, X):
        return self._fitted().stages(_array(X), True)

    def staged_predict(self, X):
        stages = self.staged_decision_function(X)
        classes = self.classes_
        for scores in stages:
            yield self._decode(scores, classes)


def _clone(est):
    import copy
    return copy.deepcopy(est)


def _stack_partition(splits, n):
    """The final estimator needs exactly one held-out prediction per row."""
    visits = np.zeros(n, dtype=np.intp)
    checked = []
    for train, test in splits:
        rows = np.asarray(test)
        if rows.dtype == bool and rows.shape == (n,):
            rows = np.flatnonzero(rows)
        if (rows.ndim != 1 or rows.dtype.kind not in "iu" or not rows.size
                or rows.min() < 0 or rows.max() >= n):
            raise ValueError("Expected a partition of valid row indices")
        np.add.at(visits, rows, 1)
        checked.append((np.asarray(train), rows))
    if not checked or np.any(visits != 1):
        raise ValueError("Stacking requires validation folds to form a partition")
    return checked


def _stack_predictions(model, x, classes):
    if classes is None or not hasattr(model, "predict_proba"):
        pred = np.asarray(model.predict(x))
        return pred[:, None] if pred.ndim == 1 else pred
    pred = model.predict_proba(x)
    if np.array_equal(model.classes_, classes):
        return pred
    if len(model.classes_) < len(classes):
        warnings.warn("Training fold is missing classes; their probabilities are zero.",
                      RuntimeWarning, stacklevel=3)
    aligned = np.zeros((len(x), len(classes)), dtype=np.float64)
    aligned[:, np.searchsorted(classes, model.classes_)] = pred
    return aligned


class _Stacking:
    _params = ("estimators", "final_estimator", "cv")

    def __init__(self, estimators, final_estimator=None, *, cv=5):
        self.estimators = estimators
        self.final_estimator = final_estimator
        self.cv = cv

    def _fit_stack(self, X, y, is_classifier):
        from .model_selection import _cv_splits
        x = _array(X)
        if not self.estimators:
            raise ValueError("estimators must not be empty")
        n = len(x)
        splits = _cv_splits(self.cv, x, y, classifier=is_classifier)
        splits = _stack_partition(splits, n)
        classes = self.classes_ if is_classifier else None
        oof_blocks = []
        self.estimators_ = []
        self.named_estimators_ = {}
        for name, est in self.estimators:
            cols = None
            for train, test in splits:
                m = _clone(est).fit(x[train], y[train])
                pred = _stack_predictions(m, x[test], classes)
                if cols is None:
                    cols = np.empty((n, pred.shape[1]), dtype=np.float64)
                cols[test] = pred
            oof_blocks.append(cols)
            fitted = _clone(est).fit(x, y)
            self.estimators_.append(fitted)
            self.named_estimators_[name] = fitted
        meta_x = np.hstack(oof_blocks)
        if self.final_estimator is None:
            from .linear_model import LogisticRegression, Ridge
            final = LogisticRegression() if is_classifier else Ridge()
        else:
            final = _clone(self.final_estimator)
        self.final_estimator_ = final.fit(meta_x, y)
        self.n_features_in_ = x.shape[1]
        return self

    def transform(self, X):
        x = _array(X)
        classes = self.classes_ if isinstance(self, StackingClassifier) else None
        return np.hstack([_stack_predictions(m, x, classes) for m in self.estimators_])


class StackingRegressor(_Stacking, _Regressor):
    """Stack of estimators with a final regressor."""
    def fit(self, X, y):
        return self._fit_stack(X, np.asarray(y, dtype=np.float64), False)

    def predict(self, X):
        return self.final_estimator_.predict(self.transform(X))


class StackingClassifier(_Stacking, _Classifier):
    """Stack of estimators with a final classifier."""
    def fit(self, X, y):
        y_arr = np.asarray(y)
        self.classes_, _ = self._labels(y_arr)
        return self._fit_stack(X, y_arr, True)

    def predict(self, X):
        return self.final_estimator_.predict(self.transform(X))

    def predict_proba(self, X):
        return self.final_estimator_.predict_proba(self.transform(X))


class HistGradientBoostingClassifier(_Classifier, _Estimator):
    """Histogram-based Gradient Boosting Classification Tree."""
    _params = ("learning_rate", "max_iter", "max_leaf_nodes", "max_depth",
               "min_samples_leaf", "l2_regularization", "max_bins", "random_state")

    def __init__(self, *, learning_rate=0.1, max_iter=100, max_leaf_nodes=31, max_depth=None,
                 min_samples_leaf=20, l2_regularization=0.0, max_bins=255, random_state=None):
        self.learning_rate, self.max_iter, self.max_leaf_nodes = learning_rate, max_iter, max_leaf_nodes
        self.max_depth, self.min_samples_leaf = max_depth, min_samples_leaf
        self.l2_regularization, self.max_bins, self.random_state = l2_regularization, max_bins, random_state

    def fit(self, X, y):
        _require_full("HistGradientBoostingClassifier")
        x = _array(X)
        classes, codes = self._labels(y)
        model = _native.FerroHistGbClassifier(
            x, codes, _integer(self.max_iter, "max_iter", 1), float(self.learning_rate),
            self.max_depth, _integer(self.min_samples_leaf, "min_samples_leaf", 1),
            _integer(self.max_bins, "max_bins", 2), float(self.l2_regularization),
            self.max_leaf_nodes, _seed(self.random_state),
        )
        self.classes_ = classes
        return self._store(model, x)

    def predict_proba(self, X):
        return self._fitted().predict_proba(_array(X))


class HistGradientBoostingRegressor(_Regressor, _Estimator):
    """Histogram-based Gradient Boosting Regression Tree."""
    _params = ("learning_rate", "max_iter", "max_leaf_nodes", "max_depth",
               "min_samples_leaf", "l2_regularization", "max_bins", "random_state")

    def __init__(self, *, learning_rate=0.1, max_iter=100, max_leaf_nodes=31, max_depth=None,
                 min_samples_leaf=20, l2_regularization=0.0, max_bins=255, random_state=None):
        self.learning_rate, self.max_iter, self.max_leaf_nodes = learning_rate, max_iter, max_leaf_nodes
        self.max_depth, self.min_samples_leaf = max_depth, min_samples_leaf
        self.l2_regularization, self.max_bins, self.random_state = l2_regularization, max_bins, random_state

    def fit(self, X, y):
        _require_full("HistGradientBoostingRegressor")
        x = _array(X)
        model = _native.FerroHistGbRegressor(
            x, _array(y), _integer(self.max_iter, "max_iter", 1), float(self.learning_rate),
            self.max_depth, _integer(self.min_samples_leaf, "min_samples_leaf", 1),
            _integer(self.max_bins, "max_bins", 2), float(self.l2_regularization),
            self.max_leaf_nodes, _seed(self.random_state),
        )
        return self._store(model, x)


class IsolationForest(_Estimator):
    """Isolation Forest Anomaly Detection."""
    _params = ("n_estimators", "max_samples", "contamination", "random_state")

    def __init__(self, *, n_estimators=100, max_samples="auto", contamination="auto", random_state=None):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.contamination = contamination
        self.random_state = random_state

    def fit(self, X, y=None):
        _require_full("IsolationForest")
        x = _array(X)
        ms = None if self.max_samples == "auto" else _integer(self.max_samples, "max_samples", 1)
        cont = None if self.contamination == "auto" else float(self.contamination)
        model = _native.FerroIsolationForest(
            x, _integer(self.n_estimators, "n_estimators", 1), ms, cont, _seed(self.random_state)
        )
        self.offset_ = model.offset
        return self._store(model, x)

    def predict(self, X):
        return self._fitted().predict(_array(X))

    def decision_function(self, X):
        return self._fitted().decision_function(_array(X))

    def score_samples(self, X):
        return self._fitted().score_samples(_array(X))


class RandomTreesEmbedding(_Transformer):
    """An ensemble of totally random trees."""
    _params = ("n_estimators", "max_depth", "min_samples_split", "random_state")

    def __init__(self, n_estimators=100, *, max_depth=5, min_samples_split=2, random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.random_state = random_state

    def fit(self, X, y=None):
        _require_full("RandomTreesEmbedding")
        x = _array(X)
        model = _native.FerroRandomTreesEmbedding(
            x, _integer(self.n_estimators, "n_estimators", 1),
            self.max_depth, _integer(self.min_samples_split, "min_samples_split", 2),
            _seed(self.random_state),
        )
        self.n_outputs_ = model.n_output_features
        return self._store(model, x)


class AdaBoostClassifier(_Classifier, _Estimator):
    """An AdaBoost classifier."""
    _params = ("n_estimators", "learning_rate", "algorithm", "random_state")

    def __init__(self, *, n_estimators=50, learning_rate=1.0, algorithm="SAMME", random_state=None):
        self.n_estimators, self.learning_rate, self.algorithm, self.random_state = n_estimators, learning_rate, algorithm, random_state

    def fit(self, X, y):
        _require_full("AdaBoostClassifier")
        x = _array(X)
        classes, codes = self._labels(y)
        model = _native.FerroAdaBoostClassifier(
            x, codes, _integer(self.n_estimators, "n_estimators", 1),
            float(self.learning_rate), self.algorithm, _seed(self.random_state),
        )
        self.classes_ = classes
        return self._store(model, x)

    def predict_proba(self, X):
        return self._fitted().predict_proba(_array(X))


class AdaBoostRegressor(_Regressor, _Estimator):
    """An AdaBoost regressor."""
    _params = ("n_estimators", "learning_rate", "loss", "random_state")

    def __init__(self, *, n_estimators=50, learning_rate=1.0, loss="linear", random_state=None):
        self.n_estimators, self.learning_rate, self.loss, self.random_state = n_estimators, learning_rate, loss, random_state

    def fit(self, X, y):
        _require_full("AdaBoostRegressor")
        x = _array(X)
        model = _native.FerroAdaBoostRegressor(
            x, _array(y), _integer(self.n_estimators, "n_estimators", 1),
            float(self.learning_rate), self.loss, _seed(self.random_state),
        )
        return self._store(model, x)


class BaggingClassifier(_Classifier, _Estimator):
    """A Bagging classifier."""
    _params = ("n_estimators", "max_samples", "max_features", "bootstrap", "bootstrap_features", "random_state")

    def __init__(self, *, n_estimators=10, max_samples=1.0, max_features=1.0,
                 bootstrap=True, bootstrap_features=False, random_state=None):
        self.n_estimators, self.max_samples, self.max_features = n_estimators, max_samples, max_features
        self.bootstrap, self.bootstrap_features, self.random_state = bootstrap, bootstrap_features, random_state

    def fit(self, X, y):
        _require_full("BaggingClassifier")
        x = _array(X)
        classes, codes = self._labels(y)
        model = _native.FerroBaggingClassifier(
            x, codes, _integer(self.n_estimators, "n_estimators", 1),
            float(self.max_samples), float(self.max_features),
            bool(self.bootstrap), bool(self.bootstrap_features), _seed(self.random_state),
        )
        self.classes_ = classes
        return self._store(model, x)


class BaggingRegressor(_Regressor, _Estimator):
    """A Bagging regressor."""
    _params = ("n_estimators", "max_samples", "max_features", "bootstrap", "bootstrap_features", "random_state")

    def __init__(self, *, n_estimators=10, max_samples=1.0, max_features=1.0,
                 bootstrap=True, bootstrap_features=False, random_state=None):
        self.n_estimators, self.max_samples, self.max_features = n_estimators, max_samples, max_features
        self.bootstrap, self.bootstrap_features, self.random_state = bootstrap, bootstrap_features, random_state

    def fit(self, X, y):
        _require_full("BaggingRegressor")
        x = _array(X)
        model = _native.FerroBaggingRegressor(
            x, _array(y), _integer(self.n_estimators, "n_estimators", 1),
            float(self.max_samples), float(self.max_features),
            bool(self.bootstrap), bool(self.bootstrap_features), _seed(self.random_state),
        )
        return self._store(model, x)


class VotingClassifier(_Classifier, _Estimator):
    """Soft Voting/Majority Rule classifier for unfitted estimators."""
    _params = ("estimators", "voting", "weights")

    def __init__(self, estimators, *, voting="hard", weights=None):
        self.estimators = estimators
        self.voting = voting
        self.weights = weights

    def fit(self, X, y):
        x = _array(X)
        y_arr = np.asarray(y)
        self.classes_, _ = self._labels(y_arr)
        self.estimators_ = []
        self.named_estimators_ = {}
        for name, est in self.estimators:
            fitted = _clone(est).fit(x, y_arr)
            self.estimators_.append(fitted)
            self.named_estimators_[name] = fitted
        self.n_features_in_ = x.shape[1]
        return self

    def predict_proba(self, X):
        x = _array(X)
        probs = np.asarray([m.predict_proba(x) for m in self.estimators_])
        if self.weights is not None:
            w = np.asarray(self.weights, dtype=np.float64)[:, None, None]
            return (probs * w).sum(axis=0) / w.sum()
        return probs.mean(axis=0)

    def predict(self, X):
        if self.voting == "soft":
            return self.classes_[self.predict_proba(_array(X)).argmax(axis=1)]
        x = _array(X)
        w = (
            np.ones(len(self.estimators_), dtype=np.float64)
            if self.weights is None
            else np.asarray(self.weights, dtype=np.float64)
        )
        if len(w) != len(self.estimators_):
            raise ValueError("weights length must match estimators length")
        preds = np.asarray([m.predict(x) for m in self.estimators_])
        scores = np.zeros((len(x), len(self.classes_)), dtype=np.float64)
        for k, cls in enumerate(self.classes_):
            scores[:, k] = ((preds == cls) * w[:, None]).sum(axis=0)
        return self.classes_[scores.argmax(axis=1)]


class VotingRegressor(_Regressor, _Estimator):
    """Prediction voting regressor for unfitted estimators."""
    _params = ("estimators", "weights")

    def __init__(self, estimators, *, weights=None):
        self.estimators = estimators
        self.weights = weights

    def fit(self, X, y):
        x = _array(X)
        y_arr = _array(y)
        self.estimators_ = []
        self.named_estimators_ = {}
        for name, est in self.estimators:
            fitted = _clone(est).fit(x, y_arr)
            self.estimators_.append(fitted)
            self.named_estimators_[name] = fitted
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, X):
        x = _array(X)
        preds = np.asarray([m.predict(x) for m in self.estimators_])
        if self.weights is not None:
            w = np.asarray(self.weights, dtype=np.float64)[:, None]
            return (preds * w).sum(axis=0) / w.sum()
        return preds.mean(axis=0)

    def predict_log_proba(self, X):
        return self._fitted().probabilities(_array(X), True)

    def staged_decision_function(self, X):
        return self._fitted().stages(_array(X), False)

    def staged_predict_proba(self, X):
        return self._fitted().stages(_array(X), True)

    def staged_predict(self, X):
        stages = self.staged_decision_function(X)
        classes = self.classes_
        for scores in stages:
            yield self._decode(scores, classes)
