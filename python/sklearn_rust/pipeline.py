"""Pipeline and FeatureUnion estimators."""
import copy
import numpy as np

from ._base import _Estimator, _estimator_type_of, _tags_of, _Transformer


def _clone(est):
    return copy.deepcopy(est)


class Pipeline(_Estimator):
    """Sequentially apply a list of transforms and a final estimator."""
    _params = ("steps",)

    def __init__(self, steps):
        self.steps = steps

    @property
    def _estimator_type(self):
        return _estimator_type_of(self.steps[-1][1]) if self.steps else None

    def __sklearn_tags__(self):
        # Mirrors scikit-learn: sparse input needs every step to accept it, and
        # the remaining capabilities are those of the final step.
        tags = super().__sklearn_tags__()
        steps = [step for _, step in self.steps if step is not None and step != "passthrough"]
        tags.input_tags.sparse = all(_tags_of(step).input_tags.sparse for step in steps)
        final = self.steps[-1][1] if self.steps else None
        if final is not None and final != "passthrough":
            last = _tags_of(final)
            tags.transformer_tags = copy.deepcopy(last.transformer_tags)
            tags.classifier_tags = copy.deepcopy(last.classifier_tags)
            tags.regressor_tags = copy.deepcopy(last.regressor_tags)
        return tags

    @property
    def named_steps(self):
        return dict(self.steps)

    def _fit_transform_steps(self, X, y=None):
        Xt = X
        for _, step in self.steps[:-1]:
            if step is None or step == "passthrough":
                continue
            Xt = step.fit_transform(Xt, y)
        return Xt

    def fit(self, X, y=None):
        Xt = self._fit_transform_steps(X, y)
        final = self.steps[-1][1]
        if final is not None and final != "passthrough":
            final.fit(Xt, y)
        return self

    def _transform_prefix(self, X):
        Xt = X
        for _, step in self.steps[:-1]:
            if step is None or step == "passthrough":
                continue
            Xt = step.transform(Xt)
        return Xt

    def predict(self, X):
        return self.steps[-1][1].predict(self._transform_prefix(X))

    def predict_proba(self, X):
        return self.steps[-1][1].predict_proba(self._transform_prefix(X))

    def decision_function(self, X):
        return self.steps[-1][1].decision_function(self._transform_prefix(X))

    def transform(self, X):
        Xt = self._transform_prefix(X)
        final = self.steps[-1][1]
        return Xt if final in (None, "passthrough") else final.transform(Xt)

    def fit_transform(self, X, y=None):
        Xt = self._fit_transform_steps(X, y)
        final = self.steps[-1][1]
        return Xt if final in (None, "passthrough") else final.fit_transform(Xt, y)

    def score(self, X, y=None):
        return self.steps[-1][1].score(self._transform_prefix(X), y)


class FeatureUnion(_Transformer):
    """Concatenates results of multiple transformer objects."""
    _params = ("transformer_list", "transformer_weights")

    def __init__(self, transformer_list, *, transformer_weights=None):
        self.transformer_list = transformer_list
        self.transformer_weights = transformer_weights

    def _weighted(self, name, arr):
        if self.transformer_weights and name in self.transformer_weights:
            return arr * self.transformer_weights[name]
        return arr

    def fit(self, X, y=None):
        for _, trans in self.transformer_list:
            if trans not in (None, "drop"):
                trans.fit(X, y)
        return self

    def transform(self, X):
        blocks = []
        for name, trans in self.transformer_list:
            if trans in (None, "drop"):
                continue
            out = np.asarray(trans.transform(X))
            if out.ndim == 1:
                out = out[:, None]
            blocks.append(self._weighted(name, out))
        return np.hstack(blocks)

    def fit_transform(self, X, y=None):
        blocks = []
        for name, trans in self.transformer_list:
            if trans in (None, "drop"):
                continue
            out = np.asarray(trans.fit_transform(X, y))
            if out.ndim == 1:
                out = out[:, None]
            blocks.append(self._weighted(name, out))
        return np.hstack(blocks)
