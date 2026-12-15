"""Pipeline and FeatureUnion estimators."""
import copy
import numpy as np

from ._base import _Estimator, _estimator_type_of, _tags_of, _Transformer, _wrapped_is_fitted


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
        tags = super().__sklearn_tags__()
        steps = [step for _, step in self.steps if step is not None and step != "passthrough"]
        tags.input_tags.sparse = all(_tags_of(step).input_tags.sparse for step in steps)
        final = self.steps[-1][1] if self.steps else None
        if final is not None and final != "passthrough":
            last = _tags_of(final)
            tags.target_tags.multi_output = last.target_tags.multi_output
            tags.transformer_tags = copy.deepcopy(last.transformer_tags)
            tags.classifier_tags = copy.deepcopy(last.classifier_tags)
            tags.regressor_tags = copy.deepcopy(last.regressor_tags)
        return tags

    def __sklearn_is_fitted__(self) -> bool:
        for _, step in reversed(self.steps):
            if step != "passthrough":
                return step is None or _wrapped_is_fitted(step)
        return True

    @property
    def classes_(self):
        """Labels in the final classifier's probability-column order."""
        if not self.steps:
            raise AttributeError("Empty pipeline has no classes_")
        return self.steps[-1][1].classes_

    @property
    def n_features_in_(self) -> int:
        """Input width before the first transformation."""
        if not self.steps:
            raise AttributeError("Empty pipeline has no n_features_in_")
        return self.steps[0][1].n_features_in_

    @property
    def feature_names_in_(self):
        if not self.steps:
            raise AttributeError("Empty pipeline has no feature_names_in_")
        return self.steps[0][1].feature_names_in_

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

    def _response(self, name):
        if not self.steps or not hasattr(self.steps[-1][1], name):
            raise AttributeError(f"The final estimator has no {name}")
        return lambda X: getattr(self.steps[-1][1], name)(self._transform_prefix(X))

    @property
    def predict_proba(self):
        return self._response("predict_proba")

    @property
    def predict_log_proba(self):
        return self._response("predict_log_proba")

    @property
    def decision_function(self):
        return self._response("decision_function")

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
