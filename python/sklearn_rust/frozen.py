"""Wrap an already-fitted estimator so fit is a no-op."""
import copy

from ._base import _Estimator, _estimator_type_of, _tags_of, _wrapped_is_fitted


class FrozenEstimator(_Estimator):
    """Freeze a fitted estimator across subsequent fit calls."""
    _estimator_type = property(lambda self: _estimator_type_of(self.estimator))
    _params = ("estimator",)

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y=None, **fit_params):
        return self

    def __sklearn_clone__(self):
        return self

    def __sklearn_tags__(self):
        return copy.deepcopy(_tags_of(self.estimator))

    def __sklearn_is_fitted__(self) -> bool:
        return _wrapped_is_fitted(self.estimator)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "estimator"), name)
