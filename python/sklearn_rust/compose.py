"""Meta-estimators for column-wise transformations and target transformations."""
import copy
import numpy as np

from ._base import _array, _Estimator, _fresh_estimator, _Regressor, _Transformer


class ColumnTransformer(_Transformer):
    """Fit each column branch independently, even when templates are shared.

    Inspect ``transformers_`` for the fitted branches. Supervised encoders may
    return cross-fitted training values that differ from ``transform(X)``.
    """
    _params = ("transformers", "remainder")

    def __init__(self, transformers, *, remainder="drop"):
        self.transformers = transformers
        self.remainder = remainder

    @staticmethod
    def _col_indices(arr, cols):
        n_cols = arr.shape[1]
        def _norm(c):
            idx = int(c)
            if idx < 0:
                idx += n_cols
            if not 0 <= idx < n_cols:
                raise IndexError(f"Column index {c} out of range for {n_cols} features")
            return idx

        if callable(cols):
            cols = cols(arr)
        if isinstance(cols, slice):
            return list(range(n_cols))[cols]
        if isinstance(cols, (int, np.integer)) and not isinstance(cols, bool):
            return [_norm(cols)]
        seq = np.asarray(cols)
        if seq.dtype == bool:
            if seq.shape != (n_cols,):
                raise ValueError("Boolean mask length must match n_features_in_")
            return np.flatnonzero(seq).tolist()
        return [_norm(c) for c in seq.tolist()]

    @staticmethod
    def _select(X, idx):
        sub = np.asarray(X)[:, idx]
        return sub[:, None] if sub.ndim == 1 else sub

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        arr = np.asarray(X)
        n_cols = arr.shape[1]
        used = set()
        blocks = []
        fitted = []
        for name, trans, cols in self.transformers:
            idx = self._col_indices(arr, cols)
            used.update(idx)
            if trans == "drop":
                fitted.append((name, trans, idx))
                continue
            sub = self._select(arr, idx)
            if trans == "passthrough":
                out = sub
            else:
                trans = _fresh_estimator(trans)
                out = np.asarray(trans.fit_transform(sub, y))
                if out.ndim == 1:
                    out = out[:, None]
            blocks.append(out)
            fitted.append((name, trans, idx))
        rem = [j for j in range(n_cols) if j not in used]
        if rem and self.remainder == "passthrough":
            blocks.append(arr[:, rem])
        result = np.hstack(blocks) if blocks else np.empty((len(arr), 0))
        self.transformers_ = fitted
        self._remainder_cols = rem
        self.n_features_in_ = n_cols
        return result

    def transform(self, X):
        arr = np.asarray(X)
        blocks = []
        for _, trans, idx in self.transformers_:
            if trans == "drop":
                continue
            sub = self._select(arr, idx)
            if trans == "passthrough":
                out = sub
            else:
                out = np.asarray(trans.transform(sub))
                if out.ndim == 1:
                    out = out[:, None]
            blocks.append(out)
        if self._remainder_cols and self.remainder == "passthrough":
            blocks.append(arr[:, self._remainder_cols])
        return np.hstack(blocks) if blocks else np.empty((len(arr), 0))


class TransformedTargetRegressor(_Regressor, _Estimator):
    """Meta-estimator to regress on a transformed target."""
    _params = ("regressor", "transformer", "func", "inverse_func")

    def __init__(self, regressor=None, *, transformer=None, func=None, inverse_func=None):
        self.regressor = regressor
        self.transformer = transformer
        self.func = func
        self.inverse_func = inverse_func

    def fit(self, X, y):
        y_arr = _array(y)
        y_2d = y_arr[:, None] if y_arr.ndim == 1 else y_arr
        if self.transformer is not None:
            self.transformer_ = copy.deepcopy(self.transformer)
            yt = self.transformer_.fit_transform(y_2d)
        elif self.func is not None:
            self.transformer_ = None
            yt = self.func(y_2d)
        else:
            self.transformer_ = None
            yt = y_2d
        if yt.ndim == 2 and yt.shape[1] == 1:
            yt = yt[:, 0]
        if self.regressor is None:
            from .linear_model import LinearRegression
            reg = LinearRegression()
        else:
            reg = copy.deepcopy(self.regressor)
        self.regressor_ = reg.fit(X, yt)
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def predict(self, X):
        pred = np.asarray(self.regressor_.predict(X))
        was_1d = pred.ndim == 1
        p2d = pred[:, None] if was_1d else pred
        if self.transformer_ is not None:
            out = self.transformer_.inverse_transform(p2d)
        elif self.inverse_func is not None:
            out = self.inverse_func(p2d)
        else:
            out = p2d
        return out[:, 0] if was_1d and out.ndim == 2 and out.shape[1] == 1 else out
