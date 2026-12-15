"""Dense Gaussian processes fitted by the native Rust solvers."""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Literal, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _native
from ._base import _array, _Classifier, _integer, _Regressor, _responses, _seed

_Values = NDArray[np.float64]
_Moments = tuple[_Values, _Values]


def _kernel(kernel: Any) -> Any:
    """Translate supported expressions once, keeping both training and prediction in Rust."""
    if kernel is None:
        return _native.GpKernel()
    if isinstance(kernel, _native.GpKernel):
        return kernel
    # Only callers supplying scikit-learn objects need that package installed.
    if type(kernel).__module__ != "sklearn.gaussian_process.kernels":
        raise ValueError("Expected a Gaussian process kernel")
    from sklearn.gaussian_process import kernels  # type: ignore[import-untyped]

    # Exact types matter: Matern inherits from RBF but computes a different kernel.
    kind = type(kernel)
    if kind is kernels.Sum:
        return _kernel(kernel.k1) + _kernel(kernel.k2)
    if kind is kernels.Product:
        return _kernel(kernel.k1) * _kernel(kernel.k2)
    param = {kernels.ConstantKernel: "constant_value", kernels.RBF: "length_scale",
             kernels.WhiteKernel: "noise_level"}.get(kind)
    if param is None:
        raise ValueError("Supported kernels: ConstantKernel, RBF, WhiteKernel, sums and products")
    values = np.atleast_1d(_array(getattr(kernel, param)))
    if values.ndim != 1:
        raise ValueError(f"Expected scalar or vector {param}")
    limits = getattr(kernel, param + "_bounds")
    bounds = None
    if not (isinstance(limits, str) and limits == "fixed"):
        pairs = np.atleast_2d(_array(limits))
        if (pairs.shape not in ((1, 2), (values.size, 2)) or not pairs.size
                or not np.all(pairs == pairs[0])):
            raise ValueError("Expected one shared pair of bounds per kernel or 'fixed'")
        bounds = tuple(pairs[0])
    return _native.GpKernel.leaf(kind.__name__, values.tolist(), bounds)


def _options(optimizer: str | None, copy_X_train: bool, n_jobs: int | None) -> None:
    if optimizer not in (None, "fmin_l_bfgs_b"):
        raise ValueError("Expected optimizer='fmin_l_bfgs_b' or None")
    if not copy_X_train:
        raise ValueError("Native Gaussian processes require copy_X_train=True")
    if n_jobs not in (None, 1):
        raise ValueError("Native Gaussian processes support n_jobs=None or 1")


def _inputs(X: ArrayLike) -> _Values:
    x = _array(X)
    if x.ndim != 2 or not x.size:
        raise ValueError("Expected a nonempty samples-by-features matrix")
    return x


def _outputs(values: _Values) -> _Values:
    """Drop only a singleton target axis, retaining singleton query axes."""
    return values[..., 0] if values.shape[-1] == 1 else values


class GaussianProcessRegressor(_Regressor):
    """Exact regression sharing one training factor across independent targets.

    The default learns both parameters of ConstantKernel() * RBF(). Set
    optimizer=None to keep the supplied values. Accepts scikit-learn RBF,
    ConstantKernel, WhiteKernel and sums/products with shared bounds per leaf.
    Fits and restarts are sequential. Training inputs are always copied.
    """
    _params = ("kernel", "alpha", "optimizer", "n_restarts_optimizer", "normalize_y",
               "copy_X_train", "n_targets", "random_state", "n_jobs")

    def __init__(self, kernel: Any = None, *, alpha: ArrayLike = 1e-10,
                 optimizer: str | None = "fmin_l_bfgs_b", n_restarts_optimizer: int = 0,
                 normalize_y: bool = False, copy_X_train: bool = True, n_targets: int | None = None,
                 random_state: int | None = None, n_jobs: int | None = None) -> None:
        self.kernel, self.alpha, self.optimizer = kernel, alpha, optimizer
        self.n_restarts_optimizer = n_restarts_optimizer
        self.normalize_y, self.copy_X_train = normalize_y, copy_X_train
        self.n_targets, self.random_state, self.n_jobs = n_targets, random_state, n_jobs

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.multi_output = True
        tags.requires_fit = False  # predict() can return the prior.
        return tags

    def fit(self, X: ArrayLike, y: ArrayLike) -> GaussianProcessRegressor:
        _options(self.optimizer, self.copy_X_train, self.n_jobs)
        x = _inputs(X)
        targets, vector = _responses(y)
        if self.n_targets is not None and _integer(self.n_targets, "n_targets", 1) != targets.shape[1]:
            raise ValueError("Number of target columns differs from n_targets")
        alpha = _array(self.alpha)
        if alpha.ndim > 1:
            raise ValueError("Expected scalar alpha or one noise variance per sample")
        scalar = alpha.size == 1
        kernel = _kernel(self.kernel)
        restarts = _integer(self.n_restarts_optimizer, "n_restarts_optimizer", 0)
        optimize = self.optimizer is not None and kernel.n_dims > 0
        # Do not consume a random draw for deterministic fits.
        seeded = self.random_state is not None or (optimize and restarts > 0)
        seed = _seed(self.random_state) if seeded else 0
        settings = (alpha.item() if scalar else 0., bool(self.normalize_y), optimize, restarts, seed)
        model = _native.GpRegression(x, targets, kernel, settings, None if scalar else alpha)
        fitted, value, dual = model.parameters()
        if self.kernel is not None and not isinstance(self.kernel, _native.GpKernel):
            fitted = self.kernel.clone_with_theta(fitted.theta) if optimize else deepcopy(self.kernel)
        self.kernel_, self.log_marginal_likelihood_value_ = fitted, value
        self.alpha_ = dual[:, 0] if vector else dual
        self._vector = vector
        return self._store(model, x)

    @property
    def L_(self) -> _Values:
        """Copy the training Cholesky factor only when explicitly requested."""
        return self._fitted().factor()

    @property
    def X_train_(self) -> _Values:
        return self._fitted().inputs()

    @property
    def y_train_(self) -> _Values:
        y = self._fitted().targets()
        return y[:, 0] if self._vector else y

    def _prior(self, x: _Values, std: bool, cov: bool) -> _Values | _Moments:
        count = 1 if self.n_targets is None else _integer(self.n_targets, "n_targets", 1)
        if not (std or cov):
            # The prior mean is zero regardless of the covariance expression.
            if not np.isfinite(x).all():
                raise ValueError("X must be finite")
            return np.zeros((len(x), count)).squeeze()
        kernel = _kernel(self.kernel)
        prior = kernel(x) if cov else kernel.diag(x)
        if std:
            np.sqrt(prior, out=prior)
        mean = np.zeros((len(x), count)).squeeze()
        return mean, prior if count == 1 else np.repeat(prior[..., None], count, axis=-1)

    @overload
    def predict(self, X: ArrayLike, return_std: Literal[False] = False,
                return_cov: Literal[False] = False) -> _Values: ...
    @overload
    def predict(self, X: ArrayLike, return_std: Literal[True],
                return_cov: Literal[False] = False) -> _Moments: ...
    @overload
    def predict(self, X: ArrayLike, return_std: Literal[False] = False, *,
                return_cov: Literal[True]) -> _Moments: ...
    @overload
    def predict(self, X: ArrayLike, return_std: bool = False, return_cov: bool = False) -> _Values | _Moments: ...

    def predict(self, X: ArrayLike, return_std: bool = False, return_cov: bool = False) -> _Values | _Moments:
        """Predict the prior before fit or posterior after fit, optionally with uncertainty."""
        if return_std and return_cov:
            raise RuntimeError("At most one of return_std or return_cov can be requested")
        x = _inputs(X)
        if not hasattr(self, "_model"):
            return self._prior(x, return_std, return_cov)
        if not (return_std or return_cov):
            return _outputs(self._model.predict(x))
        mean, uncertainty = self._model.predict_cov(x) if return_cov else self._model.predict_std(x)
        return _outputs(mean), _outputs(uncertainty)

    def log_marginal_likelihood(self, theta: ArrayLike | None = None, eval_gradient: bool = False,
                                clone_kernel: bool = True) -> float | tuple[float, _Values]:
        """Return the fitted likelihood or evaluate new log parameters without changing the fit."""
        model = self._fitted()
        if theta is None:
            if eval_gradient:
                raise ValueError("Supply theta to evaluate the gradient")
            return self.log_marginal_likelihood_value_
        if not clone_kernel:
            raise ValueError("The fitted kernel is immutable; use clone_kernel=True")
        value, gradient = model.likelihood(_array(theta), eval_gradient)
        return (value, gradient) if eval_gradient else value


class GaussianProcessClassifier(_Classifier):
    """Logistic Laplace inference for binary and one-vs-rest classification.

    The default kernel is fixed. Use optimizer=None for custom kernel values.
    Hyperparameter search, warm starts and one-vs-one mode are unsupported.
    """
    _params = ("kernel", "optimizer", "n_restarts_optimizer", "max_iter_predict", "warm_start",
               "copy_X_train", "random_state", "multi_class", "n_jobs", "tol")

    def __init__(self, kernel: Any = None, *, optimizer: str | None = "fmin_l_bfgs_b",
                 n_restarts_optimizer: int = 0, max_iter_predict: int = 100, warm_start: bool = False,
                 copy_X_train: bool = True, random_state: int | None = None,
                 multi_class: str = "one_vs_rest", n_jobs: int | None = None, tol: float = 1e-10) -> None:
        self.kernel, self.optimizer, self.n_restarts_optimizer = kernel, optimizer, n_restarts_optimizer
        self.max_iter_predict, self.warm_start, self.tol = max_iter_predict, warm_start, tol
        self.copy_X_train, self.random_state = copy_X_train, random_state
        self.multi_class, self.n_jobs = multi_class, n_jobs

    def fit(self, X: ArrayLike, y: ArrayLike) -> GaussianProcessClassifier:
        _options(self.optimizer, self.copy_X_train, self.n_jobs)
        if self.random_state is not None:
            _seed(self.random_state)
        kernel = _kernel(self.kernel)
        if self.kernel is not None and kernel.n_dims and self.optimizer is not None:
            raise ValueError("Use optimizer=None for fixed-kernel classification")
        if _integer(self.n_restarts_optimizer, "n_restarts_optimizer", 0) or self.warm_start:
            raise ValueError("Classification supports neither optimizer restarts nor warm_start")
        if self.multi_class != "one_vs_rest":
            raise ValueError("Only multi_class='one_vs_rest' is supported")
        x = _inputs(X)
        classes, codes = self._labels(y)
        steps = _integer(self.max_iter_predict, "max_iter_predict", 1)
        model = _native.GpClassification(x, codes, kernel, steps, float(self.tol))
        fitted, value = model.parameters()
        if self.kernel is not None and not isinstance(self.kernel, _native.GpKernel):
            if len(classes) == 2:
                fitted = deepcopy(self.kernel)
            else:
                from sklearn.gaussian_process.kernels import CompoundKernel  # type: ignore[import-untyped]
                fitted = CompoundKernel([deepcopy(self.kernel) for _ in classes])
        self.kernel_, self.log_marginal_likelihood_value_ = fitted, value
        self.classes_, self.n_classes_ = classes, len(classes)
        return self._store(model, x)

    def predict_proba(self, X: ArrayLike) -> _Values:
        return self._fitted().predict_proba(_inputs(X))

    def latent_mean_and_variance(self, X: ArrayLike) -> _Moments:
        """Return binary latent moments before the logistic link."""
        model = self._fitted()
        if self.n_classes_ != 2:
            raise ValueError("Latent moments are only available for binary classification")
        mean, variance = model.latent(_inputs(X))
        return mean[:, 0], variance[:, 0]

    def log_marginal_likelihood(self) -> float:
        """Mean approximate log evidence across the fitted binary tasks."""
        self._fitted()
        return self.log_marginal_likelihood_value_
