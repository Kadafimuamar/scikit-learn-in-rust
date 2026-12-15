"""Linear regression and classification with dense or sparse prediction."""
import warnings
from numbers import Real

import numpy as np

from . import _native
from ._base import (_array, _class_factors, _Classifier, _Estimator, _features, _integer,
                    _parallel_limit, _Regressor, _responses, _seed)
from ._stochastic import Perceptron, SGDClassifier, SGDOneClassSVM, SGDRegressor
from .model_selection import _native_cv


class _Linear(_Regressor, _Estimator):
    def _linear(self, model, x):
        weights, self.intercept_ = model.parameters()
        self.coef_ = np.asarray(weights)
        return self._store(model, x)

    def predict(self, X):
        return self._fitted().predict(_features(X))


class LinearRegression(_Linear):
    """Weighted least squares via thin SVD for arrays or matrix-free LSQR for CSR."""
    _sparse_input = True
    _params = ("fit_intercept", "tol")

    def __init__(self, *, fit_intercept=True, tol=1e-6):
        self.fit_intercept, self.tol = fit_intercept, tol

    def fit(self, X, y, sample_weight=None):
        x = _features(X)
        targets, single = _responses(y)
        w = None if sample_weight is None else _array(sample_weight)
        return self._linear(_native.least_squares(x, targets, single, self.fit_intercept, self.tol, w), x)


class HuberRegressor(_Linear):
    """Huber regression with an estimated noise scale and bounded residual influence."""
    _sparse_input = True
    _params = ("epsilon", "max_iter", "alpha", "warm_start", "fit_intercept", "tol")

    def __init__(self, *, epsilon=1.35, max_iter=100, alpha=.0001, warm_start=False,
                 fit_intercept=True, tol=1e-5):
        self.epsilon, self.max_iter, self.alpha = epsilon, max_iter, alpha
        self.warm_start, self.fit_intercept, self.tol = warm_start, fit_intercept, tol

    def fit(self, X, y, sample_weight=None):
        x = _features(X)
        previous = getattr(self, "_model", None) if self.warm_start else None
        settings = (self.epsilon, self.alpha, self.fit_intercept, _integer(self.max_iter, "max_iter", 1), self.tol)
        w = None if sample_weight is None else _array(sample_weight)
        result = _native.huber(x, _targets(y, single=True)[0], settings, w, previous)
        (model, self.scale_, self.outliers_, self.n_iter_, self.converged_,
         self.gradient_norm_, self.loss_) = result
        if not self.converged_ and self.n_iter_ == self.max_iter:
            warnings.warn("Huber regression reached max_iter", RuntimeWarning, stacklevel=2)
        return self._linear(model, x)


class QuantileRegressor(_Linear):
    """Minimize weighted pinball loss with an L1 penalty on slopes."""
    _sparse_input = True
    _params = ("quantile", "alpha", "fit_intercept", "max_iter", "tol")

    def __init__(self, *, quantile=.5, alpha=1., fit_intercept=True, max_iter=10000, tol=1e-10):
        self.quantile, self.alpha, self.fit_intercept = quantile, alpha, fit_intercept
        self.max_iter, self.tol = max_iter, tol

    def fit(self, X, y, sample_weight=None):
        x = _features(X)
        settings = (self.quantile, self.alpha, self.fit_intercept, _integer(self.max_iter, "max_iter", 1), self.tol)
        w = None if sample_weight is None else _array(sample_weight)
        result = _native.quantile_regression(x, _targets(y, single=True)[0], settings, w)
        if not result[2]:
            warnings.warn("Quantile regression reached max_iter", RuntimeWarning, stacklevel=2)
        model, self.n_iter_, self.converged_, self.objective_, self.dual_, self.max_violation_ = result
        return self._linear(model, x)


class RANSACRegressor(_Regressor, _Estimator):
    """Random sample consensus with a weighted linear least-squares estimator."""
    _sparse_input = True
    _params = ("estimator", "min_samples", "residual_threshold", "max_trials", "max_skips",
               "stop_n_inliers", "stop_score", "stop_probability", "loss", "random_state")

    def __init__(self, estimator=None, *, min_samples=None, residual_threshold=None, max_trials=100,
                 max_skips=np.inf, stop_n_inliers=np.inf, stop_score=np.inf, stop_probability=.99,
                 loss="absolute_error", random_state=None):
        self.estimator, self.min_samples = estimator, min_samples
        self.residual_threshold, self.max_trials, self.max_skips = residual_threshold, max_trials, max_skips
        self.stop_n_inliers, self.stop_score = stop_n_inliers, stop_score
        self.stop_probability, self.loss, self.random_state = stop_probability, loss, random_state

    def fit(self, X, y, sample_weight=None):
        if self.estimator is not None and type(self.estimator) is not LinearRegression:
            raise ValueError("The native RANSAC estimator must be LinearRegression")
        if self.loss not in ("absolute_error", "squared_error"):
            raise ValueError("Unknown residual loss")
        x = _features(X)
        targets, single = _responses(y)
        estimator = LinearRegression() if self.estimator is None else LinearRegression(**self.estimator.get_params())
        k = self.min_samples
        if k is not None:
            k = int(np.ceil(x.shape[0] * k)) if 0 < k < 1 else _integer(k, "min_samples", 1)
        sampling = (k, self.residual_threshold, self.loss == "squared_error",
                    estimator.fit_intercept, estimator.tol, _seed(self.random_state))
        stopping = (_integer(self.max_trials, "max_trials", 1),
                    None if self.max_skips == np.inf else _integer(self.max_skips, "max_skips", 0),
                    None if self.stop_n_inliers == np.inf else _integer(self.stop_n_inliers, "stop_n_inliers", 0),
                    self.stop_score, self.stop_probability)
        w = None if sample_weight is None else _array(sample_weight)
        result = _native.ransac(x, targets, single, sampling, stopping, w)
        (model, self.inlier_mask_, self.residual_threshold_, self.n_trials_,
         self.n_skips_no_inliers_, self.n_skips_invalid_data_) = result
        self.n_skips_invalid_model_ = 0
        self.estimator_ = estimator._linear(model, x)
        return self._store(self.estimator_, x)

    def predict(self, X):
        return self._fitted().predict(X)


class TheilSenRegressor(_Linear):
    """Spatial median of exhaustive or reproducibly sampled least-squares solutions."""
    _params = ("fit_intercept", "max_subpopulation", "n_subsamples", "max_iter", "tol", "random_state")

    def __init__(self, *, fit_intercept=True, max_subpopulation=1e4, n_subsamples=None,
                 max_iter=300, tol=1e-3, random_state=None):
        self.fit_intercept, self.max_subpopulation = fit_intercept, max_subpopulation
        self.n_subsamples, self.max_iter, self.tol = n_subsamples, max_iter, tol
        self.random_state = random_state

    def fit(self, X, y):
        x = _array(X)
        if not np.isfinite(self.max_subpopulation) or self.max_subpopulation < 1:
            raise ValueError("max_subpopulation must be at least one")
        k = None if self.n_subsamples is None else _integer(self.n_subsamples, "n_subsamples", 1)
        options = (self.fit_intercept, k, _integer(self.max_iter, "max_iter", 1), self.tol)
        result = _native.theil_sen(x, _targets(y, single=True)[0], int(self.max_subpopulation),
                                   _seed(self.random_state), options)
        model, self.n_subpopulation_, self.breakdown_, self.n_iter_, self.converged_ = result
        if not self.converged_:
            warnings.warn("Spatial median reached max_iter", RuntimeWarning, stacklevel=2)
        return self._linear(model, x)


class Ridge(_Linear):
    """Weighted ridge; dense single-output batches also support partial_fit."""
    _sparse_input = True
    _params = ("alpha", "fit_intercept")

    def __init__(self, alpha=1.0, *, fit_intercept=True):
        self.alpha, self.fit_intercept = alpha, fit_intercept

    def fit(self, X, y, sample_weight=None):
        targets, single = _responses(y)
        if single and self.fit_intercept and self.alpha > 0 and sample_weight is None and not hasattr(X, "tocsr"):
            x = _array(X)
            if x.ndim == 2 and x.shape[1] <= max(256, x.shape[0]):
                return self._start(x, targets[:, 0])
        x = _features(X)
        w = None if sample_weight is None else _array(sample_weight)
        model = _native.ridge(x, targets, single, self.alpha, self.fit_intercept, w)
        self._stats = None
        return self._linear(model, x)

    def _start(self, x, y):
        stats = _native.NormalEquations(x, y)
        model = stats.solve(self.alpha)
        self._stats = stats
        return self._linear(model, x)

    def partial_fit(self, X, y):
        if not np.isfinite(self.alpha) or self.alpha <= 0 or not self.fit_intercept:
            raise ValueError("Streaming ridge requires positive finite alpha and an intercept")
        y = _array(y)
        if hasattr(X, "tocsr") or y.ndim != 1:
            raise ValueError("Streaming ridge requires dense data and a target vector")
        x = _array(X)
        if not hasattr(self, "_model"):
            return self._start(x, y)
        if self._stats is None:
            raise ValueError("Start a new estimator with partial_fit to retain streaming statistics")
        self._stats.update(x, y)
        return self._linear(self._stats.solve(self.alpha), x)


class _RidgeGrid:
    def _grid(self, X, y, groups):
        cv = _native_cv(self.cv, X, y, groups, default=None)
        alphas = _array(self.alphas)
        if alphas.ndim != 1:
            raise ValueError("Expected a vector of penalties")
        return alphas.tolist(), self.fit_intercept, cv, self.store_cv_results

    def _results(self, results, single=False):
        alpha, best, self.scores_, errors = results
        self.alpha_ = alpha.item() if alpha.size == 1 else alpha
        self.best_score_ = best.item() if best.size == 1 else best
        if errors is None:
            self.__dict__.pop("cv_results_", None)
        else:
            self.cv_results_ = errors[:, 0, :] if single else errors


class RidgeCV(_RidgeGrid, _Linear):
    """Select by exact leave-one-out error (cv=None) or mean validation R²."""
    _sparse_input = True
    _params = ("alphas", "fit_intercept", "cv", "store_cv_results", "alpha_per_target")

    def __init__(self, alphas=(.1, 1., 10.), *, fit_intercept=True, cv=None,
                 store_cv_results=False, alpha_per_target=False):
        self.alphas, self.fit_intercept, self.cv = alphas, fit_intercept, cv
        self.store_cv_results, self.alpha_per_target = store_cv_results, alpha_per_target

    def fit(self, X, y, sample_weight=None, *, groups=None):
        x = _features(X)
        targets, single = _responses(y)
        w = None if sample_weight is None else _array(sample_weight)
        grid = self._grid(X, y, groups)
        model, results = _native.ridge_cv(x, targets, single, grid, self.alpha_per_target, w)
        self._results(results, single)
        return self._linear(model, x)


def _linear_weights(classes, codes, class_weight, sample_weight):
    w = None if sample_weight is None else _array(sample_weight)
    if w is not None and w.shape != codes.shape:
        raise ValueError("Expected one sample weight per row")
    if isinstance(class_weight, dict):
        factors = _array(_class_factors(classes, class_weight))[codes]
        w = factors if w is None else w * factors
    elif class_weight not in (None, "balanced"):
        raise ValueError("Expected None, 'balanced' or a class-weight dictionary")
    return w


class _RidgeLabels(_Classifier, _Estimator):
    def _fit(self, X, y, sample_weight, grid=None):
        x = _features(X)
        classes, codes = self._labels(y)
        w = _linear_weights(classes, codes, self.class_weight, sample_weight)
        balanced = self.class_weight == "balanced"
        if grid is None:
            model = _native.Margins(x, codes, self.alpha, self.fit_intercept, balanced, w)
        else:
            model, results = _native.Margins.select(x, codes, grid, balanced, w)
            self._results(results)
        self.classes_ = classes
        self.coef_, self.intercept_ = model.weights(), model.intercept()
        return self._store(model, x)

    def decision_function(self, X):
        scores = self._fitted().decision(_features(X))
        return scores[:, 0] if scores.shape[1] == 1 else scores

    def predict(self, X):
        codes = self._fitted().predict(_features(X))
        return self.classes_[codes]


class RidgeClassifier(_RidgeLabels):
    """Ridge on signed binary or one-vs-rest targets."""
    _sparse_input = True
    _params = ("alpha", "fit_intercept", "class_weight")

    def __init__(self, alpha=1., *, fit_intercept=True, class_weight=None):
        self.alpha, self.fit_intercept, self.class_weight = alpha, fit_intercept, class_weight

    def fit(self, X, y, sample_weight=None):
        return self._fit(X, y, sample_weight)


class RidgeClassifierCV(_RidgeGrid, _RidgeLabels):
    """Select by deleted squared margin error or mean validation accuracy."""
    _sparse_input = True
    _params = ("alphas", "fit_intercept", "cv", "class_weight", "store_cv_results")

    def __init__(self, alphas=(.1, 1., 10.), *, fit_intercept=True, cv=None,
                 class_weight=None, store_cv_results=False):
        self.alphas, self.fit_intercept, self.cv = alphas, fit_intercept, cv
        self.class_weight, self.store_cv_results = class_weight, store_cv_results

    def fit(self, X, y, sample_weight=None, *, groups=None):
        return self._fit(X, y, sample_weight, self._grid(X, y, groups))


class _Bayesian(_Regressor, _Estimator):
    _params = ("max_iter", "tol", "alpha_1", "alpha_2", "lambda_1", "lambda_2",
               "compute_score", "fit_intercept")

    def __init__(self, max_iter, tol, alpha_1, alpha_2, lambda_1, lambda_2,
                 compute_score, fit_intercept):
        self.max_iter, self.tol = max_iter, tol
        self.alpha_1, self.alpha_2 = alpha_1, alpha_2
        self.lambda_1, self.lambda_2 = lambda_1, lambda_2
        self.compute_score, self.fit_intercept = compute_score, fit_intercept

    def _fit(self, X, y, init, weights=None):
        x = _array(X)
        settings = (_integer(self.max_iter, "max_iter", 1), self.tol, self.fit_intercept, self.compute_score)
        priors = (self.alpha_1, self.alpha_2, self.lambda_1, self.lambda_2)
        w = None if weights is None else _array(weights)
        model = _native.Posterior(x, _array(y), settings, priors, init, w)
        coef, self.intercept_, offset = model.parameters()
        self.coef_, self.X_offset_ = np.asarray(coef), np.asarray(offset)
        self.X_scale_ = np.ones(x.shape[1])
        self.alpha_, penalty, self.n_iter_, scores = model.diagnostics()
        self.lambda_ = penalty[0] if init[2] is None else np.asarray(penalty)
        self.scores_ = np.asarray(scores)
        return self._store(model, x)

    @property
    def sigma_(self):
        """Materialize the active covariance only when requested."""
        if not hasattr(self, "_model"):
            raise AttributeError("Call fit before reading sigma_")
        return self._model.covariance()

    def predict(self, X, return_std=False):
        mean, std = self._fitted().predict(_array(X), return_std)
        return (mean, std) if return_std else mean


class BayesianRidge(_Bayesian):
    """Learn one regularizer and estimate observation and coefficient uncertainty."""
    _params = _Bayesian._params + ("alpha_init", "lambda_init")

    def __init__(self, *, max_iter=300, tol=1e-3, alpha_1=1e-6, alpha_2=1e-6,
                 lambda_1=1e-6, lambda_2=1e-6, alpha_init=None, lambda_init=None,
                 compute_score=False, fit_intercept=True):
        super().__init__(max_iter, tol, alpha_1, alpha_2, lambda_1, lambda_2, compute_score, fit_intercept)
        self.alpha_init, self.lambda_init = alpha_init, lambda_init

    def fit(self, X, y, sample_weight=None):
        return self._fit(X, y, (self.alpha_init, self.lambda_init, None), sample_weight)


class ARDRegression(_Bayesian):
    """Learn and prune per-feature precisions by automatic relevance determination."""
    _params = _Bayesian._params + ("threshold_lambda",)

    def __init__(self, *, max_iter=300, tol=1e-3, alpha_1=1e-6, alpha_2=1e-6,
                 lambda_1=1e-6, lambda_2=1e-6, threshold_lambda=1e4,
                 compute_score=False, fit_intercept=True):
        super().__init__(max_iter, tol, alpha_1, alpha_2, lambda_1, lambda_2, compute_score, fit_intercept)
        self.threshold_lambda = threshold_lambda

    def fit(self, X, y):
        if self.threshold_lambda is None:
            raise ValueError("threshold_lambda must be nonnegative")
        return self._fit(X, y, (None, None, self.threshold_lambda))


class _Generalized(_Linear):
    _params = ("alpha", "l1_ratio", "fit_intercept", "solver", "max_iter", "tol", "warm_start")
    link = "log"

    def __init__(self, *, alpha=1., l1_ratio=0., fit_intercept=True, solver="auto",
                 max_iter=100, tol=1e-4, warm_start=False):
        self.alpha, self.l1_ratio = alpha, l1_ratio
        self.fit_intercept, self.solver = fit_intercept, solver
        self.max_iter, self.tol, self.warm_start = max_iter, tol, warm_start

    def fit(self, X, y, sample_weight=None):
        if self.solver not in ("auto", "lbfgs") or (self.solver == "lbfgs" and self.l1_ratio):
            raise ValueError("Use solver='auto' for elastic net or 'lbfgs' for L2 only")
        x = _features(X)
        w = None if sample_weight is None else _array(sample_weight)
        previous = getattr(self, "_model", None) if self.warm_start else None
        settings = (self.alpha, self.l1_ratio, self.fit_intercept,
                    _integer(self.max_iter, "max_iter", 1), self.tol)
        model = _native.Glm(x, _array(y), (self.power, self.link), settings, w, previous)
        steps, converged, gradient, loss = model.diagnostics()
        if not converged:
            warnings.warn(f"Stopped after {steps} steps with gradient norm {gradient:.3g}",
                          RuntimeWarning, stacklevel=2)
        self.solver_ = "owl-qn" if self.alpha * self.l1_ratio else "lbfgs"
        self.n_iter_, self.converged_ = steps, converged
        self.gradient_norm_, self.loss_ = gradient, loss
        return self._linear(model, x)

    def score(self, X, y, sample_weight=None):
        """Weighted fraction of deviance explained (D²)."""
        w = None if sample_weight is None else _array(sample_weight)
        return self._fitted().score(_features(X), _array(y), w)


class PoissonRegressor(_Generalized):
    """Log-link regression for counts and rates, with optional exposure weights."""
    _sparse_input = True
    power = 1.


class GammaRegressor(_Generalized):
    """Log-link regression for positive, continuous targets."""
    _sparse_input = True
    power = 2.


class TweedieRegressor(_Generalized):
    """Elastic-net GLM. Automatic link is log for positive powers, identity otherwise."""
    _sparse_input = True
    _params = _Generalized._params + ("power", "link")

    def __init__(self, *, power=0., alpha=1., l1_ratio=0., fit_intercept=True, link="auto",
                 solver="auto", max_iter=100, tol=1e-4, warm_start=False):
        super().__init__(alpha=alpha, l1_ratio=l1_ratio, fit_intercept=fit_intercept, solver=solver,
                         max_iter=max_iter, tol=tol, warm_start=warm_start)
        self.power, self.link = power, link


class _Coordinate(_Linear):
    _joint = False

    def _inputs(self, X, y, sample_weight):
        y = _array(y)
        if not self._joint and y.ndim == 2 and y.shape[1] == 1:
            y = y[:, 0]
        if y.ndim != (2 if self._joint else 1):
            raise ValueError("Expected a target matrix" if self._joint else "Expected a target vector")
        w = None if sample_weight is None else _array(sample_weight)
        if w is not None and w.ndim != 1:
            raise ValueError("Expected one sample weight per row")
        return _features(X), y, w

    def _finish(self, x, fit):
        model, steps, gap, converged = fit
        if not converged:
            warnings.warn(f"Coordinate descent reached max_iter with dual gap {gap:.3g}",
                          RuntimeWarning, stacklevel=3)
        self.n_iter_, self.dual_gap_, self.converged_ = steps, gap, converged
        return self._linear(model, x)


class ElasticNet(_Coordinate):
    """Cyclic coordinate descent for positive alpha and a mix of L1 and L2 penalties."""
    _sparse_input = True
    _params = ("alpha", "l1_ratio", "fit_intercept", "max_iter", "tol", "positive")

    def __init__(self, alpha=1.0, *, l1_ratio=0.5, fit_intercept=True, max_iter=1000,
                 tol=1e-4, positive=False):
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.tol = tol
        self.positive = positive

    def fit(self, X, y, sample_weight=None):
        x, y, w = self._inputs(X, y, sample_weight)
        settings = (self.alpha, self.l1_ratio, self.fit_intercept,
                    _integer(self.max_iter, "max_iter", 1), self.tol)
        if self._joint:
            fit = _native.Joint.coordinate(x, y, settings, w)
        else:
            fit = _native.Linear.coordinate(x, y, settings + (self.positive,), w)
        return self._finish(x, fit)


class Lasso(ElasticNet):
    """Cyclic L1-penalized regression with dense or compressed sparse inputs."""
    _sparse_input = True
    _params = ("alpha", "fit_intercept", "max_iter", "tol", "positive")

    def __init__(self, alpha=1.0, *, fit_intercept=True, max_iter=1000, tol=1e-4, positive=False):
        super().__init__(alpha, l1_ratio=1.0, fit_intercept=fit_intercept,
                         max_iter=max_iter, tol=tol, positive=positive)


class MultiTaskElasticNet(ElasticNet):
    """Joint regression with a feature-wise Euclidean norm penalty."""
    _sparse_input = True
    _params = ("alpha", "l1_ratio", "fit_intercept", "max_iter", "tol")
    _joint = True

    def __init__(self, alpha=1., *, l1_ratio=.5, fit_intercept=True, max_iter=1000, tol=1e-4):
        super().__init__(alpha, l1_ratio=l1_ratio, fit_intercept=fit_intercept,
                         max_iter=max_iter, tol=tol)


class MultiTaskLasso(MultiTaskElasticNet):
    """Select a shared set of features across related targets."""
    _sparse_input = True
    _params = ("alpha", "fit_intercept", "max_iter", "tol")

    def __init__(self, alpha=1., *, fit_intercept=True, max_iter=1000, tol=1e-4):
        super().__init__(alpha, l1_ratio=1., fit_intercept=fit_intercept, max_iter=max_iter, tol=tol)


class ElasticNetCV(_Coordinate):
    """Select penalties by mean validation MSE on K-fold or supplied splits."""
    _sparse_input = True
    _params = ("l1_ratio", "eps", "alphas", "fit_intercept", "max_iter", "tol", "cv",
               "positive", "n_jobs")

    def __init__(self, *, l1_ratio=.5, eps=1e-3, alphas=100, fit_intercept=True, max_iter=1000,
                 tol=1e-4, cv=None, positive=False, n_jobs=None):
        self.l1_ratio, self.eps, self.alphas = l1_ratio, eps, alphas
        self.fit_intercept, self.max_iter, self.tol = fit_intercept, max_iter, tol
        self.cv, self.positive, self.n_jobs = cv, positive, n_jobs

    def fit(self, X, y, sample_weight=None, *, groups=None):
        cv = _native_cv(self.cv, X, y, groups)
        x, y, w = self._inputs(X, y, sample_weight)
        parallel = _parallel_limit(self.n_jobs, cv if isinstance(cv, int) else len(cv))
        settings = (cv, parallel, self.fit_intercept, _integer(self.max_iter, "max_iter", 1),
                    self.tol, self.positive)
        ratios = np.atleast_1d(_array(self.l1_ratio))
        auto = isinstance(self.alphas, (int, np.integer))
        fixed = None if auto else _array(self.alphas)
        if ratios.ndim != 1 or (fixed is not None and fixed.ndim != 1):
            raise ValueError("Expected one-dimensional penalty grids")
        count = _integer(self.alphas, "alphas", 1) if auto else 0
        grid = (ratios.tolist(), None if auto else fixed.tolist(), count, self.eps)
        fit, alpha, ratio, grids, scores = _native.coordinate_path(x, y, grid, settings, w)
        self._finish(x, fit)
        self.alpha_ = alpha
        if "l1_ratio" in self._params:
            self.l1_ratio_ = ratio
        self.alphas_ = np.stack(grids) if auto and len(grids) > 1 else grids[0]
        self.mse_path_ = np.squeeze(np.stack(scores))
        return self


class LassoCV(ElasticNetCV):
    """L1-only regression with a warm-started penalty path per fold."""
    _sparse_input = True
    _params = ("eps", "alphas", "fit_intercept", "max_iter", "tol", "cv", "positive", "n_jobs")

    def __init__(self, *, eps=1e-3, alphas=100, fit_intercept=True, max_iter=1000,
                 tol=1e-4, cv=None, positive=False, n_jobs=None):
        super().__init__(l1_ratio=1., eps=eps, alphas=alphas, fit_intercept=fit_intercept,
                         max_iter=max_iter, tol=tol, cv=cv, positive=positive, n_jobs=n_jobs)


class MultiTaskElasticNetCV(ElasticNetCV):
    """Choose the group penalty and L2 mixture for a target matrix."""
    _sparse_input = True
    _params = ("l1_ratio", "eps", "alphas", "fit_intercept", "max_iter", "tol", "cv", "n_jobs")
    _joint = True

    def __init__(self, *, l1_ratio=.5, eps=1e-3, alphas=100, fit_intercept=True,
                 max_iter=1000, tol=1e-4, cv=None, n_jobs=None):
        super().__init__(l1_ratio=l1_ratio, eps=eps, alphas=alphas, fit_intercept=fit_intercept,
                         max_iter=max_iter, tol=tol, cv=cv, n_jobs=n_jobs)


class MultiTaskLassoCV(MultiTaskElasticNetCV):
    """Choose the shared feature penalty by cross-validation."""
    _sparse_input = True
    _params = ("eps", "alphas", "fit_intercept", "max_iter", "tol", "cv", "n_jobs")

    def __init__(self, *, eps=1e-3, alphas=100, fit_intercept=True, max_iter=1000,
                 tol=1e-4, cv=None, n_jobs=None):
        super().__init__(l1_ratio=1., eps=eps, alphas=alphas, fit_intercept=fit_intercept,
                         max_iter=max_iter, tol=tol, cv=cv, n_jobs=n_jobs)


def _targets(y, *, single=False):
    y = _array(y)
    if y.ndim == 1:
        return [y]
    if y.ndim != 2 or not y.shape[1] or (single and y.shape[1] != 1):
        raise ValueError("Expected a target vector" if single else "Expected a target vector or matrix")
    return list(y.T)


def _one(values):
    return values[0] if len(values) == 1 else list(values)


class _Independent(_Regressor, _Estimator):
    """Fit one support per target; each fit borrows the same native feature matrix."""
    def _finish(self, x, models):
        weights, offsets = zip(*(m.parameters() for m in models))
        self.coef_ = np.asarray(_one(weights))
        self.intercept_ = offsets[0] if len(models) == 1 else np.asarray(offsets)
        return self._store(models, x)

    def predict(self, X):
        x = _features(X)
        results = [m.predict(x) for m in self._fitted()]
        return results[0] if len(results) == 1 else np.column_stack(results)


def _budget(value):
    return None if value is None else _integer(value, "n_nonzero_coefs", 1)


class OrthogonalMatchingPursuit(_Independent):
    """Greedy least squares with either a feature budget or a residual energy limit."""
    _params = ("n_nonzero_coefs", "tol", "fit_intercept")

    def __init__(self, *, n_nonzero_coefs=None, tol=None, fit_intercept=True):
        self.n_nonzero_coefs, self.tol, self.fit_intercept = n_nonzero_coefs, tol, fit_intercept

    def fit(self, X, y):
        x = _features(X)
        count = _budget(self.n_nonzero_coefs)
        settings = (count, self.tol, self.fit_intercept)
        fits = [_native.pursuit(x, col, settings, False) for col in _targets(y)]
        self.n_nonzero_coefs_ = None if self.tol is not None else (count or max(1, x.shape[1] // 10))
        self.n_iter_ = _one([f[1] for f in fits])
        return self._finish(x, [f[0] for f in fits])


def orthogonal_mp(X, y, *, n_nonzero_coefs=None, tol=None, return_path=False, return_n_iter=False):
    """Solve without an intercept. Multi-target paths end at the last shared step."""
    x = _features(X)
    settings = (_budget(n_nonzero_coefs), tol, False)
    fits = [_native.pursuit(x, col, settings, return_path) for col in _targets(y)]
    steps = [f[1] for f in fits]
    if return_path:
        length = min(steps)
        weights = np.stack([f[2][:, :length] for f in fits], axis=1)
    else:
        weights = np.asarray([f[0].parameters()[0] for f in fits]).T
    weights = weights.squeeze()
    return (weights, _one(steps)) if return_n_iter else weights


class OrthogonalMatchingPursuitCV(_Linear):
    """Choose the number of active features by cross-validation."""
    _params = ("fit_intercept", "max_iter", "cv")

    def __init__(self, *, fit_intercept=True, max_iter=None, cv=None):
        self.fit_intercept, self.max_iter, self.cv = fit_intercept, max_iter, cv

    def fit(self, X, y, *, groups=None):
        x = _features(X)
        limit = None if self.max_iter is None else _integer(self.max_iter, "max_iter", 0) or None
        cv = _native_cv(self.cv, X, y, groups)
        result = _native.pursuit_cv(x, _targets(y, single=True)[0], cv,
                                    self.fit_intercept, limit)
        model, self.n_iter_, self.n_nonzero_coefs_, self.mse_path_ = result
        return self._linear(model, x)


def lars_path(X, y, *, max_iter=500, alpha_min=0., method="lar", return_path=True,
              return_n_iter=False, positive=False):
    """Least-angle or Lasso knots for an uncentered design, including the zero solution."""
    if method not in ("lar", "lasso"):
        raise ValueError("method must be 'lar' or 'lasso'")
    options = (False, _integer(max_iter, "max_iter", 1), positive)
    model = _native.Angle(_features(X), _targets(y, single=True)[0], options,
                          method == "lasso", alpha_min)
    alphas, active = model.knots()
    result = ((alphas, active, model.coefficients()) if return_path
              else (alphas[-1:], active, model.parameters()[0]))
    return result + (len(alphas) - 1,) if return_n_iter else result


class _Angle(_Independent):
    _lasso = False
    positive = False
    fit_path = True

    def _knots(self, x, models):
        alphas, active = zip(*(m.knots() for m in models))
        self.n_iter_ = _one([len(a) - 1 for a in alphas])
        if self.fit_path:
            self.alphas_, self.active_ = _one(alphas), _one(active)
        else:
            self.alphas_ = _one([a[-1:] for a in alphas])
            self.__dict__.pop("active_", None)
        return self._finish(x, models)

    @property
    def coef_path_(self):
        """Expand the sparse knots only on request."""
        if not hasattr(self, "active_"):
            raise AttributeError("Fit with fit_path=True to access coef_path_")
        return _one([m.coefficients() for m in self._model])

    def fit(self, X, y):
        x = _features(X)
        if self._lasso:
            steps, alpha = _integer(self.max_iter, "max_iter", 1), self.alpha
        else:
            steps, alpha = _integer(self.n_nonzero_coefs, "n_nonzero_coefs", 1), 0.
        settings = (self.fit_intercept, steps, self.positive)
        models = [_native.Angle(x, col, settings, self._lasso, alpha) for col in _targets(y)]
        return self._knots(x, models)


class Lars(_Angle):
    """Least-angle regression, with one path per target."""
    _params = ("fit_intercept", "n_nonzero_coefs", "fit_path")

    def __init__(self, *, fit_intercept=True, n_nonzero_coefs=500, fit_path=True):
        self.fit_intercept, self.n_nonzero_coefs, self.fit_path = fit_intercept, n_nonzero_coefs, fit_path


class LassoLars(_Angle):
    """Trace the least-angle Lasso path to the requested penalty."""
    _params = ("alpha", "fit_intercept", "max_iter", "fit_path", "positive")
    _lasso = True

    def __init__(self, alpha=1., *, fit_intercept=True, max_iter=500, fit_path=True, positive=False):
        self.alpha, self.fit_intercept, self.max_iter = alpha, fit_intercept, max_iter
        self.fit_path, self.positive = fit_path, positive


class LarsCV(_Angle):
    """Compare least-angle paths at the union of the validation knots."""
    _params = ("fit_intercept", "max_iter", "max_n_alphas", "cv")

    def __init__(self, *, fit_intercept=True, max_iter=500, max_n_alphas=1000, cv=None):
        self.fit_intercept, self.max_iter = fit_intercept, max_iter
        self.max_n_alphas, self.cv = max_n_alphas, cv

    def fit(self, X, y, *, groups=None):
        x = _features(X)
        settings = (self.fit_intercept, _integer(self.max_iter, "max_iter", 1), self.positive)
        cv = _native_cv(self.cv, X, y, groups)
        result = _native.Angle.select(x, _targets(y, single=True)[0], settings, self._lasso,
                                      cv, _integer(self.max_n_alphas, "max_n_alphas", 1))
        model, self.alpha_, self.cv_alphas_, self.mse_path_ = result
        return self._knots(x, [model])


class LassoLarsCV(LarsCV):
    """Choose an L1 penalty using the fold-wise least-angle paths."""
    _params = LarsCV._params + ("positive",)
    _lasso = True

    def __init__(self, *, fit_intercept=True, max_iter=500, max_n_alphas=1000, cv=None, positive=False):
        super().__init__(fit_intercept=fit_intercept, max_iter=max_iter, max_n_alphas=max_n_alphas, cv=cv)
        self.positive = positive


class LassoLarsIC(_Linear):
    """Select a Lasso knot by the Akaike or Bayesian information criterion."""
    _params = ("criterion", "fit_intercept", "max_iter", "positive", "noise_variance")

    def __init__(self, criterion="aic", *, fit_intercept=True, max_iter=500,
                 positive=False, noise_variance=None):
        self.criterion, self.fit_intercept, self.max_iter = criterion, fit_intercept, max_iter
        self.positive, self.noise_variance = positive, noise_variance

    def fit(self, X, y):
        if self.criterion not in ("aic", "bic"):
            raise ValueError("criterion must be 'aic' or 'bic'")
        x = _features(X)
        settings = (self.fit_intercept, _integer(self.max_iter, "max_iter", 1), self.positive)
        result = _native.angle_ic(x, _targets(y, single=True)[0], settings,
                                  self.criterion == "bic", self.noise_variance)
        model, self.alpha_, self.alphas_, self.criterion_, self.noise_variance_, self.n_iter_ = result
        return self._linear(model, x)


class LogisticRegression(_Classifier, _Estimator):
    """Binary logistic or multinomial softmax regression with an L2 penalty.

    Uses L-BFGS on dense or sparse features. Specify alpha (scikit-learn 1.10)
    or the older inverse strength C. Use class weights or 'balanced'.
    """
    _sparse_input = True
    _params = ("alpha", "C", "fit_intercept", "max_iter", "tol", "class_weight")

    def __init__(self, *, alpha=1.0, C="deprecated", fit_intercept=True, max_iter=100,
                 tol=1e-4, class_weight=None):
        self.alpha = alpha
        self.C = C
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.tol = tol
        self.class_weight = class_weight

    def fit(self, X, y, sample_weight=None):
        alpha = self.alpha
        if self.C != "deprecated":
            if alpha != 1.0 or not isinstance(self.C, Real) or not self.C > 0:
                raise ValueError("Specify either alpha or positive C")
            alpha = 1.0 / self.C
        x = _features(X)
        classes, codes = self._labels(y)
        settings = (alpha, self.fit_intercept, _integer(self.max_iter, "max_iter", 1),
                    self.tol, self.class_weight == "balanced")
        weights = _linear_weights(classes, codes, self.class_weight, sample_weight)
        model = _native.Logit(x, codes, settings, weights)
        steps, converged, gradient, loss = model.diagnostics()
        if not converged:
            warnings.warn(f"L-BFGS stopped after {steps} steps with gradient norm {gradient:.3g}",
                          RuntimeWarning, stacklevel=2)
        self.classes_ = classes
        self.coef_, self.intercept_ = model.weights(), np.asarray(model.intercept())
        self.n_iter_, self.converged_ = np.array([steps], dtype=np.int32), converged
        self.gradient_norm_, self.loss_ = gradient, loss
        return self._store(model, x)

    def decision_function(self, X):
        scores = self._fitted().scores(_features(X), "decision")
        return scores[:, 0] if scores.shape[1] == 1 else scores

    def predict(self, X):
        codes = self._fitted().predict(_features(X))
        return self.classes_[codes]

    def predict_log_proba(self, X):
        return self._fitted().scores(_features(X), "log")

    def predict_proba(self, X):
        return self._fitted().scores(_features(X), "probability")


class LogisticRegressionCV(LogisticRegression):
    """Warm-started paths on stratified or explicit folds, scored by accuracy or negative log loss.

    n_jobs limits simultaneous fold workspaces independently of Rayon:
    None keeps the existing limit of two, -1 permits all folds, and positive
    integers set a limit. parallel_folds is retained as an explicit override;
    specifying it together with a non-None n_jobs raises ValueError.
    """
    _params = ("alphas", "l1_ratios", "fit_intercept", "cv", "scoring", "max_iter",
               "tol", "class_weight", "refit", "store_paths", "parallel_folds", "n_jobs")

    def __init__(self, *, alphas=10, l1_ratios=(0.,), fit_intercept=True, cv=None,
                 scoring="warn", max_iter=100, tol=1e-4, class_weight=None, refit=True,
                 store_paths=True, parallel_folds=None, n_jobs=None):
        self.alphas, self.l1_ratios, self.cv = alphas, l1_ratios, cv
        self.fit_intercept, self.scoring, self.refit = fit_intercept, scoring, refit
        self.max_iter, self.tol, self.class_weight = max_iter, tol, class_weight
        self.store_paths, self.parallel_folds = store_paths, parallel_folds
        self.n_jobs = n_jobs

    def fit(self, X, y, sample_weight=None, *, groups=None):
        if self.scoring == "warn":
            warnings.warn("The default scoring will change from accuracy to neg_log_loss. "
                          "Set scoring explicitly to select the metric.", FutureWarning, stacklevel=2)
        elif self.scoring not in (None, "accuracy", "neg_log_loss"):
            raise ValueError("Expected 'accuracy' or 'neg_log_loss'")
        if self.parallel_folds is not None and self.n_jobs is not None:
            raise ValueError("Specify only one of n_jobs and parallel_folds")
        cv = _native_cv(self.cv, X, y, groups)
        count = cv if isinstance(cv, int) else len(cv)
        parallel = (_parallel_limit(self.n_jobs, count) if self.parallel_folds is None
                    else _integer(self.parallel_folds, "parallel_folds", 1))
        if isinstance(self.alphas, (int, np.integer)):
            alphas = _array(_native.Logit.grid(_integer(self.alphas, "alphas", 1)))
        else:
            alphas = _array(self.alphas).copy()
        ratios = _array(self.l1_ratios).copy()
        if alphas.ndim != 1 or ratios.ndim != 1:
            raise ValueError("Expected one-dimensional alphas and l1_ratios")
        x = _features(X)
        classes, codes = self._labels(y)
        weights = _linear_weights(classes, codes, self.class_weight, sample_weight)
        grid = (alphas.tolist(), ratios.tolist(), cv, self.scoring == "neg_log_loss", self.refit)
        solver = (self.fit_intercept, self.class_weight == "balanced", _integer(self.max_iter, "max_iter", 1),
                  self.tol, self.store_paths, parallel)
        model, alpha, ratio, scores, steps, paths, converged = _native.Logit.select(x, codes, grid, solver, weights)
        if not converged:
            warnings.warn("L-BFGS stopped before all logistic fits converged", RuntimeWarning, stacklevel=2)
        self.classes_, self.alphas_, self.l1_ratios_ = classes, alphas, ratios
        self.alpha_, self.l1_ratio_, self.converged_ = alpha, ratio, converged
        self.scores_, self.n_iter_, self.coefs_paths_ = scores, steps, paths
        self.coef_, self.intercept_ = model.weights(), np.asarray(model.intercept())
        return self._store(model, x)

    def score(self, X, y, sample_weight=None):
        model = self._fitted()
        codes = self._known_labels(y, self.classes_)
        w = None if sample_weight is None else _array(sample_weight)
        return model.score(_features(X), codes, self.scoring == "neg_log_loss", w)
