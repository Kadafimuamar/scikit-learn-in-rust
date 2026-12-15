"""Linear and kernel projections fitted with Rust spectral solvers."""
import warnings

import numpy as np

from . import _native
from ._base import _array, _features, _integer, _not_fitted, _seed, _Transformer


class _Components(_Transformer):
    def transform(self, X):
        return self._fitted().transform(_features(X))

    def inverse_transform(self, X):
        return self._fitted().inverse(_array(X))

    def get_feature_names_out(self, input_features=None):
        self._fitted()
        if input_features is not None and len(input_features) != self.n_features_in_:
            raise ValueError("Expected one name per input feature")
        prefix = type(self).__name__.lower()
        return np.array([f"{prefix}{i}" for i in range(len(self.components_))], dtype=object)


class _Latent(_Components):
    def _training_data(self, X):
        if hasattr(X, "tocsr"):
            raise ValueError("Latent model fitting requires dense observations")
        x = _array(X)
        if x.ndim != 2 or not x.size:
            raise ValueError("Expected a nonempty matrix")
        return x

    def _finish(self, model, x):
        attrs = model.attributes()
        if not attrs["converged_"]:
            warnings.warn(f"{type(self).__name__} did not converge", RuntimeWarning)
        for name in ("mean_", "whitening_"):
            self.__dict__.pop(name, None)
        self.__dict__.update(attrs)
        return self._store(model, x)


class FastICA(_Latent):
    """Separate independent sources by symmetric or deflationary fixed-point updates."""
    _params = ("n_components", "algorithm", "whiten", "fun", "fun_args", "max_iter",
               "tol", "w_init", "whiten_solver", "random_state")

    def __init__(self, n_components=None, *, algorithm="parallel", whiten="unit-variance",
                 fun="logcosh", fun_args=None, max_iter=200, tol=1e-4, w_init=None,
                 whiten_solver="svd", random_state=None):
        self.n_components, self.algorithm, self.whiten = n_components, algorithm, whiten
        self.fun, self.fun_args = fun, fun_args
        self.max_iter, self.tol, self.w_init = max_iter, tol, w_init
        self.whiten_solver, self.random_state = whiten_solver, random_state

    def fit(self, X, y=None):
        x = self._training_data(X)
        k = None if self.n_components is None else _integer(self.n_components, "n_components", 1)
        if self.whiten is False:
            k = None
        elif self.whiten not in ("unit-variance", "arbitrary-variance"):
            raise ValueError("Expected whiten='unit-variance', 'arbitrary-variance' or False")
        args = {} if self.fun_args is None else self.fun_args
        if not isinstance(args, dict) or set(args) - {"alpha"} or not 1 <= args.get("alpha", 1.) <= 2:
            raise ValueError("Expected fun_args with alpha in [1, 2]")
        if self.fun not in ("logcosh", "exp", "cube"):
            raise ValueError("Expected logcosh, exp or cube")
        init = None if self.w_init is None else _array(self.w_init)
        settings = (k, _integer(self.max_iter, "max_iter", 1), self.tol, _seed(self.random_state))
        opts = (self.algorithm, self.whiten or None, self.fun, args.get("alpha", 1.), self.whiten_solver)
        return self._finish(_native.Latent.ica(x, settings, opts, init), x)


class FactorAnalysis(_Latent):
    """Gaussian latent variables, feature-specific noise and optional orthogonal rotation."""
    _params = ("n_components", "tol", "max_iter", "noise_variance_init", "svd_method",
               "iterated_power", "rotation", "random_state")

    def __init__(self, n_components=None, *, tol=1e-2, max_iter=1000, noise_variance_init=None,
                 svd_method="randomized", iterated_power=3, rotation=None, random_state=0):
        self.n_components, self.tol, self.max_iter = n_components, tol, max_iter
        self.noise_variance_init, self.svd_method = noise_variance_init, svd_method
        self.iterated_power, self.rotation, self.random_state = iterated_power, rotation, random_state

    def fit(self, X, y=None):
        x = self._training_data(X)
        k = None if self.n_components is None else _integer(self.n_components, "n_components", 0)
        noise = None if self.noise_variance_init is None else _array(self.noise_variance_init)
        settings = (k, _integer(self.max_iter, "max_iter", 1), self.tol, _seed(self.random_state))
        opts = (self.svd_method, _integer(self.iterated_power, "iterated_power", 0), self.rotation)
        return self._finish(_native.Latent.factor(x, settings, opts, noise), x)

    def get_covariance(self):
        return self._fitted().covariance(False)

    def get_precision(self):
        return self._fitted().covariance(True)

    def score_samples(self, X):
        return self._fitted().score_samples(_array(X))

    def score(self, X, y=None):
        return float(self.score_samples(X).mean())


def _dictionary_options(model, method, left, right):
    k = model.n_components
    settings = (None if k is None else _integer(k, "n_components", 1), model.alpha,
                _integer(model.max_iter, "max_iter", 0), model.tol, method, _seed(model.random_state))
    if (left is None) != (right is None):
        raise ValueError("Supply both initial factors together")
    return settings, None if left is None else (_array(left), _array(right))


class _Coding(_Transformer):
    _params = ("transform_algorithm", "transform_n_nonzero_coefs", "transform_alpha",
               "split_sign", "positive_code", "transform_max_iter")

    def _options(self):
        budget = self.transform_n_nonzero_coefs
        if budget is not None:
            budget = _integer(budget, "transform_n_nonzero_coefs", 1)
        alpha = self.transform_alpha if self.transform_alpha is not None else getattr(self, "alpha", None)
        return (self.transform_algorithm, budget, alpha, self.split_sign, self.positive_code,
                _integer(self.transform_max_iter, "transform_max_iter", 1))

    def _atoms(self):
        if not hasattr(self, "components_"):
            raise _not_fitted()
        return self.components_

    def transform(self, X, y=None):
        return _native.sparse_code(_array(X), self._atoms(), self._options(), False)

    def inverse_transform(self, X):
        return _native.sparse_code(_array(X), self._atoms(), self._options(), True)

    def get_feature_names_out(self, input_features=None):
        prefix = type(self).__name__.lower()
        count = len(self._atoms()) * (2 if self.split_sign else 1)
        return np.array([f"{prefix}{i}" for i in range(count)], dtype=object)


class SparseCoder(_Coding):
    """Encode rows against a fixed dictionary; no fitting is required."""
    _params = ("dictionary",) + _Coding._params

    def __init__(self, dictionary, *, transform_algorithm="omp", transform_n_nonzero_coefs=None,
                 transform_alpha=None, split_sign=False, positive_code=False, transform_max_iter=1000):
        self.dictionary = dictionary
        self.transform_algorithm, self.transform_alpha = transform_algorithm, transform_alpha
        self.transform_n_nonzero_coefs = transform_n_nonzero_coefs
        self.split_sign, self.positive_code = split_sign, positive_code
        self.transform_max_iter = transform_max_iter

    def _atoms(self):
        return _array(self.dictionary)

    def fit(self, X, y=None):
        x, d = _array(X), self._atoms()
        if (x.ndim != 2 or d.ndim != 2 or not x.size or not d.size or x.shape[1] != d.shape[1]
                or not np.isfinite(x).all() or not np.isfinite(d).all()):
            raise ValueError("Expected finite observations and atoms with matching widths")
        self.n_features_in_, self.n_components_ = x.shape[1], d.shape[0]
        return self


class DictionaryLearning(_Coding):
    """Alternate L1 coding and constrained updates to a learned dictionary."""
    _params = ("n_components", "alpha", "max_iter", "tol", "fit_algorithm", "code_init",
               "dict_init", "random_state", "positive_dict") + _Coding._params

    def __init__(self, n_components=None, *, alpha=1., max_iter=1000, tol=1e-8,
                 fit_algorithm="lars", transform_algorithm="omp", transform_n_nonzero_coefs=None,
                 transform_alpha=None, code_init=None, dict_init=None, split_sign=False,
                 random_state=None, positive_code=False, positive_dict=False, transform_max_iter=1000):
        self.n_components, self.alpha, self.max_iter, self.tol = n_components, alpha, max_iter, tol
        self.fit_algorithm, self.transform_algorithm = fit_algorithm, transform_algorithm
        self.transform_n_nonzero_coefs, self.transform_alpha = transform_n_nonzero_coefs, transform_alpha
        self.code_init, self.dict_init = code_init, dict_init
        self.split_sign, self.random_state = split_sign, random_state
        self.positive_code, self.positive_dict = positive_code, positive_dict
        self.transform_max_iter = transform_max_iter

    def fit_transform(self, X, y=None):
        x = _array(X)
        settings, pair = _dictionary_options(self, self.fit_algorithm, self.code_init, self.dict_init)
        self.components_, z, self.error_ = _native.learn_dictionary(
            x, settings, self._options(), self.positive_dict, pair)
        self.n_features_in_, self.n_iter_ = x.shape[1], len(self.error_)
        return z

    def fit(self, X, y=None):
        self.fit_transform(X)
        return self


class SparsePCA(_Components):
    """Learn sparse loadings and project new rows with a cached ridge encoder."""
    _params = ("n_components", "alpha", "ridge_alpha", "max_iter", "tol", "method",
               "U_init", "V_init", "random_state")

    def __init__(self, n_components=None, *, alpha=1., ridge_alpha=.01, max_iter=1000,
                 tol=1e-8, method="lars", U_init=None, V_init=None, random_state=None):
        self.n_components, self.alpha, self.ridge_alpha = n_components, alpha, ridge_alpha
        self.max_iter, self.tol, self.method = max_iter, tol, method
        self.U_init, self.V_init, self.random_state = U_init, V_init, random_state

    def fit(self, X, y=None):
        x = _array(X)
        settings, pair = _dictionary_options(self, self.method, self.U_init, self.V_init)
        model = _native.SparseAxes(x, settings, self.ridge_alpha, pair)
        self.__dict__.update(model.attributes())
        return self._store(model, x)


class MiniBatchDictionaryLearning(_Transformer):
    """Mini-batch dictionary learning."""
    _params = ("n_components", "alpha", "batch_size", "max_iter", "random_state")

    def __init__(self, n_components=None, *, alpha=1.0, batch_size=256, max_iter=1000, random_state=None):
        self.n_components = n_components
        self.alpha = alpha
        self.batch_size = batch_size
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y=None):
        x = _array(X)
        k = x.shape[1] if self.n_components is None else _integer(self.n_components, "n_components", 1)
        model = _native.MiniBatchDict(
            x, k, float(self.alpha), _integer(self.batch_size, "batch_size", 1),
            _integer(self.max_iter, "max_iter", 1), _seed(self.random_state)
        )
        self.components_ = model.components()
        self.n_components_ = len(self.components_)
        return self._store(model, x)

    def inverse_transform(self, X):
        return self._fitted().inverse(_array(X))


class MiniBatchSparsePCA(_Transformer):
    """Mini-batch sparse principal components analysis."""
    _params = ("n_components", "alpha", "batch_size", "max_iter", "random_state")

    def __init__(self, n_components=None, *, alpha=1.0, batch_size=3, max_iter=1000, random_state=None):
        self.n_components = n_components
        self.alpha = alpha
        self.batch_size = batch_size
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y=None):
        x = _array(X)
        k = x.shape[1] if self.n_components is None else _integer(self.n_components, "n_components", 1)
        model = _native.MiniBatchSparseAxes(
            x, k, float(self.alpha), _integer(self.batch_size, "batch_size", 1),
            _integer(self.max_iter, "max_iter", 1), _seed(self.random_state)
        )
        self.components_ = model.components()
        self.mean_ = model.mean()
        self.n_components_ = len(self.components_)
        return self._store(model, x)

    def transform(self, X):
        return self._fitted().transform(_features(X))

    def inverse_transform(self, X):
        return self._fitted().inverse(_array(X))


class LatentDirichletAllocation(_Transformer):
    """Variational Bayes topics for dense and sparse document counts."""
    _sparse_input = True
    _params = ("n_components", "doc_topic_prior", "topic_word_prior", "learning_method",
               "learning_decay", "learning_offset", "max_iter", "batch_size", "evaluate_every",
               "total_samples", "perp_tol", "mean_change_tol", "max_doc_update_iter", "random_state")

    def __init__(self, n_components=10, *, doc_topic_prior=None, topic_word_prior=None,
                 learning_method="batch", learning_decay=.7, learning_offset=10.,
                 max_iter=10, batch_size=128, evaluate_every=-1, total_samples=1e6,
                 perp_tol=.1, mean_change_tol=1e-3, max_doc_update_iter=100, random_state=None):
        self.n_components, self.learning_method = n_components, learning_method
        self.doc_topic_prior, self.topic_word_prior = doc_topic_prior, topic_word_prior
        self.learning_decay, self.learning_offset = learning_decay, learning_offset
        self.max_iter, self.batch_size = max_iter, batch_size
        self.evaluate_every, self.total_samples = evaluate_every, total_samples
        self.perp_tol, self.mean_change_tol = perp_tol, mean_change_tol
        self.max_doc_update_iter, self.random_state = max_doc_update_iter, random_state

    def _train(self, x, partial):
        model = getattr(self, "_model", None) if partial else None
        # Initialization is the only draw from a supplied RandomState.
        seed = 0 if model is not None and (
            self.random_state is None or isinstance(self.random_state, np.random.RandomState)
        ) else _seed(self.random_state)
        priors = (_integer(self.n_components, "n_components", 1), self.doc_topic_prior,
                  self.topic_word_prior, seed)
        schedule = (self.learning_method, self.learning_decay, self.learning_offset,
                    _integer(self.batch_size, "batch_size", 1), self.total_samples)
        every = _integer(self.evaluate_every, "evaluate_every", -2**63)
        stopping = (_integer(self.max_iter, "max_iter", 0), every if every > 0 else None,
                    self.perp_tol, self.mean_change_tol,
                    _integer(self.max_doc_update_iter, "max_doc_update_iter", 0))
        if model is not None:
            model.update(x, priors, schedule, stopping)
        else:
            model = _native.Topics(x, priors, schedule, stopping, partial)
        self.__dict__.pop("bound_", None)
        self.__dict__.update(model.attributes())
        return self._store(model, x)

    def fit(self, X, y=None):
        return self._train(_features(X), False)

    def partial_fit(self, X, y=None):
        return self._train(_features(X), True)

    def transform(self, X, *, normalize=True):
        return self._fitted().transform(_features(X), normalize)

    def fit_transform(self, X, y=None, *, normalize=True):
        x = _features(X)
        return self._train(x, False)._model.transform(x, normalize)

    def score(self, X, y=None):
        return self._fitted().score(_features(X))

    def perplexity(self, X, sub_sampling=False):
        return self._fitted().perplexity(_features(X), sub_sampling)

    def get_feature_names_out(self, input_features=None):
        self._fitted()
        return np.array([f"latentdirichletallocation{i}" for i in range(len(self.components_))],
                        dtype=object)


class _Nmf(_Components):
    _params = ("n_components", "init", "beta_loss", "tol", "max_iter", "alpha_W",
               "alpha_H", "l1_ratio", "random_state")

    def _finish(self, model, x):
        attrs = model.attributes()
        for key in ("n_iter_", "reconstruction_err_", "converged_"):
            self.__dict__.pop(key, None)
        self.__dict__.update(attrs)
        return self._store(model, x)

    def _start(self, x, W, H, partial):
        k = self.n_components
        if k in ("auto", None):
            k = None
        else:
            k = _integer(k, "n_components", 1)
        init, pair = self.init, None
        if init == "custom":
            if W is None or H is None:
                raise ValueError("Custom NMF requires both W and H")
            init, pair = None, (_array(W), _array(H))
        elif W is not None or H is not None:
            warnings.warn("W and H are ignored unless init='custom'", RuntimeWarning)
        loss = {"frobenius": 2., "kullback-leibler": 1., "itakura-saito": 0.}
        beta = loss.get(self.beta_loss, self.beta_loss)
        if not isinstance(beta, (int, float, np.number)):
            raise ValueError("Invalid beta_loss")
        alpha_h = None if self.alpha_H == "same" else float(self.alpha_H)
        options = (k, "auto" if init is None else init, beta,
                   _integer(self.max_iter, "max_iter", 1), self.tol, self.alpha_W,
                   alpha_h, self.l1_ratio, _seed(self.random_state))
        solver, mini = self._solver()
        model, codes = _native.Nonnegative.fit(x, options, solver, mini, pair, partial)
        self._finish(model, x)
        return codes

    def fit(self, X, y=None, *, W=None, H=None):
        self.fit_transform(X, y, W=W, H=H)
        return self

    def fit_transform(self, X, y=None, W=None, H=None):
        return self._start(_features(X), W, H, False)


class NMF(_Nmf):
    """Nonnegative factors for dense or sparse input, with a fixed dictionary at transform."""
    _sparse_input = True
    _params = _Nmf._params + ("solver", "shuffle")

    def __init__(self, n_components="auto", *, init=None, solver="cd", beta_loss="frobenius",
                 tol=1e-4, max_iter=200, random_state=None, alpha_W=0., alpha_H="same",
                 l1_ratio=0., shuffle=False):
        self.n_components, self.init, self.solver = n_components, init, solver
        self.beta_loss, self.tol, self.max_iter = beta_loss, tol, max_iter
        self.alpha_W, self.alpha_H, self.l1_ratio = alpha_W, alpha_H, l1_ratio
        self.random_state, self.shuffle = random_state, shuffle

    def _solver(self):
        if self.solver not in ("mu", "cd"):
            raise ValueError("Expected 'cd' or 'mu'")
        return ("shuffle" if self.shuffle and self.solver == "cd" else self.solver), None


class MiniBatchNMF(_Nmf):
    """Online beta-divergence updates with discounted dictionary statistics."""
    _sparse_input = True
    _params = _Nmf._params + ("batch_size", "max_no_improvement", "forget_factor",
                             "fresh_restarts", "fresh_restarts_max_iter", "transform_max_iter")

    def __init__(self, n_components="auto", *, init=None, batch_size=1024, beta_loss="frobenius",
                 tol=1e-4, max_no_improvement=10, max_iter=200, alpha_W=0., alpha_H="same",
                 l1_ratio=0., forget_factor=.7, fresh_restarts=False,
                 fresh_restarts_max_iter=30, transform_max_iter=None, random_state=None):
        self.n_components, self.init, self.batch_size = n_components, init, batch_size
        self.beta_loss, self.tol, self.max_iter = beta_loss, tol, max_iter
        self.alpha_W, self.alpha_H, self.l1_ratio = alpha_W, alpha_H, l1_ratio
        self.forget_factor, self.max_no_improvement = forget_factor, max_no_improvement
        self.fresh_restarts, self.fresh_restarts_max_iter = fresh_restarts, fresh_restarts_max_iter
        self.transform_max_iter, self.random_state = transform_max_iter, random_state

    def _solver(self):
        def optional(value, name):
            return None if value is None else _integer(value, name, 1)
        return "mu", (_integer(self.batch_size, "batch_size", 1), self.forget_factor,
                      optional(self.max_no_improvement, "max_no_improvement"), self.fresh_restarts,
                      _integer(self.fresh_restarts_max_iter, "fresh_restarts_max_iter", 1),
                      optional(self.transform_max_iter, "transform_max_iter"))

    def partial_fit(self, X, y=None, W=None, H=None):
        x = _features(X)
        if not hasattr(self, "_model"):
            self._start(x, W, H, True)
            return self
        alpha_h = None if self.alpha_H == "same" else float(self.alpha_H)
        settings = (self.tol, self.alpha_W, alpha_h, self.l1_ratio,
                    _integer(self.fresh_restarts_max_iter, "fresh_restarts_max_iter", 1))
        self._model.update(x, settings)
        return self._finish(self._model, x)


class _Projection(_Components):
    def transform(self, X):
        return self._fitted().transform(_features(X), getattr(self, "whiten", False))

    def inverse_transform(self, X):
        return self._fitted().inverse(_array(X), getattr(self, "whiten", False))

    def _projection(self, model, x):
        self.components_ = model.components()
        self.singular_values_ = np.asarray(model.singular_values())
        self.explained_variance_ = np.asarray(model.variance())
        self.explained_variance_ratio_ = np.asarray(model.ratio())
        self.n_components_ = len(self.singular_values_)
        return self._store(model, x)


class PCA(_Projection):
    """Centered PCA. Sparse fitting uses a seeded Krylov solver.

    Dense fitting supports a count, a fraction or all axes. Sparse fitting
    requires a count below both dimensions and defaults to min(X.shape) - 1.
    """
    _sparse_input = True
    _params = ("n_components", "whiten", "random_state")

    def __init__(self, n_components=None, *, whiten=False, random_state=None):
        self.n_components = n_components
        self.whiten = whiten
        self.random_state = random_state

    def fit(self, X, y=None):
        x = _features(X)
        k = self.n_components
        count = fraction = None
        if isinstance(k, (float, np.floating)):
            fraction = float(k)
        elif k is not None:
            count = _integer(k, "n_components", 1)
        seed = _seed(self.random_state) if self.random_state is not None or hasattr(X, "tocsr") else 0
        model = _native.Axes.pca(x, count, fraction, self.whiten, seed)
        self.mean_ = np.asarray(model.mean())
        self.noise_variance_ = model.noise()
        self.n_samples_ = x.shape[0]
        return self._projection(model, x)


class KernelPCA(_Transformer):
    """Centered kernel PCA using a dense eigensolver and optional ridge reconstruction."""
    _sparse_input = True
    _params = ("n_components", "kernel", "gamma", "degree", "coef0", "alpha",
               "fit_inverse_transform", "eigen_solver", "remove_zero_eig")

    def __init__(self, n_components=None, *, kernel="linear", gamma=None, degree=3, coef0=1.,
                 alpha=1., fit_inverse_transform=False, eigen_solver="auto", remove_zero_eig=False):
        self.n_components = n_components
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.alpha = alpha
        self.fit_inverse_transform = fit_inverse_transform
        self.eigen_solver = eigen_solver
        self.remove_zero_eig = remove_zero_eig

    def fit(self, X, y=None):
        if self.eigen_solver not in ("auto", "dense"):
            raise ValueError("Supported eigen_solver values: 'auto' and 'dense'")
        x = X.tocsr() if hasattr(X, "tocsr") else _array(X)
        if x.ndim != 2 or min(x.shape) == 0:
            raise ValueError("Expected a nonempty matrix")
        if self.fit_inverse_transform and hasattr(x, "tocsr"):
            raise NotImplementedError("Kernel PCA reconstruction needs dense observations")
        k = None if self.n_components is None else _integer(self.n_components, "n_components", 1)
        gamma = 1. / x.shape[1] if self.gamma is None else self.gamma
        opts = (self.kernel, gamma, _integer(self.degree, "degree", 0), self.coef0)
        model = _native.KernelAxes(_features(x), k, opts, self.remove_zero_eig,
                                   float(self.alpha) if self.fit_inverse_transform else None)
        for name in ("dual_coef_", "X_transformed_fit_"):
            self.__dict__.pop(name, None)
        self.__dict__.update(model.attributes())
        self.gamma_ = gamma
        self.X_fit_ = x.copy()
        return self._store(model, x)

    def fit_transform(self, X, y=None):
        return self.fit(X, y)._model.coordinates()

    def transform(self, X):
        return self._fitted().transform(_features(X))

    def inverse_transform(self, X):
        return self._fitted().inverse(_array(X))

    def get_feature_names_out(self, input_features=None):
        self._fitted()
        if input_features is not None and len(input_features) != self.n_features_in_:
            raise ValueError("Expected one name per input feature")
        return np.asarray([f"kernelpca{i}" for i in range(len(self.eigenvalues_))], dtype=object)


class IncrementalPCA(_Projection):
    """Retain a truncated basis across batches. Sparse fit densifies one batch at a time."""
    _sparse_input = True
    _params = ("n_components", "whiten", "batch_size")

    def __init__(self, n_components=None, *, whiten=False, batch_size=None):
        self.n_components = n_components
        self.whiten = whiten
        self.batch_size = batch_size

    def _batch(self, X):
        x = np.asarray(X)
        if x.ndim != 2 or not x.size:
            raise ValueError("Expected a nonempty dense matrix")
        return x

    def _finish(self, model, x):
        self.n_samples_seen_, variance = model.moments()
        self.var_ = np.asarray(variance)
        self.mean_ = np.asarray(model.mean())
        self.noise_variance_ = model.noise()
        return self._projection(model, x)

    def _start(self, x):
        k = min(x.shape) if self.n_components is None else _integer(self.n_components, "n_components", 1)
        return _native.Axes.incremental(_array(x), k, self.whiten)

    def partial_fit(self, X, y=None):
        x = self._batch(X)
        if not hasattr(self, "_model"):
            model = self._start(x)
        else:
            if self.n_components is not None and self.n_components != self.n_components_:
                raise ValueError("Cannot change component count between batches")
            model = self._model
            model.update(_array(x))
        return self._finish(model, x)

    def fit(self, X, y=None):
        compressed = hasattr(X, "tocsr")
        x = X.tocsr() if compressed else self._batch(X)
        if x.ndim != 2 or min(x.shape) == 0:
            raise ValueError("Expected a nonempty matrix")
        n, p = x.shape
        size = 5 * p if self.batch_size is None else _integer(self.batch_size, "batch_size", 2)
        minimum = 0 if self.n_components is None else _integer(self.n_components, "n_components", 1)
        if compressed and self.batch_size is None:
            # Target 16 MiB of dense input unless the requested rank requires more.
            size = max(2, minimum, min(size, (2**21) // p))
        if size < minimum:
            raise ValueError("batch_size must be at least n_components")
        start, model = 0, None
        while start < n:
            end = min(start + size, n)
            if n - end < minimum:
                end = n
            batch = x[start:end]
            if compressed:
                batch = batch.toarray()
            if model is None:
                model = self._start(batch)
            else:
                model.update(_array(batch))
            start = end
        self.batch_size_ = size
        return self._finish(model, x)


class TruncatedSVD(_Projection):
    """Uncentered SVD. Dense fitting is exact; n_iter and random_state control CSR fitting."""
    _sparse_input = True
    _params = ("n_components", "n_iter", "random_state")

    def __init__(self, n_components=2, *, n_iter=5, random_state=None):
        self.n_components = n_components
        self.n_iter = n_iter
        self.random_state = random_state

    def fit(self, X, y=None):
        x = _features(X)
        model = _native.Axes.svd(x, _integer(self.n_components, "n_components", 1),
                                 _integer(self.n_iter, "n_iter", 0),
                                 _seed(self.random_state))
        return self._projection(model, x)
