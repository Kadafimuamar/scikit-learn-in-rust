"""Gaussian Mixture Models backed by FerroLearn."""
from . import _native
from ._base import _array, _Estimator, _integer, _require_full, _seed


class GaussianMixture(_Estimator):
    """Gaussian Mixture Model trained with Expectation-Maximization."""
    _estimator_type = "density_estimator"
    _params = ("n_components", "covariance_type", "tol", "max_iter", "n_init", "random_state")

    def __init__(self, n_components=1, *, covariance_type="full", tol=1e-3,
                 max_iter=100, n_init=1, random_state=None):
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.tol = tol
        self.max_iter = max_iter
        self.n_init = n_init
        self.random_state = random_state

    def fit(self, X, y=None):
        _require_full("GaussianMixture")
        x = _array(X)
        model = _native.FerroGmm(
            x, _integer(self.n_components, "n_components", 1), self.covariance_type,
            float(self.tol), _integer(self.max_iter, "max_iter", 1),
            _integer(self.n_init, "n_init", 1), _seed(self.random_state),
        )
        self.weights_ = model.weights()
        self.means_ = model.means()
        self.covariances_ = model.covariances()
        self.converged_ = model.converged
        self.lower_bound_ = model.lower_bound
        return self._store(model, x)

    def predict(self, X):
        return self._fitted().predict(_array(X))

    def fit_predict(self, X, y=None):
        return self.fit(X).predict(X)

    def predict_proba(self, X):
        return self._fitted().predict_proba(_array(X))

    def score_samples(self, X):
        return self._fitted().score_samples(_array(X))

    def score(self, X, y=None):
        return self._fitted().score(_array(X))

    def aic(self, X):
        return self._fitted().aic(_array(X))

    def bic(self, X):
        return self._fitted().bic(_array(X))


class BayesianGaussianMixture(_Estimator):
    """Variational Bayesian estimation of a Gaussian mixture."""
    _estimator_type = "density_estimator"
    _params = ("n_components", "covariance_type", "tol", "max_iter",
               "weight_concentration_prior", "random_state")

    def __init__(self, *, n_components=1, covariance_type="full", tol=1e-3,
                 max_iter=100, weight_concentration_prior=None, random_state=None):
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.tol = tol
        self.max_iter = max_iter
        self.weight_concentration_prior = weight_concentration_prior
        self.random_state = random_state

    def fit(self, X, y=None):
        _require_full("BayesianGaussianMixture")
        x = _array(X)
        k = _integer(self.n_components, "n_components", 1)
        prior = 1.0 / k if self.weight_concentration_prior is None else float(self.weight_concentration_prior)
        model = _native.FerroBayesianGmm(
            x, k, self.covariance_type, float(self.tol),
            _integer(self.max_iter, "max_iter", 1), prior, _seed(self.random_state),
        )
        self.weights_ = model.weights()
        self.means_ = model.means()
        self.covariances_ = model.covariances()
        self.converged_ = model.converged
        return self._store(model, x)

    def predict(self, X):
        return self._fitted().predict(_array(X))

    def fit_predict(self, X, y=None):
        return self.fit(X).predict(X)

    def predict_proba(self, X):
        return self._fitted().predict_proba(_array(X))
