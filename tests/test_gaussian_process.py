"""Held-out native Gaussian processes, in the default and full extensions."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import sklearn_rust as rust

gp = pytest.importorskip("sklearn.gaussian_process")
from sklearn.base import clone, get_tags
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, RBF, WhiteKernel


def signal_kernel():
    return ConstantKernel(2.3) * RBF([0.85, 1.4]) + WhiteKernel(0.07)


def compare_predictions(ours, reference, query, tol, rtol=0):
    for kwargs in ({}, {"return_std": True}, {"return_cov": True}):
        got, expected = ours.predict(query, **kwargs), reference.predict(query, **kwargs)
        if not kwargs:
            got, expected = (got,), (expected,)
        for a, b in zip(got, expected, strict=True):
            assert a.shape == b.shape
            assert_allclose(a, b, rtol=rtol, atol=tol)


@pytest.mark.parametrize("count", [None, 1, 3])
@pytest.mark.parametrize("kernel", [None, signal_kernel()])
def test_before_fit_prior_and_tags(count, kernel):
    settings = dict(kernel=kernel, n_targets=count, alpha=4.)
    model = rust.GaussianProcessRegressor(**settings)
    ref = gp.GaussianProcessRegressor(**settings)
    tags = get_tags(model)
    assert tags.target_tags.multi_output and not tags.requires_fit
    assert get_tags(rust.Pipeline([("gp", model)])).target_tags.multi_output
    for q in ([[0., 0.]], [[1., 2.], [2., -1.], [1., 2.]]):
        compare_predictions(model, ref, q, 1e-12)
    assert not hasattr(model, "L_")
    assert not hasattr(model, "X_train_")
    assert not hasattr(model, "n_features_in_")
    for estimator in (model, ref):
        with pytest.raises(RuntimeError, match="return_std"):
            estimator.predict([[1., 0.]], return_std=True, return_cov=True)
        for x in ([1., 2.], [[]], [[np.nan, 0.]]):
            with pytest.raises(ValueError):
                estimator.predict(x)


def test_implicit_regression_learns_both_parameters_and_keeps_training_data():
    x = np.array([[-1.9, 0.3], [-1.2, -0.4], [-0.9, 0.2], [0.1, 1.3], [0.3, 1.7],
                  [0.7, 1.0], [1.4, -0.6], [1.8, -0.2], [2.2, -0.7]])
    y = np.array([4.1, 4.7, 4.3, 5.8, 6.2, 5.1, 3.8, 3.4, 4.2])
    query = np.random.default_rng(190).normal(size=(41, 2))
    ref = gp.GaussianProcessRegressor(alpha=.025).fit(x, y)
    fit = rust.GaussianProcessRegressor(alpha=.025).fit(x, y)
    assert fit.get_params() == ref.get_params()
    assert_allclose(fit.kernel_.theta, ref.kernel_.theta, rtol=0, atol=1e-5)
    assert_allclose(fit.kernel_(query), ref.kernel_(query), rtol=1e-5, atol=1e-5)
    assert_allclose(fit.log_marginal_likelihood(), ref.log_marginal_likelihood(), atol=1e-8)
    x.fill(0)
    y.fill(0)
    assert_array_equal(fit.X_train_, ref.X_train_)
    assert_array_equal(fit.y_train_, ref.y_train_)
    factor = fit.L_
    factor.fill(0)
    assert fit.L_[0, 0] > 0
    # Independent optimizers: differences in amplitude also scale the covariance.
    compare_predictions(fit, ref, query, 1e-5, rtol=1e-5)
    # Isolate the posterior arithmetic at exactly the same fitted kernel.
    replay = gp.GaussianProcessRegressor(kernel=ref.kernel_.clone_with_theta(fit.kernel_.theta),
                                         optimizer=None, alpha=.025).fit(ref.X_train_, ref.y_train_)
    compare_predictions(fit, replay, query, 1e-10)
    assert not hasattr(clone(fit), "alpha_")


@pytest.mark.parametrize("shape", ["vector", "column", "multi"])
def test_shared_ard_factor_joint_posterior_and_gradient(shape):
    rng = np.random.default_rng(188)
    x = rng.normal(size=(256, 4))[:, ::-2]
    q = rng.normal(size=(73, 2))
    signal = np.sin(x[:, 0]) + x[:, 1] * .5
    y = {"vector": signal, "column": signal[:, None],
         "multi": np.column_stack((signal, 7. - 4. * signal, np.full(len(x), 2.)))}[shape]
    params = dict(kernel=signal_kernel(), optimizer=None, normalize_y=True,
                  alpha=(.04 + .01 * np.abs(x[:, 1]))[::-1])
    fit = rust.GaussianProcessRegressor(**params).fit(x, y)
    ref = gp.GaussianProcessRegressor(**params).fit(x, y)
    # The reference solves with the lower triangle only. Some SciPy 1.18.1
    # builds leave work entries above it (#192); Rust must return clean zeros.
    factor = fit.L_
    assert_allclose(factor, np.tril(ref.L_), rtol=0, atol=1e-10)
    gram = params["kernel"](x) + np.diag(params["alpha"])
    assert_allclose(factor @ factor.T, gram, rtol=0, atol=1e-12)
    for field in ("X_train_", "y_train_", "alpha_"):
        actual, expected = getattr(fit, field), getattr(ref, field)
        assert actual.shape == expected.shape
        assert_allclose(actual, expected, rtol=0, atol=1e-10)
    assert fit.kernel_ is not params["kernel"]
    theta = ref.kernel_.theta + np.array([.1, .08, -.1, .2])
    value, gradient = fit.log_marginal_likelihood(theta, eval_gradient=True)
    expected, g = ref.log_marginal_likelihood(theta, eval_gradient=True)
    assert_allclose(gradient, g, rtol=0, atol=1e-8)
    assert_allclose(value, expected, rtol=0, atol=1e-9)
    assert value == fit.log_marginal_likelihood(theta)
    compare_predictions(fit, ref, q, 1e-10)
    compare_predictions(fit, ref, q[:1], 1e-10)


def test_optimizer_restarts_are_seeded_without_mutating_the_supplied_kernel():
    x = np.array([[-2.], [-1.4], [-.6], [0.], [.5], [1.1], [1.7], [2.3]])
    y = [-.3, -.95, -.72, .09, .8, .94, .46, -.28]
    options = dict(kernel=RBF(1., (.2, 3.)), n_restarts_optimizer=2, alpha=.03, random_state=188)
    fit = rust.GaussianProcessRegressor(**options).fit(x, y)
    ref = gp.GaussianProcessRegressor(**options).fit(x, y)
    assert fit.kernel.length_scale == 1.
    assert fit.kernel_.length_scale != 1.
    assert_array_equal(clone(fit).fit(x, y).kernel_.theta, fit.kernel_.theta)
    compare_predictions(fit, ref, [[-1.7], [-.2], [.7], [1.95], [2.8]], 1e-5)


@pytest.mark.parametrize("rows", [30, 72])
@pytest.mark.parametrize("classes", [2, 3])
@pytest.mark.parametrize("options", [{}, {"kernel": signal_kernel(), "optimizer": None}])
def test_laplace_class_order_evidence_and_probabilities(rows, classes, options):
    rng = np.random.default_rng(19)
    x = rng.normal(size=(rows, 2))
    y = np.array(["west", "east", "north"])[np.arange(len(x)) % classes]
    q = rng.normal(size=(129, 2))
    fit = rust.GaussianProcessClassifier(**options).fit(x, y)
    ref = gp.GaussianProcessClassifier(**options).fit(x, y)
    assert fit.n_classes_ == classes
    assert_array_equal(fit.classes_, ref.classes_)
    assert_array_equal(fit.kernel_.theta, ref.kernel_.theta)
    # Unlike GPR, scikit-learn's GPC prediction uses a general solve with L.
    # Keep the small comparison unmodified. At 72 rows only, validate L Lᵀ
    # against the reference Newton system before removing any workspace (#192).
    tasks = [ref.base_estimator_] if classes == 2 else ref.base_estimator_.estimators_
    for task in tasks:
        if rows == 72 and np.any(np.triu(task.L_, 1)):
            lower = np.tril(task.L_)
            system = np.eye(rows) + np.outer(task.W_sr_, task.W_sr_) * task.kernel_(x)
            assert_allclose(lower @ lower.T, system, rtol=0, atol=1e-12)
            task.L_ = lower
    assert_array_equal(fit.predict(q), ref.predict(q))
    assert_allclose(fit.predict_proba(q), ref.predict_proba(q), rtol=0, atol=1e-8)
    assert_allclose(fit.log_marginal_likelihood(), ref.log_marginal_likelihood(), rtol=0, atol=1e-9)
    if classes == 2:
        assert_allclose(fit.latent_mean_and_variance(q), ref.latent_mean_and_variance(q),
                        rtol=0, atol=1e-10)
    else:
        with pytest.raises(ValueError, match="binary"):
            fit.latent_mean_and_variance(q)


def test_failed_regression_refit_preserves_prior_fit_and_rejects_unsupported_kernels():
    x, y = [[0.], [0.], [1.]], [3., 4., 2.]
    fit = rust.GaussianProcessRegressor(optimizer=None, alpha=np.array([.2])).fit(x, y)
    before = fit.predict(x, return_cov=True)
    for params in (dict(alpha=0.), dict(alpha=[.2, .3]), dict(alpha=[.2, -.1, .3]),
                   dict(alpha=np.ones((3, 1))), dict(kernel=Matern()), dict(n_targets=2),
                   dict(kernel=RBF([1., 2.])), dict(optimizer="arbitrary"), dict(random_state=2**32)):
        old = fit.get_params()
        with pytest.raises(ValueError):
            fit.set_params(**params).fit(x, y)
        for a, b in zip(fit.predict(x, return_cov=True), before, strict=True):
            assert_array_equal(a, b)
        fit.set_params(**old)
    with pytest.raises(ValueError, match="theta"):
        fit.log_marginal_likelihood(eval_gradient=True)
    with pytest.raises(ValueError):
        fit.predict([[1., 0.]])


def test_failed_classification_refit_preserves_labels_and_probabilities():
    x, y = [[0.], [.5], [1.]], ["a", "b", "a"]
    fit = rust.GaussianProcessClassifier().fit(x, y)
    before = fit.predict_proba(x)
    with pytest.raises(ValueError, match="two classes"):
        fit.fit(x, ["changed"] * len(x))
    with pytest.raises(ValueError, match="optimizer=None"):
        fit.set_params(kernel=RBF()).fit(x, y)
    with pytest.raises(ValueError, match="one_vs_rest"):
        fit.set_params(kernel=None, multi_class="one_vs_one").fit(x, y)
    assert_array_equal(fit.classes_, ["a", "b"])
    assert_array_equal(fit.predict_proba(x), before)


def test_fixed_bounds_and_noise_are_distinct_from_training_alpha():
    kernel = ConstantKernel(1.3, "fixed") * RBF(.7, "fixed") + WhiteKernel(.2, "fixed")
    x, y = [[0.], [0.], [1.]], [4., 2., 1.]
    ref = gp.GaussianProcessRegressor(kernel, alpha=.3).fit(x, y)
    model = rust.GaussianProcessRegressor(kernel, alpha=.3).fit(x, y)
    assert model.kernel_.n_dims == 0
    compare_predictions(model, ref, x, 1e-12)
    assert_allclose(model.L_ @ model.L_.T, kernel(np.asarray(x)) + .3 * np.eye(3), atol=1e-12)
    value, gradient = model.log_marginal_likelihood([], eval_gradient=True)
    assert gradient.shape == (0,)
    assert_allclose(value, ref.log_marginal_likelihood(), atol=1e-12)
    fit = rust.GaussianProcessClassifier(kernel).fit(x, [3, 7, 7])
    expected = gp.GaussianProcessClassifier(kernel).fit(x, [3, 7, 7])
    assert_allclose(fit.predict_proba(x), expected.predict_proba(x), rtol=0, atol=1e-8)
