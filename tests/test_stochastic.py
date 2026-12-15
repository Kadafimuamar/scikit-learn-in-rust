"""Compare whole stochastic trajectories, including state across batches."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import linear_model as ref
from sklearn.base import clone

import sklearn_rust as rust


@pytest.fixture(params=[False, True], ids=["dense", "csr"])
def samples(request):
    rng = np.random.default_rng(732)
    x = rng.normal(size=(85, 14))[:, ::2]
    x[np.abs(x) < .65] = 0.
    y = x[:, 2] - .7 * x[:, 1] + .3 + .1 * rng.normal(size=len(x))
    w = rng.uniform(.3, 1.7, size=len(x))
    w[::11] = 0.
    return sparse.csr_array(x) if request.param else x, y, w


def compare(model, expected, x):
    assert model.n_iter_ == expected.n_iter_
    assert model.t_ == expected.t_
    assert_allclose(model.coef_, expected.coef_, atol=1e-9)
    assert clone(model).get_params() == model.get_params()
    if hasattr(expected, "offset_"):
        assert_allclose(model.offset_, expected.offset_, atol=1e-9)
        assert_allclose(model.score_samples(x), expected.score_samples(x), atol=1e-9)
    else:
        assert_allclose(model.intercept_, expected.intercept_, atol=1e-9)
    if hasattr(expected, "decision_function"):
        assert_allclose(model.decision_function(x), expected.decision_function(x), atol=1e-8)
        assert_array_equal(model.predict(x), expected.predict(x))
    else:
        assert_allclose(model.predict(x), expected.predict(x), atol=1e-8)


@pytest.mark.parametrize("settings", [
    {}, dict(loss="huber", penalty="l1"), dict(loss="epsilon_insensitive", penalty="elasticnet"),
    dict(loss="squared_epsilon_insensitive", average=27, shuffle=False),
    dict(loss="epsilon_insensitive", learning_rate="pa1", eta0=.14, penalty=None),
    dict(loss="epsilon_insensitive", learning_rate="pa2", eta0=.14, penalty=None),
    dict(learning_rate="constant", fit_intercept=False, average=True),
])
def test_regression(samples, settings):
    x, y, w = samples
    kw = dict(alpha=.02, random_state=13, max_iter=9, tol=None, **settings)
    compare(rust.SGDRegressor(**kw).fit(x, y, sample_weight=w),
            ref.SGDRegressor(**kw).fit(x, y, sample_weight=w), x)


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("loss,rate,penalty", [
    ("log_loss", "optimal", "l2"), ("modified_huber", "constant", "elasticnet"),
    ("squared_hinge", "invscaling", "l1"), ("hinge", "optimal", "l2"),
    ("hinge", "pa1", None), ("hinge", "pa2", None), ("perceptron", "constant", None),
])
def test_classification(samples, multi, loss, rate, penalty):
    x, signal, w = samples
    y = np.where(signal > .5, "train", "bus")
    if multi:
        y[signal < -.35] = "car"
    kw = dict(loss=loss, learning_rate=rate, penalty=penalty, alpha=.05, eta0=.015,
              max_iter=7, tol=None, class_weight="balanced" if multi else {"train": 1.45},
              random_state=79, average=20 if loss == "log_loss" else False)
    model = rust.SGDClassifier(**kw).fit(x, y, sample_weight=w)
    expected = ref.SGDClassifier(**kw).fit(x, y, sample_weight=w)
    assert_array_equal(model.classes_, expected.classes_)
    compare(model, expected, x)
    if loss in ("log_loss", "modified_huber"):
        assert_allclose(model.predict_proba(x), expected.predict_proba(x), atol=1e-9)


@pytest.mark.parametrize("rate,average", [("optimal", False), ("constant", True), ("invscaling", 44)])
def test_one_class_support_and_offsets(samples, rate, average):
    x, _, w = samples
    kw = dict(nu=.17, learning_rate=rate, eta0=.11, max_iter=6, tol=None, random_state=87, average=average)
    compare(rust.SGDOneClassSVM(**kw).fit(x, sample_weight=w),
            ref.SGDOneClassSVM(**kw).fit(x, sample_weight=w), x)


@pytest.mark.parametrize("name", ["SGDRegressor", "SGDClassifier", "SGDOneClassSVM", "Perceptron"])
def test_partial_fit_keeps_average_clock_and_late_classes(samples, name):
    x, y, w = samples
    kw = dict(random_state=3)
    if name != "Perceptron":
        kw.update(average=False if name == "SGDClassifier" else 17, learning_rate="constant", eta0=.08)
    if name == "SGDClassifier":
        kw["loss"] = "log_loss"
    model, expected = getattr(rust, name)(**kw), getattr(ref, name)(**kw)
    classifier = name in ("SGDClassifier", "Perceptron")
    if classifier:
        y = np.where(y > .1, "b", "a")
        y[:11] = "a"
        y[-6:] = "c"
    for a, b in [(0, 11), (11, 49), (49, 85)]:
        extra = dict(classes=["b", "c", "a"]) if classifier and a == 0 else {}
        target = None if name == "SGDOneClassSVM" else y[a:b]
        for estimator in [model, expected]:
            estimator.partial_fit(x[a:b], target, sample_weight=w[a:b], **extra)
        compare(model, expected, x)
    before = model.predict(x)
    with pytest.raises(ValueError):
        model.partial_fit(x, y, sample_weight=-w)
    assert_array_equal(model.predict(x), before)
    assert model.t_ == 86.


def test_average_multiclass_bias_matches_mean_of_individual_updates(samples):
    # In 1.10 a later partial_fit can write the last intercept into the
    # average buffer. Build the reference directly from unaveraged steps.
    x, y, w = samples
    # Each one-row reference batch must have positive mass.
    w = np.where(w == 0., .25, w)
    classes = np.array([4, 9, 16])
    labels = np.where(y > .5, 4, 9)
    labels[70:] = 16
    settings = dict(loss="log_loss", learning_rate="constant", eta0=.08, shuffle=False)
    expected = ref.SGDClassifier(**settings)
    fit = rust.SGDClassifier(average=17, **settings)
    coefs, biases = [], []
    for a, b in [(0, 11), (11, 49), (49, 76), (76, 85)]:
        fit.partial_fit(x[a:b], labels[a:b], classes=classes, sample_weight=w[a:b])
        for i in range(a, b):
            expected.partial_fit(x[i:i+1], labels[i:i+1], classes=classes, sample_weight=w[i:i+1])
            coefs.append(expected.coef_.copy())
            biases.append(expected.intercept_.copy())
        def mean(series):
            return np.mean(series[16:], axis=0) if b >= 17 else series[-1]

        assert_allclose(fit.coef_, mean(coefs), atol=1e-11)
        assert_allclose(fit.intercept_, mean(biases), atol=1e-11)
        assert_allclose(fit.decision_function(x), x @ mean(coefs).T + mean(biases), atol=1e-11)


@pytest.mark.parametrize("name", ["SGDClassifier", "SGDRegressor", "Perceptron", "SGDOneClassSVM"])
def test_default_learning_rate_and_training_stop(name):
    rng = np.random.default_rng(85)
    x = rng.normal(size=(127, 5))
    y = .2 + x[:, 1] - .9 * x[:, 3]
    if name in ("SGDClassifier", "Perceptron"):
        y = (y > 0).astype(int)
    if name == "SGDOneClassSVM":
        y = None
    compare(getattr(rust, name)(random_state=9).fit(x, y),
            getattr(ref, name)(random_state=9).fit(x, y), x)


def test_adaptive_plateaus_and_parameters():
    x, y = [[0.], [0.]], [0., 0.]
    kw = dict(learning_rate="adaptive", n_iter_no_change=2, tol=1e-4)
    compare(rust.SGDRegressor(**kw).fit(x, y), ref.SGDRegressor(**kw).fit(x, y), x)
    with pytest.raises(ValueError):
        rust.SGDClassifier().partial_fit(x, [0, 1])
    with pytest.raises(ValueError):
        rust.SGDClassifier(loss="log_loss", learning_rate="pa1").fit(x, [0, 1])
    with pytest.raises(ValueError):
        rust.SGDOneClassSVM(nu=0.).fit(x)
    with pytest.raises(ValueError, match="positive"):
        rust.SGDRegressor().fit(x, y, sample_weight=[0., 0.])


def test_averaged_l1_after_two_rows():
    # Unit steps reach 4 and 3 before L1, hence 3 and 2 after L1.
    settings = dict(fit_intercept=False, penalty="l1", alpha=1., average=True,
                    learning_rate="constant", eta0=1., shuffle=False)
    x, y = [[1.], [1.]], [4., 3.]
    model = rust.SGDRegressor(**settings).partial_fit(x, y)
    expected = ref.SGDRegressor(**settings).partial_fit(x, y)
    assert_array_equal(expected.coef_, [2.])
    assert_array_equal(model.coef_, expected.coef_)


def test_binary_intercept_after_averaging_starts():
    settings = dict(loss="squared_error", average=True, penalty=None,
                    learning_rate="constant", eta0=.5, shuffle=False)
    model, expected = rust.SGDClassifier(**settings), ref.SGDClassifier(**settings)
    for est in (expected, model):
        est.partial_fit([[0.]], [1], classes=[0, 1])
        est.partial_fit([[0.]], [1])
    assert_array_equal(expected.intercept_, [.5])
    assert_array_equal(model.intercept_, expected.intercept_)


def test_binary_average_preserves_pre_average_bias_across_a_rejected_update(samples):
    x, y, w = samples
    y = (y < 0.).astype(int)
    settings = dict(loss="log_loss", learning_rate="constant", eta0=.05, random_state=31, average=23)
    ours, expected = rust.SGDClassifier(**settings), ref.SGDClassifier(**settings)
    for a, b in [(0, 17), (17, 36), (36, 57), (57, 70)]:
        if a == 36:
            with pytest.raises(ValueError):
                ours.partial_fit(x[a:b, :-1], y[a:b])
        for est in (expected, ours):
            est.partial_fit(x[a:b], y[a:b], classes=[0, 1], sample_weight=w[a:b])
        compare(ours, expected, x[70:])


@pytest.mark.parametrize("name", ["SGDRegressor", "SGDClassifier", "SGDOneClassSVM"])
@pytest.mark.parametrize("start", [False, 1, 40])
def test_change_intercept_and_averaging_without_replaying_samples(samples, name, start):
    x, y, w = samples
    params = dict(learning_rate="constant", eta0=.04, random_state=205, average=start)
    if name == "SGDClassifier":
        params.update(loss="log_loss")
        y = (y > 0.).astype(int)
    ours, expected = getattr(rust, name)(**params), getattr(ref, name)(**params)
    for a, b, fit_intercept, average in [
        (0, 17, True, start), (17, 31, False, 6), (31, 46, True, 55),
        (46, 64, True, 55), (64, 73, False, False),
    ]:
        extra = dict(classes=[0, 1]) if name == "SGDClassifier" and a == 0 else {}
        for model in (expected, ours):
            model.set_params(fit_intercept=fit_intercept, average=average if start else False)
            model.partial_fit(x[a:b], None if name == "SGDOneClassSVM" else y[a:b],
                              sample_weight=w[a:b], **extra)
        compare(ours, expected, x[73:])
    # A model initialized without averaging has no second iterate to resume.
    if not start:
        with pytest.raises(AttributeError, match="_standard_coef"):
            expected.set_params(average=True).partial_fit(x, None if name == "SGDOneClassSVM" else y)
        with pytest.raises(ValueError, match="averaging"):
            ours.set_params(average=True).partial_fit(x, None if name == "SGDOneClassSVM" else y)
        assert ours.t_ == 74


@pytest.mark.parametrize("name", ["SGDRegressor", "SGDClassifier", "SGDOneClassSVM"])
@pytest.mark.parametrize("start", [1, 33])
def test_resume_initialized_average_after_pause(samples, name, start):
    x, y, w = samples
    params = dict(learning_rate="constant", eta0=.03, random_state=207, average=start)
    if name == "SGDClassifier":
        params["loss"] = "log_loss"
        y = (y > 0.).astype(int)
    ours, expected = getattr(rust, name)(**params), getattr(ref, name)(**params)
    for a, b, average in [(0, 13, start), (13, 21, False), (21, 28, False), (28, 41, 5),
                          (41, 53, 66), (53, 59, False), (59, 71, 66)]:
        extra = dict(classes=[0, 1]) if a == 0 and name == "SGDClassifier" else {}
        target = None if name == "SGDOneClassSVM" else y[a:b]
        if a == 28:
            with pytest.raises(ValueError):
                ours.set_params(average=average).partial_fit(x[a:b, :-1], target)
            compare(ours, expected, x[71:])
        for model in (expected, ours):
            model.set_params(average=average).partial_fit(x[a:b], target, sample_weight=w[a:b], **extra)
        compare(ours, expected, x[71:])


@pytest.mark.parametrize("name", ["SGDRegressor", "SGDClassifier"])
@pytest.mark.parametrize("penalty", ["l1", "elasticnet"])
def test_averaged_penalty_matches_reference_across_batches(samples, name, penalty):
    x, y, w = samples
    settings = dict(random_state=79, average=11, penalty=penalty, learning_rate="constant",
                    eta0=.05, alpha=.035, l1_ratio=.4)
    if name == "SGDClassifier":
        settings.update(loss="log_loss")
        y = (y > 0.).astype(int)
    model, expected = getattr(rust, name)(**settings), getattr(ref, name)(**settings)
    for a, b in [(0, 37), (37, 68)]:
        extra = dict(classes=[0, 1]) if name == "SGDClassifier" and not a else {}
        for est in (expected, model):
            est.partial_fit(x[a:b], y[a:b], sample_weight=w[a:b], **extra)
        compare(model, expected, x[68:])


@pytest.mark.parametrize("name", ["SGDRegressor", "SGDClassifier", "SGDOneClassSVM", "Perceptron"])
def test_reconfigure_one_pass_preserves_clock_and_weights(samples, name):
    x, y, w = samples
    classifier = name in ("SGDClassifier", "Perceptron")
    outlier = name == "SGDOneClassSVM"
    params = dict(random_state=11, eta0=.03)
    if name != "Perceptron":
        params.update(learning_rate="constant", average=8 if not classifier else False)
    if classifier:
        y = np.where(y > .3, "high", "low")
    model, expected = getattr(rust, name)(**params), getattr(ref, name)(**params)
    changed = dict(random_state=29, max_iter=3, tol=None, eta0=.013)
    if outlier:
        changed.update(nu=.29)
    else:
        changed.update(n_iter_no_change=2, alpha=.3, penalty="elasticnet", l1_ratio=.33)
    if classifier:
        changed.update(class_weight={"high": 1.7})
    if name == "SGDClassifier":
        changed.update(loss="log_loss")
    for a, b, settings in [(0, 23, {}), (23, 53, changed), (53, 72, dict(shuffle=False))]:
        extra = dict(classes=["low", "high"]) if classifier and not a else {}
        for est in (expected, model):
            est.set_params(**settings).partial_fit(
                x[a:b], None if outlier else y[a:b], sample_weight=w[a:b], **extra)
        compare(model, expected, x[72:])
        if getattr(model, "loss", None) == "log_loss":
            assert_allclose(model.predict_proba(x[72:]), expected.predict_proba(x[72:]), atol=1e-10)
    with pytest.raises(ValueError):
        model.set_params(eta0=-1.).partial_fit(x, y)
    model.set_params(eta0=.013)
    compare(model, expected, x[72:])
