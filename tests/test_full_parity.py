"""Scikit-learn parity and regression tests for newly bound estimators."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.exceptions import ConvergenceWarning
from sklearn import (
    datasets,
    ensemble as sk_ensemble,
    gaussian_process as sk_gp,
    isotonic as sk_isotonic,
    preprocessing as sk_pre,
    svm as sk_svm,
)

import sklearn_rust as sr


_HAS_FULL = hasattr(sr._native, "FerroSvc")


@pytest.mark.skipif(not _HAS_FULL, reason="requires 'full' feature")
def test_svc_and_nusvc_parity():
    X, y = datasets.make_classification(
        n_samples=60, n_features=6, n_informative=4, n_redundant=0, random_state=7
    )
    for cls_name, kwargs in [
        ("SVC", dict(kernel="rbf", C=1.0, gamma="scale", tol=1e-6)),
        ("SVC", dict(kernel="linear", C=1.0, tol=1e-6)),
        ("NuSVC", dict(kernel="rbf", nu=0.3, gamma="scale", tol=1e-6)),
    ]:
        m_rust = getattr(sr, cls_name)(**kwargs).fit(X, y)
        m_sk = getattr(sk_svm, cls_name)(**kwargs).fit(X, y)
        assert_array_equal(m_rust.predict(X), m_sk.predict(X))
        assert_allclose(m_rust.decision_function(X), m_sk.decision_function(X), atol=1e-3)


@pytest.mark.skipif(not _HAS_FULL, reason="requires 'full' feature")
def test_svr_parity():
    rng = np.random.default_rng(11)
    X = rng.normal(size=(40, 4))
    y = 2.5 * X[:, 0] - 1.2 * X[:, 1] + 0.3 * np.sin(X[:, 2])
    m_rust = sr.SVR(kernel="rbf", C=2.0, epsilon=0.1).fit(X, y)
    m_sk = sk_svm.SVR(kernel="rbf", C=2.0, epsilon=0.1).fit(X, y)
    assert_allclose(m_rust.predict(X), m_sk.predict(X), atol=1e-2)


def test_isotonic_and_gaussian_process_parity():
    rng = np.random.default_rng(13)
    x = np.linspace(0, 10, 30)
    y = np.sort(x) + rng.normal(scale=0.5, size=30)
    q = np.linspace(-1, 11, 25)
    iso_rust = sr.IsotonicRegression(out_of_bounds="clip").fit(x, y)
    iso_sk = sk_isotonic.IsotonicRegression(out_of_bounds="clip").fit(x, y)
    assert_allclose(iso_rust.predict(q), iso_sk.predict(q), atol=1e-6)


@pytest.mark.skipif(not _HAS_FULL, reason="requires 'full' feature")
def test_gaussian_process_parity():
    rng = np.random.default_rng(13)
    X_gp = rng.normal(size=(20, 3))
    y_gp = np.sin(X_gp[:, 0]) + 0.5 * X_gp[:, 1]
    gpr_rust = sr.GaussianProcessRegressor(alpha=1e-2, n_restarts_optimizer=0).fit(X_gp, y_gp)
    gpr_sk = sk_gp.GaussianProcessRegressor(
        kernel=sk_gp.kernels.RBF(length_scale=1.0), alpha=1e-2, optimizer=None
    ).fit(X_gp, y_gp)
    assert_allclose(gpr_rust.predict(X_gp), gpr_sk.predict(X_gp), atol=1e-6)


def test_preprocessing_parity():
    cats = [["red", "a"], ["blue", "b"], ["red", "b"]]
    ohe_rust = sr.OneHotEncoder(sparse_output=False).fit(cats)
    ohe_sk = sk_pre.OneHotEncoder(sparse_output=False).fit(cats)
    assert_array_equal(ohe_rust.transform(cats), ohe_sk.transform(cats))

    oe_rust = sr.OrdinalEncoder().fit(cats)
    oe_sk = sk_pre.OrdinalEncoder().fit(cats)
    assert_array_equal(oe_rust.transform(cats), oe_sk.transform(cats))

    X = np.array([[1.0, 2.0], [3.0, -1.0], [0.5, 4.0]])
    poly_rust = sr.PolynomialFeatures(degree=2, include_bias=True).fit(X)
    poly_sk = sk_pre.PolynomialFeatures(degree=2, include_bias=True).fit(X)
    assert_array_equal(poly_rust.transform(X), poly_sk.transform(X))

    labels = ["cat", "dog", "bird", "dog"]
    lb_rust = sr.LabelBinarizer().fit(labels)
    lb_sk = sk_pre.LabelBinarizer().fit(labels)
    assert_array_equal(lb_rust.transform(labels), lb_sk.transform(labels))


@pytest.mark.skipif(not _HAS_FULL, reason="requires 'full' feature")
def test_boosting_and_adaboost_accuracy_parity():
    X, y = datasets.make_classification(
        n_samples=80, n_features=6, n_informative=4, n_redundant=0, random_state=21
    )
    hgb_rust = sr.HistGradientBoostingClassifier(max_iter=20, min_samples_leaf=5, random_state=0).fit(X, y)
    hgb_sk = sk_ensemble.HistGradientBoostingClassifier(max_iter=20, min_samples_leaf=5, random_state=0).fit(X, y)
    assert hgb_rust.score(X, y) == pytest.approx(hgb_sk.score(X, y))

    ada_rust = sr.AdaBoostClassifier(n_estimators=20, random_state=0).fit(X, y)
    ada_sk = sk_ensemble.AdaBoostClassifier(n_estimators=20, random_state=0).fit(X, y)
    assert ada_rust.score(X, y) == pytest.approx(ada_sk.score(X, y))


@pytest.mark.skipif(not _HAS_FULL, reason="requires 'full' feature")
def test_regression_fixes_1_to_3():
    X, y = datasets.make_classification(
        n_samples=60, n_features=6, n_informative=4, n_redundant=0, random_state=33
    )

    # Fix 1: CalibratedClassifierCV.predict and .score work without _model
    cal = sr.CalibratedClassifierCV(sr.LogisticRegression(), cv=3).fit(X, y)
    preds = cal.predict(X)
    assert preds.shape == y.shape
    assert cal.score(X, y) >= 0.7

    # Fix 2: SVC() and NuSVC() hide predict_proba unless probability=True
    svc_default = sr.SVC()
    assert not hasattr(svc_default, "predict_proba")
    assert hasattr(sr.SVC(probability=True), "predict_proba")
    assert not hasattr(sr.NuSVC(), "predict_proba")
    assert hasattr(sr.NuSVC(probability=True), "predict_proba")

    sc = sr.StackingClassifier(
        [("a", sr.SVC()), ("b", sr.HistGradientBoostingClassifier(max_iter=10, min_samples_leaf=5, random_state=0))],
        cv=3,
    ).fit(X, y)
    assert sc.predict(X).shape == y.shape

    cal_svc = sr.CalibratedClassifierCV(sr.SVC(), cv=3).fit(X, y)
    assert cal_svc.predict(X).shape == y.shape

    y_multi = np.arange(len(y)) % 3
    ovr_svc = sr.OneVsRestClassifier(sr.SVC()).fit(X, y_multi)
    assert ovr_svc.predict(X).shape == y.shape

    # Fix 3: Linear and kernel SVM fitted attributes
    lsvc_bin = sr.LinearSVC().fit(X, y)
    assert lsvc_bin.coef_.shape == (1, 6)
    assert lsvc_bin.intercept_.shape == (1,)

    lsvc_multi = sr.LinearSVC().fit(X, y_multi)
    assert lsvc_multi.coef_.shape == (3, 6)
    assert lsvc_multi.intercept_.shape == (3,)

    lsvr = sr.LinearSVR().fit(X, y.astype(float))
    assert lsvr.coef_.shape == (6,)
    assert lsvr.intercept_.shape == (1,)

    svc_lin = sr.SVC(kernel="linear", tol=1e-6).fit(X, y)
    sk_svc_lin = sk_svm.SVC(kernel="linear", tol=1e-6).fit(X, y)
    assert svc_lin.coef_.shape == (1, 6)
    assert_allclose(svc_lin.coef_, sk_svc_lin.coef_, atol=1e-3)
    assert svc_lin.dual_coef_.ndim == 2
    assert svc_lin.intercept_.shape == (1,)
    assert svc_lin.n_support_.shape == (2,)
    assert svc_lin.n_support_.dtype == np.int32

    nusvc_lin = sr.NuSVC(kernel="linear", nu=0.3, tol=1e-6).fit(X, y)
    sk_nusvc_lin = sk_svm.NuSVC(kernel="linear", nu=0.3, tol=1e-6).fit(X, y)
    assert nusvc_lin.coef_.shape == (1, 6)
    assert_allclose(nusvc_lin.coef_, sk_nusvc_lin.coef_, atol=1e-3)
    assert nusvc_lin.n_support_.dtype == np.int32

    # 3-class linear SVC and NuSVC coef_ must have shape (3, 6) in (0v1, 0v2, 1v2) order
    X3, y3 = datasets.make_classification(
        n_samples=60, n_features=6, n_informative=4, n_redundant=0, n_classes=3, random_state=19
    )
    svc_lin3 = sr.SVC(kernel="linear", tol=1e-6).fit(X3, y3)
    sk_svc_lin3 = sk_svm.SVC(kernel="linear", tol=1e-6).fit(X3, y3)
    assert svc_lin3.coef_.shape == (3, 6)
    assert_allclose(svc_lin3.coef_, sk_svc_lin3.coef_, atol=1e-3)

    nusvc_lin3 = sr.NuSVC(kernel="linear", nu=0.2, tol=1e-6).fit(X3, y3)
    assert nusvc_lin3.coef_.shape == (3, 6)
    X3_sep, y3_sep = datasets.make_blobs(
        n_samples=60, n_features=6, centers=3, cluster_std=0.8, random_state=19
    )
    nusvc_sep = sr.NuSVC(kernel="linear", nu=0.2, tol=1e-6).fit(X3_sep, y3_sep)
    sk_nusvc_sep = sk_svm.NuSVC(kernel="linear", nu=0.2, tol=1e-6).fit(X3_sep, y3_sep)
    assert nusvc_sep.coef_.shape == (3, 6)
    assert_allclose(nusvc_sep.coef_, sk_nusvc_sep.coef_, atol=1e-3)

    svc_rbf = sr.SVC(kernel="rbf").fit(X, y)
    assert not hasattr(svc_rbf, "coef_")

    rfe = sr.RFE(sr.LinearSVC(), n_features_to_select=3).fit(X, y)
    assert rfe.transform(X).shape == (60, 3)

    sfm = sr.SelectFromModel(sr.LinearSVC()).fit(X, y)
    assert 1 <= sfm.transform(X).shape[1] <= 6


@pytest.mark.skipif(not _HAS_FULL, reason="requires 'full' feature")
def test_svc_poly_finishes_quickly():
    X, y = datasets.make_classification(n_samples=200, n_features=6, random_state=0)
    sr.SVC(kernel="poly").fit(X, y)


@pytest.mark.skipif(not _HAS_FULL, reason="requires 'full' feature")
def test_svm_unbounded_hang_guards():
    X, y = datasets.make_regression(50, 4, noise=1, random_state=0)
    Xc, yc = datasets.make_classification(50, 4, random_state=0)
    for bad_max_iter in (-1, 0):
        for est in [
            sr.SVR(kernel="linear", max_iter=bad_max_iter),
            sr.SVR(kernel="poly", max_iter=bad_max_iter),
            sr.NuSVR(kernel="linear", max_iter=bad_max_iter),
            sr.NuSVR(kernel="poly", max_iter=bad_max_iter),
        ]:
            with pytest.raises(ValueError, match="requires a positive max_iter"):
                est.fit(X, y)
        with pytest.raises(ValueError, match="requires a positive max_iter"):
            sr.SVC(kernel="sigmoid", max_iter=bad_max_iter).fit(Xc, yc)

    # Explicit max_iter finishes quickly without hanging
    sr.SVR(kernel="linear", max_iter=500).fit(X, y)
    sr.SVC(kernel="sigmoid", max_iter=500).fit(Xc, yc)


@pytest.mark.skipif(not _HAS_FULL, reason="requires 'full' feature")
@pytest.mark.parametrize("limit", [-1, 0, 1, 23, 60, 1000])
@pytest.mark.parametrize("ulps", [None, -1, 2])
def test_one_class_sigmoid_iteration_budget(limit, ulps):
    # On this nonconvex problem the first fractional step is at update
    # 23, and rounding the diagonal to float32 changes the path by 60.
    x, _ = datasets.make_circles(100, noise=.1, factor=.5, random_state=0)
    q, _ = datasets.make_circles(51, noise=.1, factor=.5, random_state=17)
    options = dict(kernel="sigmoid", max_iter=limit)
    if ulps is not None:
        # A tiny change to the diagonal can move a coefficient just
        # inside the box. Compare the path on either side of that event.
        scale = 1. / (x.shape[1] * x.var())
        options["gamma"] = scale + ulps * np.spacing(scale)
    ref = sk_svm.OneClassSVM(**options)
    fit = sr.OneClassSVM(**options)
    if 0 <= limit < 62:
        with pytest.warns(ConvergenceWarning):
            ref.fit(x)
        with pytest.warns(RuntimeWarning, match="terminated early"):
            fit.fit(x)
    else:
        ref.fit(x)
        fit.fit(x)
    assert (fit.n_iter_, fit.fit_status_) == (ref.n_iter_, ref.fit_status_)
    assert_array_equal(fit.support_, ref.support_)
    assert_array_equal(fit.support_vectors_, ref.support_vectors_)
    assert_array_equal(fit.n_support_, ref.n_support_)
    for attr in ("offset_", "intercept_", "dual_coef_"):
        assert_allclose(getattr(fit, attr), getattr(ref, attr), atol=1e-10, rtol=0)
    assert_allclose(fit.decision_function(q), ref.decision_function(q), atol=1e-10, rtol=0)
    assert_allclose(fit.score_samples(q), ref.score_samples(q), atol=1e-10, rtol=0)
    assert_array_equal(fit.predict(q), ref.predict(q))


@pytest.mark.skipif(not _HAS_FULL, reason="requires 'full' feature")
def test_one_class_sigmoid_refits_and_explicit_gamma():
    x = datasets.load_iris().data
    q = x[::7] + .125
    fit = sr.OneClassSVM(kernel="sigmoid")
    for gamma in ("scale", "auto", 0.02):
        fit.set_params(gamma=gamma).fit(x)
        ref = sk_svm.OneClassSVM(kernel="sigmoid", gamma=gamma).fit(x)
        assert_allclose(fit.decision_function(q), ref.decision_function(q), atol=1e-10, rtol=0)
        assert_array_equal(fit.predict(q), ref.predict(q))
    saved = fit.score_samples(q)
    for args in (dict(max_iter=-2), dict(tol=0.), dict(gamma=-.1)):
        with pytest.raises(ValueError):
            fit.set_params(max_iter=-1, tol=.001, gamma=.02).set_params(**args).fit(x)
        assert_array_equal(fit.score_samples(q), saved)
    fit.set_params(kernel="rbf", gamma="scale", max_iter=1000).fit(x)
    assert not hasattr(fit, "n_iter_") and not hasattr(fit, "fit_status_")
    assert_allclose(fit.score_samples(q) - fit.offset_, fit.decision_function(q))
