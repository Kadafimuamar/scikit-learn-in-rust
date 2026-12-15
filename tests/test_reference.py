"""Numerical checks against the independent Python implementations."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn import cluster, feature_selection, impute, linear_model, naive_bayes, neighbors, preprocessing
from sklearn.metrics import adjusted_rand_score
from sklearn import dummy, metrics
from sklearn.base import clone

import sklearn_rust as rust


@pytest.mark.parametrize("values", [
    np.array([True, False, False, True]),
    np.array([1., -1., 1., 0.], dtype=np.float32),
    np.array([2**64 - 1, 2**63, 2**64 - 2, 2**63 + 1, 2**63 - 1, 1, 2**64 - 1], dtype=np.uint64),
])
def test_label_encoder_keeps_exact_vocabulary_and_dtype(values):
    ours = rust.LabelEncoder().fit(values[::-1])
    ref = preprocessing.LabelEncoder().fit(values[::-1])
    assert_array_equal(ours.classes_, ref.classes_, strict=True)
    codes = ref.transform(values)
    assert_array_equal(ours.transform(values), codes, strict=True)
    assert_array_equal(ours.inverse_transform(codes), values, strict=True)
    assert_array_equal(ours.fit_transform(values), codes, strict=True)
    if values.dtype.kind == "u":
        with pytest.raises(ValueError):
            ours.transform(np.array([2**63 + 2], dtype=np.uint64))


def test_upper_unsigned_categories_compare_exactly_with_floats():
    # The first two integers would tie in f64. The final float lies just
    # beyond the full u64 range, not at its largest valid integer.
    rows = [[2**63 + 1], [float(2**63)], [2**63], [2**64 - 1], [float(2**64)], [-1]]
    codes = [2, 1, 1, 3, 4, 0]
    assert_array_equal(rust.OrdinalEncoder().fit_transform(rows)[:, 0], codes)
    hot = rust.OneHotEncoder(sparse_output=False).fit_transform(rows)
    assert_array_equal(hot, np.eye(5)[codes])


@pytest.mark.parametrize("name", ["r2_score", "mean_absolute_error", "mean_squared_error", "root_mean_squared_error"])
def test_regression_scores(name, data):
    _, y, _ = data
    score = getattr(rust.metrics, name)
    ref = getattr(metrics, name)
    for actual in (y[:100], np.ones(100)):
        assert_allclose(score(actual, y[100:200]), ref(actual, y[100:200]))
    with pytest.raises(ValueError):
        score(y, y[:-1])


def test_classification_scores():
    y = ["ok"] * 8 + ["late"] * 2
    pred = ["ok"] * 7 + ["late", "ok", "late"]
    for name in ("accuracy_score", "balanced_accuracy_score", "f1_score"):
        kwargs = {"pos_label": "late"} if name == "f1_score" else {}
        assert_allclose(getattr(rust.metrics, name)(y, pred, **kwargs),
                        getattr(metrics, name)(y, pred, **kwargs))


def test_baselines_ignore_query_features(data):
    x, y, query = data
    labels = np.where(y < 0, "first", "second")
    model = rust.DummyClassifier().fit(x, labels)
    ref = dummy.DummyClassifier().fit(x, labels)
    assert_array_equal(model.predict(query), ref.predict(query))
    assert_allclose(model.predict_proba(query), ref.predict_proba(query))
    for strategy in ["mean", "median"]:
        reg = rust.DummyRegressor(strategy=strategy).fit(x, y)
        control = dummy.DummyRegressor(strategy=strategy).fit(x, y)
        assert_allclose(reg.predict(query), control.predict(query))


@pytest.fixture
def data():
    rng = np.random.default_rng(14)
    x = rng.normal(size=(4103, 9))
    x[:, 3] = 1.0
    x[:, -1] = x[:, 1] + x[:, 2]
    y = x @ rng.normal(size=x.shape[1]) + rng.normal(size=len(x))
    return x, y, rng.normal(size=(150, 9))


def test_strided_scaling_and_independent_batches(data):
    x, _, query = data
    x = x[::-1, ::2]
    reference = preprocessing.StandardScaler().fit(x)
    scaler = rust.StandardScaler()
    for chunk in np.array_split(x, 17):
        scaler.partial_fit(chunk)
    assert_allclose(scaler.var_, reference.var_, atol=1e-12)
    z = scaler.transform(query[:, ::2])
    assert_allclose(z, reference.transform(query[:, ::2]), atol=1e-12)
    assert_allclose(scaler.inverse_transform(z), query[:, ::2], atol=1e-12)


def test_scaler_inverse_checks_width_and_tracks_only_accepted_samples():
    scaler = rust.StandardScaler()
    reference = preprocessing.StandardScaler()
    x = np.array([[8., 7.], [12., 7.], [5., 7.], [11., 8.]])
    scores = np.array([[0., -2.], [1.5, 0.5], [-3., 4.]])[::-1, ::-1]
    copy = scores.copy()
    with pytest.raises(ValueError):
        scaler.inverse_transform(scores)
    for count, batch in [(2, x[:2]), (4, x[2:])]:
        reference.partial_fit(batch)
        scaler.partial_fit(batch)
        assert scaler.n_samples_seen_ == reference.n_samples_seen_ == count
        with pytest.raises(ValueError):
            scaler.partial_fit([[1., 2.], [3., np.inf]])
        for model in (reference, scaler):
            with pytest.raises(ValueError):
                model.inverse_transform([[1.], [-2.]])
        assert scaler.n_samples_seen_ == count
        assert_allclose(scaler.inverse_transform(scores), reference.inverse_transform(scores))
        assert_array_equal(scores, copy)
    scaler.fit(x[:1])
    assert scaler.n_samples_seen_ == 1
    assert_array_equal(scaler.inverse_transform([[1., -2.]]), [[9., 5.]])


@pytest.mark.parametrize("alpha", [0.05, 10, 1000])
def test_streaming_ridge(data, alpha):
    x, y, query = data
    reference = linear_model.Ridge(alpha=alpha).fit(x, y)
    model = rust.Ridge(alpha)
    for batch in np.array_split(np.arange(len(x)), 11):
        model.partial_fit(x[batch], y[batch])
    assert_allclose(model.predict(query), reference.predict(query), atol=1e-9)
    assert_allclose(model.coef_, reference.coef_, atol=1e-9)
    assert clone(model).alpha == alpha


@pytest.mark.parametrize("name", ["RobustScaler", "MaxAbsScaler", "MinMaxScaler"])
def test_scaling_train_only_with_outliers_and_constants(name, data):
    x, _, query = data
    x = x[:200, ::-1].copy()
    x[1, 0] = -1e5
    x[:, 1] = 0
    model = getattr(rust, name)()
    ref = getattr(preprocessing, name)().fit(x)
    if name == "RobustScaler":
        model.fit(x)
        assert_allclose(model.center_, ref.center_)
    else:
        for batch in np.array_split(x, 9):
            model.partial_fit(batch)
    assert_allclose(model.scale_, ref.scale_, atol=1e-14)
    assert_allclose(model.transform(query), ref.transform(query), atol=1e-14)
    assert_allclose(model.inverse_transform(model.transform(query)), query, atol=1e-9)


def test_minimum_norm_solution(data):
    x, y, query = data
    reference = linear_model.LinearRegression().fit(x, y)
    model = rust.LinearRegression().fit(x, y)
    assert_allclose(model.coef_, reference.coef_, atol=1e-9)
    assert_allclose(model.predict(query), reference.predict(query), atol=1e-9)


def test_class_posteriors_with_late_class(data):
    x, _, query = data
    x, query = x[:, :3], query[:, :3]
    labels = np.where(x[:, 0] > 0, "green", "blue")
    model = rust.GaussianNB()
    for cls in np.unique(labels):
        keep = labels == cls
        model.partial_fit(x[keep], labels[keep], classes=["blue", "green"])
    reference = naive_bayes.GaussianNB().fit(x, labels)
    assert_allclose(model.predict_proba(query), reference.predict_proba(query), atol=1e-10)
    assert_array_equal(model.predict(query), reference.predict(query))


def test_cluster_partition_and_inertia():
    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(center, 0.1, (200, 2)) for center in [-4, 0, 4]])
    model = rust.KMeans(3, random_state=5).fit(x)
    reference = cluster.KMeans(3, random_state=5).fit(x)
    assert adjusted_rand_score(reference.labels_, model.predict(x)) == 1.0
    assert_allclose(model.inertia_, reference.inertia_)


def test_density(data):
    x, _, query = data
    model = rust.KernelDensity(0.8).fit(x)
    reference = neighbors.KernelDensity(bandwidth=0.8).fit(x)
    assert_allclose(model.score_samples(query), reference.score_samples(query), atol=1e-10)


def test_nearest_centroid(data):
    x, y, query = data
    labels = np.select([y < -1, y > 1], ["low", "high"], default="mid")
    x, query = x[:, :3], query[:, :3]
    model = rust.NearestCentroid().fit(x, labels)
    ref = neighbors.NearestCentroid().fit(x, labels)
    assert_allclose(model.centroids_, ref.centroids_)
    assert_array_equal(model.predict(query), ref.predict(query))
    with pytest.raises(ValueError):
        model.fit(x, np.zeros(len(x)))


@pytest.mark.parametrize("norm", ["l1", "l2", "max"])
def test_row_transforms(norm):
    x = np.array([[0, 0, 0], [-2, 0, 3], [1, 1, 2]], dtype=float)
    assert_allclose(rust.Normalizer(norm).fit_transform(x),
                    preprocessing.Normalizer(norm).fit_transform(x))
    assert_array_equal(rust.Binarizer(threshold=1).transform(x),
                       preprocessing.Binarizer(threshold=1).transform(x))
    with pytest.raises(ValueError):
        rust.Normalizer(norm).fit(x).transform([[1]])


@pytest.mark.parametrize("strategy", ["mean", "median"])
def test_imputation_and_selection(strategy):
    x = np.array([[1., 2., np.nan], [2., 2., np.nan], [12., 2., np.nan], [np.nan, 2., np.nan]])
    test = np.array([[np.nan, 99., np.nan], [1., -4., 7.]])
    opts = dict(strategy=strategy, keep_empty_features=True)
    ours = rust.SimpleImputer(**opts).fit(x)
    ref = impute.SimpleImputer(**opts).fit(x)
    assert_allclose(ours.statistics_, ref.statistics_)
    assert_allclose(ours.transform(test), ref.transform(test))
    assert rust.SimpleImputer().fit_transform(x).shape == (4, 2)
    selector = rust.VarianceThreshold(0.1).fit(ours.transform(x))
    control = feature_selection.VarianceThreshold(0.1).fit(ref.transform(x))
    assert_array_equal(selector.get_support(), control.get_support())
    assert_allclose(selector.transform(ours.transform(test)), control.transform(ref.transform(test)))


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_neighbors_match_brute_search(data, weights):
    x, y, query = data
    x, query = x[:201, ::2], query[:21, ::2]
    y = y[:len(x)]
    labels = np.where(y < -1, "low", np.where(y > 1, "high", "middle"))
    params = dict(n_neighbors=7, weights=weights)
    cls = rust.KNeighborsClassifier(**params).fit(x, labels)
    ref = neighbors.KNeighborsClassifier(**params, algorithm="brute").fit(x, labels)
    assert_array_equal(cls.classes_, ref.classes_)
    assert_array_equal(cls.predict(query), ref.predict(query))
    assert_allclose(cls.predict_proba(query), ref.predict_proba(query), atol=1e-12)
    distances, indices = ref.kneighbors(query)
    assert_array_equal(cls.kneighbors(query, return_distance=False), indices)
    assert_allclose(cls.kneighbors(query)[0], distances, atol=1e-12)
    reg = rust.KNeighborsRegressor(**params).fit(x, y)
    ref_reg = neighbors.KNeighborsRegressor(**params, algorithm="brute").fit(x, y)
    assert_allclose(reg.predict(query), ref_reg.predict(query), atol=1e-12)
    assert_array_equal(reg.kneighbors(query)[1], indices)
    assert clone(reg).get_params() == params


def test_neighbors_duplicate_rows_and_failed_refit():
    x = [[2], [2], [4], [6]]
    y = ["z", "a", "z", "z"]
    model = rust.KNeighborsClassifier(4, weights="distance").fit(x, y)
    ref = neighbors.KNeighborsClassifier(4, weights="distance").fit(x, y)
    assert_allclose(model.predict_proba([[2]]), ref.predict_proba([[2]]))
    with pytest.raises(ValueError):
        model.fit(x, ["other"])
    assert_array_equal(model.predict([[2]]), ["a"])
    with pytest.raises(ValueError):
        rust.KNeighborsRegressor(0).fit(x, [1, 2, 3, 4])
    with pytest.raises(ValueError):
        rust.KNeighborsClassifier(1, weights="bad").fit(x, y)
    with pytest.raises(ValueError):
        model.score(x, np.asarray(y).reshape(-1, 1))


def test_reject_bad_batches_without_corrupting_model():
    model = rust.Ridge().fit([[0], [1]], [0, 1])
    before = model.predict([[2]])
    with pytest.raises(ValueError):
        model.partial_fit([[1, 2]], [3])
    assert_allclose(model.predict([[2]]), before)
    with pytest.raises(ValueError):
        rust.StandardScaler().fit([[np.inf]])
    with pytest.raises(ValueError):
        rust.GaussianNB().predict([[0]])
