"""Integration tests for all newly bound native, FerroLearn, and meta estimators."""
import json
from pathlib import Path

import numpy as np
import pytest

import sklearn_rust as sr


def test_all_207_estimators_exported():
    est_path = Path(__file__).resolve().parents[1] / "docs" / "estimators.json"
    expected = {e["name"] for e in json.loads(est_path.read_text())}
    exported = set(sr.__all__)
    assert exported == expected
    for name in expected:
        assert hasattr(sr, name), f"Missing {name} on sklearn_rust"


def test_isotonic_and_polynomial():
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    y = np.array([1.0, 2.0, 1.5, 3.0, 5.0])
    iso = sr.IsotonicRegression(out_of_bounds="clip").fit(x, y)
    preds = iso.predict([-1.0, 1.5, 5.0])
    assert preds[0] == pytest.approx(1.0)
    assert preds[2] == pytest.approx(5.0)
    assert np.all(np.diff(preds) >= -1e-12)

    poly = sr.PolynomialFeatures(degree=2, include_bias=True).fit([[2.0, 3.0], [4.0, 5.0]])
    out = poly.transform([[2.0, 3.0]])
    assert out.shape == (1, 6)
    assert np.allclose(out[0], [1.0, 2.0, 3.0, 4.0, 6.0, 9.0])


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("outer,inner", [(False, False), (True, False), (False, True), (True, True)])
def test_multilabel_iterators_preserve_every_positive(outer, inner, sparse):
    from sklearn.preprocessing import MultiLabelBinarizer as Reference

    rows = [["b", "a", "b"], [], ["a"]]
    data = [iter(row) for row in rows] if inner else rows
    model = sr.MultiLabelBinarizer(sparse_output=sparse)
    z = model.fit_transform(iter(data) if outer else data)
    ref = Reference().fit(rows)
    np.testing.assert_array_equal(model.classes_, ref.classes_)
    if sparse:
        assert z.format == "csr" and z.nnz == 3
    np.testing.assert_array_equal(z.toarray() if sparse else z, ref.transform(rows))
    assert list(map(set, model.inverse_transform(z))) == list(map(set, rows))
    query = [[], ["b", "b"], ["b", "a"]]
    new = model.transform(iter(row) for row in query)
    np.testing.assert_array_equal(new.toarray() if sparse else new, ref.transform(query))


def test_multilabel_reads_each_row_before_requesting_the_next():
    def rows():
        row = []
        for label in [3, 1, 2]:
            row[:] = [label]
            yield row

    model = sr.MultiLabelBinarizer(sparse_output=True)
    z = model.fit_transform(rows())
    assert z.nnz == 3
    assert model.inverse_transform(z) == [(3,), (1,), (2,)]


def test_label_and_categorical_encoders():
    le = sr.LabelEncoder().fit(["cat", "dog", "cat", "bird"])
    codes = le.transform(["dog", "bird"])
    assert list(codes) == [2, 0]
    assert list(le.inverse_transform(codes)) == ["dog", "bird"]

    lb = sr.LabelBinarizer().fit(["a", "b", "c"])
    mat = lb.transform(["c", "a"])
    assert mat.shape == (2, 3)
    assert list(lb.inverse_transform(mat)) == ["c", "a"]

    mlb = sr.MultiLabelBinarizer().fit([["a", "b"], ["b", "c"]])
    mb = mlb.transform([["a", "c"]])
    assert mb.shape == (1, 3)
    assert mlb.inverse_transform(mb) == [("a", "c")]

    oe = sr.OrdinalEncoder().fit([["low", "a"], ["high", "b"]])
    enc = oe.transform([["high", "a"]])
    assert enc.shape == (1, 2)
    assert oe.inverse_transform(enc).tolist() == [["high", "a"]]

    ohe = sr.OneHotEncoder(sparse_output=False).fit([["red", "a"], ["blue", "b"]])
    oh = ohe.transform([["blue", "b"]])
    assert oh.shape == (1, 4)
    assert ohe.inverse_transform(oh).tolist() == [["blue", "b"]]

    # Mixed-type categorical columns preserve original int/str types
    mixed = [["red", 1], ["blue", 2]]
    oe_mixed = sr.OrdinalEncoder().fit(mixed)
    inv_oe = oe_mixed.inverse_transform(oe_mixed.transform(mixed)).tolist()
    assert inv_oe == mixed
    assert isinstance(inv_oe[0][1], int)

    ohe_mixed = sr.OneHotEncoder(sparse_output=False).fit(mixed)
    inv_ohe = ohe_mixed.inverse_transform(ohe_mixed.transform(mixed)).tolist()
    assert inv_ohe == mixed
    assert isinstance(inv_ohe[0][1], int)

    # Missing categorical values (None and NaN) are preserved and round-tripped
    missing_rows = [["red", 1.0], [None, np.nan], ["blue", 2.0]]
    oe_miss = sr.OrdinalEncoder().fit(missing_rows)
    inv_oe_miss = oe_miss.inverse_transform(oe_miss.transform(missing_rows)).tolist()
    assert inv_oe_miss[0] == ["red", 1.0]
    assert inv_oe_miss[1][0] is None and np.isnan(inv_oe_miss[1][1])
    assert inv_oe_miss[2] == ["blue", 2.0]

    ohe_miss = sr.OneHotEncoder(sparse_output=False).fit(missing_rows)
    inv_ohe_miss = ohe_miss.inverse_transform(ohe_miss.transform(missing_rows)).tolist()
    assert inv_ohe_miss[0] == ["red", 1.0]
    assert inv_ohe_miss[1][0] is None and np.isnan(inv_ohe_miss[1][1])
    assert inv_ohe_miss[2] == ["blue", 2.0]

    # OrdinalEncoder unknown-category validation and handling
    with pytest.raises(ValueError):
        sr.OrdinalEncoder(handle_unknown="invalid").fit(mixed)
    with pytest.raises(ValueError):
        sr.OrdinalEncoder(handle_unknown="use_encoded_value").fit(mixed)
    with pytest.raises(ValueError):
        sr.OrdinalEncoder(handle_unknown="error", unknown_value=-1).fit(mixed)
    oe_unk = sr.OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(mixed)
    enc_unk = oe_unk.transform([["green", 99]])
    assert enc_unk.tolist() == [[-1.0, -1.0]]
    assert oe_unk.inverse_transform(enc_unk).tolist() == [[None, None]]
    with pytest.raises(ValueError):
        oe_mixed.transform([["green", 99]])

    # Exact int/float comparison above 2^53 keeps distinct categories separate
    big_rows = [[9007199254740993], [9007199254740992.0]]
    oe_big = sr.OrdinalEncoder().fit(big_rows)
    assert len(oe_big.categories_[0]) == 2
    assert oe_big.transform(big_rows).tolist() == [[1.0], [0.0]]
    ohe_big = sr.OneHotEncoder(sparse_output=False).fit(big_rows)
    assert len(ohe_big.categories_[0]) == 2
    assert ohe_big.transform(big_rows).tolist() == [[0.0, 1.0], [1.0, 0.0]]


def test_feature_extraction_and_minibatch_decomposition():
    dv = sr.DictVectorizer().fit([{"a": 1.0, "b": 2.0}, {"b": 3.0, "c": 4.0}])
    assert dv.transform([{"a": 2.0, "c": 1.0}]).shape == (1, 3)

    fh = sr.FeatureHasher(n_features=8).fit([])
    assert fh.transform([{"x": 1.0, "y": -2.0}]).shape == (1, 8)
    fh_default = sr.FeatureHasher().fit([])
    assert fh_default.transform([{"x": 1.0}]).shape == (1, 2**20)

    hv = sr.HashingVectorizer(n_features=16).fit([])
    assert hv.transform(["rust machine learning", "scikit learn"]).shape == (2, 16)
    hv_default = sr.HashingVectorizer().fit([])
    assert hv_default.transform(["hello world"]).shape == (1, 2**20)

    pe = sr.PatchExtractor(patch_size=(2, 2)).fit([])
    patches = pe.transform(np.arange(9.0).reshape(3, 3))
    assert patches.shape == (4, 4)

    rng = np.random.default_rng(0)
    X = rng.normal(size=(24, 6))
    mbd = sr.MiniBatchDictionaryLearning(n_components=4, batch_size=8, max_iter=5, random_state=0).fit(X)
    assert mbd.transform(X).shape == (24, 4)
    mbspca = sr.MiniBatchSparsePCA(n_components=4, batch_size=8, max_iter=5, random_state=0).fit(X)
    assert mbspca.transform(X).shape == (24, 4)


@pytest.mark.skipif(not hasattr(sr._native, "FerroSvc"), reason="requires 'full' feature")
def test_svms():
    X = np.array([[0.0, 0.0], [0.2, 0.1], [0.1, 0.2], [5.0, 5.0], [5.2, 4.9], [4.9, 5.2]])
    y = np.array([0, 0, 0, 1, 1, 1])
    y_reg = np.array([0.0, 0.3, 0.3, 10.0, 10.1, 10.1])

    for clf in [
        sr.SVC(kernel="linear", probability=True),
        sr.LinearSVC(),
        sr.NuSVC(kernel="rbf", nu=0.25),
    ]:
        clf.fit(X, y)
        assert np.array_equal(clf.predict(X), y)
        assert clf.decision_function(X).shape[0] == 6

    for reg in [
        sr.SVR(kernel="linear", max_iter=500),
        sr.LinearSVR(),
        sr.NuSVR(kernel="linear", nu=0.5, max_iter=500),
    ]:
        reg.fit(X, y_reg)
        assert reg.predict(X).shape == (6,)

    oc = sr.OneClassSVM(kernel="rbf", nu=0.2).fit(X[:3])
    assert oc.predict(X[:3]).shape == (3,)


def test_gaussian_processes():
    X = np.array([[0.0, 0.0], [0.1, -0.1], [-0.1, 0.1], [6.0, 6.0], [6.1, 5.9], [5.9, 6.1]])
    y = np.array([0, 0, 0, 1, 1, 1])
    y_reg = np.array([0.0, 0.1, -0.1, 6.0, 6.1, 5.9])

    gpr = sr.GaussianProcessRegressor(alpha=1e-4).fit(X, y_reg)
    mean, std = gpr.predict(X, return_std=True)
    assert np.allclose(mean, y_reg, atol=5e-2)
    assert np.all(std >= 0)

    gpc = sr.GaussianProcessClassifier().fit(X, y)
    assert gpc.predict_proba(X).shape == (6, 2)


@pytest.mark.skipif(not hasattr(sr._native, "FerroSvc"), reason="requires 'full' feature")
def test_mixtures():
    X = np.array([[0.0, 0.0], [0.1, -0.1], [-0.1, 0.1], [6.0, 6.0], [6.1, 5.9], [5.9, 6.1]])

    for gm in [sr.GaussianMixture(n_components=2, random_state=0), sr.BayesianGaussianMixture(n_components=2, random_state=0)]:
        labels = gm.fit_predict(X)
        assert len(np.unique(labels)) == 2
        assert gm.predict_proba(X).shape == (6, 2)


def test_neural_default_solvers():
    X = np.array([[0.0, 0.0], [0.1, -0.1], [-0.1, 0.1], [6.0, 6.0], [6.1, 5.9], [5.9, 6.1]])
    y = np.array([0, 0, 0, 1, 1, 1])
    y_reg = np.array([0.0, 0.1, -0.1, 6.0, 6.1, 5.9])
    mlpc = sr.MLPClassifier(hidden_layer_sizes=(8,), max_iter=50, random_state=0).fit(X, y)
    assert mlpc.predict_proba(X).shape == (6, 2)

    mlpr = sr.MLPRegressor(hidden_layer_sizes=(8,), max_iter=50, random_state=0).fit(X, y_reg)
    assert mlpr.predict(X).shape == (6,)

    rbm = sr.BernoulliRBM(n_components=3, n_iter=5, batch_size=3, random_state=0).fit(np.clip(X / 10.0, 0, 1))
    assert rbm.transform(np.clip(X / 10.0, 0, 1)).shape == (6, 3)


@pytest.mark.skipif(not hasattr(sr._native, "FerroSvc"), reason="requires 'full' feature")
def test_ferro_trees_and_ensembles():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(40, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    y_reg = 2.0 * X[:, 0] - X[:, 1]

    for clf in [
        sr.HistGradientBoostingClassifier(max_iter=10, min_samples_leaf=2, random_state=0),
        sr.AdaBoostClassifier(n_estimators=10, random_state=0),
        sr.BaggingClassifier(n_estimators=5, random_state=0),
    ]:
        clf.fit(X, y)
        assert clf.predict(X).shape == (40,)

    for reg in [
        sr.HistGradientBoostingRegressor(max_iter=10, min_samples_leaf=2, random_state=0),
        sr.AdaBoostRegressor(n_estimators=10, random_state=0),
        sr.BaggingRegressor(n_estimators=5, random_state=0),
    ]:
        reg.fit(X, y_reg)
        assert reg.predict(X).shape == (40,)

    iso = sr.IsolationForest(n_estimators=20, random_state=0).fit(X)
    assert set(iso.predict(X)).issubset({-1, 1})

    rte = sr.RandomTreesEmbedding(n_estimators=5, max_depth=3, random_state=0).fit(X)
    assert rte.transform(X).shape[0] == 40


def _same_blocks(actual, expected):
    from scipy import sparse

    assert actual.shape == expected.shape
    assert sparse.issparse(actual) == sparse.issparse(expected)
    if sparse.issparse(expected):
        assert actual.format == "csr"
        actual, expected = actual.toarray(), expected.toarray()
    assert actual.dtype.kind != "O"
    np.testing.assert_allclose(actual, expected, atol=1e-13)


@pytest.mark.parametrize("kind", ["one", "mixed", "sparse", "dense"])
def test_column_transformer_branch_storage_and_held_out_order(kind):
    from sklearn import preprocessing
    from sklearn.compose import ColumnTransformer

    def branches(lib):
        cat = lib.OneHotEncoder(handle_unknown="ignore")
        if kind == "one":
            return [("category", cat, [0])]
        if kind == "dense":
            return [("number", lib.StandardScaler(), [1]), ("original", "passthrough", [0])]
        second = lib.StandardScaler() if kind == "mixed" else lib.OneHotEncoder(handle_unknown="ignore")
        return [("category", cat, [0]), ("second", second, [1])]

    x = np.array([[0, 4], [1, 5], [0, 8]])
    q = np.array([[1, 8], [7, 4]])
    model = sr.ColumnTransformer(branches(sr))
    ref = ColumnTransformer(branches(preprocessing))
    _same_blocks(model.fit_transform(x), ref.fit_transform(x))
    assert model.sparse_output_ == ref.sparse_output_
    _same_blocks(model.transform(q), ref.transform(q))


@pytest.mark.parametrize("threshold", [0., .25, .3, 1.])
def test_column_transformer_learns_strict_density_cutoff_once(threshold):
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder

    x = np.arange(4)[:, None]  # Training density is exactly 1/4.
    q = [[17], [18]]  # Discarded categories make this density zero.
    model = sr.ColumnTransformer([("a", sr.OneHotEncoder(handle_unknown="ignore"), [0])],
                                 sparse_threshold=threshold)
    ref = ColumnTransformer([("a", OneHotEncoder(handle_unknown="ignore"), [0])],
                            sparse_threshold=threshold)
    model.fit(x)
    ref.fit(x)
    assert model.sparse_output_ == ref.sparse_output_ == (threshold > .25)
    _same_blocks(model.transform(q), ref.transform(q))


def test_column_transformer_counts_dense_zeros_as_stored():
    x = np.column_stack([np.arange(4), np.zeros(4)])
    model = sr.ColumnTransformer([("id", sr.OneHotEncoder(), [0])], remainder="passthrough")
    # Four stored indicators plus four stored dense zeros: 8/20, not 4/20.
    assert isinstance(model.fit_transform(x), np.ndarray)
    assert not model.sparse_output_
    with pytest.raises(ValueError, match="sparse_threshold"):
        model.set_params(sparse_threshold=1.1).fit(x)
    np.testing.assert_array_equal(model.transform([[2, 5]]), [[0, 0, 1, 0, 5]])


@pytest.mark.parametrize("kind", ["mixed", "sparse", "dense"])
def test_feature_union_preserves_sparse_outputs_and_weights(kind):
    from sklearn import preprocessing
    from sklearn.pipeline import FeatureUnion

    def branches(lib):
        def cat():
            return lib.OneHotEncoder(handle_unknown="ignore")
        return [("left", lib.StandardScaler() if kind == "dense" else cat()),
                ("right", cat() if kind == "sparse" else lib.StandardScaler())]

    weights = {"left": -2., "right": .5}
    model = sr.FeatureUnion(branches(sr), transformer_weights=weights)
    ref = FeatureUnion(branches(preprocessing), transformer_weights=weights)
    x = np.array([[0, 4], [1, 5], [0, 8]])
    _same_blocks(model.fit_transform(x), ref.fit_transform(x))
    q = np.array([[1, 5], [2, 4]])
    _same_blocks(model.transform(q), ref.transform(q))


def test_wide_sparse_branches_stay_compressed(monkeypatch):
    from scipy import sparse

    def forbid_dense(*args, **kwargs):
        raise AssertionError("Unexpected dense indicator table")

    monkeypatch.setattr(sparse.csr_matrix, "toarray", forbid_dense)
    x = np.arange(4096)[:, None]
    for model in (sr.ColumnTransformer([("id", sr.OneHotEncoder(), [0])]),
                  sr.FeatureUnion([("id", sr.OneHotEncoder())])):
        z = model.fit_transform(x)
        assert z.shape == (len(x), len(x)) and z.nnz == len(x)
        np.testing.assert_array_equal(model.transform([[47], [3]]).indices, [47, 3])


def test_dense_composition_needs_no_scipy(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.sparse", None)
    x = np.array([[2., 3.], [4., 5.]])
    col = sr.ColumnTransformer([("scaled", sr.StandardScaler(), [0, 1])])
    union = sr.FeatureUnion([("scaled", sr.StandardScaler())])
    for model in (col, union):
        np.testing.assert_array_equal(model.fit_transform(x), [[-1., -1.], [1., 1.]])
        np.testing.assert_array_equal(model.transform([[3., 4.]]), [[0., 0.]])


@pytest.mark.parametrize("method", ["fit", "fit_transform"])
def test_column_transformer_reused_scaler_fits_each_branch_independently(method):
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import StandardScaler

    def branches(scaler):
        return [("a", scaler, [0]), ("b", scaler, [1])]

    template = sr.StandardScaler()
    model = sr.ColumnTransformer(branches(template))
    ref = ColumnTransformer(branches(StandardScaler()))
    x = np.array([[0., 10.], [2., 14.]])
    for shift in ([0., 0.], [17., -32.]):
        train = x + shift
        query = np.array([[1., 12.], [-1., 16.]]) + shift
        actual = getattr(model, method)(train)
        expected = getattr(ref, method)(train)
        if method == "fit_transform":
            np.testing.assert_allclose(actual, expected)
        np.testing.assert_allclose(model.transform(query), ref.transform(query))
        np.testing.assert_allclose(model.transform(train), ref.transform(train))
        assert model.transformers_[0][1] is not model.transformers_[1][1]
        assert not hasattr(template, "n_features_in_")

    # A bad second branch must not replace the first fitted branch.
    with pytest.raises(IndexError):
        model.fit(x[:, :1])
    np.testing.assert_allclose(model.transform(query), ref.transform(query))


def test_column_transformer_keeps_cross_fitted_values_and_branch_order():
    from sklearn.compose import ColumnTransformer
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import TargetEncoder

    def branches(encoder):
        return [("keep", "passthrough", [2]), ("omit", "drop", [1]), ("mean", encoder, [0])]

    x = np.array([[0, 10, 1, 4], [1, 11, 2, 5], [0, 12, 3, 6], [1, 13, 4, 7]])
    y = np.array([1., 2., 7., 8.])
    cfg = dict(cv=KFold(2), target_type="continuous", smooth=0.)
    template = sr.TargetEncoder(**cfg).fit(x[:, :1], -y)
    model = sr.ColumnTransformer(branches(template), remainder="passthrough")
    ref = ColumnTransformer(branches(TargetEncoder(**cfg)), remainder="passthrough")
    training = model.fit_transform(x, y)
    np.testing.assert_allclose(training, ref.fit_transform(x, y))
    np.testing.assert_allclose(model.transform(x), ref.transform(x))
    assert not np.array_equal(training[:, 1], model.transform(x)[:, 1])
    assert template.target_mean_ == -y.mean()


def test_meta_estimators_and_composers():
    rng = np.random.default_rng(11)
    X = rng.normal(size=(45, 4))
    y_bin = (X[:, 0] + X[:, 1] > 0).astype(int)
    y_multi = np.where(X[:, 0] > 0.5, 2, np.where(X[:, 0] < -0.5, 0, 1))
    y_reg = 3.0 * X[:, 0] - 1.5 * X[:, 1] + 2.0

    ft = sr.FunctionTransformer(func=lambda a: a * 2.0, inverse_func=lambda a: a / 2.0, validate=True).fit(X)
    assert np.allclose(ft.inverse_transform(ft.transform(X)), X)

    frozen = sr.FrozenEstimator(sr.Ridge(alpha=1.0).fit(X, y_reg))
    assert np.allclose(frozen.fit(X * 10, y_reg * 10).predict(X), frozen.estimator.predict(X))

    pipe = sr.Pipeline([("scale", sr.StandardScaler()), ("ridge", sr.Ridge(alpha=1.0))]).fit(X, y_reg)
    assert pipe.score(X, y_reg) > 0.9

    fu = sr.FeatureUnion([("s", sr.StandardScaler()), ("p", sr.PolynomialFeatures(degree=2))]).fit(X)
    assert fu.transform(X).shape[0] == 45

    ct = sr.ColumnTransformer([("s", sr.StandardScaler(), [0, 1])], remainder="passthrough").fit(X)
    assert ct.transform(X).shape == (45, 4)

    # Boolean mask and negative indices with remainder="passthrough" must normalize column positions
    ct_mask = sr.ColumnTransformer([("p", "passthrough", [False, False, True])], remainder="passthrough")
    assert ct_mask.fit_transform([[0, 1, 2]]).tolist() == [[2, 0, 1]]
    assert ct_mask.transform([[10, 20, 30]]).tolist() == [[30, 10, 20]]

    ct_neg = sr.ColumnTransformer([("p", "passthrough", [-1])], remainder="passthrough")
    assert ct_neg.fit_transform([[0, 1, 2]]).tolist() == [[2, 0, 1]]
    assert ct_neg.transform([[10, 20, 30]]).tolist() == [[30, 10, 20]]

    ttr = sr.TransformedTargetRegressor(regressor=sr.Ridge(), transformer=sr.StandardScaler()).fit(X, y_reg)
    assert ttr.score(X, y_reg) > 0.9

    gs = sr.GridSearchCV(sr.Ridge(), {"alpha": [0.1, 1.0, 10.0]}, cv=3).fit(X, y_reg)
    assert gs.best_params_["alpha"] in [0.1, 1.0, 10.0]

    rs = sr.RandomizedSearchCV(sr.Ridge(), {"alpha": [0.1, 1.0, 10.0]}, n_iter=2, cv=3, random_state=0).fit(X, y_reg)
    assert rs.predict(X).shape == (45,)

    ftc = sr.FixedThresholdClassifier(sr.LogisticRegression(), threshold=0.5).fit(X, y_bin)
    assert ftc.predict(X).shape == (45,)

    ttc = sr.TunedThresholdClassifierCV(sr.LogisticRegression(), cv=3, thresholds=11).fit(X, y_bin)
    assert 0.0 <= ttc.best_threshold_ <= 1.0

    cal = sr.CalibratedClassifierCV(sr.LogisticRegression(), method="sigmoid", cv=3).fit(X, y_bin)
    assert np.allclose(cal.predict_proba(X).sum(axis=1), 1.0)

    for mc in [
        sr.OneVsRestClassifier(sr.LogisticRegression()),
        sr.OneVsOneClassifier(sr.LogisticRegression()),
        sr.OutputCodeClassifier(sr.LogisticRegression(), random_state=0),
    ]:
        mc.fit(X, y_multi)
        assert mc.predict(X).shape == (45,)

    Y_reg2 = np.column_stack([y_reg, y_reg * 2.0])
    for mor in [sr.MultiOutputRegressor(sr.Ridge()), sr.RegressorChain(sr.Ridge())]:
        mor.fit(X, Y_reg2)
        assert mor.predict(X).shape == (45, 2)

    Y_bin2 = np.column_stack([y_bin, 1 - y_bin])
    for moc in [sr.MultiOutputClassifier(sr.LogisticRegression()), sr.ClassifierChain(sr.LogisticRegression())]:
        moc.fit(X, Y_bin2)
        assert moc.predict(X).shape == (45, 2)

    vc = sr.VotingClassifier([("lr", sr.LogisticRegression()), ("nb", sr.GaussianNB())], voting="soft").fit(X, y_bin)
    assert vc.predict_proba(X).shape == (45, 2)

    # Hard voting must sum weights per class
    class _Const:
        def __init__(self, v):
            self.v = v
        def fit(self, X, y):
            return self
        def predict(self, X):
            return np.full(len(X), self.v)

    vc_w = sr.VotingClassifier([("a", _Const(0)), ("b", _Const(0)), ("c", _Const(1))], voting="hard", weights=[1, 1, 5]).fit(X, y_bin)
    assert vc_w.predict(X[:2]).tolist() == [1, 1]

    vr = sr.VotingRegressor([("r1", sr.Ridge(alpha=0.1)), ("r2", sr.Ridge(alpha=1.0))]).fit(X, y_reg)
    assert vr.predict(X).shape == (45,)

    sc = sr.StackingClassifier([("lr", sr.LogisticRegression()), ("nb", sr.GaussianNB())], cv=3).fit(X, y_bin)
    assert sc.predict(X).shape == (45,)

    sr_est = sr.StackingRegressor([("r1", sr.Ridge(alpha=0.1)), ("r2", sr.Ridge(alpha=1.0))], cv=3).fit(X, y_reg)
    assert sr_est.predict(X).shape == (45,)

    rfe = sr.RFE(sr.Ridge(), n_features_to_select=2).fit(X, y_reg)
    assert rfe.transform(X).shape == (45, 2)

    rfecv = sr.RFECV(sr.Ridge(), min_features_to_select=2, cv=3).fit(X, y_reg)
    assert rfecv.transform(X).shape[0] == 45

    sfm = sr.SelectFromModel(sr.Ridge(), max_features=2).fit(X, y_reg)
    assert sfm.transform(X).shape[1] <= 2

    sfs = sr.SequentialFeatureSelector(sr.Ridge(), n_features_to_select=2, cv=3).fit(X, y_reg)
    assert sfs.transform(X).shape == (45, 2)


def test_nested_params_and_stratified_cv():
    rng = np.random.default_rng(42)
    X_reg = rng.normal(size=(30, 3))
    y_reg = 2.0 * X_reg[:, 0] - X_reg[:, 1]
    pipe = sr.Pipeline([("scale", sr.StandardScaler()), ("ridge", sr.Ridge(alpha=1.0))])
    params = pipe.get_params(deep=True)
    assert "ridge__alpha" in params
    pipe.set_params(ridge__alpha=5.0)
    assert pipe.named_steps["ridge"].alpha == 5.0

    gs_pipe = sr.GridSearchCV(pipe, {"ridge__alpha": [0.1, 1.0, 10.0]}, cv=3).fit(X_reg, y_reg)
    assert gs_pipe.best_params_["ridge__alpha"] in [0.1, 1.0, 10.0]

    # Ordered labels with cv=2 must stratify instead of failing with single-class folds
    X_ord = np.vstack([rng.normal(loc=-2.0, size=(10, 2)), rng.normal(loc=2.0, size=(10, 2))])
    y_ord = np.array([0] * 10 + [1] * 10)
    gs_clf = sr.GridSearchCV(sr.LogisticRegression(), {"alpha": [0.1, 1.0]}, cv=2).fit(X_ord, y_ord)
    assert gs_clf.best_score_ >= 0.9

    for scoring in ["accuracy", "balanced_accuracy", "f1", lambda yt, yp: float(np.mean(yt == yp))]:
        ttc = sr.TunedThresholdClassifierCV(sr.LogisticRegression(), scoring=scoring, cv=2, thresholds=11).fit(X_ord, y_ord)
        assert 0.0 <= ttc.best_threshold_ <= 1.0

    # FixedThresholdClassifier.pos_label honors first class, second class, and rejects invalid
    ft_pos1 = sr.FixedThresholdClassifier(sr.LogisticRegression(), threshold=0.8, pos_label=1).fit(X_ord, y_ord)
    ft_pos0 = sr.FixedThresholdClassifier(sr.LogisticRegression(), threshold=0.8, pos_label=0).fit(X_ord, y_ord)
    probs = ft_pos1.predict_proba(X_ord)
    assert np.array_equal(ft_pos1.predict(X_ord), np.where(probs[:, 1] >= 0.8, 1, 0))
    assert np.array_equal(ft_pos0.predict(X_ord), np.where(probs[:, 0] >= 0.8, 0, 1))
    with pytest.raises(ValueError):
        sr.FixedThresholdClassifier(sr.LogisticRegression(), pos_label=99).fit(X_ord, y_ord)

    # TunedThresholdClassifierCV defaults to balanced_accuracy (matching sklearn)
    ttc_default = sr.TunedThresholdClassifierCV(sr.LogisticRegression(), cv=2, thresholds=11)
    assert ttc_default.scoring == "balanced_accuracy"
    ttc_default.fit(X_ord, y_ord)
    assert ttc_default.best_score_ >= 0.9
