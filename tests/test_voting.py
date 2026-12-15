"""Member outputs, signed aggregation and estimator protocol at the binding boundary."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import sklearn_rust as rust

pytest.importorskip("sklearn")
from scipy.sparse import csr_array
from sklearn import ensemble, naive_bayes
from sklearn.base import clone, get_tags
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.exceptions import NotFittedError
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.utils.validation import check_is_fitted


@pytest.mark.parametrize("voting,flatten", [("hard", True), ("hard", False),
                                            ("soft", True), ("soft", False)])
@pytest.mark.parametrize("labels", [["zebra", "lemur", "ant"], [99, -7, 12]])
def test_classifier_features_retain_active_member_and_encoded_class_order(voting, flatten, labels):
    x = np.arange(18.)[:, None]
    y = np.repeat(labels, [9, 6, 3])
    q = [[0.2], [9.1], [16.9]]
    params = dict(voting=voting, weights=[-1, 900, 2], flatten_transform=flatten)
    tree = rust.DecisionTreeClassifier(max_depth=1, random_state=7)
    model = rust.VotingClassifier([("z", tree), ("off", "drop"), ("a", rust.DummyClassifier())],
                                  **params)
    ref = ensemble.VotingClassifier([("z", DecisionTreeClassifier(max_depth=1, random_state=7)),
                                     ("off", "drop"), ("a", DummyClassifier())], **params)
    assert set(model.get_params(deep=False)) == set(ref.get_params(deep=False))
    assert clone(model).get_params()["z__max_depth"] == 1
    for est in (model, ref):
        est.set_params(z__max_depth=3)
        assert hasattr(est, "predict_proba") == (voting == "soft")
    assert_allclose(model.fit_transform(x, y), ref.fit_transform(x, y), atol=1e-14)
    check_is_fitted(model)
    assert not hasattr(tree, "classes_")
    assert model.named_estimators.z is tree
    assert model.named_estimators_.off == "drop"
    assert list(model.named_estimators_) == ["z", "off", "a"]
    assert model.named_estimators_["z"] is model.estimators_[0]
    assert model.n_features_in_ == ref.n_features_in_ == 1
    assert_array_equal(model.classes_, ref.classes_)
    assert_array_equal(model.le_.transform(y), ref.le_.transform(y))
    for fitted, expected in zip(model.estimators_, ref.estimators_, strict=True):
        assert_array_equal(fitted.classes_, expected.classes_)
        assert_array_equal(model.le_.inverse_transform(fitted.predict(q)),
                           ref.le_.inverse_transform(expected.predict(q)))
    assert_allclose(model.transform(q), ref.transform(q), atol=1e-14)
    assert_array_equal(model.predict(q), ref.predict(q))
    if voting == "soft":
        assert_allclose(model.predict_proba(q), ref.predict_proba(q), atol=1e-14)
        assert model.transform(q).shape == ((3, 6) if flatten else (2, 3, 3))
    if voting == "soft" and not flatten:
        with pytest.raises(ValueError, match="flatten_transform"):
            model.get_feature_names_out()
    else:
        assert_array_equal(model.get_feature_names_out(["height"]), ref.get_feature_names_out())
        with pytest.raises(ValueError):
            model.get_feature_names_out(["height", "length"])


@pytest.mark.parametrize("weights", [[-2, -1], [1, -1], [0, 0], [-1, 2]])
def test_hard_votes_only_count_bins_through_the_last_present_code(weights):
    x, y = np.arange(7.)[:, None], ["a", "a", "a", "a", "b", "c", "d"]
    q = [[0.2], [4.1], [5.1], [6.2]]
    members = [("prior", DummyClassifier()), ("tree", DecisionTreeClassifier(random_state=7))]
    ours = rust.VotingClassifier(members, weights=weights).fit(x, y)
    ref = ensemble.VotingClassifier(members, weights=weights).fit(x, y)
    assert_array_equal(ours.transform(q), [[0, 0], [0, 1], [0, 2], [0, 3]])
    assert_array_equal(ours.predict(q), ref.predict(q))
    if weights == [-2, -1]:
        assert_array_equal(ours.predict(q), ["a", "b", "b", "b"])


@pytest.mark.parametrize("classifier", [True, False])
def test_cancellation_allows_transform_but_not_normalization(classifier):
    x, y = [[0.], [1.], [2.]], [10, 10, 30]
    estimators = [("a", DummyClassifier()), ("b", DecisionTreeClassifier())] if classifier else [
        ("a", DummyRegressor()), ("b", DecisionTreeRegressor())]
    name = "VotingClassifier" if classifier else "VotingRegressor"
    opts = {"voting": "soft"} if classifier else {}
    for lib in (rust, ensemble):
        fitted = getattr(lib, name)(estimators, weights=[-1, 1], **opts).fit(x, y)
        assert fitted.transform(x).shape == (3, 4 if classifier else 2)
        with pytest.raises(ZeroDivisionError):
            fitted.predict(x)


def test_regression_transform_weighted_training_and_replacement():
    x = np.arange(20.)[:, None]
    y = np.square(x.ravel())
    sample_weight = np.arange(1., 21.)
    q = [[0.1], [8.1], [13.1]]
    members = [("tree", DecisionTreeRegressor(random_state=42)), ("prior", DummyRegressor()),
               ("old", DummyRegressor())]
    opts = dict(estimators=members, weights=[2, -1, 50])
    model, ref = rust.VotingRegressor(**opts, n_jobs=2), ensemble.VotingRegressor(**opts)
    for est in (model, ref):
        est.set_params(old="drop", tree__max_depth=2)
    assert_allclose(model.fit_transform(x, y, sample_weight=sample_weight),
                    ref.fit_transform(x, y, sample_weight=sample_weight))
    assert_allclose(model.transform(q), ref.transform(q))
    assert_allclose(model.predict(q), ref.predict(q))
    assert_array_equal(model.get_feature_names_out(), ref.get_feature_names_out())
    assert not hasattr(model, "staged_predict") and not hasattr(model, "predict_log_proba")
    assert model.named_estimators_.old == "drop"
    assert model.estimators_[0] is not members[0][1]
    # Fitted Rust members need not be pickleable. Cloning should use their configuration.
    fitted = rust.Ridge().fit(x, y)
    fresh = rust.VotingRegressor([("a", fitted)]).fit(x, -y)
    assert_allclose(fresh.transform(q)[:, 0], -fitted.predict(q))


def test_voting_uses_only_active_input_capabilities_and_preserves_csr():
    x = csr_array([[2., 0.], [2., 1.], [0., 3.], [0., 4.]])
    y = ["leaf", "leaf", "bud", "bud"]
    model = rust.VotingClassifier([("a", rust.MultinomialNB()), ("b", rust.BernoulliNB()),
                                   ("off", rust.DecisionTreeClassifier())], voting="soft")
    assert not get_tags(model).input_tags.sparse
    model.set_params(off="drop")
    ref = ensemble.VotingClassifier([("a", naive_bayes.MultinomialNB()),
                                     ("b", naive_bayes.BernoulliNB()), ("off", "drop")], voting="soft")
    assert get_tags(model).input_tags.sparse
    assert get_tags(model).transformer_tags == get_tags(ref).transformer_tags
    assert_allclose(model.fit_transform(x, y), ref.fit_transform(x, y), atol=1e-14)
    assert_array_equal(model.predict(x), ref.predict(x))
    trees = rust.VotingRegressor([("only", rust.RandomForestRegressor(n_estimators=2)), ("off", "drop")])
    assert get_tags(trees).input_tags.allow_nan
    assert trees.fit_transform([[1.], [2.], [np.nan]], [0., 1., 2.]).shape == (3, 1)


@pytest.mark.parametrize("labels", [np.array([True, False, True]),
                                    np.array([2**64 - 1, 1, 2**63], dtype=np.uint64)])
def test_voting_encoder_preserves_label_dtype_and_range(labels):
    x = [[0.], [1.], [2.]]
    model = rust.VotingClassifier([("tree", rust.DecisionTreeClassifier())]).fit(x, labels)
    assert_array_equal(model.predict(x), labels, strict=True)
    assert_array_equal(model.classes_, model.le_.classes_, strict=True)
    codes = model.transform(x)[:, 0]
    assert_array_equal(model.le_.inverse_transform(codes), labels, strict=True)
    assert_array_equal(model.le_.transform(labels), codes)


def test_nested_fitted_members_are_cloned_unless_explicitly_frozen():
    x = np.arange(12.).reshape(-1, 1)
    y = x[:, 0] ** 2
    pipe = rust.Pipeline([("scale", rust.StandardScaler()), ("reg", rust.Ridge())]).fit(x, y)
    old = pipe.predict(x)
    voters = [("adapt", pipe), ("locked", rust.FrozenEstimator(pipe))]
    model = rust.VotingRegressor(voters, n_jobs=2).fit(x, -y)
    assert_allclose(model.transform(x), np.column_stack([-old, old]))
    assert_allclose(pipe.predict(x), old)
    assert model.named_estimators_.locked.estimator is pipe


def test_weight_changes_leave_member_outputs_and_training_metadata_intact():
    x = [[0.], [1.], [2.], [3.]]
    members = [("first", DecisionTreeClassifier(max_depth=1, random_state=0)),
               ("second", DecisionTreeClassifier(random_state=0))]
    model = rust.VotingClassifier(members, voting="soft", n_jobs=2)
    ref = ensemble.VotingClassifier(members, voting="soft")
    for est in (model, ref):
        est.fit(x, ["green", "green", "red", "green"], sample_weight=[1., 3., 5., 4.])
    assert_array_equal(model.transform(x), ref.transform(x))
    before = model.transform(x)
    for est in (model, ref):
        est.set_params(weights=[2., -1.])
    assert_array_equal(model.transform(x), before)
    assert_array_equal(model.predict_proba(x), ref.predict_proba(x))
    assert_array_equal(model.predict(x), ref.predict(x))


@pytest.mark.parametrize("model", [
    rust.VotingRegressor([("a", rust.Ridge())]),
    rust.VotingClassifier([("a", rust.DummyClassifier())]),
    rust.VotingClassifier([("a", rust.DummyClassifier())], voting="soft"),
])
def test_voter_unfitted_access_and_transactional_refit(model):
    x = [[0.], [1.], [2.]]
    assert not hasattr(model, "n_features_in_")
    for method, args in [(model.predict, (x,)), (model.transform, (x,)), (model.get_feature_names_out, ())]:
        with pytest.raises(NotFittedError):
            method(*args)
    model.fit(x, [2, 2, 5])
    members, before = model.named_estimators_, model.predict(x)
    with pytest.raises(ValueError):
        model.fit(x, [12, 9])
    assert model.named_estimators_ is members
    assert_array_equal(model.predict(x), before)


@pytest.mark.parametrize("opts", [
    {"estimators": []}, {"estimators": [("a", "drop")]},
    {"estimators": [("a", rust.DummyClassifier()), ("a", "drop")]},
    {"estimators": [("a__b", rust.DummyClassifier())]},
    {"estimators": [("weights", rust.DummyClassifier())]},
    {"estimators": [("a", rust.Ridge())]},
    {"weights": [1, 1]}, {"voting": "mean"}, {"flatten_transform": 1}, {"n_jobs": 0},
])
def test_invalid_voter_configuration_does_not_publish_partial_fit(opts):
    model = rust.VotingClassifier([("a", rust.DummyClassifier())]).set_params(**opts)
    with pytest.raises(ValueError):
        model.fit([[0.], [1.]], [1, 2])
    assert not hasattr(model, "estimators_") and not hasattr(model, "classes_")
