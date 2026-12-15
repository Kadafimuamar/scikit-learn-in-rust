"""Estimator protocol checks against scikit-learn."""
import inspect
import subprocess
import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import sklearn_rust as rust

pytest.importorskip("sklearn")
from sklearn import ensemble, linear_model, preprocessing
from sklearn.base import get_tags
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.utils import all_estimators

REFERENCE = dict(all_estimators())


def _build(cls, inner, scaler):
    args = {}
    for p in inspect.signature(cls).parameters.values():
        if p.name in ("estimator", "base_estimator"):
            args[p.name] = inner()
        elif p.default is not p.empty or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        elif p.name in ("estimators", "steps"):
            args[p.name] = [("inner", inner())]
        elif p.name == "transformer_list":
            args[p.name] = [("scale", scaler())]
        elif p.name == "transformers":
            args[p.name] = [("keep", "passthrough", [0])]
        elif p.name in ("param_grid", "param_distributions"):
            args[p.name] = {}
        else:
            args[p.name] = None
    return cls(**args)


def test_import_does_not_load_sklearn():
    code = "import sys, sklearn_rust; print('sklearn' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


@pytest.mark.parametrize("name", sorted(n for n in rust.__all__ if n in REFERENCE))
def test_estimator_type_matches_reference(name):
    # Two inner estimators so that meta-estimators must delegate, not hard-code, their type.
    for inner in ("LogisticRegression", "Ridge"):
        ours = _build(getattr(rust, name), getattr(rust, inner), rust.StandardScaler)
        ref = _build(REFERENCE[name], getattr(linear_model, inner), preprocessing.StandardScaler)
        assert get_tags(ours).estimator_type == get_tags(ref).estimator_type, inner


def test_cross_val_score_stratifies_classifiers():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 3))
    y = np.repeat([0, 1], 30)
    x[y == 1] += 1.5
    model = rust.LogisticRegression()
    assert_array_equal(cross_val_score(model, x, y, cv=3),
                       cross_val_score(model, x, y, cv=StratifiedKFold(3)))


def _stack_members():
    return [("small", rust.Ridge(alpha=0.1)), ("large", rust.Ridge(alpha=10.0))]


def test_stacking_params_match_reference():
    members, final = _stack_members(), rust.Ridge()
    ours = rust.StackingRegressor(members, final, cv=3)
    ref = ensemble.StackingRegressor(members, final, cv=3)
    for deep in (False, True):
        expected = ref.get_params(deep=deep)
        for key in ("n_jobs", "passthrough", "verbose"):
            del expected[key]
        assert ours.get_params(deep=deep) == expected


def test_stacking_grid_search_matches_reference():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(45, 4))
    y = x @ np.array([1.0, -2.0, 0.5, 0.0]) + rng.normal(scale=0.3, size=45)
    grid = {"final_estimator__alpha": [0.01, 1.0, 100.0], "small__alpha": [0.1, 5.0]}
    ref = GridSearchCV(ensemble.StackingRegressor(_stack_members(), rust.Ridge(), cv=3), grid, cv=3).fit(x, y)
    # Both searches clone the stack and set nested parameters on it.
    for search in (rust.GridSearchCV, GridSearchCV):
        ours = search(rust.StackingRegressor(_stack_members(), rust.Ridge(), cv=3), grid, cv=3).fit(x, y)
        assert list(ours.cv_results_["params"]) == list(ref.cv_results_["params"])
        assert_allclose(ours.cv_results_["mean_test_score"], ref.cv_results_["mean_test_score"], rtol=1e-10)
        assert ours.best_params_ == ref.best_params_
