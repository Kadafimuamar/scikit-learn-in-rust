"""Estimator protocol checks against scikit-learn."""
import inspect
import subprocess
import sys

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import sklearn_rust as rust

pytest.importorskip("sklearn")
from sklearn import linear_model, preprocessing
from sklearn.base import get_tags
from sklearn.model_selection import StratifiedKFold, cross_val_score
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
