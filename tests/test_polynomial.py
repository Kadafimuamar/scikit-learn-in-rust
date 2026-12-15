"""Polynomial expansion uses the storage of the rows being transformed."""
import subprocess
import sys

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from sklearn_rust import PolynomialFeatures


def test_dense_polynomials_with_only_numpy():
    # A fresh interpreter keeps imports by pytest or other tests out of the check.
    code = """
import sys
sys.modules["scipy"] = sys.modules["sklearn"] = None
import numpy as np
from sklearn_rust import PolynomialFeatures

poly = PolynomialFeatures()
np.testing.assert_array_equal(poly.fit_transform([[2., 3.]]), [[1., 2., 3., 4., 6., 9.]])
np.testing.assert_array_equal(poly.transform(np.array([[-3, 2]])), [[1., -3., 2., 9., -6., 4.]])
with np.testing.assert_raises(ValueError):
    poly.transform([[1.]])
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=30)


@pytest.mark.parametrize("storage", ["csr_matrix", "csc_matrix"])
def test_polynomial_output_follows_query_storage(storage):
    sparse = pytest.importorskip("scipy.sparse")
    matrix = getattr(sparse, storage)
    x = [[1., 0.], [0., 2.]]
    q = [[0., 0.], [2., -3.]]
    expected = [[1., 0., 0., 0., 0., 0.], [1., 2., -3., 4., -6., 9.]]
    poly = PolynomialFeatures().fit(x)
    z = poly.transform(matrix(q))
    assert sparse.isspmatrix_csr(z)
    assert_array_equal(z.toarray(), expected)
    assert_array_equal(poly.fit(matrix(x)).transform(q), expected)
    with pytest.raises(ValueError):
        poly.transform(matrix([[1.]]))
