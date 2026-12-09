"""Numerical checks for the Float64 conditional path solvers."""

import numpy as np
import pytest
from scipy.sparse import csc_matrix

from pydsge import path_solver


def test_band_solver_preserves_support_beyond_64_right_hand_sides():
    # Permute the equations so the matching is not the identity. Column 65
    # reaches unknown 68 via 69, even though its coefficient is extremely small.
    n = 70
    tiny = 2.**-80
    a = np.eye(n)
    a[69, 65], a[68, 69] = -tiny, -0.5
    rhs = np.column_stack((np.eye(n), np.eye(n), np.zeros(n)))
    expected = rhs.copy()
    expected[69] += tiny * expected[65]
    expected[68] += .5 * expected[69]
    order = np.roll(np.arange(n), 1)
    actual = path_solver.solve_path_system(csc_matrix(a[order]), rhs[order], n, "band")
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("method", path_solver.REGIME_PATH_SOLVERS)
def test_singular_path_is_never_certified(method):
    a = csc_matrix([[1., 1.], [1., 1.]])
    assert path_solver.solve_path_system(a, np.ones((2, 1)), 2, method) is None


def test_unknown_solver_order_is_rejected_before_solving():
    with pytest.raises(ValueError, match="regime_path_solver"):
        path_solver.solve_path_system(csc_matrix([[1.]]), np.ones((1, 1)), 1, "band-unknown")


@pytest.mark.parametrize(("method", "sparse_calls", "band_solves", "success"), [
    ("band", 0, 3, False), ("band-lu", 1, 3, True),
    ("lu-band", 1, 0, True), ("lu", 1, 0, True),
])
def test_bad_band_residual_tries_only_configured_methods(
    monkeypatch, method, sparse_calls, band_solves, success
):
    calls = []
    factor_band, factor_sparse = path_solver.dgbtrf, path_solver.splu

    def band(*args, **kwargs):
        calls.append("factor")
        return factor_band(*args, **kwargs)

    def bad_solve(factors, lower, upper, rhs, pivots):
        calls.append("solve")
        return np.zeros_like(rhs), 0

    def sparse(*args):
        calls.append("sparse")
        return factor_sparse(*args)

    monkeypatch.setattr(path_solver, "dgbtrf", band)
    monkeypatch.setattr(path_solver, "dgbtrs", bad_solve)
    monkeypatch.setattr(path_solver, "splu", sparse)
    rhs = np.eye(3)
    result = path_solver.solve_path_system(csc_matrix(rhs), rhs, 3, method)
    assert calls.count("factor") == int(band_solves > 0)
    assert calls.count("sparse") == sparse_calls
    assert calls.count("solve") == band_solves
    if success:
        np.testing.assert_array_equal(result, rhs)
    else:
        assert result is None


def test_combined_solvers_can_skip_an_oversized_band(monkeypatch):
    a = csc_matrix([[0., 2.], [3., 0.]])
    rhs = np.eye(2)
    monkeypatch.setattr(path_solver, "_OPTIONAL_BAND_BYTES", 1)
    expected = path_solver.solve_path_system(a, rhs, 2, "band")

    def unexpected_factor(*args, **kwargs):
        pytest.fail("Allocated an oversized optional band")

    monkeypatch.setattr(path_solver, "dgbtrf", unexpected_factor)
    actual = path_solver.solve_path_system(a, rhs, 2, "band-lu")
    np.testing.assert_array_equal(actual, expected)


def test_band_retries_a_failed_sparse_residual_and_refines_once(monkeypatch):
    a = csc_matrix([[0., 2.], [3., 1.]])
    rhs = np.array([[2.], [4.]])
    calls = []
    backsolve = path_solver.dgbtrs

    class BadSparseFactors:
        def solve(self, rhs):
            calls.append("sparse")
            return np.zeros_like(rhs)

    def inexact_first_solve(*args):
        result, info = backsolve(*args)
        calls.append("band")
        if calls.count("band") == 1:
            result[0, 0] += 0.125
        return result, info

    monkeypatch.setattr(path_solver, "splu", lambda matrix: BadSparseFactors())
    monkeypatch.setattr(path_solver, "dgbtrs", inexact_first_solve)
    np.testing.assert_array_equal(path_solver.solve_path_system(a, rhs, 2, "lu-band"), [[1.], [1.]])
    assert calls == ["sparse", "band", "band"]
