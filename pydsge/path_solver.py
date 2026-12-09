"""Float64 solvers for the conditional regime path in original coordinates."""

import numpy as np
from numba import njit
from scipy.linalg.lapack import dgbtrf, dgbtrs
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow
from scipy.sparse.linalg import splu

DEFAULT_REGIME_PATH_SOLVER = "band-lu"
REGIME_PATH_SOLVERS = ("band-lu", "lu-band", "band", "lu")
# When sparse LU is an option, avoid a large dense band allocation per worker.
_OPTIONAL_BAND_BYTES = 256 * 1024**2


def resolve_regime_path_solver(value, metadata):
    if value is None:
        value = metadata.get("regime_path_solver", DEFAULT_REGIME_PATH_SOLVER)
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()  # Scalar loaded from .npz model metadata.
    if not isinstance(value, str) or value not in REGIME_PATH_SOLVERS:
        raise ValueError(f"regime_path_solver must be one of {', '.join(REGIME_PATH_SOLVERS)}.")
    return value


def _match_equations(coo):
    """Return one distinct nonzero column per row, or None if no full matching exists."""
    n = coo.shape[0]
    nodes = np.arange(n)
    source, sink = 2 * n, 2 * n + 1
    # Unit capacities on source -> equation -> unknown -> sink. Direct bipartite
    # matching in SciPy 1.18.1 revisits dead ends on long paths (scipy/scipy#26147).
    starts = np.concatenate((np.full(n, source), coo.row, n + nodes))
    ends = np.concatenate((nodes, n + coo.col, np.full(n, sink)))
    graph = csr_matrix((np.ones(starts.size, dtype=np.int32), (starts, ends)),
                       shape=(sink + 1, sink + 1))
    flow = maximum_flow(graph, source, sink)
    if flow.flow_value != n:
        return None
    pairs = flow.flow[:n, n:2 * n].tocsr()
    pairs.eliminate_zeros()  # Each row now contains exactly one unit of flow.
    return pairs.indices


@njit(cache=True, nogil=True)
def _structural_zeros(indptr, indices, matched, rhs):
    """Find unknowns unreachable from each RHS in the matched equation graph."""
    zeros = np.ones(rhs.shape, dtype=np.bool_)
    queue = np.empty(len(matched), dtype=np.intp)
    for j in range(rhs.shape[1]):
        head, end = 0, 0
        for row, variable in enumerate(matched):
            if rhs[row, j] != 0:
                zeros[variable, j] = False
                queue[end] = variable
                end += 1
        while head < end:
            variable = queue[head]
            head += 1
            for entry in range(indptr[variable], indptr[variable + 1]):
                target = matched[indices[entry]]
                if zeros[target, j]:
                    zeros[target, j] = False
                    queue[end] = target
                    end += 1
    return zeros


def _band_solution(system, rhs, tolerance, byte_limit):
    coo = system.tocoo(copy=False)
    if not coo.nnz:
        return None
    offset = coo.row - coo.col
    lower = max(0, int(offset.max()))
    upper = max(0, -int(offset.min()))
    # LAPACK needs lower extra rows to store fill from row pivoting.
    height = 2 * lower + upper + 1
    if byte_limit is not None and height * system.shape[0] * 8 > byte_limit:
        return None
    band = np.zeros((height, system.shape[0]), order="F")
    band[lower + upper + offset, coo.col] = coo.data
    factors, pivots, info = dgbtrf(band, lower, upper, overwrite_ab=True)
    if info > 0:  # Zero pivot.
        return None
    if info < 0:
        raise ValueError(f"Invalid argument {-info} to LAPACK dgbtrf.")

    def solve(b):
        x, info = dgbtrs(factors, lower, upper, b, pivots)
        if info:
            raise ValueError(f"LAPACK dgbtrs failed with info={info}.")
        return x

    # Match each equation to an unknown. A nonzero A[i,k] carries influence
    # from k to matched[i]. The unreachable block is homogeneous and, since
    # A is nonsingular, has only the zero solution.
    matched = _match_equations(coo)
    if matched is None:
        return None
    zeros = _structural_zeros(system.indptr, system.indices, matched, rhs)
    solution = solve(rhs)
    for attempt in range(3):
        if not np.isfinite(solution).all():
            return None
        solution[zeros] = 0.
        accurate, residual = _check_residual(system, rhs, solution, tolerance)
        if accurate:
            return solution
        if attempt < 2 and np.isfinite(residual).all():
            solution += solve(residual)
        else:
            break
    return None


def _sparse_solution(system, rhs, tolerance):
    try:
        solution = splu(system).solve(rhs)
    except RuntimeError as exc:
        if "singular" in str(exc).lower():
            return None
        raise
    accurate, _ = _check_residual(system, rhs, solution, tolerance)
    return solution if accurate else None


def _check_residual(system, rhs, solution, tolerance):
    residual = rhs - system @ solution
    scale = abs(system) @ abs(solution) + abs(rhs)
    accurate = (np.isfinite(scale).all() and np.isfinite(residual).all()
                and np.all(abs(residual) <= tolerance * scale))
    return accurate, residual


def solve_path_system(system, rhs, block_size, method):
    """Solve the assembled, zero-eliminated CSC system to componentwise tolerance."""
    method = resolve_regime_path_solver(method, {})
    tolerance = 32 * block_size * np.finfo(float).eps
    if not (np.isfinite(system.data).all() and np.isfinite(rhs).all()):
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        for solver in method.split("-"):
            if solver == "band":
                limit = None if method == "band" else _OPTIONAL_BAND_BYTES
                solution = _band_solution(system, rhs, tolerance, limit)
            else:
                solution = _sparse_solution(system, rhs, tolerance)
            if solution is not None:
                return solution
    return None
