"""'dense_lu' runtime: one direct solve per dense complex matrix of a boundary-element physics (SolverRole operator
'dense'): 'double' = a complex128 LU in place of the matrix; 'mixed' = a complex64 LU beside the kept complex128 matrix,
refined by GMRES on the complex128 residual (cudss_factor.gmres_refine). Backend 'gpu' (cupyx.scipy.linalg on cuSOLVER)
or 'cpu' (scipy.linalg, the same array code); numpy at module level, cupy / scipy inside functions."""
# Mixed route. GMRES preconditioned by the complex64 factor, not plain refinement: plain refinement contracts by
# ~ kappa n eps32 per sweep and diverges once that passes 1, which one nearly singular direction (a frequency next to a
# fictitious resonance of the plain boundary equation, or to a real one of the body) is enough for; to GMRES a few such
# directions cost about one iteration each. Stop: relative residual 1e-12 (MIXED_SOLVE_TOLERANCE) or normwise backward
# error ||b - A x|| / (||A|| ||x|| + ||b||) 1e-15 (MIXED_SOLVE_BACKWARD_ERROR, about that of a double LU), ||A|| =
# sqrt(||A||_1 ||A||_inf). Accepted: that relative residual, or a backward error below BACKWARD_ERROR_TOLERANCE (1e-12);
# anything else (MIXED_MAX_REFINEMENTS iterations used, a singular complex64 factor, NaN) is solved again by the double
# route with a RuntimeWarning (counter double_fallbacks). No stall test: an iteration costs ~24 n^2 bytes of reads, a
# needless double LU 8/3 n^3 float64 operations.
# Bytes: double 16 n^2 (the matrix, factored in place), mixed 24 n^2 (+ the complex64 factor) + 17 vectors. The mixed
# route runs only when SINGLE_ROOM_FACTOR x 8 n^2 bytes are free (_single_fits), else the double one (RuntimeWarning,
# counter no_room_double_solves).
# cupyx.scipy.linalg (13.3 - 13.6 source): lu_factor(matrix.T, overwrite_a=True) of a C-contiguous matrix factors its
# buffer in place (astype(order='F', copy=False) returns the view); an exactly zero pivot only warns, so solutions are
# checked for non-finite values here; the getrf workspace length is a C int (counted in values).
import math
import time
import warnings

import numpy as np

from .cudss_factor import BACKWARD_ERROR_TOLERANCE, MIXED_SOLVE_TOLERANCE, gmres_refine

PRECISIONS = ('double', 'mixed')
SINGLE_ROOM_FACTOR = 1.25          # x 8 n^2 bytes that must be free for the complex64 factor and the getrf workspace
_NORM_CHUNK_VALUES = 1 << 22       # matrix entries per chunk of _operator_norm
LU_FLOPS = 8.0 / 3.0               # x n^3: real operations of a complex LU
REFINEMENTS_GUESS = 3.0            # run-time estimate: GMRES iterations per mixed solve (uncalibrated)
# run-time item labels of time_estimate (the solve methods name them: solvers.solve_steps.dense_lu_solve_steps)
FACTORISATIONS_ITEM = 'dense LU factorisations'
SOLVES_ITEM = 'dense LU solves'


def _lapack(xp) -> tuple:
    """(lu_factor, lu_solve) of the array module."""
    if xp is np:
        from scipy.linalg import lu_factor, lu_solve
    else:
        from cupyx.scipy.linalg import lu_factor, lu_solve
    return lu_factor, lu_solve


def dense_factor(xp, matrix) -> tuple:
    """LU of a C-contiguous square matrix in its own buffer: the factor of matrix.T (a Fortran-ordered view, so LAPACK
    needs no copy), used by transposed_solve."""
    return _lapack(xp)[0](matrix.T, overwrite_a=True, check_finite=False)


def transposed_solve(xp, factor, rhs, overwrite_rhs=False):
    """Solution x of matrix x = rhs from dense_factor(matrix) (trans=1), in the factor's precision."""
    return _lapack(xp)[1](factor, rhs, trans=1, overwrite_b=overwrite_rhs, check_finite=False)


def _operator_norm(xp, matrix) -> float:
    """sqrt(||A||_1 ||A||_inf) >= ||A||_2 of a dense matrix, by row chunks (one host read)."""
    n = int(matrix.shape[0])
    columns = xp.zeros(n, dtype=xp.float64)
    row_sums = xp.empty(n, dtype=xp.float64)
    rows = max(1, _NORM_CHUNK_VALUES // n)
    for low in range(0, n, rows):
        magnitude = xp.abs(matrix[low:low + rows])
        columns += magnitude.sum(axis=0)
        row_sums[low:low + rows] = magnitude.sum(axis=1)
    return math.sqrt(float(columns.max() * row_sums.max()))


class DenseLUSolver:
    """'dense_lu' runtime (module header): solve(matrix, rhs) per matrix, no factor kept between calls."""

    def __init__(self, precision='double', backend='gpu', label=None):
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {', '.join(PRECISIONS)}, got {precision!r}")
        if backend not in ('gpu', 'cpu'):
            raise ValueError(f"backend must be 'gpu' or 'cpu', got {backend!r}")
        self.precision = precision
        self.backend = backend
        self.label = label if label is not None else (lambda: 'dense_lu')
        self.n_factorizations = 0            # LUs of either precision
        self.n_solves = 0                    # solve() calls
        self.n_refinements = 0               # GMRES iterations of the mixed solves
        self.n_double_fallbacks = 0          # mixed solves done again by the double route
        self.n_no_room = 0                   # mixed solves run in double: no room for the complex64 factor
        self.worst_backward_error = 0.0      # largest accepted backward error of the mixed solves
        self.worst_unrefined_residual = 0.0  # largest relative residual of the complex64 solution before refinement
        self.factor_seconds = 0.0
        self.solve_seconds = 0.0             # substitutions and refinement

    def solve(self, matrix, rhs):
        """x (n,) complex128 of matrix x = rhs, matrix (n, n) complex128 C-contiguous and rhs (n,) on the backend. The
        matrix is destroyed by the double route: its content is undefined after the call. RuntimeError when the double
        route gives non-finite values (a singular matrix)."""
        from ..core.backend import array_module
        xp = array_module(self.backend)
        n = int(matrix.shape[0])
        if (not isinstance(matrix, xp.ndarray) or matrix.shape != (n, n) or matrix.dtype != np.complex128
                or not matrix.flags.c_contiguous or not n):
            raise TypeError(f'{self.label()}: the dense matrix must be a C-contiguous square complex128 array of the '
                            f"'{self.backend}' backend, got {type(matrix).__module__} {matrix.dtype} {matrix.shape}")
        rhs = xp.asarray(rhs, dtype=xp.complex128)
        if rhs.shape != (n,):
            raise ValueError(f'{self.label()}: rhs shape {rhs.shape} does not fit the matrix {matrix.shape}')
        self.n_solves += 1
        if self.precision == 'mixed':
            solution = self._mixed(xp, matrix, rhs)
            if solution is not None:
                return solution
        return self._double(xp, matrix, rhs)

    def _double(self, xp, matrix, rhs):
        started = time.perf_counter()
        factor = dense_factor(xp, matrix)       # reads the info back: the LU is finished here
        self.n_factorizations += 1
        factored = time.perf_counter()
        self.factor_seconds += factored - started
        solution = transposed_solve(xp, factor, rhs)
        finite = bool(xp.isfinite(solution).all())
        self.solve_seconds += time.perf_counter() - factored
        if not finite:
            raise RuntimeError(f'{self.label()}: the dense solve of {matrix.shape[0]:,} unknowns gave non-finite '
                               'values (a singular matrix or non-finite input)')
        return solution

    def _single_fits(self, n) -> bool:
        """Whether the complex64 factor and its workspace fit beside the matrix (module header; unknown room: yes)."""
        if self.backend == 'cpu':
            from ..core.host_memory import available_bytes
            room = available_bytes()
        else:
            from ..core.gpu_memory import pool_room_bytes
            room = pool_room_bytes(release_cached=True)
        return room is None or room >= SINGLE_ROOM_FACTOR * 8.0 * n * n

    def _mixed(self, xp, matrix, rhs):
        """The refined solution, or None (after the RuntimeWarning) when the double route has to solve: the matrix is
        unchanged then."""
        n = int(matrix.shape[0])
        if not self._single_fits(n):
            self.n_no_room += 1
            warnings.warn(f'{self.label()}: no room for the complex64 factor of {n:,} unknowns '
                          f'({SINGLE_ROOM_FACTOR * 8e-9 * n * n:.2f} GB) beside the matrix: solved in double precision',
                          RuntimeWarning, stacklevel=3)
            return None
        rhs_norm = float(xp.linalg.norm(rhs))
        if rhs_norm == 0.0:
            return xp.zeros(n, dtype=xp.complex128)
        started = time.perf_counter()
        operator_norm = _operator_norm(xp, matrix)
        factor = dense_factor(xp, matrix.astype(xp.complex64))
        self.n_factorizations += 1
        factored = time.perf_counter()
        self.factor_seconds += factored - started

        def single_solve(vector):   # vectors of norm 1: no float32 overflow or underflow from the scale of the drive
            return transposed_solve(xp, factor, vector.astype(xp.complex64), overwrite_rhs=True)

        solution = rhs_norm * single_solve(rhs / rhs_norm).astype(xp.complex128)
        if bool(xp.isfinite(solution).all()):
            solution, used, (residual, backward_error, unrefined) = gmres_refine(
                xp, lambda vector: matrix @ vector, single_solve, rhs, solution, lambda: operator_norm)
            self.n_refinements += used
            accepted = residual <= MIXED_SOLVE_TOLERANCE or backward_error <= BACKWARD_ERROR_TOLERANCE
            reason = (f'relative residual {residual:.2e}, backward error {backward_error:.2e} after {used} GMRES '
                      'iterations')
        else:
            accepted, reason = False, 'the complex64 factor is singular'
        self.solve_seconds += time.perf_counter() - factored
        if accepted:
            self.worst_backward_error = max(self.worst_backward_error, backward_error)
            self.worst_unrefined_residual = max(self.worst_unrefined_residual, unrefined)
            return solution
        self.n_double_fallbacks += 1
        warnings.warn(f'{self.label()}: the mixed-precision solve of {n:,} unknowns did not converge ({reason}): '
                      'solved again in double precision', RuntimeWarning, stacklevel=3)
        return None

    def work_counters(self) -> dict:
        """Work so far (summary 'solvers' record of its (physics, role)); seconds: wall time, device work included."""
        counters = {'factorizations': self.n_factorizations, 'solves': self.n_solves,
                    'factor_seconds': self.factor_seconds, 'solve_seconds': self.solve_seconds}
        if self.precision == 'mixed':
            counters.update(refinement_iterations=self.n_refinements, double_fallbacks=self.n_double_fallbacks,
                            no_room_double_solves=self.n_no_room, worst_backward_error=self.worst_backward_error,
                            worst_unrefined_residual=self.worst_unrefined_residual)
        return counters


def time_estimate(values, work):
    """Run-time recipe of a dense_lu role (core.time_estimate.SolverWork, solves = matrices): an LU per matrix in the
    factor's precision (mixed: + the norm and the cast), then the substitutions (mixed: REFINEMENTS_GUESS iterations of
    one complex128 product and one complex64 substitution)."""
    from ..core import time_estimate as te
    n = float(work.unknowns)
    entries = n * n
    mixed = values.get('precision', 'double') == 'mixed'
    factor = (te.DenseFlops(LU_FLOPS * n ** 3, single=mixed),)
    if mixed:
        factor += (te.Elementwise(32.0 * entries, 8.0 * entries, launches=2),)
        iteration = (te.Elementwise(24.0 * entries, 0.0, launches=2, flops=8.0 * entries, flop_bytes=8),
                     te.Reduction(n, 16, read_back=True))
        solve = tuple((REFINEMENTS_GUESS, op) for op in iteration)
    else:
        solve = (te.Elementwise(16.0 * entries, 0.0, flops=8.0 * entries, flop_bytes=8),)
    return te.TimeEstimate((
        te.TimeItem(FACTORISATIONS_ITEM, 'factorisation', float(work.factorizations), work.factorizations_kind, factor,
                    per_step=work.factor_per_step, counter=work.counter('factorizations'),
                    seconds_counter=work.counter('factor_seconds')),
        te.TimeItem(SOLVES_ITEM, 'solve', float(work.solves), work.solves_kind, solve, per_step=work.per_step,
                    counter=work.counter('solves'), seconds_counter=work.counter('solve_seconds'))))
