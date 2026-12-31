"""'sparse_direct' solver type: sparse direct solves on the host (SuperLU 'scipy_splu', one factorisation reused for
every right-hand side) or the device (cuSOLVER QR 'cusolver_qr', one factorisation per solve; cuDSS 'cudss' /
'cudss_mixed', a kept device factor, solvers.cudss_factor) and the SparseDirectSolver runtime of the 'linear' and
'shifted' roles. numpy only at module level (cupy, scipy, nvmath inside)."""
# Only runtime code here: core.time_profile hashes this file and cudss_factor.py (its cuDSS curves run them), so the
# size, memory and run-time rules live in solvers.direct_estimates and DiffusionDirectSolver in solvers.diffusion_direct.
# Unpreconditioned Krylov (cupyx cg / gmres) is not offered: it stalls on the indefinite Helmholtz matrix. GMRES runs
# only preconditioned by an earlier SuperLU factor (Factorization.solve_preconditioned). Host users (cross-section
# modes, eigenfrequency, thermal noise, magnetic AC) factorise through factorize_host / solve_host: the SuperLU options
# and the host-byte count live here only (the size rule: direct_estimates.size_issue with unknowns_per_cell).
# cuDSS back ends: offered to a role only when its setting_choices['back_end'] lists them (the SolverType's
# opt_in_settings); 'auto' becomes one only through the role's auto_back_ends (schema.auto_back_end_values, gpu with
# nvmath; a refusal then switches the runtime to SuperLU for good: fall_back, B1b). factorize / factorize_host return
# a cudss_factor.CudssFactorization (solve / solve_host, transposed solves of symmetric factors only, not recyclable:
# re-solves after a value change refactorise with previous=, reusing the cuDSS plan of an unchanged pattern). The
# factor lives outside the cupy pool and is guarded by cuDSS's own estimate after planning.
# Host direct back ends (mumps / mumps_mixed / pardiso / pardiso_mixed, solvers.host_direct): opt-in like cuDSS, on
# both backends; factorize / factorize_host / DiffusionDirectSolver return a host_direct.HostDirectFactorization
# (transposed solves, recyclable, inertia; previous= refactorises on the kept analysis), guarded by the library's own
# memory estimate after the analysis; a refusal of a chosen one raises (no fallback).
# Size rules (direct_estimates) hold for SuperLU and cusolver_qr only, which start without an estimate; cuDSS, MUMPS and
# PARDISO have none (SELF_GUARDED_BACK_ENDS). An 'auto' is judged as the back end it takes at that size.
# 'auto' -> PARDISO, or MUMPS without pydiso (cpu backend, host_direct.automatic_library; 'the library' below): a
# SparseDirectSolver 'auto' runtime stays undecided (back_end answers 'scipy_splu' without keeping it) until an entry
# point that knows the operator size (check_size, factorize, factorize_host, pencil, factorize_values, hint_unknowns)
# decides once: the library from AUTO_HOST_MIN_UNKNOWNS (2D / 3D), else 'scipy_splu'; a HOST_DIRECT_REFUSALS refusal
# then switches it to SuperLU for good (fall_back, as B1b). A caller that branches on back_end before factorising hints
# first (host_fdfd, system_fem, DiffusionDirectSolver), else it picks the SuperLU branch and the factorisation then runs
# the decided back end with those options. Solve-time refusals of a deferred check (HostPencil refreshes) are not caught
# (fdfd fell_back_to_superlu: cuDSS only). Validation and the time recipe ask expected_back_end with the role's unknowns
# (priced on the profile's curves of that library). Eigen solvers decide their 'auto' by a rule of their own
# (arpack_shift_invert.AUTO_EIGEN_MIN_UNKNOWNS). No fallback to SuperLU (fall_back raises or re-raises) above
# SPLU_LIMIT_UNKNOWNS, nor where the fallback_refusal hook objects: in 3D models above SPLU_3D_LIMIT_UNKNOWNS
# (solvers.definition), em_fdfd_3d on tetrahedra by its own rule.
import importlib.util
import inspect
import math
import time

import numpy as np

from .cudss_factor import (ACCEPT_RESIDUAL, BACKWARD_ERROR_TOLERANCE, CUDSS_REFUSALS, SYMMETRY_TOLERANCE,
                           CudssFactorization, CudssSingularError, canonical_csr, csr_rows, cudss_available,
                           is_cudss_factor, relative_asymmetry, release_factor, reusable)
from .host_direct import (HOST_DIRECT_BACK_ENDS, HOST_DIRECT_MIXED_BACK_ENDS, HOST_DIRECT_REFUSALS,
                          NonFiniteOperatorError, automatic_library, automatic_takes_library, host_direct_available,
                          host_direct_factorization, host_direct_values_factorization, is_host_direct_factor,
                          limited_blas_threads, missing_text, non_finite_error, scaled_values)

CUDSS_BACK_ENDS = ('cudss', 'cudss_mixed')
BACK_ENDS = ('scipy_splu', 'cusolver_qr') + CUDSS_BACK_ENDS + HOST_DIRECT_BACK_ENDS
LINEAR_SOLVER_CHOICES = ('auto',) + BACK_ENDS
SYMMETRIC_OPTION_BACK_ENDS = CUDSS_BACK_ENDS + HOST_DIRECT_BACK_ENDS   # factorize honours symmetric / symmetrizer /
                                                                       # row_scale / previous
MIXED_BACK_ENDS = ('cudss_mixed',) + HOST_DIRECT_MIXED_BACK_ENDS       # a float32 / complex64 factor + refinement
HOST_FACTOR_BACK_ENDS = ('scipy_splu',) + HOST_DIRECT_BACK_ENDS        # factors in host memory
# Resolved-values key schema.auto_back_end_values sets when it replaced back_end 'auto' by a role's cuDSS back end: the
# runtime then falls back to host SuperLU when cuDSS refuses an operator (B1b; shown in summary 'settings')
AUTO_BACK_END_KEY = 'back_end_from_auto'
_SPLU_PIVOT_THRESHOLD = 0.01          # SuperLU takes the diagonal pivot while |a_jj| >= this * column max. Each row
                                      # swap breaks the elimination order: 856 of them in 1.2e5 mode unknowns doubled
                                      # the fill and took 6x the time at 0.1. CheckedSuperLU guards the accuracy
# Setting 'pivoting' of the solver types that can factorise by host SuperLU: its pivot threshold. auto: the default,
# whose results are watched for a high Q or a nearby resonance (solvers.rounding); fast: the same limit, by choice
PIVOTING = {'auto': _SPLU_PIVOT_THRESHOLD, 'fast': _SPLU_PIVOT_THRESHOLD, 'careful': 0.1, 'strict': 1.0}
_SPLU_STRICTER_THRESHOLDS = (0.1, 1.0)   # CheckedSuperLU repeats a factor that misses its check with these in turn
                                         # (1.0: partial pivoting in SuperLU's own column order, COLAMD)
_SPLU_REFINABLE_ERROR = 1e-6             # largest backward error it leaves to refinement (one step then gains 6 digits)
# BLAS threads of every host SuperLU factorisation (every loaded BLAS pool held there, threadpoolctl; 0 = the library
# default). SuperLU calls BLAS-2 (dgemv / dtrsv) per supernode: threaded MKL spun ~3 cores for nothing. Measured on an
# idle 24-thread Raptor Lake, MKL 2025.3 at 16 threads vs 1, Brillouin operators 1.3e5 - 4.1e5 unknowns: 1 thread
# 3.0 - 3.3x faster on every one (e.g. 4.1e5 mixed P2 solid 68.5 -> 20.7 s, BOR optics 35.2 -> 11.6 s), same factor
SUPERLU_BLAS_THREADS = 1
# Solves (superlu_solve) hold the same limit per call on factors of at least this many L + U entries (~5 us to enter).
# Measured 2026-12-01 (.temp_scratchpad superlu_solve_blas_timing, same machine; 28 operators, 277 - 4.1e5 unknowns):
# 1 thread 1.1 - 1.4x faster per column from ~1.7e6 entries, 8-column blocks 1.1 - 1.3x from ~5e5 (loaded machine up
# to 2x), transposed solves unchanged, solutions equal to 1e-13; smaller factors gain nothing and the per-call limit
# cost up to 17 % of their ~25 us solves
SUPERLU_SOLVE_BLAS_MIN_ENTRIES = 250_000
# 'auto' on the cpu backend takes PARDISO, or MUMPS without pydiso, for an operator of at least this many unknowns in 2D
# / 3D (auto_takes_library; 3D: element meshes and grids alike). Measured on one thread (x86-64 server, MKL 2026.2,
# MUMPS 5.8.2 + OpenBLAS) against SuperLU in the order it runs with, factor + one solve; SuperLU's time over the
# library's:
# - 3D (quadratic heat, solid and piezo tetrahedra, Nedelec light, 7-point and Yee grids): 0.6 - 1.6 at 1e3 - 4e3 rows
#   (a few ms), 0.9 - 2.9 at 4e3 - 6e3, 1.7 - 4.8 at 1.6e4 - 3e4, 2.1 - 7 above; a refactorisation 2 - 10
# - 2D (triangles, grids): MUMPS 0.5 - 0.7 for one unknown per node, 0.9 - 1.1 for two, PARDISO 0.6 - 1.3, both from 1e4
#   to 2.8e5 rows without a trend. A refactorisation gains 1.2 - 2.4, the factor takes half the memory at any size, and
#   on 8 threads PARDISO took 2 - 30 x less from 1.2e5: the limit stays where a model lasts seconds
AUTO_HOST_MIN_UNKNOWNS = {2: 100_000, 3: 5_000}
# Resolved-values key of an 'auto' on the cpu backend whose operator fills a volume: 3 (schema.auto_back_end_values;
# missing: 2)
AUTO_DIMENSIONS_KEY = 'auto_dimensions'
HUB_ROW = 20.0   # entries over the median row's from which an expected order (SuperLUOrdering) takes a row last
# A SuperLU factor of an earlier operator at the same omega (thermo-optic Picard step: A changes slightly) serves as
# GMRES preconditioner while GMRES reaches RECYCLE_RTOL (true residual ||b - A x|| / ||b||) within this many iterations;
# the caller refactorises otherwise. 25 back-substitutions cost far less than one O(N^1.5) factorisation.
RECYCLE_MAX_ITERATIONS = 25
RECYCLE_RTOL = 1e-10
_SCIPY_ALTERNATIVES = ("pip install scipy, or use a sparse_direct solver node with back_end 'cusolver_qr' (device QR, "
                       "up to ~1e5 unknowns)")


def cudss_precision(back_end) -> str:
    """CudssFactorization precision of a cuDSS back end: 'mixed' for cudss_mixed, else 'double'."""
    return 'mixed' if back_end == 'cudss_mixed' else 'double'


def require_backend_operator(label, backend, operator) -> None:
    """TypeError unless the CSR operator lives on `backend` ('cpu': scipy, 'gpu': cupyx)."""
    if isinstance(operator.data, np.ndarray) != (backend == 'cpu'):
        raise TypeError(f"{label}: the {backend} backend needs a {'scipy' if backend == 'cpu' else 'cupyx'} operator, "
                        f'got {type(operator).__module__}.{type(operator).__name__}')


def scipy_available() -> bool:
    """True when scipy is installed (find_spec only, nothing imported: safe on the GUI thread)."""
    return importlib.util.find_spec('scipy') is not None


def auto_takes_library(n_unknowns, dimensions=2) -> bool:
    """Whether a cpu 'auto' takes automatic_library() for n_unknowns rows in `dimensions` (AUTO_HOST_MIN_UNKNOWNS)."""
    return automatic_takes_library(n_unknowns, AUTO_HOST_MIN_UNKNOWNS[3 if dimensions == 3 else 2], dimensions)


def auto_limits_text() -> str:
    """AUTO_HOST_MIN_UNKNOWNS for a help text, after 'takes ... for solves'."""
    return f'from {AUTO_HOST_MIN_UNKNOWNS[3]:,} unknowns in 3D and {AUTO_HOST_MIN_UNKNOWNS[2]:,} in 2D'


def expected_back_end(choice, backend='gpu', n_unknowns=None, dimensions=None) -> str:
    """Back end a back_end choice resolves to on this machine, without raising (CPU, estimators / validation): 'auto' ->
    'scipy_splu' when scipy is installed or on the cpu backend, else 'cusolver_qr' (never a cuDSS back end); with
    n_unknowns, the cpu 'auto' -> PARDISO / MUMPS rule (module header): size rules and time estimates pass them.
    choice: the name, or the resolved values of a sparse_direct solver ({}: 'auto'), which also know the dimensions of
    its operator (AUTO_DIMENSIONS_KEY; a bare name: 2 unless given)."""
    if isinstance(choice, dict):
        dimensions = choice.get(AUTO_DIMENSIONS_KEY, 2) if dimensions is None else dimensions
        choice = choice.get('back_end', 'auto')
    if choice == 'auto':
        if backend == 'cpu' and n_unknowns is not None and auto_takes_library(n_unknowns, dimensions or 2):
            return automatic_library()
        return 'scipy_splu' if scipy_available() or backend == 'cpu' else 'cusolver_qr'
    return choice


def backend_misfit(values, backend) -> str:
    """SolverType.backend_misfit of sparse_direct: '' unless a GPU back end (cusolver_qr, cudss, cudss_mixed) is asked
    of the cpu backend (the host direct back ends run on both)."""
    back_end = values.get('back_end')
    if backend == 'cpu' and (back_end == 'cusolver_qr' or back_end in CUDSS_BACK_ENDS):
        return f"back_end '{back_end}' runs on the GPU only (use 'auto' or 'scipy_splu' on the CPU backend)"
    return ''


def qr_band_order(nx, ny, periodic_x, periodic_y):
    """(bandwidth, column_major) of the cusolver_qr unknown order: the narrower of i*ny + j (band ny, doubled by a
    periodic x wrap) and column-major j*nx + i (band nx, doubled by a periodic y wrap)."""
    band_row_major = int(ny) * (2 if periodic_x else 1)
    band_column_major = int(nx) * (2 if periodic_y else 1)
    if band_column_major < band_row_major:
        return band_column_major, True
    return band_row_major, False


def resolve_back_end(choice, backend='gpu') -> str:
    """Back end of a back_end choice: 'auto' -> 'scipy_splu' when scipy is installed (always on the cpu backend), else
    'cusolver_qr'; ValueError for an unknown choice, 'scipy_splu' without scipy, a GPU back end on the cpu, a cuDSS
    one without nvmath-python or a host direct one without its wrapper (host_direct.missing_text)."""
    if choice not in LINEAR_SOLVER_CHOICES:
        raise ValueError(f"back_end must be one of {', '.join(LINEAR_SOLVER_CHOICES)}, got {choice!r}")
    misfit = backend_misfit({'back_end': choice}, backend)
    if misfit:
        raise ValueError(misfit)
    resolved = expected_back_end(choice, backend)
    if resolved == 'scipy_splu' and not scipy_available():
        alternatives = 'pip install scipy (the CPU backend needs it)' if backend == 'cpu' else _SCIPY_ALTERNATIVES
        raise ValueError(f"back_end 'scipy_splu' needs scipy, which is not installed: {alternatives}")
    if resolved in CUDSS_BACK_ENDS:
        if not cudss_available():
            raise ValueError(f"back_end '{resolved}' needs nvmath-python with cuDSS, which is not installed: pip install "
                             "nvmath-python[cu12] (or [cu13]), or use 'auto' / 'scipy_splu'")
    if resolved in HOST_DIRECT_BACK_ENDS and not host_direct_available(resolved):
        raise ValueError(missing_text(resolved))
    return resolved


class Factorization:
    """Factorised square operator of one back end; solve(rhs) maps a cupy complex128 (n,) right-hand side to the cupy
    complex128 (n,) solution, numpy to numpy when host_arrays (a host operator: the cpu backend); scipy_splu also
    solve_host (numpy in, numpy out; float64 for a real factorize_host). host_bytes = SuperLU L + U size. A SuperLU
    factor of factorize_host(row_scale=) factors E = R A R and solves A (row_scale R, cudss_factor's convention; its
    inertia is A's: a congruence by a positive diagonal)."""

    def __init__(self, back_end, n_unknowns, host_bytes, host_lu=None, device_operator=None,
                 column_major_shape=None, host_arrays=False, value_dtype=np.complex128, ordering=None,
                 row_scale=None):
        self.back_end = back_end
        self.n_unknowns = n_unknowns
        self.host_bytes = host_bytes
        self.value_dtype = value_dtype   # solve_host dtype: complex128, float64 for a real host factor
        self.host_arrays = bool(host_arrays)   # solve / solve_preconditioned take and return numpy (cpu backend)
        self._host_lu = host_lu
        self._ordering = ordering        # host_lu factors A[ordering][:, ordering] (factorize_host ordering), or None
        self._row_scale = row_scale      # host_lu factors E = R A R (factorize_host row_scale, float64 (n,)), or None
        self._device_operator = device_operator
        self._column_major_shape = column_major_shape   # (nx, ny) when device_operator is on the j*nx + i index

    def _lu_solve(self, rhs, trans='N'):
        """numpy x of A x = rhs (trans 'T': A^T; rhs (n,) or (n, k)) by the host SuperLU factor, through its symmetric
        pre-ordering and its equilibration (a factor of E = R A R: x = R E^-1 R rhs; A^T = R^-1 E^T R^-1 alike)."""
        scale = self._row_scale
        if scale is not None:
            scale = scale if rhs.ndim == 1 else scale[:, None]
            rhs = rhs * scale
        if self._ordering is None:
            solution = superlu_solve(self._host_lu, rhs, trans)
        else:
            solution = np.empty_like(rhs)
            solution[self._ordering] = superlu_solve(self._host_lu, rhs[self._ordering], trans)
        return solution if scale is None else solution * scale

    def solve(self, rhs, transpose=False):
        """Solution x of A x = rhs (transpose: A^T x = rhs, unconjugated, the adjoint solve); scipy_splu moves rhs to
        the host and x back (one transfer each; none with host_arrays)."""
        if self.host_arrays:   # solve_host: a real factor (factorize_host real=True) splits a complex rhs
            return self.solve_host(np.asarray(rhs, dtype=np.complex128), transpose=transpose)
        import cupy as cp
        rhs = cp.asarray(rhs, dtype=cp.complex128)
        if rhs.shape != (self.n_unknowns,):
            raise ValueError(f"rhs must be a flat ({self.n_unknowns},) array on the i*ny + j index, got shape "
                             f"{rhs.shape}")
        if self._host_lu is not None:
            return cp.asarray(self.solve_host(cp.asnumpy(rhs), transpose=transpose))
        import cupyx.scipy.sparse.linalg
        # Assumption (cupy 13.3): spsolve = cuSOLVER csrlsvqr whose Z variant takes complex128 CSR; the device variant
        # is believed not to reorder (fill follows the index order, hence qr_band_order); its workspace lives outside
        # the cupy pool. QR keeps no factor, so the transposed solve factorises A^T (same band: P A^T P^T).
        operator = self._device_operator.T.tocsr() if transpose else self._device_operator
        if self._column_major_shape is None:
            return cupyx.scipy.sparse.linalg.spsolve(operator, rhs)
        nx, ny = self._column_major_shape
        solution = cupyx.scipy.sparse.linalg.spsolve(operator, rhs.reshape(nx, ny).T.ravel())
        return solution.reshape(ny, nx).T.ravel()

    def solve_host(self, rhs, transpose=False):
        """numpy solution x (value_dtype) of A x = rhs (transpose: A^T, unconjugated) for a numpy (n,) rhs, all on the
        host (scipy_splu only); a real factor solves a complex rhs as one solve of its (n, 2) real / imaginary columns
        (H1: L and U read once; complex128 solution)."""
        if self._host_lu is None:
            raise ValueError("solve_host needs a 'scipy_splu' factorisation (cusolver_qr keeps no host factor)")
        rhs = np.asarray(rhs)
        if rhs.shape != (self.n_unknowns,):
            raise ValueError(f"rhs must be a flat ({self.n_unknowns},) array, got shape {rhs.shape}")
        trans = 'T' if transpose else 'N'
        if rhs.dtype.kind == 'c' and np.dtype(self.value_dtype).kind != 'c':   # a cast would drop the imaginary part
            columns = np.empty((self.n_unknowns, 2), dtype=self.value_dtype, order='F')   # SuperLU's column layout
            columns[:, 0], columns[:, 1] = rhs.real, rhs.imag
            solution = self._lu_solve(columns, trans)
            return solution[:, 0] + 1j * solution[:, 1]
        return self._lu_solve(rhs.astype(self.value_dtype, copy=False), trans)

    def solve_host_block(self, rhs, transpose=False):
        """numpy (n, k) solutions of A X = B (transpose: A^T) for a numpy (n, k) block B by one SuperLU solve of all k
        columns (L and U read once; scipy_splu only); a real factor solves a complex block as its 2k real / imaginary
        columns (complex128 solutions)."""
        if self._host_lu is None:
            raise ValueError("solve_host_block needs a 'scipy_splu' factorisation (cusolver_qr keeps no host factor)")
        rhs = np.asarray(rhs)
        if rhs.ndim != 2 or rhs.shape[0] != self.n_unknowns:
            raise ValueError(f'rhs block must be ({self.n_unknowns}, k), got shape {rhs.shape}')
        trans = 'T' if transpose else 'N'
        count = rhs.shape[1]
        if rhs.dtype.kind == 'c' and np.dtype(self.value_dtype).kind != 'c':
            columns = np.empty((self.n_unknowns, 2 * count), dtype=self.value_dtype, order='F')
            columns[:, :count], columns[:, count:] = rhs.real, rhs.imag
            solution = self._lu_solve(columns, trans)
            return solution[:, :count] + 1j * solution[:, count:]
        return self._lu_solve(np.asfortranarray(rhs, dtype=self.value_dtype), trans)

    def inertia(self):
        """(n_positive, n_negative) of a symmetric / Hermitian A from its SuperLU factor (superlu_inertia); None
        without a host factor or after an off-diagonal pivot."""
        return None if self._host_lu is None else superlu_inertia(self._host_lu)

    @property
    def recyclable(self) -> bool:
        """True when solve_preconditioned can reuse this factorisation for a changed operator (scipy_splu only)."""
        return self._host_lu is not None

    def solve_preconditioned(self, operator, rhs, initial_guess=None, transpose=False):
        """(x, iterations) of operator x = rhs (transpose: operator^T x = rhs; cupyx CSR, cupy rhs) by host GMRES
        preconditioned with this factorisation of an earlier, nearby operator; x None above RECYCLE_RTOL."""
        if self._host_lu is None:
            raise ValueError("solve_preconditioned needs a 'scipy_splu' factorisation (cusolver_qr keeps no factor)")
        if self.host_arrays:   # scipy operator, numpy rhs / guess / solution
            return self.solve_preconditioned_host(operator, rhs, initial_guess, transpose=transpose)
        import cupy as cp
        host_rhs = cp.asnumpy(cp.asarray(rhs, dtype=cp.complex128))
        if host_rhs.shape != (self.n_unknowns,):
            raise ValueError(f"rhs must be a flat ({self.n_unknowns},) array on the i*ny + j index, got shape "
                             f"{host_rhs.shape}")
        host_operator = operator.get().tocsr().astype(np.complex128)
        if transpose:
            host_operator = host_operator.T.tocsr()
        initial = None if initial_guess is None else cp.asnumpy(cp.asarray(initial_guess, dtype=cp.complex128)).ravel()
        solution, iterations = self._recycled_gmres(host_operator, host_rhs, initial, 'T' if transpose else 'N')
        return (None if solution is None else cp.asarray(solution)), iterations

    def solve_preconditioned_host(self, matrix, rhs, initial_guess=None, transpose=False):
        """(x, iterations) of matrix x = rhs (transpose: matrix^T x = rhs), all host numpy / scipy, by GMRES
        preconditioned with this factorisation of an earlier, nearby matrix; x None above RECYCLE_RTOL (scipy_splu)."""
        if self._host_lu is None:
            raise ValueError("solve_preconditioned_host needs a 'scipy_splu' factorisation")
        rhs = np.asarray(rhs, dtype=np.complex128)
        if rhs.shape != (self.n_unknowns,):
            raise ValueError(f"rhs must be a flat ({self.n_unknowns},) array, got shape {rhs.shape}")
        initial = None if initial_guess is None else np.asarray(initial_guess, dtype=np.complex128).ravel()
        if transpose:
            matrix = matrix.T
        return self._recycled_gmres(matrix.tocsr().astype(np.complex128), rhs, initial, 'T' if transpose else 'N')

    def _recycled_gmres(self, host_operator, host_rhs, initial, trans):
        """recycled_gmres preconditioned by this SuperLU factor (_lu_solve)."""
        return recycled_gmres(self._lu_solve, self.n_unknowns, host_operator, host_rhs, initial, trans)


def recycled_gmres(lu_solve, n_unknowns, host_operator, host_rhs, initial, trans):
    """(host x or None, iterations) of host GMRES on host_operator (one restart cycle of RECYCLE_MAX_ITERATIONS)
    preconditioned by lu_solve(vector, trans=trans) of a factor of an earlier operator (SuperLU Factorization,
    host_direct.HostDirectFactorization); None when the true residual misses RECYCLE_RTOL."""
    import scipy.sparse.linalg
    rhs_norm = float(np.linalg.norm(host_rhs))
    if rhs_norm == 0.0:
        return np.zeros(n_unknowns, dtype=np.complex128), 0
    preconditioner = scipy.sparse.linalg.LinearOperator(
        host_operator.shape, matvec=lambda vector: lu_solve(vector, trans=trans), dtype=np.complex128)
    iteration_count = [0]

    def count_iteration(_residual_norm):
        iteration_count[0] += 1

    # scipy >= 1.12 names the relative tolerance rtol (tol removed in 1.14); asked 10x tighter because scipy may
    # test a preconditioned residual: the true residual below decides.
    tolerance_name = 'rtol' if 'rtol' in inspect.signature(scipy.sparse.linalg.gmres).parameters else 'tol'
    solution, _info = scipy.sparse.linalg.gmres(
        host_operator, host_rhs, x0=initial, restart=RECYCLE_MAX_ITERATIONS, maxiter=1, M=preconditioner,
        callback=count_iteration, callback_type='pr_norm', atol=0.0, **{tolerance_name: 0.1 * RECYCLE_RTOL})
    residual_norm = float(np.linalg.norm(host_rhs - host_operator @ solution))
    if not residual_norm <= RECYCLE_RTOL * rhs_norm:   # also NaN
        return None, iteration_count[0]
    return solution, iteration_count[0]


def factorize(operator, back_end, nx, ny, periodic_x, periodic_y, previous=None, symmetric=False,
              symmetrizer=None, orderings=None, defer_check=False, pivot_threshold=_SPLU_PIVOT_THRESHOLD):
    """Factorization of a square cupyx CSR operator of an nx * ny grid (cast to complex128): scipy_splu factorises on
    the host now and keeps no device copy (orderings: a SuperLUOrdering reused / kept; pivot_threshold: _host_superlu),
    cusolver_qr keeps the operator (in qr_band_order) and factorises per solve, cudss / cudss_mixed give a
    CudssFactorization (previous / symmetric / symmetrizer: cudss_factorization; defer_check: a refresh of `previous`
    is checked by its first solve, K1; ignored by the others), the host direct back ends a
    host_direct.HostDirectFactorization of a host copy (same options, host_arrays for a scipy operator). A scipy
    operator (cpu backend: scipy_splu or a host direct back end) gives numpy solves (host_arrays)."""
    if back_end not in BACK_ENDS:
        raise ValueError(f"back_end must be one of {', '.join(BACK_ENDS)} (resolve_back_end maps 'auto'), got "
                         f"{back_end!r}")
    n_rows, n_columns = operator.shape
    if n_rows != n_columns:
        raise ValueError(f"factorize needs a square operator, got shape {operator.shape}")
    if n_rows != int(nx) * int(ny):
        raise ValueError(f"factorize: operator of {n_rows} unknowns does not match the {nx} x {ny} grid")
    if back_end in CUDSS_BACK_ENDS:
        if not isinstance(operator.data, np.ndarray):
            reuse = reusable(previous, CudssFactorization, n_rows, False, cudss_precision(back_end),
                             symmetric=symmetric, symmetrizer=symmetrizer)
            if reuse is not None:   # refactorised from the device values (Sp3: no host copy)
                _refresh_on_device(reuse, operator, symmetrizer, defer_check)
                return reuse
            previous = None   # released by reusable
        # a first factor: cuDSS equilibrates and checks symmetry on a host copy
        host_operator = operator if isinstance(operator.data, np.ndarray) else operator.get()
        return cudss_factorization(host_operator, back_end, previous=previous, symmetric=symmetric,
                                   symmetrizer=symmetrizer, defer_check=defer_check)
    if back_end in HOST_DIRECT_BACK_ENDS:   # one device-to-host transfer of a cupyx operator, complex128 factor
        on_host = isinstance(operator.data, np.ndarray)
        factor = host_direct_factorization(operator if on_host else operator.get(), back_end, previous=previous,
                                           symmetric=symmetric, symmetrizer=symmetrizer)
        factor.host_arrays = on_host
        return factor
    if isinstance(operator.data, np.ndarray):   # host scipy operator
        if back_end != 'scipy_splu':
            raise ValueError(f"factorize: a host (scipy) operator needs back_end 'scipy_splu' or a host direct one "
                             f"({', '.join(HOST_DIRECT_BACK_ENDS)}), got {back_end!r}")
        factor = _ordered_superlu(operator, np.complex128, orderings, pivot_threshold)
        factor.host_arrays = True
        return factor
    import cupy as cp
    if operator.dtype != cp.complex128:
        operator = operator.astype(cp.complex128)
    if back_end == 'cusolver_qr':
        _band, column_major = qr_band_order(nx, ny, periodic_x, periodic_y)
        if not column_major:
            return Factorization(back_end, int(n_rows), None, device_operator=operator.tocsr())
        return Factorization(back_end, int(n_rows), None, device_operator=_column_major_operator(operator, nx, ny),
                             column_major_shape=(int(nx), int(ny)))
    # one device-to-host transfer, no device copy kept
    return _ordered_superlu(operator.get(), np.complex128, orderings, pivot_threshold)


def _refresh_on_device(factor, operator, symmetrizer, defer_check=False) -> None:
    """Refactorise a reusable cuDSS factor from the device values of the cupyx `operator` (Sp3: rows x symmetrizer,
    equilibration, asymmetry check and lower take on the device; no host copy, scipy transpose or lower-triangle take:
    ~250 of ~370 ms per FDFD frequency on the host route); defer_check: the refreshed factor's probe is its first solve
    (K1: a CudssAccuracyError then comes from solve)."""
    operator = canonical_csr(operator)
    factor.refactorize_device_values(operator.data, *factor.host_pattern_of(operator), check_symmetry=True,
                                     symmetrizer=symmetrizer, defer_check=defer_check)


def factorize_host(host_operator, real=False, ordering=None, orderings=None, row_scale=None,
                   pivot_threshold=_SPLU_PIVOT_THRESHOLD) -> Factorization:
    """'scipy_splu' Factorization of a square scipy sparse operator already on the host (cast to complex128 CSC, float64
    with real: a real operator, e.g. a symmetric stiffness pencil), with the FDFD SuperLU options and host-byte count;
    solve it with solve_host. ordering: (n,) elimination order of the unknowns (grid_nested_dissection), None = MMD
    (orderings: a SuperLUOrdering whose kept order of the same pattern replaces the MMD pass, kept otherwise).
    row_scale: (n,) R > 0: SuperLU factors E = R A R entry by entry (the pattern of A, so a kept ordering still
    matches) and every solve returns A's solution x = R E^-1 R b (cuDSS / host_direct's convention); None = A itself.
    pivot_threshold: _host_superlu (1: no ordering is used or kept, COLAMD orders the columns)."""
    n_rows, n_columns = host_operator.shape
    if n_rows != n_columns:
        raise ValueError(f"factorize_host needs a square operator, got shape {host_operator.shape}")
    if real and np.iscomplexobj(host_operator.data):
        raise ValueError('factorize_host(real=True) needs a real operator')
    value_dtype = np.float64 if real else np.complex128
    if row_scale is not None:
        host_operator, row_scale = _equilibrated_host(host_operator, row_scale, value_dtype)
    if ordering is None:
        factor = _ordered_superlu(host_operator, value_dtype, orderings, pivot_threshold)
    else:
        ordering = _permutation(ordering, n_rows)
        if pivot_threshold >= 1.0:
            factor = _ordered_superlu(host_operator, value_dtype, None, pivot_threshold)
        else:
            factor = _superlu_factorization(
                symmetric_permutation(host_operator, ordering).astype(value_dtype, copy=False),
                value_dtype=value_dtype, ordering=ordering, pivot_threshold=pivot_threshold)
    factor._row_scale = row_scale
    return factor


def _permutation(ordering, n_rows):
    """The int64 elimination order, ValueError unless it is a permutation of the n_rows unknowns."""
    ordering = np.asarray(ordering, dtype=np.int64)
    if ordering.shape != (n_rows,) or not np.array_equal(np.bincount(ordering, minlength=n_rows), np.ones(n_rows)):
        raise ValueError(f'SuperLU: ordering must be a permutation of the {n_rows} unknowns')
    return ordering


def _equilibrated_host(host_operator, row_scale, value_dtype):
    """(CSR of E = R A R on the operator's own CSR index arrays (pattern unchanged, explicit zeros kept), R as float64
    (n,)) of a host scipy operator; ValueError unless R is (n,), finite and > 0."""
    import scipy.sparse
    host_csr = host_operator.tocsr()
    n_rows = int(host_csr.shape[0])
    row_scale = np.asarray(row_scale, dtype=np.float64).reshape(-1)
    if row_scale.shape != (n_rows,) or not (np.isfinite(row_scale).all() and (row_scale > 0.0).all()):
        raise ValueError(f'factorize_host row_scale must be ({n_rows},), finite and > 0')
    # one value copy (value_dtype) beside A's: booked by the callers' estimators (mechanics definition_viscoelastic)
    values = scaled_values(host_csr.data, host_csr.indptr, host_csr.indices, row_scale, None, value_dtype)
    return scipy.sparse.csr_matrix((values, host_csr.indices, host_csr.indptr), shape=host_csr.shape,
                                   copy=False), row_scale


class SuperLUOrdering:
    """Elimination order of the last host SuperLU of one sparsity pattern, reused by later factorisations of that
    pattern (permc_spec NATURAL on the pre-permuted operator: no minimum-degree pass); any order is exact, only the fill
    depends on it."""

    def __init__(self):
        self._pattern = None    # (indptr, indices) copies of the CSR the order belongs to
        self.ordering = None    # (n,) int64 elimination order (factorize_host ordering)
        self._permuted = None   # H2: (CSC indices, CSC indptr, gather) of the permuted pattern; None with duplicates
        self.n_reused = 0
        self._expected = {}     # rows -> callable of the order of such an operator (expect)

    def expect(self, n_rows, make_order) -> None:
        """make_order() -> (n_rows,) elimination order (None: minimum degree) of the operators of n_rows rows to come:
        a mesh's counted dissection (fem.dissection.expect_order) in place of the minimum degree pass."""
        self._expected.pop(n_rows, None)   # the latest last
        self._expected[n_rows] = make_order
        while len(self._expected) > 8:     # they hold their mesh
            del self._expected[next(iter(self._expected))]

    def lookup(self, host_csr):
        """The order kept for host_csr's pattern, else the expected one of its size (kept now), else None."""
        if self.ordering is not None and self.ordering.size == host_csr.shape[0]:
            indptr, indices = self._pattern
            if np.array_equal(indptr, host_csr.indptr) and np.array_equal(indices, host_csr.indices):
                self.n_reused += 1
                return self.ordering
        make_order = self._expected.get(int(host_csr.shape[0]))
        ordering = None if make_order is None else make_order()
        if ordering is None:
            return None
        # a row coupled to very many others (an electrode, a multiplier, a port) would join them early: last
        degrees = np.diff(host_csr.indptr)
        hubs = (degrees > HUB_ROW * max(float(np.median(degrees)), 1.0))[ordering]
        self.remember(host_csr, _permutation(np.concatenate([ordering[~hubs], ordering[hubs]]), host_csr.shape[0]))
        return self.ordering

    def remember(self, host_csr, ordering) -> None:
        """Keep `ordering` for host_csr's pattern (copied: callers may sort or reuse their index arrays) and the
        permuted CSC pattern with the slot of every entry (H2: built once here instead of a COO -> CSC sort per
        factor)."""
        self._pattern = (host_csr.indptr.copy(), host_csr.indices.copy())
        self.ordering = np.asarray(ordering, dtype=np.int64)
        self._permuted = _permuted_pattern(host_csr.indptr, host_csr.indices, self.ordering)

    def permuted(self, host_csr, value_dtype):
        """Canonical CSC of A[ordering][:, ordering] of a host_csr that lookup matched, by one gather of its values
        (H2; the same matrix symmetric_permutation builds); None when the pattern has duplicate entries."""
        if self._permuted is None:
            return None
        import scipy.sparse
        indices, indptr, gather = self._permuted
        values = np.asarray(host_csr.data)[gather].astype(value_dtype, copy=False)
        matrix = scipy.sparse.csc_matrix((values, indices, indptr), shape=host_csr.shape, copy=False)
        matrix.has_canonical_format = True   # sorted, no duplicates: splu skips its sum_duplicates pass
        return matrix


def _permuted_pattern(indptr, indices, ordering):
    """(CSC indices, CSC indptr, gather) of the symmetric permutation P A P^T of a CSR pattern (gather: the CSR entry
    of every CSC slot, rows sorted within each column); None when the pattern holds a duplicate entry."""
    n_rows = int(np.asarray(indptr).size) - 1
    position = np.empty(n_rows, dtype=np.int64)
    position[ordering] = np.arange(n_rows, dtype=np.int64)
    new_rows = position[csr_rows(indptr)]
    new_columns = position[np.asarray(indices)]
    keys = new_columns * n_rows + new_rows   # column-major: the CSC order
    gather = np.argsort(keys, kind='stable')
    sorted_keys = keys[gather]
    if sorted_keys.size > 1 and bool(np.any(sorted_keys[1:] == sorted_keys[:-1])):
        return None
    index_dtype = np.int32 if sorted_keys.size < 2 ** 31 else np.int64
    csc_indptr = np.concatenate([[0], np.cumsum(np.bincount(new_columns, minlength=n_rows))]).astype(index_dtype)
    return new_rows[gather].astype(index_dtype), csc_indptr, gather


def superlu_elimination_order(host_lu):
    """(n,) int64 elimination order of a SuperLU factor (pre-permutation reproducing its column order): perm_c maps an
    unknown to its position, so the order is its inverse."""
    return np.argsort(host_lu.perm_c).astype(np.int64)


def symmetric_permutation(host_operator, ordering):
    """CSC of A[ordering][:, ordering] of a host scipy operator (entries relabelled, duplicates summed)."""
    import scipy.sparse
    position = np.empty(ordering.size, dtype=np.int64)
    position[ordering] = np.arange(ordering.size, dtype=np.int64)
    entries = host_operator.tocoo()
    return scipy.sparse.csc_matrix((entries.data, (position[entries.row], position[entries.col])),
                                   shape=host_operator.shape)


def _ordered_superlu(host_operator, value_dtype, orderings=None,
                     pivot_threshold=_SPLU_PIVOT_THRESHOLD) -> Factorization:
    """scipy_splu Factorization of a host operator in the order kept by `orderings` (SuperLUOrdering) for its pattern,
    else by MMD (the order then kept); orderings None: MMD, nothing kept."""
    if orderings is None or pivot_threshold >= 1.0:
        return _superlu_factorization(host_operator.tocsc().astype(value_dtype, copy=False), value_dtype=value_dtype,
                                      pivot_threshold=pivot_threshold)
    host_csr = host_operator.tocsr()
    ordering = orderings.lookup(host_csr)
    if ordering is not None:   # the kept permuted pattern (H2), else the COO relabelling
        permuted = orderings.permuted(host_csr, value_dtype)
        if permuted is None:
            permuted = symmetric_permutation(host_csr, ordering).astype(value_dtype, copy=False)
        return _superlu_factorization(permuted, value_dtype=value_dtype, ordering=ordering,
                                      pivot_threshold=pivot_threshold)
    factor = _superlu_factorization(host_csr.tocsc().astype(value_dtype, copy=False), value_dtype=value_dtype,
                                    pivot_threshold=pivot_threshold)
    orderings.remember(host_csr, superlu_elimination_order(factor._host_lu))
    return factor


def cudss_factorization(host_operator, back_end, previous=None, real=False, symmetric=False, positive_definite=False,
                        symmetrizer=None, row_scale=None, symmetric_known=False, defer_check=False):
    """cudss_factor.CudssFactorization of a host scipy operator on back_end 'cudss' (double) / 'cudss_mixed'; a valid
    `previous` CudssFactorization of the same options is refactorised in place (plan reused for an unchanged pattern;
    defer_check: checked by its first solve, K1), any other released first (cudss_factor.reusable: it is being
    replaced, its device memory lies outside the cupy pool). symmetric_known: a canonical symmetric CSR whose index
    arrays are never modified in place (CudssFactorization.refactorize)."""
    if back_end not in CUDSS_BACK_ENDS:
        raise ValueError(f"cudss_factorization needs back_end {' or '.join(CUDSS_BACK_ENDS)}, got {back_end!r}")
    precision = cudss_precision(back_end)
    reuse = reusable(previous, CudssFactorization, host_operator.shape[0], real, precision, symmetric=symmetric,
                     positive_definite=positive_definite, symmetrizer=symmetrizer)
    if reuse is not None:
        reuse.refactorize(host_operator, row_scale=row_scale, symmetrizer=symmetrizer, symmetric_known=symmetric_known,
                          defer_check=defer_check)
        return reuse
    return CudssFactorization(host_operator, real=real, symmetric=symmetric, precision=precision, row_scale=row_scale,
                              positive_definite=positive_definite, symmetrizer=symmetrizer,
                              symmetric_known=symmetric_known)


_PENCIL_AXPY_KERNELS = {}   # complex total -> ElementwiseKernel of DevicePencil.combined (built on first use)


def _pencil_axpy_kernel(complex_total):
    """ElementwiseKernel total += c X of one pencil term in place (one pass, no c X temporary): a complex128 total with
    c = (c_re, c_im) and a real or complex term, else float64 total, c and term."""
    if complex_total not in _PENCIL_AXPY_KERNELS:
        import cupy as cp
        if complex_total:
            kernel = cp.ElementwiseKernel('float64 c_re, float64 c_im, T term', 'complex128 total',
                                          'total += complex<double>(c_re, c_im) * complex<double>(term)',
                                          'open_sol_pencil_axpy_complex')
        else:
            kernel = cp.ElementwiseKernel('float64 c, T term', 'float64 total', 'total += c * (double)term',
                                          'open_sol_pencil_axpy_real')
        _PENCIL_AXPY_KERNELS[complex_total] = kernel
    return _PENCIL_AXPY_KERNELS[complex_total]


class DevicePencil:
    """Terms X_k of a pencil sum_k c_k X_k on one canonical host CSR pattern (sorted, no duplicates), their values
    uploaded once to the device for SparseDirectSolver.factorize_pencil; symmetric = asked for and every term complex
    symmetric (max |X - X^T| <= SYMMETRY_TOLERANCE max |X| per term, checked once on the device; symmetric_known: the
    caller vouches for it, no check). A symmetric pencil keeps only the lower triangle (diagonal included) of each term,
    in the CSR order of the pattern's lower take (lower_stored, R4: ~45 % less term memory); full_term(k) gives a term
    on the full pattern. Callers never modify indptr / indices in place (factors match them by identity)."""

    def __init__(self, indptr, indices, term_values, symmetric=False, symmetric_known=False):
        import cupy as cp
        self.indptr, self.indices = np.asarray(indptr), np.asarray(indices)
        self.n_rows = int(self.indptr.size) - 1
        self._host_rows = csr_rows(self.indptr)   # host int64 row of every stored entry (slots, symmetry, mirror)
        terms = [(values if isinstance(values, np.ndarray) else cp.asarray(values)).reshape(-1)
                 for values in term_values]
        if any(term.size != self.indices.size for term in terms):
            raise ValueError(f'DevicePencil: every term needs {self.indices.size} values (one per stored entry)')
        vouched = bool(symmetric) and bool(symmetric_known)
        if not vouched:   # the symmetry check and a full-pattern pencil read every entry on the device
            terms = [cp.asarray(term) for term in terms]
        self.symmetric = vouched or (bool(symmetric) and self._terms_symmetric(terms))
        self.lower_stored = self.symmetric
        self._host_lower = None   # lower_stored: the host lower take until the first factor takes it (host_passes)
        if self.lower_stored:
            host_lower = np.flatnonzero(self.indices <= self._host_rows)
            device_lower = None
            for index, term in enumerate(terms):
                if isinstance(term, np.ndarray):   # vouched host values: only the lower triangle is uploaded
                    terms[index] = cp.asarray(term[host_lower])
                else:
                    device_lower = cp.asarray(host_lower) if device_lower is None else device_lower
                    terms[index] = term[device_lower]
            self._host_lower = host_lower
        self.stored_terms = terms
        self.device_bytes = sum(int(term.nbytes) for term in self.stored_terms)
        self._full_take = None   # lower_stored: device (nnz,) stored-layout position of every full-pattern entry (lazy)

    def host_passes(self):
        """(host row of every entry, lower take) for the factor's index maps (R5: no second pass over the pattern),
        once: None afterwards and for a full-pattern pencil (the lower take is freed after this hand-over)."""
        lower, self._host_lower = self._host_lower, None
        return None if lower is None else (self._host_rows, lower)

    def _terms_symmetric(self, terms) -> bool:
        """Every term complex symmetric on a structurally symmetric pattern (one device sort of the transposed keys)."""
        import cupy as cp
        rows = cp.asarray(self._host_rows)
        columns = cp.asarray(self.indices.astype(np.int64))
        transposed = cp.argsort(columns * self.n_rows + rows)   # X^T's entries in CSR order
        if not (bool(cp.array_equal(columns[transposed], rows)) and bool(cp.array_equal(rows[transposed], columns))):
            return False
        for term in terms:
            largest = float(cp.abs(term).max()) if term.size else 0.0
            if float(cp.abs(term - term[transposed]).max() if term.size else 0.0) > SYMMETRY_TOLERANCE * largest:
                return False
        return True

    def combined(self, coefficients):
        """Device values of sum_k c_k X_k in the stored layout (the lower take of a lower_stored pencil, else all nnz;
        complex128, float64 when every term and coefficient is real)."""
        import cupy as cp
        if len(coefficients) != len(self.stored_terms):
            raise ValueError(f'DevicePencil: {len(coefficients)} coefficients for {len(self.stored_terms)} terms')
        complex_values = any(term.dtype.kind == 'c' for term in self.stored_terms) or any(
            isinstance(coefficient, complex) or np.iscomplexobj(coefficient) for coefficient in coefficients)
        total = cp.zeros(self.stored_terms[0].size if self.stored_terms else 0,
                         dtype=np.complex128 if complex_values else np.float64)
        axpy = _pencil_axpy_kernel(complex_values)
        for coefficient, term in zip(coefficients, self.stored_terms):
            if coefficient != 0:   # in place, one pass: no c X_k temporary beside the combined values
                if complex_values:
                    axpy(float(np.real(coefficient)), float(np.imag(coefficient)), term, total)
                else:
                    axpy(float(coefficient), term, total)
        return total

    def slots(self, rows, columns):
        """Host int64 positions in the stored layout of the entries (rows, columns) (E7-8: a small per-frequency block,
        e.g. a port DtN, added by factorize_pencil(extra=)); a lower_stored pencil takes lower entries only (rows >=
        columns); None when an entry is not in the pattern (or not lower)."""
        return _pattern_slots(self._host_rows, self.indices, self.n_rows, rows, columns, self.lower_stored)

    def full_term(self, index):
        """Device (nnz,) values of term `index` on the full pattern (a lower_stored pencil mirrors its lower triangle:
        a new array per call; its take is built once per pencil at ~48 B of int64 transients per entry): the SuperLU
        fallback and self-tests only, never a per-frequency product."""
        return self.full_values(self.stored_terms[index])

    def full_values(self, term):
        """Device (nnz,) full-pattern values of device values in the stored layout (combined(c) or a stored term; a
        lower_stored pencil mirrors the lower triangle: a new array)."""
        if not self.lower_stored:
            return term
        if self._full_take is None:   # built once per pencil (the SuperLU fallback mirrors every frequency)
            import cupy as cp
            rows = cp.asarray(self._host_rows)
            columns = cp.asarray(self.indices.astype(np.int64))
            is_lower = columns <= rows
            lower_rank = cp.cumsum(is_lower) - 1   # an entry's position in the lower take
            mirror = cp.searchsorted(rows * self.n_rows + columns, columns * self.n_rows + rows)   # symmetric pattern
            self._full_take = cp.where(is_lower, lower_rank, lower_rank[mirror])
        return term[self._full_take]


def _pattern_slots(pattern_rows, indices, n_rows, rows, columns, lower_stored):
    """Host int64 positions of the entries (rows, columns) in a pencil's stored layout (the canonical pattern of
    pattern_rows / indices, or its lower take when lower_stored: lower entries only); None when one is not stored."""
    rows, columns = np.asarray(rows, dtype=np.int64), np.asarray(columns, dtype=np.int64)
    if lower_stored and np.any(columns > rows):
        return None
    keys = pattern_rows * n_rows + indices   # ascending: a canonical pattern
    wanted = rows * n_rows + columns
    where = np.minimum(np.searchsorted(keys, wanted), max(keys.size - 1, 0))
    if keys.size == 0 or not np.array_equal(keys[where], wanted):
        return None
    if lower_stored:   # full position -> position in the lower take
        where = (np.cumsum(indices <= pattern_rows) - 1)[where]
    return where


class HostPencil:
    """Terms X_k of a pencil sum_k c_k X_k on one canonical host CSR pattern (sorted, no duplicates) for
    SparseDirectSolver.factorize_pencil on a host direct back end (MUMPS / PARDISO, either backend): term values kept on
    the host (the caller's arrays when already flat, no copy), the full pattern always (lower_stored False); symmetric
    = asked for and every term complex symmetric (relative_asymmetry <= SYMMETRY_TOLERANCE per term, checked once;
    symmetric_known: vouched), so the factors skip the per-frequency check. Callers never modify indptr / indices (or
    the term arrays) in place: factors match the pattern by identity."""

    lower_stored = False

    def __init__(self, indptr, indices, term_values, symmetric=False, symmetric_known=False):
        self.indptr, self.indices = np.asarray(indptr), np.asarray(indices)
        self.n_rows = int(self.indptr.size) - 1
        self.stored_terms = [np.asarray(values).reshape(-1) for values in term_values]
        if any(term.size != self.indices.size for term in self.stored_terms):
            raise ValueError(f'HostPencil: every term needs {self.indices.size} values (one per stored entry)')
        self.symmetric = bool(symmetric) and (bool(symmetric_known) or self._terms_symmetric())
        self.host_bytes = sum(int(term.nbytes) for term in self.stored_terms)
        self._host_rows = None   # int64 row per stored entry (slots; built on first use)

    def _terms_symmetric(self) -> bool:
        """Every term complex symmetric (transpose, not conjugate) on this pattern."""
        import scipy.sparse
        shape = (self.n_rows, self.n_rows)
        return all(relative_asymmetry(scipy.sparse.csr_matrix((term, self.indices, self.indptr), shape=shape))
                   <= SYMMETRY_TOLERANCE for term in self.stored_terms)

    def combined(self, coefficients) -> np.ndarray:
        """Host values of sum_k c_k X_k on the full pattern (a new array; complex128, float64 when every term and
        coefficient is real)."""
        if len(coefficients) != len(self.stored_terms):
            raise ValueError(f'HostPencil: {len(coefficients)} coefficients for {len(self.stored_terms)} terms')
        complex_values = any(term.dtype.kind == 'c' for term in self.stored_terms) or any(
            isinstance(coefficient, complex) or np.iscomplexobj(coefficient) for coefficient in coefficients)
        total = np.zeros(self.indices.size, dtype=np.complex128 if complex_values else np.float64)
        for coefficient, term in zip(coefficients, self.stored_terms):
            if coefficient != 0:
                total += coefficient * term
        return total

    def slots(self, rows, columns):
        """Host int64 positions of the entries (rows, columns) in the pattern (factorize_pencil(extra=): both triangles
        of a symmetric block); None when an entry is not in the pattern."""
        if self._host_rows is None:
            self._host_rows = csr_rows(self.indptr)
        return _pattern_slots(self._host_rows, self.indices, self.n_rows, rows, columns, False)

    def full_values(self, values):
        """Full-pattern values of stored-layout values: the same array (the full pattern is stored)."""
        return values

    def full_term(self, index):
        """Values of term `index` on the full pattern (the kept array)."""
        return self.stored_terms[index]


def _superlu_factorization(host_csc, value_dtype=np.complex128, ordering=None,
                           pivot_threshold=_SPLU_PIVOT_THRESHOLD) -> Factorization:
    """scipy_splu Factorization of a complex128 (or float64) scipy CSC operator: SuperLU factor plus its L + U host
    bytes; with ordering, host_csc is already permuted by it and SuperLU keeps its index order."""
    host_lu = _host_superlu(host_csc, pre_ordered=ordering is not None, pivot_threshold=pivot_threshold, rows=ordering)
    # SuperLU.nnz counts the L + U store as is; the .L / .U getters would build (and cache) CSC copies of both factors.
    # ~20 B per entry = complex128 value + int32 row index (12 B for float64).
    entry_bytes = 12 if value_dtype == np.float64 else 20
    return Factorization('scipy_splu', int(host_csc.shape[0]), int(host_lu.nnz) * entry_bytes, host_lu=host_lu,
                         value_dtype=value_dtype, ordering=ordering)


def grid_nested_dissection(shape, leaf_cells=None, periodic=()):
    """(n_cells,) int64 flat C-order cell indices of a structured grid in geometric nested-dissection order: each box
    splits at the middle plane of its longest axis, both halves first and the plane last (recursively). periodic (one
    bool per axis): the first plane of an axis that closes on itself is taken out before the rest is split. Boxes of at
    most leaf_cells cells (None: core.factor_count.ND_LEAF_CELLS, whose count of this order the estimates use) stay in
    index order."""
    if leaf_cells is None:
        from ..core.factor_count import ND_LEAF_CELLS as leaf_cells
    # A one-cell plane separates the halves when a cell's unknowns couple only to cells within +-1 per axis (the 2D / 3D
    # Yee curl-curl and 5- / 7-point stencils). Other couplings (mirror images) cross it: still correct, just more fill.
    # For 3D grids the George bound (fill ~ n^(4/3), work ~ n^2) beats minimum degree on large grids.
    shape = tuple(int(count) for count in shape)
    flat_index = np.arange(math.prod(shape), dtype=np.int64).reshape(shape)
    pieces = []

    def dissect(box):
        extents = [part.stop - part.start for part in box]
        axis = int(np.argmax(extents))
        if math.prod(extents) <= leaf_cells or extents[axis] < 3:
            pieces.append(flat_index[box].ravel())
            return
        middle = box[axis].start + extents[axis] // 2
        for half in (slice(box[axis].start, middle), slice(middle + 1, box[axis].stop)):
            dissect(box[:axis] + (half,) + box[axis + 1:])
        pieces.append(flat_index[box[:axis] + (slice(middle, middle + 1),) + box[axis + 1:]].ravel())

    box, opened = [slice(0, count) for count in shape], []
    for axis, wraps in enumerate(periodic):
        if wraps and shape[axis] > 2:
            opened.append(flat_index[tuple(box[:axis] + [slice(0, 1)] + box[axis + 1:])].ravel())
            box[axis] = slice(1, shape[axis])
    dissect(tuple(box))
    return np.concatenate(pieces + opened[::-1])


def closed_grid_axes(operator, shape) -> tuple:
    """A bool per axis of a structured grid (flat C order): whether the CSR operator couples its first plane to its
    last."""
    flat_index = np.arange(math.prod(shape), dtype=np.int64).reshape(shape)
    return tuple(count > 2 and operator[flat_index.take(0, axis=axis).ravel()][
        :, flat_index.take(-1, axis=axis).ravel()].nnz > 0 for axis, count in enumerate(shape))


def _column_major_operator(operator, nx, ny):
    """P A P^T of an i*ny + j indexed cupyx sparse operator on the column-major j*nx + i index (CSR)."""
    import cupy as cp
    import cupyx.scipy.sparse
    column_major_index = cp.arange(int(nx) * int(ny), dtype=cp.int32).reshape(int(ny), int(nx)).T.ravel()
    entries = operator.tocoo()
    return cupyx.scipy.sparse.coo_matrix(
        (entries.data, (column_major_index[entries.row], column_major_index[entries.col])),
        shape=operator.shape).tocsr()


class SuperLUAccuracyError(RuntimeError):
    """A host SuperLU whose solves miss the accuracy check even with partial pivoting."""


def _norm(vector) -> float:
    """2-norm without BLAS: np.linalg.norm of 4e4 values took 8 ms on 4 spinning threads, 0.01 ms on one."""
    return math.sqrt(float(np.sum(vector.real ** 2) + (np.sum(vector.imag ** 2) if vector.dtype.kind == 'c' else 0.0)))


class CheckedSuperLU:
    """scipy SuperLU of a host CSC matrix that checks its first solve (the rule of the cuDSS and host direct probes:
    relative residual <= ACCEPT_RESIDUAL or backward error <= BACKWARD_ERROR_TOLERANCE). On a miss every solve gets one
    refinement step if that is enough (_SPLU_REFINABLE_ERROR), else the matrix is factorised again with
    _SPLU_STRICTER_THRESHOLDS in turn (told in the run's log); SuperLUAccuracyError when partial pivoting misses too.
    Later solves are not checked. rows: the caller's number of each row of matrix, for error texts (None: its own)."""

    def __init__(self, matrix, pivot_threshold, column_order, rows=None):
        self._rows = rows
        self._lu = _scipy_splu(matrix, pivot_threshold, column_order, rows)   # sums duplicates, sorts matrix in place
        self._threshold, self._column_order = pivot_threshold, column_order
        # until the check (after it: only for refinement). Own values: callers may refill theirs before the first solve
        self._matrix = type(matrix)((matrix.data.copy(), matrix.indices, matrix.indptr), shape=matrix.shape, copy=False)
        self._pending = True
        self.refined = False     # every solve takes one refinement step
        self.n_repeats = 0       # stricter factorisations
        self.relative_residual = None   # ||b - A x|| / ||b|| of the check (solvers.rounding)
        self.listener = None     # called with this object once checked (SparseDirectSolver's counters)

    nnz = property(lambda self: self._lu.nnz)
    shape = property(lambda self: self._lu.shape)
    perm_r = property(lambda self: self._lu.perm_r)
    perm_c = property(lambda self: self._lu.perm_c)
    L = property(lambda self: self._lu.L)
    U = property(lambda self: self._lu.U)

    def solve(self, rhs, trans='N'):
        """x of A x = rhs (trans 'T': A^T, 'H': A^H; rhs (n,) or (n, k)); the first nonzero rhs is the check."""
        solution = self._lu.solve(rhs, trans=trans)
        if self._matrix is None:
            return solution
        if self._pending:
            return self._checked(rhs, solution, trans)
        return self._refinement(rhs, solution, trans)

    def check(self) -> None:
        """Run the check now if no solve has (a factor read without one, e.g. for its inertia): a seeded probe."""
        if self._pending:
            probe = np.random.default_rng(0).standard_normal(self.shape[0]).astype(self._matrix.dtype)
            superlu_solve(self, probe)

    def _times(self, vector, trans):
        if trans == 'N':
            return self._matrix @ vector
        return self._matrix.T @ vector if trans == 'T' else np.conj(self._matrix.T @ np.conj(vector))

    def _refinement(self, rhs, solution, trans):
        return solution + self._lu.solve(rhs - self._times(solution, trans), trans=trans)

    def _backward_error(self, rhs, solution, trans) -> float:
        """0 when the relative residual meets ACCEPT_RESIDUAL, else ||b - A x|| / (||A|| ||x|| + ||b||); inf when not
        finite. The norm of A is taken only when the residual does not decide."""
        residual, size = _norm(rhs - self._times(solution, trans)), _norm(rhs)
        self.relative_residual = float(residual / size)
        if residual <= ACCEPT_RESIDUAL * size:
            return 0.0
        slots = (self._matrix.indices if trans == 'N'
                 else np.repeat(np.arange(self.shape[0]), np.diff(self._matrix.indptr)))
        norm = np.bincount(slots, weights=np.abs(self._matrix.data), minlength=self.shape[0]).max()
        error = residual / (norm * _norm(solution) + size)
        return float(error) if math.isfinite(error) else math.inf

    def _checked(self, rhs, solution, trans):
        """The solution of the first nonzero right-hand side, checked on its first nonzero column."""
        column = None
        if rhs.ndim == 2:
            filled = np.flatnonzero(np.any(rhs != 0, axis=0))
            column = int(filled[0]) if filled.size else 0

        def one(block):
            return block if column is None else block[:, column]

        size = _norm(one(rhs))
        if size == 0.0 or not math.isfinite(size):   # says nothing about the factor: the next solve is the check
            return solution
        first = None
        for threshold in (self._threshold, *(limit for limit in _SPLU_STRICTER_THRESHOLDS if limit > self._threshold)):
            if threshold != self._threshold:
                self._lu = None   # release the rejected factor first
                self._lu = _scipy_splu(self._matrix, threshold, self._column_order if threshold < 1.0 else 'COLAMD',
                                       self._rows)
                self._threshold = threshold
                self.n_repeats += 1
                solution = self._lu.solve(rhs, trans=trans)
            error = self._backward_error(one(rhs), one(solution), trans)
            if first is None:
                first = error
                unusable = None if math.isfinite(error) else non_finite_error(self._matrix.data, self._matrix.indices,
                                                                              self._rows)
                if unusable is not None:
                    raise unusable
            if BACKWARD_ERROR_TOLERANCE < error <= _SPLU_REFINABLE_ERROR:
                solution = self._refinement(rhs, solution, trans)
                error = self._backward_error(one(rhs), one(solution), trans)
                self.refined = error <= BACKWARD_ERROR_TOLERANCE
            if error <= BACKWARD_ERROR_TOLERANCE:
                break
        else:
            raise SuperLUAccuracyError(
                f'SuperLU of {self.shape[0]} unknowns: backward error {error:.1e} with partial pivoting (limit '
                f'{BACKWARD_ERROR_TOLERANCE:g}): the operator is singular or badly scaled')
        self._pending = False
        if not self.refined:
            self._matrix = None
        if self.refined or self.n_repeats:
            self._tell(first)
        if self.listener is not None:
            self.listener(self)
        return solution

    def _tell(self, error) -> None:
        import warnings
        from ..core.run_log import tell
        cures = ([f'factorised again with pivot threshold {self._threshold:g}'] if self.n_repeats else []) + (
            ['every solve refined once'] if self.refined else [])
        text = (f"SuperLU of {self.shape[0]} unknowns missed its accuracy check (backward error {error:.1e}, limit "
                f"{BACKWARD_ERROR_TOLERANCE:g}): {', '.join(cures)}")
        tell('warning', text)
        warnings.warn(text, RuntimeWarning, stacklevel=2)


def _scipy_splu(matrix, pivot_threshold, column_order, rows=None):
    try:
        import scipy.sparse.linalg
    except ImportError as exc:
        raise ImportError(f"the 'scipy_splu' solver could not import scipy ({exc}); {_SCIPY_ALTERNATIVES}") from exc
    options = {} if pivot_threshold >= 1.0 else {'SymmetricMode': True}
    with limited_blas_threads(SUPERLU_BLAS_THREADS):   # after the scipy import: the pool lookup sees _superlu
        try:
            return scipy.sparse.linalg.splu(matrix, permc_spec=column_order, diag_pivot_thresh=pivot_threshold,
                                            options=options)
        except RuntimeError as error:   # 'Factor is exactly singular'
            unusable = non_finite_error(matrix.data, matrix.indices, rows)
            if unusable is not None:
                raise unusable from error
            raise


def _host_superlu(host_csc, pre_ordered=False, pivot_threshold=_SPLU_PIVOT_THRESHOLD, rows=None) -> CheckedSuperLU:
    """Checked scipy SuperLU of a host scipy CSC operator with the FDFD ordering / pivot options (pre_ordered: the
    caller's symmetric permutation, kept by permc_spec NATURAL; pivot_threshold 0: the diagonal whenever nonzero; 1:
    partial pivoting, in COLAMD's order whatever the caller's; rows: CheckedSuperLU's)."""
    # The Helmholtz matrix is structurally symmetric (5-point stencil; pinned rows and columns alike) except for the
    # first cell of a non-periodic axis, whose row A1 leaves without that axis's coupling, so SuperLU's minimum-degree
    # ordering on A^T + A fits it better than the default COLAMD for unsymmetric patterns (the cross-section mode
    # operator A - sigma B is nearly structurally symmetric too). Symmetric mode applies that ordering to rows too and
    # the low threshold keeps the (dominant) diagonal pivots; with the default threshold 1 off-diagonal row swaps break
    # the ordering and add fill (SuperLU user guide, symmetric mode).
    return CheckedSuperLU(host_csc.tocsc(), pivot_threshold, 'COLAMD' if pivot_threshold >= 1.0 else
                          'NATURAL' if pre_ordered else 'MMD_AT_PLUS_A', rows)


def superlu_solve(host_lu, rhs, trans='N'):
    """host_lu.solve(rhs, trans) of a scipy SuperLU, every BLAS pool held at SUPERLU_BLAS_THREADS when the factor has
    at least SUPERLU_SOLVE_BLAS_MIN_ENTRIES L + U entries."""
    if SUPERLU_BLAS_THREADS > 0 and host_lu.nnz >= SUPERLU_SOLVE_BLAS_MIN_ENTRIES:
        with limited_blas_threads(SUPERLU_BLAS_THREADS):
            return host_lu.solve(rhs, trans=trans)
    return host_lu.solve(rhs, trans=trans)


def superlu_inertia(host_lu):
    """(n_positive, n_negative) signs of the U diagonal of a scipy SuperLU whose pivots stayed on the diagonal (perm_r
    == perm_c: P A P^T = L D L^T, Sylvester; real parts for Hermitian A), else None, also when a CheckedSuperLU misses
    its accuracy check (run here before the first solve). Builds the U copy once."""
    if isinstance(host_lu, CheckedSuperLU):
        try:
            host_lu.check()
        except RuntimeError:   # SuperLUAccuracyError, or exactly singular when factorised again: no count
            return None
    if not np.array_equal(host_lu.perm_r, host_lu.perm_c):
        return None
    pivots = np.real(host_lu.U.diagonal())
    return int(np.count_nonzero(pivots > 0.0)), int(np.count_nonzero(pivots < 0.0))


def superlu_counting_inertia(host_matrix, orderings=None):
    """superlu_inertia of a SuperLU taken for counting only: symmetric mode, diagonal pivots whenever nonzero
    (diag_pivot_thresh 0); None when a zero diagonal forced a row swap. RuntimeError when singular. orderings: a
    SuperLUOrdering whose order of the pattern it takes (any gives the same signs)."""
    host_csr = host_matrix.tocsr()
    ordering = None if orderings is None else orderings.lookup(host_csr)
    if ordering is not None:
        permuted = orderings.permuted(host_csr, host_csr.dtype)
        if permuted is not None:
            return superlu_inertia(_host_superlu(permuted, pre_ordered=True, pivot_threshold=0.0))
    return superlu_inertia(_host_superlu(host_csr.tocsc(), pivot_threshold=0.0))


class SparseDirectSolver:
    """LinearSolver / ShiftedSolver of the 'sparse_direct' type: factorisations of the resolved back end (factorize) or
    of a host matrix (factorize_host: host SuperLU, cuDSS on the cuDSS back ends), and GMRES re-solves on an earlier
    SuperLU factor, all counted. It keeps no factor itself, so the consumers sharing one (NLFD channels, thermal noise
    operators) hold their own. fallback_back_end ('scipy_splu' when 'auto' resolved to cuDSS, B1b): a cuDSS refusal
    (CUDSS_REFUSALS) switches the runtime to it for good and the factorisation is redone there (fall_back). setting:
    the node setting the texts name ('factorization' for arpack_shift_invert's private runtime). pivoting (PIVOTING):
    the pivot threshold of its host SuperLU factors. dimensions 3: 'auto' decides by the 3D limit."""

    def __init__(self, back_end='auto', label=None, backend='gpu', fallback_back_end=None, setting='back_end',
                 pivoting='auto', dimensions=2):
        if back_end not in LINEAR_SOLVER_CHOICES:
            raise ValueError(f"back_end must be one of {', '.join(LINEAR_SOLVER_CHOICES)}, got {back_end!r}")
        if backend not in ('gpu', 'cpu'):
            raise ValueError(f"backend must be 'gpu' or 'cpu', got {backend!r}")
        if fallback_back_end not in (None, 'scipy_splu'):
            raise ValueError(f"fallback_back_end must be None or 'scipy_splu', got {fallback_back_end!r}")
        if pivoting not in PIVOTING:
            raise ValueError(f"pivoting must be one of {', '.join(PIVOTING)}, got {pivoting!r}")
        self.dimensions = 3 if dimensions == 3 else 2   # of its operators: the size rule of 'auto'
        self.pivoting = pivoting
        self.pivot_threshold = PIVOTING[pivoting]
        self.backend = backend   # 'cpu': factorize takes scipy operators, solves are numpy (host_arrays)
        self.back_end_choice = back_end
        self.label = label if label is not None else (lambda: 'sparse_direct')
        self.setting = setting
        self._back_end = None
        self.fallback_back_end = fallback_back_end
        self.auto_fallback = None        # text of the cuDSS refusal that switched an 'auto' runtime to SuperLU, or None
        # A4: None, or a caller's hook n_unknowns -> '' (fall back) or the reason the SuperLU fallback is refused (e.g.
        # em_fdfd_3d tetrahedra: the counted Nedelec fill); asked only when a fallback would happen
        self.fallback_refusal = None
        self.n_factorizations = 0
        self.total_factor_seconds = 0.0
        self.last_factor_seconds = None
        self.n_recycled_solves = 0
        self.total_recycled_iterations = 0
        self.host_bytes = 0   # L + U of the last host factorisation (the consumer keeps the factor)
        self.n_superlu_factors = 0
        self.superlu_residual = 0.0  # largest relative residual of their checked solves
        self.superlu_rows_swapped = False   # one of them left the diagonal: its pivot limit matters
        self.n_superlu_repeats = 0   # stricter SuperLU factorisations after a missed accuracy check (CheckedSuperLU)
        self.n_superlu_refined = 0   # SuperLU factors whose every solve is refined once
        self.orderings = SuperLUOrdering()   # SuperLU elimination order of the last pattern (consumers alike: any is exact)
        self.n_cudss_plans = 0           # cuDSS analyses (a refactorisation of an unchanged pattern adds none)
        self.n_cudss_reused_orderings = 0   # of those, analyses on a kept ordering (cudss_factor "Ordering reuse")
        self.total_cudss_plan_seconds = 0.0
        self.cudss_device_bytes = 0       # last cuDSS factor + operator copies (outside the cupy pool)
        self.cudss_permanent_bytes = 0    # last plan's permanent / peak device estimates (outside the pool) and the
        self.cudss_peak_bytes = 0         # factor entries: the data of direct_estimates.factor_device_bytes' fit
        self.cudss_lu_entries = 0
        self.cudss_refinement_steps = 0   # last cuDSS factor: refinement steps per full-accuracy solve
        self.cudss_single_residual = None   # last cudss_mixed factor: unrefined probe residual
        self.n_cudss_symmetric = 0       # cuDSS factorisations that are an LDL^T / Cholesky (the rest: general LU)
        self.n_cudss_double_fallbacks = 0   # cudss_mixed factors rejected by their probe and replaced by double ones
        self.n_auto_fallbacks = 0        # B1b: an 'auto' cuDSS / PARDISO / MUMPS factor refused, SuperLU since
        self.fallen_from = None          # the back end it switched from
        # 'auto' on the cpu with PARDISO or MUMPS: undecided until the first operator size (module header), then that
        # size
        self._auto_size_pending = (back_end == 'auto' and backend == 'cpu' and fallback_back_end is None
                                   and bool(automatic_library()))
        self.auto_decided_unknowns = None
        # host direct back ends (MUMPS / PARDISO): analyses (fallback re-analyses included) and those reused by a
        # refactorisation, the last factor's library estimate after its analysis, factor entries, refinement iterations
        # of its probe, unrefined probe residual (mixed), thread count; LDL^T / Cholesky factors and mixed rejections
        self.n_host_direct_analyses = 0
        self.n_host_direct_reused_analyses = 0
        self.host_direct_peak_bytes = 0
        self.host_direct_lu_entries = 0
        self.n_host_direct_symmetric = 0
        self.host_direct_refinement_steps = 0
        self.host_direct_single_residual = None
        self.n_host_direct_double_fallbacks = 0
        self.host_direct_threads = None
        self.host_direct_factor_flops = None   # MUMPS: operations of the last factorisation, by its analysis

    @property
    def back_end(self) -> str:
        """Resolved back end (BACK_ENDS); ValueError naming 'pip install scipy' / nvmath when it cannot be. An undecided
        cpu 'auto' (module header) answers 'scipy_splu' without keeping it."""
        if self._back_end is None:
            resolved = resolve_back_end(self.back_end_choice, self.backend)
            if self._auto_size_pending:
                return resolved
            self._back_end = resolved
        return self._back_end

    def expect_order(self, n_rows, make_order) -> None:
        """Elimination order of the operators of n_rows rows to come, for SuperLU (SuperLUOrdering.expect)."""
        self.orderings.expect(n_rows, make_order)

    def hint_unknowns(self, n_unknowns) -> None:
        """Decide an undecided cpu 'auto' from the size of its operator (once; later hints change nothing):
        automatic_library() from AUTO_HOST_MIN_UNKNOWNS of its dimensions, SuperLU below, a refusal then falling back
        (fall_back)."""
        if not self._auto_size_pending or self._back_end is not None:
            return
        resolved = resolve_back_end(self.back_end_choice, self.backend)
        self._auto_size_pending = False
        self.auto_decided_unknowns = int(n_unknowns)
        if resolved == 'scipy_splu' and auto_takes_library(n_unknowns, self.dimensions):
            resolved = automatic_library()
            self.fallback_back_end = 'scipy_splu'
        self._back_end = resolved

    @property
    def known_back_end(self) -> str:
        """The back end without resolving it (never raises): the resolved one (after a fall_back: the fallback), else
        the choice."""
        return self._back_end or self.back_end_choice

    def check_size(self, nx, ny, periodic_x, periodic_y) -> None:
        """direct_estimates.check_solver_size of an nx * ny grid system on the resolved back end."""
        from .direct_estimates import check_solver_size   # the estimate rules import this module
        self.hint_unknowns(int(nx) * int(ny))
        check_solver_size(self.back_end, nx, ny, periodic_x, periodic_y)

    def factorize(self, operator, nx, ny, periodic_x, periodic_y, previous=None, symmetric=False, symmetrizer=None,
                  defer_check=False):
        """Factorization of a square CSR grid operator of the backend (cupyx; scipy on the cpu) on the resolved back end
        (module factorize; previous / symmetric / symmetrizer reach the cuDSS and host direct back ends only),
        counted. defer_check (cuDSS, K1): a refresh of `previous` skips its probe and its first solve is the check, so
        the caller catches CudssAccuracyError at solve (an 'auto' runtime: fall_back(error, n) and factorise again)."""
        require_backend_operator(self.label(), self.backend, operator)
        self.hint_unknowns(operator.shape[0])
        start = time.perf_counter()
        try:
            factor = factorize(operator, self.back_end, nx, ny, periodic_x, periodic_y, previous=previous,
                               symmetric=symmetric, symmetrizer=symmetrizer, orderings=self.orderings,
                               defer_check=defer_check, pivot_threshold=self.pivot_threshold)
        except CUDSS_REFUSALS + HOST_DIRECT_REFUSALS as error:
            if not self.fall_back(error, operator.shape[0]):
                raise
            release_factor(previous)   # replaced by SuperLU
            factor = factorize(operator, self.back_end, nx, ny, periodic_x, periodic_y, orderings=self.orderings,
                               pivot_threshold=self.pivot_threshold)
        return self.counted(factor, start)

    def factorize_host(self, matrix, real=False, symmetric=False, positive_definite=False, symmetrizer=None,
                       row_scale=None, previous=None, symmetric_known=False, defer_check=False, scale_superlu=False,
                       ordering=None, back_end=None, singular_fallback=True):
        """Factorization (solve_host; float64 with real) of a host scipy sparse matrix, counted: cuDSS on the cuDSS back
        ends (cudss_factorization options; a refusal of an 'auto' runtime: SuperLU, fall_back), MUMPS / PARDISO on the
        host direct back ends (host_direct_factorization, the same options; refusals raise unless 'auto' chose
        PARDISO: SuperLU, fall_back), else host SuperLU whatever
        the back end (the options ignored; scale_superlu: it factors R A R of row_scale too, factorize_host(row_scale=),
        for operators whose rows carry different units, e.g. a saddle point; ordering: the caller's elimination order,
        module factorize_host). symmetric_known: a canonical symmetric CSR whose index arrays are never modified in
        place (no canonical copy or asymmetry check; cuDSS matches the planned pattern by identity). defer_check (cuDSS
        only, K1): as factorize. back_end: this call's back end in place of the resolved one, of the same group (the
        double back end of a *_mixed runtime: ArpackShiftInvertSolver.factorization_for). singular_fallback False: a
        cuDSS zero pivot raises CudssSingularError instead of a fall_back (a caller that moves the shift first)."""
        self.hint_unknowns(matrix.shape[0])
        back_end = self._call_back_end(back_end)
        start = time.perf_counter()
        factor = None
        if back_end in HOST_DIRECT_BACK_ENDS:
            try:
                factor = host_direct_factorization(matrix, back_end, previous=previous, real=real,
                                                   symmetric=symmetric, positive_definite=positive_definite,
                                                   symmetrizer=symmetrizer, row_scale=row_scale,
                                                   symmetric_known=symmetric_known)
            except HOST_DIRECT_REFUSALS as error:   # 'auto' chose PARDISO: host SuperLU from now on
                if not self.fall_back(error, matrix.shape[0]):
                    raise
                release_factor(previous)
        elif back_end in CUDSS_BACK_ENDS:
            try:
                factor = cudss_factorization(matrix, back_end, previous=previous, real=real, symmetric=symmetric,
                                             positive_definite=positive_definite, symmetrizer=symmetrizer,
                                             row_scale=row_scale, symmetric_known=symmetric_known,
                                             defer_check=defer_check)
            except CUDSS_REFUSALS as error:
                if not self.fall_back(error, matrix.shape[0], singular=singular_fallback):
                    raise
                release_factor(previous)   # replaced by SuperLU
        if factor is None:
            factor = factorize_host(matrix, real=real, ordering=ordering, orderings=self.orderings,
                                    row_scale=row_scale if scale_superlu else None,
                                    pivot_threshold=self.pivot_threshold)
        return self.counted(factor, start)

    def _call_back_end(self, back_end) -> str:
        """The resolved back end, or a per-call one of its group (cuDSS / host direct / the rest); ValueError else."""
        own = self.back_end
        if back_end is None or back_end == own:
            return own
        groups = (CUDSS_BACK_ENDS, HOST_DIRECT_BACK_ENDS)
        if back_end not in BACK_ENDS or any((back_end in group) != (own in group) for group in groups):
            raise ValueError(f"{self.label()}: a call's back_end {back_end!r} is not of the group of the runtime's "
                             f"'{own}'")
        return back_end

    def fall_back(self, error, n_unknowns, singular=True) -> bool:
        """B1b: switch an 'auto' runtime (fallback_back_end set) from its cuDSS back end (CUDSS_REFUSALS: zero pivot,
        accuracy, device memory) or its size-chosen PARDISO / MUMPS (HOST_DIRECT_REFUSALS) to SuperLU for good after a
        refusal of an operator within SPLU_LIMIT_UNKNOWNS; True when it switched (warned; the caller redoes its
        factorisation, SuperLU now), else False (re-raise). RuntimeError (the remedy, from the refusal) when the
        fallback_refusal hook refuses SuperLU for this operator (A4). singular False: a CudssSingularError is no reason
        (re-raise); a NonFiniteOperatorError never is."""
        import warnings
        from .direct_estimates import SPLU_LIMIT_UNKNOWNS   # the estimate rules import this module
        refusals = (CUDSS_REFUSALS if self._back_end in CUDSS_BACK_ENDS
                    else HOST_DIRECT_REFUSALS if self._back_end in HOST_DIRECT_BACK_ENDS else ())
        if (self.fallback_back_end is None or not refusals or not isinstance(error, refusals)
                or isinstance(error, NonFiniteOperatorError)
                or (not singular and isinstance(error, CudssSingularError))
                or int(n_unknowns) > SPLU_LIMIT_UNKNOWNS):
            return False
        resolved = f"{self.label()}: {self.setting} 'auto' resolved to '{self._back_end}', which refused the operator"
        refusal = '' if self.fallback_refusal is None else self.fallback_refusal(int(n_unknowns))
        if refusal:
            raise RuntimeError(f'{resolved} ({error}); no host SuperLU fallback: {refusal}') from error
        self.auto_fallback = f'{resolved} ({error}); host SuperLU from now on'
        warnings.warn(self.auto_fallback, RuntimeWarning, stacklevel=2)
        self.fallen_from = self._back_end
        self._back_end = self.fallback_back_end
        self.n_auto_fallbacks += 1
        return True

    def device_pencil(self, indptr, indices, term_values, symmetric=False, symmetric_known=False):
        """DevicePencil of these terms when factorize_pencil factorises on the device (gpu backend, a cuDSS back end),
        else None (the caller factorises host matrices by factorize_host); symmetric_known skips its symmetry check."""
        if self.backend != 'gpu' or self.back_end not in CUDSS_BACK_ENDS:
            return None
        return DevicePencil(indptr, indices, term_values, symmetric=symmetric, symmetric_known=symmetric_known)

    def pencil(self, indptr, indices, term_values, symmetric=False, symmetric_known=False):
        """Pencil of these terms for factorize_pencil: a HostPencil on a host direct back end (MUMPS / PARDISO, either
        backend), a DevicePencil on a cuDSS back end (gpu backend), else None (the caller factorises host matrices by
        factorize_host); symmetric_known skips the symmetry check."""
        self.hint_unknowns(len(indptr) - 1)
        if self.back_end in HOST_DIRECT_BACK_ENDS:
            return HostPencil(indptr, indices, term_values, symmetric=symmetric, symmetric_known=symmetric_known)
        return self.device_pencil(indptr, indices, term_values, symmetric=symmetric, symmetric_known=symmetric_known)

    def factorize_pencil(self, pencil, coefficients, row_scale=None, previous=None, extra=None, defer_check=True,
                         scale_superlu=False, singular_fallback=True):
        """CudssFactorization of sum_k c_k X_k (+ extra) of a DevicePencil (symmetric request = pencil.symmetric),
        counted, all on the device (CudssFactorization.refactorize_device_values: values, equilibration, lower-triangle
        take, no host CSR or asymmetry check): a previous factor of the same options is refreshed (checked by its first
        solve with defer_check: a CudssAccuracyError may come from solve; defer_check False probes now, for factors
        read without a solve, e.g. inertia counts), else a new one is planned from the device values. A HostPencil:
        the HostDirectFactorization of the host values (_factorize_host_pencil, the same rules).
        extra: (pencil.slots positions, values) added to the combined values (E7-8: a port DtN block; symmetric with a
        symmetric pencil, its lower entries only for a lower_stored one, as the caller vouches). After a fall_back the
        host SuperLU of the combined values ignores row_scale unless scale_superlu (as factorize_host);
        singular_fallback as factorize_host."""
        if isinstance(pencil, HostPencil):
            return self._factorize_host_pencil(pencil, coefficients, row_scale, previous, extra, defer_check,
                                               scale_superlu)
        import cupy as cp
        start = time.perf_counter()
        values = pencil.combined(coefficients)   # a symmetric pencil: its lower triangle (R4)
        if extra is not None:
            positions, added = cp.asarray(extra[0]), cp.asarray(extra[1])
            if added.dtype.kind == 'c' and values.dtype.kind != 'c':
                values = values.astype(np.complex128)
            values[positions] += added   # unique positions (one CSR entry each)
        real = values.dtype.kind != 'c'
        if self.back_end in CUDSS_BACK_ENDS:
            precision = cudss_precision(self.back_end)
            try:
                reuse = reusable(previous, CudssFactorization, pencil.n_rows, real, precision,
                                 symmetric=pencil.symmetric)
                if reuse is not None:
                    if pencil.lower_stored:
                        reuse.refactorize_device_lower(values, pencil.indptr, pencil.indices, row_scale=row_scale,
                                                       defer_check=defer_check, host_passes=pencil.host_passes())
                    else:
                        reuse.refactorize_device_values(values, pencil.indptr, pencil.indices, row_scale=row_scale,
                                                        defer_check=defer_check)
                    return self.counted(reuse, start)
                factor = CudssFactorization.from_device_values(values, pencil.indptr, pencil.indices, real=real,
                                                               symmetric=pencil.symmetric, precision=precision,
                                                               row_scale=row_scale,   # symmetric when requested
                                                               lower=pencil.lower_stored,
                                                               host_passes=pencil.host_passes())
                factor.fallback_listener = self._count_deferred_fallback
                return self.counted(factor, start)
            except CUDSS_REFUSALS as error:
                if not self.fall_back(error, pencil.n_rows, singular=singular_fallback):
                    raise
        release_factor(previous)   # after a fall_back: host SuperLU of the combined pencil
        import scipy.sparse
        host = scipy.sparse.csr_matrix((cp.asnumpy(pencil.full_values(values)), pencil.indices, pencil.indptr),
                                       shape=(pencil.n_rows, pencil.n_rows))
        scale = None if not scale_superlu or row_scale is None else cp.asnumpy(row_scale)
        return self.counted(factorize_host(host, real=real, orderings=self.orderings, row_scale=scale,
                                           pivot_threshold=self.pivot_threshold), start)

    def _factorize_host_pencil(self, pencil, coefficients, row_scale, previous, extra, defer_check,
                               scale_superlu=False):
        """HostDirectFactorization of sum_k c_k X_k (+ extra) of a HostPencil, counted: a previous factor of the same
        options refactorised on its analysis (refactorize_values: the pattern matched by identity, no canonicalising
        copy, no asymmetry check: pencil.symmetric vouches; defer_check as factorize_pencil), else a new one. After a
        fall_back of a PARDISO / MUMPS 'auto' (also on this call's refusal): host SuperLU of the combined values
        (row_scale only with scale_superlu, as factorize_pencil)."""
        fell_back = self.fallen_from in HOST_DIRECT_BACK_ENDS and self.back_end not in HOST_DIRECT_BACK_ENDS
        if self.back_end not in HOST_DIRECT_BACK_ENDS and not fell_back:
            raise ValueError(f"{self.label()}: a HostPencil needs a host direct back end, got '{self.back_end}'")
        start = time.perf_counter()
        values = pencil.combined(coefficients)
        if extra is not None:
            positions, added = np.asarray(extra[0]), np.asarray(extra[1])
            if added.dtype.kind == 'c' and values.dtype.kind != 'c':
                values = values.astype(np.complex128)
            values[positions] += added   # unique positions (one CSR entry each)
        real = values.dtype.kind != 'c'
        if not fell_back:
            try:
                factor = host_direct_values_factorization(values, pencil.indptr, pencil.indices, self.back_end,
                                                          previous=previous, real=real, symmetric=pencil.symmetric,
                                                          row_scale=row_scale, symmetric_known=pencil.symmetric,
                                                          defer_check=defer_check)
                return self.counted(factor, start)
            except HOST_DIRECT_REFUSALS as error:   # 'auto' chose PARDISO: host SuperLU from now on
                if not self.fall_back(error, pencil.n_rows):
                    raise
        release_factor(previous)
        import scipy.sparse
        host = scipy.sparse.csr_matrix((values, pencil.indices, pencil.indptr), shape=(pencil.n_rows, pencil.n_rows))
        scale = row_scale if scale_superlu else None
        return self.counted(factorize_host(host, real=real, orderings=self.orderings, row_scale=scale,
                                           pivot_threshold=self.pivot_threshold), start)

    def factorize_device_csr(self, operator, real=False, symmetric=False, positive_definite=False, previous=None,
                             symmetric_known=False):
        """CudssFactorization of a cupyx CSR (cuDSS back ends) without a host copy of its values (H1), counted: the
        asymmetry check (when symmetry is asked for; symmetric_known: the caller vouches for a symmetric operator, so
        no transpose map, no check pass and the fused refresh on a reused plan), equilibration and lower-triangle take
        on the device; a previous factor of the same options is refreshed (its pattern matched on the device: no index
        download), else a new one is planned from the device values. A non-canonical operator is canonicalised in a
        copy first. A refusal of an 'auto' runtime: a host SuperLU Factorization of a host copy, the runtime on
        SuperLU from then on (B1b)."""
        import cupy as cp
        if self.back_end not in CUDSS_BACK_ENDS:
            raise ValueError(f"{self.label()}: factorize_device_csr needs a cuDSS back end, got '{self.back_end}'")
        start = time.perf_counter()
        operator = canonical_csr(operator)
        precision = cudss_precision(self.back_end)
        try:
            reuse = reusable(previous, CudssFactorization, operator.shape[0], real, precision, symmetric=symmetric,
                             positive_definite=positive_definite)
            if reuse is not None:
                indptr, indices = reuse.host_pattern_of(operator)
                reuse.refactorize_device_values(operator.data, indptr, indices, check_symmetry=not symmetric_known)
                return self.counted(reuse, start)
            factor = CudssFactorization.from_device_values(
                operator.data, cp.asnumpy(operator.indptr), cp.asnumpy(operator.indices), real=real,
                symmetric=symmetric, precision=precision, positive_definite=positive_definite,
                check_symmetry=not symmetric_known)
            return self.counted(factor, start)
        except CUDSS_REFUSALS as error:   # an 'auto' runtime: host SuperLU of a host copy from now on (B1b)
            if not self.fall_back(error, operator.shape[0]):
                raise
        release_factor(previous)   # replaced by SuperLU
        return self.counted(factorize_host(operator.get(), real=real, orderings=self.orderings,
                                           pivot_threshold=self.pivot_threshold), start)

    def factorize_values(self, values, indptr, indices, real=True, previous=None, defer_check=True, symmetric=False,
                         positive_definite=False):
        """Factorization of an operator given as values on a fixed canonical host CSR pattern (indptr, indices: sorted,
        no duplicates, never modified in place: matched by identity), counted (Newton Jacobians; unsymmetric unless
        symmetric / positive_definite ask for an LDL^T / Cholesky of a symmetric CSR the caller vouches for, e.g. the
        device tangents of DiffusionDirectSolver.factorize_device_values): cuDSS refreshes a previous factor of the
        same options on the device (refactorize_device_values; values host or device; a refusal of an 'auto' runtime:
        SuperLU, B1b), MUMPS / PARDISO on their kept analysis (host_direct_values_factorization), else host SuperLU of
        the CSR; defer_check as factorize_pencil."""
        start = time.perf_counter()
        n_rows = int(np.asarray(indptr).size) - 1
        self.hint_unknowns(n_rows)
        if self.back_end in HOST_DIRECT_BACK_ENDS:
            from ..core.backend import to_host
            try:
                factor = host_direct_values_factorization(np.asarray(to_host(values)), indptr, indices, self.back_end,
                                                          previous=previous, real=real, symmetric=symmetric,
                                                          symmetric_known=symmetric or positive_definite,
                                                          defer_check=defer_check,
                                                          positive_definite=positive_definite)
                return self.counted(factor, start)
            except HOST_DIRECT_REFUSALS as error:   # 'auto' chose PARDISO: host SuperLU below from now on
                if not self.fall_back(error, n_rows):
                    raise
        if self.back_end in CUDSS_BACK_ENDS and self.backend == 'gpu':
            import cupy as cp
            precision = cudss_precision(self.back_end)
            device_values = cp.asarray(values, dtype=np.float64 if real else np.complex128)
            try:
                reuse = reusable(previous, CudssFactorization, n_rows, real, precision, symmetric=symmetric,
                                 positive_definite=positive_definite)
                if reuse is not None:
                    reuse.refactorize_device_values(device_values, indptr, indices, defer_check=defer_check)
                    return self.counted(reuse, start)
                factor = CudssFactorization.from_device_values(device_values, indptr, indices, real=real,
                                                               symmetric=symmetric, precision=precision,
                                                               positive_definite=positive_definite)
                factor.fallback_listener = self._count_deferred_fallback
                return self.counted(factor, start)
            except CUDSS_REFUSALS as error:
                if not self.fall_back(error, n_rows):
                    raise
        release_factor(previous)   # replaced by SuperLU (after a fall_back)
        import scipy.sparse
        from ..core.backend import to_host
        host = scipy.sparse.csr_matrix((np.asarray(to_host(values)), indices, indptr), shape=(n_rows, n_rows))
        return self.counted(factorize_host(host, real=real, orderings=self.orderings,
                                           pivot_threshold=self.pivot_threshold), start)

    def _count_deferred_fallback(self, plans, plan_seconds, reused_orderings) -> None:
        """A deferred check inside a solve replaced a cudss_mixed factor by a double one (its plans, one fallback)."""
        self.n_cudss_plans += plans
        self.n_cudss_reused_orderings += reused_orderings
        self.total_cudss_plan_seconds += plan_seconds
        self.n_cudss_double_fallbacks += 1

    def solve_recycled(self, factorization, operator, rhs, initial_guess=None, transpose=False):
        """Factorization.solve_preconditioned on an earlier factor, counted; (x or None, iterations)."""
        solution, iterations = factorization.solve_preconditioned(operator, rhs, initial_guess, transpose=transpose)
        self.count_recycled(iterations, solution is not None)
        return solution, iterations

    def solve_recycled_host(self, factorization, matrix, rhs, initial_guess=None):
        """Factorization.solve_preconditioned_host (host scipy matrix, numpy rhs) on an earlier factor, counted; (x or
        None, iterations)."""
        solution, iterations = factorization.solve_preconditioned_host(matrix, rhs, initial_guess)
        self.count_recycled(iterations, solution is not None)
        return solution, iterations

    def count_recycled(self, iterations, converged) -> None:
        """Record one GMRES re-solve on an earlier factor (both solve_recycled paths)."""
        self.total_recycled_iterations += int(iterations)
        self.n_recycled_solves += bool(converged)

    def counted(self, factor, start):
        """`factor`, recorded as one factorisation that started at perf_counter `start` (the entry points here and
        DiffusionDirectSolver's own routes): seconds, host bytes, the cuDSS / MUMPS / PARDISO counters of its call."""
        self.last_factor_seconds = time.perf_counter() - start
        self.total_factor_seconds += self.last_factor_seconds
        self.n_factorizations += 1
        self.host_bytes = factor.host_bytes or 0
        if is_cudss_factor(factor):   # both precisions
            self.n_cudss_plans += factor.last_plans   # fallback re-plans of the call included
            self.n_cudss_reused_orderings += factor.last_reused_orderings
            self.total_cudss_plan_seconds += factor.last_plans_seconds
            self.cudss_device_bytes = factor.device_bytes
            self.cudss_permanent_bytes, self.cudss_peak_bytes = factor.permanent_bytes, factor.peak_bytes
            self.cudss_lu_entries = factor.lu_entries
            self.cudss_refinement_steps = factor.refinement_steps
            self.cudss_single_residual = factor.single_residual
            self.n_cudss_symmetric += int(factor.symmetric)
            self.n_cudss_double_fallbacks += int(factor.last_double_fallback)
        elif is_host_direct_factor(factor):   # MUMPS / PARDISO (host_bytes above = the library's factor bytes)
            self.n_host_direct_analyses += factor.last_analyses   # fallback re-analyses of the call included
            self.n_host_direct_reused_analyses += int(factor.last_plan_reused)
            self.host_direct_peak_bytes = factor.peak_bytes
            self.host_direct_lu_entries = factor.lu_entries
            self.n_host_direct_symmetric += int(factor.symmetric)
            self.host_direct_refinement_steps = factor.refinement_steps
            self.host_direct_single_residual = factor.single_residual
            self.n_host_direct_double_fallbacks += int(factor.last_double_fallback)
            self.host_direct_threads = factor.threads
            self.host_direct_factor_flops = factor.factor_flops
        elif factor.back_end == 'scipy_splu':
            self.n_superlu_factors += 1
            if isinstance(factor._host_lu, CheckedSuperLU):
                factor._host_lu.listener = self._count_superlu_check
        return factor

    def _count_superlu_check(self, host_lu) -> None:
        """The accuracy check of a SuperLU factor is done (in its first solve)."""
        self.superlu_residual = max(self.superlu_residual, host_lu.relative_residual)
        self.superlu_rows_swapped |= not np.array_equal(host_lu.perm_r, host_lu.perm_c)
        self.n_superlu_repeats += host_lu.n_repeats
        self.n_superlu_refined += int(host_lu.refined)

    def work_counters(self) -> dict:
        """Work so far (summary 'solvers' record of its (physics, role)); factor_seconds is host wall time (cuDSS: plan,
        device factorisation and probe, blocking)."""
        undecided = self._back_end is None and self._auto_size_pending   # never sized: it ran SuperLU
        # never resolved (no factorisation yet): the choice itself, never None (known_back_end does not raise)
        counters = {'back_end': self.back_end if undecided else self.known_back_end,
                    'factorizations': self.n_factorizations, 'factor_seconds': self.total_factor_seconds, 'recycled_solves': self.n_recycled_solves,
                    'gmres_iterations': self.total_recycled_iterations, 'host_factor_bytes': self.host_bytes,
                    'reused_orderings': self.orderings.n_reused}
        if self.n_superlu_factors:
            counters['pivot_threshold'] = self.pivot_threshold   # the setting's (repeats: a stricter one after a check)
        if self.n_superlu_repeats or self.n_superlu_refined:
            counters.update(superlu_repeats=self.n_superlu_repeats, superlu_refined_factors=self.n_superlu_refined)
        if self.fallback_back_end is not None:   # an 'auto' cuDSS / PARDISO / MUMPS runtime: whether it fell back (B1b)
            counters['auto_fallbacks'] = self.n_auto_fallbacks
        if self.auto_decided_unknowns is not None:   # a cpu 'auto' decided by its first operator size
            counters['auto_decided_unknowns'] = self.auto_decided_unknowns
        if self._back_end in CUDSS_BACK_ENDS or self.fallen_from in CUDSS_BACK_ENDS:
            counters.update(cudss_plans=self.n_cudss_plans, cudss_reused_orderings=self.n_cudss_reused_orderings,
                            cudss_plan_seconds=self.total_cudss_plan_seconds,
                            cudss_factor_device_bytes=self.cudss_device_bytes,
                            cudss_permanent_bytes=self.cudss_permanent_bytes, cudss_peak_bytes=self.cudss_peak_bytes,
                            cudss_lu_entries=self.cudss_lu_entries,
                            cudss_refinement_steps=self.cudss_refinement_steps,
                            cudss_single_residual=self.cudss_single_residual,
                            cudss_symmetric_factors=self.n_cudss_symmetric,
                            cudss_double_fallbacks=self.n_cudss_double_fallbacks)
        if self._back_end in HOST_DIRECT_BACK_ENDS or self.fallen_from in HOST_DIRECT_BACK_ENDS:
            counters.update(host_direct_analyses=self.n_host_direct_analyses,
                            host_direct_reused_analyses=self.n_host_direct_reused_analyses,
                            host_direct_peak_bytes=self.host_direct_peak_bytes,
                            host_direct_lu_entries=self.host_direct_lu_entries,
                            host_direct_symmetric_factors=self.n_host_direct_symmetric,
                            host_direct_refinement_steps=self.host_direct_refinement_steps,
                            host_direct_single_residual=self.host_direct_single_residual,
                            host_direct_double_fallbacks=self.n_host_direct_double_fallbacks,
                            host_direct_threads=self.host_direct_threads,
                            host_direct_factor_flops=self.host_direct_factor_flops)
        return counters
