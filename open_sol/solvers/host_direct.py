"""Host multicore sparse direct factors by MUMPS (python-mumps) and MKL PARDISO (pydiso): back ends mumps / pardiso (+
_mixed) of sparse_direct and arpack_shift_invert. The wrappers are imported inside functions only (open_sol imports
and runs without them; 'auto' picks automatic_library() for large cpu operators: sparse_direct header); numpy and the
cudss_factor helpers at module level, so the names and helpers here are GUI-thread safe."""
# HostDirectFactorization is a sparse_direct.Factorization / CudssFactorization stand-in (solve / solve_host,
# transposed solves, recyclable GMRES re-solves, inertia, refactorize with the analysis reused, release). It factors
# E = R S R, S = D A (D the caller's symmetrizer, else S = A), R = |diag S|^-1/2 (or the caller's row_scale), entry
# by entry on the canonical CSR, as CudssFactorization does: LDL^T of a (complex) symmetric E (complex symmetric, not
# Hermitian) once relative_asymmetry passes SYMMETRY_TOLERANCE, else LU; PARDISO factors a real positive_definite
# request by Cholesky (matrix type 2; a failed one: LDL^T, sticky), MUMPS always by LDL^T (python-mumps exposes no
# SYM=1). Solves map back: A x = b as x = R E^-1 R (D) b; A^T x = b as x = R E^-T R b (no symmetrizer; E^T = E for a
# symmetric kind) or x = D R E^-T R b (symmetrizer: A^T = S^T D^-1). Both libraries solve A^T natively (MUMPS ICNTL(9),
# PARDISO iparm[11] = 2: transposed, not conjugated).
# Probe after every factorisation (seeded normal rhs of E, complex unless real): relative residual <= ACCEPT_RESIDUAL
# or normwise backward error <= BACKWARD_ERROR_TOLERANCE (cudss_factor gates). A double factor that misses switches
# to float64 GMRES-IR on its own factor (cudss_factor.gmres_refine, every later solve too; refinement_steps = the
# probe's iterations); still missing: released, HostDirectAccuracyError. The libraries' own iterative refinement
# (MUMPS ICNTL(10), PARDISO iparm[7]) is not used. PARDISO perturbs tiny pivots silently (1e-13 unsymmetric, 1e-8
# symmetric): only the probe catches them, so a singular operator usually surfaces as HostDirectAccuracyError there.
# precision 'mixed' (back ends *_mixed): float32 / complex64 factor of E, float64 E kept for residuals; a solve without
# a step count refines by gmres_refine to solve_backward_error (MIXED_SOLVE_BACKWARD_ERROR), an int takes that many
# plain steps (the eigen polish); each low-precision solve scales its rhs to unit norm. The mixed probe uses the stall
# test and the mixed gates; a miss refactors in double (sticky: factor_precision 'double', last_double_fallback,
# mixed_rejection). Remembered rejections per pattern (cuDSS H4) are not implemented.
# Memory: after the analysis what the library says it still allocates (MUMPS INFOG(17) MB, an upper figure: its analysis
# is in it; PARDISO iparm[16] KiB: iparm[15], what the analysis keeps, is allocated by then and missing from the
# available RAM already, iparm[14] is a peak that has passed) above HOST_FRACTION of
# core.host_memory.available_bytes() is HostDirectMemoryError (no check when that is unknown), or a warning with
# memory_check 'warning' (core.memory_guard). The factor lives in library memory outside numpy: holders release() it
# before replacing it.
# Refactorize: the same canonical pattern (indptr, indices) and kind refactors numerically on the kept analysis.
# Kept analyses (host_analyses_kept, entered by run_study): inside the block release() parks the library factor
# (analysis + factor memory) instead of freeing it, and a new analysis of another HostDirectFactorization adopts a
# parked one of the same library, kind, real, factor dtype and canonical pattern (compared entry by entry; pydiso
# checks only the nnz): numeric factorisation only, counted as a reused analysis. A miss releases every parked one
# before it analyses (a changed mesh never holds a stale factor beside the new one), at most KEPT_ANALYSES are parked
# (oldest released first), and the block's end releases the rest. A failed factorisation never parks. Adoption skips
# the memory guard (the bytes are held already); parked bytes are no estimate item (the adopting build's own factor
# item is that memory; until then the available RAM shows them as used: kept_analysis_bytes).
# PARDISO thread rule: a handle whose solve ran on one thread (_PARDISO_SERIAL_SOLVE_LU_ENTRIES) is never refactorised
# (phase 22 after such a phase 33 gave residuals ~1e20 - 1e125 and access violations on oneMKL; factors that solved on
# all threads refactor fine): it is neither reused nor parked, and a factor refactorising in place analyses anew once
# with keep_threads (all phases on the library thread count), so its later refactors reuse that analysis.
# Value refreshes (refactorize_values, the sparse_direct.HostPencil route of frequency sweeps): values of a canonical
# pattern the caller never modifies in place, matched by identity first (no canonicalising copy, no array compare);
# the per-entry rows and diagonal positions are kept per pattern, ||E|| is lazy (built only when a residual misses
# ACCEPT_RESIDUAL), and with defer_check a double factor on the kept analysis whose last probe passed unrefined skips
# its probe: the next solve is the check (a miss: GMRES-IR and solve again, a second miss releases and raises), so
# probe_residual / refinement_steps lag one factor (as cuDSS R3). Mixed factors always probe.
# PARDISO values: when pydiso's private arrays match the analysed pattern (checked once per analysis) a factorisation
# writes the kept values straight into the handle (`_data`, then `_factor`), skipping pydiso's refactor (sp.triu of a
# symmetric type, sort, sum_duplicates per call); otherwise the public refactor.
# Threads: library defaults (MUMPS: OMP_NUM_THREADS / BLAS; PARDISO: MKL_NUM_THREADS); both wrappers release the GIL
# in their library calls (python-mumps 0.0.6, pydiso 0.3.1), which are uninterruptible like SuperLU.
# PARDISO beside an OpenBLAS numpy / scipy (pip wheels, conda-forge defaults): two thread pools that both spin after a
# call, so MKL calls alternating with threaded BLAS calls (norms, Gram-Schmidt, ARPACK) oversubscribe the cores
# (measured, 4 cores: PARDISO solves 4 - 10 x slower, an ARPACK shift-invert run 5 - 25 x). quiet_openblas holds the
# OpenBLAS pools at one thread (threadpoolctl, optional: nothing without it) for the duration of every PARDISO
# factorisation / solve of a HostDirectFactorization, and consumers iterating around such a factor wrap their loop
# in it (arpack_shift_invert's ARPACK runs); MKL's own pool is never touched, MUMPS never limited (its BLAS may be
# that OpenBLAS).
# Digits: repeated runs give the same ones on any number of threads. MUMPS orders by METIS, else PORD, else AMF (its own
# choice may be the threaded SCOTCH, another order in every run) and solves without its tree threads (ICNTL(48));
# PARDISO runs with MKL_CBWR=AUTO unless the user set it.
# No automatic fallback: an explicit host node raises (HOST_DIRECT_REFUSALS).
# Library calls live only in the adapter section at the end (_MumpsFactor, _PardisoFactor): PARDISO run against
# pydiso 0.3.1 / oneMKL 2026.2, MUMPS against python-mumps 0.0.6 / MUMPS 5.8.2 (conda-forge, sequential MPI).
import contextlib
import ctypes
import functools
import importlib.metadata
import importlib.util
import math
import os
import platform
import sys
import time

import numpy as np

from ..core.memory_shortage import MemoryRefusedError, host_shortage
from .cudss_factor import (ACCEPT_RESIDUAL, BACKWARD_ERROR_TOLERANCE, GMRES_RESTART, MIXED_SOLVE_BACKWARD_ERROR,
                           MIXED_SOLVE_TOLERANCE, SYMMETRY_TOLERANCE, ProbedFactor, _FactorRejected, _figure,
                           canonical_csr, csr_rows, gmres_refine, relative_asymmetry, reusable)

HOST_DIRECT_BACK_ENDS = ('mumps', 'mumps_mixed', 'pardiso', 'pardiso_mixed')   # the one list (sparse_direct back_end)
HOST_DIRECT_FACTORIZATIONS = HOST_DIRECT_BACK_ENDS                           # arpack_shift_invert factorization values
HOST_DIRECT_DOUBLE_BACK_ENDS = tuple(name for name in HOST_DIRECT_BACK_ENDS if not name.endswith('_mixed'))
HOST_DIRECT_MIXED_BACK_ENDS = tuple(name for name in HOST_DIRECT_BACK_ENDS if name.endswith('_mixed'))
HOST_DIRECT_LIBRARIES = ('mumps', 'pardiso')            # factor.back_end values
LIBRARY_LABELS = {'mumps': 'MUMPS', 'pardiso': 'PARDISO'}
AUTOMATIC_LIBRARIES = ('pardiso', 'mumps')   # what 'auto' takes for a large cpu operator: the first one installed
WRAPPERS = {'mumps': ('mumps', 'python-mumps'), 'pardiso': ('pydiso.mkl_solver', 'pydiso')}   # (module, distribution)
HOST_FRACTION = 0.8   # largest share of the available RAM the library's own estimate may claim (as cuDSS DEVICE_FRACTION)
# Factor bytes against SuperLU's (core.memory_estimate books SuperLU's L + U: a value and an int32 row per entry).
# PARDISO and MUMPS store whole supernodes: the values of L (one triangle of a symmetric kind; L and U of an LU) and one
# row list per supernode, so an entry costs its value alone. The same number of entries is taken as SuperLU's.
SUPERLU_INDEX_BYTES = 4       # of every SuperLU entry
# What PARDISO keeps beside the values of L, read off its analysis counters (iparm[15], iparm[16]; oneMKL 2026.2) on
# patterns whose factor is known in closed form (diagonal, dense blocks, bands, a dense matrix; the four value types):
# a copy of the values it factorises and 6 work values per row in iparm[16]; in iparm[15], permanent, bytes per stored
# entry of the matrix given and per row (each row counted as a supernode of its own, its largest cost). The row lists
# of L come on top (up to ~100 bytes per row in 3D, not booked)
PARDISO_WORK_VALUES = 6
PARDISO_SYMMETRIC_BYTES = (28, 172)     # LDL^T / Cholesky: (per stored entry of the triangle, per row)
PARDISO_GENERAL_BYTES = (32, 226)       # LU: (per stored entry, per row)
# The same of MUMPS (5.8.2), read off INFOG(22) less the values of its factors and fronts (INFOG(3)) on a diagonal and
# on dense blocks of 10 and 100 rows, real and complex, LDL^T and LU: its copy of each stored entry (value + int32) and,
# per row, 260 bytes where every row is a supernode of its own (its largest cost, as above; 70 with 10 rows and more)
MUMPS_BYTES = (4, 260)        # beside the copied value: (per stored entry, per row)
# MUMPS (multifrontal) holds the fronts still waiting for their parent beside the factors: MUMPS_STACK of the factor
# entries for the nested dissection of a cube (front_stack_share), and allocates ICNTL(14) = 20 % more than it counted
# (the default of its users' guide)
MUMPS_RELAXATION = 1.2
MEGABYTE = 2 ** 20            # MUMPS reports memory in MB (read as MiB: at most 5 % high, the guard's safe side)
_KIND_TEXTS = {'general': 'LU', 'symmetric': 'LDL^T', 'spd': 'Cholesky'}
_PARDISO_MACHINES = ('x86_64', 'amd64')
_SUPERLU_NAMES = (None, 'auto', 'superlu', 'scipy_splu')
_TO_SUPERLU = "use host SuperLU instead (sparse_direct back_end 'scipy_splu', eigen solver factorization 'superlu')"


class HostDirectSingularError(RuntimeError):
    """A MUMPS / PARDISO factorisation that failed with a zero pivot (MUMPS INFO(1) -10 / -6, PARDISO error -4 / -7)."""


class HostDirectAccuracyError(RuntimeError):
    """MUMPS / PARDISO solves that miss the probe accuracy after float64 refinement (perturbed pivots, an
    ill-conditioned or singular operator)."""


class HostDirectMemoryError(MemoryRefusedError):
    """A MUMPS / PARDISO factorisation refused or failed for memory: its own estimate after the analysis over
    HOST_FRACTION of the available RAM, or an allocation failure of the library."""


class NonFiniteOperatorError(RuntimeError):
    """A direct solver whose factorisation or check failed because its matrix holds NaN or infinite values: a fault of
    the model's data or of the assembly, which no other back end cures (no fall_back)."""


def non_finite_error(values, rows, names=None):
    """NonFiniteOperatorError when the stored matrix values (their rows beside them; names: the caller's number of each
    row) hold NaN or inf, else None. One pass over the values: asked only once a factorisation has failed."""
    bad = np.flatnonzero(~np.isfinite(values))
    if not bad.size:
        return None
    bad_rows = np.asarray(rows)[bad]
    bad_rows = np.unique(bad_rows if names is None else np.asarray(names)[bad_rows])
    kind = 'NaN' if np.isnan(np.asarray(values)[bad]).all() else 'NaN or infinite'
    return NonFiniteOperatorError(
        f'the matrix of the linear system holds {bad.size:,} {kind} value{"s" if bad.size > 1 else ""} in '
        f'{bad_rows.size:,} of its rows, the first in row {int(bad_rows[0]):,} (counted from 0): a material value, a '
        'coefficient or a field it is built from is not a finite number')


HOST_DIRECT_REFUSALS = (HostDirectSingularError, HostDirectAccuracyError, HostDirectMemoryError, NonFiniteOperatorError)

# equilibration E = R S R of every (re)factorisation (next-gains N6): a numba row loop writing the scaled values into
# the new array from this many stored entries when numba is already imported (below, or else: the numpy gathers; heat
# 2D, 3.2e6 entries: importing numba + loading the cached twin ~1 s against ~30 ms of numpy gathers)
HOST_SCALE_MIN_ENTRIES = 200_000


def _scale_host(out, values, indptr, indices, row_factor, row_scale) -> None:
    """out[k] = values[k] x row_factor[row] x row_scale[column] by numpy gathers."""
    np.multiply(values, np.repeat(row_factor, np.diff(indptr)), out=out)
    out *= row_scale[indices]


def _scale_numba(numba):
    @numba.njit(parallel=True, cache=True)
    def scale(out, values, indptr, indices, row_factor, row_scale):
        for prange_row in numba.prange(indptr.size - 1):
            row = np.int64(prange_row)
            factor = row_factor[row]
            for position in range(indptr[row], indptr[row + 1]):   # rounded as _scale_host: numba may be loaded or not
                out[position] = values[position] * factor
                out[position] = out[position] * row_scale[indices[position]]
    return scale


def scaled_values(values, indptr, indices, row_scale, symmetrizer, value_dtype, numba=None) -> np.ndarray:
    """New value_dtype array of values x symmetrizer[row] x row_scale[row] x row_scale[column] on the CSR pattern
    (symmetrizer None: 1). numba None: the numba row loop from HOST_SCALE_MIN_ENTRIES once numba is imported
    (core.kernels.host_twin; never imports it), True / False: forced."""
    from ..core.kernels import host_twin
    scale = host_twin('solvers.host_scale', _scale_host, _scale_numba)
    values = np.asarray(values).reshape(-1)
    if numba and scale.host_kind != 'numba':
        raise RuntimeError('host_direct.scaled_values(numba=True): the numba scaling is not available')
    if numba is None:
        numba = values.size >= HOST_SCALE_MIN_ENTRIES and 'numba' in sys.modules
    if not numba:
        scale = scale.cpu
    out = np.empty(values.size, dtype=value_dtype)
    scale(out, values.astype(value_dtype, copy=False), indptr, indices,
          row_scale if symmetrizer is None else symmetrizer * row_scale, row_scale)
    return out


def library_of(name) -> str:
    """Library ('mumps' / 'pardiso') of a host direct back end or factorization name ('mumps_mixed' -> 'mumps');
    ValueError for any other name."""
    library = name[:-len('_mixed')] if isinstance(name, str) and name.endswith('_mixed') else name
    if library not in HOST_DIRECT_LIBRARIES:
        raise ValueError(f"not a host direct back end: {name!r} (one of {', '.join(HOST_DIRECT_BACK_ENDS)})")
    return library


def host_direct_precision(name) -> str:
    """'mixed' for a *_mixed host direct name, else 'double'."""
    return 'mixed' if isinstance(name, str) and name.endswith('_mixed') else 'double'


def double_of(name):
    """The double-precision name of a host *_mixed name ('pardiso_mixed' -> 'pardiso'); any other name unchanged."""
    return name[:-len('_mixed')] if name in HOST_DIRECT_MIXED_BACK_ENDS else name


def is_host_direct_factor(factor) -> bool:
    """True for a HostDirectFactorization (its back_end is a library name of HOST_DIRECT_LIBRARIES)."""
    return getattr(factor, 'back_end', None) in HOST_DIRECT_LIBRARIES


def library_solve_text(factor) -> str:
    """Log text of the library's own solve work of a HostDirectFactorization (PARDISO: _PardisoFactor.solve_text);
    '' for MUMPS, a released factor or any other factor."""
    library = getattr(factor, '_library', None)
    solve_text = getattr(library, 'solve_text', None)
    return solve_text() if callable(solve_text) else ''


def _is_host_name(name) -> bool:
    return name in HOST_DIRECT_BACK_ENDS or name in HOST_DIRECT_LIBRARIES


def _distribution_installed(names) -> bool:
    """True when one of these distribution names has installed metadata (nothing imported)."""
    for name in names:
        try:
            importlib.metadata.distribution(name)
            return True
        except Exception:   # not installed (PackageNotFoundError) or unreadable metadata: not counted as installed
            continue
    return False


@functools.lru_cache(maxsize=None)
def host_direct_available(name) -> bool:
    """True when the wrapper of a host direct back end / library name is installed (find_spec and distribution
    metadata only, nothing imported: GUI-thread safe): MUMPS = module 'mumps' of the distribution python-mumps (PyMUMPS
    installs another 'mumps'), PARDISO = pydiso on an x86-64 machine. False for any other name."""
    if not _is_host_name(name):
        return False
    library = library_of(name)
    try:
        if library == 'mumps':
            return (importlib.util.find_spec('mumps') is not None
                    and _distribution_installed(('python-mumps', 'python_mumps')))
        return (importlib.util.find_spec('pydiso') is not None
                and platform.machine().lower() in _PARDISO_MACHINES)
    except (ImportError, ValueError):
        return False


def automatic_library() -> str:
    """The host library a cpu 'auto' takes for a large operator (sparse_direct, arpack_shift_invert): PARDISO where it
    is installed, else MUMPS; '' without either (SuperLU then). GUI-thread safe."""
    return next((library for library in AUTOMATIC_LIBRARIES if host_direct_available(library)), '')


# How many times faster MUMPS must be than SuperLU on the machine profile's grid curves to be even on element meshes
# (1.3e4 .. 6.5e4 rows: 2.3 - 5.5 x on 7-point grids, 1.2 - 2 x on quadratic tetrahedra of as many rows)
_GRID_OVER_ELEMENTS = 2.0
# 3D rows from which a MUMPS on the reference BLAS is taken unmeasured: it factorises 3 - 6 x slower, SuperLU on scipy's
# own BLAS does not, so that it took 1 - 1.9 x SuperLU's time from 8e3 to 1.1e5 rows (one thread, tetrahedra). From here
# on its smaller factor counts, as in 2D
SLOW_BLAS_MIN_UNKNOWNS = 100_000


def automatic_takes_library(n_unknowns, limit, dimensions=2) -> bool:
    """Whether an 'auto' of the cpu backend takes automatic_library() for an operator of n_unknowns rows in `dimensions`
    whose caller's `limit` (SuperLU below; None: always) holds for a fast BLAS. A MUMPS on the reference BLAS
    (slow_mumps_blas) starts later in 3D: slow_blas_min_unknowns. The one rule of the runtimes, the estimates and the
    validation."""
    if limit is None or int(n_unknowns) < limit or not automatic_library():
        return False
    if dimensions != 3 or int(n_unknowns) >= SLOW_BLAS_MIN_UNKNOWNS or automatic_library() != 'mumps':
        return True
    if not slow_mumps_blas() or int(n_unknowns) >= max(slow_blas_min_unknowns(), limit):
        return True
    _libraries_used.add('avoided mumps')
    return False


@functools.lru_cache(maxsize=None)
def slow_blas_min_unknowns() -> int:
    """3D rows from which a MUMPS on the reference BLAS is worth it: from the cpu machine profile's grid curves, where
    they are current, else SLOW_BLAS_MIN_UNKNOWNS (also the largest answer). Asked once per process, so that a profile
    written meanwhile changes nothing."""
    from ..core.time_profile import load_profile
    profile, _ = load_profile('cpu')
    names = ('host_lu_3d', 'host_solve_3d', 'mumps_analysis_3d', 'mumps_solve_3d')
    if profile is None or not all(profile.has(name) for name in names):
        return SLOW_BLAS_MIN_UNKNOWNS
    smallest = SLOW_BLAS_MIN_UNKNOWNS
    for size in range(SLOW_BLAS_MIN_UNKNOWNS, 1000, -1000):
        superlu, superlu_solve, mumps, mumps_solve = (profile.seconds(name, size) for name in names)
        if superlu + superlu_solve < _GRID_OVER_ELEMENTS * (mumps + mumps_solve):
            break
        smallest = size
    return smallest


class _SymbolInfo(ctypes.Structure):
    """Dl_info of dladdr."""
    _fields_ = [('file', ctypes.c_char_p), ('base', ctypes.c_void_p), ('name', ctypes.c_char_p),
                ('address', ctypes.c_void_p)]


# what an optimised BLAS shows: a symbol of its own, or its path (Apple's libBLAS.dylib)
_FAST_BLAS_SYMBOLS = ('openblas_get_config', 'openblas_get_config64_', 'mkl_get_max_threads', 'MKL_Get_Max_Threads',
                      'bli_info_get_version_str', 'armplversion', 'nvpl_blas_get_version', 'flexiblas_get_version',
                      'ATL_buildinfo')
_FAST_BLAS_PATHS = ('accelerate', 'veclib', 'atlas', 'openblas', 'mkl', 'blis', 'flexiblas')


@functools.lru_cache(maxsize=None)
def mumps_blas_file() -> str:
    """File of the library whose dgemm the installed MUMPS calls (imports mumps): the dynamic linker's answer for the
    process (a preloaded BLAS comes first), then for python-mumps' extension and what it depends on. '' without MUMPS or
    where the system does not tell (Windows)."""
    if not host_direct_available('mumps'):
        return ''
    try:
        import mumps
        extension = ctypes.CDLL(sys.modules[mumps.__name__ + '._mumps'].__file__)
        process, found = ctypes.CDLL(None), _SymbolInfo()
        dladdr = process.dladdr
        dladdr.argtypes, dladdr.restype = (ctypes.c_void_p, ctypes.POINTER(_SymbolInfo)), ctypes.c_int
        address = ctypes.cast((process if hasattr(process, 'dgemm_') else extension).dgemm_, ctypes.c_void_p)
        return os.path.realpath(os.fsdecode(found.file)) if dladdr(address, ctypes.byref(found)) and found.file else ''
    except (ImportError, KeyError, OSError, AttributeError, TypeError):
        return ''


@functools.lru_cache(maxsize=None)
def slow_mumps_blas() -> str:
    """File of the reference BLAS (netlib's libblas) under the installed MUMPS, which then factorises 3 - 6 x slower and
    gains nothing from more threads; '' with an optimised BLAS, one it does not know, or without MUMPS."""
    file = mumps_blas_file()
    if not os.path.basename(file).lower().startswith(('libblas', 'librefblas')):
        return ''
    if any(name in file.lower() for name in _FAST_BLAS_PATHS):
        return ''
    library = ctypes.CDLL(file)
    return '' if any(hasattr(library, name) for name in _FAST_BLAS_SYMBOLS) else file


def slow_blas_text() -> str:
    """What slow_mumps_blas means for the user, with the remedy; '' without one."""
    file = slow_mumps_blas()
    if not file:
        return ''
    debian = file.startswith('/usr/lib/') and os.path.exists('/etc/debian_version')
    remedy = ('sudo apt-get install libopenblas0-pthread (nothing to rebuild: the system then links MUMPS to OpenBLAS)'
              if debian else 'link MUMPS to an optimised BLAS such as OpenBLAS')
    return (f'MUMPS runs on the slow reference BLAS ({file}): its factorisations take 3 to 6 times longer and more '
            f'processor cores do not help. Remedy: {remedy}; INSTALL.md 7b')


def host_library_remedy() -> str:
    """The multicore host library of this machine for a text on a SuperLU factor that is too large: the one installed
    (automatic_library), else the one to install, with its command (PARDISO where pydiso has builds: Linux and Windows
    on x86-64; MUMPS elsewhere)."""
    library = automatic_library()
    install = ''
    if not library:
        machine = platform.machine().lower() in _PARDISO_MACHINES
        library = 'pardiso' if machine and sys.platform.startswith(('linux', 'win')) else 'mumps'
        # pip has pydiso from Python 3.12 on (install_hint) and python-mumps as source only
        command = ('pip install' if library == 'pardiso' and sys.version_info >= (3, 12)
                   else 'conda install -c conda-forge')
        install = (f'; to install: {command} {WRAPPERS[library][1]}, Automatic then picks it for most large models')
    return (f"{LIBRARY_LABELS[library]} ('{library}' in the solver node; several processor cores, usually less memory "
            f'than SuperLU{install})')


def install_hint(name) -> str:
    """How to install the wrapper of a host direct back end / library name."""
    if library_of(name) == 'mumps':
        return 'conda install -c conda-forge python-mumps (pip install python-mumps builds against an installed MUMPS)'
    if sys.version_info < (3, 12):   # no pydiso wheel: pip would try to build 0.2.0 from source
        return ('conda install -c conda-forge pydiso (the older 0.2.0; pip has no pydiso for Python 3.11), or make a new '
                'environment with Python 3.12 (INSTALL.md step 1); x86-64 only')
    return ('pip install pydiso (Linux / Windows x86-64 wheels, pulls MKL) or conda install -c conda-forge pydiso; '
            'x86-64 only')


def missing_text(name) -> str:
    """Validation / runtime text of a host direct back end or factorization name whose wrapper is not available
    (neutral: serves the sparse_direct back_end and the arpack_shift_invert factorization setting alike)."""
    library = library_of(name)
    distribution = WRAPPERS[library][1]
    if library == 'pardiso' and platform.machine().lower() not in _PARDISO_MACHINES:
        return (f"'{name}' needs {distribution} (Intel MKL PARDISO), which runs on x86-64 processors only (this "
                f"machine: {platform.machine() or 'unknown'}); use MUMPS ('mumps') or host SuperLU instead")
    return f"'{name}' needs {distribution}, which is not installed: {install_hint(name)}"


def missing_package(name) -> str:
    """Distribution of a host direct back end / factorization name's wrapper ('python-mumps', 'pydiso'): the
    `Issue.missing_package` of its missing_text issues."""
    return WRAPPERS[library_of(name)][1]


def factor_label(name) -> str:
    """Library label of a back end / factorization name for texts: 'MUMPS' / 'PARDISO' (host direct names), 'cuDSS'
    (sparse_direct.CUDSS_BACK_ENDS), 'cuSOLVER QR' (cusolver_qr), else 'SuperLU' (superlu, scipy_splu, auto, None)."""
    from .sparse_direct import CUDSS_BACK_ENDS   # sparse_direct imports this module at module level
    if _is_host_name(name):
        return LIBRARY_LABELS[library_of(name)]
    if name in CUDSS_BACK_ENDS:
        return 'cuDSS'
    if name == 'cusolver_qr':
        return 'cuSOLVER QR'
    return 'SuperLU'


@functools.lru_cache(maxsize=None)
def front_stack_share(cube=64) -> float:
    """Largest front stack of a multifrontal LDL^T over its factor entries for the nested dissection of a cube of
    cube^3 unknowns cut in halves along its longest side (all six faces of every inner box border: the count of
    core.factor_count.box_dissection_entries): a front holds its separator and border, S + B, and is assembled while the
    border blocks of both halves wait; the second half runs while the first one's block waits."""
    @functools.lru_cache(maxsize=None)
    def box(sides, faces):   # faces: how many of the two faces normal to each side are borders
        sides, faces = zip(*sorted(zip(sides, faces), reverse=True))
        nodes = sides[0] * sides[1] * sides[2]
        border = sum(faces[k] * nodes / sides[k] for k in range(3))
        waiting = border * border / 2.0
        if sides[0] <= 2:
            return nodes * nodes / 2.0 + nodes * border, (nodes + border) ** 2 / 2.0, waiting
        cut = sides[1] * sides[2]
        halves = []
        for kept in range(2):       # one half keeps the outer border face, if there is one
            outer = 1 if faces[0] > kept else 0
            halves.append(box(((sides[0] - 1) / 2.0,) + sides[1:], (1 + outer,) + faces[1:]))
        (first, first_peak, first_waits), (second, second_peak, second_waits) = halves
        entries = first + second + cut * cut / 2.0 + cut * border
        front = (cut + border) ** 2 / 2.0
        return entries, max(first_peak, first_waits + second_peak, first_waits + second_waits + front), waiting
    entries, peak, _ = box((float(cube),) * 3, (0, 0, 0))
    return peak / entries


def sized_direct(direct, n_unknowns, dimensions=2):
    """`direct` of an estimator (definition_helpers.linear_solver_direct) for an operator of n_unknowns rows in
    `dimensions`: its 'auto', the undecided choice of the cpu backend, as the run decides it
    (sparse_direct.expected_back_end); any other value as it is."""
    if direct != 'auto':
        return direct
    from .sparse_direct import expected_back_end   # sparse_direct imports this module at module level
    return expected_back_end('auto', 'cpu', int(n_unknowns), dimensions)


def _host_scale(symmetric, complex_values, mixed, library='pardiso') -> float:
    """Bytes of the values of a host direct factor over the SuperLU bytes of the same L + U."""
    value_bytes = 16.0 if complex_values else 8.0
    scale = (0.5 if symmetric else 1.0) * (value_bytes / (2.0 if mixed else 1.0)) / (value_bytes + SUPERLU_INDEX_BYTES)
    if library == 'mumps':
        scale *= (1.0 + front_stack_share()) * MUMPS_RELAXATION
    return scale


def superlu_bytes_scale(name, symmetric=False, complex_values=True) -> float:
    """Factor over the booked SuperLU bytes for the back end / factorization `name` (estimators booking SuperLU items
    multiply by it): 1.0 for SuperLU names (and every non-host name), else the values of the same factor in the
    library's storage (one triangle for symmetric, half the value for mixed; MUMPS: its fronts and relaxation too).
    What the library keeps beside its values is in solver_host_bytes: book both."""
    if not _is_host_name(name):
        return 1.0
    return _host_scale(symmetric, complex_values, host_direct_precision(name) == 'mixed', library_of(name))


def factor_host_bytes(n_unknowns, dimensions=2, complex_values=True, symmetric=False, mixed=False,
                      counted_triangle_entries=None, library='pardiso') -> int:
    """Host bytes of the values of a factor of `library` (any host direct name; MUMPS: its fronts and relaxation too):
    counted_triangle_entries of one factor triangle, by default those of a scalar +-1 cell operator on a square / cube
    of n_unknowns cells (core.factor_count.grid_factor_entries); solver_host_bytes comes on top."""
    from ..core import memory_estimate
    n_unknowns = int(n_unknowns)
    if counted_triangle_entries is None:
        from ..core.factor_count import grid_factor_entries
        counted_triangle_entries = grid_factor_entries(n_unknowns, dimensions)
    superlu = memory_estimate.host_counted_lu_bytes(counted_triangle_entries, n_unknowns)
    if not complex_values:
        superlu = superlu * memory_estimate.FLOAT64_CSR_ENTRY_BYTES / memory_estimate.COMPLEX128_CSR_ENTRY_BYTES
    return int(superlu * _host_scale(symmetric, complex_values, mixed, library_of(library)))


def solver_host_bytes(n_unknowns, entries, complex_values=True, mixed=False, symmetric=False,
                      library='pardiso') -> int:
    """Host bytes a HostDirectFactorization on `library` (any host direct name) keeps beside the library factor for
    `entries` stored operator entries: the float64 / complex128 E (value + int32 index per entry, indptr; probes,
    residuals, refinement), its int64 row per entry kept per pattern, the row scale, the copy of the matrix the wrapper
    hands to the library (MUMPS: COO of one triangle for symmetric kinds; PARDISO: the upper triangle, or E itself in
    double, + the int64 take of the values written into its handle), mixed: the factor-dtype CSR and the GMRES vectors
    of one solve; and what the library stores beside the values of its factor (PARDISO_*, MUMPS_BYTES: value copy, work
    vectors, index arrays)."""
    n_unknowns, entries = int(n_unknowns), int(entries)
    value_bytes = 16 if complex_values else 8
    factor_value_bytes = value_bytes // 2 if mixed else value_bytes
    stored = (entries + n_unknowns) // 2 if symmetric else entries
    kept = (value_bytes + 4 + 8) * entries + 4 * (n_unknowns + 1) + 8 * n_unknowns
    library_copy = (factor_value_bytes + 8 + (8 if symmetric else 0)) * stored
    if library_of(library) == 'mumps':
        entry_bytes, row_bytes = MUMPS_BYTES
    else:
        entry_bytes, row_bytes = PARDISO_SYMMETRIC_BYTES if symmetric else PARDISO_GENERAL_BYTES
        row_bytes += PARDISO_WORK_VALUES * factor_value_bytes
    library_copy += (factor_value_bytes + entry_bytes) * stored + row_bytes * n_unknowns
    if mixed:
        kept += (factor_value_bytes + 4) * entries + 4 * (n_unknowns + 1)
        kept += (2 * GMRES_RESTART + 10) * value_bytes * n_unknowns
    return int(kept + library_copy)


_OPENBLAS_POOLS = {}   # 'pools': threadpoolctl controller of the loaded OpenBLAS pools, None without any; 'marker'
# scipy extension modules that load scipy's own OpenBLAS (lazily, on their first import): a refresh looks the pools up
# again only when one of them appeared since the last lookup (a ThreadpoolController walks every loaded library: 4.5 ms
# per factorisation in the drift_diffusion PARDISO profile); a new lazily loaded scipy BLAS user joins this list
_SCIPY_BLAS_MODULES = ('scipy.linalg._fblas', 'scipy.linalg._flapack', 'scipy.sparse.linalg._eigen.arpack._arpack',
                       'scipy.sparse.linalg._dsolve._superlu', 'scipy.sparse.linalg._isolve._iterative')


def _blas_marker() -> tuple:
    return tuple(name in sys.modules for name in _SCIPY_BLAS_MODULES)


def _openblas_pools(refresh=False):
    """threadpoolctl controller of the OpenBLAS thread pools loaded in this process (numpy's, scipy's), None when
    there is none (numpy on MKL) or threadpoolctl is not installed; looked up on first use and, with refresh, again
    when a scipy BLAS module was imported since (_SCIPY_BLAS_MODULES)."""
    marker = _blas_marker()
    if 'pools' not in _OPENBLAS_POOLS or (refresh and marker != _OPENBLAS_POOLS.get('marker')):
        _OPENBLAS_POOLS['marker'] = marker
        pools = None
        try:
            import threadpoolctl
            found = threadpoolctl.ThreadpoolController().select(internal_api='openblas')
            if found.lib_controllers:
                pools = found
        except Exception:   # not installed, or a library it cannot read: no limit
            pools = None
        _OPENBLAS_POOLS['pools'] = pools
    return _OPENBLAS_POOLS['pools']


@contextlib.contextmanager
def quiet_openblas(name, refresh=False):
    """Context holding the OpenBLAS thread pools of numpy / scipy at one thread (restored on exit) around work on a
    PARDISO factor (`name`: a back end, factorization or library name; module header "Threads"); yields the number of
    pools held: 0, and nothing changes, for any other name, without threadpoolctl or without a loaded OpenBLAS. Nests.
    Process-wide while it lasts: only vector-sized BLAS work (norms, Krylov bases) belongs inside."""
    pools = _openblas_pools(refresh) if _is_host_name(name) and library_of(name) == 'pardiso' else None
    if pools is None:
        yield 0
        return
    with pools.limit(limits=1):
        yield len(pools.lib_controllers)


_BLAS_POOLS = {}   # limited_blas_threads: 'pools' = threadpoolctl controller of every loaded BLAS pool (None: none), 'marker'


@contextlib.contextmanager
def limited_blas_threads(threads):
    """Context holding every loaded BLAS pool (MKL, OpenBLAS; threadpoolctl) at `threads` threads, restored on exit
    (every host SuperLU: sparse_direct.SUPERLU_BLAS_THREADS; arpack_shift_invert.host_blas_limit, E6); nothing for
    threads <= 0 or without threadpoolctl. Looked up again only
    when a scipy BLAS module was imported since (_SCIPY_BLAS_MODULES). Process-wide while held."""
    if int(threads) <= 0:
        yield
        return
    marker = _blas_marker()
    if 'pools' not in _BLAS_POOLS or marker != _BLAS_POOLS.get('marker'):
        _BLAS_POOLS['marker'] = marker
        pools = None
        try:
            import threadpoolctl
            found = threadpoolctl.ThreadpoolController().select(user_api='blas')
            if found.lib_controllers:
                pools = found
        except Exception:   # not installed, or a library it cannot read: no limit
            pools = None
        _BLAS_POOLS['pools'] = pools
    pools = _BLAS_POOLS['pools']
    if pools is None:
        yield
        return
    with pools.limit(limits=int(threads)):
        yield


_HELD_THREADS = {'count': None}   # held_threads: what PARDISO may use at most, None for its own rule


@contextlib.contextmanager
def held_threads(count):
    """Context holding every thread pool of this process (BLAS, OpenMP, MKL, numba) at `count` threads at most, restored
    on exit: a study beside whose cases others run in processes of their own (model.parallel_cases). The libraries are
    loaded first, since one that comes later starts with its own count. Without threadpoolctl PARDISO and numba only."""
    import scipy.linalg   # noqa: F401 (its BLAS)
    from ..core.kernels import numba_available
    if host_direct_available('mumps'):
        import mumps   # noqa: F401
    if host_direct_available('pardiso'):
        os.environ.setdefault('MKL_CBWR', 'AUTO')   # as _PardisoFactor: MKL reads it at its first call
        import pydiso.mkl_solver   # noqa: F401
    numba_threads = None
    if numba_available():
        import numba
        numba_threads = numba.get_num_threads()
        numba.set_num_threads(min(numba_threads, count))
    limited = contextlib.nullcontext()
    try:
        import threadpoolctl
        pools = threadpoolctl.ThreadpoolController()
        limited = pools.limit(limits={pool.prefix: count for pool in pools.lib_controllers if pool.num_threads > count})
    except Exception:   # not installed, or a library it cannot read: no limit
        pass
    earlier = _HELD_THREADS['count']
    _HELD_THREADS['count'] = count
    try:
        with limited:
            yield
    finally:
        _HELD_THREADS['count'] = earlier
        if numba_threads is not None:
            numba.set_num_threads(numba_threads)


def _openblas_quiet(method):
    """HostDirectFactorization method run inside quiet_openblas of its library."""
    @functools.wraps(method)
    def quiet(self, *args, **kwargs):
        with quiet_openblas(self.back_end):
            return method(self, *args, **kwargs)
    return quiet


def _host_vector(vector):
    """A cupy vector as a numpy copy; numpy arrays, sequences and None as given."""
    if vector is None or isinstance(vector, np.ndarray) or not hasattr(vector, 'get'):
        return vector
    return vector.get()


def _gib(n_bytes) -> str:
    return f'{float(n_bytes) / 2 ** 30:.2f} GiB'


# --- kept analyses (module header "Kept analyses") --------------------------------------------------------------------
KEPT_ANALYSES = 4      # most library factors parked at once inside host_analyses_kept
_kept_analyses = None  # list of _KeptAnalysis (oldest first) while host_analyses_kept is on, else None


class _KeptAnalysis:
    """A parked library factor and what an adopting factor must match (its canonical pattern: owned int32 copies)."""

    __slots__ = ('library', 'back_end', 'kind', 'real', 'factor_dtype', 'indptr', 'indices')

    def __init__(self, library, back_end, kind, real, factor_dtype, pattern):
        self.library, self.back_end, self.kind, self.real = library, back_end, kind, real
        self.factor_dtype = factor_dtype
        self.indptr, self.indices = pattern

    def matches(self, back_end, kind, real, factor_dtype, pattern) -> bool:
        indptr, indices = pattern
        return (self.back_end == back_end and self.kind == kind and self.real == real
                and self.factor_dtype == factor_dtype and self.indptr.size == indptr.size
                and self.indices.size == indices.size and np.array_equal(self.indptr, indptr)
                and np.array_equal(self.indices, indices))


@contextlib.contextmanager
def host_analyses_kept():
    """Context manager: MUMPS / PARDISO factors released inside the block are parked for a later factor of the same
    pattern, the parked ones released at its end (run_study; nested blocks leave it to the outer one)."""
    global _kept_analyses
    if _kept_analyses is not None:
        yield
        return
    _kept_analyses = []
    _libraries_used.clear()
    try:
        yield
    finally:
        entries, _kept_analyses = _kept_analyses, None
        _release_kept(entries)


def forget_host_analyses() -> None:
    """Release what host_analyses_kept has parked: the next factor is analysed on its own values, whatever ran before."""
    global _kept_analyses
    if _kept_analyses:
        entries, _kept_analyses = _kept_analyses, []
        _release_kept(entries)


# since the last host_analyses_kept began: library names with an analysis, 'avoided mumps': automatic_takes_library kept
# SuperLU for its slow BLAS
_libraries_used = set()


def library_notes() -> list:
    """(level, text) of what the host libraries used in this run have to say to the user (run_study's log)."""
    notes = []
    if _libraries_used and slow_mumps_blas():
        avoided = ('' if 'mumps' in _libraries_used else
                   ". Automatic took SuperLU for this run's 3D system instead; a MUMPS on OpenBLAS would be faster")
        notes.append(('warning', slow_blas_text() + avoided))
    if 'mumps' in _libraries_used and mumps_ordering() != MUMPS_ORDERINGS[0][0]:
        notes.append(('info', f'this MUMPS was built without {MUMPS_ORDERING_LABELS[MUMPS_ORDERINGS[0][0]]}: '
                              f'{MUMPS_ORDERING_LABELS[mumps_ordering()]} orders its equations, which can take up to '
                              'a third more memory in 3D'))
    return notes


def kept_analysis_bytes() -> int:
    """Host bytes of the parked library factors (their factor_bytes; 0 outside host_analyses_kept)."""
    return sum(int(entry.library.factor_bytes()) for entry in (_kept_analyses or ()))


def _release_kept(entries) -> None:
    for entry in entries:
        entry.library.release()
    entries.clear()


def _park_analysis(entry) -> bool:
    """Park a library factor (True), or False outside host_analyses_kept; the oldest beyond KEPT_ANALYSES released."""
    if _kept_analyses is None:
        return False
    _kept_analyses.append(entry)
    while len(_kept_analyses) > KEPT_ANALYSES:
        _kept_analyses.pop(0).library.release()
    return True


def _adopt_analysis(back_end, kind, real, factor_dtype, pattern):
    """The parked entry matching (taken out of the list), else None after releasing every parked one (a miss)."""
    if not _kept_analyses:
        return None
    for position, entry in enumerate(_kept_analyses):
        if entry.matches(back_end, kind, real, factor_dtype, pattern):
            return _kept_analyses.pop(position)
    _release_kept(_kept_analyses)
    return None


class HostDirectFactorization(ProbedFactor):
    """Host MUMPS / PARDISO LU / LDL^T / Cholesky of the equilibrated operator (module header; precision mixed: float32
    / complex64 factor + float64 GMRES refinement) of a square host scipy operator: solve (cupy or numpy in, the same
    out; host_arrays: numpy), solve_host (numpy), transposed solves, solve_preconditioned* (GMRES on this factor of an
    earlier operator), inertia, refactorize (analysis reused on an unchanged pattern), release."""

    host_arrays = False   # numpy in / out of solve: sparse_direct.factorize sets it for a scipy operator
    recyclable = True     # solve_preconditioned(_host): GMRES re-solves on this factor of an earlier operator

    def __init__(self, host_operator, back_end, real=False, symmetric=False, positive_definite=False,
                 symmetrizer=None, row_scale=None, symmetric_known=False):
        if back_end not in HOST_DIRECT_BACK_ENDS:
            raise ValueError(f"HostDirectFactorization back_end must be one of {', '.join(HOST_DIRECT_BACK_ENDS)}, got "
                             f'{back_end!r}')
        if not host_direct_available(back_end):
            raise ValueError(missing_text(back_end))
        if positive_definite and not real:
            raise ValueError('HostDirectFactorization(positive_definite=True) needs real=True (SPD; Hermitian HPD is '
                             'not offered)')
        self.back_end = library_of(back_end)    # the library, both precisions (as CudssFactorization 'cudss')
        self.precision = host_direct_precision(back_end)   # requested; factor_precision is what is factored
        self.label = LIBRARY_LABELS[self.back_end]
        self.real = bool(real)
        self.value_dtype = np.float64 if real else np.complex128   # solve in / out
        self.positive_definite = bool(positive_definite)
        self.symmetric_requested = bool(symmetric) or positive_definite or symmetrizer is not None
        self.has_symmetrizer = symmetrizer is not None
        self.n_unknowns = None
        self._mixed_rejected = False      # a mixed factor failed its probe once: double factors from then on
        self._cholesky_rejected = False   # a Cholesky failed once: LDL^T from then on
        self._double_refined = False      # a double factor that missed its probe: GMRES-refined solves
        self._factor_dtype = self._wanted_factor_dtype()
        self._library = None              # _MumpsFactor / _PardisoFactor of the analysed pattern
        self._keep_library_threads = False   # refactored in place once: new handles keep their threads (thread rule)
        self._operator = self._operator_transpose = self._row_scale = self._symmetrizer = None
        self._pattern = None              # (indptr, indices) copies of the analysed canonical pattern
        self._pattern_source = None       # (indptr, indices) of the refactorize_values caller, matched by identity
        self._pattern_rows = None         # int64 row of every stored entry of that pattern (kept per pattern)
        self._diagonal_entries = None     # positions of its diagonal entries (kept per pattern)
        self._diagonal_rows = None        # PARDISO symmetric kinds: rows of that pattern without a diagonal entry
        self._probe = None
        self._operator_norm = None        # lazy sqrt(||E||_1 ||E||_inf) of the factorised E (operator_norm)
        self._check_pending = False       # defer_check: the next solve judges this factor (_checked_solve)
        self._probe_clean = False         # the last probe / check of a double factor passed unrefined
        self.matrix_kind = None           # 'general' | 'symmetric' | 'spd' of the analysed factor
        self.asymmetry = None             # relative asymmetry of the last E (None: symmetry not requested)
        self.description = f'{self.label} (not factorised)'
        self.solve_backward_error = MIXED_SOLVE_BACKWARD_ERROR   # refined solves: target backward error (per factor)
        self._last_solve_errors = (None, None, None)
        self.host_bytes = 0               # library factor bytes (MUMPS INFOG(19) MB, PARDISO iparm[15] + iparm[16] KiB)
        self.peak_bytes = 0               # the library's estimate after the analysis, the kept analysis included
        self.lu_entries = 0               # factor entries (MUMPS INFOG(29), PARDISO iparm[17])
        self.factor_flops = None          # MUMPS: operations of the factorisation by its analysis (RINFOG(1))
        self.perturbed_pivots = 0         # PARDISO iparm[13]; MUMPS INFOG(25) + INFOG(28) (static / null pivots)
        self.threads = None               # library thread count when known
        self.openblas_pools = 0           # OpenBLAS pools held at one thread during this factor's calls
        self.n_analyses = 0               # analyses (ordering + symbolic) and factorisations of this object
        self.n_factorizations = 0
        self.last_analyses = 0            # analyses of the last refactorize (fallback re-analyses included)
        self.analysis_seconds = 0.0       # last analysis (0 when the last refactorize reused it)
        self.factor_seconds = 0.0         # last refactorize: equilibration, (analysis,) factorisation and probe
        self.total_factor_seconds = 0.0
        self.last_plan_reused = False     # the last refactorize kept the analysis (name as CudssFactorization)
        self.last_analysis_kept = False   # its analysis was a parked factor's (host_analyses_kept; counted as reused)
        self.n_solves = 0                 # library solves (probes and refinement solves included) and their wall time
        self.solve_seconds = 0.0
        self.n_refinements = 0            # GMRES / plain refinement iterations of all solves, and of the last one
        self.last_refinements = 0
        self.refinement_steps = 0         # refinement iterations of the last probe (0: unrefined double solves)
        self.probe_residual = None
        self.probe_backward_error = None
        self.single_residual = None       # mixed: unrefined probe residual of the low-precision factor
        self.last_double_fallback = False   # the last refactorize replaced a rejected mixed factor by a double one
        self.mixed_rejection = None
        self.refactorize(host_operator, row_scale=row_scale, symmetrizer=symmetrizer, symmetric_known=symmetric_known)

    # --- state ---------------------------------------------------------------------------------------------------
    @property
    def valid(self) -> bool:
        """False after release()."""
        return self._library is not None

    @property
    def operator_norm(self):
        """sqrt(||E||_1 ||E||_inf) of the factorised E (backward errors), built on first use per factorisation."""
        if self._operator_norm is None and self._operator is not None:
            magnitudes = np.abs(self._operator.data)
            n_rows = self.n_unknowns
            self._operator_norm = float(np.sqrt(
                np.bincount(self._pattern_rows, magnitudes, minlength=n_rows).max(initial=0.0)
                * np.bincount(self._operator.indices, magnitudes, minlength=n_rows).max(initial=0.0)))
        return self._operator_norm

    def _requested_kind(self) -> str:
        """Kind of an operator found symmetric under a symmetry request: a Cholesky only on PARDISO, real, double and
        not rejected before (as cuDSS: no low-precision Cholesky), else LDL^T."""
        cholesky = (self.positive_definite and self.back_end == 'pardiso' and not self._cholesky_rejected
                    and self._wanted_factor_dtype() == self.value_dtype)
        return 'spd' if cholesky else 'symmetric'

    # --- factorisation -------------------------------------------------------------------------------------------
    def refactorize(self, host_operator, row_scale=None, symmetrizer=None, symmetric_known=False) -> bool:
        """Factorise a host scipy operator of the same size (new row_scale / symmetrizer values allowed; a symmetrizer
        exactly when the factor was built with one): numeric factorisation only on the kept analysis when the
        canonical pattern and the kind are unchanged, else a new analysis. symmetric_known: a canonical CSR known to be
        symmetric (no asymmetry check). True when the analysis was reused. Raises HOST_DIRECT_REFUSALS (released)."""
        with quiet_openblas(self.back_end, refresh=True) as self.openblas_pools:
            return self._refactorize(lambda: self._equilibrated(host_operator, row_scale, symmetrizer),
                                     symmetric_known)

    def refactorize_values(self, values, indptr, indices, row_scale=None, symmetric_known=False,
                           defer_check=False) -> bool:
        """Factorise `values` of a canonical CSR pattern (indptr, indices: sorted, no duplicates) of the same size, the
        sparse_direct.HostPencil route (module header "Value refreshes"): the pattern matched by identity first, so
        callers never modify those arrays in place; symmetric_known as refactorize; defer_check: the next solve checks a
        double factor on the kept analysis whose last probe passed unrefined. True when the analysis was reused."""
        if self.has_symmetrizer:
            raise ValueError('HostDirectFactorization.refactorize_values: not for a factor built with a symmetrizer')
        with quiet_openblas(self.back_end, refresh=True) as self.openblas_pools:
            return self._refactorize(lambda: self._equilibrated_values(values, indptr, indices, row_scale),
                                     symmetric_known, defer_check)

    def _refactorize(self, equilibrate, symmetric_known, defer_check=False) -> bool:
        started = time.perf_counter()
        analyses = self.n_analyses
        operator, same_pattern = equilibrate()   # raises before any change
        if not self.symmetric_requested:
            self.asymmetry = None
        else:
            self.asymmetry = 0.0 if symmetric_known else relative_asymmetry(operator)
        symmetric = self.symmetric_requested and self.asymmetry <= SYMMETRY_TOLERANCE
        kind = self._requested_kind() if symmetric else 'general'
        refactorable = self._library is not None and self._library.refactorable
        if same_pattern and self._library is not None and not refactorable:
            self._keep_library_threads = True   # refactors in place: its next handle keeps the threads (thread rule)
        reuse = (refactorable and same_pattern and kind == self.matrix_kind
                 and self._factor_dtype == self._wanted_factor_dtype())
        self.last_double_fallback = False
        self.last_analysis_kept = False
        attempt_kind, retried = kind, False
        try:
            while True:
                try:
                    self._factorize(attempt_kind, analyse=retried or not reuse,
                                    defer=defer_check and reuse and not retried)
                    break
                except _FactorRejected as rejected:
                    attempt_kind = self._next_attempt(rejected, attempt_kind)
                    if attempt_kind is None:
                        raise rejected.error from None
                    retried = True
        except Exception as error:
            unusable = self._non_finite_error()
            self._free_library()   # a failed factor is never parked
            self.release()
            if unusable is not None:
                raise unusable from error
            raise
        self.last_plan_reused = (reuse and not retried) or self.last_analysis_kept
        if self.last_plan_reused:
            self.analysis_seconds = 0.0
        self.last_analyses = self.n_analyses - analyses
        self._describe()
        self.n_factorizations += 1
        self.factor_seconds = time.perf_counter() - started
        self.total_factor_seconds += self.factor_seconds
        return self.last_plan_reused

    def _equilibrated(self, host_operator, row_scale, symmetrizer):
        """(host CSR E = R S R in value_dtype on this object's own copy of the canonical pattern, same_pattern) of a
        host scipy operator (_scaled_operator); the caller's operator is never modified."""
        n_rows, n_columns = host_operator.shape
        if n_rows != n_columns:
            raise ValueError(f'HostDirectFactorization needs a square operator, got shape {host_operator.shape}')
        if self.n_unknowns is not None and n_rows != self.n_unknowns:
            raise ValueError(f'HostDirectFactorization.refactorize: {n_rows} unknowns, the factor has {self.n_unknowns}')
        if self.real and np.iscomplexobj(host_operator.data):
            raise ValueError('HostDirectFactorization(real=True) needs a real operator')
        if (symmetrizer is not None) != self.has_symmetrizer:
            raise ValueError('HostDirectFactorization.refactorize: give a symmetrizer exactly when the factor was built '
                             'with one')
        symmetrizer, row_scale = _host_vector(symmetrizer), _host_vector(row_scale)   # a cupy vector: one transfer
        csr = canonical_csr(host_operator, self.value_dtype)   # the caller's operator itself when already canonical
        same_pattern = (self._pattern is not None and np.array_equal(self._pattern[0], csr.indptr)
                        and np.array_equal(self._pattern[1], csr.indices))
        # no identity matching afterwards: a refactorize caller may change its arrays in place
        return self._scaled_operator(csr.data, csr.indptr, csr.indices, same_pattern, row_scale, symmetrizer, None)

    def _equilibrated_values(self, values, indptr, indices, row_scale):
        """(E, same_pattern) of values on a canonical pattern (refactorize_values): matched by identity with the last
        refactorize_values pattern, else compared; no canonicalising copy."""
        values = np.asarray(values).reshape(-1)
        n_rows = int(np.asarray(indptr).size) - 1
        if self.n_unknowns is not None and n_rows != self.n_unknowns:
            raise ValueError(f'HostDirectFactorization.refactorize_values: {n_rows} unknowns, the factor has '
                             f'{self.n_unknowns}')
        if values.size != np.asarray(indices).size:
            raise ValueError(f'HostDirectFactorization.refactorize_values: {values.size} values for '
                             f'{np.asarray(indices).size} stored entries')
        if self.real and np.iscomplexobj(values):
            raise ValueError('HostDirectFactorization(real=True) needs real values')
        source = self._pattern_source
        same_pattern = self._pattern is not None and (
            (source is not None and source[0] is indptr and source[1] is indices)
            or (np.array_equal(self._pattern[0], indptr) and np.array_equal(self._pattern[1], indices)))
        return self._scaled_operator(values, indptr, indices, same_pattern, _host_vector(row_scale), None,
                                     (indptr, indices))

    def _scaled_operator(self, values, indptr, indices, same_pattern, row_scale, symmetrizer, source):
        """(E = R S R on this object's own int32 copy of the pattern, same_pattern): sets _operator /
        _operator_transpose / _row_scale / _symmetrizer, the per-pattern rows and diagonal positions and
        _pattern_source (source: the caller's arrays for identity matching, None: none); ||E|| left lazy."""
        import scipy.sparse
        n_rows = int(np.asarray(indptr).size) - 1
        # own int32 copies of a new pattern (E is built on them: a caller changing its arrays cannot alias E)
        pattern = self._pattern if same_pattern else (np.array(indptr, dtype=np.int32), np.array(indices, dtype=np.int32))
        indptr, indices = pattern
        kept = same_pattern and self._pattern_rows is not None
        rows = self._pattern_rows if kept else csr_rows(indptr)
        diagonal_entries = self._diagonal_entries if kept else np.flatnonzero(indices == rows)
        values = np.asarray(values).reshape(-1)   # the caller's values: scaled_values writes a new array
        if symmetrizer is not None:
            symmetrizer = np.asarray(symmetrizer)
            if self.real and np.iscomplexobj(symmetrizer):
                raise ValueError('HostDirectFactorization(real=True) needs a real symmetrizer')
            symmetrizer = symmetrizer.astype(self.value_dtype)
            if symmetrizer.shape != (n_rows,) or not (np.isfinite(symmetrizer).all() and (symmetrizer != 0).all()):
                raise ValueError(f'HostDirectFactorization symmetrizer must be ({n_rows},), finite and nonzero')
        if row_scale is None:   # from the (symmetrized) diagonal
            diagonal_values = values[diagonal_entries].astype(self.value_dtype)
            if symmetrizer is not None:
                diagonal_values = diagonal_values * symmetrizer[rows[diagonal_entries]]
            diagonal = np.zeros(n_rows)
            diagonal[rows[diagonal_entries]] = np.abs(diagonal_values)
            usable = np.isfinite(diagonal) & (diagonal > 0.0)
            row_scale = 1.0 / np.sqrt(np.where(usable, diagonal, 1.0))
        row_scale = np.asarray(row_scale, dtype=np.float64)
        if row_scale.shape != (n_rows,) or not (np.isfinite(row_scale).all() and (row_scale > 0.0).all()):
            raise ValueError(f'HostDirectFactorization row_scale must be ({n_rows},), finite and > 0')
        values = scaled_values(values, indptr, indices, row_scale, symmetrizer, self.value_dtype)
        operator = scipy.sparse.csr_matrix((values, indices, indptr), shape=(n_rows, n_rows))
        operator.has_canonical_format = True
        if not same_pattern:   # every check passed: the state changes from here on
            self._pattern, self._diagonal_rows = pattern, None
        self._pattern_rows, self._diagonal_entries = rows, diagonal_entries
        self._pattern_source = source
        self.n_unknowns = int(n_rows)
        self._operator = operator
        self._operator_transpose = operator.T   # a CSC view sharing the arrays (transposed residuals)
        self._row_scale, self._symmetrizer = row_scale, symmetrizer
        self._operator_norm = None
        return operator, same_pattern

    def _next_attempt(self, rejected, kind):
        """Kind to refactor after a rejected factor of `kind`: a Cholesky -> LDL^T, then a mixed factor -> the double
        one of the same kind (a mixed positive_definite LDL^T -> the PARDISO double Cholesky; both sticky); None when
        nothing is left (as CudssFactorization._next_attempt, without the remembered rejections)."""
        if kind == 'spd':
            self._cholesky_rejected = True
            return 'symmetric'
        if self.mixed_factor:
            self._mixed_rejected = True
            self.last_double_fallback = True
            self.mixed_rejection = str(rejected)
            return kind if kind == 'general' else self._requested_kind()
        return None

    def _factorize(self, kind, analyse, defer=False):
        """Library factorisation of the current E as `kind` (analyse: a new analysis, the memory guard after it; else
        numeric only on the kept analysis), then the probe (defer: a double factor whose last probe passed unrefined
        leaves it to the next solve); _FactorRejected on a zero pivot or a missed probe."""
        deferred = (defer and not analyse and self._probe_clean
                    and self._wanted_factor_dtype() == self.value_dtype)
        self._double_refined = False
        self._check_pending = False
        self._factor_dtype = self._wanted_factor_dtype()
        matrix = self._library_matrix(kind)
        try:
            if analyse:
                self._free_library()
                kept = _adopt_analysis(self.back_end, kind, self.real, self._factor_dtype, self._pattern)
                self.last_analysis_kept = kept is not None
                if kept is not None:   # a parked factor of this pattern (host_analyses_kept): numeric only
                    self._library = kept.library
                    self.matrix_kind = kind
                    self.analysis_seconds = 0.0
                    self.peak_bytes = self._library.estimated_bytes()
                    self._library.refactor(matrix)
                else:
                    started = time.perf_counter()
                    self._library = _ADAPTERS[self.back_end](matrix, kind, self.real)
                    self._library.keep_threads = self._keep_library_threads
                    self.matrix_kind = kind
                    self.analysis_seconds = time.perf_counter() - started
                    self.n_analyses += 1
                    self.peak_bytes = self._library.estimated_bytes()
                    self._check_memory(self._library.bytes_to_allocate())
                    self._library.factor()
            else:
                self._library.refactor(matrix)
        except HostDirectSingularError as error:
            raise _FactorRejected(error) from None
        self.host_bytes = self._library.factor_bytes()
        self.lu_entries = self._library.lu_entries()
        self.factor_flops = self._library.expected_flops()
        self.perturbed_pivots = self._library.perturbed_pivots()
        self.threads = self._library.threads()
        if deferred:
            self._check_pending = True   # _checked_solve: the next solve judges this factor
            return
        self._probe_factor()

    def _library_matrix(self, kind):
        """The host CSR handed to the library: E, or its factor-dtype copy (mixed); a PARDISO symmetric kind with an
        explicit zero in every diagonal slot the pattern lacks (MKL needs each diagonal entry stored)."""
        matrix = self._operator
        if self._factor_dtype != self.value_dtype:
            matrix = matrix.astype(self._factor_dtype)
        if self.back_end == 'pardiso' and kind != 'general':
            matrix = self._with_diagonal(matrix)
        return matrix

    def _with_diagonal(self, matrix):
        """matrix with explicit zeros added at the diagonal slots of the analysed pattern that are missing (worked out
        once per pattern, so every refactorisation hands the library the same padded pattern)."""
        if self._diagonal_rows is None:
            indptr, indices = self._pattern
            rows = csr_rows(indptr)
            has_diagonal = np.zeros(self.n_unknowns, dtype=bool)
            has_diagonal[rows[indices == rows]] = True
            self._diagonal_rows = np.flatnonzero(~has_diagonal)
        missing = self._diagonal_rows
        if not missing.size:
            return matrix
        import scipy.sparse
        entries = matrix.tocoo()
        padded = scipy.sparse.csr_matrix(
            (np.concatenate([entries.data, np.zeros(missing.size, dtype=matrix.dtype)]),
             (np.concatenate([entries.row, missing]), np.concatenate([entries.col, missing]))), shape=matrix.shape)
        padded.sum_duplicates()   # canonical; explicit zeros kept
        return padded

    def _check_memory(self, estimate) -> None:
        """HostDirectMemoryError when the bytes the library will allocate exceed HOST_FRACTION of the available RAM (a
        warning with memory_check 'warning'; no check when either is unknown)."""
        from ..core.host_memory import available_bytes
        from ..core.memory_guard import proceeds_over
        available = available_bytes()
        if not estimate or available is None:
            return
        if estimate > HOST_FRACTION * available:
            text = (f'the {self.label} factorisation of {self.n_unknowns:,} unknowns needs another {_gib(estimate)} of '
                    f'host memory (its own estimate after the analysis), over {HOST_FRACTION:.0%} of the available RAM '
                    f'({_gib(available)})')
            if proceeds_over(text, 'the computer may swap to disk, which is very slow, or the system may stop the '
                                   'program', (self.label, self.n_unknowns)):
                return
            raise HostDirectMemoryError(
                f'{text}: refused before it could swap the machine; coarsen the mesh or shrink the model, or set the '
                f"Solvers memory_check to 'warning' to run it anyway", host_shortage(estimate, available))

    def _free_library(self) -> None:
        if self._library is not None:
            self._library.release()
        self._library = None

    def _describe(self) -> None:
        kind_text = _KIND_TEXTS[self.matrix_kind]
        refinement = ('float32' if self.real else 'complex64') + ' + float64 GMRES refinement'
        if self.mixed_factor:
            self.description = f'{self.label} {kind_text} {refinement}'
        elif self._mixed_rejected:
            self.description = f'{self.label} {kind_text} (double: the {refinement} was rejected)'
        elif self._double_refined:
            self.description = f'{self.label} {kind_text} + float64 GMRES refinement'
        else:
            self.description = f'{self.label} {kind_text}'

    # --- probe (ProbedFactor: _probe_vector, _probe_accepted) -------------------------------------------------------
    def _probe_errors(self, rhs, refinement_steps=None):
        """(relative residual ||c - E y|| / ||c||, normwise backward error ||c - E y|| / (||E|| ||y|| + ||c||)) of a
        solve E y = c (probe solve: the stall test on)."""
        solution = self._solve_equilibrated(rhs, refinement_steps=refinement_steps, stall_test=True)
        residual_norm = float(np.linalg.norm(rhs - self._operator @ solution))
        rhs_norm = float(np.linalg.norm(rhs))
        return (residual_norm / rhs_norm,
                residual_norm / (self.operator_norm * float(np.linalg.norm(solution)) + rhs_norm))

    def _probe_factor(self) -> None:
        """Probe of a fresh factor (module header); _FactorRejected when it misses."""
        probe = self._probe_vector()
        self._probe_clean = False
        if self.mixed_factor:
            self.single_residual, _ = self._probe_errors(probe, refinement_steps=0)   # the low-precision factor alone
            self.probe_residual, self.probe_backward_error = self._probe_errors(probe)
            self.refinement_steps = self.last_refinements
            if not self._probe_accepted(MIXED_SOLVE_TOLERANCE):
                raise _FactorRejected(self._mixed_accuracy_error())
            return
        self.single_residual = None
        self.refinement_steps = 0
        if self._solve_accepted(probe, self._solve_equilibrated(probe, stall_test=True)):
            self._probe_clean = True   # a later value refresh may defer its probe (refactorize_values)
            return
        self._double_refined = True   # GMRES-IR on this double factor from now on (every solve)
        solution = self._solve_equilibrated(probe, stall_test=True)
        self.refinement_steps = self.last_refinements
        if not self._solve_accepted(probe, solution):
            raise _FactorRejected(self._double_accuracy_error())

    def _solve_accepted(self, rhs, solution, transpose=False):
        """Probe gate of a double solve of E y = rhs (E^T y with transpose), its errors the probe values: True / False,
        None for a zero rhs (nothing judged). A relative residual within ACCEPT_RESIDUAL decides alone
        (probe_backward_error None, the lazy ||E|| not built; as cuDSS R4)."""
        rhs_norm = float(np.linalg.norm(rhs))
        if rhs_norm == 0.0:
            return None
        operator = self._operator_transpose if transpose else self._operator
        residual_norm = float(np.linalg.norm(rhs - operator @ solution))
        self.probe_residual = residual_norm / rhs_norm
        if self.probe_residual <= ACCEPT_RESIDUAL:
            self.probe_backward_error = None
            return True
        self.probe_backward_error = residual_norm / (self.operator_norm * float(np.linalg.norm(solution)) + rhs_norm)
        return self._probe_accepted(ACCEPT_RESIDUAL)

    def _checked_solve(self, rhs, transpose=False) -> np.ndarray:
        """y of E y = rhs judging a deferred check (_factorize defer): a miss switches this factor to float64 GMRES-IR
        and solves again, a second miss releases it and raises HostDirectAccuracyError; a zero rhs leaves the check
        pending."""
        solution = self._library_solve(rhs, transpose)
        accepted = self._solve_accepted(rhs, solution, transpose)
        if accepted is None:
            return solution
        self._check_pending = False
        if accepted:
            return solution
        self._probe_clean = False
        self._double_refined = True   # GMRES-IR on this double factor from now on (every solve)
        solution = self._solve_equilibrated(rhs, transpose, stall_test=True)
        self.refinement_steps = self.last_refinements
        if not self._solve_accepted(rhs, solution, transpose):
            error = self._non_finite_error() or self._double_accuracy_error()
            self.release()
            raise error
        self._describe()
        return solution

    def _non_finite_error(self):
        return None if self._operator is None else non_finite_error(self._operator.data, self._pattern_rows)

    def _double_accuracy_error(self) -> HostDirectAccuracyError:
        return HostDirectAccuracyError(
            f'{self.label} {_KIND_TEXTS[self.matrix_kind]} solves miss the relative residual {ACCEPT_RESIDUAL:g} and '
            f'the backward error {BACKWARD_ERROR_TOLERANCE:g} ({_figure(self.probe_residual)} / '
            f'{_figure(self.probe_backward_error)} after {self.refinement_steps} float64 GMRES iterations; '
            f'{self.perturbed_pivots} perturbed pivots): an ill-conditioned or singular operator; {_TO_SUPERLU}')

    def _mixed_accuracy_error(self) -> HostDirectAccuracyError:
        return HostDirectAccuracyError(
            f'float64 GMRES refinement of the {np.dtype(self._factor_dtype).name} {self.label} '
            f'{_KIND_TEXTS[self.matrix_kind]} factor stalled: residual {_figure(self.probe_residual)}, backward error '
            f'{_figure(self.probe_backward_error)} after {self.refinement_steps} iterations (unrefined '
            f'{_figure(self.single_residual)}): an ill-conditioned operator, e.g. a drive near a high-Q resonance')

    # --- solves --------------------------------------------------------------------------------------------------
    def _library_solve(self, rhs, transpose=False) -> np.ndarray:
        """value_dtype solution of E y = rhs (transpose: E^T y = rhs) by one library solve in the factor dtype."""
        started = time.perf_counter()
        solution = self._library.solve(np.ascontiguousarray(rhs, dtype=self._factor_dtype), transpose)
        self.solve_seconds += time.perf_counter() - started
        self.n_solves += 1
        return np.asarray(solution, dtype=self.value_dtype)

    def _unit_solve(self, rhs, transpose=False) -> np.ndarray:
        """Low-precision (or refined double) solve of E y = rhs with the rhs scaled to unit norm (float32 underflow;
        a zero rhs solves to 0)."""
        norm = float(np.linalg.norm(rhs))
        scale = norm if norm > 0.0 else 1.0
        return self._library_solve(rhs / scale, transpose) * scale

    def _solve_equilibrated(self, rhs, transpose=False, refinement_steps=None, stall_test=False, backward_error=None):
        """value_dtype y of E y = rhs (transpose: E^T, general kinds only): one library solve for an unrefined double
        factor (refinement_steps ignored, as cuDSS double); a mixed factor (or a refined double one) refines by
        gmres_refine (refinement_steps None; target backward_error, None = solve_backward_error; stall_test: a probe,
        target at most BACKWARD_ERROR_TOLERANCE), a mixed one with an int takes that many plain refinement steps; a
        pending deferred check is judged by this solve (_checked_solve)."""
        if self._check_pending:
            return self._checked_solve(rhs, transpose)
        if not (self.mixed_factor or self._double_refined):
            return self._library_solve(rhs, transpose)
        operator = self._operator_transpose if transpose else self._operator

        def single_solve(vector):
            return self._unit_solve(vector, transpose)

        def product(vector):
            return operator @ vector

        solution = single_solve(rhs)
        self.last_refinements = 0
        if refinement_steps is None or not self.mixed_factor:
            target = self.solve_backward_error if backward_error is None else float(backward_error)
            if stall_test:   # a looser caller target must not fail the probe gate
                target = min(target, BACKWARD_ERROR_TOLERANCE)
            solution, self.last_refinements, self._last_solve_errors = gmres_refine(
                np, product, single_solve, rhs, solution, lambda: self.operator_norm, stall_test=stall_test,
                backward_error=target)
        else:
            for _ in range(int(refinement_steps)):
                solution += single_solve(rhs - product(solution))
                self.last_refinements += 1
        self.n_refinements += self.last_refinements
        return solution

    @_openblas_quiet
    def solve_host(self, rhs, transpose=False, refinement_steps=None, backward_error=None):
        """numpy solution x (value_dtype) of A x = rhs (transpose: A^T x = rhs, unconjugated) for a numpy (n,) rhs;
        mixed: refinement_steps / backward_error as CudssFactorization.solve. A real factor solves a complex rhs as two
        real solves (complex128 solution), never a cast."""
        if self._library is None:
            raise RuntimeError('HostDirectFactorization.solve after release()')
        rhs = np.asarray(rhs)
        if rhs.shape != (self.n_unknowns,):
            raise ValueError(f'rhs must be a flat ({self.n_unknowns},) array, got shape {rhs.shape}')
        if self.real and rhs.dtype.kind == 'c':   # a cast would drop the imaginary part
            real_part, imaginary_part = (self.solve_host(np.ascontiguousarray(part), transpose=transpose,
                                                         refinement_steps=refinement_steps,
                                                         backward_error=backward_error)
                                         for part in (rhs.real, rhs.imag))
            return real_part + 1j * imaginary_part
        rhs = rhs.astype(self.value_dtype, copy=False)
        options = {'refinement_steps': refinement_steps, 'backward_error': backward_error}
        scale, symmetrizer = self._row_scale, self._symmetrizer
        transposed = transpose and not self.symmetric   # E^T = E for a symmetric kind
        if symmetrizer is None:   # A = R^-1 E R^-1
            return scale * self._solve_equilibrated(scale * rhs, transposed, **options)
        if not transpose:         # S x = D b, S = D A = R^-1 E R^-1
            return scale * self._solve_equilibrated(scale * (symmetrizer * rhs), **options)
        # A^T = S^T D^-1: x = D S^-T b = D R E^-T R b (E^-1 for a symmetric S)
        return symmetrizer * (scale * self._solve_equilibrated(scale * rhs, transposed, **options))

    @_openblas_quiet
    def solve_host_block(self, rhs, transpose=False, refinement_steps=None, backward_error=None):
        """numpy (n, k) solutions of A X = B for a numpy (n, k) block B: an unrefined double factor without a pending
        check solves every column in one library call (MUMPS NRHS / PARDISO nrhs: the factor read once); a mixed or
        refined factor, a pending deferred check or a real factor with a complex block solves column by column
        (solve_host: refinement and checks are per vector)."""
        if self._library is None:
            raise RuntimeError('HostDirectFactorization.solve after release()')
        rhs = np.asarray(rhs)
        if rhs.ndim != 2 or rhs.shape[0] != self.n_unknowns:
            raise ValueError(f'rhs block must be ({self.n_unknowns}, k), got shape {rhs.shape}')
        if (self._check_pending or self.mixed_factor or self._double_refined or rhs.shape[1] < 2
                or (self.real and rhs.dtype.kind == 'c')):
            columns = [self.solve_host(np.ascontiguousarray(rhs[:, column]), transpose=transpose,
                                       refinement_steps=refinement_steps, backward_error=backward_error)
                       for column in range(rhs.shape[1])]
            return (np.stack(columns, axis=1) if columns
                    else np.zeros(rhs.shape, dtype=np.result_type(rhs.dtype, self.value_dtype)))
        scale, symmetrizer = self._row_scale[:, None], self._symmetrizer
        rhs = rhs.astype(self.value_dtype, copy=False)
        transposed = transpose and not self.symmetric
        if symmetrizer is not None and not transpose:
            rhs = symmetrizer[:, None] * rhs
        started = time.perf_counter()
        solution = np.asarray(self._library.solve(np.asfortranarray(scale * rhs, dtype=self._factor_dtype),
                                                  transposed), dtype=self.value_dtype)
        self.solve_seconds += time.perf_counter() - started
        self.n_solves += rhs.shape[1]
        if solution.shape != rhs.shape:
            raise RuntimeError(f'{type(self._library).__name__}: a block solve of {rhs.shape} returned '
                               f'{solution.shape} (the library wrapper does not take several right-hand sides)')
        solution = scale * solution
        if symmetrizer is not None and transpose:
            solution = symmetrizer[:, None] * solution
        return solution

    def solve(self, rhs, transpose=False, refinement_steps=None, backward_error=None):
        """Solution x of A x = rhs (transpose: A^T x = rhs): numpy in / out with host_arrays or a numpy rhs, else a
        cupy rhs moved to the host and the solution back (one transfer each way)."""
        if self.host_arrays or isinstance(rhs, np.ndarray):
            return self.solve_host(np.asarray(rhs), transpose=transpose, refinement_steps=refinement_steps,
                                   backward_error=backward_error)
        import cupy as cp
        return cp.asarray(self.solve_host(cp.asnumpy(rhs), transpose=transpose, refinement_steps=refinement_steps,
                                          backward_error=backward_error))

    def _lu_solve(self, rhs, trans='N'):
        """numpy x of A x = rhs (trans 'T': A^T): the sparse_direct.Factorization hook of DiffusionDirectSolver and
        the recycled GMRES; an (n, 1) column (scipy LinearOperator) comes back in its shape)."""
        rhs = np.asarray(rhs)
        return self.solve_host(rhs.reshape(-1), transpose=trans == 'T').reshape(rhs.shape)

    @_openblas_quiet
    def solve_preconditioned(self, operator, rhs, initial_guess=None, transpose=False):
        """(x, iterations) of operator x = rhs (transpose: operator^T x = rhs; cupyx CSR and cupy rhs, or scipy / numpy
        with host_arrays) by host GMRES preconditioned with this factor of an earlier, nearby operator; x None above
        sparse_direct.RECYCLE_RTOL (as Factorization.solve_preconditioned)."""
        from .sparse_direct import recycled_gmres
        if self.host_arrays:
            return self.solve_preconditioned_host(operator, rhs, initial_guess, transpose=transpose)
        import cupy as cp
        host_rhs = cp.asnumpy(cp.asarray(rhs, dtype=cp.complex128))
        if host_rhs.shape != (self.n_unknowns,):
            raise ValueError(f'rhs must be a flat ({self.n_unknowns},) array, got shape {host_rhs.shape}')
        host_operator = operator.get().tocsr().astype(np.complex128)
        if transpose:
            host_operator = host_operator.T.tocsr()
        initial = None if initial_guess is None else cp.asnumpy(cp.asarray(initial_guess, dtype=cp.complex128)).ravel()
        solution, iterations = recycled_gmres(self._lu_solve, self.n_unknowns, host_operator, host_rhs, initial,
                                              'T' if transpose else 'N')
        return (None if solution is None else cp.asarray(solution)), iterations

    @_openblas_quiet
    def solve_preconditioned_host(self, matrix, rhs, initial_guess=None, transpose=False):
        """(x, iterations) of matrix x = rhs (transpose: matrix^T x = rhs), host numpy / scipy, by GMRES preconditioned
        with this factor of an earlier, nearby matrix; x None above sparse_direct.RECYCLE_RTOL."""
        from .sparse_direct import recycled_gmres
        rhs = np.asarray(rhs, dtype=np.complex128)
        if rhs.shape != (self.n_unknowns,):
            raise ValueError(f'rhs must be a flat ({self.n_unknowns},) array, got shape {rhs.shape}')
        initial = None if initial_guess is None else np.asarray(initial_guess, dtype=np.complex128).ravel()
        if transpose:
            matrix = matrix.T
        return recycled_gmres(self._lu_solve, self.n_unknowns, matrix.tocsr().astype(np.complex128), rhs, initial,
                              'T' if transpose else 'N')

    def inertia(self):
        """(n_positive, n_negative) pivots of a real LDL^T / Cholesky factor = the inertia of A (E = R A R is a
        congruence; MUMPS INFOG(12) / PARDISO iparm[21] / [22]); None for LU, complex or symmetrizer factors and when
        pivots were perturbed or null (unreliable counts); mixed: the low-precision pivots."""
        if self._library is None or not self.real or self.has_symmetrizer or not self.symmetric:
            return None
        if self.perturbed_pivots:
            return None
        if self.matrix_kind == 'spd':
            return self.n_unknowns, 0
        return self._library.inertia(self.n_unknowns)

    def release(self) -> None:
        """Free the library factor (inside host_analyses_kept: parked for a later factor of its pattern) and the
        operator copies (idempotent)."""
        library = self._library
        if (library is not None and library.refactorable and self._pattern is not None and self.matrix_kind is not None
                and _park_analysis(_KeptAnalysis(library, self.back_end, self.matrix_kind, self.real,
                                                 self._factor_dtype, self._pattern))):
            self._library = None
        self._free_library()
        self._operator = self._operator_transpose = self._row_scale = self._symmetrizer = None
        self._check_pending = self._probe_clean = False

    def __del__(self):
        try:
            self.release()
        except Exception:   # interpreter shutdown
            pass


def host_direct_factorization(host_operator, back_end, previous=None, real=False, symmetric=False,
                              positive_definite=False, symmetrizer=None, row_scale=None, symmetric_known=False):
    """HostDirectFactorization of a host scipy operator on a host direct back end (HOST_DIRECT_BACK_ENDS); a valid
    `previous` HostDirectFactorization of the same library, size and options is refactorised in place (analysis reused
    for an unchanged pattern), any other `previous` with a release() is released first (it is being replaced).
    ValueError for another back end or a missing wrapper (missing_text)."""
    if back_end not in HOST_DIRECT_BACK_ENDS:
        raise ValueError(f"host_direct_factorization needs back_end one of {', '.join(HOST_DIRECT_BACK_ENDS)}, got "
                         f'{back_end!r}')
    if not host_direct_available(back_end):
        raise ValueError(missing_text(back_end))
    reuse = reusable(previous, HostDirectFactorization, host_operator.shape[0], real, host_direct_precision(back_end),
                     back_end=library_of(back_end), symmetric=symmetric, positive_definite=positive_definite,
                     symmetrizer=symmetrizer)
    if reuse is not None:
        reuse.refactorize(host_operator, row_scale=row_scale, symmetrizer=symmetrizer, symmetric_known=symmetric_known)
        return reuse
    return HostDirectFactorization(host_operator, back_end, real=real, symmetric=symmetric,
                                   positive_definite=positive_definite, symmetrizer=symmetrizer, row_scale=row_scale,
                                   symmetric_known=symmetric_known)


def host_direct_values_factorization(values, indptr, indices, back_end, previous=None, real=False, symmetric=False,
                                     row_scale=None, symmetric_known=False, defer_check=False, positive_definite=False):
    """HostDirectFactorization of values on a canonical CSR pattern (sparse_direct.HostPencil, Newton tangents): a
    valid `previous` of the same library, size and options refactorises them in place (refactorize_values:
    identity-matched pattern, defer_check), any other `previous` with a release() is released first."""
    if back_end not in HOST_DIRECT_BACK_ENDS:
        raise ValueError(f"host_direct_values_factorization needs back_end one of {', '.join(HOST_DIRECT_BACK_ENDS)}, "
                         f'got {back_end!r}')
    n_rows = int(np.asarray(indptr).size) - 1
    reuse = reusable(previous, HostDirectFactorization, n_rows, real, host_direct_precision(back_end),
                     back_end=library_of(back_end), symmetric=symmetric, positive_definite=positive_definite)
    if reuse is not None:
        reuse.refactorize_values(values, indptr, indices, row_scale=row_scale, symmetric_known=symmetric_known,
                                 defer_check=defer_check)
        return reuse
    import scipy.sparse
    matrix = scipy.sparse.csr_matrix((np.asarray(values).reshape(-1), indices, indptr), shape=(n_rows, n_rows))
    matrix.has_canonical_format = True   # the caller's canonical pattern: no sort / duplicate pass
    return HostDirectFactorization(matrix, back_end, real=real, symmetric=symmetric, row_scale=row_scale,
                                   symmetric_known=symmetric_known, positive_definite=positive_definite)


# --- library adapters: every MUMPS / PARDISO call ---------------------------------------------------------------------
# MUMPS: checked against the sources of python-mumps 0.0.6 (src/mumps/mumps.py, _mumps.pyx.in), not run here;
# PARDISO: run against pydiso 0.3.1 (pydiso/mkl_solver.py) on oneMKL 2026.2. Each adapter holds one analysed pattern:
# estimated_bytes() and bytes_to_allocate() after the analysis, factor(), refactor(matrix) (same pattern), solve(rhs,
# transpose) in the factor dtype, factor_bytes(), lu_entries(), perturbed_pivots(), inertia(n), threads(), release();
# library errors are mapped to HostDirectSingularError / HostDirectMemoryError (else RuntimeError naming the library
# code).
# MUMPS (python-mumps): Context.set_matrix(a, symmetric) takes scipy.sparse.triu itself for symmetric=True (SYM=2:
# general symmetric, complex symmetric in c/zmumps, not Hermitian) and creates the s/d/c/z instance from the data dtype
# only when the dtype changes (SYM stays that of its first call: one Context per analysis here); analyze() = JOB 1
# (ordering: mumps_ordering), factor(reuse_analysis=True) = JOB 2 (it retries INFO -8 / -9 itself, doubling ICNTL(14)),
# solve(b) = JOB 3 on a copy of b; mumps_instance.icntl / infog are 1-based; ICNTL(9) != 1 solves A^T x = b
# (transposed, believed unconjugated for complex as the MUMPS guide states; checked by selftest
# solver_host_direct_cpu_gpu); INFOG(12) = negative pivots for SYM != 0; MUMPSError(RuntimeError).error = INFOG(1);
# dropping the instance runs JOB -2 (dealloc). The call releases the GIL.
# Identical digits in repeated runs need two settings:
# - a serial ordering (ICNTL(7)). SCOTCH, which 'auto' takes in Ubuntu's build, runs on several threads and gave another
#   factor in every run. METIS filled least of all on 10 operators of 1.6e4 .. 1.4e5 rows (factor entries over METIS's:
#   PORD 1.01 - 1.35, SCOTCH 0.96 - 1.07, minimum fill 1.2 - 1.5); PORD comes with every MUMPS. Our own dissection
#   (fem.dissection; 1.00 - 1.28, no analysis time) would need PERM_IN, which python-mumps 0.0.6 does not expose
# - solves without the threads over the elimination tree (ICNTL(48) = 0): they add up their parts in the order in which
#   they finish. The factorisation keeps them (its digits repeat): 1.3 - 1.6 x faster on 4 threads. The price is a solve
#   1.4 - 2 x slower on 2 - 4 threads
MUMPS_ORDERINGS = (('metis', 5), ('pord', 4), ('amf', 2))   # (python-mumps name, ICNTL(7) = INFOG(7)), best first
MUMPS_ORDERING_LABELS = {'metis': 'METIS', 'pord': 'PORD', 'amf': 'minimum fill'}
_MUMPS_TREE_THREADS = 48   # ICNTL
_MUMPS_SINGULAR = (-10, -6)
_MUMPS_MEMORY = (-5, -7, -8, -9, -13, -17, -19, -20)


def _mumps_megabytes(value) -> int:
    return int(max(float(value), 0.0) * MEGABYTE)


def _mumps_count(value) -> int:
    """MUMPS large counts: negative = -value x 10^6."""
    value = int(value)
    return value if value >= 0 else -value * 1_000_000


def _environment_threads(name):
    try:
        return int(os.environ.get(name, '') or 0) or None
    except ValueError:
        return None


@functools.lru_cache(maxsize=None)
def mumps_ordering() -> str:
    """The first of MUMPS_ORDERINGS the installed MUMPS was built with (imports mumps): MUMPS takes one it lacks as
    'auto', which INFOG(7) of a tiny analysis shows."""
    import mumps
    import scipy.sparse
    for name, number in MUMPS_ORDERINGS:
        context = mumps.Context(verbose=False)
        context.set_matrix(scipy.sparse.identity(2, format='csr'))
        context.analyze(ordering=name)
        if int(context.mumps_instance.infog[7]) == number:
            return name
    raise RuntimeError('this MUMPS has none of the orderings ' + ', '.join(name for name, _ in MUMPS_ORDERINGS)
                       + ', whose results repeat; ' + _TO_SUPERLU)


class _MumpsFactor:
    """One python-mumps Context: analysed at construction (one triangle for a symmetric kind)."""

    refactorable = True   # no thread switching (the PARDISO thread rule)

    def __init__(self, matrix, kind, real):
        import mumps
        self._error_type = mumps.MUMPSError
        self.symmetric = kind != 'general'
        self.kind = kind
        self._context = mumps.Context(verbose=False)
        self._call(lambda: self._context.set_matrix(matrix, symmetric=self.symmetric), 'analysis')
        self.ordering = mumps_ordering()
        _libraries_used.add('mumps')
        self._call(lambda: self._context.analyze(ordering=self.ordering), 'analysis')

    def _call(self, function, phase):
        try:
            return function()
        except self._error_type as error:
            raise _library_error('MUMPS', self.kind, phase, getattr(error, 'error', None), str(error),
                                 _MUMPS_SINGULAR, _MUMPS_MEMORY) from None

    def _infog(self, index):
        return self._context.mumps_instance.infog[index]

    def estimated_bytes(self) -> int:
        return _mumps_megabytes(self._infog(17))   # INFOG(17): estimated in-core total, MB

    def bytes_to_allocate(self) -> int:
        return self.estimated_bytes()              # its analysis included: MUMPS reports no figure for that part

    def factor(self) -> None:
        self._call(lambda: self._context.factor(reuse_analysis=True), 'factorisation')

    def refactor(self, matrix) -> None:
        self._call(lambda: self._context.set_matrix(matrix, symmetric=self.symmetric), 'factorisation')
        self.factor()

    def solve(self, rhs, transpose=False):
        instance = self._context.mumps_instance
        tree_threads = instance.icntl[_MUMPS_TREE_THREADS]
        instance.icntl[_MUMPS_TREE_THREADS] = 0
        if transpose:
            instance.icntl[9] = 2   # A^T x = b
        try:
            return self._call(lambda: self._context.solve(rhs), 'solve')
        finally:
            instance.icntl[_MUMPS_TREE_THREADS] = tree_threads
            if transpose:
                instance.icntl[9] = 1

    def factor_bytes(self) -> int:
        return _mumps_megabytes(self._infog(19))   # INFOG(19): allocated by the factorisation, total MB

    def lu_entries(self) -> int:
        return _mumps_count(self._infog(29))       # INFOG(29): entries in the factors

    def expected_flops(self) -> float:
        """Operations of the factorisation as the analysis counts them (RINFOG(1); of the value type: a complex one is
        about 4 real ones)."""
        return float(self._context.mumps_instance.rinfog[1])

    def perturbed_pivots(self) -> int:
        return int(self._infog(25)) + int(self._infog(28))   # static-pivoting tiny pivots + null pivots

    def inertia(self, n_unknowns):
        negative = int(self._infog(12))            # SYM != 0: negative pivots
        return n_unknowns - negative, negative

    def threads(self):
        return _environment_threads('OMP_NUM_THREADS')

    def release(self) -> None:
        if self._context is not None:
            self._context.mumps_instance = None    # dealloc: JOB -2
        self._context = None


# PARDISO (pydiso): MKLPardisoSolver(A, matrix_type, factor=False) = phase 11 (A validated: a symmetric type keeps
# scipy.sparse.triu(A)), here with the OpenMP nested dissection (iparm[1] = 3, _PARDISO_ORDERING: the fill of the
# default METIS, iparm[1] = 2, at half the analysis time on 2 - 4 threads and the same time on one, every matrix type
# and both precisions; minimum degree, iparm[1] = 0, is faster still on 2D grids but fills 1.7 x more in 3D; the
# two-level factorisation, iparm[23], and iparm[24] gave nothing on 4 threads); refactor(A) = phase 22 on the kept
# analysis (pydiso checks only the nnz count: the caller compares patterns); solve(b, transpose=True) sets
# iparm[11] = 2 (A^T, not conjugated); the handle sets iparm[27] = 1 for float32 / complex64 data (single precision);
# iparm property = a copy; PardisoError carries only a message ('... step error, <text of the code>'): mapped back by
# the module's _err_messages; dealloc runs phase -1. Matrix types: 11 real / 13 complex unsymmetric, -2 real symmetric
# indefinite, 2 real SPD, 6 complex symmetric.
_PARDISO_TYPES = {('general', True): 11, ('general', False): 13, ('symmetric', True): -2, ('symmetric', False): 6,
                  ('spd', True): 2}
_PARDISO_ORDERING = 3   # iparm[1]: OpenMP nested dissection (pydiso FillReducingOrdering.PARALLEL_NESTED_DISSECTION)
# constructor keywords by pydiso generation, newest first (a TypeError: the next); a set without the ordering keyword
# (pydiso 0.2: none) runs on _ordered_pardiso_class, which sets iparm[1] on the handle before the analysis
_PARDISO_OPTIONS = ({'fill_reducing_ordering': _PARDISO_ORDERING, 'report_nnz': True}, {'report_nnz': True}, {})
_PARDISO_SINGULAR = (-4, -7)
_PARDISO_MEMORY = (-2, -9)


@functools.lru_cache(maxsize=None)
def _ordered_pardiso_class(base):
    """Subclass of a pydiso MKLPardisoSolver without the ordering keyword (its constructor analyses at once) whose
    analysis runs with iparm[1] = _PARDISO_ORDERING (pydiso 0.2: serial METIS otherwise)."""
    class OrderedPardisoSolver(base):
        def _analyze(self):
            self._handle.set_iparm(1, _PARDISO_ORDERING)   # the handle keeps iparm[0] = 1: MKL reads the value
            super()._analyze()
    return OrderedPardisoSolver
# below this many factor entries (iparm[17]) a solve (phase 33, ~4 flops per entry) is ms-scale work that the per-level
# OpenMP barriers of a many-thread solve dominate (fluid heat transient, 57 000 entries on 16 threads: 0.88 ms per solve);
# such a handle is not refactorised afterwards (module header "PARDISO thread rule")
_PARDISO_SERIAL_SOLVE_LU_ENTRIES = 1_000_000
# every PARDISO phase runs on at most this many MKL threads (capped around each library call, so a handle's phases
# agree: the thread rule; the process's earlier count restored after each call), unless an MKL thread variable
# (_MKL_THREAD_VARIABLES) is set. Measured 2026-12-01 (24-thread Raptor Lake, MKL default 16): 8 threads = 16 on an idle machine for every operator (277 - 4.1e5 unknowns); with 12
# busy processes 16 threads ran 1.5 - 4x slower than 8 at 1e4 - 5e4 unknowns (the same at 1e5+)
PARDISO_MAX_THREADS = 8
_MKL_THREAD_VARIABLES = ('MKL_NUM_THREADS', 'MKL_DOMAIN_NUM_THREADS')
# TEMPORARY measurement override: an int here is written to iparm[24] (parallel forward / backward solve control) of
# every PARDISO handle before its first solve; unset = MKL's default. The solve text names the value used
PARDISO_SOLVE_PARALLEL_VARIABLE = 'OPEN_SOL_PARDISO_SOLVE_PARALLEL'


class _PardisoFactor:
    """One pydiso MKLPardisoSolver: analysed at construction (phase 11), factorised by factor() (phase 22)."""

    def __init__(self, matrix, kind, real):
        # the same digits in every run also on several threads (its default differs in the last ones), at no cost in
        # time; MKL reads it at its first call. MKL_CBWR of the user's environment stays
        os.environ.setdefault('MKL_CBWR', 'AUTO')
        from pydiso import mkl_solver
        self._module = mkl_solver
        self.kind = kind
        self._matrix = matrix
        matrix_type = _PARDISO_TYPES[(kind, bool(real))]

        def create():
            for options in _PARDISO_OPTIONS:
                solver_class = mkl_solver.MKLPardisoSolver
                if 'fill_reducing_ordering' not in options:   # older pydiso: the ordering set on the handle instead
                    solver_class = _ordered_pardiso_class(solver_class)
                try:
                    return solver_class(matrix, matrix_type=matrix_type, factor=False, verbose=False, **options)
                except TypeError:   # an older pydiso without these keywords
                    if not options:
                        raise
        self._solver = self._call(create, 'analysis')
        self._direct, self._value_take = self._direct_values(matrix)

    def _direct_values(self, matrix):
        """(direct, take): direct True when pydiso's private value / index arrays hold this analysed pattern as kept
        here (a symmetric type: the upper triangle in CSR order; take = its positions in matrix.data, None = all),
        checked once per analysis; factor() then writes values straight into the handle. (False, None) otherwise."""
        solver = self._solver
        if not all(hasattr(solver, name) for name in ('_data', '_indptr', '_indices', '_data_dtype', '_factor')):
            return False, None
        take, indptr, indices = None, matrix.indptr, matrix.indices
        if self.kind != 'general':   # pydiso keeps sp.triu(A) of a symmetric type
            rows = csr_rows(matrix.indptr)
            take = np.flatnonzero(matrix.indices >= rows)
            indices = matrix.indices[take]
            indptr = np.concatenate([[0], np.cumsum(np.bincount(rows[take], minlength=matrix.shape[0]))])
        try:
            same = (np.asarray(solver._data).size == indices.size and np.array_equal(solver._indptr, indptr)
                    and np.array_equal(solver._indices, indices))
        except Exception:   # an unexpected pydiso layout: the public refactor
            same = False
        return (True, take) if same else (False, None)

    @contextlib.contextmanager
    def _capped_threads(self):
        """PARDISO threads held at PARDISO_MAX_THREADS for one phase unless an MKL thread variable chose, and at those of
        held_threads; MKL's PARDISO domain count is process-wide, so the earlier count comes back after the phase."""
        previous, most = None, _HELD_THREADS['count'] or math.inf
        if not any(os.environ.get(name) for name in _MKL_THREAD_VARIABLES):
            most = min(most, PARDISO_MAX_THREADS)
        if most < math.inf:
            count = int(self._module.get_mkl_pardiso_max_threads())
            if count > most:
                previous = count
                self._module.set_mkl_pardiso_threads(most)
        try:
            yield
        finally:
            if previous is not None:
                self._module.set_mkl_pardiso_threads(previous)

    def _call(self, function, phase):
        try:
            with self._capped_threads():
                return function()
        except self._module.PardisoError as error:
            text = str(error)
            messages = getattr(self._module, '_err_messages', {}) or {}
            matches = [code for code, message in messages.items() if code and message and message in text]
            code = max(matches, key=lambda found: len(messages[found])) if matches else None
            raise _library_error('PARDISO', self.kind, phase, code, text, _PARDISO_SINGULAR,
                                 _PARDISO_MEMORY) from None

    def _iparm(self):
        return self._solver.iparm   # a copy of the 64 parameters (C order: iparm[k] = MKL iparm(k + 1))

    def estimated_bytes(self) -> int:
        iparm = self._iparm()
        return 1024 * int(max(iparm[14], iparm[15] + iparm[16]))   # KiB: peak of analysis vs permanent + factor

    def bytes_to_allocate(self) -> int:
        return 1024 * int(self._iparm()[16])   # KiB: factor and work arrays; the analysis (iparm[15]) is held already

    def factor(self) -> None:
        """Phase 22 of the kept matrix: its values written into the handle (direct) or pydiso's refactor."""
        if self._direct:
            data = self._matrix.data if self._value_take is None else self._matrix.data[self._value_take]
            solver = self._solver
            solver._data = np.require(data, solver._data_dtype, requirements='C')
            self._call(solver._factor, 'factorisation')
            return
        self._call(lambda: self._solver.refactor(self._matrix), 'factorisation')

    def refactor(self, matrix) -> None:
        """Phase 22 of a matrix on the analysed (padded) pattern (the caller compared patterns and refactorable)."""
        if self.solved_serially:
            raise RuntimeError('PARDISO refactor of a handle that solved on one thread (unsafe in MKL): the caller '
                               'must analyse anew (HostDirectFactorization checks refactorable)')
        self._matrix = matrix
        self.factor()

    # solve counters (class defaults, set per instance by solve): MKL's own refinement steps (iparm[6] after each phase
    # 33; iparm[7] = 0 lets MKL refine twice per solve on its own when the factor has perturbed pivots, iparm[13])
    library_solves = 0
    library_refinement_steps = 0
    _solve_parallel = None   # iparm[24] written to the handle (None: MKL's default kept)
    # thread rule (_PARDISO_SERIAL_SOLVE_LU_ENTRIES): keep_threads (set by the owner of a factor that refactors in place)
    # keeps every phase on the library thread count; solved_serially: a phase 33 ran on one thread, so this handle is
    # never refactorised again (phase 22 after it gave garbage factors and access violations)
    keep_threads = False
    solved_serially = False

    @property
    def refactorable(self) -> bool:
        """False once a solve ran on one thread: phase 22 on this handle is unsafe (a new analysis instead)."""
        return not self.solved_serially

    def solve(self, rhs, transpose=False):
        """Phase 33; a factor below _PARDISO_SERIAL_SOLVE_LU_ENTRIES solves on one MKL thread (restored after; not
        with keep_threads, and the handle is then not refactorable); counts MKL's own refinement steps (iparm[6])."""
        if self._solve_parallel is None:
            self._set_solve_parallel()

        def run():
            solution = self._solver.solve(rhs, transpose=bool(transpose))
            self.library_solves += 1
            self.library_refinement_steps += int(self._solver.iparm[6])
            return solution
        if self.keep_threads or self.lu_entries() >= _PARDISO_SERIAL_SOLVE_LU_ENTRIES:
            return self._call(run, 'solve')
        with self._capped_threads():   # the capped count restored below, the process's after the block
            library_threads = int(self._module.get_mkl_pardiso_max_threads())
            if library_threads <= 1:
                return self._call(run, 'solve')
            self.solved_serially = True
            self._module.set_mkl_pardiso_threads(1)
            try:
                return self._call(run, 'solve')
            finally:
                self._module.set_mkl_pardiso_threads(library_threads)

    def _set_solve_parallel(self) -> None:
        """iparm[24] (forward / backward solve algorithm) from PARDISO_SOLVE_PARALLEL_VARIABLE once per handle;
        unset: MKL's default (-1 recorded)."""
        text = os.environ.get(PARDISO_SOLVE_PARALLEL_VARIABLE, '').strip()
        self._solve_parallel = -1
        if text:
            self._solver.set_iparm(24, int(text))
            self._solve_parallel = int(text)

    def solve_text(self) -> str:
        """', MKL refinement k steps in m solves, p perturbed pivots[, iparm[24] = v]'; '' before a solve."""
        if not self.library_solves:
            return ''
        refined = (f', MKL refinement {self.library_refinement_steps} steps in {self.library_solves} solves, '
                   f'{self.perturbed_pivots()} perturbed pivots')
        overridden = self._solve_parallel is not None and self._solve_parallel >= 0
        return refined + (f', iparm[24] = {self._solve_parallel}' if overridden else '')

    def factor_bytes(self) -> int:
        iparm = self._iparm()
        return 1024 * int(iparm[15] + iparm[16])

    def lu_entries(self) -> int:
        return int(self._iparm()[17])

    def perturbed_pivots(self) -> int:
        return int(self._iparm()[13])

    def inertia(self, n_unknowns):
        iparm = self._iparm()
        return int(iparm[21]), int(iparm[22])

    def expected_flops(self):
        return None   # iparm[18] is filled only when asked for before the analysis

    def threads(self):
        try:
            return int(self._module.get_mkl_pardiso_max_threads())
        except Exception:
            return None

    def release(self) -> None:
        self._solver = self._matrix = None   # dealloc: phase -1


_ADAPTERS = {'mumps': _MumpsFactor, 'pardiso': _PardisoFactor}


def _library_error(label, kind, phase, code, text, singular_codes, memory_codes):
    """The open_sol exception of a library error code (zero pivot: HostDirectSingularError; memory:
    HostDirectMemoryError; else RuntimeError)."""
    what = f'the {label} {_KIND_TEXTS.get(kind, kind)} {phase} failed (error {code}: {text})'
    if code in singular_codes:
        return HostDirectSingularError(f'{what}: a zero pivot of a singular operator')
    if code in memory_codes:
        return HostDirectMemoryError(f'{what}: not enough memory; coarsen the mesh or shrink the model')
    return RuntimeError(what)
