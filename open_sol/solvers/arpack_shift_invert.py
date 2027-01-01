"""'arpack_shift_invert' solver type runtime (role 'eigen'): SuperLU (host) or cuDSS (device) LU of the shifted operator
and a Krylov-Schur search on its inverse (block_krylov on the host, eigs_device on the GPU) that leaves no copy of a
degenerate eigenvalue out, also of a symmetric host pencil (solid_mechanics) or of a caller's inverse without a factor
(matrix-free solid_mechanics_3d); counted. numpy only at module level."""
import functools
import inspect
import math
import time
from typing import NamedTuple

import numpy as np

from .cudss_factor import CudssAccuracyError, canonical_csr, csr_rows, is_cudss_factor, release_factor
from .device_matrices import device_matrix, host_product
from .direct_estimates import LOWER_STORED_FRACTION
from .host_direct import (HOST_DIRECT_FACTORIZATIONS, HOST_DIRECT_MIXED_BACK_ENDS, automatic_library,
                          automatic_takes_library, double_of,
                          is_host_direct_factor, quiet_openblas)
from .sparse_direct import AUTO_DIMENSIONS_KEY, SparseDirectSolver
from .step_times import FACTORISE, SEARCH, timed
from .timed_direct import TimedDirectSolver

# Shift-invert across several shifts (B1): the shifted operator K - sigma M is built on one fixed pattern (ShiftPencil
# below; pattern_combination keeps explicit zeros), so its sparsity pattern never depends on sigma and a cuDSS factor passed back as `previous` is refactorised in place (plan
# reused); SuperLU refactors from scratch. Inertia (Sylvester): n_negative(K - sigma M) = eigenvalues below sigma of a
# real symmetric / Hermitian pencil with M positive definite (semi-definite with a fixed massless block, e.g. piezo
# phi: only count differences mean anything); read from the cuDSS LDL^T pivots (real only, the
# equilibration is a congruence; mixed: float32 pivots, exact=False) or from a SuperLU factor whose pivots stayed on the
# diagonal (else one counting SuperLU with diag_pivot_thresh 0, counted as an eigen factorisation). Pencils and the
# shifted operator stay host CSR: SuperLU converts to CSC itself (_ordered_superlu). MUMPS / PARDISO factorizations
# (host_direct) count from their real LDL^T / Cholesky pivots (MUMPS INFOG(12), PARDISO iparm[21] / [22]); perturbed /
# null pivots get the counting SuperLU; previous= refactorises on the kept analysis. They tell nothing of a complex
# factor: a Hermitian pencil whose count is wanted is factorised as the real symmetric [[A, -B], [B, A]]
# (HermitianFactor), which both solves and counts, one analysis for every shift of a band search.
# ShiftPencil (H2): the terms of K - sigma M put on one canonical pattern once; per shift SuperLU gets a one-pass host
# combination of the values, a cuDSS factorization one DevicePencil (uploaded and symmetry-checked once, through a
# private sparse_direct runtime) refreshed by factorize_pencil on the device (host CSR, asymmetry check and lower take
# skipped; a refreshed factor, double or mixed, is checked by its first solve: a miss raises CudssAccuracyError from
# the search, reworded there as the shift's factorisation failure); there the search's M products run on the device
# too (the DevicePencil's M term; with a host complex M x, E5 200 nm took ~70 ms per application). The terms are K's
# own pattern (index arrays copied: cuDSS matches them by identity) when M (and B) lie inside it (FEM), else the
# merged one. Callers with several shifts keep the pencil next to the factor (modal.ModalPencil); without one, each
# call builds its own.
# Device Krylov-Schur (eigs_device, S5b; Stewart 2001): for a matvec that runs on the GPU (solve_resonances with its own
# cuDSS factor) the Arnoldi basis stays on the device as (m + 1, n) rows: classical Gram-Schmidt twice (CGS2: both passes
# always, cuBLAS gemv on the rows seen as F-order (n, k) columns, no conjugated copies; a second pass on cancellation
# only cost a host read each time, and Arnoldi on a shift-invert map cancels on almost every step: em_modes 4857 reads
# for 2429 applications), the next unit row normalised on the device. Around a host matvec ONE packed read per
# application into pinned memory: coefficients, |w|^2 and the next row itself (the vector the host solve needs: no
# asnumpy of its own); on a device matvec (E4, _expand_device) the H columns and |w|^2 stay in device rows and are read
# once per expansion (m - keep steps; a breakdown found there redoes the steps after its column on a fresh direction;
# the time recipe prices Sync(1 / (m - keep)) per application). Per restart the host
# takes the complex Schur form of the small H[:m, :m], moves the `keep` largest |Ritz values| to the front (LAPACK trsen
# by position), tests ARPACK's criterion on the Ritz estimates |b Q y| and keeps V Q[:, :keep] (device products by
# column chunks of KRYLOV_CHUNK_BYTES, in place: no (keep, n) temporary; likewise the Ritz vectors).
# Host ARPACK streamed its n x m complex128 basis several times per step (Mie sphere, 6.5e4 unknowns, m 80 / 160: ~15
# ms of ~45 ms per application) and moved one vector each way. A widening (solve_resonances: too few non-PML
# resonances; em_modes' cross-section solves through eigs_resumable) resumes from the earlier decomposition instead of a
# new start vector (S5a), in place on rows the first pass reserved (reserve_basis; without them a second basis is
# copied next to the first). `eigs` itself runs it too
# (device_arnoldi_fits): on a caller's device_matvec (a cuDSS solve: device_factor_matvec), else on a gpu runtime
# (device_arnoldi, model runtimes) around the host matvec (SuperLU, line-block), one vector transfer each way, only
# from HOST_MATVEC_DEVICE_MIN_ENTRIES basis entries: host ARPACK costs 2-5 ns per basis entry and application, the device
# path a fixed cost per application that grew with the host solve between reads (the GPU idles there: the read after
# a 0.5 ms solve took ~0.15 ms, after a 30 ms one ~6.6 ms; 15:51 profiles, three reads per application then).
# One start vector shows one copy of a degenerate eigenvalue: _probe looks for the others (block_krylov, "Copies").
# Host Krylov-Schur: block_krylov (eigsh_shifted, eigs_shifted, eigs, eigs_host; a widening resumes it), and
# _HostKrylovSchur, the same algorithm as on the device on numpy rows, for the judged searches of wanted_pairs. scipy's
# ARPACK served the host until 2026-12: it showed one copy (silently), restarted a widening from a new start and
# stopped the pairs of an elastic pencil by an absolute floor (relative residuals up to 5e-8).
# labels of the recipe's run-time items (time_estimate), named by the solve methods whose steps they price
# (core.solve_method.MethodStep.work)
APPLICATIONS_ITEM = 'Arnoldi operator applications'
FACTORISATIONS_ITEM = 'shift-invert factorisations'
PENCIL_SETUP_ITEM = 'shift pencil set-up (terms on one pattern)'   # a FEM pencil's ShiftPencil (priced in some runs)
PLAN_ITEM = 'cuDSS plan'                                           # an own cuDSS factor's plan (priced in some runs)
# a count shift on an eigenvalue (singular factor) is retried once at sigma (1 + this)
COUNT_SHIFT_NUDGE = 1e-9
# ShiftPencils with fewer stored entries keep the host route on cuDSS too (factorize_host: host equilibration,
# asymmetry check, plan reuse by previous=; host M products): a DevicePencil's upload + device symmetry check (several
# syncs) cost tens of ms per pencil (eigen_inertia_count, 600 unknowns: 0.65 -> 2.1 s with one per call), the host
# route ~40 ns per entry per shift (E7). A guess between the two; ArpackShiftInvertSolver.device_pencil_min_entries
# overrides it per runtime (selftests: 0)
DEVICE_PENCIL_MIN_ENTRIES = 200_000


class ShiftInertia(NamedTuple):
    """Eigenvalues below sigma of a symmetric pencil (n_negative of K - sigma M); exact False for a float32 factor."""
    sigma: float
    n_below: int
    exact: bool


def pattern_combination(matrices, coefficients):
    """Host CSR sum_i c_i A_i keeping every stored entry (explicit zeros too): its pattern never depends on the
    coefficients (cuDSS plan reuse across shifts; the solvers twin of fem.assembly.pattern_sum)."""
    import scipy.sparse
    parts = [matrix.tocoo() for matrix in matrices]
    dtype = np.result_type(*(part.dtype for part in parts), *(np.asarray(value).dtype for value in coefficients))
    data = np.concatenate([part.data.astype(dtype) * coefficient for part, coefficient in zip(parts, coefficients)])
    rows = np.concatenate([part.row for part in parts])
    columns = np.concatenate([part.col for part in parts])
    combined = scipy.sparse.coo_matrix((data, (rows, columns)), shape=parts[0].shape).tocsr()
    combined.sum_duplicates()
    return combined


def doubled_hermitian(operator):
    """The real symmetric canonical CSR [[A, -B], [B, A]] of a canonical complex Hermitian CSR A + j B: every eigenvalue
    twice, an LDL^T as large as the complex LU, and signs of the pivots that a library tells. Its pattern follows the
    operator's alone (every stored entry kept)."""
    import scipy.sparse
    n_rows, n_entries = int(operator.shape[0]), int(operator.data.size)
    starts = np.asarray(operator.indptr, dtype=np.int64)
    rows, entries = csr_rows(starts), np.arange(n_entries)
    left, right = entries + starts[rows], entries + starts[rows + 1]   # of a row: its A or B part, then the other
    data, indices = np.empty(4 * n_entries), np.empty(4 * n_entries, dtype=np.int64)
    for offset, first, second in ((0, operator.data.real, -operator.data.imag),
                                  (2 * n_entries, operator.data.imag, operator.data.real)):
        data[offset + left], data[offset + right] = first, second
        indices[offset + left], indices[offset + right] = operator.indices, operator.indices + np.int64(n_rows)
    doubled = scipy.sparse.csr_matrix((data, indices, np.concatenate([2 * starts, 2 * n_entries + 2 * starts[1:]])),
                                      shape=(2 * n_rows, 2 * n_rows))
    doubled.has_canonical_format = True
    return doubled


class HermitianFactor:
    """A real factor of doubled_hermitian(H) in the place of a complex one of H: solves H x = b and tells H's inertia;
    everything else (sizes, precision, back end) is the real factor's."""

    def __init__(self, factor, n_unknowns):
        self.factor, self.n_unknowns = factor, int(n_unknowns)
        self.description = f"{getattr(factor, 'description', 'SuperLU')} of the real operator of twice the rows"

    def __getattr__(self, name):
        if name == 'factor':   # not built yet (copy, pickle)
            raise AttributeError(name)
        return getattr(self.factor, name)

    def solve_host(self, rhs):
        solution = self.factor.solve_host(np.concatenate([np.real(rhs), np.imag(rhs)]))
        return solution[:self.n_unknowns] + 1j * solution[self.n_unknowns:]

    def solve_host_block(self, rhs):
        solution = self.factor.solve_host_block(np.concatenate([np.real(rhs), np.imag(rhs)]))
        return solution[:self.n_unknowns] + 1j * solution[self.n_unknowns:]

    def inertia(self):
        """(n_positive, n_negative) of H, None when the real factor has none or a pair of pivots was split."""
        counts = self.factor.inertia()
        return None if counts is None or any(count % 2 for count in counts) else tuple(int(n) // 2 for n in counts)

    def release(self) -> None:
        release_factor(self.factor)


def _shift_factor_error(error, sigma) -> CudssAccuracyError:
    """The CudssAccuracyError of a shift factor that missed its accuracy check in the search (factorize_pencil
    defers a refreshed factor's check to its first solve), worded as the factorisation failure it is."""
    return CudssAccuracyError(f'the cuDSS factorisation of K - sigma M at sigma = {sigma:.6g} failed its accuracy check '
                              f'(made at its first solve, inside the search): {error}')


MERGE_COLD_ENTRIES = 2_000_000   # pattern entries from which the numba row merge runs although numba is not loaded yet


def _merge_positions_host(base_indptr, base_indices, indptr, indices, positions) -> None:
    """numpy form of the row merge (its arguments): positions[e] = slot of entry e of (indptr, indices) in the base
    pattern, -1 outside it (one searchsorted of row * n + column keys; both canonical, same row count)."""
    n_columns = max(int(base_indices.max()) if base_indices.size else 0, int(indices.max()) if indices.size else 0) + 1
    base_keys = csr_rows(base_indptr) * n_columns + base_indices
    keys = csr_rows(indptr) * n_columns + indices
    if not base_keys.size:
        positions[...] = -1
        return
    found = np.minimum(np.searchsorted(base_keys, keys), base_keys.size - 1)
    positions[...] = np.where(base_keys[found] == keys, found, -1)


def _merge_positions_numba(numba):
    """Row-parallel merge of each row's sorted columns into the base row's (cost ~ both entry counts)."""
    @numba.njit(parallel=True, cache=True)
    def merge(base_indptr, base_indices, indptr, indices, positions):
        for prange_row in numba.prange(indptr.size - 1):
            row = np.int64(prange_row)
            slot = np.int64(base_indptr[row])
            end = np.int64(base_indptr[row + 1])
            for entry in range(indptr[row], indptr[row + 1]):
                column = indices[entry]
                while slot < end and base_indices[slot] < column:
                    slot += 1
                if slot < end and base_indices[slot] == column:
                    positions[entry] = slot
                else:
                    positions[entry] = -1
    return merge


def merge_positions(base_indptr, base_indices, indptr, indices, numba=None) -> np.ndarray:
    """Int64 slot in the base pattern of every stored entry of a canonical CSR pattern (same rows), -1 outside it; numba
    None: the numba twin once numba is loaded or from MERGE_COLD_ENTRIES base entries, True / False force one."""
    import sys
    from ..core.kernels import host_twin
    twin = host_twin('solvers.pattern_merge', _merge_positions_host, _merge_positions_numba)
    if numba is None:
        numba = 'numba' in sys.modules or base_indices.size >= MERGE_COLD_ENTRIES
    positions = np.empty(len(indices), dtype=np.int64)
    (twin if numba else twin.cpu)(np.asarray(base_indptr), np.asarray(base_indices), np.asarray(indptr),
                                  np.asarray(indices), positions)
    return positions


# stored mass entries from which a host ShiftPencil hands ARPACK the numba row-parallel M product instead of the scipy
# CSR (one thread; ~16 ms per product at 8e6 entries); below, scipy's call overhead is the smaller cost
MASS_PRODUCT_MIN_ENTRIES = 1_000_000


def _csr_product_host(indptr, indices, data, vector, out) -> None:
    """numpy form of the row-parallel CSR product (its arguments): out = A x by scipy."""
    import scipy.sparse
    n_rows = int(indptr.size) - 1
    out[...] = scipy.sparse.csr_matrix((data, indices, indptr), shape=(n_rows, vector.size)) @ vector


def _csr_product_numba(numba):
    """out[i] += sum_k data[k] x[indices[k]] over row i (prange over rows; out zeros on entry; real or complex)."""
    @numba.njit(parallel=True, cache=True)
    def product(indptr, indices, data, vector, out):
        for prange_row in numba.prange(indptr.size - 1):
            row = np.int64(prange_row)
            total = out[row]   # zeros from the caller: the output dtype
            for entry in range(indptr[row], indptr[row + 1]):
                total += data[entry] * vector[indices[entry]]
            out[row] = total
    return product


def _values_on_pattern(base, matrix):
    """Values of a canonical CSR on the canonical pattern of `base` (zeros elsewhere), None when one of its stored
    entries lies outside that pattern (FEM: the mass pattern lies inside the stiffness one)."""
    positions = merge_positions(base.indptr, base.indices, matrix.indptr, matrix.indices)
    if positions.size and int(positions.min()) < 0:
        return None
    values = np.zeros(base.indices.size, dtype=matrix.dtype)
    values[positions] = matrix.data
    return values


class ShiftPencil:
    """Host terms (K_1, ..., K_m, M) of K - sigma M = sum_i a_i K_i - sigma M on one canonical CSR pattern (a real term
    float64 in a complex pencil too), their diagonals, M itself (dtype, for host products) and, on a cuDSS
    factorization with at least device_min_entries stored entries, their DevicePencil (else device None: the host
    route); symmetric_known: the caller vouches that every term is (complex) symmetric, so no symmetry check is made
    (device or host route)."""

    def __init__(self, stiffness_terms, mass, dtype, symmetric, device_runtime=None, device_min_entries=0,
                 symmetric_known=False):
        self.dtype = np.dtype(dtype)
        self.symmetric = bool(symmetric)   # the symmetric (LDL^T) request of every shifted operator
        self.symmetric_known = self.symmetric and bool(symmetric_known)
        self.n_stiffness_terms = len(stiffness_terms)
        self.mass = mass.tocsr().astype(self.dtype, copy=False)
        self.n_rows = int(self.mass.shape[0])
        # real terms stay float64 in a complex pencil (a real M or K: half the DevicePencil term bytes); the
        # combination, its diagonals and the device refresh promote per shift
        sources = list(stiffness_terms) + [mass]
        dtypes = [self.dtype if self.dtype.kind != 'c' or np.iscomplexobj(term.data) else np.dtype(np.float64)
                  for term in sources]
        matrices = [canonical_csr(term, dtype) for term, dtype in zip(sources, dtypes)]
        base = matrices[0]
        term_values = [base.data] + [_values_on_pattern(base, matrix) for matrix in matrices[1:]]
        if any(values is None for values in term_values):   # an entry outside the first term's pattern: merge them all
            terms = [pattern_combination(matrices, [float(index == position) for index in range(len(matrices))])
                     for position in range(len(matrices))]   # the same COO entries: one pattern, explicit zeros kept
            base = terms[0]
            term_values = [term.data if dtype.kind == 'c' else np.ascontiguousarray(term.data.real, dtype=np.float64)
                           for term, dtype in zip(terms, dtypes)]   # the merge promoted every term to one dtype
        # own index arrays: cuDSS matches a refreshed pattern by their identity (never modified in place), so a caller
        # changing its K afterwards cannot alias them; base.data is read, never modified
        self.indptr, self.indices = base.indptr.copy(), base.indices.copy()
        self.term_values = term_values
        rows = np.arange(self.n_rows, dtype=np.int64)
        positions = merge_positions(base.indptr, base.indices, np.arange(self.n_rows + 1, dtype=np.int64), rows)
        stored = positions >= 0
        safe = np.where(stored, positions, 0)
        self.diagonals = [np.where(stored, values[safe], 0) if values.size else np.zeros(self.n_rows, self.dtype)
                          for values in term_values]
        self.device = (None if device_runtime is None or self.indices.size < device_min_entries else
                       device_runtime.device_pencil(self.indptr, self.indices, self.term_values, symmetric=symmetric,
                                                    symmetric_known=self.symmetric_known))
        self._device_mass = None

    def drop_device(self) -> None:
        """Forget the DevicePencil (a runtime fell back to SuperLU): host route and host M products from now on."""
        self.device = self._device_mass = None

    def mass_product(self, vector, numba=None) -> np.ndarray:
        """Host M x of a flat vector by the row-parallel CSR product (host twin 'solvers.csr_product'; scipy's is one
        thread: ~16 ms per product of a 3D P2 vector mass, 116 per eigsh); numba False: the numpy twin (scipy)."""
        from ..core.kernels import host_twin
        twin = host_twin('solvers.csr_product', _csr_product_host, _csr_product_numba)
        vector = np.ascontiguousarray(np.asarray(vector).reshape(-1))
        out = np.zeros(self.n_rows, dtype=np.result_type(self.mass.dtype, vector.dtype))
        mass = self.mass
        (twin.cpu if numba is False else twin)(mass.indptr, mass.indices, mass.data, vector, out)
        return out

    def device_mass(self):
        """M on its own pattern on the device (the host M uploaded once, device_matrices.device_matrix: a real M float64
        also in a complex pencil, applied to complex vectors without a complex copy; on a symmetric DevicePencil its
        strict lower triangle + diagonal; a diagonal M its vector; memory: device_matrix_bytes): a vector FEM mass
        stores a third of the pencil pattern's entries, and mirroring the lower-stored M term to the full pencil
        pattern (DevicePencil.full_term) costs six int64 arrays of that pattern while it is built."""
        if self._device_mass is None:
            symmetric = self.device.symmetric if self.device is not None else self.symmetric_known
            self._device_mass = device_matrix(self.mass, symmetric=symmetric)
        return self._device_mass

    def mass_operator(self):
        """M for scipy: the host CSR (from MASS_PRODUCT_MIN_ENTRIES stored entries with numba a LinearOperator of the
        row-parallel product, mass_product), or on a DevicePencil a LinearOperator whose product runs on the device."""
        if self.device is None:
            from ..core.kernels import numba_available
            if self.mass.nnz < MASS_PRODUCT_MIN_ENTRIES or not numba_available():
                return self.mass
            import scipy.sparse.linalg
            return scipy.sparse.linalg.LinearOperator((self.n_rows, self.n_rows), dtype=self.dtype,
                                                      matvec=self.mass_product)
        import cupy as cp
        import scipy.sparse.linalg
        device_mass = self.device_mass()
        return scipy.sparse.linalg.LinearOperator((self.n_rows, self.n_rows), dtype=self.dtype,
                                                  matvec=lambda vector: cp.asnumpy(device_mass @ cp.asarray(vector)))

    def coefficients(self, stiffness_coefficients, sigma) -> tuple:
        """(a_1, ..., a_m, -sigma); stiffness_coefficients None = every a_i 1."""
        if stiffness_coefficients is None:
            stiffness_coefficients = (1.0,) * self.n_stiffness_terms
        if len(stiffness_coefficients) != self.n_stiffness_terms:
            raise ValueError(f'ShiftPencil: {len(stiffness_coefficients)} stiffness coefficients for '
                             f'{self.n_stiffness_terms} terms')
        return (*stiffness_coefficients, -float(sigma))

    def operator(self, coefficients):
        """Host CSR of sum_k c_k X_k on the shared pattern (its index arrays shared, never modified)."""
        import scipy.sparse
        dtype = np.result_type(self.dtype, *(np.asarray(coefficient).dtype for coefficient in coefficients))
        values = np.zeros(self.indices.size, dtype=dtype)
        for coefficient, term in zip(coefficients, self.term_values):
            if coefficient != 0:
                values += coefficient * term
        operator = scipy.sparse.csr_matrix((values, self.indices, self.indptr), shape=(self.n_rows, self.n_rows))
        operator.has_canonical_format = True
        return operator

    def row_scale(self, coefficients):
        """cuDSS equilibration (|diag sum a_i K_i| + |sigma| |diag M|)^-1/2 (cannot cancel, unlike |diag(K - sigma M)|)."""
        stiffness_diagonal = sum(coefficient * diagonal
                                 for coefficient, diagonal in zip(coefficients[:-1], self.diagonals[:-1]))
        pencil_diagonal = np.abs(stiffness_diagonal) + abs(coefficients[-1]) * np.abs(self.diagonals[-1])
        return 1.0 / np.sqrt(np.where(pencil_diagonal > 0.0, pencil_diagonal, 1.0))

# factorize_host: host SuperLU, cuDSS on the GPU (solvers.cudss_factor) in double precision, or its complex64 factor with
# float64 refinement (only roles whose setting_choices accept it: callers that ask for loose solves, em_fdfd_3d).
# 'auto' (B1a): the role's auto_back_ends[grid] on the gpu with nvmath-python (schema.auto_back_end_values, marked by
# sparse_direct.AUTO_BACK_END_KEY: the runtime then falls back to SuperLU on a cuDSS refusal, B1b), else SuperLU
# (on the cpu backend PARDISO / MUMPS by size and kind: AUTO_EIGEN_MIN_UNKNOWNS).
# Host direct factorizations (solvers.host_direct: MUMPS / MKL PARDISO, + _mixed): opt-in like cuDSS, on both backends;
# factorize_host returns a HostDirectFactorization (host solves, LDL^T of a symmetric request, inertia from the
# library's pivots); a refusal of a chosen one raises (no fallback); *_mixed below mixed_min_unknowns factors in double
# (S5c).
FACTORIZATIONS = ('auto', 'superlu', 'cudss', 'cudss_mixed') + HOST_DIRECT_FACTORIZATIONS
CUDSS_FACTORIZATIONS = ('cudss', 'cudss_mixed')
LDLT_FACTORIZATIONS = CUDSS_FACTORIZATIONS + HOST_DIRECT_FACTORIZATIONS   # an own factor honouring symmetric /
                                                                         # symmetrizer / row_scale (SuperLU: LU)
MIXED_FACTORIZATIONS = ('cudss_mixed',) + HOST_DIRECT_MIXED_BACK_ENDS   # a float32 / complex64 factor + refinement
# 'auto' of a model runtime on the cpu backend with PARDISO, else MUMPS, installed (host_direct.automatic_library;
# schema.auto_back_end_values marks it by AUTO_BY_SIZE_KEY) takes that library from AUTO_EIGEN_MIN_UNKNOWNS rows on,
# else SuperLU (auto_eigen_takes_library). Measured as sparse_direct.AUTO_HOST_MIN_UNKNOWNS (one thread), one factor +
# 50 solves, SuperLU's time over the library's:
# - 3D, LDL^T: 1.0 - 1.9 (MUMPS) and 1.1 - 2.5 (PARDISO) at 4e3 - 9e3 rows, 1.7 - 3 and 2 - 4.4 at 1.6e4 - 3e4, 1.7 -
#   3.4 and 2.2 - 5 above; the general LU of a Bloch phase 1.0 - 1.3 at 6e3 - 9e3, 1.4 - 2.8 at 1.2e4 - 2.5e4
# - 2D, LDL^T: PARDISO 0.8 - 1.2 at 1e4, 1 - 2 from 3e4; MUMPS 0.55 - 0.95 below 1e5 (two components 0.85 - 1.0), 0.7 -
#   1.06 above. A general LU gained 1.2 - 2.3 there with PARDISO, but lost on a fast 24-thread desktop: SuperLU
# pardiso_mixed never: its refinement makes a solve slower than the double factor's.
AUTO_BY_SIZE_KEY = 'factorization_by_size'
AUTO_EIGEN_MIN_UNKNOWNS = {   # library: {(dimensions, symmetric): rows}; a kind not listed: SuperLU at any size
    'pardiso': {(2, True): 15_000, (3, True): 5_000, (3, False): 10_000},
    'mumps': {(2, True): 100_000, (3, True): 5_000, (3, False): 10_000}}
SCIPY_DEFAULT_BASIS = 20   # scipy eigs ncv default: min(n, max(2 k + 1, 20))
# Arnoldi / Lanczos restarts of eigs / eigsh_shifted / eigsh_inverse: converging solves need tens; scipy's own default
# 10 n let a solve whose rounding noise exceeds the tolerance (a shift on a resonance) run uninterruptibly for minutes
# (one host call: a GUI stop waits). Unconverged: the converged part with converged False (callers warn). Direct scipy
# shift-invert calls outside the runtime import it (bor_ports, slab_modes)
MAX_RESTARTS = 300
# eigsh_shifted factors and runs eigsh at sigma = shift (1 + this): a target exactly on a resonance would give a
# (near-)singular factor; 1e-4 bounds the rounding amplification along it (as physics/em/conical). A zero shift stays 0:
# no offset scale is safe there (slender solids have lambda_1 / lambda_max ~ 1e-10), and the rigid checks keep K SPD.
EIGSH_SHIFT_RELATIVE_OFFSET = 1e-4
# run-time estimate guess: operator applications per eigen solve = this x the Arnoldi basis (shift-invert near the
# wanted eigenvalues converges in a few restarts; calibrate from summary operator_applications / eigen_solves). A
# caller whose search is a Krylov-Schur run passes SolverWork.restarts instead: the count is then the code's own
# (krylov_schur_applications) and only the restarts are guessed
APPLICATIONS_PER_BASIS_GUESS = 2.5
# a real symmetric pencil (eigsh, Lanczos) near the shift converges on its first pass: ~ basis + 1 applications
# (om_bor_sphere_expansion solid: 21 at scipy's default basis 20)
LANCZOS_APPLICATIONS_PER_BASIS = 1.1
# cuDSS run-time recipe (3D curl-curl only), fitted on an RTX 3050 8 GiB (fused 206 GB/s, gemm 116 GFLOP/s) to
# cudss_mixed LDL^T runs of the eighth nanobeam (1.4e5-5.2e5 unknowns, graded) and the Mie sphere (2.2e5, uniform):
# factor + operator device bytes ~ CUDSS_BYTES_PER_UNKNOWN n (n / CUDSS_REFERENCE_UNKNOWNS)^CUDSS_BYTES_GROWTH (within
# 5 %, the Mie +25 %); one complex64 solve streams CUDSS_SOLVE_READS x those bytes (L twice + the operator: 8-45 ms,
# within 8 %); factorise ~ gemm-equivalent CUDSS_FACTOR_FLOPS (n / reference)^CUDSS_FACTOR_GROWTH (0.45-3.1 s, within
# 6 %); the host plan (METIS + symbolic) ~ CUDSS_PLAN_HOST_BYTES host-stream bytes per unknown (2.2-6.8 s, +-30 %).
# Double precision (Mie, LDL^T): 1.84 x the bytes, 12.3 x the factorise time.
CUDSS_REFERENCE_UNKNOWNS = 2.64e5
CUDSS_BYTES_PER_UNKNOWN = 6089.0
CUDSS_BYTES_GROWTH = 0.24
CUDSS_SOLVE_READS = 2.5
CUDSS_FACTOR_FLOPS = 1.41e11
CUDSS_FACTOR_GROWTH = 1.45
CUDSS_PLAN_HOST_BYTES = 2.0e5
CUDSS_DOUBLE_BYTES = 1.84
CUDSS_DOUBLE_FACTOR_TIME = 12.3
# a real factor (solid_mechanics_3d LDL^T) over the complex fit: half the value bytes, a quarter of the multiply-adds
# (uncalibrated; first piezo LN run, 5.9e5 unknowns: factorise 17.2 s)
CUDSS_REAL_BYTES = 0.5
CUDSS_REAL_FACTOR_TIME = 0.25
# complex64 solves per solve of cudss_mixed in the recipe: the eigenfrequency polish path (1 refinement step: 2)
CUDSS_MIXED_SOLVES_PER_SOLVE = 2.0
# S5c: a cudss_mixed request of a model runtime (definition._create_arpack) factors operators below this many unknowns
# in double. A mixed solve reads the bytes of a double one (complex64 solve + refinement solve) plus ~1-6 ms of
# refinement launches / syncs (GMRES-IR), so mixed pays only through its cheaper factorisation: em3d_fdfd_bragg_cell
# (468 unknowns, LU) took 14 ms per application, its cuDSS solves 0.25 ms. From the CUDSS_* fit, at 2e4 3D unknowns
# the double factorisation costs ~0.3 s more and ~600 solves save ~0.9 s; the Mie sphere (6.5e4) still gains from
# mixed (~3 s less factorisation). A guess between the two (uncalibrated); script runtimes keep 0 (mixed as asked).
MIXED_EIGEN_MIN_UNKNOWNS = 20_000
# S5b: device Krylov-Schur (eigs_device): the smallest unknowns / basis ratio it runs at (else on the host)
DEVICE_ARNOLDI_MIN_RATIO = 4
# eigs around a host matvec: the device Krylov-Schur from this many basis entries n (m + 1). 15:51 profiles (three reads
# per application, host SuperLU), device vs host ARPACK ms per application: em_fdtd_3d ports 2.2e5 1.8 vs 1.05,
# em_eme_3d 2.4e5 2.2 vs 0.48, em_modes 5.9e5 5.2 vs 3.0, em_modes triangles 1.45e6 27 vs 7.4 (30 ms solves),
# heat_noise 1.6e6 3.6 vs 5.9: only the last gained. Refit after a run of the one-read path (it may move far down)
HOST_MATVEC_DEVICE_MIN_ENTRIES = 1_500_000
_BREAKDOWN_SEED = 17   # a random direction after an invariant Krylov subspace (deterministic)
KRYLOV_CHUNK_BYTES = 8 * 2 ** 20   # device scratch of one column chunk of the restart / Ritz products (_column_chunks)
# E6: BLAS threads of a host Arnoldi run (host ARPACK, host Krylov-Schur, the dense whole-space eig) on at most
# HOST_ARPACK_BLAS_MAX_UNKNOWNS unknowns, unless its factor is MUMPS / PARDISO (not measured); 0 = the libraries'
# default. Threaded BLAS on short vectors spins more than it computes. Measured 2026-12-01
# (.temp_scratchpad superlu_solve_blas_timing: scipy eigs of 6 modes on SuperLU factors, 24-thread Raptor Lake, MKL 16
# threads), per application: 1 thread 1.4 - 2.2x faster at 1.5e3 - 1.2e4 unknowns (loaded machine 1.6 - 3.2x), 1.2x
# (1.3 - 1.4x) at 1.6e4 - 2.7e4, but 0.85 - 0.96x on the 2D FDFD / mode operators of 3.6e4 - 1.6e5: ARPACK's
# orthogonalisation of longer vectors gains from threads (their solves still run at 1: sparse_direct.superlu_solve)
HOST_ARPACK_BLAS_THREADS = 1
HOST_ARPACK_BLAS_MAX_UNKNOWNS = 30_000
# E5: share (by norm) of a seeded random vector added to a warm ARPACK start (earlier modes as v0), so an eigenvector
# the warm start lacks still has a component (missed-mode guard)
WARM_START_RANDOM_SHARE = 0.1
MISS_CHANCE = 1e-5         # that the probe of a search overlooks a copy of a degenerate eigenvalue (miss_limit)
PROBE_STEPS = 4            # Arnoldi steps between two looks of a device probe (_KrylovSchur._probe)
PROBE_SHARE = 1e-2         # a probe that had to restart: the residual at which its best theta outside is known
COPY_DISTANCE = 1.5e-8     # sqrt(eps): relative distance of values taken for copies of one


def host_blas_limit(n_unknowns, factorization=None):
    """Context of a host Arnoldi run on n_unknowns (E6): every BLAS pool at HOST_ARPACK_BLAS_THREADS while that is > 0,
    n_unknowns <= HOST_ARPACK_BLAS_MAX_UNKNOWNS and the factorization name (None: a SuperLU factor) is no MUMPS /
    PARDISO one (host_direct.limited_blas_threads), else nothing changes."""
    from .host_direct import HOST_DIRECT_FACTORIZATIONS, limited_blas_threads
    limited = int(n_unknowns) <= HOST_ARPACK_BLAS_MAX_UNKNOWNS and factorization not in HOST_DIRECT_FACTORIZATIONS
    return limited_blas_threads(HOST_ARPACK_BLAS_THREADS if limited else 0)


@functools.lru_cache(maxsize=None)
def _arpack_takes_rng() -> bool:
    import scipy.sparse.linalg
    return 'rng' in inspect.signature(scipy.sparse.linalg.eigsh).parameters


def arpack_start(n_unknowns, start_vector=None, dtype=np.float64) -> dict:
    """Keywords of every scipy eigsh / eigs call, so that two runs give the same digits: v0 = start_vector, or for None
    a seeded one in place of scipy's random one, and in a scipy that takes it a seeded rng (the vector ARPACK asks for
    when its basis breaks down)."""
    random = np.random.default_rng(_BREAKDOWN_SEED)
    if start_vector is None:
        start_vector = random.uniform(-1.0, 1.0, n_unknowns).astype(dtype)
        if np.issubdtype(dtype, np.complexfloating):
            start_vector += 1j * random.uniform(-1.0, 1.0, n_unknowns)
    start = {'v0': np.ascontiguousarray(start_vector, dtype=dtype)}
    return {**start, 'rng': random} if _arpack_takes_rng() else start


def guarded_start_vector(warm, seed, real=False):
    """ARPACK v0 of a warm start (E5): warm + WARM_START_RANDOM_SHARE ||warm|| r / ||r|| (r seeded normal, float64 when
    real, else complex128); None for a None or vanishing warm vector."""
    if warm is None:
        return None
    warm = np.asarray(warm)
    norm = float(np.linalg.norm(warm))
    if not norm > 0.0:
        return None
    random = np.random.default_rng(seed)
    noise = (random.standard_normal(warm.size) if real
             else random.standard_normal(warm.size) + 1j * random.standard_normal(warm.size))
    return warm.ravel() + (WARM_START_RANDOM_SHARE * norm / float(np.linalg.norm(noise))) * noise


def field_sizes(matvec, fields, start) -> np.ndarray:
    """(n,) typical size of each unknown's field in the leading eigenvectors of a host `matvec` (geometric mean over two
    applications to the random vector `start`: about 0 Hz one of them swaps the parts of (u, omega u)); fields: (n,)
    field number of each unknown. A general map is searched in the 2-norm of its vectors: where fields of different
    units differ by 1e6, so do their errors, and rounding alone moves an eigenvalue by many linewidths. Such a caller
    searches D^-1 S D, D = these sizes, and multiplies the vectors by D."""
    vector, sizes = np.asarray(start), 1.0
    for _ in range(2):
        vector = matvec(vector)
        if not np.all(np.isfinite(vector)):
            raise RuntimeError('a solve of the eigenvalue search returned numbers that are not finite')
        vector = vector / (float(np.max(np.abs(vector))) or 1.0)
        found = np.sqrt(np.bincount(fields, np.abs(vector) ** 2) / np.maximum(np.bincount(fields), 1))
        sizes = sizes * np.where(found > 1e-30, found, 1.0)   # a field that stays 0: any size
    return np.sqrt(sizes)[fields]


def mass_sizes(mass, stiffness=None):
    """(n,) sizes of the unknowns for a search of a general map (K - sigma M)^-1 M: |M_ii|^-1/2, so that the 2-norm of
    its vectors is the one of M (edge and node values, translations and rotations, elements of very different size);
    massless unknowns by |K_ii| on the same scale. None where M has no diagonal entry. mass: scipy sparse or (n,)."""
    def diagonal(matrix):
        return np.abs(matrix.diagonal() if hasattr(matrix, 'tocsr') else np.asarray(matrix))
    weights = diagonal(mass)
    massive = weights > 0.0
    if not massive.any():
        return None
    if not massive.all():
        replaced = np.zeros_like(weights) if stiffness is None else diagonal(stiffness)
        both = massive & (replaced > 0.0)
        scale = float(np.median(weights[both] / replaced[both])) if both.any() else 0.0
        weights = np.where(massive, weights, scale * replaced)
        weights[weights <= 0.0] = float(np.median(weights[massive]))
    return 1.0 / np.sqrt(weights)


def device_arnoldi_fits(n_unknowns, basis_size, host_matvec=False) -> bool:
    """True when eigs runs the device Krylov-Schur for a basis of basis_size (CPU, estimators too): n_unknowns >=
    DEVICE_ARNOLDI_MIN_RATIO x (basis + 1), around a host matvec also n (basis + 1) >= HOST_MATVEC_DEVICE_MIN_ENTRIES."""
    rows = int(basis_size) + 1
    if int(n_unknowns) < DEVICE_ARNOLDI_MIN_RATIO * rows:
        return False
    return not host_matvec or float(n_unknowns) * rows >= HOST_MATVEC_DEVICE_MIN_ENTRIES


def arnoldi_basis_bytes(n_unknowns, basis_size, backend, device_matvec=False, real=False, single_basis=False):
    """(on_device, bytes) of an eigs caller's Arnoldi basis (memory estimators): the device Krylov-Schur's (basis + 1)
    complex128 rows + its product and packed-read vectors on the gpu backend when device_arnoldi_fits (device_matvec: a
    cuDSS solve; single_basis: complex64 rows and vectors + the complex128 operand the matvec gets), else the host
    basis and the working rows of a search of one vector (block_krylov; real: float64, eigs(real=True))."""
    from .block_krylov import WORK_BLOCKS
    on_device = backend == 'gpu' and device_arnoldi_fits(n_unknowns, basis_size, host_matvec=not device_matvec)
    rows = int(basis_size) + (3 if on_device else 1 + WORK_BLOCKS)
    if on_device and single_basis:
        return on_device, (8 * rows + 16) * int(n_unknowns)
    return on_device, rows * (8 if real and not on_device else 16) * int(n_unknowns)


def device_factor_matvec(factorization, mass, symmetric=False, **solve_options):
    """cupy matvec x -> factorization.solve(B x, **solve_options) of a cuDSS factor for eigs(device_matvec=), None for
    any other factor (SuperLU, line-block: host solves only). B (host scipy sparse, or a 1D diagonal) goes to the device
    on first use as device_matrices.device_matrix: real values float64 (a complex B with zero imaginary parts too), a
    diagonal B as its vector, symmetric (B^T = B, probed: ValueError) as its strict lower triangle + diagonal; memory:
    device_matrix_bytes."""
    if not is_cudss_factor(factorization):
        return None
    device_mass = []

    def apply(vector):
        if not device_mass:
            device_mass.append(device_matrix(mass, symmetric=symmetric))
        return factorization.solve(device_mass[0] @ vector, **solve_options)
    return apply


def arnoldi_basis_size(n_wanted, n_unknowns, subspace_size=0, default_basis=0) -> int:
    """Arnoldi vectors a search keeps for n_wanted eigenpairs (CPU, memory estimators): the subspace_size setting raised
    to n_wanted + 2, else the caller's default_basis (likewise), else scipy's default; at most n_unknowns."""
    if subspace_size or default_basis:
        return int(min(n_unknowns, max(int(subspace_size or default_basis), int(n_wanted) + 2)))
    return int(min(n_unknowns, max(2 * int(n_wanted) + 1, SCIPY_DEFAULT_BASIS)))


def krylov_schur_keep(n_wanted, basis_size) -> int:
    """Schur vectors a Krylov-Schur restart keeps (_KrylovSchur and the time recipe): the wanted ones and half of the
    rest, at least n_wanted + 1, at most basis_size - 1."""
    n_wanted, basis_size = int(n_wanted), int(basis_size)
    return min(basis_size - 1, max(n_wanted + (basis_size - n_wanted) // 2, n_wanted + 1))


def krylov_schur_applications(n_wanted, basis_size, restarts) -> float:
    """Operator applications of one Krylov-Schur pass from a start vector (eigs_device / eigs_host): the basis expanded
    once, then its (basis - keep) dropped vectors again per restart."""
    return float(basis_size) + float(restarts) * (int(basis_size) - krylov_schur_keep(n_wanted, basis_size))


def backend_misfit(values, backend) -> str:
    """SolverType.backend_misfit of arpack_shift_invert: '' unless a cuDSS factorization is asked of the cpu backend."""
    factorization = values.get('factorization')
    if backend == 'cpu' and factorization in CUDSS_FACTORIZATIONS:
        return f"factorization '{factorization}' runs on the GPU only (use 'superlu' on the CPU backend)"
    return ''


def auto_by_size_available() -> bool:
    """Whether the size rule of 'auto' can pick a host library here (PARDISO or MUMPS installed; metadata only:
    GUI-thread safe)."""
    return bool(automatic_library())


def auto_eigen_takes_library(n_unknowns, symmetric=True, dimensions=2) -> bool:
    """Whether an 'auto' decided by size takes automatic_library() for a shifted operator of n_unknowns rows in
    `dimensions` (AUTO_EIGEN_MIN_UNKNOWNS)."""
    limits = AUTO_EIGEN_MIN_UNKNOWNS.get(automatic_library(), {})
    limit = limits.get((3 if dimensions == 3 else 2, bool(symmetric)))
    return automatic_takes_library(n_unknowns, limit, dimensions)


def auto_limits_text() -> str:
    """AUTO_EIGEN_MIN_UNKNOWNS for a help text, after 'takes ... for searches'."""
    pardiso, mumps = AUTO_EIGEN_MIN_UNKNOWNS['pardiso'], AUTO_EIGEN_MIN_UNKNOWNS['mumps']
    return (f'from {pardiso[3, True]:,} unknowns in 3D ({pardiso[3, False]:,} for an unsymmetric operator, e.g. with a '
            f'Bloch phase) and of a symmetric operator in 2D from {pardiso[2, True]:,} (PARDISO) / {mumps[2, True]:,} '
            '(MUMPS)')


def expected_factorization(values, n_unknowns, symmetric=True) -> str:
    """The factorization the resolved `values` of an eigen role take for a shifted operator of n_unknowns rows
    (estimators, CPU; {}: superlu): the size rule of an 'auto' marked by AUTO_BY_SIZE_KEY
    (hint_unknowns), else the value itself, 'superlu' for an 'auto' without the mark."""
    factorization = values.get('factorization', 'superlu')
    if factorization != 'auto':
        return factorization
    by_size = values.get(AUTO_BY_SIZE_KEY) and auto_eigen_takes_library(n_unknowns, symmetric,
                                                                        values.get(AUTO_DIMENSIONS_KEY, 2))
    return automatic_library() if by_size else 'superlu'


def _back_end_of(factorization) -> str:
    """The sparse_direct back end of a factorization name ('superlu' -> 'scipy_splu', the others alike)."""
    return 'scipy_splu' if factorization == 'superlu' else factorization


# eigen_* work counters of the private runtime's work_counters keys: (runtime key, eigen key, value before any factor)
_EIGEN_CUDSS_COUNTERS = (('cudss_factor_device_bytes', 'eigen_factor_device_bytes', 0),
                         ('cudss_permanent_bytes', 'eigen_permanent_bytes', 0),
                         ('cudss_lu_entries', 'eigen_lu_entries', 0),
                         ('cudss_refinement_steps', 'eigen_refinement_steps', 0),
                         ('cudss_double_fallbacks', 'eigen_double_fallbacks', 0),
                         ('cudss_plans', 'eigen_cudss_plans', 0),
                         ('cudss_reused_orderings', 'eigen_cudss_reused_orderings', 0),
                         ('cudss_plan_seconds', 'eigen_cudss_plan_seconds', 0.0))
_EIGEN_HOST_DIRECT_COUNTERS = (('host_direct_analyses', 'eigen_host_direct_analyses', 0),
                               ('host_direct_lu_entries', 'eigen_lu_entries', 0),
                               ('host_direct_double_fallbacks', 'eigen_double_fallbacks', 0),
                               ('host_direct_refinement_steps', 'eigen_refinement_steps', 0),
                               ('host_direct_threads', 'eigen_host_direct_threads', None),
                               ('host_direct_factor_flops', 'eigen_factor_flops', None))

_EIGEN_SUPERLU_COUNTERS = ('pivot_threshold', 'superlu_repeats', 'superlu_refined_factors')   # kept as they are


class ArpackShiftInvertSolver:
    """EigenSolver of 'arpack_shift_invert': factorize_host(A - sigma B) and eigs(matvec of (A - sigma B)^-1 B) with the
    node's tolerance (0 = machine precision), subspace size (0 = scipy's default) and factorization (FACTORIZATIONS; an
    unresolved 'auto' = superlu); keeps no factor itself. Every factorisation goes through a private SparseDirectSolver
    (its back end the factorization's, 'scipy_splu' for superlu), which counts it; the eigen_* counters remap its
    work_counters. fallback_factorization ('superlu' for a cuDSS value resolved from 'auto'): a cuDSS refusal switches
    that runtime to SuperLU for good (B1b, SparseDirectSolver.fall_back; fallback_refusal its A4 hook). auto_by_size (an
    'auto' of the cpu backend): undecided, answering 'superlu', until hint_unknowns decides once by the first operator's
    size and symmetry; a PARDISO refusal then falls back likewise. device_arnoldi (a gpu model runtime): eigs runs the
    device Krylov-Schur around host matvecs too (device_arnoldi_fits). pivoting: sparse_direct.PIVOTING."""

    def __init__(self, tolerance=0.0, subspace_size=0, label=None, factorization='superlu',
                 fallback_factorization=None, mixed_min_unknowns=0, device_arnoldi=False, auto_by_size=False,
                 pivoting='auto', block_size=0, dimensions=2):
        if not (float(tolerance) >= 0.0 and int(subspace_size) >= 0 and int(block_size) >= 0):
            raise ValueError('need tolerance, subspace_size and block_size >= 0, got '
                             f'{tolerance!r}, {subspace_size!r}, {block_size!r}')
        if factorization not in FACTORIZATIONS:
            raise ValueError(f"factorization must be one of {', '.join(FACTORIZATIONS)}, got {factorization!r}")
        if fallback_factorization not in (None, 'superlu'):
            raise ValueError(f"fallback_factorization must be None or 'superlu', got {fallback_factorization!r}")
        if auto_by_size and factorization != 'auto':
            raise ValueError(f"auto_by_size decides factorization 'auto', got {factorization!r}")
        self._auto_by_size = bool(auto_by_size)
        self.dimensions = 3 if dimensions == 3 else 2   # of its operators: the size rule of 'auto'
        self._size_pending = self._auto_by_size and auto_by_size_available()
        factorization = 'superlu' if factorization == 'auto' else factorization
        self.tolerance = float(tolerance)
        self.subspace_size = int(subspace_size)
        self.block_size = int(block_size)   # vectors solved together on a host factor (block_krylov): 0 automatic
        self.fallback_factorization = fallback_factorization
        self.pivoting = pivoting
        self.label = label if label is not None else (lambda: 'arpack_shift_invert')
        # the factorisations: cuDSS needs the gpu, the others take host matrices on either backend; the ShiftPencils'
        # DevicePencils too (factorize_pencil)
        self._flow_step = None
        self._runtime = self._private_runtime(factorization)
        self._own_factorizations = 0      # counting SuperLUs (inertia) beside the runtime's factorisations
        self._own_factor_seconds = 0.0    # their seconds and the shift combination / row scale before a factorisation
        self.n_eigen_solves = 0
        self.n_unconverged = 0
        self.operator_applications = 0
        self.total_eigen_seconds = 0.0
        self.symmetric_factor = False   # the last cuDSS / host direct factorisation is an LDL^T / Cholesky
        self.device_pencil_min_entries = DEVICE_PENCIL_MIN_ENTRIES
        self.mixed_min_unknowns = int(mixed_min_unknowns)   # S5c: cudss_mixed below this factors in double
        self.device_arnoldi = bool(device_arnoldi)
        # 'dense' (a tiny problem), 'device Krylov-Schur', 'host Krylov-Schur' or 'host Krylov-Schur, <b> vectors at a
        # time' (logs)
        self.last_arnoldi = ''
        self.largest_block = 1             # vectors of the largest block solved together
        self.single_basis_polished = 0     # complex64-basis pairs re-evaluated in float64 (polished_theta)
        self.single_basis_unpolished = 0   # far complex64-basis pairs whose quotient was refused (Ritz value kept)

    def _private_runtime(self, factorization) -> SparseDirectSolver:
        """The SparseDirectSolver behind `factorization`, falling back to fallback_factorization."""
        fallback = self.fallback_factorization
        runtime = TimedDirectSolver(back_end=_back_end_of(factorization), label=self.label,
                                    backend='gpu' if factorization in CUDSS_FACTORIZATIONS else 'cpu',
                                    fallback_back_end=None if fallback is None else _back_end_of(fallback),
                                    setting='factorization', pivoting=self.pivoting)
        runtime.flow_step = self._flow_step
        return runtime

    @property
    def flow_step(self):
        """Step key of its box (step_times), handed on to the direct solver of its factorisations."""
        return self._flow_step

    @flow_step.setter
    def flow_step(self, key):
        self._flow_step = self._runtime.flow_step = key

    def hint_unknowns(self, n_unknowns, symmetric=True) -> None:
        """Decide an undecided 'auto' (auto_by_size) from its first shifted operator, once: automatic_library()
        from AUTO_EIGEN_MIN_UNKNOWNS rows of its kind (symmetric: real or complex symmetric, by the caller's symmetrizer
        too), a refusal then falling back to SuperLU with a warning; else SuperLU. factorize_host and the shifted
        searches hint themselves; a caller that branches on `factorization` before them (symmetrizer, elimination order)
        hints first."""
        if not self._size_pending:
            return
        self._size_pending = False
        if auto_eigen_takes_library(n_unknowns, symmetric, self.dimensions):
            refusal_hook, orderings = self._runtime.fallback_refusal, self._runtime.orderings
            self.fallback_factorization = 'superlu'
            self._runtime = self._private_runtime(automatic_library())   # nothing is counted yet on the first one
            self._runtime.fallback_refusal, self._runtime.orderings = refusal_hook, orderings

    def expect_order(self, n_rows, make_order) -> None:
        """Elimination order of the operators of n_rows rows to come, for SuperLU (SuperLUOrdering.expect)."""
        self._runtime.expect_order(n_rows, make_order)

    @property
    def factorization(self) -> str:
        """The factorization in use (FACTORIZATIONS but 'auto'): the runtime's back end ('superlu' for SuperLU, also
        after a B1b fallback and while an auto_by_size runtime is undecided: hint_unknowns)."""
        back_end = self._runtime.known_back_end
        return 'superlu' if back_end == 'scipy_splu' else back_end

    @property
    def fallback_refusal(self):
        """A4: None, or a caller's hook n_unknowns -> '' (fall back) or the reason the SuperLU fallback is refused (e.g.
        em_fdfd_3d tetrahedra: the counted Nedelec fill); asked only when a fallback would happen."""
        return self._runtime.fallback_refusal

    @fallback_refusal.setter
    def fallback_refusal(self, hook):
        self._runtime.fallback_refusal = hook

    @property
    def n_superlu_factors(self) -> int:
        """Shift factorisations by host SuperLU (without the counting ones)."""
        return self._runtime.n_superlu_factors

    @property
    def superlu_rows_swapped(self) -> bool:
        return self._runtime.superlu_rows_swapped

    @property
    def n_auto_fallbacks(self) -> int:
        """B1b: 1 once a cuDSS factorization resolved from 'auto' switched to SuperLU, else 0."""
        return self._runtime.n_auto_fallbacks

    @property
    def auto_fallback(self) -> str:
        """The warning text of that switch ('' without one)."""
        return self._runtime.auto_fallback or ''

    @property
    def n_factorizations(self) -> int:
        """Shift factorisations so far (counting SuperLUs included)."""
        return self._runtime.n_factorizations + self._own_factorizations

    @property
    def total_factor_seconds(self) -> float:
        """Host wall seconds of the factorisations, their shift combinations and the counting SuperLUs."""
        return self._runtime.total_factor_seconds + self._own_factor_seconds

    @property
    def host_bytes(self) -> int:
        """L + U (library factor bytes) of the last factorisation, 0 for cuDSS (the consumer keeps the factor)."""
        return self._runtime.host_bytes

    @property
    def device_bytes(self) -> int:
        """cuDSS factor + operator copies of the last cuDSS factorisation."""
        return self._runtime.cudss_device_bytes

    @property
    def permanent_bytes(self) -> int:
        """cuDSS permanent device memory alone (outside the pool) of the last cuDSS factor."""
        return self._runtime.cudss_permanent_bytes

    @property
    def lu_entries(self) -> int:
        """Factor entries of the last host direct (MUMPS / PARDISO) factor on those factorizations, else of the last
        cuDSS factor (the data of direct_estimates.factor_device_bytes' fit)."""
        runtime = self._runtime
        return runtime.host_direct_lu_entries if self.factorization in HOST_DIRECT_FACTORIZATIONS else (
            runtime.cudss_lu_entries)

    @property
    def refinement_steps(self) -> int:
        """Refinement steps per solve of the last host direct or cuDSS factor (as lu_entries)."""
        runtime = self._runtime
        return runtime.host_direct_refinement_steps if self.factorization in HOST_DIRECT_FACTORIZATIONS else (
            runtime.cudss_refinement_steps)

    @property
    def host_direct_threads(self):
        """Library thread count of the last host direct factor, None when unknown."""
        return self._runtime.host_direct_threads

    def factorization_for(self, n_unknowns) -> str:
        """The factorization used for an operator of n_unknowns: cudss for a cudss_mixed request below
        mixed_min_unknowns (S5c; a host *_mixed request likewise its double name), else the runtime's own."""
        if self.factorization in MIXED_FACTORIZATIONS and int(n_unknowns) < self.mixed_min_unknowns:
            return 'cudss' if self.factorization == 'cudss_mixed' else double_of(self.factorization)
        return self.factorization

    def shift_pencil(self, stiffness_terms, mass, dtype, symmetric, symmetric_known=False) -> ShiftPencil:
        """ShiftPencil of K = sum_i a_i K_i (stiffness_terms) and M in dtype; symmetric: LDL^T requested (cuDSS: a
        DevicePencil on the private runtime, symmetry checked once on the device, or never with symmetric_known: the
        caller vouches that every term is symmetric by construction). A pencil the S5c rule factors in double takes
        the host route (factorize_host does the switch)."""
        device = (self.factorization in CUDSS_FACTORIZATIONS
                  and self.factorization_for(mass.shape[0]) == self.factorization)
        runtime = self._runtime if device else None
        return ShiftPencil(stiffness_terms, mass, dtype, symmetric, device_runtime=runtime,
                           device_min_entries=self.device_pencil_min_entries, symmetric_known=symmetric_known)

    def _fall_back(self, error, n_unknowns, pencil) -> bool:
        """B1b after a refreshed factor's deferred check missed inside a search: the runtime's fall_back (True:
        SuperLU from now on, the pencil's DevicePencil dropped; RuntimeError when fallback_refusal refuses it)."""
        if not self._runtime.fall_back(error, n_unknowns):
            return False
        pencil.drop_device()
        return True

    def _checked_pencil(self, pencil, stiffness_terms, mass, dtype, symmetric) -> ShiftPencil:
        """The caller's pencil (ValueError when its size, dtype or symmetry request differ), else a new one."""
        if pencil is None:
            return self.shift_pencil(stiffness_terms, mass, dtype, symmetric)
        if pencil.n_rows != int(mass.shape[0]) or pencil.dtype != np.dtype(dtype) or pencil.symmetric != bool(symmetric):
            raise ValueError(f'ShiftPencil of {pencil.n_rows} unknowns, {pencil.dtype}, symmetric {pencil.symmetric} does '
                             f'not fit a {mass.shape[0]}-unknown {np.dtype(dtype)} pencil, symmetric {bool(symmetric)}')
        return pencil

    @timed(FACTORISE)
    def _factorize_shift(self, pencil, coefficients, row_scale=None, previous=None, defer_check=True,
                         singular_fallback=True, counted=False):
        """(factor, host operator or None) of sum_k c_k X_k of a ShiftPencil, counted: factorize_pencil on its
        DevicePencil (row_scale None = pencil.row_scale; previous refreshed on the device, its probe deferred to the
        first solve unless defer_check is False; after a B1b fall_back inside it: the runtime's SuperLU of the
        combination, the DevicePencil dropped), else factorize_host of pencil.operator. singular_fallback False: a cuDSS
        zero pivot raises instead of a B1b fall_back (count_below moves the shift first). counted: the factor is to tell
        its inertia: on MUMPS / PARDISO a complex Hermitian pencil then gets a HermitianFactor (in double also on the
        *_mixed ones: a pivot near the shift keeps its sign)."""
        self.hint_unknowns(pencil.n_rows, symmetric=pencil.symmetric)
        start = time.perf_counter()   # eigen_factor_seconds include the combination and the row scale
        real = pencil.dtype.kind != 'c' and all(not np.iscomplexobj(coefficient) for coefficient in coefficients)
        if row_scale is None and self.factorization in LDLT_FACTORIZATIONS:
            row_scale = pencil.row_scale(coefficients)
        if counted and pencil.dtype.kind == 'c' and self.factorization in HOST_DIRECT_FACTORIZATIONS:
            operator = pencil.operator(coefficients)
            doubled = doubled_hermitian(operator)
            self._own_factor_seconds += time.perf_counter() - start
            if isinstance(previous, HermitianFactor):
                previous = previous.factor
            factor = self.factorize_host(doubled, real=True, symmetric=True, row_scale=np.tile(row_scale, 2),
                                         previous=previous, factorization=double_of(self.factorization))
            return HermitianFactor(factor, pencil.n_rows), operator
        if pencil.device is None:
            operator = pencil.operator(coefficients)   # canonical CSR: cuDSS may skip its asymmetry check when vouched
            self._own_factor_seconds += time.perf_counter() - start
            return self.factorize_host(operator, real=real, symmetric=pencil.symmetric, row_scale=row_scale,
                                       previous=previous, symmetric_known=pencil.symmetric_known,
                                       singular_fallback=singular_fallback), operator
        self._own_factor_seconds += time.perf_counter() - start
        factor = self._runtime.factorize_pencil(pencil.device, coefficients, row_scale=row_scale, previous=previous,
                                                defer_check=defer_check, singular_fallback=singular_fallback)
        if not is_cudss_factor(factor):   # the runtime fell back to SuperLU: the host route from now on
            pencil.drop_device()
            return factor, pencil.operator(coefficients)
        self.symmetric_factor = factor.symmetric
        return factor, None

    def factorize_host(self, matrix, real=False, ordering=None, symmetric=False, row_scale=None, previous=None,
                       symmetric_known=False, singular_fallback=True, factorization=None):
        """Factorization (solve_host; float64 with real) of the shifted host scipy operator, counted on the runtime
        (SparseDirectSolver.factorize_host on the back end of `factorization`, None: of factorization_for, S5c): host
        SuperLU with the caller's elimination ordering (None = minimum degree), or cuDSS on the GPU (its own ordering;
        symmetric: LDL^T of a (complex) symmetric matrix once its symmetry check passes; row_scale: the cuDSS
        equilibration, None = |diag|^-1/2; previous: a cuDSS factor refactorised in place, plan reused for an unchanged
        pattern;
        symmetric_known: a canonical CSR vouched symmetric, no canonicalising copy or asymmetry check; SuperLU ignores
        all four), or MUMPS / PARDISO (host_arrays solves; refusals raise). A runtime resolved from 'auto' falls back
        to SuperLU on a cuDSS or PARDISO refusal (SparseDirectSolver.fall_back; a cuDSS zero pivot only with
        singular_fallback)."""
        self.hint_unknowns(matrix.shape[0], symmetric=symmetric)
        if factorization is None:
            factorization = self.factorization_for(matrix.shape[0])
        factor = self._runtime.factorize_host(matrix, real=real, symmetric=symmetric, row_scale=row_scale,
                                              previous=previous, symmetric_known=symmetric_known and symmetric,
                                              ordering=ordering, singular_fallback=singular_fallback,
                                              back_end=_back_end_of(factorization))
        if is_host_direct_factor(factor):
            factor.host_arrays = True
        if is_host_direct_factor(factor) or is_cudss_factor(factor):
            self.symmetric_factor = factor.symmetric
        return factor

    def _shift_inertia(self, factor, operator, sigma):
        """ShiftInertia of a factor of the symmetric / Hermitian K - sigma M (module header), None when uncountable
        (cuDSS general LU or complex LDL^T); a SuperLU with off-diagonal pivots and a MUMPS / PARDISO factor without a
        count (LU, perturbed or null pivots) get one counting SuperLU factorisation."""
        counts = factor.inertia()
        exact = getattr(factor, 'factor_precision', 'double') == 'double'   # what is factored, not the request
        if counts is None and (getattr(factor, 'back_end', '') == 'scipy_splu' or is_host_direct_factor(factor)):
            if is_host_direct_factor(factor):
                exact = True   # the counting SuperLU is double
            from .sparse_direct import superlu_counting_inertia
            start = time.perf_counter()
            counts = superlu_counting_inertia(operator, self._runtime.orderings)
            self._own_factor_seconds += time.perf_counter() - start
            self._own_factorizations += 1
        if counts is None:
            return None
        return ShiftInertia(sigma=float(sigma), n_below=int(counts[1]), exact=exact)

    def count_below(self, stiffness, mass, sigma, previous=None, pencil=None):
        """(ShiftInertia or None, factor) of a real symmetric / complex Hermitian pencil (M positive definite) at sigma
        itself (no offset; a singular factor retried once at sigma (1 + COUNT_SHIFT_NUDGE); counting factorisations
        count in eigen_factorizations, where a band search's time recipe prices them); previous as factorize_host;
        pencil: this pencil's ShiftPencil (None: one is built). A Hermitian pencil on cuDSS (general LU, no count):
        None, nothing factorised (factor = previous); a runtime resolved from 'auto' counts it by one counting host
        SuperLU instead (factor = previous), so band searches stay verified; on a host direct factorization (MUMPS /
        PARDISO) it is a HermitianFactor, whose analysis serves the shifts of the search."""
        hermitian = (pencil.dtype.kind == 'c' if pencil is not None else
                     np.iscomplexobj(stiffness.data) or np.iscomplexobj(mass.data))
        if hermitian and self.factorization in CUDSS_FACTORIZATIONS and self.fallback_factorization is None:
            return None, previous
        pencil = self._checked_pencil(pencil, (stiffness,), mass, np.complex128 if hermitian else np.float64,
                                      symmetric=not hermitian)
        sigma = float(sigma)
        if hermitian and self.factorization in CUDSS_FACTORIZATIONS:
            return self._superlu_count(pencil, sigma), previous   # its LU has no count: SuperLU counts
        for attempt in range(2):
            factor = None
            try:
                # probed now: a count is never solved with, so a deferred check would never judge the factor whose
                # (perturbed) pivots it reads
                # a zero pivot at the first shift is the eigenvalue, not cuDSS: nudge before any B1b fall_back
                factor, operator = self._factorize_shift(pencil, pencil.coefficients(None, sigma), previous=previous,
                                                         defer_check=False, singular_fallback=bool(attempt),
                                                         counted=True)
                return self._shift_inertia(factor, operator, sigma), factor
            except RuntimeError:   # singular, in the factorisation or in the counting SuperLU of perturbed pivots
                release_factor(factor)
                if attempt:
                    raise
                previous = None
                sigma = sigma * (1.0 + COUNT_SHIFT_NUDGE) if sigma else COUNT_SHIFT_NUDGE
        raise AssertionError('unreachable')

    def own_count(self, pencil, sigma):
        """ShiftInertia (or None: no count on this back end) of a real symmetric / Hermitian ShiftPencil at sigma by a
        factorisation for the count alone, none kept: a Hermitian one on a library (cuDSS, MUMPS, PARDISO: no inertia of
        a complex factor) by a HermitianFactor, else a counting host SuperLU."""
        if pencil.dtype.kind == 'c' and self.factorization in CUDSS_FACTORIZATIONS + HOST_DIRECT_FACTORIZATIONS:
            coefficients = pencil.coefficients(None, float(sigma))
            if self.factorization in HOST_DIRECT_FACTORIZATIONS:
                factor, shifted = self._factorize_shift(pencil, coefficients, counted=True)
            else:
                shifted = pencil.operator(coefficients)
                factor = HermitianFactor(self.factorize_host(doubled_hermitian(shifted), real=True, symmetric=True),
                                         pencil.n_rows)
            try:
                return self._shift_inertia(factor, shifted, sigma)
            finally:
                factor.release()
        if self.factorization in CUDSS_FACTORIZATIONS and self.fallback_factorization is None:
            return None
        return self._superlu_count(pencil, float(sigma))

    @timed(FACTORISE)
    def _superlu_count(self, pencil, sigma):
        """ShiftInertia (or None: a zero diagonal forced a pivot swap) of a Hermitian ShiftPencil at sigma by one counting
        host SuperLU (counted as an eigen factorisation; a singular one retried once at sigma (1 + COUNT_SHIFT_NUDGE))."""
        from .sparse_direct import superlu_counting_inertia
        for attempt in range(2):
            start = time.perf_counter()
            try:
                counts = superlu_counting_inertia(pencil.operator(pencil.coefficients(None, sigma)),
                                                  self._runtime.orderings)
            except RuntimeError:
                if attempt:
                    raise
                sigma = sigma * (1.0 + COUNT_SHIFT_NUDGE) if sigma else COUNT_SHIFT_NUDGE
                continue
            finally:
                self._own_factor_seconds += time.perf_counter() - start
            self._own_factorizations += 1
            return None if counts is None else ShiftInertia(sigma=float(sigma), n_below=int(counts[1]), exact=True)
        raise AssertionError('unreachable')

    @timed(SEARCH)
    def eigsh_shifted(self, stiffness, mass, shift, n_wanted, start_vector=None, row_scale=None, previous=None,
                      inertia=False, pencil=None):
        """(lambda, vectors, applications, converged, factor) of the n_wanted eigenpairs K x = lambda M x nearest the real
        shift of a real symmetric (or complex Hermitian) host scipy pencil, M positive definite: counted factor of K -
        sigma M (its ShiftPencil `pencil`, None: one is built; float64 for a real pencil, sigma = shift (1 +
        EIGSH_SHIFT_RELATIVE_OFFSET); cuDSS equilibration row_scale, None = ShiftPencil.row_scale; previous: a factor to
        refactorise, plan reused) and the search of block_krylov about the same sigma, which leaves out no copy of a
        degenerate eigenvalue; RuntimeError when that factor is singular. inertia=True appends a sixth item:
        ShiftInertia at that sigma, or None (uncountable), read from the same factor where it can tell (_factorize_shift
        counted)."""
        hermitian = np.issubdtype(stiffness.dtype, np.complexfloating) or np.issubdtype(mass.dtype, np.complexfloating)
        dtype = np.complex128 if hermitian else np.float64
        stiffness = stiffness.tocsr().astype(dtype, copy=False)
        pencil = self._checked_pencil(pencil, (stiffness,), mass, dtype, symmetric=not hermitian)
        sigma = float(shift) * (1.0 + EIGSH_SHIFT_RELATIVE_OFFSET)
        factor, operator = self._factorize_shift(pencil, pencil.coefficients(None, sigma), row_scale, previous,
                                                 counted=inertia)
        try:
            shift_inertia = self._shift_inertia(factor, operator, sigma) if inertia else None
        except BaseException:
            release_factor(factor)
            raise
        n_unknowns = int(stiffness.shape[0])
        fallen_back = False
        if pencil.device is None:
            def mass_product(rows):
                return host_product(pencil.mass, rows)
        else:   # products on the device
            from .block_krylov import one_by_one
            mass_product = one_by_one(pencil.mass_operator().matvec)
        try:   # M-orthonormal rows, a self-adjoint map: real for a real pencil
            theta, vectors, search, converged = self._block_search(
                self._block_for(factor, n_unknowns, n_wanted, 'self-adjoint', hermitian), factor.solve_host_block,
                n_unknowns, n_wanted, start_vector, mass_product=mass_product, dtype=dtype, kind='self-adjoint')
            applications = n_unknowns if search is None else search.applications
            nonzero = theta != 0.0
            eigenvalues = np.full(theta.shape, np.inf)
            eigenvalues[nonzero] = sigma + 1.0 / theta[nonzero]
            order = np.argsort(eigenvalues)
            eigenvalues, vectors = eigenvalues[order], vectors[:, order]
        except CudssAccuracyError as exc:   # a refreshed factor's deferred check missed in its first solve
            release_factor(factor)
            fallen_back = self._fall_back(exc, n_unknowns, pencil)
            if not fallen_back:
                raise _shift_factor_error(exc, sigma) from None
        except BaseException:
            release_factor(factor)
            raise
        if fallen_back:   # 'auto': this shift again, on SuperLU (after the except: the Krylov basis is freed first)
            return self.eigsh_shifted(stiffness, pencil.mass, shift, n_wanted, start_vector=start_vector,
                                      inertia=inertia, pencil=pencil)
        result = (eigenvalues, vectors, applications, converged, factor)
        return result + (shift_inertia,) if inertia else result

    @timed(SEARCH)
    def eigs_shifted(self, stiffness, mass, shift, n_wanted, start_vector=None, row_scale=None, previous=None,
                     pencil=None, stiffness_coefficients=None, single_basis=False):
        """(lambda complex, vectors, applications, converged, factor) of the n_wanted eigenpairs K x = lambda M x nearest
        the real shift of a complex symmetric (not Hermitian) host pencil, M symmetric (real semi-definite, or complex:
        an elastic PML; a caller's general pencil, symmetric False, factors by LU):
        counted complex symmetric factor of K - sigma M (sigma, pencil and previous as eigsh_shifted; with a pencil of
        several stiffness terms K = sum a_i K_i, a_i = stiffness_coefficients, and stiffness unused; cuDSS LDL^T with
        row_scale, None = ShiftPencil.row_scale) and the search of block_krylov (gpu runtime:
        eigs_device) on (K - sigma M)^-1 M; massless rows give theta = 0
        (lambda infinite: NaN); RuntimeError when that factor is singular. single_basis: eigs(single_basis=True), a
        complex64 device basis (ValueError, before any factorisation, below SINGLE_BASIS_MIN_TOLERANCE or on a general
        pencil), its far pairs re-evaluated in float64 by polished_theta (the B-form Rayleigh quotient needs the
        symmetric pencil)."""
        _check_single_basis(single_basis, self.tolerance)   # eigs_shifted passes no tolerance floor
        # a caller's pencil may be general (symmetric False: a complex Bloch reduction of a complex symmetric pencil)
        pencil = self._checked_pencil(pencil, (stiffness,), mass, np.complex128,
                                      symmetric=True if pencil is None else pencil.symmetric)
        if single_basis and not (pencil.device.symmetric if pencil.device is not None else pencil.symmetric):
            raise ValueError('eigs_shifted: a complex64 Krylov basis (single_basis) needs a symmetric pencil (its far '
                             'pairs are polished by the B-form Rayleigh quotient, not stationary on a general one)')
        sigma = float(shift) * (1.0 + EIGSH_SHIFT_RELATIVE_OFFSET)
        factor, _ = self._factorize_shift(pencil, pencil.coefficients(stiffness_coefficients, sigma), row_scale,
                                          previous)
        n_unknowns = pencil.n_rows
        start_vector = None if start_vector is None else np.asarray(start_vector, dtype=np.complex128)
        if pencil.device is None:
            device_apply = None

            def apply(vector):
                return factor.solve_host(pencil.mass @ vector)
        else:   # M x and the solve on the device (the device Krylov-Schur: no transfers; host ARPACK: one each way)
            import cupy as cp
            device_mass = pencil.device_mass()

            def device_apply(vector):
                return factor.solve(device_mass @ vector)

            def apply(vector):
                return cp.asnumpy(device_apply(cp.asarray(vector)))
        fallen_back = False
        try:
            basis_size = arnoldi_basis_size(n_wanted, n_unknowns, self.subspace_size)
            if ((device_apply is not None or self.device_arnoldi)
                    and device_arnoldi_fits(n_unknowns, basis_size, host_matvec=device_apply is None)):
                theta, vectors, applications, converged, _ = self.eigs_device(
                    apply if device_apply is None else device_apply, n_unknowns, n_wanted, start_vector,
                    matvec_on_host=device_apply is None, single_basis=single_basis)
            else:
                from .block_krylov import one_by_one
                if device_apply is None:
                    def apply_block(rows):
                        return factor.solve_host_block(host_product(pencil.mass, rows))

                    def symmetric_mass(rows):
                        return host_product(pencil.mass, rows)
                else:
                    apply_block, symmetric_mass = one_by_one(apply), one_by_one(pencil.mass_operator().matvec)
                symmetric = pencil.device.symmetric if pencil.device is not None else pencil.symmetric
                kind = 'complex symmetric' if symmetric else 'general'
                theta, vectors, search, converged = self._block_search(
                    self._block_for(factor, n_unknowns, n_wanted, kind, True), apply_block, n_unknowns, n_wanted,
                    start_vector, kind=kind, symmetric_mass=symmetric_mass if symmetric else None,
                    sizes=mass_sizes(pencil.mass, pencil.diagonals[0]))
                applications = n_unknowns if search is None else search.applications
        except CudssAccuracyError as exc:   # a refreshed factor's deferred check missed in its first solve
            release_factor(factor)
            fallen_back = self._fall_back(exc, n_unknowns, pencil)
            if not fallen_back:
                raise _shift_factor_error(exc, sigma) from None
        except BaseException:
            release_factor(factor)
            raise
        if fallen_back:   # 'auto': this shift again, on SuperLU (after the except: the Krylov basis is freed first)
            return self.eigs_shifted(None, pencil.mass, shift, n_wanted, start_vector=start_vector, pencil=pencil,
                                     stiffness_coefficients=stiffness_coefficients, single_basis=single_basis)
        theta = np.asarray(theta, dtype=np.complex128)
        if single_basis and self.last_arnoldi == 'device Krylov-Schur':   # the complex64 basis ran: far pairs polished
            on_device = device_apply is not None
            theta, polished, kept = polished_theta(theta, vectors, device_apply if on_device else apply,
                                                   device_mass.__matmul__ if on_device else pencil.mass_product,
                                                   max(self.tolerance, SINGLE_BASIS_MIN_TOLERANCE), on_device)
            self.single_basis_polished += polished
            self.single_basis_unpolished += kept
        nonzero = np.abs(theta) > 0.0
        eigenvalues = np.full(theta.shape, np.nan, dtype=np.complex128)
        eigenvalues[nonzero] = sigma + 1.0 / theta[nonzero]
        return eigenvalues, vectors, applications, converged, factor

    @timed(SEARCH)
    def eigs(self, matvec, n_unknowns, n_wanted, start_vector=None, tolerance_floor=0.0, max_restarts=MAX_RESTARTS,
             default_basis=0, device_matvec=None, real=False, single_basis=False, sizes=None):
        """(theta, host vectors, operator applications, converged) of the n_wanted largest-|theta| eigenpairs of the
        linear map `matvec` (numpy complex128, n_unknowns), every copy of a degenerate one included, tolerance =
        max(node, tolerance_floor), at most max_restarts restarts, basis = the node's subspace_size, else default_basis,
        else scipy's; without convergence the converged part. On the host block_krylov (one vector at a time), the
        device Krylov-Schur (eigs_device) when device_arnoldi_fits: on device_matvec
        (cupy -> cupy, e.g. device_factor_matvec), else on a device_arnoldi runtime around matvec. real (E1): a real map
        (matvec real -> real, start_vector real): real rows on the host (one real solve per application instead of two);
        the device path stays complex (matvec then gets complex vectors). single_basis: the
        device Krylov-Schur keeps a complex64 basis (eigs_device; the host ignores it), refused (ValueError) on every
        path when the tolerance is below SINGLE_BASIS_MIN_TOLERANCE. sizes (host searches): of the unknowns
        (mass_sizes, field_sizes), the search measures its vectors divided by them."""
        _check_single_basis(single_basis, max(self.tolerance, float(tolerance_floor)))
        basis_size = arnoldi_basis_size(n_wanted, n_unknowns, self.subspace_size, default_basis)
        if ((device_matvec is not None or self.device_arnoldi)
                and device_arnoldi_fits(n_unknowns, basis_size, host_matvec=device_matvec is None)):
            theta, vectors, applications, converged, _ = self.eigs_device(
                matvec if device_matvec is None else device_matvec, n_unknowns, n_wanted, start_vector,
                tolerance_floor=tolerance_floor, max_restarts=max_restarts, default_basis=default_basis,
                matvec_on_host=device_matvec is None, single_basis=single_basis)
            return theta, vectors, applications, converged
        return self._host_eigs(matvec, n_unknowns, n_wanted, start_vector, tolerance_floor, max_restarts,
                               default_basis, real=real, sizes=sizes)

    @timed(SEARCH)
    def eigs_resumable(self, matvec, n_unknowns, n_wanted, start_vector=None, tolerance_floor=0.0,
                       max_restarts=MAX_RESTARTS, default_basis=0, device_matvec=None, real=False, resume=None,
                       wider_basis=0):
        """eigs plus the Krylov-Schur state (the 5-tuple of eigs_device) for a widening that resumes (S5a): the route is
        chosen for max(basis, wider_basis) (a widening to come keeps the same route) and those rows are reserved, so
        a later call with resume = this state expands the kept decomposition in place; elsewhere self.eigs (a
        subclass override included), state None: the widening starts afresh."""
        basis_size = arnoldi_basis_size(n_wanted, n_unknowns, self.subspace_size, default_basis)
        route_basis = max(basis_size, int(wider_basis))
        if ((device_matvec is not None or self.device_arnoldi) and device_arnoldi_fits(n_unknowns, basis_size)
                and device_arnoldi_fits(n_unknowns, route_basis, host_matvec=device_matvec is None)):
            return self.eigs_device(matvec if device_matvec is None else device_matvec, n_unknowns, n_wanted,
                                    start_vector, tolerance_floor=tolerance_floor, max_restarts=max_restarts,
                                    default_basis=default_basis, resume=resume, matvec_on_host=device_matvec is None,
                                    reserve_basis=route_basis)
        theta, vectors, applications, converged = self.eigs(matvec, n_unknowns, n_wanted, start_vector,
                                                            tolerance_floor=tolerance_floor, max_restarts=max_restarts,
                                                            default_basis=default_basis, device_matvec=device_matvec,
                                                            real=real)
        return theta, vectors, applications, converged, None

    def _host_eigs(self, matvec, n_unknowns, n_wanted, start_vector, tolerance_floor, max_restarts, default_basis,
                   real=False, sizes=None):
        """eigs on the host: the search of block_krylov, one vector at a time in a basis of arnoldi_basis_size (real:
        real rows)."""
        from . import block_krylov
        block = 1 if block_krylov.block_search_fits(n_wanted, 1, n_unknowns) else 0
        theta, vectors, search, converged = self._block_search(
            block, block_krylov.one_by_one(matvec), n_unknowns, n_wanted, start_vector, tolerance_floor, max_restarts,
            default_basis, dtype=np.float64 if real else np.complex128, spare=False, sizes=sizes)
        return theta, vectors, n_unknowns if search is None else search.applications, converged

    @timed(SEARCH)
    def eigs_device(self, matvec, n_unknowns, n_wanted, start_vector=None, tolerance_floor=0.0,
                    max_restarts=MAX_RESTARTS, default_basis=0, resume=None, matvec_on_host=False, reserve_basis=0,
                    single_basis=False):
        """eigs on the GPU (S5b): (theta, host vectors, applications, converged, state) of the n_wanted largest-|theta|
        eigenpairs of `matvec` (cupy complex128 (n,) -> cupy array; matvec_on_host: numpy -> numpy) by Krylov-Schur with
        the basis on the device (module header "Device Krylov-Schur"); tolerance, basis and restarts as eigs; resume =
        the state of an earlier call on the same matvec (a widening: its Krylov decomposition kept, expanded to the
        larger basis, in place when its storage holds it; a state whose basis the caller moved to the host (numpy
        rows) is uploaded into the new storage); reserve_basis: allocate rows for a later basis that large; single_basis:
        a complex64 basis (tolerance >= SINGLE_BASIS_MIN_TOLERANCE, else ValueError, also on the host fallback, which
        ignores it). Too small for a device basis (device_arnoldi_fits without the host rule): host eigs, state None."""
        import cupy as cp
        _check_single_basis(single_basis, max(self.tolerance, float(tolerance_floor)))
        basis_size = arnoldi_basis_size(n_wanted, n_unknowns, self.subspace_size, default_basis)
        if not device_arnoldi_fits(n_unknowns, basis_size):
            host_matvec = matvec if matvec_on_host else (lambda vector: cp.asnumpy(matvec(cp.asarray(vector))))
            theta, vectors, applications, converged = self._host_eigs(
                host_matvec, n_unknowns, n_wanted, start_vector, tolerance_floor, max_restarts, default_basis)
            return theta, vectors, applications, converged, None
        self.last_arnoldi = 'device Krylov-Schur'
        start = time.perf_counter()
        tolerance = max(self.tolerance, float(tolerance_floor)) or float(np.finfo(np.float64).eps)
        search = _KrylovSchur(matvec, int(n_unknowns), int(n_wanted), basis_size, tolerance, start_vector, resume,
                              matvec_on_host=matvec_on_host,
                              capacity=min(int(reserve_basis), int(n_unknowns) // DEVICE_ARNOLDI_MIN_RATIO - 1),
                              basis_dtype=np.complex64 if single_basis else np.complex128)
        try:
            theta, vectors, converged = search.run(int(max_restarts))
        finally:
            self.total_eigen_seconds += time.perf_counter() - start
            self.n_eigen_solves += 1
            self.operator_applications += search.applications
        if not converged:
            self.n_unconverged += 1
        return theta, vectors, search.applications, converged, search.state()

    @timed(SEARCH)
    def eigs_host(self, matvec, n_unknowns, n_wanted, start_vector=None, tolerance_floor=0.0,
                  max_restarts=MAX_RESTARTS, default_basis=0, resume=None, reserve_basis=0, judge=None, factor=None,
                  block_matvec=None, sizes=None):
        """eigs_device on the host (block_krylov, numpy matvec): the same 5-tuple, so a widening resumes the last
        decomposition (state None: a tiny problem, solved as a dense matrix).
        judge: a judge of solvers/wanted_pairs decides at every restart instead of the tolerance and keeps the pairs
        (theta and vectors None here; ValueError below that size). block_matvec, factor: matvec of several vectors, host
        (n, b) -> (n, b), and the factor it solves with: solved together where that is cheaper. sizes: as eigs (the same
        ones on a resume; not with a judge)."""
        if judge is None:
            from . import block_krylov
            if resume is not None and not block_krylov.block_search_fits(n_wanted, resume.block, n_unknowns):
                resume = None   # widened to nearly the whole space: the dense matrix
            before = 0 if resume is None else resume.applications
            block = resume.block if resume is not None else self._block_for(
                factor if block_matvec is not None else None, n_unknowns, n_wanted, complex_values=True)
            theta, vectors, search, converged = self._block_search(
                block, block_krylov.one_by_one(matvec) if block_matvec is None else block_matvec, n_unknowns, n_wanted,
                start_vector, tolerance_floor, max_restarts, default_basis, resume=resume, sizes=sizes)
            applications = n_unknowns if search is None else search.applications - before
            return theta, vectors, applications, converged, search
        basis_size = arnoldi_basis_size(n_wanted, n_unknowns, self.subspace_size, default_basis)
        if not device_arnoldi_fits(n_unknowns, basis_size):
            raise ValueError('eigs_host: a judge needs the Krylov-Schur search (device_arnoldi_fits)')
        self.last_arnoldi = 'host Krylov-Schur'
        start = time.perf_counter()
        tolerance = max(self.tolerance, float(tolerance_floor)) or float(np.finfo(np.float64).eps)
        search = _HostKrylovSchur(matvec, int(n_unknowns), int(n_wanted), basis_size, tolerance, start_vector, resume,
                                  capacity=min(int(reserve_basis), int(n_unknowns) // DEVICE_ARNOLDI_MIN_RATIO - 1))
        try:
            # its gemv between the PARDISO solves (host_direct header); E6 thread limit on small runs
            with quiet_openblas(self.factorization), host_blas_limit(n_unknowns, self.factorization):
                theta, vectors, converged = search.run(int(max_restarts), judge)
        finally:
            self.total_eigen_seconds += time.perf_counter() - start
            self.n_eigen_solves += 1
            self.operator_applications += search.applications
        if not converged:
            self.n_unconverged += 1
        return theta, vectors, search.applications, converged, search.state()

    def _block_for(self, factor, n_unknowns, n_wanted, kind='general', complex_values=False) -> int:
        """Vectors that a search on `factor` (None: a map of one vector) solves together
        (block_krylov.search_block_size); 0: a problem hardly larger than the basis, solved as a dense matrix."""
        from . import block_krylov
        library = '' if factor is None else block_krylov.solving_library(factor)
        costs = block_krylov.vector_costs(library, n_unknowns, self.dimensions, complex_values,
                                          getattr(factor, 'host_bytes', None))
        block = block_krylov.search_block_size(n_wanted, costs, self.block_size, kind)
        while block and not block_krylov.block_search_fits(n_wanted, block, n_unknowns):
            block //= 2
        return block

    def _block_search(self, block, apply_block, n_unknowns, n_wanted, start_vector, tolerance_floor=0.0,
                      max_restarts=MAX_RESTARTS, default_basis=0, resume=None, mass_product=None, dtype=np.complex128,
                      kind='general', spare=True, sizes=None, **options):
        """(theta, host vectors, the search, converged) of a block_krylov.BlockKrylovSchur, counted; block 0: of the
        dense matrix, no search. sizes: of the unknowns of a general map (eigs)."""
        from . import block_krylov
        start = time.perf_counter()
        search, before = resume, 0 if resume is None else resume.applications
        applications = 0
        try:
            with quiet_openblas(self.factorization), host_blas_limit(n_unknowns, self.factorization):
                if not block:
                    self.last_arnoldi, applications = 'dense', n_unknowns
                    if mass_product is None:
                        pairs = block_krylov.dense_general_pairs(apply_block, n_unknowns, n_wanted, dtype)
                    else:
                        pairs = block_krylov.dense_self_adjoint_pairs(apply_block, mass_product, n_unknowns, n_wanted,
                                                                      dtype, **options)
                    return *pairs, None, True
                self.last_arnoldi = ('host Krylov-Schur' if block == 1
                                     else f'host Krylov-Schur, {block} vectors at a time')
                self.largest_block = max(self.largest_block, block)
                basis_size = block_krylov.block_basis_size(n_wanted, block, n_unknowns, self.subspace_size,
                                                           default_basis, kind, spare)
                if search is None:
                    search = block_krylov.BlockKrylovSchur(
                        apply_block, n_unknowns, n_wanted, block, basis_size,
                        max(self.tolerance, float(tolerance_floor)), start_vector, mass_product=mass_product,
                        dtype=dtype, sizes=sizes, **options)
                else:
                    search.widen(n_wanted, basis_size)
                theta, vectors, converged = search.run(int(max_restarts))
        finally:
            self.total_eigen_seconds += time.perf_counter() - start
            self.n_eigen_solves += 1
            self.operator_applications += applications if search is None else search.applications - before
        if not converged:
            self.n_unconverged += 1
        return theta, vectors, search, converged

    @timed(SEARCH)
    def eigsh_inverse(self, inverse_matvec, mass_matvec, n_unknowns, n_wanted, start_vector=None,
                      tolerance_floor=0.0, max_restarts=MAX_RESTARTS):
        """(lambda, vectors, applications, converged, tolerance) of the n_wanted eigenpairs K x = lambda M x nearest 0 of
        an SPD pencil known only by inverse_matvec(b) ~ K^-1 b (an inexact inner solve, no factor) and mass_matvec(x) =
        M x (float64 host vectors): the search of block_krylov about 0, one vector at a time, tolerance = max(node,
        tolerance_floor), at most max_restarts restarts."""
        from . import block_krylov
        tolerance = max(self.tolerance, float(tolerance_floor))
        block = 1 if block_krylov.block_search_fits(n_wanted, 1, n_unknowns) else 0
        theta, vectors, search, converged = self._block_search(
            block, block_krylov.one_by_one(inverse_matvec), n_unknowns, n_wanted, start_vector, tolerance_floor,
            max_restarts, mass_product=block_krylov.one_by_one(mass_matvec), dtype=np.float64, kind='self-adjoint',
            spare=False)
        eigenvalues = 1.0 / theta
        order = np.argsort(eigenvalues)
        return (eigenvalues[order], vectors[:, order], n_unknowns if search is None else search.applications, converged,
                tolerance)

    @timed(SEARCH)
    def eigsh_buckling(self, stiffness, geometric, n_wanted, start_vector=None, unstable=''):
        """(mu, vectors, applications, converged, factor) of the n_wanted largest algebraic mu of -K_sigma x = mu K x
        (linear buckling: the load factors lambda = 1 / mu of (K + lambda K_sigma) x = 0, smallest positive first) of
        real symmetric host scipy matrices, K positive definite (supports hold every rigid motion), K_sigma indefinite:
        one counted real symmetric factor of K (factorize_host; the caller releases it) and the search of block_krylov
        on -K^-1 K_sigma (K inner product), no shift. A shift
        -invert about sigma = 0 would need -K_sigma definite; buckling mode needs sigma != 0 and a guessed load.
        unstable (K with the geometric stiffness of loads that stay constant, which may not be positive definite): the
        text of the ValueError for a factor with negative pivots (_shift_inertia), counted before the iteration."""
        stiffness = stiffness.tocsr().astype(np.float64, copy=False)
        geometric = geometric.tocsr().astype(np.float64, copy=False)
        n_unknowns = int(stiffness.shape[0])
        if geometric.shape != stiffness.shape:
            raise ValueError(f'eigsh_buckling: K_sigma {geometric.shape} and K {stiffness.shape} differ in shape')
        if not 0 < n_wanted < n_unknowns:
            raise ValueError(f'eigsh_buckling: {n_wanted} load factors asked of {n_unknowns} unknowns (need 0 < n < '
                             'unknowns)')
        factor = self.factorize_host(stiffness, real=True, symmetric=True)
        if unstable:
            try:
                self._require_definite(factor, stiffness, unstable)
            except BaseException:
                getattr(factor, 'release', lambda: None)()
                raise
        try:   # -K^-1 K_sigma is self-adjoint in the K inner product
            mu, vectors, search, converged = self._block_search(
                self._block_for(factor, n_unknowns, n_wanted, 'self-adjoint'),
                lambda rows: factor.solve_host_block(-(geometric @ rows)), n_unknowns, n_wanted, start_vector,
                mass_product=lambda rows: stiffness @ rows, dtype=np.float64, kind='self-adjoint', algebraic=True,
                takes_rows=True)
        except BaseException:
            getattr(factor, 'release', lambda: None)()
            raise
        return mu, vectors, n_unknowns if search is None else search.applications, converged, factor

    def _require_definite(self, factor, stiffness, text):
        """ValueError(text) for negative pivots of the factor of a real symmetric matrix (exactly singular: too)."""
        try:
            inertia = self._shift_inertia(factor, stiffness, 0.0)
        except RuntimeError as exc:   # the counting SuperLU: exactly singular
            raise ValueError(f'{text} ({exc})') from None
        if inertia is None:
            raise ValueError('eigsh_buckling: the pivot signs of this factorization cannot be counted, which constant '
                             "loads need: choose the eigen solver's factorization 'auto' or 'superlu'")
        if inertia.n_below:
            raise ValueError(text)

    def work_counters(self) -> dict:
        """Work so far (summary 'solvers' record of its (physics, role)): the runtime's work_counters remapped to eigen_*
        keys, plus the eigen solves and the counting SuperLUs; eigen_seconds / eigen_factor_seconds are host wall times
        of the Arnoldi runs / the factorisations."""
        runtime = self._runtime.work_counters()
        counters = {'eigen_solves': self.n_eigen_solves,
                    'eigen_factorizations': runtime['factorizations'] + self._own_factorizations,
                    'operator_applications': self.operator_applications, 'eigen_unconverged': self.n_unconverged,
                    'eigen_seconds': self.total_eigen_seconds,
                    'eigen_factor_seconds': runtime['factor_seconds'] + self._own_factor_seconds,
                    'eigen_reused_orderings': runtime['reused_orderings']}
        counters.update({key: runtime[key] for key in _EIGEN_SUPERLU_COUNTERS if key in runtime})
        if self.single_basis_polished or self.single_basis_unpolished:
            counters.update(eigen_single_basis_polished=self.single_basis_polished,
                            eigen_single_basis_unpolished=self.single_basis_unpolished)
        if self.largest_block > 1:
            counters['eigen_block_size'] = self.largest_block
        if self._auto_by_size:   # the settings of the record keep 'auto'
            counters['back_end'] = self.factorization
        if self.fallback_factorization is not None or self.n_auto_fallbacks:
            counters['eigen_auto_fallbacks'] = self.n_auto_fallbacks
        # eigen_reused_orderings above is SuperLU's; a cuDSS plan on a kept ordering (e.g. the static K_ff's) shows in
        # eigen_cudss_reused_orderings, plan seconds = upload, index maps, reordering (unless reused) and symbolic
        # factorisation (deferred fallbacks included)
        if self.factorization in CUDSS_FACTORIZATIONS or self.n_auto_fallbacks:
            counters.update({eigen: runtime.get(key, empty) for key, eigen, empty in _EIGEN_CUDSS_COUNTERS},
                            eigen_factor_symmetric=int(self.symmetric_factor))
        if self.factorization in HOST_DIRECT_FACTORIZATIONS:
            counters.update({eigen: runtime.get(key, empty) for key, eigen, empty in _EIGEN_HOST_DIRECT_COUNTERS},
                            eigen_factor_symmetric=int(self.symmetric_factor))
        return counters

_ONE, _ZERO, _MINUS_ONE = np.complex128(1.0), np.complex128(0.0), np.complex128(-1.0)
_UNIT_ROW_FLOOR = 1e-300   # |w|^2 floor of the device normalisation (a breakdown is caught on the host afterwards)
_UNIT_ROW_KERNELS = {}     # basis dtype -> ElementwiseKernel
# eigs_device(single_basis=True): a complex64 basis (rows, CGS2 by cuBLAS cgemv, restarts), the matvec fed complex128
# and H complex128 on the host. Its Arnoldi relation holds to ~1e-7 |H| (fp32 rows and projections), so the tolerance
# must stay above this: the polished mixed search (eigenfrequency: ARPACK to MIXED_ARPACK_TOLERANCE 1e-6, its solves
# ~3e-8 off already, float64 Rayleigh quotients afterwards). Half the basis bytes: ~0.6 GiB of the widened pass on the
# 690k-unknown nanobeam eighth model (byte count)
SINGLE_BASIS_MIN_TOLERANCE = 1e-6


def _check_single_basis(single_basis, tolerance) -> None:
    """ValueError for a complex64 basis (single_basis) at a tolerance below SINGLE_BASIS_MIN_TOLERANCE (0 = machine
    precision counts as below)."""
    if single_basis and not float(tolerance) >= SINGLE_BASIS_MIN_TOLERANCE:
        raise ValueError(f'a complex64 Krylov basis (single_basis) needs a tolerance >= {SINGLE_BASIS_MIN_TOLERANCE:g}, '
                         f'got {float(tolerance):g} (0 = machine precision)')


# The complex64 relation's error is ~SINGLE_BASIS_RELATION x |theta_max| (fp32 rows, cgemv projections of products as
# large as |theta_max|), while the Ritz test asks tolerance x |theta_i|: a wanted pair far from the shift (|theta_i| <
# SINGLE_BASIS_RELATION / tolerance x |theta_max|, 0.1 at tolerance 1e-6) passes the test on H with a theta error the
# test cannot see (first order: lambda - sigma = 1 / theta, and the Im part of a high-Q mode beside it). Callers without
# a float64 polish of their own re-evaluate those pairs: eigs_shifted by polished_theta (one float64 application of S
# each, the B-form Rayleigh quotient: stationary for a symmetric pencil), fem.harmonic_resonances by v^T K v / v^T M v
SINGLE_BASIS_RELATION = 1e-7
SINGLE_BASIS_POLISH_MOVE = 1e-3   # a quotient further than this x |theta| from the Ritz value is not that pair's: kept
_POLISH_DENOMINATOR_FLOOR = 1e-8  # |x^T B x| below this x |x| |B x|: the quotient is ill-defined, the Ritz value kept


def polished_theta(theta, vectors, matvec, mass_product, tolerance, on_device) -> tuple:
    """(theta, pairs polished, at-risk pairs kept unpolished) of a complex64-basis search (eigs single_basis) of S = F^-1 B with F and B (unconjugated)
    symmetric: the pairs the fp32 relation cannot certify at `tolerance` (SINGLE_BASIS_RELATION comment) take the float64
    B-form Rayleigh quotient (B x)^T S x / x^T B x of their host vector column (C = B F^-1 B symmetric, so the quotient is
    stationary: the first-order Ritz value error drops to second order in the vector error). One matvec and one
    mass_product per polished pair, cupy -> cupy when on_device, else numpy -> numpy (after the search: its basis is
    freed). A quotient is taken only where x^T B x is not round-off and it moves theta by at most
    SINGLE_BASIS_POLISH_MOVE |theta| (else the Ritz value stays: counted, the caller reports it)."""
    theta = np.array(theta, dtype=np.complex128).reshape(-1)
    finite = np.isfinite(theta) & (np.abs(theta) > 0.0)
    if not np.any(finite):
        return theta, 0, 0
    largest = float(np.max(np.abs(theta[finite])))
    at_risk = np.flatnonzero(finite & (float(tolerance) * np.abs(theta) < SINGLE_BASIS_RELATION * largest))
    if on_device:
        import cupy as xp
    else:
        xp = np
    polished = 0
    for column in at_risk:
        vector = xp.asarray(np.ascontiguousarray(vectors[:, column], dtype=np.complex128))
        weighted = mass_product(vector)
        denominator = complex(xp.sum(vector * weighted))
        scale = float(xp.linalg.norm(vector)) * float(xp.linalg.norm(weighted))
        if not abs(denominator) > _POLISH_DENOMINATOR_FLOOR * scale:
            continue
        quotient = complex(xp.sum(weighted * matvec(vector))) / denominator
        del vector, weighted
        if (math.isfinite(quotient.real) and math.isfinite(quotient.imag)
                and abs(quotient - theta[column]) <= SINGLE_BASIS_POLISH_MOVE * abs(theta[column])):
            theta[column] = quotient
            polished += 1
    return theta, polished, int(at_risk.size) - polished


def _unit_row_kernel(dtype=np.complex128):
    """ElementwiseKernel row = w / sqrt(|w|^2) of a complex128 / complex64 w, |w|^2 read on the device from slot `slot`
    of the real view of the same precision (no sync)."""
    dtype = np.dtype(dtype)
    if dtype not in _UNIT_ROW_KERNELS:
        import cupy as cp
        complex_name, real_name = {np.dtype(np.complex128): ('complex128', 'float64'),
                                   np.dtype(np.complex64): ('complex64', 'float32')}[dtype]
        _UNIT_ROW_KERNELS[dtype] = cp.ElementwiseKernel(
            f'{complex_name} w, raw {real_name} squared, int64 slot', f'{complex_name} row',
            f'row = w * ({"float" if real_name == "float32" else "double"})'
            f'(1.0 / sqrt(fmax((double)squared[slot], {_UNIT_ROW_FLOOR!r})))',
            f'open_sol_krylov_unit_row_{complex_name}')
    return _UNIT_ROW_KERNELS[dtype]


def _gram_schmidt(basis, vector, coefficients, correction):
    """CGS2 of a cupy vector (in place; the basis dtype) against the orthonormal device rows of basis (k, n): both classical
    passes always, cuBLAS gemv on the rows as F-order (n, k) columns; coefficients (k,) = the summed projections. No
    host read (the caller packs it)."""
    from cupy import cublas
    columns = basis.T   # F-contiguous view: V^H w by op 'H', w - V c by op 'N'
    cublas.gemv('H', _ONE, columns, vector, _ZERO, coefficients)
    cublas.gemv('N', _MINUS_ONE, columns, coefficients, _ONE, vector)
    cublas.gemv('H', _ONE, columns, vector, _ZERO, correction)
    cublas.gemv('N', _MINUS_ONE, columns, correction, _ONE, vector)
    coefficients += correction


def miss_bound(outside, coupling, values):
    """The largest share that the starting vectors of a Krylov decomposition S V = V outside + V_next coupling (V[:, :b]
    the starting ones, b rows of coupling, no restart since) can have along the left eigenvector u of an eigenvalue of S
    equal to one of `values` that the decomposition does not show: u^H V_1 = -(u^H V_next) coupling (outside -
    value)^-1 E_1 and |u^H V_next| <= 1. 0 without values, inf where the decomposition does show one."""
    if not np.size(values):
        return 0.0
    size, block = outside.shape[0], coupling.shape[0]
    if size < block:
        return math.inf
    shifted = outside[None] - np.asarray(values)[:, None, None] * np.eye(size)
    try:
        solved = np.linalg.solve(shifted, np.broadcast_to(np.eye(size, block), (len(shifted), size, block)))
    except np.linalg.LinAlgError:
        return math.inf
    bound = float(np.max(np.linalg.norm(coupling @ solved, axis=(1, 2))))
    return bound if math.isfinite(bound) else math.inf


def miss_limit(n_unknowns, complex_values) -> float:
    """miss_bound below which a random start of n_unknowns numbers shows every copy but for a chance of MISS_CHANCE: a
    unit vector's share along a given one is below e with chance n e^2 (complex) or 0.8 sqrt(n) e (real)."""
    return math.sqrt(MISS_CHANCE / n_unknowns) if complex_values else MISS_CHANCE / math.sqrt(n_unknowns)


class _KrylovSchur:
    """One eigs_device run: the Krylov decomposition A V_p = V_{p+1} H (rows of V on the device, H (p+1, p) on the host)
    expanded to the basis size, Schur-ordered, checked and truncated per restart (module header); matvec_on_host: a
    numpy matvec, fed from the packed read of the previous step."""

    def __init__(self, matvec, n_unknowns, n_wanted, basis_size, tolerance, start_vector, resume,
                 matvec_on_host=False, capacity=0, basis_dtype=np.complex128):
        import cupy as cp
        import cupyx
        self.matvec = matvec
        self.matvec_on_host = bool(matvec_on_host)
        # basis rows, product, projections and |w|^2 in basis_dtype (complex64: SINGLE_BASIS_MIN_TOLERANCE); the matvec
        # gets complex128 rows, H stays complex128 on the host
        dtype = self.basis_dtype = np.dtype(basis_dtype)
        real_dtype = np.float32 if dtype == np.complex64 else np.float64
        # per application: the product w, the second-pass projections, one packed device buffer [coefficients (m + 1
        # slots), |w|^2 (real part of slot m + 1), host matvec: the next unit row] and its pinned host twin
        self._product = cp.empty(n_unknowns, dtype=dtype)
        self._correction = cp.empty(basis_size + 1, dtype=dtype)
        self._norm_slot = basis_size + 1
        packed_size = basis_size + 2 + (n_unknowns if self.matvec_on_host else 0)
        self._packed = cp.zeros(packed_size, dtype=dtype)
        self._packed_real = self._packed.view(real_dtype)
        self._host_packed = cupyx.empty_pinned((packed_size,), dtype=dtype)
        self._host_row = None   # matvec_on_host: (basis row, its host copy in the pinned buffer) of the next application
        # E4, device matvec: the H columns of an expansion and their |w|^2 stay on the device (row j = column j:
        # coefficients in slots 0..j, |w|^2 in the real part of slot m + 1), one read per expansion into a pinned twin
        self._columns = self._columns_real = self._host_columns = None
        if not self.matvec_on_host:
            self._columns = cp.zeros((basis_size, basis_size + 2), dtype=dtype)
            self._columns_real = self._columns.reshape(-1).view(real_dtype)
            self._host_columns = cupyx.empty_pinned((basis_size, basis_size + 2), dtype=dtype)
        self.n_unknowns = n_unknowns
        self.n_wanted = n_wanted
        self.basis_size = basis_size   # m: Arnoldi vectors before each restart (V holds m + 1 rows)
        self.keep = krylov_schur_keep(n_wanted, basis_size)
        self.tolerance = tolerance
        self.applications = 0
        self.hessenberg = np.zeros((basis_size + 1, basis_size), dtype=np.complex128)
        self.size = 0   # p: filled columns of H
        self._random = np.random.default_rng(_BREAKDOWN_SEED)
        self._state = None
        if resume is not None and resume[1].shape[1] < basis_size:   # a widening: the earlier decomposition kept
            kept_basis, kept_hessenberg = resume
            if kept_basis.dtype != dtype:
                raise ValueError(f'eigs_device: resumed a {kept_basis.dtype} basis as {dtype} (one search, one dtype)')
            self.size = kept_hessenberg.shape[1]
            if isinstance(kept_basis, np.ndarray):   # moved to the host by the caller: never two device bases
                self.basis = cp.empty((basis_size + 1, n_unknowns), dtype=dtype)
                self.basis[:self.size + 1].set(np.ascontiguousarray(kept_basis[:self.size + 1]))
            elif kept_basis.shape[0] >= basis_size + 1:   # its storage reserved the rows: expanded in place, no copy
                self.basis = kept_basis
            else:   # a second basis next to the first while copying (the caller drops the first afterwards)
                self.basis = cp.empty((max(basis_size, capacity) + 1, n_unknowns), dtype=dtype)
                self.basis[:self.size + 1] = kept_basis[:self.size + 1]
            self.hessenberg[:self.size + 1, :self.size] = kept_hessenberg
            return
        self.basis = cp.empty((max(basis_size, capacity) + 1, n_unknowns), dtype=dtype)   # V rows (+ reserve)
        if start_vector is None:
            start_vector = self._random.standard_normal(n_unknowns) + 1j * self._random.standard_normal(n_unknowns)
        vector = cp.asarray(start_vector, dtype=np.complex128)
        norm = float(cp.linalg.norm(vector))
        if not norm > 0.0:
            raise ValueError('eigs_device needs a nonzero start vector')
        self.basis[0] = vector / norm

    def state(self):
        """(device basis storage (>= m + 1 rows, n; the first m + 1 hold V), host H (m + 1, m)) of the last check, before
        any truncation (resume=)."""
        return self._state

    def run(self, max_restarts, judge=None):
        """(theta, host vectors (n, k), converged): restarts until the n_wanted largest |theta| meet the tolerance
        (ARPACK's test: Ritz estimate <= tol max(eps^(2/3), |theta|)), else the converged part after max_restarts; judge
        (wanted_pairs.PairJudge) decides instead: (None, None, whether it stopped the search), it keeps the pairs."""
        floor = float(np.finfo(np.float64).eps) ** (2.0 / 3.0)
        restarts, locked = 0, None   # locked: the values of the last _probe
        while True:
            self._expand()
            schur, unitary, residual_row = self._sorted_schur()
            if judge is not None:
                stop = judge(schur, residual_row, lambda coefficients: self._vectors(unitary @ coefficients))
                if stop or restarts >= max_restarts:
                    self._state = (self.basis, self.hessenberg.copy())
                    return None, None, stop
                self._truncate(schur, unitary, residual_row)
                restarts += 1
                continue
            values, ritz = np.linalg.eig(schur[:self.keep, :self.keep])   # unit columns
            estimates = np.abs(residual_row[:self.keep] @ ritz)
            order = np.argsort(-np.abs(values), kind='stable')
            wanted, following = order[:self.n_wanted], order[self.n_wanted]
            met = estimates[wanted] <= self.tolerance * np.maximum(np.abs(values[wanted]), floor)
            converged = bool(np.all(met))
            if converged or restarts >= max_restarts:
                if not converged:
                    wanted = wanted[met]
                answer = values[wanted], self._vectors(unitary[:, :self.keep] @ ritz[:, wanted])
                if converged and (locked is None or self._new_copies(answer[0], locked)):
                    locked = answer[0]
                    if not self._probe(locked):   # a copy was missed: on with it
                        restarts += 1
                        continue
                elif converged and restarts < max_restarts and estimates[following] > PROBE_SHARE * abs(
                        values[following]):   # nothing new since the probe, but the best theta outside is not known
                    self._truncate(schur, unitary, residual_row)
                    restarts += 1
                    continue
                self._state = (self.basis, self.hessenberg[:self.size + 1, :self.size].copy())
                return *answer, converged
            self._truncate(schur, unitary, residual_row)
            restarts += 1

    def _copy_distance(self):
        """Relative distance of values taken for copies of one: a loose tolerance knows them no better."""
        return max(COPY_DISTANCE, self.tolerance)

    def _new_copies(self, values, locked) -> bool:
        """Whether a value that could push the last one out has more copies among `values` than among `locked`."""
        sizes = np.abs(values)
        reach = self._copy_distance() * sizes
        gained = [np.count_nonzero(np.abs(known[None, :] - values[:, None]) <= reach[:, None], axis=1)
                  for known in (values, locked)]
        return bool(np.any((gained[0] > gained[1])[sizes > sizes.min() + reach]))

    def _probe(self, values):
        """After the wanted pairs `values` met the test: lock them and look for further copies from a new random vector
        (one start shows one copy; block_krylov header "Copies"): True when there are none that could enter the answer,
        False when one was missed and the search has to go on."""
        sizes = np.abs(values)
        edge = float(sizes.min()) * (1.0 + self._copy_distance())
        matters = values[sizes > edge]
        if not matters.size:
            return True
        keep, first = self.keep, self.n_wanted
        schur, unitary, residual_row = self._sorted_schur(first)
        self.keep = first
        self._truncate(schur, unitary, np.zeros_like(residual_row))
        self.keep = keep
        self.basis[first], self._host_row = self._fresh_direction(first), None
        limit = miss_limit(self.n_unknowns, True)
        while self.size < self.basis_size:
            self._expand(min(self.size + PROBE_STEPS, self.basis_size))
            outside = self.hessenberg[first:self.size, first:self.size]
            if float(np.max(np.abs(np.linalg.eigvals(outside)))) > edge:
                return False
            if miss_bound(outside, self.hessenberg[self.size:self.size + 1, first:self.size], matters) <= limit:
                return True
        for _ in range(MAX_RESTARTS):   # the basis is full: restarted until the best theta outside is known
            schur, unitary, residual_row = self._sorted_schur()
            found, ritz = np.linalg.eig(schur[:keep, :keep])
            order = np.argsort(-np.abs(found), kind='stable')
            if np.count_nonzero(np.abs(found) > edge) > matters.size:
                return False
            best = order[first]
            if abs(residual_row[:keep] @ ritz[:, best]) <= PROBE_SHARE * abs(found[best]):
                return True
            self._truncate(schur, unitary, residual_row)
            self._expand()
        raise RuntimeError('the search for further copies of the eigenvalues found did not settle')

    def _expand(self, stop=None):
        """Arnoldi steps from column p to `stop` (m; one operator application and one packed host read each; a device
        matvec: _expand_device)."""
        stop = self.basis_size if stop is None else stop
        if not self.matvec_on_host:
            self._expand_device(stop)
            return
        for column in range(self.size, stop):
            # the next row came with the previous read (else one transfer: restarts, resume)
            product = self.matvec(np.asarray(self._host_vector(column), dtype=np.complex128))
            self._product.set(np.ascontiguousarray(product, dtype=self.basis_dtype))
            self.applications += 1
            coefficients, norm = self._orthogonalized(column + 1)
            self.hessenberg[:column + 1, column] = coefficients
            if norm <= 1e-12 * math.sqrt(float(np.sum(np.abs(coefficients) ** 2)) + norm ** 2):
                self.basis[column + 1] = self._fresh_direction(column + 1)   # invariant subspace: H[column + 1] = 0
                self._host_row = None
            else:
                self.hessenberg[column + 1, column] = norm
        self.size = stop

    def _expand_device(self, stop):
        """Arnoldi steps from column p to `stop` on a device matvec (E4): CGS2, |w|^2 and the next unit row on the
        device per step, the H columns read once afterwards; a breakdown found in that read gets a fresh direction and
        the steps after it are redone (they were built on a round-off row)."""
        from .pcg import device_vector_dot
        row_slots = self.basis_size + 2
        while self.size < stop:
            first = self.size
            for column in range(first, stop):
                self._product[...] = self.matvec(self._operand(column))   # complex64 basis: the product cast down
                self.applications += 1
                rows = column + 1
                _gram_schmidt(self.basis[:rows], self._product, self._columns[column, :rows],
                              self._correction[:rows])
                flat = self._product.view(self._columns_real.dtype)
                squared_slot = 2 * (column * row_slots + self._norm_slot)   # real part, real view of the rows
                device_vector_dot(flat, flat, out=self._columns_real[squared_slot])
                _unit_row_kernel(self.basis_dtype)(self._product, self._columns_real, np.int64(squared_slot),
                                                   self.basis[rows])
            host = self._host_columns[first:stop]
            self._columns[first:stop].get(out=host)
            self.size = stop
            for column in range(first, stop):
                line = host[column - first]
                coefficients = line[:column + 1]
                norm = math.sqrt(max(float(line[self._norm_slot].real), 0.0))
                self.hessenberg[:column + 1, column] = coefficients
                if norm <= 1e-12 * math.sqrt(float(np.sum(np.abs(coefficients) ** 2)) + norm ** 2):
                    self.hessenberg[column + 1, column] = 0.0   # invariant subspace
                    self.basis[column + 1] = self._fresh_direction(column + 1)
                    self.size = column + 1
                    break
                self.hessenberg[column + 1, column] = norm

    def _orthogonalized(self, rows):
        """CGS2 of the product against the first `rows` rows, basis[rows] = its unit vector (normalised on the device),
        then one read of [coefficients, |w|^2(, the new row)]: (host coefficients, norm)."""
        from .pcg import device_vector_dot
        coefficients = self._packed[:rows]
        _gram_schmidt(self.basis[:rows], self._product, coefficients, self._correction[:rows])
        flat = self._product.view(self._packed_real.dtype)
        squared_slot = 2 * self._norm_slot   # real part of the norm slot in the real view
        device_vector_dot(flat, flat, out=self._packed_real[squared_slot])
        _unit_row_kernel(self.basis_dtype)(self._product, self._packed_real, np.int64(squared_slot), self.basis[rows])
        if self.matvec_on_host:
            self._packed[self._norm_slot + 1:] = self.basis[rows]
        size = self._packed.size if self.matvec_on_host else self._norm_slot + 1
        host = self._host_packed[:size]
        self._packed[:size].get(out=host)
        if self.matvec_on_host:
            self._host_row = (rows, host[self._norm_slot + 1:])
        return host[:rows].copy(), math.sqrt(max(float(host[self._norm_slot].real), 0.0))

    def _host_vector(self, row):
        """Host copy of basis[row] for a host matvec: the one the last read brought, else one transfer."""
        import cupy as cp
        if self._host_row is not None and self._host_row[0] == row:
            return self._host_row[1]
        return cp.asnumpy(self.basis[row])

    def _operand(self, row):
        """basis[row] as the matvec takes it: complex128 (a complex64 basis row cast up)."""
        vector = self.basis[row]
        return vector if vector.dtype == np.complex128 else vector.astype(np.complex128)

    def _fresh_direction(self, rows):
        """A unit random device vector orthogonal to the first `rows` basis rows (after an invariant subspace)."""
        import cupy as cp
        vector = cp.asarray(self._random.standard_normal(self.n_unknowns)
                            + 1j * self._random.standard_normal(self.n_unknowns), dtype=self.basis_dtype)
        scratch = cp.empty((2, rows), dtype=self.basis_dtype)
        _gram_schmidt(self.basis[:rows], vector, scratch[0], scratch[1])
        return vector / cp.linalg.norm(vector)

    def _sorted_schur(self, keep=None):
        """(T, Q, b Q): the complex Schur form S = Q T Q^H of H[:m, :m] with the `keep` largest |eigenvalues| leading
        (LAPACK trsen by position: a reordering never fails in complex arithmetic) and the residual row b = H[m, :m]."""
        import scipy.linalg
        size = self.size
        schur, unitary = scipy.linalg.schur(self.hessenberg[:size, :size], output='complex')
        select = np.zeros(size, dtype=np.int32)
        select[np.argsort(-np.abs(np.diag(schur)), kind='stable')[:self.keep if keep is None else keep]] = 1
        trsen = scipy.linalg.get_lapack_funcs('trsen', (schur,))
        result = trsen(select, schur, unitary, lwork=max(1, size * size))
        if result[-1] != 0:
            raise RuntimeError(f'eigs_device: LAPACK trsen failed (info {result[-1]})')
        schur, unitary = np.triu(result[0]), result[1]
        return schur, unitary, self._coupling(size) @ unitary

    def _coupling(self, size):
        """The residual row (block_krylov: rows) of H behind its first `size` columns."""
        return self.hessenberg[size, :size]

    def _truncate(self, schur, unitary, residual_row):
        """Keep the leading `keep` Schur vectors: V_keep = V_m Q[:, :keep], H = [T_keep; (b Q)_keep], p = keep."""
        import cupy as cp
        keep, size = self.keep, self.size
        coefficient_rows = cp.asarray(np.ascontiguousarray(unitary[:, :keep].T), dtype=self.basis_dtype)
        for start, stop in _column_chunks(self.n_unknowns, size):   # in place: each chunk read before it is written
            self.basis[:keep, start:stop] = coefficient_rows @ self.basis[:size, start:stop]
        self.basis[keep] = self.basis[size]
        if self._host_row is not None and self._host_row[0] == size:   # the residual row moved, its host copy holds
            self._host_row = (keep, self._host_row[1])
        self.hessenberg[:] = 0.0
        self.hessenberg[:keep, :keep] = schur[:keep, :keep]
        self.hessenberg[keep, :keep] = residual_row[:keep]
        self.size = keep

    def _vectors(self, coefficients):
        """Host (n, k) Ritz vectors V_m C of an (m, k) coefficient matrix (device products by column chunks)."""
        import cupy as cp
        coefficient_rows = cp.asarray(np.ascontiguousarray(coefficients.T), dtype=self.basis_dtype)
        vectors = np.empty((self.n_unknowns, coefficient_rows.shape[0]), dtype=np.complex128)
        for start, stop in _column_chunks(self.n_unknowns, self.basis_size):
            vectors[start:stop] = cp.asnumpy(coefficient_rows @ self.basis[:self.basis_size, start:stop]).T
        return vectors


class _HostKrylovSchur(_KrylovSchur):
    """The numpy twin of _KrylovSchur (eigs_host): basis rows in host memory, a numpy matvec, CGS2 by BLAS gemv on the
    rows (no conjugated basis copy); run / Schur ordering / restart test shared, so a widening resumes as on the device.
    block: residual rows of the decomposition, more than one in block_krylov.BlockKrylovSchur."""

    block = 1

    def __init__(self, matvec, n_unknowns, n_wanted, basis_size, tolerance, start_vector, resume, capacity=0):
        self.matvec = matvec
        self.matvec_on_host = True
        self._product = np.empty(n_unknowns, dtype=np.complex128)
        self._host_row = None
        self.n_unknowns = n_unknowns
        self.n_wanted = n_wanted
        self.basis_size = basis_size
        self.keep = krylov_schur_keep(n_wanted, basis_size)
        self.tolerance = tolerance
        self.applications = 0
        self.hessenberg = np.zeros((basis_size + 1, basis_size), dtype=np.complex128)
        self.size = 0
        self._random = np.random.default_rng(_BREAKDOWN_SEED)
        self._state = None
        if resume is not None and resume[1].shape[1] < basis_size:   # a widening: the earlier decomposition kept
            kept_basis, kept_hessenberg = resume
            self.size = kept_hessenberg.shape[1]
            if kept_basis.shape[0] >= basis_size + 1:   # reserved rows (np.empty: untouched pages until used)
                self.basis = kept_basis
            else:
                self.basis = np.empty((max(basis_size, capacity) + 1, n_unknowns), dtype=np.complex128)
                self.basis[:self.size + 1] = kept_basis[:self.size + 1]
            self.hessenberg[:self.size + 1, :self.size] = kept_hessenberg
            return
        self.basis = np.empty((max(basis_size, capacity) + 1, n_unknowns), dtype=np.complex128)
        if start_vector is None:
            start_vector = self._random.standard_normal(n_unknowns) + 1j * self._random.standard_normal(n_unknowns)
        vector = np.asarray(start_vector, dtype=np.complex128)
        norm = float(np.linalg.norm(vector))
        if not norm > 0.0:
            raise ValueError('eigs_host needs a nonzero start vector')
        self.basis[0] = vector / norm

    def _expand(self, stop=None):
        """Arnoldi steps from column p to `stop` (m; one operator application each)."""
        stop = self.basis_size if stop is None else stop
        for column in range(self.size, stop):
            self._product[...] = self.matvec(self.basis[column])
            self.applications += 1
            coefficients, norm = self._orthogonalized(column + 1)
            self.hessenberg[:column + 1, column] = coefficients
            if norm <= 1e-12 * math.sqrt(float(np.sum(np.abs(coefficients) ** 2)) + norm ** 2):
                self.basis[column + 1] = self._fresh_direction(column + 1)   # invariant subspace: H[column + 1] = 0
            else:
                self.hessenberg[column + 1, column] = norm
        self.size = stop

    @staticmethod
    def _host_gram_schmidt(rows, vector):
        """CGS2 of `vector` (in place) against the orthonormal rows (k, n): V^H w = conj(V conj(w)), w -= c V (gemv
        on the C-contiguous rows both ways); the summed projections."""
        coefficients = np.conj(rows @ np.conj(vector))
        vector -= coefficients @ rows
        correction = np.conj(rows @ np.conj(vector))
        vector -= correction @ rows
        return coefficients + correction

    def _orthogonalized(self, rows):
        coefficients = self._host_gram_schmidt(self.basis[:rows], self._product)
        norm = float(np.linalg.norm(self._product))
        np.multiply(self._product, 1.0 / max(norm, _UNIT_ROW_FLOOR), out=self.basis[rows])
        return coefficients, norm

    def _fresh_direction(self, rows):
        vector = self._random.standard_normal(self.n_unknowns) + 1j * self._random.standard_normal(self.n_unknowns)
        self._host_gram_schmidt(self.basis[:rows], vector)
        return vector / np.linalg.norm(vector)

    def _truncate(self, schur, unitary, residual_row):
        keep, size, block = self.keep, self.size, self.block
        coefficient_rows = np.ascontiguousarray(unitary[:, :keep].T)
        for start, stop in _column_chunks(self.n_unknowns, size):   # in place: each chunk read before it is written
            self.basis[:keep, start:stop] = coefficient_rows @ self.basis[:size, start:stop]
        self.basis[keep:keep + block] = self.basis[size:size + block]
        self.hessenberg[:] = 0.0
        self.hessenberg[:keep, :keep] = schur[:keep, :keep]
        self.hessenberg[keep:keep + block, :keep] = residual_row[..., :keep]
        self.size = keep

    def _vectors(self, coefficients):
        coefficient_rows = np.ascontiguousarray(coefficients.T)
        vectors = np.empty((self.n_unknowns, coefficient_rows.shape[0]), dtype=self.basis.dtype)
        for start, stop in _column_chunks(self.n_unknowns, self.size):
            vectors[start:stop] = (coefficient_rows @ self.basis[:self.size, start:stop]).T
        return vectors


def _column_chunks(n_unknowns, rows):
    """(start, stop) unknown ranges of about KRYLOV_CHUNK_BYTES of `rows` complex128 basis rows each (the restart and
    Ritz products: a (keep, n) temporary was 48 / 96 rows of the Mie example's 331 MiB run high-water)."""
    width = max(1024, KRYLOV_CHUNK_BYTES // (16 * max(int(rows), 1)))
    return [(start, min(start + width, n_unknowns)) for start in range(0, n_unknowns, width)]


def time_estimate(values, work):
    """Run-time recipe of an arpack_shift_invert role (core.time_estimate.SolverWork, solves = eigen solves of
    work.eigenpairs each): shift factorisations (host SuperLU) and operator applications (a triangular solve, or the
    caller's product_ops for a factor-free inverse, + the Arnoldi orthogonalisation); cuDSS factorizations: _cudss_ops
    (2D the profile's cudss curves, 3D the fitted recipe above), other dimensions not estimated. work.plan_reused
    marks a ShiftPencil caller (its set-up once, host M products, per-shift combination; work.nnz = the pencil's
    entries); the device Krylov-Schur wherever eigs runs it (gpu backend, device_arnoldi_fits; work.device_arnoldi
    forces it: solve_resonances' own factor; work.single_basis: its complex64 basis, half the CGS2 bytes, single-rate
    flops); cudss_mixed below MIXED_EIGEN_MIN_UNKNOWNS rows (work.operator_rows, else work.unknowns) priced as cudss
    (S5c); PARDISO and MUMPS on their own curves (direct_estimates.host_direct_factor_ops).
    Applications per eigen solve: a host search block_krylov.search_applications, on the device work.restarts of the
    Krylov-Schur search counted as the code runs it (krylov_schur_applications); a caller's own count
    (applications_per_basis x the basis: judged searches, factor-free inverses) before both."""
    from dataclasses import replace
    from ..core import time_estimate as te
    from . import block_krylov
    # the runtime's size rules read the rows of the factored operator (factorization_for), not an equivalent size
    mixed_rule_rows = float(work.operator_rows or work.unknowns)
    factorization = expected_factorization(values, mixed_rule_rows, work.symmetric)
    if factorization == 'cudss_mixed' and mixed_rule_rows < MIXED_EIGEN_MIN_UNKNOWNS:
        factorization = 'cudss'   # S5c: a model runtime factors small operators in double
    on_device = factorization in CUDSS_FACTORIZATIONS and not work.product_ops
    if on_device and work.dimensions not in (2, 3):
        return te.TimeEstimate(not_estimated=(f"arpack_shift_invert factorization '{factorization}' "
                                              f"({work.dimensions}D)",))
    n_unknowns = float(work.unknowns)
    wanted = max(int(work.eigenpairs), 1)
    basis = arnoldi_basis_size(wanted, max(int(n_unknowns), 1), int(values.get('subspace_size', 0)),
                               work.default_basis)
    complex_factor = 4.0 if work.complex else 1.0
    # plan_reused: a ShiftPencil caller (modal.ModalPencil): one M product per application (scipy mode 3 / eigs on
    # (K - sigma M)^-1 M); per shift a one-pass host combination of K and M (+ SuperLU's CSC copy), or with a
    # DevicePencil (cuDSS, >= DEVICE_PENCIL_MIN_ENTRIES entries) the device refresh (2D device curve) and device M products
    pencil_caller = work.plan_reused and not work.product_ops
    value_bytes, entries = float(work.value_bytes), float(work.nnz)
    terms = float(work.pencil_terms)   # K_1 .. K_m and M (loaded: K, B, M)
    device_pencil = pencil_caller and on_device and entries >= DEVICE_PENCIL_MIN_ENTRIES
    # the device Krylov-Schur (eigs: device_arnoldi_fits) on a gpu run (work.run_backend: `backend` is 'cpu' for host
    # SuperLU curves): on a device matvec (a cuDSS factor outside a pencil, a DevicePencil), else around the host one;
    # a real work is eigsh (eigsh_shifted / eigsh_inverse: host Lanczos), a complex one eigs (a complex Hermitian
    # eigsh_shifted pencil is priced as eigs: unchecked)
    lanczos = not work.complex
    device_matvec = on_device and (not pencil_caller or device_pencil)
    device_arnoldi = (not lanczos and (work.device_arnoldi or work.run_backend == 'gpu')
                      and device_arnoldi_fits(n_unknowns, basis, host_matvec=not device_matvec))
    block, kind = 1, 'general'
    if not device_arnoldi and (pencil_caller or not work.applications_per_basis):
        block, kind, basis = _estimated_search(values, work, factorization, wanted, pencil_caller)
        host_applications = block_krylov.search_applications(wanted, block, kind)
    else:
        host_applications = 0.0
    plan = ()
    if on_device:
        cudss_work = replace(work, device_values=True) if device_pencil else work
        apply, plan, factorisation = _cudss_ops(factorization, replace(cudss_work, device_arnoldi=True)
                                                if device_arnoldi and device_matvec else cudss_work)
        if not work.plan_reused:   # a plan with every factorisation: the run keeps the ordering of a pattern
            # (study.cudss_orderings_kept), so only the first one reorders (unless work.ordering_kept priced it kept)
            from .direct_estimates import CUDSS_KEPT_ORDERING_PLAN_FRACTION, cudss_plan_fraction
            kept_share = CUDSS_KEPT_ORDERING_PLAN_FRACTION / cudss_plan_fraction(work)
            shifts = max(float(work.factorizations), 1.0)
            factorisation = (((1.0 + (shifts - 1.0) * kept_share) / shifts, *plan), *factorisation)
            plan = ()
    else:   # host SuperLU, PARDISO / MUMPS on their profile curves (each shift a new analysis: conservative); the
        # solves of a mixed factor take one refinement step (the eigen polish)
        from .direct_estimates import HOST_DIRECT_POLISH_SOLVES, host_curve_library, host_direct_factor_ops
        library = host_curve_library(factorization)
        solve_scale = work.solve_scale * (HOST_DIRECT_POLISH_SOLVES if factorization in MIXED_FACTORIZATIONS
                                          and mixed_rule_rows >= MIXED_EIGEN_MIN_UNKNOWNS else 1.0)
        apply = work.product_ops or (te.HostSolve(n_unknowns, work.dimensions, work.complex, rhs=work.rhs,
                                                  scale=solve_scale, library=library, together=block),)
        factorisation = host_direct_factor_ops(library, n_unknowns, work.dimensions, work.complex, work.factor_scale,
                                               symmetric=work.symmetric)
        if pencil_caller:   # SuperLU's CSC copy of the shifted operator
            factorisation += (te.HostStream(2.0 * (value_bytes + te.INDEX_BYTES) * entries),)
    if pencil_caller and not device_pencil:   # the one-pass host combination (every term read, 1 written)
        factorisation += (te.HostStream((terms + 1.0) * value_bytes * entries),)
    if device_pencil and terms > 2.0:   # DevicePencil.combined: terms beyond the device curve's two (lower-stored)
        factorisation += (te.Elementwise(2.0 * (terms - 2.0) * value_bytes * LOWER_STORED_FRACTION * entries,
                                         (terms - 2.0) * value_bytes * LOWER_STORED_FRACTION * entries,
                                         launches=int(terms - 2.0)),)
    if pencil_caller:   # DevicePencil: its M term on the device (+ a vector each way for host ARPACK)
        apply += (((te.Spmv(n_unknowns, entries, int(value_bytes)),)
                   + (() if device_arnoldi else (te.Transfer(2.0 * value_bytes * n_unknowns),)))
                  if device_pencil else
                  (te.HostStream((value_bytes + te.INDEX_BYTES) * entries + 3.0 * value_bytes * n_unknowns),))
    if device_arnoldi:
        # eigs_device (S5b): CGS2 reads ~3 x the complex128 basis per application (4 gemv over rows 0..j, j ~ 0.75 m
        # between restarts), the restart product V Q amortised over the applications, ~9 launches, one packed host
        # read (E4, a device matvec: one read per expansion of m - keep steps); around a host SuperLU solve a
        # complex128 vector each way (a cuDSS solve_host curve holds its own)
        reads = 1.0 / max(basis - krylov_schur_keep(wanted, basis), 1) if device_matvec else 1.0
        row_bytes = 8.0 if work.single_basis else 16.0   # a complex64 basis (eigs_device single_basis): cgemv rows
        arnoldi = (te.Elementwise(3.0 * row_bytes * n_unknowns * basis, 3.0 * row_bytes * n_unknowns, launches=9),
                   te.DenseFlops(4.0 * complex_factor * n_unknowns * basis, single=bool(work.single_basis)),
                   te.Sync(reads))
        if not on_device:
            arnoldi += ((2.0, te.Transfer(16.0 * n_unknowns)),)
    else:   # host ARPACK: the n x basis vectors streamed ~twice per application (Gram-Schmidt and update; memory-bound,
        # S9: the Mie sphere's ~15 ms per application were priced as flops alone) + its restart flops
        arnoldi = (te.HostStream(2.0 * value_bytes * n_unknowns * basis),
                   te.DenseFlops(4.0 * complex_factor * n_unknowns * basis, host=True))
    application = apply + arnoldi
    solves = float(work.solves)
    if host_applications:   # tested while the basis grows
        per_solve = host_applications
        per_solve_limit = float(basis * MAX_RESTARTS)
    elif work.restarts is not None:   # a Krylov-Schur search (the caller knows its path): the count the code runs
        if work.applications_per_basis:
            raise ValueError(f"arpack_shift_invert time recipe of physics '{work.physics}': restarts (a Krylov-Schur "
                             'search) and applications_per_basis (host searches) are alternatives, got both')
        per_solve = krylov_schur_applications(wanted, basis, work.restarts)
        per_solve_limit = krylov_schur_applications(wanted, basis, MAX_RESTARTS)
    else:
        per_solve = (work.applications_per_basis or APPLICATIONS_PER_BASIS_GUESS) * basis
        per_solve_limit = float(basis * MAX_RESTARTS)
    items = [te.TimeItem(APPLICATIONS_ITEM, 'application', solves * per_solve,
                         'guess', application, limit=solves * per_solve_limit, per_step=work.per_step,
                         counter=work.counter('operator_applications'), seconds_counter=work.counter('eigen_seconds'))]
    if pencil_caller and work.factorizations:   # ShiftPencil: the terms placed on K's pattern by a key search (FEM)
        key_search = 8.0 * math.log2(max(entries, 2.0))   # int64 keys of every term, searchsorted + scatter per non-K term
        setup = (te.HostStream((2.0 * 8.0 * terms + (terms - 1.0) * key_search + terms * value_bytes) * entries),
                 te.PythonCalls(10 * terms))
        if device_pencil:   # every term uploaded and lower-taken (ModalPencil vouches: no symmetry sort); device_mass
            # mirrors M's lower triangle once (int64 keys, a device searchsorted, the gather)
            setup += (te.Transfer(terms * value_bytes * entries),
                      te.Elementwise(terms * value_bytes * entries, terms * value_bytes * LOWER_STORED_FRACTION * entries,
                                     launches=2 * int(terms)),
                      te.Elementwise((6.0 * 8.0 + key_search) * entries, (value_bytes + te.INDEX_BYTES) * entries,
                                     launches=10))
        items.append(te.TimeItem(PENCIL_SETUP_ITEM, 'assembly', 1.0, 'exact', setup))
    if not work.product_ops and work.factorizations:
        if plan:
            items.append(te.TimeItem(PLAN_ITEM, 'plan', 1.0, 'exact', plan))
        items.append(te.TimeItem(FACTORISATIONS_ITEM, 'factorisation', float(work.factorizations),
                                 work.factorizations_kind, factorisation,
                                 per_step=work.factor_per_step, counter=work.counter('eigen_factorizations'),
                                 seconds_counter=work.counter('eigen_factor_seconds')))
    return te.TimeEstimate(tuple(items))


def _estimated_search(values, work, factorization, wanted, pencil) -> tuple:
    """(vectors solved together, block_krylov.SEARCH_VECTORS kind, basis rows) of a host search of the recipe: of a
    pencil (eigsh_shifted, eigs_shifted) or on a caller's factor (eigs_host, work.restarts), else (eigs) a map of one
    vector. A complex Hermitian pencil is priced as a complex symmetric one."""
    from . import block_krylov
    kind = 'general' if not pencil else 'complex symmetric' if work.complex else 'self-adjoint'
    unknowns, block = max(int(work.unknowns), 1), 1
    own_factor = not work.product_ops and (pencil or work.restarts is not None)
    if own_factor and factorization in block_krylov.COLUMN_SHARE:
        costs = block_krylov.vector_costs(factorization, unknowns, work.dimensions, work.complex)
        block = block_krylov.search_block_size(wanted, costs, int(values.get('block_size', 0)), kind)
        while block > 1 and not block_krylov.block_search_fits(wanted, block, unknowns):
            block //= 2
    return block, kind, block_krylov.block_basis_size(wanted, block, unknowns, int(values.get('subspace_size', 0)),
                                                      work.default_basis, kind, own_factor)


def _cudss_ops(factorization, work):
    """(ops per operator application, plan ops, factorisation ops) of a cuDSS factor. 2D: work.rhs solve_host calls,
    plan and factorisation on the profile curves (direct_estimates.cudss_2d_ops). 3D curl-curl (the
    fitted recipe): a vector each way, work.rhs solves each streaming the factor (cudss_mixed: complex64 solves + a
    complex128 residual product per solve), and the host plan + device factorisation; a real operator (value_bytes 8)
    scaled by CUDSS_REAL_BYTES / CUDSS_REAL_FACTOR_TIME, below the fitted sizes with cudss_3d_small_ops."""
    from ..core import time_estimate as te
    from .direct_estimates import cudss_3d_small_ops, cudss_plan_fraction
    n_unknowns = float(work.unknowns)
    mixed = factorization == 'cudss_mixed'
    if work.dimensions == 2:
        from .direct_estimates import cudss_2d_ops
        plan, factor, solve = cudss_2d_ops(mixed, work)
        return ((float(work.rhs), solve),), (plan,), (factor,)
    value_bytes = float(work.value_bytes)
    real_bytes, real_time = (1.0, 1.0) if work.complex else (CUDSS_REAL_BYTES, CUDSS_REAL_FACTOR_TIME)
    device_bytes = (CUDSS_BYTES_PER_UNKNOWN * n_unknowns * (n_unknowns / CUDSS_REFERENCE_UNKNOWNS) ** CUDSS_BYTES_GROWTH
                    * (1.0 if mixed else CUDSS_DOUBLE_BYTES) * real_bytes)
    solve = te.Elementwise(CUDSS_SOLVE_READS * device_bytes, value_bytes * n_unknowns)
    small_share, small_factor, small_solve = cudss_3d_small_ops(mixed, work)
    fitted_solves = (1.0 - small_share) * float(work.rhs)
    transfers = () if work.device_arnoldi else ((2.0, te.Transfer(value_bytes * n_unknowns)),)   # eigs_device: none
    apply = transfers + ((small_share * float(work.rhs), small_solve),) + (
        ((fitted_solves * CUDSS_MIXED_SOLVES_PER_SOLVE, solve),
         (fitted_solves, te.Spmv(n_unknowns, work.nnz, int(work.value_bytes)))) if mixed else ((fitted_solves, solve),))
    flops = (CUDSS_FACTOR_FLOPS * (n_unknowns / CUDSS_REFERENCE_UNKNOWNS) ** CUDSS_FACTOR_GROWTH
             * (1.0 if mixed else CUDSS_DOUBLE_FACTOR_TIME) * real_time)
    return (apply, (te.HostStream(CUDSS_PLAN_HOST_BYTES * n_unknowns * cudss_plan_fraction(work)),),
            (te.DenseFlops(flops), (small_share, small_factor)))
