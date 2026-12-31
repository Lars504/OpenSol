"""'block_eigen' solver type runtime (role 'eigen'): the factor-free preconditioned block eigensolver (LOBPCG with soft
locking, row-block storage and chunked in-place updates) of the lowest eigenpairs of a real symmetric or complex
Hermitian pencil K x = lambda M x on caller block callbacks; float64, or 'mixed' (a float32 phase, then float64 to the
tolerance); counted. numpy only at module level."""
import math
import time

import numpy as np

from .step_times import SEARCH, timed

# Layout (consumer rules: solvers sub file "block_eigen"): one search block of b = wanted + guard rows. Three row stores
# S, KS = K S, MS = M S of (3 b, n) in the phase dtype hold the basis [X (b rows) | W (active rows) | P (active rows)]
# and its two products, every row a C-contiguous vector (what the physics' kernels take): 9 b n values, nothing else
# of that size. Per iteration (Knyazev 2001; implicit P and soft locking after Hetmaniuk-Lehoucq 2006 / Duersch et al.
# 2018):
#  1. R = KX - Lambda MX into the KS W slots (two block launches), ||R_i|| and ||MX_i|| by column chunks, ONE host read;
#     rows at the tolerance lock (they stay in X and the Rayleigh-Ritz, without W / P rows);
#  2. the active residual rows moved up (row copies, forward: a destination never precedes its source's reader), the
#     caller's preconditioner into the S W slots, the mask, one projection against X (W -= X (MX W^T): X is
#     M-orthonormal after every Rayleigh-Ritz), then the caller's K and M products of W into KS / MS;
#  3. the last P rows of the active set moved behind W (forward copies in S, KS, MS);
#  4. Rayleigh-Ritz on the m = b + 2 n_active rows: A = S KS^T, B = S MS^T (two GEMMs, ONE host read), on the host
#     diag(B)^-1/2 scaled, B's eigenvalues below DROP x the largest dropped (a dependent W / P direction), the lowest b
#     Ritz pairs;
#  5. X = C^T S and P = C_(W,P)^T S_(W,P) for S, KS and MS by column chunks of CHUNK_BYTES (each chunk read into the
#     scratch before it is written: in place, no second (b, n) block).
# The callbacks get all their rows in one call and should run them in one launch each (solid_mechanics_3d: the
# BrickKernels *_rows entries and multigrid3d.BlockCycle), so a launch carries the block; only the wanted rows must
# converge, the guard rows just widen the search space (callers ask the eigenpairs they keep, no margin on top).
# Mixed: the float32 phase stops at max(tolerance, SINGLE_PHASE_TOLERANCE) or when the worst wanted residual stalls
# (STALL_ITERATIONS without a STALL_RATIO gain, counted only once it has been below STALL_ARMED_RESIDUAL: the float32
# rounding floor ~eps32 lambda_max / lambda of the products, not the O(1) start-up plateau of a weak preconditioner);
# X is cast to float64 (the float32 stores are the first halves of the float64 stores' buffers, allocated once per
# run, so the cast holds no second set) and LOBPCG continues there to the tolerance. Float32 halves the
# operator bandwidth and runs the dense block products (Gram matrices, projections, rotations) at the full float32 rate
# of consumer GPUs (float64 there: 1/32 - 1/64); the float64 phase starts near the answer.
# Problems with fewer free unknowns than DENSE_MAX_RATIO x b go to a dense eigh of the applied K and M (no LOBPCG).
#
# Complex Hermitian pencils (complex_rows): row i of S holds the entries of the vector x_i itself, not of its conjugate,
# and "^T" above reads as follows (S (m, n), C (m, b), ^* = entrywise conjugate):
#  - Gram matrices A_ij = x_i^H K x_j = sum_q S_iq^* (KS)_jq, so A = S^* KS^T and B = S^* MS^T (Hermitian; the plain
#    S KS^T is a complex symmetric matrix without meaning here);
#  - y_a = sum_i C_ia x_i gives Y = C^T S, C NOT conjugated, and y_a^H K y_b = (C^H A C)_ab: Rayleigh-Ritz takes the
#    eigenvectors of the Hermitian (A, B) with C^H B C = I and _rotate the plain transpose;
#  - projection: w_j -= sum_i x_i (x_i^H M w_j) with x_i^H M w_j = (M x_i)^H w_j, so c = MX^* W^T and W -= c^T X;
#  - norms: sum |z|^2 is the sum of squares of the row viewed as 2 n reals (_real_view: no conjugate, no temporary).
# Conjugates are made per column chunk (_conjugate_products), never of a whole block. The dtypes are complex64 /
# complex128 where the text says float32 / float64, thresholds and DROP are those of the real precision, and the stores
# take twice the bytes. The spectrum of K^* is that of K: a missing conjugate shows in residuals, not in eigenvalues.
#
# Start rows (start_rows): each is masked and scaled to the largest entry 1 (the dtype cast cannot overflow); the block
# rows that they do not fill are random. Repeated, zero or nearly dependent start rows would leave the first
# Rayleigh-Ritz with fewer than b directions: there (only with start rows) the directions that DROP removes are
# replaced by further random rows, and a second Rayleigh-Ritz on b rows follows. n >= DENSE_MAX_RATIO b keeps random
# rows well independent of the rest; a second collapse is an error as in every other Rayleigh-Ritz.
# Accurate start rows can lack a mode (a copy of a degenerate one, a mode that moved below the others): the wanted rows
# are then converged at once, all of them eigenvectors, one of them the wrong one. Only the random rows hold the missing
# one, so with start rows the search also waits for the best random row (watched_row, at least one is kept): its
# relative residual at WATCHED_RESIDUAL r leaves its value an error of about r^2, and a mode below the wanted ones would
# have moved among them. Without start rows every row is random and none can be missing.

DEFAULT_TOLERANCE = 1e-8       # relative residual ||K x - lambda M x|| / (|lambda| ||M x||) of every wanted pair
WATCHED_RESIDUAL = 0.1         # relative residual of the best random row beside start rows (module notes)
DEFAULT_MAX_ITERATIONS = 1000  # max_iterations 0 and no caller default
GUARD_FRACTION = 0.25          # guard vectors (auto) = max(MIN_GUARD_VECTORS, ceil(GUARD_FRACTION x wanted))
MIN_GUARD_VECTORS = 2
SINGLE_PHASE_TOLERANCE = 1e-4  # mixed: the float32 phase stops here at the latest (then float64)
STALL_ITERATIONS = 8           # iterations whose best worst-wanted residual must beat STALL_RATIO x the best before ...
STALL_RATIO = 0.9              # ... else the float32 phase ends (mixed), or the float64 one stops unconverged
DOUBLE_STALL_ITERATIONS = 40   # float64: a stall that long is the rounding floor (tolerance too tight)
STALL_ARMED_RESIDUAL = 1e-2    # float32: no stall is declared before the worst wanted residual has been below this
# float64: armed only within this factor of the tolerance (its floor eps64 cond sits near a too tight tolerance; a slow
# Jacobi plateau at 1e-4 is no floor: it runs on to the iteration limit and says so)
DOUBLE_STALL_ARMED_FACTOR = 100.0
CHUNK_BYTES = 8 * 2 ** 20      # scratch of one column chunk of a block product
# Rayleigh-Ritz basis drop (eigenvalues of the diag-scaled B below this x the largest): above the Gram rounding of the
# real precision (float32 GEMMs over ~1e6 entries: ~1e-6 relative entries), so a noise direction is never amplified
DROP = {np.dtype(np.float32): 1e-5, np.dtype(np.float64): 1e-12}
DENSE_MAX_RATIO = 6            # fewer free unknowns than this x the block: dense eigh
START_SEED = 23
PRECISIONS = ('mixed', 'double')
PRECONDITIONERS = ('multigrid', 'jacobi')
# time recipe guesses (a priori, never fitted): iterations per decade of the residual with a multigrid preconditioner,
# the float32 share of a mixed run's iterations
MULTIGRID_ITERATIONS_PER_DECADE = 6.0
MIXED_SINGLE_FRACTION = 0.6
# labels of time_estimate's items (the float32 and the float64 phase), named by the solve methods
ITERATIONS_ITEMS = ('block eigen iterations (float32)', 'block eigen iterations (float64)')


def block_size(n_wanted, guard_vectors=0) -> int:
    """Rows of the search block: the wanted eigenpairs + guard vectors (0 = auto)."""
    n_wanted = max(int(n_wanted), 1)
    guard = int(guard_vectors) or max(MIN_GUARD_VECTORS, math.ceil(GUARD_FRACTION * n_wanted))
    return n_wanted + guard


def block_bytes(n_unknowns, n_wanted, guard_vectors=0, precision='mixed', complex_rows=False) -> int:
    """Device (or host on the cpu) bytes of one block_eigen solve (a transient of the eigen solve; the consumer adds
    its own copies, e.g. float32 operator copies, a private multigrid): the three (3 b, n) float64 row-store buffers
    (the float32 phase of mixed runs on their first halves; the cast keeps the float32 X beside them once) + the chunk
    scratch (at most what one chunk of the whole rows takes on a small mesh). complex_rows: every value twice the
    bytes."""
    block = block_size(n_wanted, guard_vectors)
    n_unknowns = int(n_unknowns)
    item_bytes = 16 if complex_rows else 8
    stores = 3 * 3 * block * item_bytes * n_unknowns
    cast = block * (item_bytes // 2) * n_unknowns if precision == 'mixed' else 0
    # a chunk product reads <= 5 b rows (complex Gram pairs: 6 b; dense path: < DENSE_MAX_RATIO b unit rows) of n values
    scratch = 2 * min(CHUNK_BYTES, DENSE_MAX_RATIO * block * item_bytes * n_unknowns)
    return int(stores + cast + scratch)


def _host(array):
    return array.get() if hasattr(array, 'get') else np.asarray(array)


def _chunks(n_unknowns, rows, itemsize):
    width = max(1024, CHUNK_BYTES // (int(itemsize) * max(int(rows), 1)))
    return [(start, min(start + width, n_unknowns)) for start in range(0, n_unknowns, width)]


class BlockEigenResult:
    """eigenvalues (k,) ascending, host vectors (n, k) (M-orthonormal, 0 off the mask; float64, or complex128 of
    complex_rows with V^H M V = I), relative residuals (k,), converged, iterations (single, double) and the operator
    counts of one solve."""

    def __init__(self, eigenvalues, vectors, residuals, converged, single_iterations, double_iterations,
                 applications, seconds, method, warnings):
        self.eigenvalues = eigenvalues
        self.vectors = vectors
        self.residuals = residuals
        self.converged = converged
        self.single_iterations = single_iterations
        self.double_iterations = double_iterations
        self.applications = applications
        self.seconds = seconds
        self.method = method
        self.warnings = warnings

    @property
    def iterations(self) -> int:
        return self.single_iterations + self.double_iterations


class BlockEigenSolver:
    """'block_eigen' runtime: lowest(...) on block callbacks (module notes). Settings: tolerance (relative residual),
    guard_vectors (0 auto), max_iterations (0: the caller's default, else DEFAULT_MAX_ITERATIONS), precision 'mixed' /
    'double', preconditioner 'multigrid' / 'jacobi' (read by the physics that builds the preconditioner callback)."""

    def __init__(self, tolerance=DEFAULT_TOLERANCE, guard_vectors=0, max_iterations=0, precision='mixed',
                 preconditioner='multigrid', label=None, backend='gpu'):
        if precision not in PRECISIONS:
            raise ValueError(f"block_eigen: precision must be one of {', '.join(PRECISIONS)}, got {precision!r}")
        if preconditioner not in PRECONDITIONERS:
            raise ValueError(f"block_eigen: preconditioner must be one of {', '.join(PRECONDITIONERS)}, got "
                             f'{preconditioner!r}')
        self.tolerance = float(tolerance) if tolerance else DEFAULT_TOLERANCE
        self.guard_vectors = int(guard_vectors)
        self.max_iterations = int(max_iterations)
        self.precision = precision
        self.preconditioner = preconditioner
        self.backend = backend
        self._label = label
        # (physics name, role) of the iteration log stream (the role factory sets it; None: the label names it)
        self.iteration_owner = None
        self.flow_step = None   # step_times
        self.n_eigen_solves = 0
        self.n_unconverged = 0
        self.n_dense_solves = 0
        self.total_iterations = 0
        self.single_iterations = 0
        self.double_iterations = 0
        self.operator_applications = 0      # K products (rows)
        self.mass_applications = 0          # M products (rows)
        self.preconditioner_applications = 0
        self.total_eigen_seconds = 0.0
        self.last_residual = 0.0
        self.last_block_size = 0
        self.last_warning = ''

    def label(self) -> str:
        label = self._label() if callable(self._label) else self._label
        return label or 'block_eigen solver'

    def resolved_max_iterations(self, default=0) -> int:
        return self.max_iterations or int(default) or DEFAULT_MAX_ITERATIONS

    # --- the solve ----------------------------------------------------------------------------------------------------

    @timed(SEARCH)
    def lowest(self, n_unknowns, n_wanted, stiffness, mass, precondition, xp, mask=None, default_max_iterations=0,
               complex_rows=False, start_rows=None):
        """BlockEigenResult of the n_wanted lowest eigenpairs of K x = lambda M x on n_unknowns, K symmetric and M SPD
        on the masked unknowns (complex_rows: Hermitian). Callbacks take (rows_in, rows_out): C-contiguous (m, n)
        arrays of the backend `xp` (numpy / cupy), float32 or float64 (mixed: both, one dtype per call: keep an operator
        copy per dtype), rows_out = K rows_in / M rows_in / the preconditioner (an SPD approximation of K^-1, e.g. one
        symmetric multigrid V-cycle or block Jacobi; never an inner solve to a tolerance); rows_in may be the runtime's
        scratch (do not keep it).
        mask: a backend bool (n,) array of the unknowns that take part (None: all), rows are 0 elsewhere and K / M keep
        them 0 (the runtime masks the preconditioner output itself). A callback gets every row of a step at once (up to
        the block size; rows_in and rows_out never overlap) and runs them in ONE launch (a per-row loop of
        single-vector launches is latency-bound). default_max_iterations: the caller's cap when the node sets none
        (never a linear CG limit: thousands of block iterations).

        complex_rows: K and M (and the preconditioner) are complex Hermitian, the rows of every callback complex64 /
        complex128 where they are float32 / float64 otherwise, and the vectors complex128; a row holds the vector x
        itself, rows_out[i] = K rows_in[i]. A real symmetric pencil runs faster without it.

        start_rows: (m, n) numpy or `xp` rows near the wanted eigenvectors (an earlier result: result.vectors.T, not
        conjugated), m <= block_size(n_wanted, guard_vectors), real or (complex_rows) complex, of any scale; masked
        here, never written. The missing rows are random, dependent ones are replaced by random ones (module notes).
        Leave rows random: only those find an eigenvector that the start rows are orthogonal to (another symmetry, a
        mode that moved below the others), and the search waits for the best of them (module notes). A problem small
        enough for the dense path ignores start_rows (still checked).

        Exact zero modes: the residual is relative to |lambda| ||M x||, so a wanted pair with lambda = 0 never reaches
        the tolerance. The caller must mask such modes out, or shift the pencil (K + s M: every lambda plus s)."""
        started = time.perf_counter()
        n_unknowns, n_wanted = int(n_unknowns), int(n_wanted)
        rows = block_size(n_wanted, self.guard_vectors)
        n_free = int(_host(mask.sum())) if mask is not None else n_unknowns
        if n_wanted < 1 or n_wanted >= n_free:
            raise ValueError(f'{self.label()}: {n_wanted} eigenpairs asked of {n_free} free unknowns')
        if start_rows is not None:
            start_rows = self._checked_start_rows(start_rows, rows, n_unknowns, xp, complex_rows)
        self.last_block_size = rows
        try:
            if n_free < DENSE_MAX_RATIO * rows:
                result = self._dense(n_unknowns, n_wanted, stiffness, mass, xp, mask, complex_rows)
            else:
                result = _Lobpcg(self, n_unknowns, n_wanted, rows, stiffness, mass, precondition, xp, mask,
                                 self.resolved_max_iterations(default_max_iterations), complex_rows, start_rows).run()
        finally:
            self.total_eigen_seconds += time.perf_counter() - started
            self.n_eigen_solves += 1
        result.seconds = time.perf_counter() - started
        self.total_iterations += result.iterations
        self.single_iterations += result.single_iterations
        self.double_iterations += result.double_iterations
        self.last_residual = float(np.max(result.residuals)) if np.size(result.residuals) else 0.0
        if not result.converged:
            self.n_unconverged += 1
            self.last_warning = result.warnings[-1] if result.warnings else 'not converged'
        return result

    def _checked_start_rows(self, start_rows, rows, n_unknowns, xp, complex_rows):
        """start_rows as an (m, n) array (host rows for numpy; numpy or cupy ones for cupy), refused when they do not
        fit the block."""
        if xp is np or not hasattr(start_rows, 'shape'):
            start_rows = _host(start_rows)
        if start_rows.ndim != 2 or start_rows.shape[1] != n_unknowns or start_rows.shape[0] > rows:
            raise ValueError(f'{self.label()}: start_rows must be (m, {n_unknowns}) with m <= {rows} block rows (one '
                             f'vector per row), got {tuple(start_rows.shape)}')
        if start_rows.dtype.kind not in ('fc' if complex_rows else 'f'):
            raise ValueError(f"{self.label()}: start_rows must be {'real or complex' if complex_rows else 'real'} "
                             f'floating-point rows, got {start_rows.dtype}')
        return start_rows

    def _dense(self, n_unknowns, n_wanted, stiffness, mass, xp, mask, complex_rows=False):
        """Small problems: K and M applied to the unit rows of the free unknowns (float64 / complex128), scipy eigh of
        the dense free pencil."""
        import scipy.linalg
        free = (np.flatnonzero(_host(mask)) if mask is not None else np.arange(n_unknowns)).astype(np.int64)
        n_free = free.size
        dtype = np.dtype(np.complex128 if complex_rows else np.float64)
        dense_k = np.empty((n_free, n_free), dtype=dtype)   # row i = K e_i, a column of K: the transpose of K
        dense_m = np.empty((n_free, n_free), dtype=dtype)
        step = max(1, CHUNK_BYTES // (dtype.itemsize * max(n_unknowns, 1)))
        free_device = xp.asarray(free)
        for start in range(0, n_free, step):
            stop = min(start + step, n_free)
            units = xp.zeros((stop - start, n_unknowns), dtype=dtype)
            units[xp.arange(stop - start), free_device[start:stop]] = 1.0
            products = xp.empty_like(units)
            stiffness(units, products)
            dense_k[start:stop] = _host(products[:, free_device])
            mass(units, products)
            dense_m[start:stop] = _host(products[:, free_device])
        self.operator_applications += n_free
        self.mass_applications += n_free
        self.n_dense_solves += 1
        # K = K^H = conj(dense_k), averaged with K = dense_k^T
        values, vectors = scipy.linalg.eigh(0.5 * (dense_k.conj() + dense_k.T), 0.5 * (dense_m.conj() + dense_m.T),
                                            subset_by_index=(0, n_wanted - 1))
        full = np.zeros((n_unknowns, n_wanted), dtype=dtype)
        full[free] = vectors
        return BlockEigenResult(values, full, np.zeros(n_wanted), True, 0, 0, n_free, 0.0, 'dense eigh', [])

    def work_counters(self) -> dict:
        """Work so far (summary 'solvers' record of its (physics, role)); eigen_seconds = host wall time of the solves."""
        return {'eigen_solves': self.n_eigen_solves, 'eigen_iterations': self.total_iterations,
                'eigen_single_iterations': self.single_iterations,
                'eigen_double_iterations': self.double_iterations,
                'operator_applications': self.operator_applications, 'mass_applications': self.mass_applications,
                'preconditioner_applications': self.preconditioner_applications,
                'eigen_seconds': self.total_eigen_seconds, 'eigen_unconverged': self.n_unconverged,
                'eigen_dense_solves': self.n_dense_solves, 'eigen_block_size': self.last_block_size,
                'eigen_last_residual': self.last_residual}


def _rayleigh_ritz(gram_a, gram_b, n_kept, drop, partial=False):
    """(lowest n_kept Ritz values, coefficients C (m, n_kept) with C^H B C = I, basis directions kept) of the host
    symmetric / Hermitian Gram pair: diag(B)^-1/2 scaling, B's eigenvalues below drop x the largest dropped. partial:
    fewer directions than n_kept give fewer pairs, else they raise."""
    gram_a = 0.5 * (gram_a + gram_a.conj().T)
    gram_b = 0.5 * (gram_b + gram_b.conj().T)
    diagonal = np.sqrt(np.abs(np.diag(gram_b)))
    scale = np.where(diagonal > 0, 1.0 / np.where(diagonal > 0, diagonal, 1.0), 0.0)
    scaled_a = gram_a * scale[:, None] * scale[None, :]
    scaled_b = gram_b * scale[:, None] * scale[None, :]
    mu, unitary = np.linalg.eigh(scaled_b)
    keep = mu > drop * max(float(mu[-1]), 1e-300)
    if int(keep.sum()) < n_kept and not partial:
        raise RuntimeError(f'block_eigen: the Rayleigh-Ritz basis collapsed ({int(keep.sum())} independent directions '
                           f'for {n_kept} vectors): the operator or mass callbacks are not symmetric / definite')
    transform = unitary[:, keep] / np.sqrt(mu[keep])
    theta, vectors = np.linalg.eigh(transform.conj().T @ scaled_a @ transform)
    return theta[:n_kept], scale[:, None] * (transform @ vectors[:, :n_kept]), int(keep.sum())


class _Lobpcg:
    """One lowest() run (module notes); the stores live only inside run()."""

    def __init__(self, owner, n_unknowns, n_wanted, rows, stiffness, mass, precondition, xp, mask, max_iterations,
                 complex_rows=False, start_rows=None):
        self.owner = owner
        self.n, self.k, self.b = n_unknowns, n_wanted, rows
        self.stiffness, self.mass, self.precondition = stiffness, mass, precondition
        self.xp, self.mask = xp, mask
        self.max_iterations = int(max_iterations)
        self.complex, self.start_rows = bool(complex_rows), start_rows
        self.single, self.double = (np.dtype(name) for name in (('complex64', 'complex128') if self.complex
                                                                else ('float32', 'float64')))
        self.tolerance = owner.tolerance
        self.warnings = []
        self.store = None   # S, KS, MS
        self._buffers = None   # their buffers of the double dtype (_allocate)
        self._generator = None   # random rows: one stream per run (a second seeding would repeat the first rows)
        self.theta = None   # host Ritz values (b,)
        self.have_p = False

    # --- stores ---------------------------------------------------------------------------------------------------

    def _allocate(self, dtype):
        """S, KS, MS as (3 b, n) rows of `dtype` on three buffers of the double dtype made once per run: a float32
        phase uses their first halves, so the float64 phase allocates no second set (block_bytes)."""
        xp = self.xp
        self.dtype = np.dtype(dtype)
        self.real = np.finfo(self.dtype).dtype   # float32 / float64 of the rows, real or complex
        size = 3 * self.b * self.n
        if self._buffers is None:
            self._buffers = [xp.empty(size, dtype=self.double) for _ in range(3)]
        self.store = [buffer.view(self.dtype)[:size].reshape(3 * self.b, self.n) for buffer in self._buffers]
        self.drop = DROP[self.real]

    def _real_view(self, rows):
        """Whole rows (m, n) as reals: themselves, or (m, 2 n) of a complex block (real, imaginary alternating)."""
        return rows.view(self.real) if self.complex else rows

    def _start(self):
        """Start rows (masked) in S[:b]: the caller's, then random ones."""
        xp = self.xp
        basis = self.store[0]
        given = 0 if self.start_rows is None else min(self.start_rows.shape[0], self.b - 1)   # one row stays random
        self.watched_row = max(self.k, given) if given else None
        self._random_rows(given, self.b)
        tiny = float(np.finfo(np.float64).tiny)
        for row in range(given):
            vector = xp.asarray(self.start_rows[row], dtype=self.double)   # may be the caller's memory: not written
            if self.mask is not None:
                vector = vector * self.mask
            # largest entry 1 (a zero row stays 0, a non-finite one turns NaN: _ritz raises)
            basis[row] = (vector / xp.maximum(xp.max(xp.abs(vector)), tiny)).astype(self.dtype)

    def _random_rows(self, first, stop):
        """Random (seeded, masked) S rows [first, stop); complex ones have independent real and imaginary parts."""
        if stop <= first:
            return
        xp = self.xp
        start = self.store[0][first:stop]   # one view as input and output of the mask product: cupy copies an input
        rows = self._real_view(start)       # that only overlaps the output
        if self._generator is None:
            self._generator = np.random.default_rng(START_SEED) if xp is np else xp.random.RandomState(START_SEED)
        if xp is np:
            self._generator.standard_normal(dtype=self.real, out=rows)
        else:   # row by row: no second (b, n) block
            for row in range(rows.shape[0]):
                rows[row] = self._generator.standard_normal(rows.shape[1], dtype=self.real)
        if self.mask is not None:
            xp.multiply(start, self.mask, out=start)

    def _apply(self, first, stop):
        """KS / MS rows [first, stop) of S by the callbacks."""
        basis, stiff, massed = self.store
        self.stiffness(basis[first:stop], stiff[first:stop])
        self.mass(basis[first:stop], massed[first:stop])
        self.owner.operator_applications += stop - first
        self.owner.mass_applications += stop - first

    def _conjugate_products(self, left, rights):
        """conj(left) right^T (len(rights), rows of left, rows of a right) of complex rows, by column chunks: only a
        chunk is conjugated (the rights have equal shapes)."""
        xp = self.xp
        products = xp.zeros((len(rights), left.shape[0], rights[0].shape[0]), dtype=self.dtype)
        for start, stop in _chunks(self.n, left.shape[0] + rights[0].shape[0], self.dtype.itemsize):
            conjugate = xp.conj(left[:, start:stop])
            for product, right in zip(products, rights):   # product: a view, added to in place
                product += conjugate @ right[:, start:stop].T
        return products

    def _gram_pair(self, m):
        """Host (A, B) = (S KS^T, S MS^T), complex (S^* KS^T, S^* MS^T), of the first m rows, one read."""
        basis, stiff, massed = self.store
        if self.complex:
            pair = self._conjugate_products(basis[:m], (stiff[:m], massed[:m]))
        else:
            pair = self.xp.empty((2, m, m), dtype=self.dtype)
            pair[0] = basis[:m] @ stiff[:m].T
            pair[1] = basis[:m] @ massed[:m].T
        pair = _host(pair).astype(self.double)
        return pair[0], pair[1]

    def _rotate(self, coefficients, m):
        """X = C^T S[:m] into rows [0, b) and, with W / P rows, P = C_(b:)^T S[b:m] into rows [2 b, 3 b), for S, KS,
        MS by column chunks (each chunk read before it is written). C is never conjugated (module notes); the X rows
        that a partial C (fewer than b columns) does not give become 0."""
        xp, b = self.xp, self.b
        with_p = m > b
        rows_out = 2 * b if with_p else b
        stacked = np.zeros((rows_out, m), dtype=self.double)
        stacked[:coefficients.shape[1]] = coefficients.T
        if with_p:
            stacked[b:, b:] = coefficients[b:].T
        stacked = xp.asarray(stacked, dtype=self.dtype)
        for start, stop in _chunks(self.n, rows_out + m, self.dtype.itemsize):
            for store in self.store:
                rotated = stacked @ store[:m, start:stop]
                store[:b, start:stop] = rotated[:b]
                if with_p:
                    store[2 * b:3 * b, start:stop] = rotated[b:]
        self.have_p = with_p

    def _residual_norms(self):
        """R = KX - Lambda MX into the KS W slots; host (||R_i||, ||MX_i||) by column chunks, one read."""
        xp, b = self.xp, self.b
        basis, stiff, massed = self.store
        residual = stiff[b:2 * b]
        theta = xp.asarray(self.theta, dtype=self.real)[:, None]
        xp.multiply(massed[:b], theta, out=residual)
        xp.subtract(stiff[:b], residual, out=residual)
        sums = xp.zeros((2, b), dtype=np.float64)
        residual, mass_rows = self._real_view(residual), self._real_view(massed[:b])
        for start, stop in _chunks(residual.shape[1], 2 * b, self.real.itemsize):
            part = residual[:, start:stop]
            sums[0] += xp.einsum('ij,ij->i', part, part)
            part = mass_rows[:, start:stop]
            sums[1] += xp.einsum('ij,ij->i', part, part)
        sums = np.sqrt(np.maximum(_host(sums), 0.0))
        return sums[0], sums[1]

    def _expand(self, active):
        """W rows (preconditioned active residuals, masked, projected against X) and their products; the last P rows
        of the active set moved behind them. Returns the basis rows m."""
        xp, b = self.xp, self.b
        basis, stiff, massed = self.store
        n_active = len(active)
        for row, source in enumerate(active):   # forward: row <= source
            if row != source:
                stiff[b + row] = stiff[b + source]
        self.precondition(stiff[b:b + n_active], basis[b:b + n_active])
        self.owner.preconditioner_applications += n_active
        work = basis[b:b + n_active]
        if self.mask is not None:
            xp.multiply(work, self.mask, out=work)
        # X^T M W (complex X^H M W) (b, n_active): X is M-orthonormal
        projection = (self._conjugate_products(massed[:b], (work,))[0] if self.complex else massed[:b] @ work.T)
        projection_rows = xp.ascontiguousarray(projection.T)
        for start, stop in _chunks(self.n, n_active + b, self.dtype.itemsize):
            work[:, start:stop] -= projection_rows @ basis[:b, start:stop]
        self._apply(b, b + n_active)
        m = b + n_active
        if self.have_p:
            for row, source in enumerate(active):   # P_i at 2 b + i -> b + n_active + row (forward)
                target, origin = m + row, 2 * b + source
                if target != origin:
                    for store in self.store:
                        store[target] = store[origin]
            m += n_active
        return m

    # --- phases ---------------------------------------------------------------------------------------------------

    def _ritz(self, m, partial=False):
        """Rayleigh-Ritz on S[:m] and the rotation into X (and P); the independent basis directions found. partial (the
        first one from the caller's start rows): fewer than b directions leave the last X rows 0."""
        gram_a, gram_b = self._gram_pair(m)
        if partial and not (np.isfinite(gram_a).all() and np.isfinite(gram_b).all()):
            raise ValueError(f'{self.owner.label()}: start_rows (or their K / M products) hold non-finite values')
        theta, coefficients, n_found = _rayleigh_ritz(gram_a, gram_b, self.b, self.drop, partial)
        self.theta = theta
        self._rotate(coefficients, m)
        return n_found

    def _phase(self, tolerance, iteration_limit, single, first_iteration=0):
        """LOBPCG iterations on the current stores to `tolerance` (wanted rows); (iterations, relative residuals,
        converged, stalled). first_iteration: iterations of an earlier phase (the iteration log counts on; this
        phase's start is not logged again)."""
        from ..core.iteration_log import IterationStream, active_log
        log = active_log()
        if log is not None:
            physics, role = self.owner.iteration_owner or (self.owner.label(), 'eigen')
            modes = 'modes' if self.complex else 'vibration modes'   # complex pencils: Bloch waves of any physics
            stream = IterationStream(f'{physics}/{role}', physics,
                                     f'finding the lowest {modes} (eigenvalue problem K x = lambda M x)',
                                     'LOBPCG block eigensolver', 'worst relative residual of the wanted modes '
                                     '|K x - lambda M x| / (|lambda| |M x|)', tolerance=self.tolerance,
                                     nested=True)
        k = self.k
        history = []
        stall_window = STALL_ITERATIONS if single else DOUBLE_STALL_ITERATIONS
        armed = STALL_ARMED_RESIDUAL if single else DOUBLE_STALL_ARMED_FACTOR * tolerance
        iterations = 0
        while True:
            residual_norms, mass_norms = self._residual_norms()
            relative = residual_norms / np.maximum(np.abs(self.theta) * mass_norms, 1e-300)
            worst = float(np.max(relative[:k]))
            if log is not None and (iterations or not first_iteration):
                log.add(stream, first_iteration + iterations, worst)
            if self.watched_row is not None:   # the best random row, on the scale of the tolerance (module notes)
                worst = max(worst, tolerance * float(relative[self.watched_row]) / WATCHED_RESIDUAL)
            if worst <= tolerance:
                return iterations, relative[:k], True, False
            history.append(worst)   # stalled: the best of the last window gained less than STALL_RATIO on the best before
            if (len(history) > stall_window and min(history[:-stall_window]) <= armed
                    and min(history[-stall_window:]) > STALL_RATIO * min(history[:-stall_window])):
                return iterations, relative[:k], False, True
            if iterations >= iteration_limit:
                return iterations, relative[:k], False, False
            active = [int(row) for row in np.flatnonzero(relative > tolerance)]
            m = self._expand(active)
            self._ritz(m)
            iterations += 1

    def _initial(self, replace_dependent=False):
        """KX, MX of S[:b] and the first Rayleigh-Ritz (X M-orthonormal). replace_dependent (start rows of the caller):
        random rows for the directions that it drops, then a second Rayleigh-Ritz."""
        self.have_p = False
        self._apply(0, self.b)
        n_found = self._ritz(self.b, partial=replace_dependent)
        if n_found < self.b:
            self._random_rows(n_found, self.b)
            self._apply(n_found, self.b)
            self._ritz(self.b)

    def _to_double(self):
        """Float32 stores -> float64 on the same buffers (X copied out and cast back, products re-applied in float64;
        P dropped)."""
        single_x = self.store[0][:self.b].copy()
        self.store = None
        self._allocate(self.double)
        self.store[0][:self.b] = single_x
        del single_x
        self._initial()

    def run(self) -> BlockEigenResult:
        owner = self.owner
        applications_before = owner.operator_applications
        mixed = owner.precision == 'mixed'
        self._allocate(self.single if mixed else self.double)
        self._start()
        self._initial(replace_dependent=self.start_rows is not None)
        single_iterations = double_iterations = 0
        limit = self.max_iterations
        converged = stalled = False
        relative = np.zeros(self.k)
        if mixed:
            single_tolerance = max(self.tolerance, SINGLE_PHASE_TOLERANCE)
            single_iterations, relative, converged, stalled = self._phase(single_tolerance, limit, single=True)
            converged = converged and single_tolerance <= self.tolerance
            if not converged:
                self._to_double()
        if not converged:
            double_iterations, relative, converged, stalled = self._phase(self.tolerance,
                                                                          max(limit - single_iterations, 1),
                                                                          single=False,
                                                                          first_iteration=single_iterations)
        if not converged:
            reason = ('the residual stalled (rounding floor: loosen the tolerance)' if stalled
                      else f'{limit} iterations were not enough (raise max_iterations, or use the multigrid '
                           'preconditioner)')
            if np.max(relative) <= self.tolerance:   # only the watched random row is unfinished
                self.warnings.append(f'{owner.label()}: every eigenpair meets the tolerance, but the search from the '
                                     'given start rows stopped before it could exclude a missing one: raise '
                                     'max_iterations')
            else:
                self.warnings.append(f'{owner.label()}: block eigensolver stopped with relative residual '
                                     f'{float(np.max(relative)):.2e} above the tolerance {self.tolerance:.1e}: '
                                     f'{reason}')
        vectors = _host(self.store[0][:self.k]).astype(self.double, copy=False).T
        eigenvalues = np.asarray(self.theta[:self.k], dtype=np.float64)
        self.store = self._buffers = None
        method = f"LOBPCG ({f'{self.single} + {self.double}' if mixed else self.double}, block {self.b})"
        return BlockEigenResult(eigenvalues, vectors, np.asarray(relative, dtype=np.float64), converged,
                                single_iterations, double_iterations,
                                owner.operator_applications - applications_before, 0.0, method,
                                self.warnings)


def time_estimate(values, work, complex_rows=None):
    """Run-time recipe of a block_eigen role (core.time_estimate.SolverWork; solves = eigen solves of work.eigenpairs
    each): per iteration and active row one product_ops (the caller's K and M products) + preconditioner_ops, the block
    elementwise passes, the dense block products (DenseFlops; mixed: MIXED_SINGLE_FRACTION of the iterations float32)
    and two host reads (no seconds counter: eigen_seconds spans both phases). Iterations:
    MULTIGRID_ITERATIONS_PER_DECADE x decades of the tolerance with a caller-built multigrid (work.setup_ops), else
    sqrt(kappa) ln(2 / tol) / 2 of work.jacobi_condition, else pcg.CG_ITERATIONS_PER_AXIS_CELL x the longest axis (a
    guess, never fitted). complex_rows (None: work.complex, i.e. value_bytes 16): twice the bytes per value, 8 instead
    of 2 real flops per multiply-add of the dense products; the caller's ops are the complex ones already."""
    from ..core import time_estimate as te
    from .pcg import CG_ITERATIONS_PER_AXIS_CELL
    n = float(work.unknowns)
    rows = block_size(max(int(work.eigenpairs), 1), int(values.get('guard_vectors', 0)))
    tolerance = float(values.get('tolerance', DEFAULT_TOLERANCE) or DEFAULT_TOLERANCE)
    mixed = values.get('precision', 'mixed') == 'mixed'
    if work.setup_ops:
        iterations = MULTIGRID_ITERATIONS_PER_DECADE * math.log10(1.0 / tolerance)
    elif work.jacobi_condition:
        iterations = 0.5 * math.sqrt(work.jacobi_condition) * math.log(2.0 / tolerance)
    else:
        iterations = CG_ITERATIONS_PER_AXIS_CELL * max(int(work.longest_axis), 1)
    complex_rows = work.complex if complex_rows is None else bool(complex_rows)
    m = 3.0 * rows
    # Gram pair 2 x 2 m^2, rotations 3 stores x 2 (2 b) m, projection 2 b^2 x 2, block passes ~ 6 b n values
    flops = (4.0 * m * m + 12.0 * rows * m + 4.0 * rows * rows) * n * (4.0 if complex_rows else 1.0)
    # complex: conj(S) of the Gram pair and conj(MX) of the projection, read and written once more
    conjugates = (m + rows) if complex_rows else 0.0

    def per_iteration(single):
        item = (4 if single else 8) * (2 if complex_rows else 1)
        # the caller's ops once per row; an entry is an op or a (multiplicity, op) pair (a V-cycle's level products)
        return (tuple((rows * entry[0], entry[1]) if isinstance(entry, tuple) else (float(rows), entry)
                      for entry in work.product_ops + work.preconditioner_ops)
                + (te.Elementwise((6.0 * rows + conjugates) * item * n, (3.0 * rows + conjugates) * item * n,
                                  launches=4 * rows),
                   te.DenseFlops(flops, host=work.backend == 'cpu', single=single), te.Sync(2)))
    single_share = MIXED_SINGLE_FRACTION if mixed else 0.0
    phases = [(label, share, single) for label, share, single in
              ((ITERATIONS_ITEMS[0], single_share, True),
               (ITERATIONS_ITEMS[1], 1.0 - single_share, False)) if share > 0.0]
    items = tuple(te.TimeItem(label, 'iteration', float(work.solves) * share * iterations, 'guess',
                              per_iteration(single), per_step=work.per_step,
                              counter=work.counter('eigen_single_iterations' if single else 'eigen_double_iterations'))
                  for label, share, single in phases)
    return te.TimeEstimate(items)
