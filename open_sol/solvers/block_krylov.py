"""Block Krylov-Schur search of arpack_shift_invert on a host factor (SuperLU, MUMPS, PARDISO) that solves several
vectors together: the largest |theta| of a shift-invert map, the block chosen from the pairs wanted and the price of one
more vector in a solve. numpy only at module level."""
import math

import numpy as np

from .arpack_shift_invert import (_BREAKDOWN_SEED, HermitianFactor, _column_chunks, _HostKrylovSchur,
                                  arnoldi_basis_size, device_arnoldi_fits, krylov_schur_keep)
from .host_direct import is_host_direct_factor

# Why a block: a solve reads the whole factor from memory, a vector more in it only computes on what is there. So a
# solve of b vectors takes (1 + (b - 1) s) x a solve of one, s = column_share. Why not a large one: b starting vectors
# reach the polynomial degree of N applications only after about N + (b - 1) x 12 - 20 (SEARCH_VECTORS) applications.
# search_block_size takes the b of the smallest product, and 1 (the search of one vector in arpack_shift_invert) where
# that is not BLOCK_MIN_GAIN times faster.
#
# The search (rows as in _HostKrylovSchur, whose Schur ordering and restart it takes): A V_p = V_{p+b} H with the block
# row of H as residual, expanded b vectors at a time. It differs from the search of one vector in
#  - the start: the caller's vector and b - 1 seeded random ones, zero where the caller's is zero (rows outside the
#    problem). Runs repeat digit by digit: nothing here is chosen from a clock (the machine profile is a file);
#  - the tests while the basis grows (_next_test), so it seldom fills and restarts;
#  - the inner product: mass_product given, the map is S = (K - sigma M)^-1 M of a real symmetric / Hermitian pencil and
#    the rows are M-orthonormal, in which S is self-adjoint: Ritz pairs by eigh, real rows of a real pencil. The Ritz
#    vectors returned are S x / theta (read off the decomposition, no solve): in the range of S also where M is
#    singular (a massless potential);
#  - the test itself (_limits). Like ARPACK's it asks |b y| <= tolerance |theta|, but its floor follows the spectrum:
#    ARPACK takes any |theta| below eps^(2/3) = 4e-11 for that, and theta of an elastic pencil is 1e-20 s^2, so there
#    ARPACK's test passes pairs of a relative residual up to 1e-26 / |theta|. Two bounds of rounding end it earlier: eps
#    |theta_1|, the error of the decomposition itself, and for a self-adjoint S the eigenvalue error |b y|^2 / gap <=
#    eps |theta|. gap: to the nearest theta farther than |b y| and sqrt(eps) |theta|. Closer ones are a cluster (copies
#    of a degenerate pair, split by the rounding of the solves), whose Ritz values share the bound of its outer gap.
# Copies: from b start vectors a Krylov space holds at most b copies of a degenerate eigenvalue, more only through
# rounding (ARPACK's one vector finds the second of every pair that way), and the tests above can end the search before.
# So a search whose wanted pairs hold b or more copies of one value (_copies) locks them and goes on from b new random
# vectors (_probe) until the best theta outside the locked ones is known to PROBE_SHARE: a copy that was missed is the
# largest one there. Again while a probe brings b new copies.
# Ritz values of a general map come from the ordered Schur form, never from eig(H): LAPACK's balancing ruins the vectors
# of a decaying H (Watkins 2006; residuals 1e-3 in place of 1e-7 on a 3D light search).
BLOCK_SIZES = (2, 4, 8, 16)
BLOCK_MIN_GAIN = 1.25      # a block that promises less is not worth its memory
# applications of a search to machine precision: (per pair wanted, base, per column of the block after the first).
# 'general': eigs_host (3D light, k 8 - 26); 'self-adjoint': eigsh_shifted (3D solids, Bloch cells, k 10 - 44);
# 'complex symmetric': eigs_shifted (lossy solids, k 10 - 44). Counted there within 25 %. They choose the block and size
# its basis; a search that needs more restarts
SEARCH_VECTORS = {'general': (2.5, 20.0, 18.0), 'self-adjoint': (2.5, 10.0, 12.0),
                  'complex symmetric': (2.5, 10.0, 20.0)}
# seconds of one more vector in a solve / a solve of one vector, while the machine profile has no curve COLUMN_CURVE:
# (3D factors of 1e7 - 3e7 entries, factors below CACHED_FACTOR_BYTES: 2D, small 3D), one thread
COLUMN_SHARE = {'superlu': (0.30, 0.40), 'mumps': (0.15, 0.26), 'pardiso': (0.20, 0.50)}
COLUMN_CURVE = '{library}_block_column'   # core.time_profile curve: (factor bytes, that share)
CACHED_FACTOR_BYTES = 64 * 2 ** 20        # a smaller factor sits in the processor's cache: reading it costs less
PROBE_SHARE = 1e-2
BASIS_MARGIN = 1.25        # basis rows / expected applications
WORK_BLOCKS = 7            # blocks alive beside the basis: product, turned rows, three of M rows, a solve's two copies
_ORTHOGONAL_PASSES = 6
_KEPT_SHARE = 0.5          # |w after|^2 / |w before|^2 of a last projection
_INDEPENDENT = 0.1         # smallest eigenvalue of the scaled Gram matrix that needs no further pass
_LEAST_SIZE = 1e-15        # an eigenvalue of it is rounding of the matrix


def solving_library(factor) -> str:
    """The library ('superlu', 'mumps', 'pardiso') whose factor solves a block of vectors in one call, '' for a factor
    that takes them one by one (mixed precision, refined solves, line blocks, cuDSS)."""
    inner = factor.factor if isinstance(factor, HermitianFactor) else factor
    if getattr(inner, 'back_end', '') == 'scipy_splu':
        return 'superlu'
    if is_host_direct_factor(inner) and not inner.mixed_factor and not inner._double_refined:
        return inner.back_end
    return ''


def column_share(library, factor_bytes=None) -> float:
    """Seconds of one more vector in a block solve / a solve of one vector on a factor of factor_bytes (None: one that
    does not fit the cache): the machine profile's curve, else COLUMN_SHARE."""
    from ..core.time_profile import load_profile
    profile, _ = load_profile('cpu')
    curve = COLUMN_CURVE.format(library=library)
    if profile is not None and profile.has(curve):
        points = profile.curves[curve]
        size = max(points[0][0], min(factor_bytes or points[-1][0], points[-1][0]))   # a share: never extrapolated
        return min(max(profile.seconds(curve, size), 0.0), 1.0)
    return COLUMN_SHARE[library][factor_bytes is not None and factor_bytes < CACHED_FACTOR_BYTES]


def search_applications(n_wanted, block=1, kind='general') -> float:
    """Applications of the map (vectors solved for) that a search of n_wanted pairs is expected to take."""
    per_pair, base, per_column = SEARCH_VECTORS[kind]
    return per_pair * int(n_wanted) + base + per_column * (int(block) - 1)


def search_solves(n_wanted, block, share, kind='general') -> float:
    """The solves of a search in solves of one vector."""
    return search_applications(n_wanted, block, kind) * ((1.0 - share) / block + share)


def search_block_size(n_wanted, library, factor_bytes=None, setting=0, kind='general', present=0) -> int:
    """Vectors solved together: the setting, or (0) the BLOCK_SIZES entry of the cheapest search, 1 unless it is
    BLOCK_MIN_GAIN times cheaper than the search of one vector: search_applications solves, at least `present` (its
    basis, where it tests a full one only)."""
    if int(setting):
        return int(setting)
    if kind == 'complex symmetric':   # measured against ARPACK: MUMPS 0.8 - 1.4x, PARDISO 0.85 - 0.9x: no clear gain
        return 1
    share = column_share(library, factor_bytes)
    costs = {block: search_solves(n_wanted, block, share, kind) for block in BLOCK_SIZES}
    best = min(BLOCK_SIZES, key=costs.get)
    present = max(present, search_applications(n_wanted, 1, kind))
    return best if costs[best] * BLOCK_MIN_GAIN <= present else 1


def block_basis_size(n_wanted, block, n_unknowns, subspace_size=0, default_basis=0, kind='general') -> int:
    """Rows of the search's basis: the subspace_size setting, else the larger of the caller's (scipy's) default and
    BASIS_MARGIN x the expected applications; room for a restart, at most what device_arnoldi_fits allows."""
    n_wanted, block = int(n_wanted), int(block)
    rows = arnoldi_basis_size(n_wanted, n_unknowns, subspace_size, default_basis)
    if not subspace_size:
        rows = max(rows, math.ceil(BASIS_MARGIN * search_applications(n_wanted, block, kind)))
    rows = max(rows, n_wanted + 2 * block + 2)
    while rows > n_wanted + 2 * block + 2 and not device_arnoldi_fits(n_unknowns, rows + block):
        rows -= 1
    return rows


def block_search_fits(n_wanted, block, n_unknowns) -> bool:
    """Whether the problem is far larger than the smallest basis of a block search (else ARPACK)."""
    return device_arnoldi_fits(n_unknowns, int(n_wanted) + 3 * int(block) + 2)


def search_rows(n_wanted, n_unknowns, factorization, subspace_size=0, default_basis=0, setting=0,
                kind='general') -> int:
    """Vectors of n_unknowns numbers that a host search holds at most, the block search's working ones included
    (estimators): of the search of one vector and of the block search of this factorization the larger one, as the size
    of the factor decides between them in the run."""
    rows = arnoldi_basis_size(n_wanted, n_unknowns, subspace_size, default_basis)
    if int(setting) == 1 or factorization not in COLUMN_SHARE:
        return rows
    block = search_block_size(n_wanted, factorization, setting=setting, kind=kind,
                              present=rows if kind == 'general' else 0)
    if block == 1 or not block_search_fits(n_wanted, block, n_unknowns):
        return rows
    basis = block_basis_size(n_wanted, block, n_unknowns, subspace_size, default_basis, kind)
    return max(rows, basis + (1 + WORK_BLOCKS) * block)


class BlockKrylovSchur(_HostKrylovSchur):
    """One search (module header). apply_block: host (n, b) -> (n, b) of the map; with mass_product (host (n, b) -> (n,
    b), M positive semi-definite) it is given the M products: apply_block(M V) = (K - sigma M)^-1 M V. The object is the
    state of a search that goes on for more pairs (widen)."""

    def __init__(self, apply_block, n_unknowns, n_wanted, block, basis_size, tolerance, start_vector,
                 mass_product=None, dtype=np.complex128):
        self.apply_block, self.mass_product = apply_block, mass_product
        self.n_unknowns, self.block, self.dtype = int(n_unknowns), int(block), np.dtype(dtype)
        self.tolerance = max(float(tolerance), float(np.finfo(np.float64).eps))
        self.applications = 0
        self.size = 0   # filled columns of H; the basis holds block rows more
        self._random = np.random.default_rng(_BREAKDOWN_SEED)
        self.basis = self.hessenberg = None
        self._mass_blocks = []   # [(first row, M x rows)] of the last two blocks, with a mass_product
        self._held = np.ones(self.n_unknowns, dtype=bool)
        self.widen(n_wanted, basis_size)
        rows = self._random_rows(self.block)
        if start_vector is not None:
            start_vector = np.asarray(start_vector)
            self._held = start_vector != 0.0
            if not self._held.any() or not np.all(np.isfinite(start_vector)):
                raise ValueError('a block search needs a nonzero, finite start vector')
            rows *= self._held
            rows[0] = start_vector if self.dtype.kind == 'c' else np.real(start_vector)
        self._append(rows, 0)

    def widen(self, n_wanted, basis_size):
        """The search goes on for n_wanted pairs in basis_size rows, its decomposition kept. The rows of a next widening
        are reserved (np.empty: no memory until they are filled)."""
        earlier_rows, earlier = self.basis, self.hessenberg
        self.n_wanted = int(n_wanted)
        self.basis_size = max(int(basis_size), self.size + self.block, self.n_wanted + 2 * self.block + 1)
        self.keep = min(krylov_schur_keep(self.n_wanted, self.basis_size), self.basis_size - self.block)
        self.hessenberg = np.zeros((self.basis_size + self.block, self.basis_size), dtype=self.dtype)
        if earlier is not None:
            self.hessenberg[:self.size + self.block, :self.size] = earlier[:self.size + self.block, :self.size]
        if earlier_rows is None or earlier_rows.shape[0] < self.basis_size + self.block:
            capacity = self.basis_size if self.mass_product is not None else 2 * self.basis_size   # eigs_host widens
            self.basis = np.empty((capacity + self.block, self.n_unknowns), dtype=self.dtype)
            if earlier_rows is not None:
                self.basis[:self.size + self.block] = earlier_rows[:self.size + self.block]
        self._next_test = min(self.n_wanted + self.block, self.basis_size)
        self._last_test = None   # (size, log of the worst estimate / its limit)
        self._locked = None      # orthonormal columns: the pairs locked by the last _probe, in basis rows

    def state(self):
        return self

    def run(self, max_restarts, judge=None):
        """(theta, host vectors (n, k), converged) of the n_wanted largest |theta|; the converged ones after
        max_restarts."""
        if judge is not None:
            raise ValueError('a block search takes no judge')
        restarts = 0
        while True:
            if self.size + self.block <= self.basis_size:
                self._expand()
            full = self.size + self.block > self.basis_size
            if self.size < self._next_test and not full:
                continue
            values, schur, turned, ritz, estimates, limits = self._ritz()
            met = estimates <= limits
            if values.size >= self.n_wanted and np.all(met) and self._outside_known():
                if self._copies(values, estimates, turned @ ritz) < self.block:
                    return self._pairs(values, turned, ritz, met) + (True,)
                self._probe(schur, turned)
                continue
            if full and restarts >= max_restarts:
                return self._pairs(values, turned, ritz, met) + (False,)
            if full:
                self._truncate(schur, turned, self._coupling(self.size) @ turned)
                self._mass_blocks = [(self.size, rows) for _, rows in self._mass_blocks[-1:]]
                if self._locked is not None:
                    self._locked = np.conj(turned[:, :self.size].T) @ self._padded_locked(turned.shape[0])
                restarts += 1
                self._next_test, self._last_test = 0, None
            else:
                self._plan_test(float(np.max(np.log(np.maximum(estimates, 1e-300) / limits))))

    def _padded_locked(self, size):
        return np.concatenate([self._locked, np.zeros((size - self._locked.shape[0], self._locked.shape[1]))])

    def _copies(self, values, estimates, coefficients) -> float:
        """The most copies of one value among the wanted pairs that were not locked before."""
        new = np.ones(values.size)
        if self._locked is not None:
            shares = np.conj(self._padded_locked(coefficients.shape[0]).T) @ coefficients
            new -= np.sum(np.abs(shares) ** 2, axis=0)
        reach = np.maximum(estimates, math.sqrt(np.finfo(np.float64).eps) * np.abs(values))
        near = np.abs(values[None, :] - values[:, None]) <= np.maximum(reach[None, :], reach[:, None])
        return round(float(np.max(near @ new)), 1)

    def _outside_known(self) -> bool:
        """After a _probe: the best Ritz pair outside the wanted ones is known to PROBE_SHARE."""
        if self._locked is None:
            return True
        return self._next_pair is not None and self._next_pair[1] <= PROBE_SHARE * abs(self._next_pair[0])

    def _probe(self, schur, turned):
        """Lock the wanted pairs (their residuals, which passed the test, dropped) and go on from new random vectors."""
        if self.mass_product is None:   # its leading columns are the `keep` largest in any order: the wanted ones first
            schur, turned, _ = self._sorted_schur(self.n_wanted)
        keep, self.keep = self.keep, self.n_wanted
        self._truncate(schur, turned, np.zeros((self.block, turned.shape[1])))
        self.keep, self._mass_blocks = keep, []
        self._append(self._random_rows(self.block) * self._held, self.size)
        self._locked = np.eye(self.n_wanted)
        self._next_test, self._last_test = self.size + 2 * self.block, None

    def _plan_test(self, worst):
        """The next test after half of the blocks that the decay of the worst estimate since the last one asks for (it
        speeds up on the way)."""
        blocks = 1
        if self._last_test is not None and worst < self._last_test[1]:
            per_block = (self._last_test[1] - worst) / (self.size - self._last_test[0]) * self.block
            blocks = max(1, int(0.5 * worst / per_block))
        self._last_test = (self.size, worst)
        self._next_test = self.size + min(blocks, 8) * self.block

    def _expand(self):
        """One block step: the map on the last block of rows, orthonormalised into the next one."""
        size, block = self.size, self.block
        operand = self.basis[size:size + block] if self.mass_product is None else self._mass_blocks[-1][1]
        product = self.apply_block(operand.T)
        if product.shape != (self.n_unknowns, block):
            raise ValueError(f'the block map returned {product.shape} for {(self.n_unknowns, block)}')
        self.applications += block
        coefficients, turn = self._append(np.array(product.T, dtype=self.dtype, order='C'), size + block)
        self.hessenberg[:size + block, size:size + block] = coefficients
        self.hessenberg[size + block:size + 2 * block, size:size + block] = turn
        self.size = size + block

    def _products(self, rows):
        """M rows, each row a vector (without M the rows themselves)."""
        return rows if self.mass_product is None else np.ascontiguousarray(self.mass_product(rows.T).T)

    def _append(self, rows, kept):
        """`rows` (b, n; overwritten) made orthonormal to the first `kept` basis rows and to each other, stored behind
        them: (C, T) with rows^T = V_kept^T C + Q^T T, exact whatever the Gram matrices lose: what is left of a row
        (rounding, in an invariant subspace) stays its direction; a row of zeros becomes a random one, T zero there."""
        block = rows.shape[0]
        basis = self.basis[:kept]
        coefficients = np.zeros((kept, block), dtype=self.dtype)
        turn = np.eye(block, dtype=self.dtype)
        for first, mass_rows in self._mass_blocks:   # S V_last is made of the last two blocks up to rounding (Lanczos):
            shares = np.conj(mass_rows) @ rows.T     # taken away with their kept M products, the rest by the passes
            rows -= shares.T @ self.basis[first:first + block]
            coefficients[first:first + block] += shares
        weighted = self._products(rows)
        for _ in range(_ORTHOGONAL_PASSES):
            before = _gram(rows, weighted)
            if not np.all(np.isfinite(before)):
                raise RuntimeError('a solve of the eigenvalue search returned numbers that are not finite')
            settled = True
            empty = np.real(np.diag(before)) <= 0.0
            if np.any(empty):
                rows[empty] = self._random_rows(int(np.count_nonzero(empty))) * self._held
                turn[empty] = 0.0
                weighted = self._products(rows)
                before, settled = _gram(rows, weighted), False
            gram = before
            if kept:
                shares = np.conj(basis @ np.conj(weighted.T)) if self.dtype.kind == 'c' else basis @ weighted.T
                rows -= shares.T @ basis
                coefficients += shares @ turn
                gram = before - np.conj(shares.T) @ shares
                diagonal = np.real(np.diag(before))
                settled = settled and bool(np.all(np.real(np.diag(gram)) > _KEPT_SHARE * diagonal))
                weighted = None if settled and self.mass_product is not None else self._products(rows)
                if weighted is not None:   # much was taken away: the difference above holds rounding only
                    gram = _gram(rows, weighted)
            scale = np.sqrt(np.maximum(np.real(np.diag(gram)), np.finfo(np.float64).tiny))
            sizes, vectors = np.linalg.eigh(gram / scale[:, None] / scale[None, :])
            root = np.sqrt(np.maximum(sizes, _LEAST_SIZE))
            onto = (vectors / scale[:, None] / root).T   # Q = onto rows, and its inverse: whatever `sizes` lost
            rows = onto @ rows
            turn = (root[:, None] * np.conj(vectors.T) * scale) @ turn
            if weighted is not None and self.mass_product is not None:
                weighted = onto @ weighted
            if settled and sizes[0] > _INDEPENDENT:
                break
            if self.mass_product is None:
                weighted = rows
            elif weighted is None:
                weighted = self._products(rows)
        else:
            raise RuntimeError('the block of an eigenvalue search could not be made orthonormal: the mass matrix is '
                               'not positive semi-definite, or the solves are not repeatable')
        self.basis[kept:kept + block] = rows
        if self.mass_product is not None:
            self._mass_blocks = self._mass_blocks[-1:] + [(kept, self._products(rows))]
        return coefficients, turn

    def _random_rows(self, count):
        rows = self._random.standard_normal((count, self.n_unknowns))
        return rows if self.dtype.kind != 'c' else rows + 1j * self._random.standard_normal((count, self.n_unknowns))

    def _coupling(self, size):
        return self.hessenberg[size:size + self.block, :size]

    def _ritz(self):
        """(values, T, Q, y, estimates, limits) of the wanted Ritz pairs, largest |theta| first: H Q = Q T with the
        largest |theta| leading in the columns of Q, theta and unit y of T, the residual norms and what they may be."""
        if self.mass_product is None:
            schur, turned, coupling = self._sorted_schur(min(self.keep, self.size))
            count = min(self.keep, self.size)
            values, ritz = np.linalg.eig(schur[:count, :count])   # a triangle: balancing only permutes it
        else:
            # its upper triangle: the rows below a locked block are missing there (_probe)
            values, turned = np.linalg.eigh(self.hessenberg[:self.size, :self.size], UPLO='U')
            order = np.argsort(-np.abs(values), kind='stable')
            values, turned = values[order], turned[:, order]
            schur, coupling, ritz = np.diag(values), self._coupling(self.size) @ turned, np.eye(self.size)
        order = np.argsort(-np.abs(values), kind='stable')[:self.n_wanted + 1]
        self._next_pair = None
        if order.size > self.n_wanted:
            following, order = order[-1], order[:-1]
            self._next_pair = values[following], float(np.linalg.norm(coupling[:, :ritz.shape[0]] @ ritz[:, following]))
        estimates = np.linalg.norm(coupling[:, :ritz.shape[0]] @ ritz[:, order], axis=0)
        limits = self._limits(values, values[order], estimates)
        return values[order], schur, turned[:, :ritz.shape[0]], ritz[:, order], estimates, limits

    def _limits(self, values, wanted, estimates):
        """Residual norms that pass (module header)."""
        eps = float(np.finfo(np.float64).eps)
        sizes, largest = np.abs(wanted), float(np.max(np.abs(values)))
        limits = np.maximum(self.tolerance * np.maximum(sizes, eps ** (2.0 / 3.0) * largest), eps * largest)
        if self.mass_product is not None:
            apart = np.abs(values[None, :] - wanted[:, None])
            cluster = np.maximum(estimates, math.sqrt(eps) * sizes)
            gap = np.min(np.where(apart > cluster[:, None], apart, largest), axis=1)
            limits = np.maximum(limits, np.sqrt(eps * sizes * gap))
        return limits

    def _pairs(self, values, turned, ritz, met):
        """(theta, vectors) of the pairs that met the test."""
        values, coefficients = values[met], turned @ ritz[:, met]
        vectors = self._vectors(coefficients)
        if self.mass_product is not None:   # S x / theta
            coupling = self._coupling(self.size) @ coefficients / values
            for start, stop in _column_chunks(self.n_unknowns, self.size):
                vectors[start:stop] += self.basis[self.size:self.size + self.block, start:stop].T @ coupling
        return values, vectors


def _gram(rows, weighted):
    """x_i^H M x_j of the rows x_i and their M products."""
    product = np.conj(rows) @ weighted.T
    return 0.5 * (product + np.conj(product.T))
