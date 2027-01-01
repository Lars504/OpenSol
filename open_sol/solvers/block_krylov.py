"""Krylov-Schur search of arpack_shift_invert on the host: the largest |theta| of a shift-invert map, one or several
vectors solved together (chosen from the pairs wanted and the price of one more vector in a solve), and no copy of a
degenerate eigenvalue left out. numpy only at module level."""
import itertools
import math

import numpy as np

from .arpack_shift_invert import (_BREAKDOWN_SEED, MAX_RESTARTS, WARM_START_RANDOM_SHARE, HermitianFactor,
                                  _column_chunks, _HostKrylovSchur, arnoldi_basis_size, device_arnoldi_fits,
                                  krylov_schur_keep, miss_bound, miss_limit)
from .host_direct import is_host_direct_factor

# Why a block: a solve reads the whole factor from memory, a vector more in it only computes on what is there. So a
# solve of b vectors takes (1 + (b - 1) s) x a solve of one, s = COLUMN_SHARE. Why not a large one: b starting vectors
# reach the polynomial degree of N applications only after about N + (b - 1) x 12 - 20 (SEARCH_VECTORS) applications.
# search_block_size takes the b of the smallest product.
#
# The search (rows as in _HostKrylovSchur, whose Schur ordering and restart it takes): A V_p = V_{p+b} H with the block
# row of H as residual, expanded b vectors at a time:
#  - the start: the caller's vector with a random share and b - 1 seeded random ones, zero where the caller's is zero
#    (rows outside the problem). Runs repeat digit by digit: nothing here is chosen from a clock (the machine profile
#    is a file);
#  - tests while the basis grows (_next_test), so it seldom fills and restarts;
#  - the inner product: mass_product given, the map is S = (K - sigma M)^-1 M of a real symmetric / Hermitian pencil and
#    the rows are M-orthonormal, in which S is self-adjoint: Ritz pairs by eigh, real rows of a real pencil. The Ritz
#    vectors returned are S x / theta (read off the decomposition, no solve): in the range of S also where M is
#    singular (a massless potential);
#  - the test itself (_limits). ARPACK asks |b y| <= tolerance max(eps^(2/3), |theta|): eps^(2/3) = 4e-11 is a number,
#    theta of an elastic pencil is 1e-20 s^2, so there it passes any pair. Here that floor is relative to the largest
#    theta. A tolerance above rounding counts only where the basis is full and the search would restart (when ARPACK
#    tests); with rows left it goes on to rounding, for a few solves. The error of an eigenvalue is
#    |theta error| / theta^2 = tolerance |lambda - sigma|, so a linewidth is wrong by the tolerance x |lambda - sigma| /
#    Im lambda, about the tolerance x Q, and nothing here knows Q;
#  - two bounds of rounding end the search earlier: eps |theta_1|, the error of the decomposition itself, and for a
#    self-adjoint S an eigenvalue error |b y|^2 / gap <= eps |theta| with a vector error |b y| / gap <= 1.5e-8
#    (sqrt(eps min(|theta|, gap) gap) meets both). gap: to the nearest theta farther than
#    |b y| and sqrt(eps) |theta|. Closer ones are a cluster (copies of a degenerate pair, split by the rounding of the
#    solves), whose Ritz values share the bound of its outer gap;
#  - complex symmetric K, M (symmetric_mass): the same bound for the quotient x^T M S x / x^T M x, which replaces the
#    Ritz value of an answer (read off the residual, no solve). x^T M x can be small beside |x| |M x|: the bound is
#    tightened by that ratio (_spread).
#  - the first of them is relative to the 2-norm of a whole vector. A general map on vectors whose parts have different
#    units (u, omega u) loses the digits of the small part there: such a caller searches the scaled map
#    (arpack_shift_invert.field_sizes). An M-orthonormal search has no such units.
# Ritz values of a general map come from the ordered Schur form, never from eig(H): LAPACK's balancing ruins the vectors
# of a decaying H (Watkins 2006; residuals 1e-3 in place of 1e-7 on a 3D light search).
#
# Copies. From b start vectors a Krylov space holds at most b copies of a degenerate eigenvalue, more only through
# rounding, and the tests above end the search before. An answer is complete only when no further copy of any of its
# eigenvalues exists; copies of its last (farthest) one do not matter, since the answer cuts there anyway.
#  - b >= 2: a value found fewer than b times has no further copies. Only one found b times or more leaves a doubt
#    (_copies), so a search without any pays nothing. b = 1: every value found leaves one.
#  - The doubt is settled by _probe: the found pairs are locked, b new random vectors orthogonal to them start a second
#    Krylov space, and miss_bound says after each step how small a share of a hidden copy those random vectors would
#    have to have for it to stay unseen. Below miss_limit there is none. A larger theta outside is one that was missed:
#    the search goes on with it, and probes again when it has it.
# Tiny problems (block_search_fits) are solved as a dense matrix, which has every copy.
BLOCK_SIZES = (1, 2, 4, 8, 16)
BLOCK_MIN_GAIN = 1.25      # a block above 2 that promises less is not worth its memory
# applications of a search to machine precision: (per pair wanted, base, per column of the block after the first).
# 'general': eigs_host (3D light, k 8 - 26); 'self-adjoint': eigsh_shifted (3D solids, Bloch cells, k 2 - 44);
# 'complex symmetric': eigs_shifted (lossy solids, k 2 - 44). Counted there within 25 %. They choose the block and size
# its basis; a search that needs more restarts
SEARCH_VECTORS = {'general': (2.5, 20.0, 18.0), 'self-adjoint': (2.5, 10.0, 12.0),
                  'complex symmetric': (2.5, 10.0, 16.0)}
PROBE_APPLICATIONS = 10.0  # of the probe that ends every search of one vector (6 - 13 counted, k 2 - 10)
# seconds of one more vector in a solve / a solve of one vector without a machine profile: (3D factors of 1e7 - 3e7
# entries, factors below CACHED_FACTOR_BYTES: 2D, small 3D), one thread
COLUMN_SHARE = {'superlu': (0.30, 0.40), 'mumps': (0.15, 0.26), 'pardiso': (0.20, 0.50)}
CACHED_FACTOR_BYTES = 64 * 2 ** 20        # a smaller factor sits in the processor's cache: reading it costs less
PROBE_SHARE = 1e-2         # a probe that had to restart: the residual at which its best theta outside is known
BASIS_MARGIN = 1.25        # basis rows / expected applications
WORK_BLOCKS = 7            # blocks alive beside the basis: product, turned rows, three of M rows, a solve's two copies
NEGLIGIBLE_THETA = 1e-10   # algebraic order: |theta| / |theta_1| below which a pair needs no accuracy (a null space)
_EPS = float(np.finfo(np.float64).eps)
_CLUSTER = math.sqrt(_EPS)   # relative distance of values taken for copies of one
_PURIFIED = 1e-3           # |S x - theta x| / |theta| up to which S x / theta replaces x
_VECTOR_RESIDUAL = 1e-11
_HIDDEN = 1e-13            # eps |theta_1| / |theta| from which on a pair is refined (_refined)
_BESIDE = 1e-9             # its shift, relative to theta: more than copies are apart, less than other values
_ORTHOGONAL_PASSES = 6
_KEPT_SHARE = 0.5          # |w after|^2 / |w before|^2 of a last projection
_INDEPENDENT = 0.1         # smallest eigenvalue of the scaled Gram matrix that needs no further pass
_LEAST_SIZE = 1e-15        # an eigenvalue of it is rounding of the matrix


def solving_library(factor) -> str:
    """The library ('superlu', 'mumps', 'pardiso') whose factor solves a block of vectors in one call, '' for a factor
    that takes them one by one (mixed precision, refined solves, line blocks) or has no measured price (cuDSS)."""
    inner = factor.factor if isinstance(factor, HermitianFactor) else factor
    if getattr(inner, 'back_end', '') == 'scipy_splu':
        return 'superlu'
    if is_host_direct_factor(inner) and not inner.mixed_factor and not inner._double_refined:
        return inner.back_end
    return ''


def vector_costs(library, n_unknowns=0, dimensions=2, complex_values=False, factor_bytes=None) -> dict:
    """{block: seconds per vector of a solve of so many / of a solve of one} for BLOCK_SIZES: the machine profile's
    '_x<k>' solve curves at n_unknowns, without them COLUMN_SHARE (factor_bytes None: a factor beyond the cache);
    1 for library '' (one by one)."""
    if not library:
        return dict.fromkeys(BLOCK_SIZES, 1.0)
    from ..core.time_estimate import HostSolve, price
    from ..core.time_profile import BLOCK_SOLVE_VECTORS, load_profile
    dimensions = 3 if dimensions == 3 else 2
    curve = f'{"host" if library == "superlu" else library}_solve_{dimensions}d_x{BLOCK_SOLVE_VECTORS[0]}'
    profile, _ = load_profile('cpu')
    if n_unknowns and profile is not None and profile.has(curve):
        seconds = {block: price(HostSolve(n_unknowns, dimensions, complex_values, library=library, together=block),
                                profile, 'cpu') for block in BLOCK_SIZES}
        return {block: seconds[block] / seconds[1] for block in BLOCK_SIZES}
    share = COLUMN_SHARE[library][factor_bytes is not None and factor_bytes < CACHED_FACTOR_BYTES]
    return {block: (1.0 - share) / block + share for block in BLOCK_SIZES}


def search_applications(n_wanted, block=1, kind='general') -> float:
    """Applications of the map (vectors solved for) that a search of n_wanted pairs is expected to take."""
    per_pair, base, per_column = SEARCH_VECTORS[kind]
    return (per_pair * int(n_wanted) + base + per_column * (int(block) - 1)
            + (PROBE_APPLICATIONS if int(block) == 1 else 0.0))


def search_block_size(n_wanted, costs, setting=0, kind='general') -> int:
    """Vectors solved together: the setting, or (0) the cheaper of 1 and 2 by `costs` (vector_costs), a larger one
    where it is BLOCK_MIN_GAIN times cheaper still."""
    if int(setting):
        return int(setting)
    seconds = {block: search_applications(n_wanted, block, kind) * costs[block] for block in BLOCK_SIZES}
    small = 1 if seconds[1] <= seconds[2] else 2
    best = min(BLOCK_SIZES, key=seconds.get)
    return best if seconds[best] * BLOCK_MIN_GAIN <= seconds[small] else small


def block_basis_size(n_wanted, block, n_unknowns, subspace_size=0, default_basis=0, kind='general',
                     spare=True) -> int:
    """Rows of the search's basis: the subspace_size setting, else the larger of the caller's (scipy's) default and
    (spare) BASIS_MARGIN x the expected applications; room for a restart, at most what device_arnoldi_fits allows."""
    n_wanted, block = int(n_wanted), int(block)
    rows = arnoldi_basis_size(n_wanted, n_unknowns, subspace_size, default_basis)
    if not subspace_size and spare:
        rows = max(rows, math.ceil(BASIS_MARGIN * search_applications(n_wanted, block, kind)))
    least = n_wanted + 3 * block + 2
    rows = max(rows, least)
    while rows > least and not device_arnoldi_fits(n_unknowns, rows + block):
        rows -= 1
    return rows


def block_search_fits(n_wanted, block, n_unknowns) -> bool:
    """Whether the problem is far larger than the smallest basis of a search (else a dense matrix)."""
    return device_arnoldi_fits(n_unknowns, int(n_wanted) + 4 * int(block) + 2)


def search_rows(n_wanted, n_unknowns, factorization, subspace_size=0, default_basis=0, setting=0,
                kind='general', dimensions=2) -> int:
    """Vectors of n_unknowns numbers that a host search holds at most, its working ones included (estimators): the
    largest of real and complex solves, of factors inside and beyond the cache, which decide the block in the run."""
    library = factorization if factorization in COLUMN_SHARE else ''
    most = arnoldi_basis_size(n_wanted, n_unknowns, subspace_size, default_basis)
    for complex_values, factor_bytes in itertools.product((False, True), (None, 0)):
        costs = vector_costs(library, n_unknowns, dimensions, complex_values, factor_bytes)
        block = search_block_size(n_wanted, costs, setting, kind)
        if block_search_fits(n_wanted, block, n_unknowns):
            basis = block_basis_size(n_wanted, block, n_unknowns, subspace_size, default_basis, kind)
            most = max(most, basis + (1 + WORK_BLOCKS) * block)
    return most


def one_by_one(solve):
    """(n, b) -> (n, b) of a map that takes one vector at a time."""
    def apply(columns):
        return np.stack([np.ravel(solve(np.ascontiguousarray(columns[:, column])))
                         for column in range(columns.shape[1])], axis=1)
    return apply


class UnfinishedSearch(RuntimeError):
    """A search of self_adjoint_pairs / general_pairs that did not converge."""


def self_adjoint_pairs(apply_block, mass_product, n_unknowns, n_wanted, start_vector=None, tolerance=0.0,
                       algebraic=False, dtype=np.float64, block=2) -> tuple:
    """(theta, vectors) of the n_wanted largest |theta| of a map self-adjoint in the inner product M, every copy
    included, for a caller without an ArpackShiftInvertSolver: mass_product (n, b) -> (n, b) of M (positive definite, or
    semi-definite), apply_block (n, b) -> (n, b) of the solves, given M V; algebraic: the largest theta, apply_block
    given V itself (buckling: K^-1 (-K_sigma) V). block 1: solves that take one vector (one_by_one).
    UnfinishedSearch without convergence."""
    if not block_search_fits(n_wanted, block, n_unknowns):
        return dense_self_adjoint_pairs(apply_block, mass_product, n_unknowns, n_wanted, dtype, algebraic, algebraic)
    return _searched(apply_block, n_unknowns, n_wanted, block, start_vector, tolerance, 'self-adjoint',
                     mass_product=mass_product, dtype=dtype, algebraic=algebraic, takes_rows=algebraic)


def general_pairs(apply_block, n_unknowns, n_wanted, start_vector=None, tolerance=0.0, block=2) -> tuple:
    """self_adjoint_pairs of a general complex map apply_block (n, b) -> (n, b)."""
    if not block_search_fits(n_wanted, block, n_unknowns):
        return dense_general_pairs(apply_block, n_unknowns, n_wanted)
    return _searched(apply_block, n_unknowns, n_wanted, block, start_vector, tolerance, 'general')


def _searched(apply_block, n_unknowns, n_wanted, block, start_vector, tolerance, kind, **options) -> tuple:
    search = BlockKrylovSchur(apply_block, n_unknowns, n_wanted, block,
                              block_basis_size(n_wanted, block, n_unknowns, kind=kind), tolerance, start_vector,
                              **options)
    theta, vectors, converged = search.run(MAX_RESTARTS)
    if not converged:
        raise UnfinishedSearch(f'{theta.size} of {n_wanted} eigenpairs converged in {search.applications} solves')
    return theta, vectors


def dense_self_adjoint_pairs(apply_block, mass_product, n_unknowns, n_wanted, dtype, algebraic=False,
                             takes_rows=False) -> tuple:
    """(theta, vectors) of self_adjoint_pairs from the dense matrix of S: with M = W W^H on its range, W^H S W (W^H
    W)^-1 is Hermitian and has every nonzero theta of S; vectors in the range of S, M-orthonormal."""
    identity = np.eye(int(n_unknowns), dtype=dtype)
    mass = np.asarray(mass_product(identity), dtype=dtype)
    sizes, turn = np.linalg.eigh(0.5 * (mass + np.conj(mass.T)))
    massive = sizes > n_unknowns * np.finfo(np.float64).eps * max(float(sizes[-1]), 0.0)
    root, turn = np.sqrt(sizes[massive]), turn[:, massive]
    image = np.asarray(apply_block(turn if takes_rows else mass @ turn), dtype=dtype) / root
    projected = root[:, None] * (np.conj(turn.T) @ image)
    values, right = np.linalg.eigh(0.5 * (projected + np.conj(projected.T)))
    order = np.argsort(-(values if algebraic else np.abs(values)), kind='stable')[:int(n_wanted)]
    values, right = values[order], right[:, order]
    vectors = turn @ (right / root[:, None])
    nonzero = np.abs(values) > NEGLIGIBLE_THETA * float(np.max(np.abs(values), initial=0.0))
    vectors[:, nonzero] = (image @ right[:, nonzero]) / values[nonzero]
    return values, vectors


def dense_general_pairs(apply_block, n_unknowns, n_wanted, dtype=np.complex128) -> tuple:
    """(theta, vectors) of the n_wanted largest |theta| of a map from its dense matrix."""
    values, vectors = np.linalg.eig(np.asarray(apply_block(np.eye(int(n_unknowns), dtype=dtype))))
    order = np.argsort(-np.abs(values), kind='stable')[:int(n_wanted)]
    return values[order], vectors[:, order]


class BlockKrylovSchur(_HostKrylovSchur):
    """One search (module header). apply_block: host (n, b) -> (n, b) of the map; with mass_product (host (n, b) -> (n,
    b), M positive semi-definite) it is given the M products, apply_block(M V) = (K - sigma M)^-1 M V, unless takes_rows
    (V itself). symmetric_mass: M of a complex symmetric pencil; algebraic (with a mass_product): the largest theta, not
    |theta|; dtype float64: a real map (a general one may turn its rows complex). The object is the state of a search
    that goes on for more pairs (widen)."""

    def __init__(self, apply_block, n_unknowns, n_wanted, block, basis_size, tolerance, start_vector,
                 mass_product=None, dtype=np.complex128, symmetric_mass=None, algebraic=False, takes_rows=False,
                 sizes=None):
        if sizes is not None:   # the search of D^-1 S D, D = sizes, whose mass is D M D
            if mass_product is not None:
                raise ValueError('a self-adjoint search measures its vectors by M: no sizes')
            sizes, inner, inner_mass = np.asarray(sizes, dtype=np.float64)[:, None], apply_block, symmetric_mass

            def apply_block(rows):
                return inner(sizes * rows) / sizes
            if inner_mass is not None:
                def symmetric_mass(rows):
                    return sizes * inner_mass(sizes * rows)
            start_vector = None if start_vector is None else np.asarray(start_vector).reshape(-1) / sizes[:, 0]
        self.sizes = sizes
        self.apply_block, self.mass_product, self.symmetric_mass = apply_block, mass_product, symmetric_mass
        self.n_unknowns, self.block, self.dtype = int(n_unknowns), int(block), np.dtype(dtype)
        self.algebraic, self.takes_rows = bool(algebraic), bool(takes_rows) or mass_product is None
        if self.algebraic and mass_product is None:
            raise ValueError('a block search ranks by theta only for a self-adjoint map (mass_product)')
        self.real_map = self.dtype.kind != 'c'
        self.tolerance = max(float(tolerance), _EPS)
        self._asked = _EPS       # of the test at hand: the tolerance or rounding
        self.applications = 0
        self.n_probes = 0
        self.size = 0   # filled columns of H; the basis holds block rows more
        self._random = np.random.default_rng(_BREAKDOWN_SEED)
        self.basis = self.hessenberg = None
        self._mass_blocks = []   # [(first row, M x rows)] of the last two blocks, with a mass_product
        self._held = np.ones(self.n_unknowns, dtype=bool)
        self._spread = 1.0       # largest |x| |M x| / |x^T M x| of the answer (symmetric_mass)
        self.widen(n_wanted, basis_size)
        rows = self._random_rows(self.block)
        if start_vector is not None:
            start_vector = np.asarray(start_vector).reshape(-1)
            self._held = start_vector != 0.0
            if not self._held.any() or not np.all(np.isfinite(start_vector)):
                raise ValueError('a block search needs a nonzero, finite start vector')
            rows *= self._held
            start_vector = start_vector if self.dtype.kind == 'c' else np.real(start_vector)
            share = WARM_START_RANDOM_SHARE * np.linalg.norm(start_vector) / np.linalg.norm(rows[0])
            rows[0] = start_vector + share * rows[0]   # a symmetric start lacks the modes of the other symmetry
        self._append(self._mapped(rows), 0)

    def widen(self, n_wanted, basis_size):
        """The search goes on for n_wanted pairs in basis_size rows, its decomposition kept. The rows of a next widening
        are reserved (np.empty: no memory until they are filled)."""
        earlier_rows, earlier = self.basis, self.hessenberg
        self.n_wanted = int(n_wanted)
        self.basis_size = max(int(basis_size), self.size + self.block, self.n_wanted + 2 * self.block + 2)
        # a real general map keeps a conjugate pair whole: one row more
        self.keep = min(krylov_schur_keep(self.n_wanted, self.basis_size), self.basis_size - self.block - 1)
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
        self._locked = None      # the values locked by the last _probe

    def state(self):
        return self

    def run(self, max_restarts, judge=None):
        """(theta, host vectors (n, k), converged) of the n_wanted largest |theta| with every copy; the converged ones
        after max_restarts."""
        if judge is not None:
            raise ValueError('a block search takes no judge')
        restarts = 0
        while True:
            if self.size + self.block <= self.basis_size:
                self._expand()
            full = self.size + self.block > self.basis_size
            if self.size < self._next_test and not full:
                continue
            self._asked = self.tolerance if full else _EPS   # module header, "the test itself"
            values, schur, turned, ritz, estimates, limits = self._ritz()
            met = estimates <= limits
            if values.size >= self.n_wanted and np.all(met):
                answer = self._answer(values, turned, ritz, estimates)
                if answer is None:   # an x^T M x is small: a tighter test
                    continue
                copies = self._copies(values, estimates)
                done = not copies.size
                if not done and (self._locked is None or copies.max() > 0):
                    done = self._probe(values, schur, turned)
                    if not done:
                        continue
                if done or self._outside_known():
                    return (*answer, True)
            if full and restarts >= max_restarts:
                return (*self._pairs(values[met], turned, ritz[:, met]), False)
            if full:
                self._truncate(schur, turned, self._coupling(self.size) @ turned)
                self._mass_blocks = [(self.size, rows) for _, rows in self._mass_blocks[-1:]]
                restarts += 1
                self._next_test, self._last_test = 0, None
            else:
                self._plan_test(float(np.max(np.log(np.maximum(estimates, 1e-300) / limits))))

    def closest(self) -> tuple:
        """(theta, vectors, residual norms / |theta|) of the wanted Ritz pairs as they are, after run."""
        values, _, turned, ritz, estimates, _ = self._ritz()
        return (*self._pairs(values, turned, ritz),
                estimates / np.maximum(np.abs(values), np.finfo(np.float64).tiny))

    # ---- copies (module header) ----
    def _rank(self, values):
        """What the wanted pairs are the largest of."""
        return np.real(values) if self.algebraic else np.abs(values)

    def _above_last(self, values, margin=0.0):
        """Flags of the wanted values whose further copies would push the last one out of the answer: the ones clear of
        the last one's cluster."""
        rank = self._rank(values)
        last = float(rank.min())
        return rank > last + max(_CLUSTER * abs(last), margin)

    def _copies(self, values, estimates):
        """For each wanted value of which a further copy may exist and would matter, the copies of it that were not
        there at the last probe. Before the first one: only values that have `block` copies."""
        reach = np.maximum(estimates, _CLUSTER * np.abs(values))
        copies = np.count_nonzero(np.abs(values[None, :] - values[:, None])
                                  <= np.maximum(reach[None, :], reach[:, None]), axis=1)
        matters = self._above_last(values, float(estimates.max()))
        if self._locked is None:
            return copies[matters & (copies >= self.block)]
        locked = np.count_nonzero(np.abs(self._locked[None, :] - values[:, None]) <= reach[:, None], axis=1)
        return (copies - locked)[matters]

    def _outside_known(self) -> bool:
        """After a probe that had to restart: the best Ritz pair outside the wanted ones is known to PROBE_SHARE."""
        return self._next_pair is not None and self._next_pair[1] <= PROBE_SHARE * abs(self._next_pair[0])

    def _probe(self, values, schur, turned) -> bool:
        """Lock the wanted pairs (their residuals, which passed the test, dropped) and look for further copies from new
        random vectors: True when there are none, False when the search has to go on."""
        self.n_probes += 1
        keep = self.keep
        if self.mass_product is None:   # its leading columns are the `keep` largest in any order: the wanted ones first
            schur, turned, _ = self._sorted_schur(self.n_wanted)
        self.keep = first = self._leading if self.mass_product is None else self.n_wanted
        self._truncate(schur, turned, np.zeros((self.block, turned.shape[1])))
        self.keep, self._mass_blocks = keep, []
        rows, locked = self._random_rows(self.block) * self._held, self.basis[:first]
        rows -= np.conj(np.conj(self._products(rows)) @ locked.T) @ locked   # else S rows are the locked pairs mostly
        self._append(self._mapped(rows), first)
        self._locked = values
        self._last_test = None
        self._next_test = self.size + self.block
        matters = values[self._above_last(values)]
        edge = float(self._rank(values).min())
        edge += _CLUSTER * max(abs(edge), NEGLIGIBLE_THETA * float(np.max(np.abs(values))))
        limit = miss_limit(int(np.count_nonzero(self._held)), self.dtype.kind == 'c')
        while self.size + self.block <= self.basis_size:
            self._expand()
            self._next_test = self.size + self.block
            outside = self.hessenberg[first:self.size, first:self.size]
            if self.mass_product is not None:
                outside = np.triu(outside) + np.conj(np.triu(outside, 1).T)
            found = np.linalg.eigvalsh(outside) if self.mass_product is not None else np.linalg.eigvals(outside)
            if float(self._rank(found).max()) > edge:
                return False   # one that was missed
            if miss_bound(outside, self._coupling(self.size)[:, first:], matters) <= limit:
                return True
        return False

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
        rows = self.basis[size:size + block]
        coefficients, turn = self._append(
            self._mapped(rows, None if self.takes_rows else self._mass_blocks[-1][1]), size + block)
        self.hessenberg[:size + block, size:size + block] = coefficients
        self.hessenberg[size + block:size + 2 * block, size:size + block] = turn
        self.size = size + block

    def _mapped(self, rows, weighted=None):
        """S rows (b, n), a new array; weighted: their M products, if known."""
        operand = (rows if self.takes_rows else self._products(rows) if weighted is None else weighted).T
        if self.real_map and operand.dtype.kind == 'c':
            product = self.apply_block(operand.real) + 1j * self.apply_block(operand.imag)
        else:
            product = self.apply_block(operand)
        if product.shape != operand.shape:
            raise ValueError(f'the block map returned {product.shape} for {operand.shape}')
        self.applications += self.block
        return np.array(product.T, dtype=self.dtype, order='C')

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
            back = root[:, None] * np.conj(vectors.T) * scale
            if sizes[0] > _INDEPENDENT:   # nearly orthonormal: changed as little as possible. Eigenvectors of a matrix
                onto, back = np.conj(vectors) @ onto, vectors @ back   # close to 1 would mix a converged row into others
            rows = onto @ rows
            turn = back @ turn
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

    def _sorted_schur(self, keep=None):
        """The Schur form with the `keep` largest |theta| leading; of a real general map its real form, `_leading`
        columns: one more where `keep` would cut a conjugate pair."""
        import scipy.linalg
        keep = min(self.keep if keep is None else keep, self.size)
        self._leading = keep
        if self.dtype.kind == 'c':
            return super()._sorted_schur(keep)
        sizes = np.sort(np.abs(np.linalg.eigvals(self.hessenberg[:self.size, :self.size])))[::-1]
        ends = [end for end in (keep, keep + 1) if end < self.size]
        if ends:
            end = max(ends, key=lambda end: sizes[end - 1] / max(sizes[end], np.finfo(np.float64).tiny))
            least = math.sqrt(sizes[end - 1] * sizes[end])
        else:
            least = 0.0
        try:
            schur, unitary, self._leading = scipy.linalg.schur(
                self.hessenberg[:self.size, :self.size], output='real',
                sort=lambda real, imaginary: math.hypot(real, imaginary) >= least)
        except np.linalg.LinAlgError:   # LAPACK could not swap two close pairs
            self._leading = 0
        if self._leading < keep or self._leading > keep + 1:
            self.basis, self.hessenberg = self.basis.astype(np.complex128), self.hessenberg.astype(np.complex128)
            self.dtype = np.dtype(np.complex128)
            return self._sorted_schur(keep)
        return schur, unitary, self._coupling(self.size) @ unitary

    def _truncate(self, schur, unitary, residual_row):
        keep = self.keep
        if self.mass_product is None:
            self.keep = self._leading
        super()._truncate(schur, unitary, residual_row)
        self.keep = keep

    def _ritz(self):
        """(values, T, Q, y, estimates, limits) of the wanted Ritz pairs, the largest first: H Q = Q T with the largest
        leading in the columns of Q, theta and unit y of T, the residual norms and what they may be."""
        if self.mass_product is None:
            schur, turned, coupling = self._sorted_schur()
            values, ritz = np.linalg.eig(schur[:self._leading, :self._leading])   # a triangle: only permuted
        else:
            # its upper triangle: the rows below a locked block are missing there (_probe)
            values, turned = np.linalg.eigh(self.hessenberg[:self.size, :self.size], UPLO='U')
            order = np.argsort(-self._rank(values), kind='stable')
            values, turned = values[order], turned[:, order]
            schur, coupling, ritz = np.diag(values), self._coupling(self.size) @ turned, np.eye(self.size)
        order = np.argsort(-self._rank(values), kind='stable')[:self.n_wanted + 1]
        self._next_pair = None
        if order.size > self.n_wanted:
            following, order = order[-1], order[:-1]
            self._next_pair = values[following], float(np.linalg.norm(coupling[:, :ritz.shape[0]] @ ritz[:, following]))
        estimates = np.linalg.norm(coupling[:, :ritz.shape[0]] @ ritz[:, order], axis=0)
        self._values = values
        limits = self._limits(values, values[order], estimates)
        return values[order], schur, turned[:, :ritz.shape[0]], ritz[:, order], estimates, limits

    def _limits(self, values, wanted, estimates):
        """Residual norms that pass (module header)."""
        eps = _EPS
        sizes, largest = np.abs(wanted), float(np.max(np.abs(values)))
        limits = np.maximum(self._asked * np.maximum(sizes, eps ** (2.0 / 3.0) * largest), eps * largest)
        if self.mass_product is not None or self.symmetric_mass is not None:
            apart = np.abs(values[None, :] - wanted[:, None])
            cluster = np.maximum(estimates, _CLUSTER * sizes)
            gap = np.min(np.where(apart > cluster[:, None], apart, largest), axis=1)
            limits = np.maximum(limits, np.minimum(np.sqrt(eps * np.minimum(sizes, gap) * gap / self._spread),
                                                   _VECTOR_RESIDUAL * sizes))
        if self.algebraic:   # the null space of the operator beside too few positive theta
            limits[sizes <= NEGLIGIBLE_THETA * largest] = NEGLIGIBLE_THETA * largest
        return limits

    def _pairs(self, values, turned, ritz):
        """(theta, vectors) of the Ritz pairs `ritz`."""
        values, coefficients = self._refined(values, turned @ ritz)
        return values, self._purify(self._vectors(coefficients), values, self._coupling(self.size) @ coefficients)

    def _refined(self, values, coefficients) -> tuple:
        """(theta, basis coefficients) of a general map after one step of inverse iteration on H, where eps |theta_1|,
        the rounding of LAPACK's Schur form, counts beside a theta (a mode next to the shift). The rows of H are as
        graded as its thetas, and elimination with pivots keeps the digits of the small ones."""
        sizes = np.abs(values)
        largest = float(np.max(np.abs(self._values), initial=0.0))
        chosen = np.flatnonzero((_EPS * largest > _HIDDEN * sizes) & (sizes > NEGLIGIBLE_THETA * largest))
        if self.mass_product is not None or not chosen.size:
            return values, coefficients
        projected = self.hessenberg[:self.size, :self.size]
        scale = 1.0 / np.maximum(np.max(np.abs(projected), axis=1), np.finfo(np.float64).tiny)
        values, coefficients = np.array(values, dtype=np.complex128), np.array(coefficients, dtype=np.complex128)
        for index in chosen:   # beside theta: its copies are magnified alike, each answer keeps its own mixture
            shifted = projected - values[index] * (1.0 + _BESIDE) * np.eye(self.size)
            found = np.linalg.solve(scale[:, None] * shifted, scale * coefficients[:, index])
            found /= np.linalg.norm(found)
            coefficients[:, index] = found
            values[index] = np.vdot(found, projected @ found)
        return values, coefficients

    def _purify(self, vectors, values, tails):
        """S x / theta = x + Q^T tail / theta in place of the Ritz vectors x (module header), Q the residual rows, where
        that residual is small beside theta."""
        sizes = np.maximum(np.abs(values), np.finfo(np.float64).tiny)
        small = np.linalg.norm(tails, axis=0) <= _PURIFIED * sizes
        scaled = tails * np.where(small, 1.0 / np.where(small, values, 1.0), 0.0)
        for start, stop in _column_chunks(self.n_unknowns, self.size):
            vectors[start:stop] += self.basis[self.size:self.size + self.block, start:stop].T @ scaled
        return vectors if self.sizes is None else np.multiply(vectors, self.sizes, out=vectors)

    def _answer(self, values, turned, ritz, estimates):
        """The pairs that all passed the test; with a symmetric_mass the quotients x^T M S x / x^T M x as theta, or None
        where a small x^T M x asks for a smaller residual (_spread, the next test tells)."""
        if self.symmetric_mass is None:
            return self._pairs(values, turned, ritz)
        values, coefficients = self._refined(values, turned @ ritz)
        vectors, tails = self._vectors(coefficients), self._coupling(self.size) @ coefficients
        weighted = self.symmetric_mass(vectors)
        products = np.sum(vectors * weighted, axis=0)
        spread = float(np.max(np.linalg.norm(vectors, axis=0) * np.linalg.norm(weighted, axis=0)
                              / np.maximum(np.abs(products), np.finfo(np.float64).tiny)))
        if spread > self._spread:
            self._spread = 2.0 * spread   # its next vectors differ a little
            if not np.all(estimates <= self._limits(self._values, values, estimates)):
                return None
        quotients = values + np.sum((self.basis[self.size:self.size + self.block] @ weighted) * tails, axis=0) / products
        return quotients, self._purify(vectors, values, tails)

    def _vectors(self, coefficients):
        coefficient_rows = np.ascontiguousarray(coefficients.T)
        vectors = np.empty((self.n_unknowns, coefficient_rows.shape[0]),
                           dtype=np.result_type(self.basis.dtype, coefficient_rows.dtype))
        for start, stop in _column_chunks(self.n_unknowns, self.size):
            vectors[start:stop] = (coefficient_rows @ self.basis[:self.size, start:stop]).T
        return vectors


def _gram(rows, weighted):
    """x_i^H M x_j of the rows x_i and their M products."""
    product = np.conj(rows) @ weighted.T
    return 0.5 * (product + np.conj(product.T))
