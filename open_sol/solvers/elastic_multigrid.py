"""Algebraic multigrid for assembled 3D elasticity, and ElasticMultigridSolver, the static solver of a solid on
tetrahedra without a factorisation: the CG of pcg.PCGSolver on the 3 x 3 node-block stiffness, preconditioned by one
V-cycle of smoothed aggregation on the six rigid motions of every aggregate (P2 elements: first the exact inclusion of
the P1 space). Real symmetric positive definite operators only; float64. The hierarchy is built on the host; gpu
backend: its levels are cycled on the device. numpy only at module level, scipy inside functions."""
import math
import time

import numpy as np

from .step_times import SET_UP, timed

SMOOTHER_DEGREE = 3            # Chebyshev degree of the block-Jacobi smoother before and after each coarse correction
SMOOTHER_RANGE = 10.0          # the smoother damps [largest / range, largest] of the spectrum of D^-1 A
EIGENVALUE_STEPS = 12          # Lanczos steps of the largest eigenvalue of D^-1 A per level
EIGENVALUE_MARGIN = 1.1        # on that estimate (Ritz value + its residual bound)
# strength of a node pair ||A_ij|| / sqrt(||A_ii|| ||A_jj||) (Frobenius) on the finest aggregated level, halved per
# level: the ~14 neighbours of a tetrahedron node each carry about 1 / 14 of its diagonal, so the 0.08 usual for
# scalar problems would cut most links of a uniform mesh
STRENGTH = 0.02
MAX_LEVELS = 12
COARSEST_DOFS = 600            # coarsening stops here: dense inverse
DENSE_LIMIT_DOFS = 3000        # a stalled coarsening still ends in a dense inverse up to here, else it only smooths
STALL_RATIO = 0.6              # aggregates / nodes above which another level does not pay
MODE_CUTOFF = 1e-10            # eigenvalue ratio of an aggregate's Gram matrix below which a rigid motion is dropped
SINGULAR_RATIO = 1e-14         # eigenvalue ratio of the scaled coarsest matrix that counts as a free rigid motion
AUTO_MAX_ITERATIONS = 1000     # iteration limit of max_iterations = 0 (the Jacobi rule of pcg allows >= 5000)
ENERGY_TOLERANCE_FACTOR = 100.0   # the energy-norm error may be this x the residual tolerance (ElasticMultigridSolver)
MAX_RESTARTS = 5
STALL_GAIN = 0.5               # a restart that does not lower the errors to this share has reached round-off
KERNEL_MIN_BLOCKS = 20_000     # below this block count the serial scipy / numpy forms run, not the numba loops
_CHUNK = 1 << 17               # rows of a batched block product at a time (bounds its temporary)

# what other parts of the program ask of a direct solver's factor and this solver has not
_DIRECT_ONLY = ('factorize', 'factorize_host_operator', 'factorize_device_values', 'factorize_host', 'factorize_pencil',
                'factorize_device_csr', 'factorize_values', 'pencil')
_REFUSAL = ('the iterative solver (pcg, multigrid) solves the linear static problem of a real, positive definite '
            'stiffness only: this step needs a factorisation. Assign Automatic or a sparse_direct solver')


# ---- block sparse helpers ----
def _block_rows(matrix) -> np.ndarray:
    return np.repeat(np.arange(matrix.indptr.size - 1, dtype=np.int64), np.diff(matrix.indptr))


def _diagonal_positions(matrix) -> np.ndarray:
    """Position of the diagonal block of every block row (ValueError when one is missing)."""
    n_rows = matrix.indptr.size - 1
    rows = _block_rows(matrix)
    stored = np.flatnonzero(rows == matrix.indices)
    if stored.size != n_rows:
        raise ValueError(f'elastic multigrid: {n_rows - stored.size} node(s) without a diagonal stiffness block')
    return stored


def _fill_dead_diagonal(matrix, live) -> None:
    """The diagonal of the dofs that are not live (rows and columns 0) set to the mean live diagonal of their block."""
    size = live.shape[1]
    nodes = np.flatnonzero(~live.all(axis=1))
    if not nodes.size:
        return
    positions = _diagonal_positions(matrix)[nodes]
    entries = np.arange(size)
    diagonal = matrix.data[positions[:, None], entries, entries]
    kept = live[nodes]
    count = kept.sum(axis=1)
    mean = np.where(count > 0, (diagonal * kept).sum(axis=1) / np.maximum(count, 1), 1.0)
    matrix.data[positions[:, None], entries, entries] = np.where(kept, diagonal, mean[:, None])


def node_block_operator(matrix, nodes, free):
    """BSR (3 x 3 blocks) of the host CSR stiffness `matrix` (dof 3 node + component) on the ascending `nodes`, their
    free components free (len(nodes), 3): held rows and columns are 0 with the mean live diagonal of their node, so a
    right-hand side that is 0 there gives 0 there."""
    if np.iscomplexobj(matrix.data):
        raise ValueError(f'elastic multigrid: complex stiffness; {_REFUSAL}')
    n_nodes = matrix.shape[0] // 3
    blocks = matrix.tocsr().tobsr((3, 3))   # new arrays: the caller's stiffness stays as it is
    if nodes.size < n_nodes:
        from scipy.sparse import bsr_matrix
        position = np.full(n_nodes, -1, dtype=np.int64)
        position[nodes] = np.arange(nodes.size)
        rows = _block_rows(blocks)
        kept = np.flatnonzero((position[rows] >= 0) & (position[blocks.indices] >= 0))
        indptr = np.zeros(nodes.size + 1, dtype=np.int64)
        np.cumsum(np.bincount(position[rows[kept]], minlength=nodes.size), out=indptr[1:])
        blocks = bsr_matrix((blocks.data[kept], position[blocks.indices[kept]], indptr),
                            shape=(3 * nodes.size, 3 * nodes.size))
    held = ~np.asarray(free, dtype=bool)
    if held.any():
        partly = held.any(axis=1)
        rows = _block_rows(blocks)
        touched = np.flatnonzero(partly[rows] | partly[blocks.indices])
        cut = held[rows[touched]][:, :, None] | held[blocks.indices[touched]][:, None, :]
        blocks.data[touched] = np.where(cut, 0.0, blocks.data[touched])
        _fill_dead_diagonal(blocks, ~held)
    return blocks


def _scaled_rows(left, rows, data) -> np.ndarray:
    """left[rows[k]] @ data[k] for every block k, in chunks."""
    out = np.empty((rows.size, left.shape[1], data.shape[2]))
    for start in range(0, rows.size, _CHUNK):
        part = slice(start, start + _CHUNK)
        np.matmul(left[rows[part]], data[part], out=out[part])
    return out


def _inverse_diagonal_blocks(matrix) -> np.ndarray:
    blocks = matrix.data[_diagonal_positions(matrix)]
    try:
        np.linalg.cholesky(blocks)
    except np.linalg.LinAlgError:
        raise ValueError(f'elastic multigrid: a node has a stiffness block that is not positive definite; {_REFUSAL}'
                         ) from None
    return np.linalg.inv(blocks)


# ---- host kernels: y += sign A x and the smoother steps on node blocks ----
def _product_host(indptr, indices, data, x, y, sign):
    """y += sign A x of a block CSR (data (k, R, C))."""
    rows, columns = data.shape[1:]
    product = np.zeros_like(y)
    try:
        from scipy.sparse._sparsetools import bsr_matvec
    except ImportError:
        from scipy.sparse import bsr_matrix
        product[...] = bsr_matrix((data, indices, indptr), shape=(y.size, x.size)) @ x
    else:
        bsr_matvec(indptr.size - 1, x.size // columns, rows, columns, indptr, indices, data.ravel(), x, product)
    y += sign * product


def _product_numba(rows, columns):
    """numba form of _product_host for one block shape (closure constants: unrolled inner loops)."""
    def factory(numba):
        @numba.njit(parallel=True, cache=True)
        def product(indptr, indices, data, x, y, sign):
            for prange_row in numba.prange(indptr.size - 1):
                row = np.int64(prange_row)
                for k in range(indptr[row], indptr[row + 1]):
                    start = indices[k] * columns
                    for i in range(rows):
                        total = 0.0
                        for j in range(columns):
                            total += data[k, i, j] * x[start + j]
                        y[row * rows + i] += sign * total
        return product
    return factory


def _start_host(inverse, residual, direction, solution, scale):
    """direction = scale D^-1 residual; solution += direction."""
    size = inverse.shape[1]
    direction[...] = np.einsum('nij,nj->ni', inverse, residual.reshape(-1, size)).reshape(-1)
    direction *= scale
    solution += direction


def _start_numba(size):
    def factory(numba):
        @numba.njit(parallel=True, cache=True)
        def start(inverse, residual, direction, solution, scale):
            for prange_row in numba.prange(inverse.shape[0]):
                first = np.int64(prange_row) * size
                for i in range(size):
                    total = 0.0
                    for j in range(size):
                        total += inverse[prange_row, i, j] * residual[first + j]
                    direction[first + i] = scale * total
                    solution[first + i] += scale * total
        return start
    return factory


def _step_host(indptr, indices, data, inverse, direction, residual, solution, following, keep, scale):
    """residual -= A direction; following = keep direction + scale D^-1 residual; solution += following."""
    _product_host(indptr, indices, data, direction, residual, -1.0)
    _start_host(inverse, residual, following, np.zeros_like(following), scale)
    following += keep * direction
    solution += following


def _step_numba(size):
    def factory(numba):
        @numba.njit(parallel=True, cache=True)
        def step(indptr, indices, data, inverse, direction, residual, solution, following, keep, scale):
            for prange_row in numba.prange(inverse.shape[0]):
                row = np.int64(prange_row)
                first = row * size
                for k in range(indptr[row], indptr[row + 1]):
                    start = indices[k] * size
                    for i in range(size):
                        total = 0.0
                        for j in range(size):
                            total += data[k, i, j] * direction[start + j]
                        residual[first + i] -= total
                for i in range(size):
                    total = 0.0
                    for j in range(size):
                        total += inverse[row, i, j] * residual[first + j]
                    value = keep * direction[first + i] + scale * total
                    following[first + i] = value
                    solution[first + i] += value
        return step
    return factory


def _kernel(kind, shape, blocks):
    """The host form of 'product' / 'start' / 'step' for one block shape: numba from KERNEL_MIN_BLOCKS blocks on."""
    from ..core.kernels import host_twin
    cpu, numba = {'product': (_product_host, _product_numba), 'start': (_start_host, _start_numba),
                  'step': (_step_host, _step_numba)}[kind]
    twin = host_twin(f"elastic_multigrid.{kind}_{'x'.join(map(str, shape))}", cpu, numba(*shape))
    return twin if blocks >= KERNEL_MIN_BLOCKS else twin.cpu


class _HostProduct:
    """add(x, y, sign): y += sign A x of one host BSR matrix."""

    def __init__(self, matrix):
        self.matrix = matrix
        self.nbytes = matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
        self._product = _kernel('product', matrix.blocksize, matrix.indices.size)

    def add(self, x, y, sign=1.0):
        matrix = self.matrix
        self._product(matrix.indptr, matrix.indices, matrix.data, x, y, sign)


class _DeviceProduct:
    """add(x, y, sign): y += sign A x of a host sparse matrix uploaded as CSR."""

    def __init__(self, matrix):
        from cupyx.scipy.sparse import csr_matrix
        from .pcg import DeviceCsrProduct
        device = csr_matrix(matrix.tocsr())
        self.nbytes = device.data.nbytes + device.indices.nbytes + device.indptr.nbytes
        self._product = DeviceCsrProduct(device)

    def add(self, x, y, sign=1.0):
        product = self._product(x)
        if sign < 0.0:
            y -= product
        else:
            y += product


# ---- smoother ----
def _largest_eigenvalue(matrix, inverse, bound) -> float:
    """Upper estimate of the largest eigenvalue of D^-1 A: Lanczos through EIGENVALUE_STEPS CG coefficients, the largest
    Ritz value plus its residual bound, x EIGENVALUE_MARGIN, at most `bound` (0: none known)."""
    n_unknowns = matrix.shape[0]
    product = _HostProduct(matrix)
    start = _kernel('start', (inverse.shape[1],), inverse.shape[0])
    residual = np.random.default_rng(1).standard_normal(n_unknowns)
    scaled, sink = np.empty(n_unknowns), np.zeros(n_unknowns)
    start(inverse, residual, scaled, sink, 1.0)
    direction = scaled.copy()
    rho = first = float(residual @ scaled)
    diagonal, off_diagonal, previous_step, previous_ratio = [], [], None, 0.0
    for _ in range(min(EIGENVALUE_STEPS, n_unknowns)):
        applied = np.zeros(n_unknowns)
        product.add(direction, applied)
        curvature = float(direction @ applied)
        if not curvature > 0.0:
            raise ValueError(f'elastic multigrid: the stiffness is not positive definite; {_REFUSAL}')
        step = rho / curvature
        diagonal.append(1.0 / step + (previous_ratio / previous_step if previous_step else 0.0))
        residual -= step * applied
        start(inverse, residual, scaled, sink, 1.0)
        following = float(residual @ scaled)
        ratio = following / rho
        off_diagonal.append(math.sqrt(max(ratio, 0.0)) / step)
        if following <= 1e-24 * first:
            break
        direction *= ratio
        direction += scaled
        rho, previous_step, previous_ratio = following, step, ratio
    tridiagonal = np.diag(diagonal) + np.diag(off_diagonal[:-1], 1) + np.diag(off_diagonal[:-1], -1)
    values, vectors = np.linalg.eigh(tridiagonal)
    largest = EIGENVALUE_MARGIN * (float(values[-1]) + off_diagonal[-1] * abs(float(vectors[-1, -1])))
    return min(largest, bound) if bound else largest


def _chebyshev_steps(largest) -> tuple:
    """(scale of the first direction, ((keep, scale) of the later ones)) of the Chebyshev iteration of SMOOTHER_DEGREE
    on [largest / SMOOTHER_RANGE, largest]."""
    smallest = largest / SMOOTHER_RANGE
    centre, half = 0.5 * (largest + smallest), 0.5 * (largest - smallest)
    ratio = centre / half
    rho, steps = 1.0 / ratio, []
    for _ in range(SMOOTHER_DEGREE - 1):
        following = 1.0 / (2.0 * ratio - rho)
        steps.append((following * rho, 2.0 * following / half))
        rho = following
    return 1.0 / centre, tuple(steps)


# ---- levels of the V-cycle ----
class _HostLevel:
    """One level on the host: the operator, its smoother, the prolongation to it from the next level (None: none) and
    the vectors solution / residual / direction."""

    def __init__(self, product, matrix, inverse, largest, prolongation):
        self.product = product
        self.inverse = inverse
        self.largest = largest
        self.first, self.steps = _chebyshev_steps(largest)
        self.prolong = None if prolongation is None else _HostProduct(prolongation)
        self.restrict_product = None if prolongation is None else _HostProduct(prolongation.T.tobsr(
            (prolongation.blocksize[1], prolongation.blocksize[0])))
        blocks = matrix.indices.size
        self._start = _kernel('start', (inverse.shape[1],), blocks)
        self._step = _kernel('step', (inverse.shape[1],), blocks)
        self.residual, self.direction, self.following = (np.zeros(matrix.shape[0]) for _ in range(3))

    @property
    def nbytes(self) -> int:
        """Bytes beside the operator."""
        parts = [self.inverse.nbytes, 3 * self.residual.nbytes]
        if self.prolong is not None:
            parts += [self.prolong.nbytes, self.restrict_product.nbytes]
        return sum(parts)

    def smooth(self, solution, update_residual):
        """solution += the Chebyshev correction of the level's residual (update_residual: kept up to date)."""
        matrix = self.product.matrix
        self._start(self.inverse, self.residual, self.direction, solution, self.first)
        for keep, scale in self.steps:
            self._step(matrix.indptr, matrix.indices, matrix.data, self.inverse, self.direction, self.residual,
                       solution, self.following, keep, scale)
            self.direction, self.following = self.following, self.direction
        if update_residual:
            self.product.add(self.direction, self.residual, -1.0)

    def restrict(self, out):
        out.fill(0.0)
        self.restrict_product.add(self.residual, out)

    def correct(self, coarse, solution):
        """solution += P coarse, the residual updated."""
        self.direction.fill(0.0)
        self.prolong.add(coarse, self.direction)
        solution += self.direction
        self.product.add(self.direction, self.residual, -1.0)


class _DeviceLevel:
    """_HostLevel on the gpu (cupy vectors, CSR products): the same arithmetic step by step."""

    def __init__(self, product, matrix, inverse, largest, prolongation):
        import cupy as cp
        from scipy.sparse import bsr_matrix
        self.product = product
        self.largest = largest
        self.first, self.steps = _chebyshev_steps(largest)
        rows = np.arange(inverse.shape[0] + 1)
        self.inverse = _DeviceProduct(bsr_matrix((inverse, rows[:-1], rows), shape=matrix.shape))
        self.prolong = None if prolongation is None else _DeviceProduct(prolongation)
        self.restrict_product = None if prolongation is None else _DeviceProduct(prolongation.T)
        self.residual, self.direction, self.scaled = (cp.zeros(matrix.shape[0]) for _ in range(3))

    @property
    def nbytes(self) -> int:
        parts = [self.inverse.nbytes, 3 * self.residual.nbytes]
        if self.prolong is not None:
            parts += [self.prolong.nbytes, self.restrict_product.nbytes]
        return sum(parts)

    def smooth(self, solution, update_residual):
        for keep, scale in ((0.0, self.first), *self.steps):
            if keep:
                self.product.add(self.direction, self.residual, -1.0)
            self.scaled.fill(0.0)
            self.inverse.add(self.residual, self.scaled)
            self.direction *= keep
            self.scaled *= scale
            self.direction += self.scaled
            solution += self.direction
        if update_residual:
            self.product.add(self.direction, self.residual, -1.0)

    restrict = _HostLevel.restrict
    correct = _HostLevel.correct


# ---- coarsening ----
def _node_aggregates(matrix, strength) -> tuple:
    """(aggregate per node (-1: no strong neighbour), count) of a BSR matrix by the scalar aggregation of multigrid on
    the Frobenius norms of the node blocks."""
    from .multigrid import STRENGTH_THRESHOLD, aggregate_strong_links
    norms = np.sqrt(np.einsum('kij,kij->k', matrix.data, matrix.data))
    links = -norms * (STRENGTH_THRESHOLD / strength)   # its links are negative couplings above STRENGTH_THRESHOLD
    diagonal = _diagonal_positions(matrix)
    links[diagonal] = norms[diagonal]
    return aggregate_strong_links(matrix.indptr, matrix.indices, links, matrix.indptr.size - 1)


class _RigidModes:
    """The six rigid motions on the nodes of one level: node i moves by modes[i] (its dofs, 6) times (translation of its
    centre, lengths[i] x rotation)."""

    def __init__(self, modes, centres, lengths):
        self.modes, self.centres, self.lengths = modes, centres, lengths

    @classmethod
    def of_points(cls, points, free):
        """Nodes with three displacements (0 where not free)."""
        modes = np.zeros((points.shape[0], 3, 6))
        modes[:, np.arange(3), np.arange(3)] = free
        extent = float(np.ptp(points, axis=0).max())
        spacing = (extent or 1.0) / max(points.shape[0], 1) ** (1.0 / 3.0)
        return cls(modes, points, np.full(points.shape[0], spacing))

    def tentative(self, aggregate, count) -> tuple:
        """(T, the _RigidModes of the aggregates): T reproduces the rigid motions of every aggregate, T^T T = 1 per
        aggregate; a motion its members cannot tell apart (a single node, a line of nodes, held components) gets a zero
        column. From the eigenvectors of the 6 x 6 Gram matrices, so no loop over aggregates."""
        from scipy.sparse import bsr_matrix
        members = np.flatnonzero(aggregate >= 0)
        owner = aggregate[members]
        sizes = np.bincount(owner, minlength=count)
        centres = np.stack([np.bincount(owner, weights=self.centres[members, axis], minlength=count)
                            for axis in range(3)], axis=1) / sizes[:, None]
        offsets = self.centres[members] - centres[owner]
        lengths = np.sqrt(np.bincount(owner, weights=(offsets ** 2).sum(axis=1) + self.lengths[members] ** 2,
                                      minlength=count) / sizes)
        # the members' motions about the centre of the aggregate: a rotation w moves the centre of member i by
        # w x offset, i.e. a displacement row m picks up offset x m
        own = self.modes[members]
        moved = own.copy()
        moved[:, :, 3:] *= (self.lengths[members] / lengths[owner])[:, None, None]
        moved[:, :, 3:] += np.cross((offsets / lengths[owner][:, None])[:, None, :], own[:, :, :3])
        gram = np.empty((count, 6, 6))
        for a in range(6):
            for b in range(a, 6):
                gram[:, a, b] = gram[:, b, a] = np.bincount(
                    owner, weights=np.einsum('ki,ki->k', moved[:, :, a], moved[:, :, b]), minlength=count)
        values, vectors = np.linalg.eigh(gram)
        kept = values > MODE_CUTOFF * values[:, -1:]
        root = np.sqrt(np.where(kept, values, 1.0))
        orthonormal = np.where(kept[:, None, :], vectors / root[:, None, :], 0.0)
        data = np.empty((members.size, own.shape[1], 6))
        for start in range(0, members.size, _CHUNK):
            part = slice(start, start + _CHUNK)
            np.matmul(moved[part], orthonormal[owner[part]], out=data[part])
        indptr = np.concatenate(([0], np.cumsum(aggregate >= 0)))
        tentative = bsr_matrix((data, owner, indptr), shape=(aggregate.size * own.shape[1], 6 * count))
        coarse = np.where(kept, root, 0.0)[:, :, None] * vectors.transpose(0, 2, 1)
        return tentative, _RigidModes(coarse, centres, lengths)

    @property
    def live(self) -> np.ndarray:
        """Bool (nodes, dofs): dofs that carry some motion."""
        return np.any(self.modes != 0.0, axis=2)


def _smoothed(matrix, inverse, largest, tentative):
    """P = (1 - omega D^-1 A) T with omega = 4 / (3 largest)."""
    applied = matrix @ tentative
    applied.data = _scaled_rows(inverse, _block_rows(applied), applied.data)
    applied.data *= 4.0 / (3.0 * largest)
    return (tentative - applied).tobsr(tentative.blocksize)


def _galerkin(matrix, prolongation, live):
    """P^T A P with the dofs P does not reach given a diagonal."""
    shape = (prolongation.blocksize[1], prolongation.blocksize[0])
    coarse = (prolongation.T.tobsr(shape) @ (matrix @ prolongation)).tobsr((shape[0], shape[0]))
    _fill_dead_diagonal(coarse, live)
    return coarse


def _dense_inverse(matrix) -> np.ndarray:
    """Inverse of the symmetrically scaled coarsest matrix by its eigenvectors; ValueError on a free rigid motion."""
    dense = matrix.toarray()
    dense = 0.5 * (dense + dense.T)
    scale = 1.0 / np.sqrt(np.diag(dense))
    values, vectors = np.linalg.eigh(scale[:, None] * dense * scale)
    if not values[0] > SINGULAR_RATIO * values[-1]:
        raise ValueError(f'elastic multigrid: the stiffness is singular or indefinite (eigenvalue ratio '
                         f'{values[0] / values[-1]:.2g} on the coarsest level): a part of the solid can still move '
                         'as a rigid body. Hold it, or tie it to the rest')
    vectors *= scale[:, None]
    return (vectors / values) @ vectors.T


class ElasticMultigrid:
    """The hierarchy of one operator (setup) and its V-cycle, a symmetric positive definite preconditioner
    (precondition(residual, out)); apply(vector, out) is the product with the operator itself."""

    def __init__(self, backend='cpu'):
        self.backend = backend
        self.levels = []
        self.coarsest = None        # dense inverse, or None: the last level only smooths
        self.level_dofs = ()
        self.operator_complexity = 0.0
        self.nbytes = 0

    def setup(self, operator, points, free, inclusion=None, eigenvalue_bound=0.0) -> None:
        """Build the levels of a node_block_operator at points (nodes, 3) with free components (nodes, 3). inclusion
        (P (BSR, 3 x 3 blocks), coarse points, coarse free): the first coarse space, given (P1 in P2); eigenvalue_bound:
        a bound of the largest eigenvalue of D^-1 operator (elements: their node count), 0 = none."""
        product_type, level_type = ((_HostProduct, _HostLevel) if self.backend == 'cpu'
                                    else (_DeviceProduct, _DeviceLevel))
        self.levels, self.coarsest = [], None
        dofs, entries = [], []
        matrix, live, bound = operator, np.asarray(free, dtype=bool), float(eigenvalue_bound)
        rigid = None if inclusion is not None else _RigidModes.of_points(points, live)
        strength = STRENGTH
        self._product = product_type(operator)
        while True:
            product = self._product if not dofs else None
            dofs.append(matrix.shape[0])
            entries.append(matrix.data.size)
            if (inclusion is None and matrix.shape[0] <= COARSEST_DOFS) or len(dofs) == MAX_LEVELS:
                break
            inverse = _inverse_diagonal_blocks(matrix)
            largest = _largest_eigenvalue(matrix, inverse, bound)
            if inclusion is not None:
                prolongation, points, live = inclusion
                live = np.asarray(live, dtype=bool)
                following, inclusion = _RigidModes.of_points(points, live), None
            else:
                aggregate, count = _node_aggregates(matrix, strength)
                if count == 0 or count > STALL_RATIO * aggregate.size:
                    break
                strength *= 0.5
                tentative, following = rigid.tentative(aggregate, count)
                prolongation = _smoothed(matrix, inverse, largest, tentative)
                live = following.live
            coarse = _galerkin(matrix, prolongation, live)
            product = product if product is not None else product_type(matrix)
            self.levels.append(level_type(product, matrix, inverse, largest, prolongation))
            matrix, rigid, bound = coarse, following, 0.0
        product = self._product if len(dofs) == 1 else None
        self._finish(matrix, product, bound, product_type, level_type)
        self.level_dofs = tuple(dofs)
        self.operator_complexity = sum(entries) / entries[0]
        self.nbytes = self._product.nbytes + sum(level.nbytes for level in self.levels) + sum(
            level.product.nbytes for level in self.levels if level.product is not self._product)
        if self.coarsest is not None:
            self.nbytes += self.coarsest.nbytes
        from ..core.backend import array_module
        xp = array_module(self.backend)
        self._corrections = [xp.zeros(size) for size in dofs[1:]]   # one coarse vector per level that has a coarser one

    def _finish(self, matrix, product, bound, product_type, level_type) -> None:
        """The last level: the dense inverse, or above DENSE_LIMIT_DOFS a level that only smooths."""
        if matrix.shape[0] <= DENSE_LIMIT_DOFS:
            inverse = _dense_inverse(matrix)
            if self.backend != 'cpu':
                import cupy as cp
                inverse = cp.asarray(inverse)
            self.coarsest = inverse
            return
        inverse = _inverse_diagonal_blocks(matrix)
        product = product if product is not None else product_type(matrix)
        self.levels.append(level_type(product, matrix, inverse, _largest_eigenvalue(matrix, inverse, bound), None))

    def apply(self, vector, out):
        out.fill(0.0)
        self._product.add(vector, out)

    def precondition(self, residual, out):
        """out = one V-cycle on residual (kept)."""
        if not self.levels:
            out[...] = self.coarsest @ residual
            return
        self.levels[0].residual[...] = residual
        self._cycle(0, out)

    def _cycle(self, index, solution):
        level = self.levels[index]
        solution.fill(0.0)
        level.smooth(solution, update_residual=True)
        if level.prolong is None:   # the last level of a stalled coarsening: a second, symmetric smoothing
            level.smooth(solution, update_residual=False)
            return
        if index + 1 < len(self.levels):
            following = self.levels[index + 1]
            level.restrict(following.residual)
            correction = self._corrections[index]
            self._cycle(index + 1, correction)
        else:
            coarse_residual = self._corrections[index]
            level.restrict(coarse_residual)
            correction = self.coarsest @ coarse_residual
        level.correct(correction, solution)
        level.smooth(solution, update_residual=False)


# a priori counts of an aggregated tetrahedron mesh (guesses from the neighbour numbers of a uniform one, no run behind
# them): neighbours of a P1 node with itself, nodes per aggregate, blocks per row of P and of a coarse operator
_P1_ROW_BLOCKS, _AGGREGATE_NODES, _PROLONGATION_BLOCKS, _COARSE_ROW_BLOCKS = 15.0, 20.0, 5.0, 35.0
_BLOCK_BYTES = 9 * 8 + 4               # one 3 x 3 block of a BSR matrix
_CSR_GROWTH = 1.4                      # device: the levels as CSR, 12 B per entry


def hierarchy_counts(nodes, blocks, vertex_nodes=0.0) -> tuple:
    """(stored values of the operators of every level, those of the prolongations, the levels) for `nodes` nodes with
    `blocks` 3 x 3 blocks; vertex_nodes: the P1 nodes of a P2 operator (0: a P1 operator)."""
    operators, prolongations, levels = 9.0 * blocks, 0.0, 1
    if vertex_nodes:
        prolongations += 9.0 * 2.0 * nodes
        nodes, levels = float(vertex_nodes), levels + 1
        operators += 9.0 * _P1_ROW_BLOCKS * nodes
    size = 3
    while size * nodes > COARSEST_DOFS and levels < MAX_LEVELS:
        prolongations += size * 6.0 * _PROLONGATION_BLOCKS * nodes
        nodes, size, levels = nodes / _AGGREGATE_NODES, 6, levels + 1
        operators += 36.0 * min(_COARSE_ROW_BLOCKS, nodes) * nodes
    return operators, prolongations, levels


def memory_bytes(nodes, blocks, vertex_nodes=0.0, on_gpu=False) -> tuple:
    """(block operator, hierarchy beside it, vectors of the cycle and of CG, host temporaries of the setup) in bytes
    (hierarchy_counts: a guess)."""
    operators, prolongations, _ = hierarchy_counts(nodes, blocks, vertex_nodes)
    growth = _CSR_GROWTH if on_gpu else 1.0
    fine = _BLOCK_BYTES * blocks
    hierarchy = 8.5 * (operators - 9.0 * blocks + 2.0 * prolongations) + 9 * 8 * nodes + 8.0 * COARSEST_DOFS ** 2
    vectors = 8.0 * 3 * nodes * (3 * 1.2 + 6)
    temporaries = fine + 8.5 * 2.0 * prolongations + (fine + hierarchy if on_gpu else 0.0)
    return int(growth * fine), int(growth * hierarchy), int(vectors), int(temporaries)


def cycle_ops(unknowns, blocks, vertex_nodes=0.0) -> tuple:
    """(ops of one V-cycle, ops of one setup) for the run-time recipe of pcg (guesses, as hierarchy_counts)."""
    from ..core import time_estimate as te
    operators, prolongations, levels = hierarchy_counts(unknowns / 3.0, blocks, vertex_nodes)
    cycle = ((2.0 * SMOOTHER_DEGREE, te.Spmv(1.1 * unknowns, operators)), (2.0, te.Spmv(unknowns, prolongations)),
             (2.0 * SMOOTHER_DEGREE, te.elementwise(1.1 * unknowns, 6, 3, 8)))
    # block matrix, norms and aggregation, inverse blocks, EIGENVALUE_STEPS products, the Galerkin products (about one
    # pass over the entries per block of a row of P, twice)
    setup = (te.HostStream(8.5 * operators * (12.0 + EIGENVALUE_STEPS + 2.0 * _PROLONGATION_BLOCKS)),
             te.PythonCalls(150.0 * levels))
    return cycle, setup


class ElasticMultigridSolver:
    """The 'linear' solver of a solid on tetrahedra over a pcg runtime with the multigrid preconditioner: setup of the
    hierarchy per assembled stiffness, CG solves checked on the true residual and on the estimated energy-norm error.
    Stands where the direct runtime and its DiffusionDirectSolver stand in ElasticFEMSystem3D; what only a factorisation
    can do raises."""

    iterative = True
    back_end = 'elastic_multigrid'
    cudss_device_bytes = 0
    last_converged = True      # a solve that does not converge raises
    last_warning = None
    n_unconverged = 0

    def __init__(self, pcg):
        from .pcg import PCGSolver
        if not isinstance(pcg, PCGSolver):
            raise TypeError(f'ElasticMultigridSolver needs a pcg solver, got {type(pcg).__name__}')
        if pcg.preconditioner != 'multigrid' or pcg.precision != 'double':
            raise ValueError("a solid on a tetrahedron mesh takes a pcg solver with preconditioner 'multigrid' and "
                             f"precision 'double' (got '{pcg.preconditioner}', '{pcg.precision}'), or a direct solver")
        self.pcg = pcg
        self.flow_step = pcg.flow_step
        self.backend = pcg.backend
        self.hierarchy = None
        self.last_iters = 0
        self.last_residual = self.last_energy_error = float('nan')
        self.last_factor_seconds = 0.0
        self.n_solves = self.n_setups = 0
        self.total_setup_seconds = 0.0
        if getattr(pcg, 'automatic_limit', False):
            pcg.max_iterations = AUTO_MAX_ITERATIONS
        pcg.preconditioner_counters = self._hierarchy_counters

    @property
    def label(self):
        return self.pcg.label

    @label.setter
    def label(self, label):
        self.pcg.label = label

    @property
    def n_factorizations(self) -> int:
        return self.pcg.n_factorizations

    @property
    def host_bytes(self) -> int:
        return 0 if self.hierarchy is None or self.backend != 'cpu' else self.hierarchy.nbytes

    @property
    def positive_definite(self) -> bool:
        return True

    @positive_definite.setter
    def positive_definite(self, value):
        if not value:
            raise ValueError(f'{self.label()}: {_REFUSAL}')

    def __getattr__(self, name):
        if name in _DIRECT_ONLY:
            raise ValueError(f'{self.label()}: {_REFUSAL}')
        raise AttributeError(f'{type(self).__name__} has no attribute {name!r}')

    def hint_unknowns(self, n_unknowns) -> None:
        """A direct runtime picks its back end by the size; nothing to pick here."""

    @timed(SET_UP, sync=True)
    def setup(self, operator, points, free, inclusion=None, eigenvalue_bound=0.0) -> None:
        """Hierarchy and CG binding of a new operator (ElasticMultigrid.setup)."""
        started = time.perf_counter()
        self.release_factor()
        hierarchy = ElasticMultigrid(self.backend)
        try:
            hierarchy.setup(operator, points, free, inclusion, eigenvalue_bound)
        except ValueError as error:
            raise ValueError(f'{self.label()}: {error}') from None
        self.hierarchy = hierarchy
        self.pcg.factorize(hierarchy.apply, hierarchy.precondition, n_unknowns=operator.shape[0])
        self.last_factor_seconds = time.perf_counter() - started
        self.total_setup_seconds += self.last_factor_seconds
        self.pcg.total_factorize_seconds += self.last_factor_seconds   # the binding alone is not the setup
        self.n_setups += 1

    def solve(self, rhs, solution, reference='rhs') -> bool:
        """CG from `solution` until |b - A x| <= tolerance |b| holds for the residual computed anew from x, and the
        energy-norm error sqrt(r . V r / (x . b)) (V: the V-cycle, for A^-1) is at most ENERGY_TOLERANCE_FACTOR x
        tolerance: on slender parts a small residual alone still allows a wrong deflection. RuntimeError otherwise."""
        if self.hierarchy is None:
            raise RuntimeError(f'{self.label()}: setup before solve')
        if reference != 'rhs':
            raise ValueError(f'{self.label()}: the elastic multigrid solver stops relative to the loads only')
        pcg, tolerance = self.pcg, self.pcg.tolerance
        energy_limit = ENERGY_TOLERANCE_FACTOR * tolerance
        target, previous, iterations = tolerance, math.inf, 0
        try:
            for _ in range(MAX_RESTARTS + 1):
                pcg.tolerance = target
                converged = pcg.solve(rhs, solution, 'rhs')
                iterations += pcg.last_iters
                self.last_iters = iterations
                if not converged:
                    self.last_residual = pcg.last_residual
                    raise RuntimeError(self._failure(pcg.last_warning))
                residual, energy = self._errors(rhs, solution)
                self.last_residual, self.last_energy_error = residual, energy
                if residual <= tolerance and energy <= energy_limit:
                    self.n_solves += 1
                    return True
                excess = max(residual / tolerance, energy / energy_limit)
                if not excess < STALL_GAIN * previous:
                    break
                previous = excess
                if energy > energy_limit:   # both errors fall together: ask for the residual that brings it down
                    target = max(min(tolerance, residual * max(0.3 * energy_limit / energy, 1e-3)), 1e-15)
        finally:
            pcg.tolerance = tolerance
        raise RuntimeError(self._failure(
            f'{self.label()}: CG reached the round-off of this stiffness after {iterations} iterations (relative '
            f'residual {self.last_residual:.2e}, tolerance {tolerance:.1e}; relative energy error '
            f'{self.last_energy_error:.2e}, limit {energy_limit:.1e}): loosen the tolerance'))

    def _errors(self, rhs, solution) -> tuple:
        """(|b - A x| / |b|, sqrt(r . V r / (x . b))) of a solution."""
        from ..core.backend import array_module
        xp = array_module(self.backend)
        norm = float(xp.linalg.norm(rhs))
        if norm == 0.0:
            return 0.0, 0.0
        residual, corrected = xp.empty_like(rhs), xp.empty_like(rhs)
        self.hierarchy.apply(solution, residual)
        xp.subtract(rhs, residual, out=residual)
        self.hierarchy.precondition(residual, corrected)
        energy = float(xp.dot(solution, rhs))
        error = max(float(xp.dot(residual, corrected)), 0.0)
        relative = math.sqrt(error / energy) if energy > 0.0 else (0.0 if error == 0.0 else math.inf)
        return float(xp.linalg.norm(residual)) / norm, relative

    def _failure(self, text) -> str:
        return (f'{text}. The multigrid slows down for a nearly incompressible material (Poisson ratio near 0.5), very '
                'flat tetrahedra and very thin parts: improve the mesh there, or use a direct solver')

    def release_factor(self) -> None:
        """Drop the hierarchy; the next solve needs a setup."""
        self.hierarchy = None
        self.pcg.release_operator()

    def detach_factor(self):
        """No factor to hand over: released, None."""
        self.release_factor()
        return None

    def summary(self) -> str:
        """'multigrid ... levels ..., CG ... iterations' of the last setup and solve."""
        if self.hierarchy is None:
            return 'nothing solved'
        sizes = ' / '.join(f'{size:,}' for size in self.hierarchy.level_dofs)
        where = 'host' if self.backend == 'cpu' else 'device'
        return (f'multigrid of {len(self.hierarchy.level_dofs)} levels ({sizes} unknowns, operator complexity '
                f'{self.hierarchy.operator_complexity:.3g}, {self.hierarchy.nbytes / 2 ** 20:.4g} MiB of {where} '
                f'memory) in {self.last_factor_seconds:.3g} s; last solve {self.last_iters} CG iterations, relative '
                f'residual {self.last_residual:.2e}, relative energy error {self.last_energy_error:.1e}')

    def _hierarchy_counters(self) -> dict:
        found = self.hierarchy
        return {'multigrid_setups': self.n_setups, 'multigrid_setup_seconds': self.total_setup_seconds,
                'multigrid_levels': 0 if found is None else len(found.level_dofs),
                'multigrid_operator_complexity': 0.0 if found is None else found.operator_complexity}

    def work_counters(self) -> dict:
        return self.pcg.work_counters()
