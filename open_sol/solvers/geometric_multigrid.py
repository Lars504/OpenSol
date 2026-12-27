"""Matrix-free geometric multigrid: the 'geometric_multigrid' preconditioner of the pcg solver on the 5 / 7-point
operator of a tensor window (DiffusionSystem), one symmetric float32 V(2,2)-cycle per application, with the CG iteration
fused around it (kernels: core.fv_multigrid_kernels). gpu: RawKernels launched into the CG block's CUDA graph; cpu:
their numpy twins.

Coarse cells are pairs of neighbouring cells per axis. Every level is a 5 / 7-point conductance network again, so one
smoothing kernel serves all of them and a setup is three gather passes per level (no sparse products, no aggregation).
- Coarse conductances: each fine path across a coarse face is the series of the half resistance of either pair and the
  face between them, the paths in parallel. That is the finite-volume operator of the merged cells (exact on uniform
  cells). The Galerkin sum of the crossing conductances alone (piecewise constant prolongation) comes out twice too
  stiff and would need an over-correction factor that is wrong at contrasts and in semi-coarsened directions.
- Prolongation: the same resistances weigh a fine cell between its own coarse cell and the outward coarse neighbour of
  each axis (flux-continuous interpolation: 1 / 4 per axis on uniform cells), which is second order, so the rate should
  not depend on the mesh size; restriction is its exact transpose. Any symmetric positive definite coarse operator with
  R = P^T and the same polynomial smoother before and after keeps the cycle symmetric positive definite, whatever the
  coefficients: a poor coarse level costs iterations, never correctness.
- Losses, C/dt and outer / held-face conductances (the row excess) are restricted like a residual; the part of a cell at
  such a face is first put in series with its pair's half cell, as a held value there lies one coarse half cell away.
- Pairs are merged while the merged width stays near the smallest cell of the level (semi-coarsening: graded cells and
  an anisotropic coefficient are coarsened along their strong direction first), with widths measured in the
  coefficient's own mean per axis.
- Smoother: the Chebyshev polynomial of degree 2 in A scaled by its absolute row sums, whose eigenvalues lie in (0, 1]
  by Gershgorin: a guaranteed contraction without a power iteration.
Limit: the pairs follow the grid, not the coefficients: thin insulating or conducting layers that a pair straddles are
blurred on the coarse levels (more iterations than the algebraic 'multigrid')."""
import math
import time

import numpy as np

from .multigrid import COARSEST_UNKNOWNS, HIERARCHY_DIAGONAL_RANGE, dense_inverse

# two neighbours merge while their width sum is at most this x the smallest cell width of the level: uniform cells (2 x)
# always, cells up to 1.6 x the smallest one (conductance ratio 2.6, still smoothed by the point smoother) too
MERGE_WIDTH_RATIO = 3.2
# strongly graded windows have few small cells, so the bound is raised by MERGE_WIDTH_GROWTH until a level keeps at most
# MAX_KEPT_FRACTION of its cells (bounded work and memory: the levels' cells then sum to at most 1 / (1 - it) x n)
MAX_KEPT_FRACTION = 0.7
MERGE_WIDTH_GROWTH = 1.5
MIN_COEFFICIENT_RATIO = 2.0 ** -40   # floor of the per-axis mean coefficient ratios (an axis without any conductance)
# the assembled diagonal carries its row sum's round-off: an excess below this many eps(dtype) x a_ii is none
ROUNDOFF_EPSILONS = 8
MAX_POSITIVE_COUPLING = 1e-9   # largest positive off-diagonal, relative to the largest coupling, taken as round-off
# estimates: cells of all levels per fine cell (uniform: 4 / 3 and 8 / 7; graded, semi-coarsened windows keep more)
LEVEL_CELLS_GUESS = {2: 1.6, 3: 1.4}


def smoother_weights(n_axes) -> tuple:
    """((weight 1, weight 2), root 1) of the two smoothing steps x += weight D^-1 (b - A x), D the absolute row sums:
    the degree-2 Chebyshev polynomial on [1 / (2 n_axes), 1], the scaled eigenvalues of the errors oscillating from cell
    to cell along any of the n_axes axes of an isotropic stencil. weight = 1 / root, root 1 the larger one."""
    lowest = 1.0 / (2.0 * n_axes)
    centre, offset = 0.5 * (1.0 + lowest), 0.5 * (1.0 - lowest) / math.sqrt(2.0)
    roots = (centre + offset, centre - offset)
    return (1.0 / roots[0], 1.0 / roots[1]), roots[0]


def merge_axes(widths) -> list:
    """Per axis the first fine cell of every coarse cell plus the end (int32), from the axis' effective cell widths
    (host arrays; module header: pairs up to MERGE_WIDTH_RATIO x the smallest width, raised until MAX_KEPT_FRACTION)."""
    divided = [width for width in widths if width.size > 1]
    limit = MERGE_WIDTH_RATIO * min(float(width.min()) for width in divided)
    fully_paired = 2.0 * max(float(width.max()) for width in divided)
    n_cells = math.prod(width.size for width in widths)
    while True:
        firsts = [_pair_starts(width, limit) for width in widths]
        kept = math.prod(first.size - 1 for first in firsts)
        if kept <= MAX_KEPT_FRACTION * n_cells or limit >= fully_paired:
            return firsts
        limit *= MERGE_WIDTH_GROWTH


def _pair_starts(widths, limit):
    values = widths.tolist()
    starts, cell = [0], 0
    while cell < len(values):
        cell += 2 if cell + 1 < len(values) and values[cell] + values[cell + 1] <= limit else 1
        starts.append(cell)
    return np.asarray(starts, dtype=np.int32)


def stencil_entries(shape) -> int:
    """Stored entries of the 5 / 7-point CSR of a window (a neighbour slot only where the neighbour exists)."""
    n_cells = math.prod(shape)
    return n_cells + 2 * sum(n_cells // count * (count - 1) for count in shape)


# --- estimates (no cupy) ---------------------------------------------------------------------------------------------

def hierarchy_bytes(n_unknowns, dimensions) -> int:
    """Device bytes of the hierarchy: per cell of every level the conductances (one per axis), excess, three vectors and
    the transfer weights (4 bytes each), and the coarsest inverse. A setup needs nothing above it."""
    return int(LEVEL_CELLS_GUESS[dimensions] * 4 * (dimensions + 5) * int(n_unknowns)) + 4 * COARSEST_UNKNOWNS ** 2


def level_count_guess(n_unknowns, dimensions) -> int:
    """Levels of a uniform window (the coarsest included)."""
    levels, size = 1, float(n_unknowns)
    while size > COARSEST_UNKNOWNS:
        size /= 2.0 ** dimensions
        levels += 1
    return levels


def _dimensions_of(n_unknowns, nnz) -> int:
    return 3 if nnz > 6.0 * n_unknowns else 2


def iteration_ops(n_unknowns, nnz, value_bytes) -> tuple:
    """Ops of one fused CG iteration (core.time_estimate): the solution / residual update, the V-cycle (float32, per
    level: four smoothing or residual passes, restriction, prolongation), the scaling in and out with r . z, and the
    next direction with its product from the CSR values (columns implied); 6 launches per level + 9."""
    from ..core import time_estimate as te
    dimensions = _dimensions_of(n_unknowns, nnz)
    level_cells = LEVEL_CELLS_GUESS[dimensions] * n_unknowns
    levels = level_count_guess(n_unknowns, dimensions)
    entries = 2 * dimensions + 1
    return (te.elementwise(n_unknowns, 4, 2, value_bytes, launches=2),
            te.elementwise(n_unknowns, 2, 1, value_bytes, launches=3),
            te.elementwise(level_cells, 4 * (dimensions + 3) + dimensions + 7, 8, 4, launches=6 * levels),
            te.elementwise(n_unknowns, entries + 2, 2, value_bytes, launches=2, flops_per_element=4 * entries + 2),
            te.PythonCalls(4))


def setup_ops(n_unknowns, nnz, value_bytes) -> tuple:
    """Ops of one setup: two passes over the CSR values, three gather passes per level, the summary read-back and the
    coarsest dense inverse on the host (Cholesky: n^3 / 3 potrf + 2 n^3 / 3 potri)."""
    from ..core import time_estimate as te
    dimensions = _dimensions_of(n_unknowns, nnz)
    level_cells = LEVEL_CELLS_GUESS[dimensions] * n_unknowns
    return (te.elementwise(n_unknowns, 2 * (2 * dimensions + 1), 0, value_bytes, launches=2),
            te.elementwise(level_cells, 3 * (dimensions + 1), dimensions + 3, 4,
                           launches=3 * level_count_guess(n_unknowns, dimensions)),
            te.Sync(2), te.Transfer(4 * COARSEST_UNKNOWNS ** 2),
            te.DenseFlops(float(COARSEST_UNKNOWNS) ** 3, host=True))


# --- hierarchy ----------------------------------------------------------------------------------------------------

class _Level:
    """One level: its cell counts (a 2D window: (nx, ny, 1)), stencil (conductance, excess), the three work vectors
    of the cycle (float32) and, unless it is the coarsest, the pair maps and transfer weights to the next one."""

    __slots__ = ('counts', 'n_cells', 'dims', 'conductance', 'excess', 'rhs', 'work', 'solution', 'weights',
                 'first_root', 'first', 'parent', 'codes', 'pair_dims')

    def __init__(self, counts, ndim, xp):
        self.counts = counts
        self.n_cells = math.prod(counts)
        self.dims = tuple(np.int32(value) for value in (*counts, ndim))
        self.conductance = xp.zeros(ndim * self.n_cells, dtype=np.float32)
        self.excess, self.rhs, self.work, self.solution = (xp.zeros(self.n_cells, dtype=np.float32) for _ in range(4))
        weights, first_root = smoother_weights(max(sum(count > 1 for count in counts), 1))
        self.weights = tuple(np.float32(weight) for weight in weights)
        self.first_root = np.float32(first_root)
        self.first = self.parent = self.codes = self.pair_dims = None

    def coarsen(self, firsts, ndim, xp) -> tuple:
        """Keep the pair maps `firsts` (merge_axes) toward the next level; its cell counts."""
        coarse_counts = tuple(first.size - 1 for first in firsts)
        self.first = xp.asarray(np.concatenate(firsts))
        self.parent = xp.asarray(np.concatenate(
            [np.repeat(np.arange(first.size - 1, dtype=np.int32), np.diff(first)) for first in firsts]))
        self.codes = xp.zeros(self.n_cells, dtype=np.uint32)
        self.pair_dims = tuple(np.int32(value) for value in (*self.counts, *coarse_counts, ndim))
        return coarse_counts

    @property
    def device_bytes(self) -> int:
        return sum(int(array.nbytes) for array in (self.conductance, self.excess, self.rhs, self.work, self.solution,
                                                   self.first, self.parent, self.codes) if array is not None)


class GeometricMultigrid:
    """Hierarchy, V-cycle and fused CG iteration of one window operator: setup(operator, cell_lengths) (re)builds it in
    place, precondition(residual, out) applies one cycle, start / step are pcg.FUSED_ITERATION_PROTOCOL (without
    rescale: no 'mixed'), product is the matrix-free A x."""

    def __init__(self, backend='gpu', label=None):
        from ..core.backend import array_module
        self.backend = backend
        self.label = label if label is not None else (lambda: 'geometric multigrid')
        self._xp = array_module(backend)
        self._operator = None      # the bound CSR (its values are read by the product kernels)
        self._levels = []
        self._ndim = 0
        self._plan_key = None      # (cell counts, lengths, width factors) the levels were laid out for
        self._inverse = None       # coarsest dense (pseudo-)inverse, float32
        self._max_partials = self._rz_partials = self._pq_partials = None   # one per reduction block, operator dtype
        self._exponent = self._pq = None   # 0-d: power-of-two scale of the residual; p . q of the last product
        self.n_setups = 0
        self.n_layouts = 0         # setups that laid the levels out anew (first one, other cells, other anisotropy)
        self.n_coarsest_eigh = 0   # coarsest levels singular to multigrid.PSEUDO_INVERSE_CUTOFF (pseudo-inverse)
        self.setup_seconds = 0.0   # last setup, wall time

    # --- setup ---

    def setup(self, operator, cell_lengths) -> None:
        """Build the hierarchy of `operator` (backend CSR of the window, C-order cells, the slot order of
        fv_diffusion_3d.LaplacianPattern) with cell_lengths = per axis the host cell lengths [m]. The levels stay laid
        out while cells and mean anisotropy do; every call refreshes all values (two host reads: the operator summary,
        the coarsest level). ValueError when the operator is no plain 5 / 7-point conductance stencil."""
        from ..core import fv_multigrid_kernels as kernels
        started = time.perf_counter()
        lengths = self._checked_lengths(operator, cell_lengths)
        self._bind(operator)
        shape = tuple(length.size for length in lengths)
        self._ndim = len(shape)
        counts = shape + (1,) * (3 - self._ndim)
        summary = self._summary(kernels, counts)
        self._lay_out(counts, lengths, summary[3:3 + self._ndim])
        scale = self._scale(summary)
        fine = self._levels[0]
        real = operator.dtype.type
        kernels.fine_stencil(kernels.cell_grid(fine.n_cells), (kernels.BLOCK,), (
            operator.data, operator.indptr, fine.conductance, fine.excess, real(scale),
            real(ROUNDOFF_EPSILONS * np.finfo(operator.dtype).eps), real(kernels.SMALLEST_CONDUCTANCE), *fine.dims))
        for level, coarse in zip(self._levels, self._levels[1:]):
            kernels.transfer(kernels.cell_grid(level.n_cells), (kernels.BLOCK,), (
                level.conductance, level.excess, level.parent, level.codes, level.work, *level.dims))
            kernels.coarse_faces(kernels.cell_grid(coarse.n_cells), (kernels.BLOCK,), (
                level.conductance, level.first, coarse.conductance, *level.pair_dims))
            self._restrict(kernels, level, coarse, coarse.excess, smooth=False)   # level.work = the excess shares
        self._invert_coarsest()
        self.n_setups += 1
        self.setup_seconds = time.perf_counter() - started

    def _checked_lengths(self, operator, cell_lengths) -> list:
        lengths = [np.asarray(length, dtype=np.float64).ravel() for length in cell_lengths]
        shape = tuple(length.size for length in lengths)
        n_cells = math.prod(shape)
        if len(shape) not in (2, 3):
            raise ValueError(f'{self.label()}: geometric multigrid needs a 2D or 3D window, got {len(shape)} axes')
        if not all(np.all(np.isfinite(length)) and np.all(length > 0.0) for length in lengths):
            raise ValueError(f'{self.label()}: geometric multigrid needs finite cell lengths > 0')
        if operator.shape != (n_cells, n_cells) or int(operator.nnz) != stencil_entries(shape):
            raise ValueError(
                f'{self.label()}: geometric multigrid needs the plain {2 * len(shape) + 1}-point operator of the '
                f'{" x ".join(str(count) for count in shape)} window ({stencil_entries(shape)} entries), got shape '
                f'{operator.shape} with {int(operator.nnz)} entries (a cross term or a periodic wrap adds some): use '
                "preconditioner 'multigrid'")
        if operator.indptr.dtype != np.int32 or operator.indices.dtype != np.int32:
            raise TypeError(f'{self.label()}: geometric multigrid needs int32 CSR indices, got '
                            f'{operator.indices.dtype}')
        return lengths

    def _bind(self, operator) -> None:
        """Take the operator and (re)allocate the reductions of its size and type."""
        xp = self._xp
        self._operator = operator
        blocks = self._reduction_blocks(int(operator.shape[0]))
        if (self._max_partials is None or self._max_partials.size != blocks
                or self._max_partials.dtype != operator.dtype):
            self._max_partials, self._rz_partials, self._pq_partials = (
                xp.zeros(blocks, dtype=operator.dtype) for _ in range(3))
            self._pq = xp.zeros((), dtype=operator.dtype)
            self._exponent = xp.zeros((), dtype=np.int32)

    def _reduction_blocks(self, n_values) -> int:
        if self.backend == 'cpu':
            return 1
        import cupy as cp
        from .pcg import REDUCTION_BLOCKS_PER_SM, REDUCTION_THREADS
        most = REDUCTION_BLOCKS_PER_SM * int(cp.cuda.Device().attributes['MultiProcessorCount'])
        return max(1, min(most, -(-n_values // REDUCTION_THREADS)))

    def _summary(self, kernels, counts) -> list:
        """[largest coupling, largest diagonal, largest positive off-diagonal, sum of the couplings along x, y, z] of
        the operator [c] (one host read)."""
        from ..core.backend import to_host
        operator = self._operator
        blocks = self._max_partials.size
        partials = self._xp.empty(kernels.N_SUMMARY * blocks, dtype=np.float64)
        kernels.operator_summary((blocks,), (kernels.BLOCK,), (
            operator.data, operator.indptr, partials, np.int32(blocks),
            *(np.int32(value) for value in (*counts, self._ndim))))
        partials = np.asarray(to_host(partials)).reshape(kernels.N_SUMMARY, blocks)
        return [float(np.max(row)) for row in partials[:3]] + [float(np.sum(row)) for row in partials[3:]]

    def _scale(self, summary) -> float:
        """Power of two bringing the largest coupling into [0.5, 1) (no coupling at all: the largest diagonal);
        ValueError for values the float32 levels cannot hold and for positive couplings."""
        largest_link, largest_diagonal, largest_positive = summary[:3]
        low, high = HIERARCHY_DIAGONAL_RANGE
        if not (math.isfinite(largest_link) and low <= largest_diagonal <= high):   # NaN fails too
            raise ValueError(f'{self.label()}: geometric multigrid: largest operator diagonal {largest_diagonal:.3g} '
                             f'(coupling {largest_link:.3g}) not finite within {low:g} - {high:g}')
        if largest_positive > MAX_POSITIVE_COUPLING * largest_link:
            raise ValueError(f'{self.label()}: geometric multigrid needs couplings a_ij <= 0 (face conductances), '
                             f'found +{largest_positive:.3g} beside -{largest_link:.3g}: use preconditioner '
                             "'multigrid'")
        base = largest_link if largest_link > 0.0 else largest_diagonal
        scale = math.ldexp(1.0, -math.frexp(base)[1])
        if not largest_diagonal * scale <= high:
            raise ValueError(f'{self.label()}: geometric multigrid: the diagonal reaches {largest_diagonal / base:.3g} '
                             'x the largest coupling, beyond the float32 levels (use jacobi: such rows are uncoupled)')
        return scale

    def _width_factors(self, lengths, link_sums) -> tuple:
        """Per axis the factor on its cell lengths that makes equal effective widths equally coupled: mean coefficient
        (sum of the conductances over that of a unit coefficient) ^ -1/2, relative to the best conducting axis and
        rounded to a power of two (the layout stays while a nonlinear coefficient drifts)."""
        means = []
        for axis, length in enumerate(lengths):
            if length.size == 1:
                means.append(None)
                continue
            section = math.prod(float(other.sum()) for index, other in enumerate(lengths) if index != axis)
            means.append(max(link_sums[axis], 0.0) / (section * float(np.sum(2.0 / (length[1:] + length[:-1])))))
        largest = max((mean for mean in means if mean is not None), default=0.0)
        if not largest > 0.0:
            return (1.0,) * len(lengths)
        return tuple(1.0 if mean is None else 2.0 ** -round(0.5 * math.log2(max(mean / largest, MIN_COEFFICIENT_RATIO)))
                     for mean in means)

    def _lay_out(self, counts, lengths, link_sums) -> None:
        """Allocate the levels and their pair maps unless the kept ones fit (_plan_key)."""
        factors = self._width_factors(lengths, link_sums)
        key = (counts, tuple(length.tobytes() for length in lengths), factors)
        if key == self._plan_key:
            return
        self._plan_key, self._levels, self._inverse = None, [], None   # the old levels go before the new ones
        widths = [length * factor for length, factor in zip(lengths, factors)]
        widths += [np.ones(1)] * (3 - self._ndim)
        levels = [_Level(counts, self._ndim, self._xp)]
        while levels[-1].n_cells > COARSEST_UNKNOWNS:
            firsts = merge_axes(widths)
            coarse_counts = levels[-1].coarsen(firsts, self._ndim, self._xp)
            widths = [np.add.reduceat(width, first[:-1]) for width, first in zip(widths, firsts)]
            levels.append(_Level(coarse_counts, self._ndim, self._xp))
        self._levels = levels
        self._plan_key = key
        self.n_layouts += 1

    def _invert_coarsest(self) -> None:
        """Dense inverse of the coarsest level on the host (multigrid.dense_inverse: Cholesky, a pseudo-inverse when it
        is singular)."""
        from ..core.backend import to_host
        level = self._levels[-1]
        links = np.asarray(to_host(level.conductance), dtype=np.float64).reshape((self._ndim,) + level.counts)
        dense = np.diag(np.asarray(to_host(level.excess), dtype=np.float64))
        index = np.arange(level.n_cells).reshape(level.counts)
        for axis, link in enumerate(links):
            lower = (slice(None),) * axis + (slice(None, -1),)
            upper = (slice(None),) * axis + (slice(1, None),)
            below, above, values = index[lower].ravel(), index[upper].ravel(), link[lower].ravel()
            for row, column, sign in ((below, below, 1.0), (above, above, 1.0), (below, above, -1.0),
                                      (above, below, -1.0)):
                dense[row, column] += sign * values   # each (row, column) pair once per axis
        empty = np.diag(dense) <= 0.0   # cells with nothing in them (held blocks): their right-hand side is 0
        dense[empty, empty] = 1.0
        inverse, largest, singular = dense_inverse(dense)
        self.n_coarsest_eigh += int(singular)
        with np.errstate(over='ignore'):
            low = np.ascontiguousarray(inverse, dtype=np.float32)
        if not np.isfinite(low).all():
            raise RuntimeError(f'{self.label()}: geometric multigrid: the coarsest-level inverse ({level.n_cells} '
                               f'cells) overflows float32 (largest coarsest eigenvalue ~{largest:.3g})')
        self._inverse = self._xp.asarray(low)

    def release_operator(self) -> None:
        """Drop the bound operator (the levels stay: the next setup refreshes them in place)."""
        self._operator = None

    # --- cycle ---

    def precondition(self, residual, out) -> None:
        """out = one V-cycle applied to residual (from a zero guess): a fixed symmetric positive definite map for CG. It
        runs on residual / 2^e with max |residual| in [0.5, 1) (exact, the cycle is linear), so tiny float64 residuals
        do not underflow the float32 levels."""
        for name, vector in (('residual', residual), ('out', out)):
            self._check_vector(name, vector)
        self._update(residual, residual, self._pq, residual, residual, update=False)
        self._cycle(residual, out)

    def product(self, vector, out) -> None:
        """out = A vector (operator dtype, no aliasing), the columns implied by the grid."""
        from ..core import fv_multigrid_kernels as kernels
        for name, array in (('vector', vector), ('out', out)):
            self._check_vector(name, array)
        operator = self._operator
        kernels.product(kernels.cell_grid(vector.size), (kernels.BLOCK,), (
            operator.data, operator.indptr, operator.indices, vector, out, *self._levels[0].dims))

    def _check_vector(self, name, vector) -> None:
        if self._operator is None:
            raise RuntimeError(f'{self.label()}: geometric multigrid: setup before use')
        if (vector.dtype != self._operator.dtype or vector.shape != (self._operator.shape[0],)
                or not vector.flags.c_contiguous):
            raise ValueError(f'{self.label()}: geometric multigrid: {name} must be a C-contiguous '
                             f'{self._operator.dtype.name} vector of {self._operator.shape[0]} values, got '
                             f'{vector.dtype} {vector.shape}')

    def _cycle(self, residual, out) -> None:
        """The scaled V-cycle after _update wrote self._exponent; leaves the residual . out partials."""
        from ..core import fv_multigrid_kernels as kernels
        levels, last = self._levels, len(self._levels) - 1
        fine = levels[0]
        kernels.start(kernels.cell_grid(fine.n_cells), (kernels.BLOCK,), (
            residual, self._exponent, fine.conductance, fine.excess, fine.rhs, fine.work, fine.weights[0],
            fine.first_root, np.int32(last > 0), *fine.dims))
        for depth in range(last):   # work holds the first smoothing step from 0
            level, coarse = levels[depth], levels[depth + 1]
            self._smooth(kernels, level, level.work, level.solution, level.weights[1])
            self._smooth(kernels, level, level.solution, level.work, np.float32(0.0))   # the residual
            self._restrict(kernels, level, coarse, coarse.rhs, smooth=depth + 1 < last)
        coarsest = levels[last]
        kernels.dense_product(kernels.dense_grid(coarsest.n_cells), (kernels.BLOCK,), (
            self._inverse, coarsest.rhs, coarsest.solution, np.int32(coarsest.n_cells)))
        for depth in reversed(range(last)):
            level, coarse = levels[depth], levels[depth + 1]
            kernels.prolong(kernels.cell_grid(level.n_cells), (kernels.BLOCK,), (
                coarse.solution, level.codes, level.parent, level.solution, *level.pair_dims))
            self._smooth(kernels, level, level.solution, level.work, level.weights[0])
            self._smooth(kernels, level, level.work, level.solution, level.weights[1])
        kernels.finish((self._rz_partials.size,), (kernels.BLOCK,), (
            residual, fine.solution, self._exponent, out, self._rz_partials, np.int64(fine.n_cells)))

    @staticmethod
    def _smooth(kernels, level, source, target, weight) -> None:
        kernels.smooth(kernels.cell_grid(level.n_cells), (kernels.BLOCK,), (
            level.conductance, level.excess, level.rhs, source, target, weight, level.first_root, *level.dims))

    @staticmethod
    def _restrict(kernels, level, coarse, target, smooth) -> None:
        """target (coarse size) = P^T level.work; smooth: coarse.work = the coarse level's first smoothing step."""
        kernels.restrict(kernels.cell_grid(coarse.n_cells), (kernels.BLOCK,), (
            level.work, level.codes, level.first, coarse.conductance, coarse.excess, target, coarse.work,
            coarse.weights[0], coarse.first_root, np.int32(smooth), *level.pair_dims))

    # --- fused CG iteration (pcg.FUSED_ITERATION_PROTOCOL) ---

    def start(self, residual, preconditioned, direction, product, scratch, rho) -> None:
        """z = M r, rho = r . z, direction = z, product = A direction (scratch: an unused device scalar)."""
        self._update(residual, residual, scratch, residual, residual, update=False)
        self._cycle(residual, preconditioned)
        self._sum(self._rz_partials, rho)
        self._next_direction(preconditioned, preconditioned, rho, rho, direction, product, restart=True)

    def step(self, solution, residual, preconditioned, direction, next_direction, product, rho, rho_next) -> None:
        """One CG iteration (pcg FUSED_ITERATION_PROTOCOL step)."""
        self._update(direction, product, rho, solution, residual, update=True)
        self._cycle(residual, preconditioned)
        self._sum(self._rz_partials, rho_next)
        self._next_direction(preconditioned, direction, rho, rho_next, next_direction, product, restart=False)

    def _update(self, direction, product, rho, solution, residual, update) -> None:
        """solution += alpha direction, residual -= alpha product (update) and the scaling exponent of the residual."""
        from ..core import fv_multigrid_kernels as kernels
        blocks = self._max_partials.size
        kernels.cg_update((blocks,), (kernels.BLOCK,), (
            direction, product, rho, self._pq, solution, residual, self._max_partials, np.int32(update),
            np.int64(residual.size)))
        kernels.exponent_of((1,), (kernels.BLOCK,), (self._max_partials, self._exponent, np.int32(blocks)))

    def _next_direction(self, preconditioned, direction, rho, rho_next, next_direction, product, restart) -> None:
        from ..core import fv_multigrid_kernels as kernels
        operator = self._operator
        kernels.cg_direction((self._pq_partials.size,), (kernels.BLOCK,), (
            operator.data, operator.indptr, operator.indices, preconditioned, direction, rho, rho_next, next_direction,
            product, self._pq_partials, np.int32(restart), *self._levels[0].dims))
        self._sum(self._pq_partials, self._pq)

    def _sum(self, partials, total) -> None:
        from ..core import fv_multigrid_kernels as kernels
        kernels.sum_partials((1,), (kernels.BLOCK,), (partials, total, np.int32(partials.size)))

    # --- counters ---

    @property
    def n_levels(self) -> int:
        """Levels of the current hierarchy, the coarsest included (1: the window itself is solved densely)."""
        return len(self._levels)

    @property
    def level_shapes(self) -> tuple:
        """Cell counts per level, fine to coarse."""
        return tuple(level.counts[:self._ndim] for level in self._levels)

    def work_counters(self) -> dict:
        """Setups, layouts and the size of the current hierarchy (merged into the pcg counters)."""
        cells = sum(level.n_cells for level in self._levels)
        return {'geometric_multigrid_setups': self.n_setups, 'geometric_multigrid_layouts': self.n_layouts,
                'geometric_multigrid_coarsest_eigh': self.n_coarsest_eigh,
                'geometric_multigrid_levels': self.n_levels,
                'geometric_multigrid_level_cells_ratio': round(cells / max(self._levels[0].n_cells, 1), 3)
                if self._levels else 0.0,
                'geometric_multigrid_device_bytes': sum(level.device_bytes for level in self._levels)
                + (int(self._inverse.nbytes) if self._inverse is not None else 0),
                'geometric_multigrid_setup_seconds': round(self.setup_seconds, 4)}
