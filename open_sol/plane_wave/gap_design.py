"""Design of a photonic crystal with a large band gap: `design_gap` changes the material density of the grid cells by
trust-region steps on core.spectral_gap, which keeps the bands around the gap with their couplings and so stays right
where bands cross; `symmetry_map` ties the cells that a point or space group carries into each other."""
# Design. Variables x_d in [0, 1], one per cell or per group of tied cells; density rho_c = x_map(c); filter
# rho~ = W rho, the periodic convolution with a cone of the filter radius and sum 1; projection with steepness beta
#     rho^ = (tanh(beta eta) + tanh(beta (rho~ - eta))) / (tanh(beta eta) + tanh(beta (1 - eta)))     (beta = 0: rho~).
#
# Material law: the inverse permittivity is linear in the physical density, isotropic:
#     A_c = (1 - rho^_c) / eps_low + rho^_c / eps_high.
# Reasons: (1) K(A) of `crystal.curl_fields` is linear in A, so dK below is exact for every step in rho^; the model
# drops the bands not kept and the curvature of the square root. With eps linear in rho^ a cell of air has
# dA / drho^ = -(eps_high - eps_low) / eps_low^2, and a tenth of silicon would make the linear A negative: only tiny
# steps would hold. (2) It is the exact average for D normal to an interface. (3) A gap wants pure materials, where all
# laws agree. The price is an error of first order in the cell size at interfaces along E, where <eps> is the average
# (the averaged tensor of `averaged_inverse_eps` has it right, but its derivative by the density has the bad range of
# (1) as well). So the gap of the final structure is to be computed on a finer grid with averaged_inverse_eps.
#
# Derivatives. With w = omega L / c0 (L = the unit length of the crystal) and f_i = L curl H_i the kept vectors span
#     K_ij = <f_i | A | f_j> = delta_ij w_i^2 at the current design,    dK_ij = sum_c conj(f_i(c)) . f_j(c) dA_c / N.
# The model is wanted for w, not w^2. W = K^(1/2) obeys W^2 = K, so dW W + W dW = dK, and at W = diag(w)
#     dW_ij = dK_ij / (w_i + w_j).
# The eigenvalues of diag(w) + dW are the frequencies to first order, degenerate groups included (there it is
# dK / (2 w)). For any A > 0 the solution of W0 X + X W0 = K(A) + W0^2, X = W0 + dW, is positive: without projection the
# model has no negative frequency anywhere inside the bounds, however long the step. The two constant fields at k = 0
# have w = 0 and f = 0 for every material: their rows of dK vanish, so dW_ij = 0 is exact (0 / 0 only between the two),
# and the model keeps them as fixed levels 0.
# Chain rule, with g_c = conj(f_i) . f_j at cell c and D_c = (1 / eps_high - 1 / eps_low) drho^_c / drho~_c / N:
#     dK_ij / dx_d = sum_{c in d} (W^T (D g))_c,    W^T = W (the cone is even).
#
# Metric. The model works with z_d = s_d (x_d - x_d of the design), s_d = sqrt(cells of d / N): |z| is the rms change of
# the density over the cells, so a radius means the same on every grid and for every tying, and the steepest direction
# of tied cells is that of free cells made symmetric.
#
# Window. The same m bands are kept at all k, n_below_kept + n_above. Where the outer edge of the window would cut a
# (nearly) degenerate group at some k, the part inside does not move as the first-order matrix of the whole group says.
# There the bands beyond the last wide distance are frozen: they stay in the model at their level, without derivatives.
# One more band than the window is computed to see it. At the lower edge likewise when bands are left out there.
#
# Steps. best_step maximises the gap of the model inside the trust radius and the bounds of x; the true bands of the
# trial decide (`accept`). They start from the vectors of the design at the same k. After an accepted step the
# derivatives are built again: that costs a curl per band and one filter per pair of bands, far less than the bands.
# After a rejected one they are used again with a smaller radius. SpectralGapModel.correct is NOT applied then:
# the model is exact at z = 0, where the next step starts too, and its error at the trial is of second order in z; a
# constant correction would carry the whole of it to z = 0 and spoil the level that predicted gains count from.
# A trial whose bands did not converge is rejected: its frequencies are upper bounds and can feign a gap.
#
# Missed bands. Vectors carried from design to design can lose a band of another symmetry that comes down (`bands`). So
# every stage ends with a solve from scratch; when it finds another gap the climb goes on from those bands.
import itertools
import math
import time
from dataclasses import dataclass

import numpy as np

from ..core.memory_shortage import NotEnoughMemoryError, gpu_shortage, host_shortage
from ..core.model_check import SCRIPT_STRICT
from .crystal import (DEFAULT_TOLERANCE, BandResult, PhotonicCrystal, _checked_lattice, _checked_shape, _real_values,
                      reciprocal_vectors)

BANDS_MODEL, EDGES_MODEL = 'bands', 'edges'
MODELS = (BANDS_MODEL, EDGES_MODEL)
WIDE_DISTANCE = 1e-2       # of the middle of the gap: a window edge between bands further apart cuts no group
CUT_GROUP = 1e-5           # of the middle of the gap: bands nearer than this are one group (a solve gives ~1e-6)
MAX_RADIUS = 0.5           # rms change of a density in [0, 1]
SMALL_GAINS = 3            # accepted steps in a row below min_gain that end a stage
_ON_GRID = 1e-6            # cells: a symmetry operation maps cell centres on cell centres to this accuracy


@dataclass(eq=False)
class GapDesign:
    """Result of design_gap. density (nx, ny, nz): the design in [0, 1] (0: eps_low, 1: eps_high); physical_density:
    after filter and projection; inverse_eps: of the cells, as PhotonicCrystal takes it; bands: BandResult at the
    k_points (solved from scratch, without vectors); gap: PhotonicCrystal.gap of them.

    history: one dict per trial (iteration 0: the start of a stage) with stage, beta, iteration, gap (after the
    decision), predicted and actual (gain of the relative gap by the model and by the true bands), radius and
    step_length (rms change of the density), accepted, converged and the seconds of model (derivatives), step
    (best_step), bands and total. seconds: all; stop_reasons: one per stage; warnings: texts."""
    density: np.ndarray
    physical_density: np.ndarray
    inverse_eps: np.ndarray
    bands: BandResult
    gap: dict
    history: list
    seconds: float
    stop_reasons: list
    warnings: list


def symmetry_map(lattice, shape, operations):
    """Group index (nx, ny, nz) of every cell, for design_gap(cell_map=...): cells that the operations carry into each
    other have the same index. operations: generators are enough, each an orthogonal (3, 3) Cartesian matrix R or a
    pair (R, t), t [m]; they act as r -> R r + t with the origin at the centre of cell (0, 0, 0). ValueError when one
    does not map the lattice and the cell centres onto themselves."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    lattice, shape = _checked_lattice(lattice), _checked_shape(shape)
    n_cells, sizes = int(np.prod(shape)), np.array(shape, dtype=np.float64)
    cells = np.stack(np.unravel_index(np.arange(n_cells), shape), axis=-1)
    to_cells = np.linalg.inv(lattice) * sizes             # r (row) @ to_cells = cell index
    sources, targets = [], []
    for number, operation in enumerate(operations):
        matrix, shift = operation if isinstance(operation, tuple) else (operation, np.zeros(3))
        matrix, shift = np.asarray(matrix, dtype=np.float64), np.asarray(shift, dtype=np.float64)
        if matrix.shape != (3, 3) or shift.shape != (3,) or not np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-9):
            raise ValueError(f'operation {number} must be an orthogonal (3, 3) matrix, or a tuple of one and a shift '
                             'of three lengths [m]')
        in_lattice = lattice @ matrix.T @ np.linalg.inv(lattice)
        moved = (cells / sizes) @ lattice @ matrix.T @ to_cells + shift @ to_cells
        whole = np.rint(moved)
        if (np.abs(in_lattice - np.rint(in_lattice)).max() > _ON_GRID or np.abs(moved - whole).max() > _ON_GRID):
            raise ValueError(f'operation {number} does not map the lattice and the grid of {shape} cells onto '
                             'themselves (origin: the centre of cell (0, 0, 0); equal cell counts along equivalent '
                             'axes; a shift by whole cells)')
        sources.append(np.arange(n_cells))
        targets.append(np.ravel_multi_index(tuple(whole.astype(np.int64).T), shape, mode='wrap'))
    if not sources:
        raise ValueError('symmetry_map needs at least one operation')
    sources, targets = np.concatenate(sources), np.concatenate(targets)
    links = coo_matrix((np.ones(sources.size), (sources, targets)), shape=(n_cells, n_cells))
    return connected_components(links, directed=False)[1].reshape(shape)


def _filter_spectrum(lattice, shape, radius):
    """Eigenvalues (real, over the axes with more than one cell) of the periodic convolution with the cone
    max(0, radius - |r|) of sum 1. |r| is taken across the axes of one cell, along which the crystal is uniform."""
    resolved = [axis for axis in range(3) if shape[axis] > 1]
    uniform = [axis for axis in range(3) if shape[axis] == 1]
    edges = lattice[resolved]
    if uniform:
        along = np.linalg.qr(lattice[uniform].T)[0]
        edges = edges - (edges @ along) @ along.T
    plane_distances = 2.0 * math.pi / np.linalg.norm(reciprocal_vectors(lattice)[resolved], axis=1)
    if not 0.0 < radius < plane_distances.min():
        raise ValueError(f'filter_radius must be a length [m] below the shortest period, {plane_distances.min():.3g} '
                         f'm, got {radius!r}')
    sizes = [shape[axis] for axis in resolved]
    fractions = np.stack(np.meshgrid(*[np.arange(size) / size for size in sizes], indexing='ij'), axis=-1)
    weights = np.zeros(sizes)
    for image in itertools.product((-1, 0), repeat=len(sizes)):   # |fraction| < 1 inside the radius, as it is shorter
        weights += np.maximum(radius - np.linalg.norm((fractions + image) @ edges, axis=-1), 0.0)
    if np.count_nonzero(weights) < 2:
        raise ValueError(f'filter_radius {radius:g} m reaches no neighbouring cell: give 0 for no filter, or more')
    return np.fft.fftn(weights / weights.sum()).real


def _projected(filtered, beta, threshold):
    """(rho^, drho^ / drho~) of the smoothed step (module header)."""
    if beta == 0.0:
        return filtered, np.ones_like(filtered)
    low, high = math.tanh(beta * threshold), math.tanh(beta * (1.0 - threshold))
    value = np.tanh(beta * (filtered - threshold))
    return (low + value) / (low + high), beta * (1.0 - value ** 2) / (low + high)


def _kept_towards(steps, wide):
    """(number of bands kept (nk,), distance at that edge (nk,)) on one side of the gap: steps (nk, n) are the distances
    from band 1, 2, ... n, counted away from the gap, to the next one. The edge lies at the last wide distance, without
    one at the widest."""
    is_wide = steps >= wide
    last = steps.shape[1] - 1 - np.argmax(is_wide[:, ::-1], axis=1)
    edge = np.where(is_wide.any(axis=1), last, np.argmax(steps, axis=1))
    return edge + 1, steps[np.arange(len(steps)), edge]


@dataclass(eq=False)
class _Design:
    """One evaluated design: variables, physical density and its slope (N,), crystal, bands with vectors, frequencies
    omega L / c0 (nk, n_bands) and the relative gap."""
    x: np.ndarray
    physical: np.ndarray
    slope: np.ndarray
    crystal: PhotonicCrystal
    bands: BandResult
    levels: np.ndarray
    gap: float

    @property
    def converged(self) -> bool:
        return bool(np.all(self.bands.converged))


class _GapProblem:
    """The chain from the variables to the bands and the SpectralGapModel at a design (module header)."""

    def __init__(self, lattice, shape, eps_low, eps_high, k_points, n_below, *, n_above=6, cell_map=None,
                 filter_radius=0.0, threshold=0.5, backend=None, tolerance=DEFAULT_TOLERANCE, precision='mixed',
                 guard_vectors=0, band_iterations=0, checkpoint=None, model=BANDS_MODEL):
        from ..core.backend import array_module, default_backend_name
        self.lattice, self.shape = _checked_lattice(lattice), _checked_shape(shape)
        self.n_cells = int(np.prod(self.shape))
        if self.n_cells == 1:
            raise ValueError('a design needs a grid of more than one cell')
        eps_low, eps_high = _real_values([eps_low, eps_high], 'eps_low / eps_high').tolist()
        if not 0.0 < eps_low < eps_high:
            raise ValueError(f'the permittivities must be 0 < eps_low < eps_high, got {eps_low:g} and {eps_high:g}')
        self.inverse_low, self.inverse_high = 1.0 / eps_low, 1.0 / eps_high
        self.k_points = np.array(k_points, dtype=np.float64)   # checked further by `bands`
        if self.k_points.ndim != 2 or self.k_points.shape[1] != 3 or not len(self.k_points):
            raise ValueError(f'k_points must be (nk, 3) coordinates along b1, b2, b3, got {self.k_points.shape}')
        self.n_below, self.n_above = int(n_below), int(n_above)
        if self.n_below != n_below or self.n_above != n_above or self.n_below < 1 or self.n_above < 1:
            raise ValueError(f'n_below and n_above must be integers >= 1, got {n_below!r} and {n_above!r}')
        if model not in MODELS:
            raise ValueError(f"model must be one of {', '.join(MODELS)}, got {model!r}")
        if not 0.0 < threshold < 1.0:
            raise ValueError(f'threshold must lie between 0 and 1, got {threshold!r}')
        self.model_kind, self.threshold = model, float(threshold)
        self.first = max(0, self.n_below - self.n_above)       # first band of the window
        self.stop = self.n_below + self.n_above                # one after its last band
        self.n_bands = self.stop + 1                           # computed: one more, to see a cut group
        self.backend = default_backend_name() if backend is None else backend
        self.xp = array_module(self.backend)
        self.tolerance = float(tolerance)
        self.checkpoint = checkpoint
        self._band_options = dict(backend=self.backend, precision=precision, tolerance=self.tolerance,
                                  max_iterations=band_iterations, guard_vectors=guard_vectors, keep_vectors=True,
                                  checkpoint=checkpoint)
        self._set_ties(cell_map)
        self._filter = None
        if filter_radius:
            self._filter = _filter_spectrum(self.lattice, self.shape, float(filter_radius))
            self._device_filter = self.xp.asarray(self._filter, dtype=np.float32)
        self._resolved = tuple(size for size in self.shape if size > 1)
        self.warnings = []
        self._store = self._allocated(precision, guard_vectors)

    def _set_ties(self, cell_map):
        """cell_map (N,) or None, the cells per variable and the scale s_d of the metric."""
        if cell_map is None:
            self.cell_map, self.counts = None, np.ones(self.n_cells)
        else:
            cell_map = np.asarray(cell_map)
            if cell_map.dtype.kind not in 'iu' or cell_map.shape != self.shape:
                raise ValueError(f'cell_map must be integers of the shape {self.shape} (the variable of every cell), '
                                 f'got {cell_map.dtype} {cell_map.shape}')
            self.cell_map = cell_map.astype(np.int64).ravel()
            if self.cell_map.min() < 0 or self.cell_map.max() >= self.n_cells:
                raise ValueError('cell_map must number the variables from 0 on')
            self.counts = np.bincount(self.cell_map).astype(np.float64)
            if not self.counts.all():
                raise ValueError(f'cell_map leaves out variable {int(np.argmin(self.counts))}: the numbers 0 to '
                                 f'{self.counts.size - 1} must all occur')
            if self.xp is np:
                self._order = np.argsort(self.cell_map, kind='stable')
                self._starts = np.concatenate(([0], np.cumsum(self.counts[:-1]).astype(np.int64)))
            else:
                # the slots of re and im in the real view of the variables: cupy scatters real values only
                self._device_map = self.xp.asarray((2 * self.cell_map[:, None] + np.arange(2)).ravel())
        self.n_variables = self.counts.size
        self.scale = np.sqrt(self.counts / self.n_cells)

    def _allocated(self, precision, guard_vectors):
        """The complex64 store of the derivatives (nk x pairs x variables), after a check of the memory for it beside
        the larger of the band solve and the build of one k."""
        from ..core import host_memory
        from ..core.gpu_memory import format_bytes
        from .operator import FFT_WORK_AREAS, _room_bytes, memory_bytes
        n, nk, m = self.n_cells, len(self.k_points), self.stop - self.first
        n_pairs = m * (m + 1) // 2
        if self.model_kind == EDGES_MODEL:
            nk, m, n_pairs = min(nk, 2), 2, 3
        store = 8 * nk * n_pairs * self.n_variables
        # per k: tables of the operator, launch buffer with its FFTs, fields and a product of them, the pairs with
        # their filter FFT and gathered copy
        build = (16 * 8 + 7 * 8 + (2 + 1 + FFT_WORK_AREAS) * 16 * 3 * m) * n + 8 * n_pairs * n * 4
        solve = memory_bytes(self.shape, self.n_bands, guard_vectors=guard_vectors, precision=precision, components=1,
                             backend=self.backend, rows_per_launch=1)
        vectors = 2 * len(self.k_points) * self.n_bands * 2 * n * 16   # host, of the design and of the trial
        needed = {self.backend: store + max(build, solve)}
        needed['cpu'] = needed.get('cpu', 0) + vectors
        for place, count in needed.items():
            room = _room_bytes(place) if place == self.backend else host_memory.available_bytes()
            if room is not None and count > room:
                raise NotEnoughMemoryError(
                    f"design_gap needs about {format_bytes(count)} of {'GPU' if place == 'gpu' else 'host'} memory, "
                    f'{format_bytes(room)} are free ({format_bytes(store)} on the {self.backend} for the derivatives '
                    f'of {n_pairs} pairs of bands at {nk} k_points by {self.n_variables} variables): tie cells '
                    '(cell_map: the symmetry of the crystal), take fewer k_points (the irreducible part), a smaller '
                    "n_above or a coarser grid" + (", or backend='cpu'" if place == 'gpu' else ''),
                    (gpu_shortage if place == 'gpu' else host_shortage)(count, room))
        return self.xp.empty(nk * n_pairs * self.n_variables, dtype=np.complex64)

    # --- design -> bands ---

    def variables(self, density):
        """Variables of a density on the grid: the mean over tied cells."""
        density = _real_values(density, 'density')
        if density.shape != self.shape:
            raise ValueError(f'density must have the shape {self.shape}, got {density.shape}')
        if density.min() < 0.0 or density.max() > 1.0:
            raise ValueError(f'density must lie in [0, 1], got {density.min():g} .. {density.max():g}')
        if self.cell_map is None:
            return density.ravel().copy()
        return np.clip(np.bincount(self.cell_map, weights=density.ravel()) / self.counts, 0.0, 1.0)

    def density(self, x):
        """Density (nx, ny, nz) of the variables."""
        return (x if self.cell_map is None else x[self.cell_map]).reshape(self.shape)

    def physical(self, x, beta):
        """(physical density (N,), its derivative by the filtered one (N,)), host float64."""
        density = self.density(x)
        if self._filter is not None:
            density = np.fft.ifftn(np.fft.fftn(density.reshape(self._resolved)) * self._filter).real
        physical, slope = _projected(density.ravel(), beta, self.threshold)
        return np.clip(physical, 0.0, 1.0), slope      # the clip takes round-off of the FFT

    def evaluate(self, x, beta, start_vectors=None, reuse_previous=True) -> _Design:
        """True bands of the design x. Raises when the gap has no meaning (a band above it at frequency 0)."""
        physical, slope = self.physical(x, beta)
        inverse_eps = self.inverse_low + (self.inverse_high - self.inverse_low) * physical
        crystal = PhotonicCrystal(self.lattice, inverse_eps.reshape(self.shape))
        bands = crystal.bands(self.k_points, self.n_bands, start_vectors=start_vectors, reuse_previous=reuse_previous,
                              **self._band_options)
        self.warnings.extend(text for text in bands.warnings if text not in self.warnings)
        levels = bands.normalised(crystal._length) * (2.0 * math.pi)          # omega L / c0
        lower, upper = float(levels[:, self.n_below - 1].max()), float(levels[:, self.n_below].min())
        if not upper > 0.0:
            raise ValueError(f'band {self.n_below + 1} has the frequency 0 at k = 0: two bands of a crystal start '
                             'there, so no gap lies below the third band (n_below >= 2)')
        return _Design(x, physical, slope, crystal, bands, levels, 2.0 * (upper - lower) / (upper + lower))

    def bounds(self, x):
        """Bounds of the step z of the model from 0 <= x <= 1."""
        return -x * self.scale, (1.0 - x) * self.scale

    def moved(self, x, z):
        """The variables after the step z of the model."""
        return np.clip(x + z / self.scale, 0.0, 1.0)

    # --- model ---

    def window(self, levels):
        """(k indices, first band, one after the last, moving (k, bands) bool) of the model: False marks frozen bands
        (module header)."""
        n, middle = self.n_below, 0.5 * (levels[:, self.n_below - 1].max() + levels[:, self.n_below].min())
        if self.model_kind == EDGES_MODEL:
            indices = np.unique([levels[:, n - 1].argmax(), levels[:, n].argmin()])
            return indices, n - 1, n + 1, np.ones((indices.size, 2), dtype=bool)
        steps = np.diff(levels, axis=1)        # steps[:, i]: from band i to band i + 1, counted from 0
        bands = np.arange(self.first, self.stop)
        above, distance = _kept_towards(steps[:, n:self.stop], WIDE_DISTANCE * middle)
        moving = bands < n + above[:, None]
        if self.first > 0:
            below, lower_distance = _kept_towards(steps[:, self.first - 1:n - 1][:, ::-1], WIDE_DISTANCE * middle)
            moving &= bands >= n - below[:, None]
            distance = np.minimum(distance, lower_distance)
        if distance.min() < CUT_GROUP * middle:
            self.warn(f'design_gap: at k = {self.k_points[int(distance.argmin())].tolist()} the bands next to the gap '
                      f'belong to a degenerate group of more than n_above = {self.n_above} bands: the model of the '
                      'step is not of first order there (raise n_above)')
        return np.arange(len(levels)), self.first, self.stop, moving

    def warn(self, text):
        if text not in self.warnings:
            self.warnings.append(text)
            SCRIPT_STRICT.warn(text)

    def model(self, design):
        """(SpectralGapModel at the design, its window). The derivatives lie in the store of this object: a model is
        dead once the next one is built."""
        from ..core.spectral_gap import SpectralGapModel
        from .operator import launch_rows
        xp, n = self.xp, self.n_cells
        window = indices, first, stop, moving = self.window(design.levels)
        m = stop - first
        rows, columns = np.triu_indices(m)
        extent = (len(indices), rows.size, self.n_variables)
        packed = self._store[:math.prod(extent)].reshape(extent)
        operator = design.crystal.operator(xp, launch_rows(n, m, self.backend))
        slope = xp.asarray(design.slope * ((self.inverse_high - self.inverse_low) / n), dtype=np.float32)
        per_variable = xp.asarray(1.0 / self.scale, dtype=np.float32)
        products = xp.empty((rows.size, n), dtype=np.complex64)
        for slot, index in enumerate(indices.tolist()):
            if self.checkpoint is not None:
                self.checkpoint()
            level = design.levels[index, first:stop]
            total = level[rows] + level[columns]
            weight = np.where(total > 0.0, 1.0 / np.where(total > 0.0, total, 1.0), 0.0)     # dK -> dW
            weight *= moving[slot][rows] & moving[slot][columns]
            if self.model_kind == EDGES_MODEL:
                weight *= rows == columns        # two eigenvalue gradients, no coupling
            operator.set_k(design.bands.k_points[index])
            # the factor -j without 1 / L: f = L curl H, <f_i | A | f_j> = delta_ij level_i^2
            fields = operator.curl_values(xp.asarray(design.bands.vectors[index][first:stop]), -1j).reshape(m, 3, n)
            start = 0
            for i in range(m):                   # the pairs (i, i), (i, i + 1), ... in the order of triu_indices
                products[start:start + m - i] = (fields[i].conj() * fields[i:]).sum(axis=1)
                start += m - i
            products *= slope
            target = packed[slot]
            self._pull_back(products, target)
            target *= per_variable
            target *= xp.asarray(weight, dtype=np.float32)[:, None]
        return SpectralGapModel.from_packed(design.levels[indices, first:stop], packed, self.n_below - first), window

    def _pull_back(self, products, target):
        """target (pairs, variables) = the filter (its own transpose), then the sum over tied cells, of products
        (pairs, N), which may be overwritten."""
        xp = self.xp
        if self._filter is not None:
            if xp is np:
                import scipy.fft as fft
            else:
                import cupyx.scipy.fft as fft
            block = products.reshape(-1, *self._resolved)
            axes = tuple(range(1, block.ndim))
            spectrum = fft.fftn(block, axes=axes)
            spectrum *= self._device_filter
            products = fft.ifftn(spectrum, axes=axes, overwrite_x=True).reshape(len(products), -1)
        if self.cell_map is None:
            target[...] = products
        elif xp is np:
            np.add.reduceat(products[:, self._order], self._starts, axis=1, out=target)
        else:
            import cupyx
            target[...] = 0
            cupyx.scatter_add(target.view(np.float32), (slice(None), self._device_map), products.view(np.float32))


def design_gap(lattice, density, eps_low, eps_high, k_points, n_below, *, n_above=6, cell_map=None, filter_radius=0.0,
               betas=(0.0,), threshold=0.5, radius=0.05, min_radius=1e-4, min_gain=1e-4, max_iterations=40,
               backend=None, tolerance=DEFAULT_TOLERANCE, precision='mixed', guard_vectors=0, band_iterations=0,
               model=BANDS_MODEL, checkpoint=None) -> GapDesign:
    """GapDesign with a larger relative gap 2 (u - l) / (u + l), u the lowest band n_below + 1 and l the highest band
    n_below (counted from 1) over the k_points, from the start density (nx, ny, nz) in [0, 1] on the grid of
    PhotonicCrystal. The start may have overlapping bands (a negative gap); the climb is local, so other starts can end
    higher. The inverse permittivity of a cell is linear in the density between 1 / eps_low and 1 / eps_high.

    k_points (nk, 3) along b1, b2, b3: the gap is that of these points, an upper bound of the gap of the crystal. The
    irreducible part of the zone is enough only for a design tied to that symmetry by cell_map (`symmetry_map`), an
    integer array (nx, ny, nz) with the variable of every cell, 0, 1, ...; the start is averaged over tied cells.
    filter_radius [m]: smallest feature by a periodic cone filter (0: none); betas: steepness of the projection to 0 / 1
    around threshold, one stage each (0: none; with a filter e.g. (0, 2, 4, 8, 16)), of at most max_iterations trials.
    n_above: bands above the gap in the model, as many below: more of them allow longer steps.

    A stage ends when the model promises less than min_gain (relative gap), after three accepted gains below it, at a
    trust radius below min_radius (rms change of the density; radius: the first one) or at max_iterations. min_gain
    below the accuracy of the bands (`bands`: tolerance, precision, guard_vectors, band_iterations = its max_iterations)
    has no sense. model 'edges' knows only the gradients of the two edge bands, which jump where bands cross: the usual
    method, for comparison. checkpoint() is called before every k (it may raise to stop)."""
    from ..core.backend import to_host
    from ..core.spectral_gap import accept
    started = time.perf_counter()
    betas = tuple(float(beta) for beta in betas)
    if not betas or not all(math.isfinite(beta) and beta >= 0.0 for beta in betas):
        raise ValueError(f'betas must be finite numbers >= 0, got {betas}')
    if not 0.0 < min_radius < radius <= MAX_RADIUS:
        raise ValueError(f'the trust radii must be 0 < min_radius < radius <= {MAX_RADIUS}, got {min_radius!r}, '
                         f'{radius!r}')
    if not min_gain > 0.0 or int(max_iterations) != max_iterations or max_iterations < 1:
        raise ValueError(f'min_gain must be > 0 and max_iterations an integer >= 1, got {min_gain!r} and '
                         f'{max_iterations!r}')
    start = np.asarray(density)
    problem = _GapProblem(lattice, start.shape, eps_low, eps_high, k_points, n_below, n_above=n_above,
                          cell_map=cell_map, filter_radius=filter_radius, threshold=threshold, backend=backend,
                          tolerance=tolerance, precision=precision, guard_vectors=guard_vectors,
                          band_iterations=band_iterations, checkpoint=checkpoint, model=model)
    history, reasons = [], []
    design = problem.evaluate(problem.variables(start), betas[0])
    clock = time.perf_counter() - started     # of the bands at the start of a stage
    advice = ('more band_iterations or guard_vectors, or another n_above, so that the last band computed does not lie '
              'in a dense group')
    if not design.converged:
        raise RuntimeError(f'design_gap: the bands of the start did not converge ({advice}): '
                           f'{design.bands.warnings[0]}')
    for stage, beta in enumerate(betas):
        if stage:
            before = time.perf_counter()
            projected = problem.evaluate(design.x, beta, design.bands.vectors)
            clock = time.perf_counter() - before
            if not projected.converged:     # the design of the stage before is kept: it may have taken hours
                reasons.append('the bands did not converge')
                problem.warn(f'design_gap: the bands at the start of beta = {beta:g} did not converge ({advice}). The '
                             f'result is the design of beta = {betas[stage - 1]:g}')
                break
            design = projected
        history.append(dict(stage=stage, beta=beta, iteration=0, gap=design.gap, predicted=None, actual=None,
                            radius=None, step_length=None, accepted=None, converged=True, seconds_model=0.0,
                            seconds_step=0.0, seconds_bands=clock, seconds=clock))
        # the steepest part of the projection multiplies a change of the density: the same first change after it
        steepest = float(_projected(np.array([problem.threshold]), beta, problem.threshold)[1][0])
        first_radius = max(radius / steepest, min_radius)
        current, trust, small, iteration = None, first_radius, 0, 0
        while True:
            reason, times = None, [time.perf_counter()]
            if iteration >= max_iterations:
                reason = 'max_iterations'
            elif trust < min_radius:
                reason = 'min_radius'
            elif small >= SMALL_GAINS:
                reason = 'small gains'
            else:
                if current is None:
                    current, _ = problem.model(design)
                times.append(time.perf_counter())
                step = current.best_step(trust, *problem.bounds(design.x))
                predicted = step.gap - step.start_gap
                times.append(time.perf_counter())
                if predicted < min_gain:
                    reason = 'the model promises no more'
            if reason is not None:
                current = None
                fresh = problem.evaluate(design.x, beta, reuse_previous=False)
                # each gap is exact to `tolerance`: half of it for each of its two frequencies
                lost = abs(fresh.gap - design.gap) > max(min_gain, 2.0 * problem.tolerance)
                if lost:
                    problem.warn(f'design_gap: a solve from scratch found a gap of {fresh.gap:.4g} where the bands '
                                 f'carried from design to design had {design.gap:.4g}: these had missed a band (raise '
                                 'guard_vectors)' + ('' if iteration >= max_iterations else '. The climb goes on from '
                                                     'the new bands'))
                design = fresh
                if lost and fresh.converged and iteration < max_iterations:
                    trust, small = first_radius, 0
                    continue
                reasons.append(reason)
                break
            iteration += 1
            z = to_host(step.step)
            length = float(np.linalg.norm(z))
            trial = problem.evaluate(problem.moved(design.x, z), beta, design.bands.vectors)
            times.append(time.perf_counter())
            actual = trial.gap - design.gap
            used = trust
            accepted, trust = accept(predicted, actual if trial.converged else min(actual, 0.0), used, length)
            trust = min(trust, MAX_RADIUS)
            if accepted:
                design, current = trial, None
                small = small + 1 if actual < min_gain else 0
            seconds = np.diff(times).tolist()
            history.append(dict(stage=stage, beta=beta, iteration=iteration, gap=design.gap, predicted=predicted,
                                actual=actual, radius=used, step_length=length, accepted=accepted,
                                converged=trial.converged, seconds_model=seconds[0], seconds_step=seconds[1],
                                seconds_bands=seconds[2], seconds=sum(seconds)))
            del trial
    problem.warn(f'design_gap: the gap is that of the {len(design.bands.k_points)} k_points, an upper bound of the gap '
                 'of the crystal: bands can come nearer between them. Compute the bands of the design at more points '
                 'and add those of the smaller gap to k_points')
    gap = design.crystal.gap(design.bands, problem.n_below)
    design.bands.vectors = None
    physical = design.physical.reshape(problem.shape)
    return GapDesign(problem.density(design.x).copy(), physical,
                     problem.inverse_low + (problem.inverse_high - problem.inverse_low) * physical, design.bands, gap,
                     history, time.perf_counter() - started, reasons, problem.warnings)
