"""PhotonicCrystal: bands of a lossless, fully periodic dielectric crystal (1D, 2D or 3D, any lattice) by plane waves on
an FFT grid and a block eigensolver, and the inverse-permittivity tensor averaged over the grid cells. SI units,
package convention exp(+j omega t) with the Bloch phase step exp(-j k . R)."""
# Method: `operator` (header) holds the wave equation curl (1/eps) curl H = (omega / c0)^2 H. This module scales it,
# walks the Bloch vectors and judges the results.
#
# Units. Lengths are divided by L, the largest distance of lattice planes 2 pi / |b_a| among the axes with more than one
# cell, so the shortest resolved b_a has the length 2 pi and every number fits float32. An axis of one cell carries only
# k_a, its period is arbitrary and does not enter L. omega = c0 sqrt(lambda) / L.
#
# Accuracy of a frequency. A Hermitian Ritz value with the residual rho = |K x - lambda x| / lambda is off by at most
# rho lambda, and by about rho^2 lambda^2 / d, d the distance to the bands outside the search block. d lambda / lambda =
# 2 d omega / omega, so DEFAULT_TOLERANCE 2e-4 bounds the relative error of omega by 1e-4, and unless d is tiny leaves
# about 1e-6 or less (2e-8 lambda / d): below the error of the grid (second order in the cell size, 1e-3 to 1e-4 at 32
# to 100 cells per period). Such a solve ends in float32, which cannot go much further (`operator` "Shift"). The vectors
# are of first order in the residual.
#
# Small k. The eigensolver sees lambda + s (`operator` "Shift") and lambda of the first two bands goes to 0 with |k|^2.
# Its tolerance t' = t lambda_1 / (lambda_1 + s), with the estimate lambda_1 = |q|^2 / (2 <eps>) of the lowest band
# (half the long-wave limit of the largest effective permittivity), keeps the residual relative to lambda itself below t
# in every band. Near k = 0 t' falls below 1e-4 and the solve ends in float64.
#
# Averaging (`averaged_inverse_eps`). D normal to an interface and E along it are continuous, so a cell that an
# interface cuts has the inverse permittivity <1/eps> along the normal n and 1 / <eps> across it (Meade et al. 1993):
#     A = P <1/eps> + (1 - P) / <eps>,    P = n n^T,
# which makes the error of second order in the cell size. n is the direction of the gradient of eps, from the first
# moment M_a = <(f_a - 1/2) eps> over the cell coordinates f_a in [0, 1): with J the matrix of the cell edges [m]
# (r = J f), a face n . r = const reads (J^T n) . f = const, and in the unit cube the moment points along J^T n. So
# n ~ J^-T M = sum_a M_a N_a b_a / (2 pi): metres, right for skew and for stretched cells, where the moment of r itself
# is not (it carries J J^T).
import math
import time
from dataclasses import dataclass

import numpy as np

from ..core.constants import C0
from ..core.model_check import SCRIPT_STRICT

DEFAULT_TOLERANCE = 2e-4        # residual relative to lambda (header)
DEFAULT_MAX_ITERATIONS = 300    # the iterations depend on the contrast, not on the grid: tens are usual
SMALLEST_TOLERANCE = 1e-11      # of lambda + shift: near the float64 rounding floor of a fine grid
SHIFT_FRACTION = 0.01           # shift of the operator / ((2 pi)^2 / <eps>): the lowest band at a tenth of the zone
SINGLE_VECTOR_TOLERANCE = 1e-5  # looser solves keep their vectors as complex64
SAMPLES_PER_CHUNK = 2 ** 20     # points of one call of an eps function

_SNAP = 1e-9                    # k coordinates this near to an integer are that integer (round-off of a path)
_FLAT_LATTICE = 1e-9            # |det| / product of the lengths
_NO_NORMAL = 1e-9               # first moment / (<eps> x cell size) below which a cell has no direction
_IDENTITY = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])   # order [xx, yy, zz, xy, xz, yz]
_LOSSLESS_ONLY = ('open_sol.plane_wave solves lossless crystals of a constant positive permittivity. Loss, gain, '
                  'metals (eps < 0) and dispersion need the physics em_fdfd_3d (eigenfrequency study with a '
                  'Bloch vector)')


def _checked_lattice(lattice):
    lattice = np.array(lattice, dtype=np.float64)
    if lattice.shape != (3, 3) or not np.isfinite(lattice).all():
        raise ValueError(f'lattice must be three finite vectors [m], one per row, got shape {lattice.shape}')
    if not abs(np.linalg.det(lattice)) > _FLAT_LATTICE * np.prod(np.linalg.norm(lattice, axis=1)):
        raise ValueError('the lattice vectors are linearly dependent (an axis along which the crystal is uniform still '
                         'needs a vector, of any length)')
    return lattice


def _checked_shape(shape):
    sizes = tuple(int(size) for size in shape)
    if len(sizes) != 3 or sizes != tuple(shape) or min(sizes) < 1 or 2 in sizes:
        raise ValueError(f'the grid must have three cell counts, each 1 (uniform along that axis) or at least 3 (two '
                         f'cells hold no wave), got {tuple(shape)}')
    return sizes


def reciprocal_vectors(lattice):
    """(3, 3) reciprocal vectors [rad/m], one per row: a_i . b_j = 2 pi delta_ij."""
    return 2.0 * math.pi * np.linalg.inv(_checked_lattice(lattice)).T


def _real_values(values, what):
    """float64 array of real finite values, else ValueError with the pointer to the lossy solver."""
    values = np.asarray(values)
    if np.iscomplexobj(values):
        if np.any(values.imag != 0.0):
            raise ValueError(f'{what} is complex. {_LOSSLESS_ONLY}')
        values = values.real
    values = values.astype(np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f'{what} holds NaN or infinite values')
    return values


def averaged_inverse_eps(lattice, shape, eps_function, supersample=4):
    """Inverse permittivity tensor (nx, ny, nz, 6) [xx, yy, zz, xy, xz, yz] averaged over the cells of a grid of `shape`
    on the lattice (rows, [m]): 1 / eps in cells of one eps, <1/eps> along the normal of the interface and 1 / <eps>
    across it in mixed cells (module header; without a direction, e.g. a thin sheet in the middle of a cell, the average
    of the two over all directions). eps_function(x, y, z) gets arrays of Cartesian points [m] in the cell spanned by
    the lattice vectors from the origin and returns the relative permittivity there (real, positive; an array or a
    scalar). supersample: points per cell and axis (one number or three). The average places an interface parallel to
    the cell faces to 1 / (2 supersample) of a cell only, an error of first order in the cell size: layers off the cell
    faces need more points across them (e.g. (64, 1, 1)); on oblique and curved interfaces it averages out."""
    lattice, shape = _checked_lattice(lattice), _checked_shape(shape)
    samples = (supersample,) * 3 if np.ndim(supersample) == 0 else tuple(supersample)
    if len(samples) != 3 or any(int(count) != count or count < 1 for count in samples):
        raise ValueError(f'supersample must be a positive number of points per cell and axis, or three, got '
                         f'{supersample!r}')
    axes = [(np.arange(int(count)) + 0.5) / int(count) for count in samples]
    inside = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)      # cell coordinates (S, 3)
    sizes = np.array(shape, dtype=np.float64)
    moments = (inside - 0.5) @ (reciprocal_vectors(lattice) * sizes[:, None])         # J^-T (f - 1/2), Cartesian
    largest = float(np.max(np.linalg.norm(moments, axis=1)))
    n_cells = int(np.prod(shape))
    tensor = np.empty((n_cells, 6))
    step = max(1, SAMPLES_PER_CHUNK // len(inside))
    for start in range(0, n_cells, step):
        cells = np.stack(np.unravel_index(np.arange(start, min(start + step, n_cells)), shape), axis=-1)
        points = (((cells[:, None, :] + inside) / sizes).reshape(-1, 3) @ lattice).reshape(len(cells), -1, 3)
        eps = _real_values(eps_function(points[..., 0], points[..., 1], points[..., 2]), 'the result of eps_function')
        eps = np.broadcast_to(eps, points.shape[:2])
        if not eps.min() > 0.0:
            raise ValueError(f'eps_function returned a permittivity of {float(eps.min()):g}. {_LOSSLESS_ONLY}')
        along, across = (1.0 / eps).mean(axis=1), 1.0 / eps.mean(axis=1)
        normal = eps @ moments
        length = np.linalg.norm(normal, axis=1)
        directed = length * across > _NO_NORMAL * largest
        normal /= np.where(directed, length, 1.0)[:, None]
        projector = np.where(directed[:, None], normal[:, (0, 1, 2, 0, 0, 1)] * normal[:, (0, 1, 2, 1, 2, 2)],
                             _IDENTITY / 3.0)
        mixed = eps.min(axis=1) < eps.max(axis=1)
        tensor[start:start + len(cells)] = np.where(
            mixed[:, None], across[:, None] * _IDENTITY + (along - across)[:, None] * projector,
            _IDENTITY / eps[:, :1])
    return tensor.reshape(*shape, 6)


def memory_bytes(shape, n_bands, **options) -> int:
    """Estimated bytes of `PhotonicCrystal.bands` on a grid of `shape`, before anything is allocated: options
    guard_vectors, precision, components (1 scalar, 3 diagonal, 6 full tensor), backend and rows_per_launch
    (`operator.memory_bytes`)."""
    from . import operator
    return operator.memory_bytes(_checked_shape(shape), n_bands, **options)


@dataclass(eq=False)
class BandResult:
    """Bands of PhotonicCrystal.bands: omega (nk, n_bands) [rad/s] ascending, residuals |K x - lambda x| / lambda with
    lambda = (omega / c0)^2 (0: exact zero bands and dense solves), converged (nk,), iterations (nk,), seconds (all k),
    warnings (texts), k_points (nk, 3) along b1, b2, b3 and vectors: None or one host array (n_bands, 2 N) per k, the
    amplitudes (e1 of every G, e2 of every G) of H with norm 1 (`PhotonicCrystal.curl_fields` reads them)."""
    omega: np.ndarray
    residuals: np.ndarray
    converged: np.ndarray
    iterations: np.ndarray
    seconds: float
    warnings: list
    k_points: np.ndarray
    vectors: list | None = None

    @property
    def frequency(self) -> np.ndarray:
        """omega / (2 pi) [Hz]."""
        return self.omega / (2.0 * math.pi)

    def normalised(self, a) -> np.ndarray:
        """Normalised frequency a / lambda_0 = omega a / (2 pi c0) for a length a [m]."""
        return self.omega * (float(a) / (2.0 * math.pi * C0))


class PhotonicCrystal:
    """A lossless crystal on a grid: lattice (3, 3) [m], one vector per row, and inverse_eps, the inverse relative
    permittivity of the cells: (nx, ny, nz) scalars or (nx, ny, nz, 6) symmetric tensors [xx, yy, zz, xy, xz, yz]
    (Cartesian; `averaged_inverse_eps`). Cell (i, j, k) covers [i, i + 1) / nx of the first lattice vector and so on. An
    axis along which the crystal is uniform takes one cell and a lattice vector of any length."""

    def __init__(self, lattice, inverse_eps):
        self.lattice = _checked_lattice(lattice)
        self.reciprocal = reciprocal_vectors(self.lattice)   # rows b1, b2, b3 [rad/m]
        if callable(inverse_eps):
            raise ValueError(f'inverse_eps must be an array of the grid cells (averaged_inverse_eps makes one of a '
                             f'function of position). {_LOSSLESS_ONLY}')
        values = _real_values(inverse_eps, 'inverse_eps')
        if values.ndim not in (3, 4) or (values.ndim == 4 and values.shape[3] != 6):
            raise ValueError('inverse_eps must have the shape (nx, ny, nz) or (nx, ny, nz, 6) [xx, yy, zz, xy, xz, '
                             f'yz], got {values.shape}')
        self.shape = _checked_shape(values.shape[:3])
        self.n_cells = int(np.prod(self.shape))
        tensor = values.reshape(self.n_cells, -1).T
        self.mean_eps, self.mean_inverse_eps = self._means(tensor)
        if len(tensor) == 6 and not tensor[3:].any():
            tensor = tensor[:1] if np.array_equal(tensor[0], tensor[1]) and np.array_equal(tensor[0], tensor[2]) \
                else tensor[:3]
        self._tensor = np.ascontiguousarray(tensor)   # (1 scalar | 3 diagonal | 6, N)
        resolved = [axis for axis in range(3) if self.shape[axis] > 1] or [0, 1, 2]
        self._length = float(np.max(2.0 * math.pi / np.linalg.norm(self.reciprocal[resolved], axis=1)))
        self._shift = SHIFT_FRACTION * (2.0 * math.pi) ** 2 / self.mean_eps

    @staticmethod
    def _means(tensor):
        """(<eps>, <1/eps>), a third of the traces, of (1 | 6, N) inverse permittivities; ValueError unless they are
        positive definite (Sylvester: the leading minors)."""
        if len(tensor) == 1:
            definite = tensor[0] > 0.0
        else:
            xx, yy, zz, xy, xz, yz = tensor
            minor = xx * yy - xy * xy
            determinant = xx * (yy * zz - yz * yz) - xy * (xy * zz - yz * xz) + xz * (xy * yz - yy * xz)
            definite = (xx > 0.0) & (minor > 0.0) & (determinant > 0.0)
        if not definite.all():
            raise ValueError(f'inverse_eps is not positive definite in {int(np.count_nonzero(~definite))} of '
                             f'{definite.size} cells. {_LOSSLESS_ONLY}')
        if len(tensor) == 1:
            return float(np.mean(1.0 / tensor[0])), float(np.mean(tensor[0]))
        cofactors = minor + (yy * zz - yz * yz) + (xx * zz - xz * xz)
        return float(np.mean(cofactors / determinant)) / 3.0, float(np.mean(xx + yy + zz)) / 3.0

    # --- Bloch vectors and the operator ---

    def _checked_k(self, k_points):
        points = np.array(k_points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
            raise ValueError(f'k_points must be finite (nk, 3) coordinates along the reciprocal vectors b1, b2, b3, '
                             f'got shape {points.shape}')
        whole = np.rint(points)
        points = np.where(np.abs(points - whole) < _SNAP, whole, points)
        resolved = np.array(self.shape) > 1
        if np.any(np.abs(points[:, resolved]) > 1.0):
            raise ValueError('k_points go beyond a whole reciprocal vector: the bands repeat with period 1 in every '
                             'coordinate, and the plane waves of the grid are centred on k = 0. Give the equivalent '
                             'points inside -1 .. 1 (coordinates are in units of b1, b2, b3, not in rad/m)')
        return points

    def operator(self, xp, rows_per_launch=1):
        """The PlaneWaveOperator of this crystal on numpy / cupy in units of 1 / L^2 (module header)."""
        from .operator import PlaneWaveOperator
        return PlaneWaveOperator(self.reciprocal * self._length, self.shape, self._tensor, self.mean_inverse_eps,
                                 self._shift, xp, rows_per_launch)

    # --- bands ---

    def bands(self, k_points, n_bands, *, backend=None, precision='mixed', tolerance=DEFAULT_TOLERANCE,
              max_iterations=0, guard_vectors=0, reuse_previous=True, keep_vectors=False, checkpoint=None,
              start_vectors=None):
        """BandResult of the n_bands lowest bands at k_points (nk, 3), coordinates along b1, b2, b3 (-1 .. 1; an axis of
        one cell takes any value), best in the order of a path.

        backend 'gpu' / 'cpu' (None: the GPU when there is one); precision 'mixed' (float32, then float64 where the
        tolerance needs it) or 'double'; tolerance: residual relative to (omega / c0)^2, the relative error of omega is
        at most half of it and usually of the order of its square (module header); max_iterations per k (0: 300);
        guard_vectors: extra search vectors (0: a quarter of the bands), more of them help when band n_bands lies in a
        dense group. reuse_previous starts every k from the vectors of the one before: only the random guard vectors
        then find a band of another symmetry that moved into the lowest n_bands, so check a doubtful path with False.
        keep_vectors: host vectors of every k (n_bands x 2 N complex numbers each). checkpoint() is called before every
        k (it may raise to stop). A k that does not converge is reported by a warning and converged False.
        start_vectors: one entry per k, the BandResult.vectors of a similar crystal on the same lattice, grid and
        k_points (the design before a small change), used instead of the k before; None entries fall back to
        reuse_previous. As there, only the guard vectors find a band of another symmetry."""
        from ..core.backend import array_module, default_backend_name
        from ..solvers.block_eigen import DENSE_MAX_RATIO, PRECISIONS, BlockEigenSolver, block_size
        from .operator import fitted_launch_rows
        started = time.perf_counter()
        points = self._checked_k(k_points)
        n_bands = int(n_bands)
        n_waves = int(np.prod([size - (size % 2 == 0) for size in self.shape]))
        if not 1 <= n_bands < 2 * n_waves:
            raise ValueError(f'n_bands must be 1 .. {2 * n_waves - 1} on a grid of {self.shape} cells, got {n_bands}')
        if not 0.0 < tolerance < 1.0:
            raise ValueError(f'tolerance must lie between 0 and 1, got {tolerance!r}')
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {', '.join(PRECISIONS)}, got {precision!r}")
        start_vectors = self._checked_start_vectors(start_vectors, len(points))
        backend = default_backend_name() if backend is None else backend
        xp = array_module(backend)
        operator = self.operator(xp, fitted_launch_rows(self.shape, n_bands, guard_vectors, precision,
                                                        len(self._tensor), backend))
        nk, n = len(points), 2 * self.n_cells
        eigenvalues, residuals = np.zeros((nk, n_bands)), np.zeros((nk, n_bands))
        converged, iterations = np.ones(nk, dtype=bool), np.zeros(nk, dtype=np.int64)
        kept = [] if keep_vectors else None
        kept_dtype = np.complex64 if tolerance >= SINGLE_VECTOR_TOLERANCE and precision == 'mixed' else np.complex128
        previous = None     # (k, vectors, zero_index) of the point before
        problems, near_zero = [], []
        for index, k in enumerate(points):
            if checkpoint is not None:
                checkpoint()
            operator.set_k(k)
            n_zero = 0 if operator.zero_index is None else min(2, n_bands)
            wanted = n_bands - n_zero
            vectors = np.zeros((n_bands, n), dtype=kept_dtype) if keep_vectors or reuse_previous else None
            if n_zero and vectors is not None:   # the constant fields along x and y (`operator.basis` at q = 0)
                vectors[np.arange(n_zero), np.arange(n_zero) * self.n_cells + operator.zero_index] = 1.0
            if wanted:
                lowest = 0.5 * operator.smallest_squared / self.mean_eps
                solver_tolerance = tolerance * lowest / (lowest + self._shift)
                if solver_tolerance < SMALLEST_TOLERANCE:
                    near_zero.append(index)
                    solver_tolerance = SMALLEST_TOLERANCE
                solver = BlockEigenSolver(solver_tolerance, guard_vectors, max_iterations, precision, 'jacobi',
                                          label=f'plane_wave bands at k = ({k[0]:g}, {k[1]:g}, {k[2]:g})',
                                          backend=backend)
                solver.iteration_owner = ('plane_wave', 'bands')   # one stream of the iteration log for all k
                start = None
                if operator.n_free >= DENSE_MAX_RATIO * block_size(wanted, guard_vectors):   # else a dense solve
                    if start_vectors[index] is None:
                        start = self._start_rows(operator, previous, n_zero, wanted, precision)
                    else:   # the same k and so the same basis; the two constant fields of k = 0 are not searched for
                        start = start_vectors[index][n_zero:n_bands]
                found = solver.lowest(n, wanted, operator.stiffness, operator.mass, operator.precondition, xp,
                                      mask=operator.mask, default_max_iterations=DEFAULT_MAX_ITERATIONS,
                                      complex_rows=True, start_rows=start)
                del start
                values = found.eigenvalues - self._shift
                if not np.isfinite(values).all() or values.min() < -1e-3 * self._shift:
                    raise RuntimeError(f'{solver.label()}: the eigensolver returned {values.min():g} for a positive '
                                       'operator')
                values = np.maximum(values, 0.0)
                eigenvalues[index, n_zero:] = values
                residuals[index, n_zero:] = (found.residuals * found.eigenvalues
                                             / np.maximum(values, np.finfo(np.float64).tiny))
                converged[index], iterations[index] = found.converged, found.iterations
                problems.extend(found.warnings)
                if vectors is not None:
                    vectors[n_zero:] = found.vectors.T
            if keep_vectors:
                kept.append(vectors)
            if reuse_previous:
                previous = (k, vectors, operator.zero_index)
        texts = self._report(points, problems, near_zero, np.count_nonzero(~converged))
        return BandResult(C0 / self._length * np.sqrt(eigenvalues), residuals, converged, iterations,
                          time.perf_counter() - started, texts, points, kept)

    def _checked_start_vectors(self, start_vectors, nk):
        """start_vectors of `bands` as a list with one entry (rows or None) per k."""
        if start_vectors is None:
            return [None] * nk
        start_vectors = list(start_vectors)
        if len(start_vectors) != nk:
            raise ValueError(f'start_vectors must have one entry per Bloch vector ({nk}), got {len(start_vectors)}')
        for rows in start_vectors:
            if rows is not None and (np.ndim(rows) != 2 or rows.shape[1] != 2 * self.n_cells or rows.dtype.kind != 'c'):
                raise ValueError(f'start_vectors must be complex rows (bands, {2 * self.n_cells}) of this grid '
                                 f'(BandResult.vectors), got {np.shape(rows)}')
        return start_vectors

    @staticmethod
    def _start_rows(operator, previous, n_zero, wanted, precision):
        """Start rows of the wanted bands: those of the previous k in the new basis, else the coarse plane-wave ones."""
        if previous is None:
            return operator.coarse_start(wanted, np.complex64 if precision == 'mixed' else np.complex128)
        k_from, vectors, zero_index = previous
        if n_zero:   # the first two bands go over into the masked constant fields
            return operator.carried(vectors[n_zero:], k_from)
        start = operator.carried(vectors, k_from)
        if zero_index is not None:   # from k = 0: fields along x and y need not span the plane normal to the new q
            count = min(2, len(start))
            start[:count] = 0
            for row in range(count):
                start[row, row * operator.n_cells + zero_index] = 1.0
        return start

    @staticmethod
    def _report(points, problems, near_zero, n_unconverged):
        """Warning texts of a sweep, each also given as a RuntimeWarning."""
        texts = []
        if n_unconverged:
            texts.append(f'plane_wave: {n_unconverged} of {len(points)} Bloch vectors did not converge (converged is '
                         f'False there, the frequencies are upper bounds). First: {problems[0]}')
        if near_zero:
            texts.append(f'plane_wave: {len(near_zero)} Bloch vectors lie so near to a reciprocal lattice vector '
                         f'(first: {points[near_zero[0]].tolist()}) that rounding limits the relative accuracy of the '
                         'lowest two bands: use k = 0 itself or a larger k')
        for text in texts:
            SCRIPT_STRICT.warn(text)
        return texts

    # --- what a design needs ---

    def gap(self, result, n_below) -> dict:
        """Gap between the bands n_below and n_below + 1 (counted from 1) over the k_points of a BandResult: lower_edge,
        upper_edge [rad/s], relative_gap 2 (upper - lower) / (upper + lower), negative when the bands overlap,
        lower_k_index, upper_k_index (where the edges lie) and converged (every k). The edges are those of the given
        points, so a coarse set of k_points makes the gap too large."""
        n_below = int(n_below)
        if not 1 <= n_below < result.omega.shape[1]:
            raise ValueError(f'n_below must be 1 .. {result.omega.shape[1] - 1} (one band above it is needed), got '
                             f'{n_below}')
        below, above = result.omega[:, n_below - 1], result.omega[:, n_below]
        lower, upper = float(below.max()), float(above.min())
        converged = bool(np.all(result.converged))
        if not converged:
            SCRIPT_STRICT.warn('plane_wave: the gap is read from bands that did not all converge')
        return {'lower_edge': lower, 'upper_edge': upper,
                'relative_gap': 2.0 * (upper - lower) / (upper + lower) if upper + lower > 0.0 else 0.0,
                'lower_k_index': int(below.argmax()), 'upper_k_index': int(above.argmin()), 'converged': converged}

    def curl_fields(self, k_point, vectors, backend=None):
        """F_n = curl H_n [1/m] of vectors (n_bands, 2 N) at the k_point they belong to (BandResult.vectors): the
        cell-periodic part (without exp(-j k . r)) at the cells, a complex (n_bands, 3, nx, ny, nz) array on the
        backend. E_n = (1/eps) F_n / (j omega_n eps0).

        Normalisation: the cell average of |H_n|^2 is 1, and with <f | g> = sum_c conj(f(c)) . g(c) / N_cells
            <F_i | 1/eps | F_j> = delta_ij (omega_i / c0)^2.
        So the projected matrix has the derivative conj(F_i(c)) . dA . F_j(c) / N_cells by the inverse permittivity A of
        cell c, exactly (the basis does not depend on A)."""
        from ..core.backend import array_module, array_module_of, default_backend_name
        from .operator import launch_rows
        backend = default_backend_name() if backend is None else backend
        xp = array_module(backend)
        rows = vectors if array_module_of(vectors) is xp else xp.asarray(vectors)
        if rows.ndim != 2 or rows.shape[1] != 2 * self.n_cells or rows.dtype.kind != 'c':
            raise ValueError(f'vectors must be complex rows (n_bands, {2 * self.n_cells}) of this grid, got '
                             f'{rows.dtype} {rows.shape}')
        operator = self.operator(xp, launch_rows(self.n_cells, max(len(rows), 1), backend))
        operator.set_k(self._checked_k(np.reshape(k_point, (1, 3)))[0])
        return operator.curl_values(rows, -1j / self._length)
