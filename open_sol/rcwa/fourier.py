"""Fourier side of the RCWA: the harmonic set (truncation by count, circular or rectangular, or by maximum orders) and
the convolution matrices of a permittivity raster with Laurent's rule or Li's factorisation rules.

Coefficients are those of the piecewise-constant raster itself (exact staircase coefficients: the DFT of the cell
values times exp(i pi p (1 - 1/N)) sinc(p / N) for the cell centres -P/2 + (i + 1/2) P / N), so they are exact for
every order whatever the raster size: no aliasing.

Factorisation (x = the axis of a 1D grating):
- 'li' 1D (Li 1996): eps_xx = [[1/eps]]^-1 (inverse rule: E_x is normal to the bar walls), eps_yy = eps_zz = [[eps]].
- 'li' 2D (Li 1997, the zigzag rules exact for boundaries parallel to x and y): eps_xx = inverse rule along x, then
  Laurent along y, eps_yy = inverse rule along y, then Laurent along x, eps_zz = [[eps]] (2D Laurent). Curved or
  oblique boundaries (circles, polygons) are staircased by the raster, which these rules then treat as aligned walls;
  the normal-vector method is not built.
- 'laurent': every component [[eps]] (the slowly converging classic RCWA, kept for comparison).
E_z = [[eps]]^-1 D_z in every case (E_z is tangential to every wall)."""
import math
from dataclasses import dataclass

import numpy as np

FACTORIZATIONS = ('li', 'laurent')
TRUNCATIONS = ('circular', 'rectangular')
_TIE_TOLERANCE = 1e-12   # relative: reciprocal-lattice norms within it of the cut are kept (symmetric order sets)


@dataclass(frozen=True, eq=False)
class Harmonics:
    """Kept diffraction orders (m along x, n along y; n = 0 for 1D), sorted by m then n; `zero` = index of (0, 0)."""
    m: np.ndarray
    n: np.ndarray
    zero: int
    dimensions: int

    @property
    def count(self) -> int:
        return int(self.m.size)

    @property
    def max_m(self) -> int:
        return int(np.max(np.abs(self.m)))

    @property
    def max_n(self) -> int:
        return int(np.max(np.abs(self.n)))

    def index(self, m, n=0) -> int:
        """Index of order (m, n); KeyError when it was truncated away."""
        found = np.flatnonzero((self.m == int(m)) & (self.n == int(n)))
        if found.size != 1:
            raise KeyError(f'order ({m}, {n}) is not among the {self.count} kept harmonics')
        return int(found[0])


def make_harmonics(dimensions, periods, harmonics, truncation='circular') -> Harmonics:
    """Harmonic set: `harmonics` an int count (at least that many orders, ties of the reciprocal-lattice norm
    included so the set is symmetric: Euclidean norm for 'circular', max norm for 'rectangular'; 1D: orders -M..M with
    M = count // 2) or a tuple of maximum |order| per axis ((M,) or (Mx, My): a rectangular box)."""
    if isinstance(harmonics, (tuple, list)):
        if len(harmonics) != dimensions:
            raise ValueError(f'harmonics as maximum orders needs {dimensions} value(s) for a {dimensions}D grating, '
                             f'got {harmonics!r}')
        maxima = []
        for value in harmonics:
            if isinstance(value, bool) or int(value) != value or value < 0:
                raise ValueError(f'maximum orders must be integers >= 0, got {harmonics!r}')
            maxima.append(int(value))
        if dimensions == 1:
            m, n = np.arange(-maxima[0], maxima[0] + 1), None
        else:
            grid_m, grid_n = np.meshgrid(np.arange(-maxima[0], maxima[0] + 1), np.arange(-maxima[1], maxima[1] + 1),
                                         indexing='ij')
            m, n = grid_m.ravel(), grid_n.ravel()
    else:
        if isinstance(harmonics, bool) or int(harmonics) != harmonics or harmonics < 1:
            raise ValueError(f'harmonics must be a count >= 1 or a tuple of maximum orders, got {harmonics!r}')
        if truncation not in TRUNCATIONS:
            raise ValueError(f'truncation must be one of {TRUNCATIONS}, got {truncation!r}')
        count = int(harmonics)
        if dimensions == 1:
            m, n = np.arange(-(count // 2), count // 2 + 1), None
        else:
            m, n = _counted_orders(periods, count, truncation)
    m = np.asarray(m, dtype=np.int64)
    n = np.zeros_like(m) if n is None else np.asarray(n, dtype=np.int64)
    order = np.lexsort((n, m))
    m, n = m[order], n[order]
    zero = np.flatnonzero((m == 0) & (n == 0))
    return Harmonics(m=m, n=n, zero=int(zero[0]), dimensions=dimensions)


def _counted_orders(periods, count, truncation):
    """(m, n) of the `count` lowest reciprocal-lattice norms (ties included) of a 2D rectangular lattice."""
    px, py = periods
    radius = math.sqrt(count / (px * py))   # >= the needed radius in both norms; doubled until the box holds the ball
    while True:
        box_m, box_n = int(math.ceil(radius * px)) + 1, int(math.ceil(radius * py)) + 1
        grid_m, grid_n = np.meshgrid(np.arange(-box_m, box_m + 1), np.arange(-box_n, box_n + 1), indexing='ij')
        grid_m, grid_n = grid_m.ravel(), grid_n.ravel()
        if truncation == 'circular':
            norms = np.hypot(grid_m / px, grid_n / py)
        else:
            norms = np.maximum(np.abs(grid_m) / px, np.abs(grid_n) / py)
        cut = np.sort(norms)[count - 1] * (1.0 + _TIE_TOLERANCE)
        if cut < (box_m + 1) / px and cut < (box_n + 1) / py:
            keep = norms <= cut
            return grid_m[keep], grid_n[keep]
        radius *= 2.0


def staircase_coefficients(values, orders, axis):
    """Exact Fourier coefficients c_p = (1/P) int f exp(-i 2 pi p x / P) dx of the piecewise-constant cell values
    along `axis` at the integer orders (that axis replaced by len(orders))."""
    values = np.asarray(values)
    cells = values.shape[axis]
    orders = np.asarray(orders, dtype=np.int64)
    dft = np.fft.fft(values, axis=axis) / cells
    correction = np.exp(1j * np.pi * orders * (1.0 - 1.0 / cells)) * np.sinc(orders / cells)
    shape = [1] * values.ndim
    shape[axis] = orders.size
    return np.take(dft, orders % cells, axis=axis) * correction.reshape(shape)


@dataclass(frozen=True, eq=False)
class Convolution:
    """Convolution matrices (nh, nh) of one patterned layer at one wavelength (solver convention, lossy Im > 0):
    eps_xx and eps_yy of the factorisation and the inverse of the Laurent eps_zz."""
    eps_xx: np.ndarray
    eps_yy: np.ndarray
    eps_zz_inverse: np.ndarray


def convolution(raster, harmonics, factorization='li') -> Convolution:
    """Convolution matrices of a complex permittivity raster ((nx,) for 1D, (nx, ny) for 2D)."""
    if factorization not in FACTORIZATIONS:
        raise ValueError(f'factorization must be one of {FACTORIZATIONS}, got {factorization!r}')
    raster = np.asarray(raster, dtype=np.complex128)
    if raster.ndim != harmonics.dimensions:
        raise ValueError(f'a {harmonics.dimensions}D grating needs a {harmonics.dimensions}D raster, got shape '
                         f'{raster.shape}')
    if np.any(raster == 0.0):
        raise ValueError('a permittivity of exactly 0 has no inverse-rule coefficients')
    laurent = _laurent(raster, harmonics)
    eps_zz_inverse = np.linalg.inv(laurent)
    if factorization == 'laurent':
        return Convolution(laurent, laurent, eps_zz_inverse)
    if harmonics.dimensions == 1:
        span = 2 * harmonics.max_m
        coefficients = staircase_coefficients(1.0 / raster, np.arange(-span, span + 1), 0)
        eps_xx = np.linalg.inv(coefficients[harmonics.m[:, None] - harmonics.m[None, :] + span])
        return Convolution(eps_xx, laurent, eps_zz_inverse)
    eps_xx = _li_inverse_then_laurent(1.0 / raster, harmonics.m, harmonics.n)
    eps_yy = _li_inverse_then_laurent((1.0 / raster).T, harmonics.n, harmonics.m)
    return Convolution(eps_xx, eps_yy, eps_zz_inverse)


def _laurent(raster, harmonics):
    """[[eps]]: entry (i, k) = coefficient of order (m_i - m_k, n_i - n_k)."""
    span_m = 2 * harmonics.max_m
    difference_m = harmonics.m[:, None] - harmonics.m[None, :] + span_m
    coefficients = staircase_coefficients(raster, np.arange(-span_m, span_m + 1), 0)
    if harmonics.dimensions == 1:
        return coefficients[difference_m]
    span_n = 2 * harmonics.max_n
    coefficients = staircase_coefficients(coefficients, np.arange(-span_n, span_n + 1), 1)
    return coefficients[difference_m, harmonics.n[:, None] - harmonics.n[None, :] + span_n]


def _li_inverse_then_laurent(inverse_raster, inner, outer):
    """Li's rule for the component normal to walls across the first raster axis: per raster line along the second
    axis the inverse of the Toeplitz matrix of 1/eps along the first, then Laurent's rule of those matrices along the
    second. inner / outer = the orders of each harmonic along the first / second axis."""
    max_inner, max_outer = int(np.max(np.abs(inner))), int(np.max(np.abs(outer)))
    span = 2 * max_inner
    local = np.arange(-max_inner, max_inner + 1)
    # identical raster lines share one inversion (rectangles give few distinct lines)
    lines, line_of = np.unique(inverse_raster.T, axis=0, return_inverse=True)
    coefficients = staircase_coefficients(lines, np.arange(-span, span + 1), 1)     # (lines, 2 span + 1)
    toeplitz = coefficients[:, local[:, None] - local[None, :] + span]             # (lines, d, d)
    inverses = np.linalg.inv(toeplitz)[np.asarray(line_of).ravel()]                 # (second-axis cells, d, d)
    span_outer = 2 * max_outer
    outer_coefficients = staircase_coefficients(inverses, np.arange(-span_outer, span_outer + 1), 0)
    return outer_coefficients[outer[:, None] - outer[None, :] + span_outer, inner[:, None] + max_inner,
                              inner[None, :] + max_inner]
