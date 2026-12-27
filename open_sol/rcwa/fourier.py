"""Fourier side of the RCWA: the harmonic set (truncation by count, circular or rectangular, or by maximum orders) and
the convolution matrices of a permittivity raster with Laurent's rule, Li's factorisation rules or the normal-vector
rule.

Coefficients are those of the piecewise-constant raster itself (exact staircase coefficients: the DFT of the cell
values times exp(i pi p (1 - 1/N)) sinc(p / N) for the cell centres -P/2 + (i + 1/2) P / N), so they are exact for
every order whatever the raster size: no aliasing.

Factorisation (x = the axis of a 1D grating):
- 'li' 1D (Li 1996): eps_xx = [[1/eps]]^-1 (inverse rule: E_x is normal to the bar walls), eps_yy = eps_zz = [[eps]].
- 'li' 2D (Li 1997, the zigzag rules exact for boundaries parallel to x and y): eps_xx = inverse rule along x, then
  Laurent along y, eps_yy = inverse rule along y, then Laurent along x, eps_zz = [[eps]] (2D Laurent). Curved or
  oblique boundaries (circles, polygons) are staircased by the raster, which these rules then treat as aligned walls.
- 'normal' 2D (normal-vector rule, Popov and Neviere 2001, Schuster et al. 2007): only the field component normal to a
  wall takes the inverse rule, whatever the direction of the wall (below). 'normal' 1D: x is the normal, which is the
  rule of 'li': the same code path.
- 'laurent': every component [[eps]] (the slowly converging classic RCWA, kept for comparison).
E_z = [[eps]]^-1 D_z in every case (E_z is tangential to every wall).

Normal-vector rule: with a real periodic field n(x, y), |n| <= 1, that is the unit normal at every wall, split
E = n (n . E) + rest. The rest is continuous where eps jumps (Laurent: D = [[eps]] E); for the normal part D is
(inverse rule: D = [[1/eps]]^-1 E). With N_ab = [[n_a n_b]] and Delta = [[eps]] - [[1/eps]]^-1 (2D Laurent matrices):
    D_a = [[eps]] E_a - sum_b Delta N_ab E_b,    a, b in x, y.
Delta N is not Hermitian for a lossless layer (Delta and N_ab are, but they do not commute at a finite truncation), so
the symmetrised product is used, which has the same limit and conserves energy to round-off:
    eps_ab = [[eps]] delta_ab - (Delta N_ab + N_ab Delta) / 2,    eps_xy = eps_yx.
Delta acts only near the walls (the products of an untruncated series need no rule), so n may do anything elsewhere,
but its jumps would add slowly converging coefficients: it has to be smooth, and to fade out where no normal exists.
Where n = 0 the rule is Laurent's. Every rule converges to the same solution, that of the raster.

Normal field, from the raster alone (`normal_products`): u = eps / (|eps| + s), s the geometric mean of |eps| over the
cell, blurred by a periodic Gaussian of equal width in x and y [m]; v = grad u by FFT, and
    n_a n_b = f Re(v_a v_b*),    f = (1 - exp(-(g / d)^2)) / g,    g = |v_x|^2 + |v_y|^2,    d = NORMAL_FADE <g>.
Re(v_a v_b*) is the sum of the gradient tensors of Re u and Im u: of rank 1 at a wall between two media whatever their
(complex) values, and |n|^2 = 1 - exp(-(g / d)^2) <= 1. u instead of eps: it is bounded, so in a layer of several
materials a metal wall does not raise d above the g of the walls between dielectrics; it depends on ratios of eps
only; different eps have different u, so every wall is seen; and it has no pole or branch cut that the averaged cells
of a metal wall (eps passing near 0) could meet."""
import math
from dataclasses import dataclass

import numpy as np

FACTORIZATIONS = ('li', 'laurent', 'normal')
TRUNCATIONS = ('circular', 'rectangular')
_TIE_TOLERANCE = 1e-12   # relative: reciprocal-lattice norms within it of the cut are kept (symmetric order sets)
# Blur (Gaussian sigma) of the normal field / the smaller period. n is then ~1 within ~2 sigma of a wall (0.1 P), the
# reach of Delta at |order| <= 5; narrower: n fades inside that reach at low orders; wider: opposite walls closer than
# ~sigma, whose gradients have opposite signs, cancel more, and corners round off further out.
NORMAL_BLUR = 0.05
NORMAL_FADE = 0.05         # d / <g>: n fades out where |grad u|^2 falls below this fraction of its cell average
_CELLS_PER_BLUR = 2        # raster cells per sigma, at least: the Gaussian's spectrum is 3e-9 at the Nyquist order
_NO_NORMAL = 1e-8          # rms blurred gradient / (rms variation of u / sigma) below which FFT round-off (1e-16) shows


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
    eps_xx and eps_yy of the factorisation, the inverse of the Laurent eps_zz, and the couplings D_x = .. + eps_xy E_y,
    D_y = eps_yx E_x + .. of the normal-vector rule (None: the rule has none)."""
    eps_xx: np.ndarray
    eps_yy: np.ndarray
    eps_zz_inverse: np.ndarray
    eps_xy: object = None
    eps_yx: object = None


def convolution(raster, harmonics, factorization='li', periods=None) -> Convolution:
    """Convolution matrices of a complex permittivity raster ((nx,) for 1D, (nx, ny) for 2D). periods (Px, Py) [m]:
    needed by 'normal' in 2D only (its blur is isotropic in metres). 'normal' in 1D is 'li'."""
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
    if harmonics.dimensions == 1:     # 'li' and 'normal': x is the normal of every wall
        span = 2 * harmonics.max_m
        coefficients = staircase_coefficients(1.0 / raster, np.arange(-span, span + 1), 0)
        eps_xx = np.linalg.inv(coefficients[harmonics.m[:, None] - harmonics.m[None, :] + span])
        return Convolution(eps_xx, laurent, eps_zz_inverse)
    if factorization == 'normal':
        if periods is None or len(periods) != 2:
            raise ValueError(f"factorization 'normal' of a 2D raster needs periods (Px, Py) [m], got {periods!r}")
        delta = laurent - np.linalg.inv(_laurent(1.0 / raster, harmonics))
        n_xx, n_xy, n_yy = (_laurent(product, harmonics) for product in normal_products(raster, periods))
        eps_xy = -0.5 * (delta @ n_xy + n_xy @ delta)
        return Convolution(laurent - 0.5 * (delta @ n_xx + n_xx @ delta),
                           laurent - 0.5 * (delta @ n_yy + n_yy @ delta), eps_zz_inverse, eps_xy, eps_xy)
    eps_xx = _li_inverse_then_laurent(1.0 / raster, harmonics.m, harmonics.n)
    eps_yy = _li_inverse_then_laurent((1.0 / raster).T, harmonics.n, harmonics.m)
    return Convolution(eps_xx, eps_yy, eps_zz_inverse)


def normal_products(raster, periods):
    """(n_x n_x, n_x n_y, n_y n_y) of the smooth normal field (module header) of a complex 2D raster without zeros,
    periods (Px, Py) [m]: real cell values on the raster, its cells subdivided where they do not resolve the blur
    (the same structure). ValueError when the pattern is too fine for a normal field."""
    varies = (bool(np.any(raster != raster[:1])), bool(np.any(raster != raster[:, :1])))
    if not any(varies):     # no wall: Delta = 0, any n is exact
        return (np.zeros(raster.shape),) * 3
    # an axis along which nothing varies sets no length: its period and cell count are arbitrary
    blur = NORMAL_BLUR * min(period for period, varying in zip(periods, varies) if varying)
    magnitude = np.abs(raster)
    level = raster / (magnitude + np.exp(np.mean(np.log(magnitude))))
    variance = float(np.var(level))
    for axis, (period, varying) in enumerate(zip(periods, varies)):
        parts = math.ceil(_CELLS_PER_BLUR * period / (level.shape[axis] * blur)) if varying else 1
        if parts > 1:
            level = np.repeat(level, parts, axis=axis)
    spectrum = np.fft.fft2(level)
    derivatives = []
    for axis, period in enumerate(periods):
        cells = level.shape[axis]
        shape = (-1, 1) if axis == 0 else (1, -1)
        wave = 2.0 * math.pi * np.fft.fftfreq(cells, d=period / cells)
        spectrum *= np.exp(-0.5 * (blur * wave) ** 2).reshape(shape)
        if cells % 2 == 0:
            wave[cells // 2] = 0.0      # the unpaired Nyquist order: keeps Re u and Im u apart in the gradient
        derivatives.append(1j * wave.reshape(shape))
    v_x, v_y = (np.fft.ifft2(derivative * spectrum) for derivative in derivatives)
    xx, yy = v_x.real ** 2 + v_x.imag ** 2, v_y.real ** 2 + v_y.imag ** 2
    xy = v_x.real * v_y.real + v_x.imag * v_y.imag
    square = xx + yy
    mean = float(np.mean(square))
    if not mean > (_NO_NORMAL / blur) ** 2 * variance:
        raise ValueError("factorization 'normal': the raster varies too finely for a normal field (the blur of "
                         f'{blur:.3g} m, {NORMAL_BLUR:g} of the smaller period, leaves no gradient); take the period '
                         "of the fine pattern as the lattice period, or factorization 'li'")
    fade = NORMAL_FADE * mean
    ratio = square / fade
    # (1 - exp(-ratio^2)) / ratio -> ratio at 0
    weight = np.divide(-np.expm1(-ratio * ratio), ratio, out=np.zeros_like(ratio), where=ratio > 0.0) / fade
    return xx * weight, xy * weight, yy * weight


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
