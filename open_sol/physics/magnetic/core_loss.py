"""Iron (core) loss post-processing of the magnetic types: Steinmetz, iGSE and Bertotti loss densities from the local
flux density, for the time-harmonic types (magnetic_fields_ac, magnetic_fields_ac_3d: the polarisation ellipse of the
B phasor at the frequency) and the transient types (magnetic_fields_transient: the in-plane B(t)
waveform per element, magnetic_fields_transient_3d: the 3D one, over consecutive windows of a given period). Numpy
only (no cupy, no scipy); the feature vocabulary is in definition_core_loss.py.

Loss models (f [Hz], B_peak [T], k_h / k_c / k_e [W/m^3] the densities at 1 Hz and 1 T, alpha, beta [1]):
    steinmetz   p = k_h f^alpha B_peak^beta
    igse        p = k_i |dB/dt|^alpha dB_pp^(beta - alpha) averaged over the period, k_i = k_h / ((2 pi)^alpha
                m(alpha) 2^(beta - alpha)), m(p) = <|cos|^p> = Gamma((p + 1) / 2) / (sqrt(pi) Gamma(p / 2 + 1))
                (Venkatachalam et al., IEEE COMPEL 2002): equals steinmetz on a sine
    bertotti    hysteresis (igse) + classical k_c <(dB/dt)^2> / (2 pi^2) + excess
                k_e <|dB/dt|^1.5> / ((2 pi)^1.5 m(1.5)): on a sine k_h f^alpha B^beta + k_c f^2 B^2 + k_e f^1.5 B^1.5
In the time domain steinmetz takes f = 1 / (window length, the period) and B_peak = dB_pp / 2 (the waveform shape
ignored) while igse and bertotti integrate the waveform, |dB/dt| the length of the vector rate.

A phasor vector traces a planar ellipse, semi-axes a >= b (2 or 3 components), B(t) = a u cos wt + b v sin wt with u, v
orthonormal: dB_pp = 2 a, and <|dB/dt|^p> = w^p <(a^2 sin^2 wt + b^2 cos^2 wt)^(p/2)>, so the same formulas give
    steinmetz   k_h f^alpha a^beta (the major axis only)
    igse        k_h f^alpha a^beta g(b / a, alpha), also the bertotti hysteresis
    classical   k_c f^2 (a^2 + b^2) = k_c f^2 sum |B_i|^2
    excess      k_e f^1.5 a^1.5 g(b / a, 1.5)
g(r, p) = 2F1(-p/2, 1/2; 1; 1 - r^2) / m(p) (`ellipse_factor`): 1 for an alternating field, 1 / m(p) for a circular one.
Not modelled in either domain: the drop of the rotational hysteresis loss near saturation (the hysteresis term keeps
growing as B^beta); the vector Jiles-Atherton model of the transient types has it."""
import math
from dataclasses import dataclass, field

import numpy as np

CORE_LOSS_MODELS = ('steinmetz', 'igse', 'bertotti')
CORE_LOSS_COMPONENTS = ('hysteresis', 'classical', 'excess')
EXCESS_POWER = 1.5
_ELLIPSE_TERMS = 16   # series terms of ellipse_factor
# directions of the projections whose peak-to-peak spans w(d) give the trajectory diameter dB_pp = max_d w(d) of an
# in-plane B(t), refined by a parabola through the largest span and its two neighbours (w has period 180 deg): exact
# for B along a multiple of 180 / _DIRECTIONS deg, ~3e-5 relative otherwise for a straight trajectory (w = L |cos|)
_DIRECTIONS = 16
# 3D: the same spans on a (theta, phi) grid of the half sphere, d = (sin theta cos phi, sin theta sin phi, cos theta),
# theta_j = j pi / _POLAR_DIRECTIONS (great circles through z: pi-periodic in theta at fixed phi), phi_k = k pi /
# _AZIMUTH_DIRECTIONS (even: the pole's two perpendicular meridians); row j = 0 is +z for every k, stored once. The
# diameter adds the parabolic vertex corrections along the peak's meridian and its latitude (at the pole along the
# meridians phi_k and phi_k + 90 deg): exact for B along a grid direction (the axes, multiples of 22.5 deg in the
# coordinate planes), ~1e-4 .. 1e-3 relative otherwise for a straight trajectory (w = L |cos|); larger for an elliptic
# one between the grid directions (the mixed meridian-latitude curvature of w is left out)
_POLAR_DIRECTIONS = 8
_AZIMUTH_DIRECTIONS = 8
_WINDOW_SLACK = 1e-9    # relative: a window closes at the first step whose accumulated time reaches (1 - slack) period
CORE_LOSS_STEP_CALLS = 20    # numpy calls of TimeDomainCoreLoss.accept without a close (run-time estimates)
CORE_LOSS_CLOSE_CALLS = 60   # those of one _close
CORE_LOSS_POINTS = 256       # core_loss_samples: points per period, at least, ...
CORE_POINTS_PER_ORDER = 16   # ... and per cycle of the highest order


def core_loss_samples(highest, n_time) -> int:
    """Points per period at which periodic_fem3d sums the harmonics of B (highest: the largest order) for the loss
    windows, at least the n_time of its B-H laws: the chords through them give the mean square rate of order k low by
    (pi k / n)^2 / 3, 1.3 % at the highest order, 5e-5 at the fundamental."""
    return max(int(n_time), CORE_POINTS_PER_ORDER * int(highest), CORE_LOSS_POINTS)


def mean_abs_cos_power(power) -> float:
    """<|cos theta|^p> over a period = Gamma((p + 1) / 2) / (sqrt(pi) Gamma(p / 2 + 1))."""
    power = float(power)
    return math.gamma(0.5 * (power + 1.0)) / (math.sqrt(math.pi) * math.gamma(0.5 * power + 1.0))


def peak_flux_density(components) -> np.ndarray:
    """Major semi-axis of the polarisation ellipse of a phasor vector (complex component arrays, exp(+j omega t) peak
    amplitudes): max_t |Re(B exp(j omega t))| = sqrt((sum |B_i|^2 + |sum B_i^2|) / 2)."""
    squares, products = _ellipse_sums(components)
    return np.sqrt(np.maximum(0.5 * (squares + products), 0.0))


def _ellipse_sums(components) -> tuple:
    """(sum |B_i|^2, |sum B_i^2|) = (a^2 + b^2, a^2 - b^2) of a phasor vector, a >= b its ellipse's semi-axes."""
    return (sum(np.abs(component) ** 2 for component in components),
            np.abs(sum(component * component for component in components)))


def _ellipse_series(power) -> list:
    """The _ELLIPSE_TERMS + 1 coefficients of h^n in ellipse_factor for one power: binom(p/2, n)^2 / m(p), the last one
    the whole remaining tail (their sum is 2^p, Gauss' value at h = 1)."""
    mean = mean_abs_cos_power(power)
    coefficients, binomial = [], 1.0
    for n in range(_ELLIPSE_TERMS):
        coefficients.append(binomial * binomial / mean)
        binomial *= (0.5 * power - n) / (n + 1.0)
    return [*coefficients, 2.0 ** power - sum(coefficients)]


def ellipse_factor(ratio, power) -> np.ndarray:
    """g = <|dB/dt|^p> of an elliptic B(t) over that of the alternating field of the same major axis, ratio = b / a in
    [0, 1] of shape (n,) or (n, points), power p >= 0 a scalar or per item (n,); 1 for p = 0.

    With a^2 cos^2 + b^2 sin^2 = |(a + b) / 2 + (a - b) / 2 exp(2 j wt)|^2 the mean is ((a + b) / 2)^p sum_n
    binom(p/2, n)^2 h^n, h = ((a - b) / (a + b))^2: a power series with fast falling coefficients (~n^-(p + 2)), so one
    Horner pass serves every point and any alpha, where hyp2f1 per point costs far more and a phase average converges
    slowly for b << a. The tail is lumped into the last term: exact at b = 0 and b = a, for every b when p is an even
    integer up to 2 _ELLIPSE_TERMS, else at most ~1e-4 high (p < 1), 2e-5 (p = 1), 3e-6 (p = 1.5), far below the
    spread of loss data."""
    ratio = np.asarray(ratio, dtype=np.float64)
    power = np.atleast_1d(np.asarray(power, dtype=np.float64))
    expand = (slice(None),) + (None,) * (ratio.ndim - 1)
    distinct, index = np.unique(power, return_inverse=True)   # few: one alpha per region
    table = np.array([_ellipse_series(float(p)) for p in distinct])
    h = ((1.0 - ratio) / (1.0 + ratio)) ** 2
    total = table[index, _ELLIPSE_TERMS][expand] * h
    for n in range(_ELLIPSE_TERMS - 1, 0, -1):
        total += table[index, n][expand]
        total *= h
    total += table[index, 0][expand]
    return (0.5 * (1.0 + ratio)) ** power[expand] * total


@dataclass(frozen=True)
class CoreLossParameters:
    """One material's loss model and coefficients (W/m^3 at 1 Hz and 1 T); period [s] of the time-domain windows
    (transient type only, None for the phasor types)."""
    model: str
    k_h: float
    alpha: float
    beta: float
    k_c: float = 0.0
    k_e: float = 0.0
    period: float = None

    def __post_init__(self):
        if self.model not in CORE_LOSS_MODELS:
            raise ValueError(f"core loss model must be one of {', '.join(CORE_LOSS_MODELS)}, got {self.model!r}")
        for name in ('k_h', 'k_c', 'k_e'):
            value = float(getattr(self, name))
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f'core loss {name} must be finite and >= 0, got {value}')
        alpha, beta = float(self.alpha), float(self.beta)
        if not (math.isfinite(alpha) and alpha >= 0.0):
            raise ValueError(f'core loss alpha must be finite and >= 0, got {alpha}')
        if not (math.isfinite(beta) and beta > 0.0):
            raise ValueError(f'core loss beta must be finite and > 0, got {beta}')
        if self.period is not None and not (math.isfinite(float(self.period)) and float(self.period) > 0.0):
            raise ValueError(f'core loss period must be finite and > 0 s, got {self.period}')

    @property
    def igse_coefficient(self) -> float:
        """k_i of the iGSE hysteresis term."""
        return self.k_h / ((2.0 * math.pi) ** self.alpha * mean_abs_cos_power(self.alpha)
                           * 2.0 ** (self.beta - self.alpha))


@dataclass(eq=False)
class CoreLossRegion:
    """One core_loss feature: its items (cells / elements, host int indices), parameters and the totals of the latest
    evaluation [W] (planar 2D per m of length or per thickness as the physics reports its losses)."""
    name: str
    items: np.ndarray
    parameters: CoreLossParameters
    totals: dict = field(default_factory=lambda: {key: 0.0 for key in CORE_LOSS_COMPONENTS})

    @property
    def loss(self) -> float:
        return float(sum(self.totals.values()))


class CoreLossSet:
    """The core_loss regions of one physics over n_items cells / elements (disjoint, non-empty): per-item parameter
    arrays for vectorised densities and the per-region totals."""

    def __init__(self, n_items, label):
        self.n_items = int(n_items)
        self.label = label
        self.regions = []
        self.region_of = np.full(self.n_items, -1, dtype=np.int64)

    def __bool__(self):
        return bool(self.regions)

    def add(self, name, mask, parameters) -> CoreLossRegion:
        """A region on the host bool mask (n_items,); overlapping another region or empty: ValueError."""
        mask = np.asarray(mask, dtype=bool).reshape(-1)
        if mask.size != self.n_items:
            raise ValueError(f"{self.label}: core_loss '{name}' mask has {mask.size} items, expected {self.n_items}")
        items = np.flatnonzero(mask)
        if items.size == 0:
            raise ValueError(f"{self.label}: core_loss '{name}' selects no cell or element of the solve")
        taken = self.region_of[items] >= 0
        if taken.any():
            other = self.regions[int(self.region_of[items[taken][0]])].name
            raise ValueError(f"{self.label}: core_loss '{name}' overlaps core_loss '{other}' ({int(taken.sum())} "
                             'items): one loss model per cell or element')
        if any(region.name == name for region in self.regions):
            raise ValueError(f"{self.label}: two core_loss features named '{name}'")
        self.region_of[items] = len(self.regions)
        region = CoreLossRegion(name, items, parameters)
        self.regions.append(region)
        return region

    @property
    def items(self) -> np.ndarray:
        """Indices of every item of a region (ascending)."""
        return np.flatnonzero(self.region_of >= 0)

    def parameter_arrays(self, items, padded=False) -> dict:
        """{k_h, alpha, beta, k_c, k_e, k_i, bertotti (0 / 1), steinmetz (0 / 1)} per item (float64); padded: items
        outside every region get zero coefficients (alpha = beta = 1), else they raise."""
        regions = self.region_of[items]
        if not padded and (regions < 0).any():
            raise ValueError(f'{self.label}: core-loss parameters asked for items outside every region')

        def table(value, outside):   # index -1 (no region) picks the appended row
            return np.array([value(region.parameters) for region in self.regions] + [outside],
                            dtype=np.float64)[regions]
        return {'k_h': table(lambda p: p.k_h, 0.0), 'alpha': table(lambda p: p.alpha, 1.0),
                'beta': table(lambda p: p.beta, 1.0), 'k_c': table(lambda p: p.k_c, 0.0),
                'k_e': table(lambda p: p.k_e, 0.0), 'k_i': table(lambda p: p.igse_coefficient, 0.0),
                'bertotti': table(lambda p: float(p.model == 'bertotti'), 0.0),
                'steinmetz': table(lambda p: float(p.model == 'steinmetz'), 0.0)}

    def harmonic_densities(self, parameters, components, frequency) -> tuple:
        """(hysteresis, classical, excess) [W/m^3] of the B phasor components (2 or 3 complex arrays of shape (n,) or
        (n, points), peak amplitudes [T]; parameters of parameter_arrays for the n items) at frequency [Hz]: the
        time-domain formulas on the polarisation ellipse (module docstring)."""
        squares, products = _ellipse_sums(components)
        peak = np.sqrt(np.maximum(0.5 * (squares + products), 0.0))
        # b / a, 0 without a field; round-off leaves up to ~1e-8 on an alternating field, harmless: ellipse_factor is
        # flat at 0, and the classical term reads a^2 + b^2 itself
        ratio = np.sqrt(np.maximum(0.5 * (squares - products), 0.0)) / np.where(peak > 0.0, peak, 1.0)
        expand = (slice(None),) + (None,) * (peak.ndim - 1)
        alpha, beta = parameters['alpha'], parameters['beta'][expand]
        f = float(frequency)
        hysteresis = parameters['k_h'][expand] * f ** alpha[expand] * peak ** beta
        waveform = (parameters['steinmetz'] == 0.0) & (parameters['k_h'] > 0.0)
        if waveform.any():
            hysteresis *= np.where(waveform[expand], ellipse_factor(ratio, alpha), 1.0)
        classical = (parameters['bertotti'] * parameters['k_c'])[expand] * f ** 2 * squares
        k_e = parameters['bertotti'] * parameters['k_e']
        excess = np.zeros(peak.shape)
        if (k_e > 0.0).any():
            excess = k_e[expand] * (f * peak) ** EXCESS_POWER * ellipse_factor(ratio, EXCESS_POWER)
        return hysteresis, classical, excess

    def set_totals(self, items, component_integrals, factor=1.0) -> None:
        """Region totals from per-item integrals (3, n) of the components (item order of `items`, every item in a
        region) x factor."""
        regions = self.region_of[items]
        if (regions < 0).any():
            raise ValueError(f'{self.label}: core-loss totals given for items outside every region')
        count = len(self.regions)
        for key, integral in zip(CORE_LOSS_COMPONENTS, component_integrals):
            sums = np.bincount(regions, weights=np.asarray(integral, dtype=np.float64), minlength=count)
            for region, value in zip(self.regions, sums):
                region.totals[key] = float(factor * value)

    def clear_totals(self) -> None:
        for region in self.regions:
            region.totals = {key: 0.0 for key in CORE_LOSS_COMPONENTS}


def _vertex(centre, before, after) -> np.ndarray:
    """Parabolic vertex correction (w_- - w_+)^2 / (8 (2 w_0 - w_- - w_+)) of a largest sample w_0 between two
    equally spaced neighbours (0 where not curved down)."""
    curvature = 2.0 * centre - before - after
    curved = curvature > 0.0
    return np.where(curved, (before - after) ** 2 / (8.0 * np.where(curved, curvature, 1.0)), 0.0)


def _diameter(widths) -> np.ndarray:
    """(m,) trajectory diameters from the (m, _DIRECTIONS) projection spans: the largest span plus the vertex
    correction through its neighbours."""
    rows = np.arange(widths.shape[0])
    peak = np.argmax(widths, axis=1)
    centre = widths[rows, peak]
    return centre + _vertex(centre, widths[rows, (peak - 1) % _DIRECTIONS], widths[rows, (peak + 1) % _DIRECTIONS])


def _sphere_directions() -> tuple:
    """((3, D) distinct unit directions of the half-sphere grid, (_POLAR_DIRECTIONS, _AZIMUTH_DIRECTIONS) int64 grid
    -> column), D = 1 + (_POLAR_DIRECTIONS - 1) _AZIMUTH_DIRECTIONS; row 0 (theta 0) is column 0 (+z)."""
    polar = np.arange(1, _POLAR_DIRECTIONS) * (math.pi / _POLAR_DIRECTIONS)
    azimuth = np.arange(_AZIMUTH_DIRECTIONS) * (math.pi / _AZIMUTH_DIRECTIONS)
    theta, phi = (values.reshape(-1) for values in np.meshgrid(polar, azimuth, indexing='ij'))
    directions = np.concatenate([np.array([[0.0], [0.0], [1.0]]),
                                 np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])],
                                axis=1)
    grid = np.zeros((_POLAR_DIRECTIONS, _AZIMUTH_DIRECTIONS), dtype=np.int64)
    grid[1:] = 1 + np.arange(theta.size).reshape(_POLAR_DIRECTIONS - 1, _AZIMUTH_DIRECTIONS)
    return directions, grid


def _diameter_3d(widths, grid) -> np.ndarray:
    """(m,) trajectory diameters from the (m, D) projection spans on the half-sphere grid (_sphere_directions): the
    largest span plus the vertex corrections along its meridian (theta +- step at its phi; theta wraps with period
    pi) and along its latitude (phi +- step; phi wraps at pi onto theta -> pi - theta), at the pole along the
    meridians phi_k and phi_k + 90 deg."""
    polar, azimuth = grid.shape
    spans = widths[:, grid]   # (m, polar, azimuth)
    count = spans.shape[0]
    rows = np.arange(count)
    j, k = np.divmod(np.argmax(spans.reshape(count, -1), axis=1), azimuth)
    centre = spans[rows, j, k]
    meridian = _vertex(centre, spans[rows, (j - 1) % polar, k], spans[rows, (j + 1) % polar, k])
    mirrored = (polar - j) % polar   # (theta, phi +- pi) = -(pi - theta, phi)
    left = spans[rows, np.where(k == 0, mirrored, j), (k - 1) % azimuth]
    right = spans[rows, np.where(k == azimuth - 1, mirrored, j), (k + 1) % azimuth]
    across = (k + azimuth // 2) % azimuth
    pole = _vertex(centre, spans[rows, polar - 1, across], spans[rows, 1, across])
    return centre + meridian + np.where(j == 0, pole, _vertex(centre, left, right))


def waveform_densities(parameters, swing, mean_alpha, mean_square, mean_excess, duration) -> tuple:
    """(hysteresis, classical, excess) [W/m^3] of the module's time-domain formulas per item (parameters of
    parameter_arrays) from one period of B(t): its peak-to-peak swing dB_pp [T], the means over the period of
    |dB/dt|^alpha, (dB/dt)^2 and |dB/dt|^1.5, and the period duration [s]. A swing of 0 has no hysteresis loss."""
    p = parameters
    alpha, beta = p['alpha'], p['beta']
    steinmetz = p['k_h'] * duration ** -alpha * (0.5 * swing) ** beta
    positive = swing > 0.0
    igse = np.where(positive, p['k_i'] * np.where(positive, swing, 1.0) ** (beta - alpha) * mean_alpha, 0.0)
    classical = p['bertotti'] * p['k_c'] * mean_square / (2.0 * math.pi ** 2)
    excess = (p['bertotti'] * p['k_e'] * mean_excess
              / ((2.0 * math.pi) ** EXCESS_POWER * mean_abs_cos_power(EXCESS_POWER)))
    return np.where(p['steinmetz'] > 0.0, steinmetz, igse), classical, excess


class TimeDomainCoreLoss:
    """Window accumulator of the transient types over the region items' B per accepted step (components 2: the
    in-plane B of magnetic_fields_transient; 3: the element-mean B of magnetic_fields_transient_3d): int |dB/dt|^alpha
    dt, int (dB/dt)^2 dt, int |dB/dt|^1.5 dt (per step |B - B_prev| / dt, exact for B piecewise linear in time) and the
    extreme projections on fixed directions (2D: _DIRECTIONS in the plane, 3D: the half-sphere grid) whose spans give
    the trajectory diameter dB_pp; each region closes its windows every `period` (accumulated step time) and then
    publishes the window's mean densities, which hold until its next window closes (0 before the first)."""

    def __init__(self, core_set: CoreLossSet, items, components=2):
        if components == 2:
            angles = np.arange(_DIRECTIONS) * (math.pi / _DIRECTIONS)
            self._directions = np.stack([np.cos(angles), np.sin(angles)])   # (2, D)
            self._grid = None
        elif components == 3:
            self._directions, self._grid = _sphere_directions()   # (3, D), the (theta, phi) grid
        else:
            raise ValueError(f'{core_set.label}: core-loss windows need 2 or 3 B components, got {components}')
        self.components = components
        self.set = core_set
        self.items = np.asarray(items, dtype=np.int64)
        self.parameters = core_set.parameter_arrays(self.items)
        regions = core_set.region_of[self.items]
        self._regions = regions
        self.periods = np.array([region.parameters.period for region in core_set.regions], dtype=np.float64)
        if not np.isfinite(self.periods).all():
            raise ValueError(f'{core_set.label}: every transient core_loss needs a period > 0 s')
        self.densities = np.zeros((len(CORE_LOSS_COMPONENTS), self.items.size))   # latest closed windows
        self.reset(np.zeros((self.items.size, components)))

    def reset(self, flux) -> None:
        """Empty windows starting at flux (n, components) [T] (the start of the run: B at rest), densities 0."""
        count = self.items.size
        self._check_shape(flux, 'reset')
        self._sum_alpha = np.zeros(count)
        self._sum_square = np.zeros(count)
        self._sum_excess = np.zeros(count)
        projection = flux @ self._directions
        self._maximum, self._minimum = projection.copy(), projection.copy()
        self._window_time = np.zeros(len(self.set.regions))
        self.densities[...] = 0.0
        self.set.clear_totals()

    def state(self) -> dict:
        return {name: getattr(self, name).copy() for name in ('_sum_alpha', '_sum_square', '_sum_excess', '_maximum',
                                                              '_minimum', '_window_time', 'densities')}

    def restore(self, state) -> None:
        for name, value in state.items():
            setattr(self, name, value.copy())

    def _check_shape(self, flux, what) -> None:
        if flux.shape != (self.items.size, self.components):
            raise ValueError(f'{self.set.label}: core-loss {what} got B of shape {flux.shape}, expected '
                             f'({self.items.size}, {self.components})')

    def accept(self, flux, previous, dt, weights) -> bool:
        """Add one accepted step (flux, previous: (n, components) B at its end and start, dt [s]); close the windows
        of the regions whose period is reached: their densities and totals (weights (n,) integrate a density over each
        item: area x thickness, volume, times the mirror images). True when a window closed."""
        self._check_shape(flux, 'step')
        self._check_shape(previous, 'step start')
        change = flux - previous
        rate = np.sqrt(np.einsum('nc,nc->n', change, change)) / dt
        alpha = self.parameters['alpha']
        self._sum_alpha += rate ** alpha * dt
        self._sum_square += rate ** 2 * dt
        self._sum_excess += rate ** EXCESS_POWER * dt
        projection = flux @ self._directions
        np.maximum(self._maximum, projection, out=self._maximum)
        np.minimum(self._minimum, projection, out=self._minimum)
        self._window_time += dt
        closing = self._window_time >= self.periods * (1.0 - _WINDOW_SLACK)
        if not closing.any():
            return False
        mask = closing[self._regions]
        self._close(mask, projection, weights)
        self._window_time[closing] = 0.0
        return True

    def _close(self, mask, projection, weights) -> None:
        p = {key: value[mask] for key, value in self.parameters.items()}
        duration = self._window_time[self._regions[mask]]
        spans = self._maximum[mask] - self._minimum[mask]
        swing = _diameter(spans) if self._grid is None else _diameter_3d(spans, self._grid)   # dB_pp [T]
        hysteresis, classical, excess = waveform_densities(
            p, swing, self._sum_alpha[mask] / duration, self._sum_square[mask] / duration,
            self._sum_excess[mask] / duration, duration)
        for row, values in enumerate((hysteresis, classical, excess)):
            self.densities[row, mask] = values
        regions = self._regions[mask]
        for index in np.unique(regions):
            members = regions == index
            region = self.set.regions[int(index)]
            for key, values in zip(CORE_LOSS_COMPONENTS, (hysteresis, classical, excess)):
                region.totals[key] = float(np.sum(values[members] * weights[mask][members]))
        self._sum_alpha[mask] = 0.0
        self._sum_square[mask] = 0.0
        self._sum_excess[mask] = 0.0
        self._maximum[mask] = projection[mask]
        self._minimum[mask] = projection[mask]

    @property
    def n_directions(self) -> int:
        """Projection directions per item (the (n, D) extremes)."""
        return int(self._directions.shape[1])

    @property
    def total_density(self) -> np.ndarray:
        """(n,) q_core of the latest closed windows [W/m^3]."""
        return self.densities.sum(axis=0)


def window_bytes(components) -> tuple:
    """(kept, transient) host bytes per item of a TimeDomainCoreLoss with `components` B components: kept the three
    window sums, the 2 x D projection extremes, the eight parameter arrays, three densities and the item / region
    indices; transient the per-step projection and change (D + 4) and, at a window close, the spans, their grid copy
    (3D) and about 20 vectors of _close."""
    directions = _DIRECTIONS if components == 2 else 1 + (_POLAR_DIRECTIONS - 1) * _AZIMUTH_DIRECTIONS
    grid = 0 if components == 2 else _POLAR_DIRECTIONS * _AZIMUTH_DIRECTIONS
    kept = 8 * (3 + 2 * directions + 8 + 3 + 2)
    transient = 8 * (2 * directions + grid + 20)
    return kept, transient


def window_operations(components) -> tuple:
    """(flops, host bytes) per item of one accepted step (the projections onto the D directions, the rate powers and
    the extreme updates), then the host bytes per item of one window close (the spans, the grid gather and the
    densities): a 3-tuple. Numpy calls: CORE_LOSS_STEP_CALLS per step, CORE_LOSS_CLOSE_CALLS per close."""
    directions = _DIRECTIONS if components == 2 else 1 + (_POLAR_DIRECTIONS - 1) * _AZIMUTH_DIRECTIONS
    grid = 0 if components == 2 else _POLAR_DIRECTIONS * _AZIMUTH_DIRECTIONS
    step_flops = 2.0 * components * directions + 30.0          # the projection GEMM, the change, three powers
    step_bytes = 8.0 * (6.0 * directions + 4.0 * components + 12.0)   # projection written, extremes read / written
    close_bytes = 8.0 * (3.0 * directions + 3.0 * grid + 60.0)
    return step_flops, step_bytes, close_bytes
