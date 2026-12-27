"""Random vibration of a FEM solid by superposition of its modes: the covariance of the modal amplitudes under a
stationary random base acceleration or a random common factor of the loads with a one-sided power spectral density,
and RandomVibration, the runtime of the random_vibration feature (RMS and expected peaks of displacement and stress)."""
# Excitation x(t) (base acceleration a, or the factor s of the loads) with the one-sided density S(f) per Hz: E[x^2] =
# int S df, S linear in log-log between the rows of the table and 0 outside. Modes: q_i = g_i h_i x with h_i = 1 /
# (w_i^2 - w^2 + 2 j zeta w_i w), g_i = -Gamma_i (base) or phi_i . f / m_i (loads). Covariances E[q_i q_j] = g_i g_j
# Re int h_i conj(h_j) S df (cross terms included), of the velocities with w^2 inside. Absolute acceleration: with
# w^2 h_i = T_i - 1, T_i = (w_i^2 + 2 j zeta w_i w) h_i: a_abs / a = (r - sum phi_i Gamma_i) + sum phi_i Gamma_i T_i, so
# what the missing (stiffer) modes carry follows the base rigidly.
# Integrals: Gauss-Legendre with 12 points on panels that shrink geometrically towards every natural frequency (first
# panel zeta f_i wide) and never span more than a factor 2: the poles stay outside the panels' convergence ellipses and
# the error is that of round-off for any zeta.
# Peaks: 3 sigma, and the mean largest value of a Gaussian process in the time T, sigma (g + 0.5772 / g), g = sqrt(2 ln
# (nu T)), nu the mean zero-crossing rate (A. G. Davenport, Proc. Inst. Civ. Eng. 28 (1964) 187). The von Mises stress
# is not Gaussian (never negative): its peaks are of the same size, not of the same probability.
import math
from typing import NamedTuple

import numpy as np

from .modal_superposition import (AXES, RANDOM_PREFIX, ModalResult, combined_fields, covariance_columns,
                                  mass_warnings, position_columns)

BASE_ACCELERATION, LOADS = 'base_acceleration', 'loads'
STANDARD_GRAVITY = 9.80665   # m/s^2, defined value (3rd CGPM, 1901)
_GAUSS_POINTS = 12
_CHUNK_POINTS = 4096         # integration frequencies per matrix product
_EULER = 0.5772156649015329
_LEAST_CROSSINGS = math.e    # nu T below which the largest value has no useful estimate


def checked_density(rows) -> tuple:
    """(frequencies [Hz], densities) of a PSD table; ValueError unless >= 2 rows with increasing frequencies > 0 and
    densities > 0 (logarithms)."""
    rows = np.asarray(rows, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] != 2 or len(rows) < 2:
        raise ValueError('needs two or more rows of frequency and value')
    if not (np.all(np.isfinite(rows)) and np.all(rows > 0.0)):
        raise ValueError('frequencies and values must be > 0 (they are joined by straight lines in log-log)')
    if not np.all(np.diff(rows[:, 0]) > 0.0):
        raise ValueError('the frequencies must increase from row to row')
    return rows[:, 0].copy(), rows[:, 1].copy()


# ---- integrals over the band ----
def _panel_edges(natural, zeta, band) -> np.ndarray:
    low, high = float(band[0]), float(band[-1])
    octaves = low * 2.0 ** np.arange(1, max(1, math.ceil(math.log2(high / low))))
    steps = zeta * 2.0 ** np.arange(0, math.ceil(math.log2(1.0 / zeta)) + 1)
    around = np.asarray(natural)[:, None] * (1.0 + np.concatenate([-steps, [0.0], steps]))
    edges = np.unique(np.concatenate([np.asarray(band), octaves, around.reshape(-1)]))
    return edges[(edges >= low) & (edges <= high)]


class BandIntegrals(NamedTuple):
    """Re int k_i conj(k_j) S df over the band for the modes i, j: displacement k = h, velocity k = w h; acceleration
    over (1, T_1 .. T_m) under a base acceleration, (0, -w^2 h_1 ..) under loads; power = int S df."""
    displacement: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    power: float


def band_integrals(omega, zeta, frequencies, density, base=True) -> BandIntegrals:
    """BandIntegrals of oscillators omega (m,) [rad/s] with one damping ratio zeta under a checked_density table."""
    omega = np.asarray(omega, dtype=np.float64)
    m = omega.size
    edges = _panel_edges(omega / (2.0 * math.pi), zeta, frequencies)
    nodes, weights = np.polynomial.legendre.leggauss(_GAUSS_POINTS)
    half = 0.5 * np.diff(edges)[:, None]
    f = (0.5 * (edges[1:] + edges[:-1])[:, None] + half * nodes).reshape(-1)
    df = (half * weights).reshape(-1)
    displacement, velocity, acceleration = np.zeros((m, m)), np.zeros((m, m)), np.zeros((m + 1, m + 1))
    power = 0.0
    log_f, log_s = np.log(frequencies), np.log(density)

    def product(kernel, weight):
        scaled = kernel * weight
        return scaled.real @ kernel.real.T + scaled.imag @ kernel.imag.T

    for start in range(0, f.size, _CHUNK_POINTS):
        part = slice(start, start + _CHUNK_POINTS)
        w = 2.0 * math.pi * f[part]
        share = df[part] * np.exp(np.interp(np.log(f[part]), log_f, log_s))
        h = 1.0 / (omega[:, None] ** 2 - w ** 2 + 2j * zeta * omega[:, None] * w)
        displacement += product(h, share)
        velocity += product(h, share * w ** 2)
        if base:
            transfer = np.concatenate([np.ones((1, w.size), dtype=np.complex128),
                                       (omega[:, None] ** 2 + 2j * zeta * omega[:, None] * w) * h])
        else:
            transfer = np.concatenate([np.zeros((1, w.size), dtype=np.complex128), -w ** 2 * h])
        acceleration += product(transfer, share)
        power += float(share.sum())
    return BandIntegrals(displacement, velocity, acceleration, power)


def expected_peak_factor(rate, duration):
    """Mean largest value / RMS of a Gaussian process with zero-crossing `rate` [Hz] (array) in `duration` [s]; NaN
    below _LEAST_CROSSINGS crossings."""
    crossings = np.asarray(rate, dtype=np.float64) * duration
    with np.errstate(divide='ignore', invalid='ignore'):
        level = np.sqrt(2.0 * np.log(crossings))
        return np.where(crossings >= _LEAST_CROSSINGS, level + _EULER / level, math.nan)


# ---- the random_vibration feature ----
class _RandomState:
    """Results of one set of modes: modal gains g, integrals, covariances of amplitude and velocity."""

    def __init__(self, gains, integrals):
        self.gains, self.integrals = gains, integrals
        outer = np.outer(gains, gains)
        self.covariance, self.rates = outer * integrals.displacement, outer * integrals.velocity
        self.fields = self.rate = None


class RandomVibration(ModalResult):
    """One random_vibration feature: a one-sided density table (frequencies [Hz], density [(m/s^2)^2/Hz], or [1/Hz] of
    the factor of the loads) on the base along `direction` (None: on the loads); duration [s] of the expected peak."""
    prefix = RANDOM_PREFIX

    def __init__(self, name, frequencies, density, damping_ratio, direction=None, duration=60.0, points=()):
        super().__init__(name, direction, damping_ratio, points)
        self.frequencies, self.density, self.duration = frequencies, density, float(duration)

    def evaluate(self, physics, basis) -> _RandomState:
        if self.direction is not None:
            gains = -basis.participation(self.direction)[0]
        else:
            if physics.prestressed:
                raise ValueError(f'{self.label}: the loads cannot be both the static state of the modes '
                                 '(stress_stiffening) and the random excitation')
            gains = basis.modal_loads(physics._external_load())
            if not np.any(gains):
                raise ValueError(f'{self.label}: no load of the solid drives any of its modes')
        return _RandomState(gains, band_integrals(basis.omega, self.damping_ratio, self.frequencies, self.density,
                                                  self.direction is not None))

    def nodal(self, physics, basis, state) -> dict:
        if state.fields is None:
            state.fields = combined_fields(physics, basis, covariance_columns(state.covariance, basis.omega))
        return state.fields

    def _stress_rate(self, physics, basis, state) -> np.ndarray:
        """Mean frequency sqrt(E[rate^2] / E[stress^2]) / (2 pi) of the von Mises form [Hz], entries of combined_fields."""
        if state.rate is None:
            moving = combined_fields(physics, basis, covariance_columns(state.rates, basis.omega))['von_mises']
            stress = self.nodal(physics, basis, state)['von_mises']
            state.rate = np.divide(moving, 2.0 * math.pi * stress, out=np.zeros_like(stress), where=stress > 0.0)
        return state.rate

    def extended(self, physics, name) -> tuple:
        if name != f'{self.prefix}_rate':
            return super().extended(physics, name)
        basis, state = self.current(physics)
        return basis, self._stress_rate(physics, basis, state)

    def _acceleration(self, basis, state, dof, component) -> float:
        """RMS absolute acceleration [m/s^2] of a displacement component."""
        shape = np.array([mode[dof * basis.dimensions + component] for mode in basis.modes])
        carried = shape * state.gains   # -phi Gamma of a base motion
        vector = (np.concatenate([[self.direction[component] + carried.sum()], -carried])
                  if self.direction is not None else np.concatenate([[0.0], carried]))
        return math.sqrt(max(float(vector @ state.integrals.acceleration @ vector), 0.0))

    def _row(self, quantity, unit, rms, rate) -> list:
        return [quantity, unit, rms, 3.0 * rms, rate, rms * float(expected_peak_factor(rate, self.duration))]

    def result(self, physics) -> dict:
        """The 'table' of the feature (see its description)."""
        basis, state = self.current(physics)
        fields = self.nodal(physics, basis, state)
        stress_rate = self._stress_rate(physics, basis, state)
        positions, units = position_columns(basis.dimensions)
        rows = []
        for place, dof, entries in self.places(physics, basis, fields):
            where = [place, *(float(value) for value in basis.layout.points[dof])]
            for component, axis in enumerate(AXES[:basis.dimensions]):
                shape = np.array([mode[dof * basis.dimensions + component] for mode in basis.modes])
                square, moving = float(shape @ state.covariance @ shape), float(shape @ state.rates @ shape)
                rate = math.sqrt(moving / square) / (2.0 * math.pi) if square > 0.0 and moving > 0.0 else math.nan
                rows.append(where + self._row(f'u_{axis}', 'm', math.sqrt(max(square, 0.0)), rate))
                rows.append(where + self._row(f'absolute_acceleration_{axis}', 'm/s^2',
                                              self._acceleration(basis, state, dof, component), math.nan))
            rows.append(where + self._row('von_mises', 'Pa', float(fields['von_mises'][entries].mean()),
                                          float(stress_rate[entries].mean())))
        warnings, extras = self._warnings(basis)
        return {'kind': 'table',
                'columns': ['location', *positions, 'quantity', 'unit', 'rms', 'three_sigma', 'zero_crossing_rate',
                            'expected_peak'],
                'units': ['', *units, '', '', '', '', 'Hz', ''], 'rows': rows,
                'max_rms_displacement': float(fields['u_abs'].max()),
                'max_rms_von_mises': float(fields['von_mises'].max()),
                'input_rms': math.sqrt(state.integrals.power), **extras, 'warnings': warnings}

    def _warnings(self, basis) -> tuple:
        warnings, extras = [], {}
        if self.direction is not None:
            extras['mass_fraction'], warnings = mass_warnings(basis, self.direction)
        highest = float(basis.frequencies.max())
        if highest < self.frequencies[-1]:
            warnings.append(f'the band reaches {self.frequencies[-1]:.6g} Hz, the highest mode used is at '
                            f'{highest:.6g} Hz: resonances above it are missing; solve more modes unless the table is '
                            'negligible there')
        return warnings, extras
