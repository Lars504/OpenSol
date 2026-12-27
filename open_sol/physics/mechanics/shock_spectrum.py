"""Shock response: the response spectrum of a base acceleration pulse (peaks of a damped oscillator against its natural
frequency, exact for a piecewise linear pulse), a design spectrum given as a table, the combination of modal peaks
(sum of squares, complete quadratic, absolute sum) and ShockResponse, the runtime of the shock_response feature."""
# Oscillator on a base with acceleration a(t): z'' + 2 zeta w z' + w^2 z = -a(t), z relative to the base, at rest
# before the pulse. On a segment with a = p0 + p1 s the motion is known in closed form,
#   z = c0 + c1 s + exp(-zeta w s) (A cos wd s + B sin wd s), c1 = -p1 / w^2, c0 = -(p0 + 2 zeta w c1) / w^2,
# so the state at the segment ends is exact whatever the segment length. Peak inside a segment: y = z (or the
# absolute acceleration) is at most line + envelope, a convex function of s, so on a segment of many periods the peak
# lies in the first or the last period; both are sampled and the best sample is polished by Newton steps on y' = 0.
# primary: peak during the pulse; residual: peak of the free vibration after it; maximax: the larger one.
# pseudo-acceleration w^2 max |z| (it gives the peak stress), absolute acceleration max |a + z''| = max |w^2 z + 2 zeta
# w z'|; equal without damping.
import math

import numpy as np

from .modal_superposition import (SHOCK_PREFIX, ModalResult, combined_fields, covariance_columns, mass_warnings,
                                  position_columns)

PSEUDO, ABSOLUTE, RELATIVE = 'pseudo_acceleration', 'absolute_acceleration', 'relative_displacement'
QUANTITIES = (PSEUDO, ABSOLUTE, RELATIVE)
PRIMARY, RESIDUAL, MAXIMAX = 'primary', 'residual', 'maximax'
SPECTRUM_KINDS = (MAXIMAX, PRIMARY, RESIDUAL)
SRSS, CQC, ABSOLUTE_SUM = 'srss', 'cqc', 'absolute_sum'
COMBINATIONS = (CQC, SRSS, ABSOLUTE_SUM)
HALF_SINE_SEGMENTS = 512   # chords of a half-sine: relative error (pi / n)^2 / 8 = 5e-6
_SAMPLES = 32              # per sampled period
_NEWTON_STEPS = 3
_ROUND_OFF = 1e-6          # refused: round-off of the segment recursion relative to the peak
_CURVE_POINTS = 121        # rows of the reported spectrum curve


# ---- pulses ----
def half_sine_pulse(amplitude, duration, segments=HALF_SINE_SEGMENTS) -> tuple:
    """(times [s], accelerations) of a half-sine base pulse as a chain of chords."""
    share = np.linspace(0.0, 1.0, int(segments) + 1)
    values = amplitude * np.sin(math.pi * share)
    values[-1] = 0.0
    return duration * share, values


def checked_pulse(times, acceleration) -> tuple:
    """(times, acceleration) as arrays; ValueError unless >= 2 finite rows with increasing times and some motion."""
    times, acceleration = np.asarray(times, dtype=np.float64), np.asarray(acceleration, dtype=np.float64)
    if times.ndim != 1 or times.shape != acceleration.shape or times.size < 2:
        raise ValueError('a pulse needs two or more rows of time and acceleration')
    if not (np.all(np.isfinite(times)) and np.all(np.isfinite(acceleration)) and np.all(np.diff(times) > 0.0)):
        raise ValueError('the times of a pulse must be finite and increase from row to row')
    if not np.any(acceleration):
        raise ValueError('the pulse has no acceleration')
    return times, acceleration


# ---- response spectrum ----
def _segment_response(omega, zeta, p0, p1, state, s) -> tuple:
    """(z, z') of the oscillators omega (n, 1) at times s (n, k) after the start of a segment with base acceleration
    p0 + p1 s, from state = (z, z') (n, 1) each."""
    decay, damped = zeta * omega, omega * math.sqrt(1.0 - zeta * zeta)
    slope = -p1 / omega ** 2
    offset = -(p0 + 2.0 * decay * slope) / omega ** 2
    a = state[0] - offset
    b = (state[1] - slope + decay * a) / damped
    envelope, cosine, sine = np.exp(-decay * s), np.cos(damped * s), np.sin(damped * s)
    return (offset + slope * s + envelope * (a * cosine + b * sine),
            slope + envelope * ((damped * b - decay * a) * cosine - (damped * a + decay * b) * sine))


def _segment_peak(omega, zeta, p0, p1, state, length, absolute):
    """(n,) largest |y| on a segment of `length` (n, 1) [s]: y = w^2 z, or w^2 z + 2 zeta w z' with absolute."""
    period = 2.0 * math.pi / omega
    share = np.linspace(0.0, 1.0, 2 * _SAMPLES + 1)[None, :]
    spread = share * length
    ends = np.where(share < 0.5, 2.0 * share * period, length - 2.0 * (1.0 - share) * period)
    s = np.where(length > 2.0 * period, ends, spread)
    factor = 2.0 * zeta * omega if absolute else 0.0

    def motion(s):
        z, velocity = _segment_response(omega, zeta, p0, p1, state, s)
        return z, velocity, omega ** 2 * z + factor * velocity

    values = np.abs(motion(s)[2])
    best = np.argmax(values, axis=1)[:, None]
    peak = np.take_along_axis(values, best, axis=1)
    s = np.take_along_axis(s, best, axis=1)
    reach = period / _SAMPLES   # one sample to either side
    lowest, highest = np.maximum(s - reach, 0.0), np.minimum(s + reach, length)
    for _ in range(_NEWTON_STEPS):
        z, velocity, _ = motion(s)
        acceleration = -(p0 + p1 * s) - 2.0 * zeta * omega * velocity - omega ** 2 * z
        jerk = -p1 - 2.0 * zeta * omega * acceleration - omega ** 2 * velocity
        first = omega ** 2 * velocity + factor * acceleration
        second = omega ** 2 * acceleration + factor * jerk
        step = np.divide(first, second, out=np.zeros_like(first), where=second != 0.0)
        s = np.clip(s - step, lowest, highest)
    return np.maximum(peak, np.abs(motion(s)[2]))[:, 0]


def shock_spectrum(times, acceleration, frequencies, damping_ratio, quantity=PSEUDO) -> dict:
    """{'primary', 'residual', 'maximax'}: (n,) peaks of oscillators with natural `frequencies` [Hz] and damping_ratio
    in [0, 1) under the base acceleration given by rows (linear between them, 0 before and after); quantity: a
    QUANTITIES name (acceleration in the unit of the pulse, or the relative displacement)."""
    if quantity not in QUANTITIES:
        raise ValueError(f"unknown shock quantity {quantity!r}; valid: {', '.join(QUANTITIES)}")
    times, acceleration = checked_pulse(times, acceleration)
    frequencies = np.asarray(frequencies, dtype=np.float64).reshape(-1)
    if not (frequencies.size and np.all(np.isfinite(frequencies)) and np.all(frequencies > 0.0)):
        raise ValueError('a shock spectrum needs natural frequencies > 0 Hz')
    zeta = float(damping_ratio)
    if not 0.0 <= zeta < 1.0:
        raise ValueError(f'a shock spectrum needs a damping ratio in [0, 1), got {damping_ratio!r}')
    omega = 2.0 * math.pi * frequencies[:, None]
    absolute = quantity == ABSOLUTE
    state = np.zeros_like(omega), np.zeros_like(omega)
    primary = np.zeros(frequencies.size)
    for start, end, first, last in zip(times[:-1], times[1:], acceleration[:-1], acceleration[1:]):
        length = np.full_like(omega, end - start)
        slope = (last - first) / (end - start)
        primary = np.maximum(primary, _segment_peak(omega, zeta, first, slope, state, length, absolute))
        state = _segment_response(omega, zeta, first, slope, state, length)
    residual = _segment_peak(omega, zeta, 0.0, 0.0, state, 2.0 * math.pi / omega, absolute)
    peaks = {PRIMARY: primary, RESIDUAL: residual, MAXIMAX: np.maximum(primary, residual)}
    # c1 and wd B cancel for w h << 1: about eps max |a| / (w^2 h) in z' per segment, a random walk over the pulse
    noise = (np.finfo(np.float64).eps * math.sqrt(len(times)) * float(np.abs(acceleration).max())
             * (times[-1] - times[0]) / float(np.diff(times).min()))
    lost = noise > _ROUND_OFF * peaks[MAXIMAX]
    if lost.any():
        raise ValueError(f'shock spectrum: a natural frequency of {frequencies[lost].min():.3g} Hz is too low for this '
                         f'pulse of {times[-1] - times[0]:.3g} s with {len(times)} rows (its response drowns in '
                         'round-off): give the pulse fewer rows or raise the lowest frequency')
    if quantity == RELATIVE:
        return {name: values / omega[:, 0] ** 2 for name, values in peaks.items()}
    return peaks


def spectrum_table_values(table_frequencies, table_values, frequencies) -> np.ndarray:
    """A design spectrum (rows of frequency [Hz] and pseudo-acceleration) at `frequencies`, linear in log-log;
    ValueError outside the table."""
    table_frequencies = np.asarray(table_frequencies, dtype=np.float64)
    frequencies = np.asarray(frequencies, dtype=np.float64)
    outside = (frequencies < table_frequencies[0]) | (frequencies > table_frequencies[-1])
    if outside.any():
        raise ValueError(f'the spectrum table covers {table_frequencies[0]:.6g} to {table_frequencies[-1]:.6g} Hz, but '
                         f'a mode lies at {frequencies[outside][0]:.6g} Hz: extend the table or solve fewer modes')
    return np.exp(np.interp(np.log(frequencies), np.log(table_frequencies), np.log(table_values)))


# ---- combination of modal peaks ----
def cqc_correlation(omega, zeta) -> np.ndarray:
    """(m, m) correlation of modal peaks with one damping ratio, r = w_j / w_i: 8 zeta^2 (1 + r) r^(3/2) / ((1 - r^2)^2
    + 4 zeta^2 r (1 + r)^2) (A. Der Kiureghian, Earthquake Eng. Struct. Dyn. 9 (1981) 419): 1 for equal
    frequencies, small for separated ones."""
    omega = np.asarray(omega, dtype=np.float64)
    r = omega[None, :] / omega[:, None]
    return 8.0 * zeta ** 2 * (1.0 + r) * r ** 1.5 / ((1.0 - r ** 2) ** 2 + 4.0 * zeta ** 2 * r * (1.0 + r) ** 2)


def peak_columns(peaks, omega, zeta, combination) -> tuple:
    """(columns (m, k), absolute) for modal_superposition.combined_fields from the signed modal peaks (m,)."""
    if combination in (SRSS, ABSOLUTE_SUM):
        return np.diag(peaks), combination == ABSOLUTE_SUM
    if combination != CQC:
        raise ValueError(f"unknown combination {combination!r}; valid: {', '.join(COMBINATIONS)}")
    return covariance_columns(cqc_correlation(omega, zeta) * np.outer(peaks, peaks), np.asarray(omega)), False


# ---- the shock_response feature ----
class _ShockState:
    """Results of one set of modes: participation, effective masses, spectral values and signed modal peaks."""

    def __init__(self, participation, effective, total, spectral, peaks):
        self.participation, self.effective, self.total = participation, effective, total
        self.spectral, self.peaks = spectral, peaks
        self.fields = None


class ShockResponse(ModalResult):
    """One shock_response feature: base motion along `direction` with a pulse (times, accelerations [m/s^2]) or a
    spectrum (frequencies [Hz], pseudo-accelerations [m/s^2]); kind: which peak of a pulse counts; combination: a
    COMBINATIONS name; report 'peaks', 'modes' or 'spectrum'."""
    prefix = SHOCK_PREFIX

    def __init__(self, name, direction, damping_ratio, pulse=None, spectrum=None, kind=MAXIMAX, combination=CQC,
                 points=(), report='peaks'):
        super().__init__(name, direction, damping_ratio, points)
        if (pulse is None) == (spectrum is None):
            raise ValueError(f'{self.label}: needs either a pulse or a spectrum')
        self.pulse, self.spectrum = pulse, spectrum
        self.kind, self.combination, self.report = kind, combination, report

    def spectral_values(self, frequencies) -> np.ndarray:
        if self.spectrum is not None:
            return spectrum_table_values(*self.spectrum, frequencies)
        return shock_spectrum(*self.pulse, frequencies, self.damping_ratio)[self.kind]

    def evaluate(self, physics, basis) -> _ShockState:
        participation, effective, total = basis.participation(self.direction)
        spectral = self.spectral_values(basis.frequencies)
        return _ShockState(participation, effective, total, spectral, participation * spectral / basis.omega ** 2)

    def nodal(self, physics, basis, state) -> dict:
        if state.fields is None:
            columns, absolute = peak_columns(state.peaks, basis.omega, self.damping_ratio, self.combination)
            state.fields = combined_fields(physics, basis, columns, absolute)
        return state.fields

    def result(self, physics) -> dict:
        """The 'table' of the feature (see its description)."""
        if self.report == 'spectrum':
            return self._curve_table()
        basis, state = self.current(physics)
        fraction, warnings = mass_warnings(basis, self.direction)
        extras = {'mass_fraction': fraction, 'total_mass': state.total, 'warnings': warnings}
        if self.report == 'modes':
            return {**self._mode_table(basis, state), **extras}
        fields = self.nodal(physics, basis, state)
        positions, units = position_columns(basis.dimensions)
        rows = []
        for place, dof, entries in self.places(physics, basis, fields):
            where = [float(value) for value in basis.layout.points[dof]]
            rows += [[place, *where, name, 'm' if name.startswith('u_') else 'Pa',
                      float(values[entries].mean())]
                     for name, values in fields.items()]
        return {'kind': 'table', 'columns': ['location', *positions, 'quantity', 'unit', 'peak'],
                'units': ['', *units, '', '', ''], 'rows': rows,
                'max_displacement': float(fields['u_abs'].max()), 'max_von_mises': float(fields['von_mises'].max()),
                **extras}

    def _mode_table(self, basis, state) -> dict:
        share = state.effective / state.total
        rows = [[number, *(float(value) for value in values)] for number, values in enumerate(
            zip(basis.frequencies, state.participation, state.effective, share, np.cumsum(share), state.spectral,
                np.abs(state.peaks)), start=1)]
        return {'kind': 'table', 'columns': ['resonance_number', 'frequency', 'participation_factor', 'effective_mass',
                                             'mass_share', 'cumulative_share', 'spectral_acceleration',
                                             'peak_displacement'],
                'units': ['1', 'Hz', '1', basis.mass_unit, '1', '1', 'm/s^2', 'm'], 'rows': rows}

    def _curve_table(self) -> dict:
        if self.spectrum is not None:
            frequencies, values = self.spectrum
            return {'kind': 'table', 'columns': ['frequency', PSEUDO], 'units': ['Hz', 'm/s^2'],
                    'rows': [[float(f), float(value)] for f, value in zip(frequencies, values)]}
        duration = float(self.pulse[0][-1] - self.pulse[0][0])
        frequencies = np.geomspace(0.05 / duration, 50.0 / duration, _CURVE_POINTS)
        peaks = shock_spectrum(*self.pulse, frequencies, self.damping_ratio)
        absolute = shock_spectrum(*self.pulse, frequencies, self.damping_ratio, ABSOLUTE)[MAXIMAX]
        columns = [frequencies, peaks[MAXIMAX], peaks[PRIMARY], peaks[RESIDUAL], absolute,
                   peaks[MAXIMAX] / (2.0 * math.pi * frequencies) ** 2]
        return {'kind': 'table', 'columns': ['frequency', PSEUDO, 'primary', 'residual', ABSOLUTE, RELATIVE],
                'units': ['Hz', 'm/s^2', 'm/s^2', 'm/s^2', 'm/s^2', 'm'], 'rows': np.stack(columns, axis=1).tolist()}
