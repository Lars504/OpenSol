"""Harmonic analysis of time-domain results (magnetic_fields_transient, _3d; plain numpy, no model imports): Fourier
amplitude and phase per harmonic over whole periods of step samples (harmonic_table for recorded series),
RunningHarmonics (windows of whole periods accumulated step by step, for element fields, probes and scalars) and the
periodic steady-state test between consecutive windows.

Convention: x(t) ~ dc + sum_k amplitude_k sin(k omega t + phase_k), omega = 2 pi / period, t the absolute simulated
time (so phases compare with the drive phases of the sine waveforms). The samples are the step-end values joined
linearly: every segment is integrated exactly against exp(-j k omega t), so the table of a piecewise-linear signal
holds no quadrature error of its own (the step's own time error stays)."""
import math

import numpy as np

_SMALL_PHASE = 1e-4   # k omega h below this: the trapezoid of the segment (the exact form cancels)


def _segment_integrals(t0, t1, x0, x1, omegas):
    """int_t0^t1 x(t) exp(-j w t) dt of the linear x between (t0, x0) and (t1, x1) for each w of omegas (K,) ->
    (K, *x0.shape) complex; x0 / x1 arrays of one shape (scalars allowed)."""
    x0 = np.asarray(x0, dtype=np.float64)
    x1 = np.asarray(x1, dtype=np.float64)
    h = float(t1) - float(t0)
    out = np.empty((len(omegas),) + x0.shape, dtype=np.complex128)
    if h <= 0.0:
        out[...] = 0.0
        return out
    slope = (x1 - x0) / h
    for index, omega in enumerate(omegas):
        if omega * h < _SMALL_PHASE:
            e0 = np.exp(-1j * omega * float(t0))
            e1 = np.exp(-1j * omega * float(t1))
            out[index] = 0.5 * h * (x0 * e0 + x1 * e1)
            continue
        e0 = np.exp(-1j * omega * float(t0))
        e1 = np.exp(-1j * omega * float(t1))
        out[index] = (x0 * (1j * (e1 - e0) / omega)
                      + slope * (h * 1j * e1 / omega + (e1 - e0) / omega ** 2))
    return out


def _coefficients(integrals, window):
    """C_0 = mean, C_k = (2 / T) int x exp(-j k w t) from the window integrals (K, ...) over window T."""
    coefficients = integrals * (2.0 / window)
    coefficients[0] = integrals[0] / window
    return coefficients


def amplitude_phase(coefficients):
    """(dc, amplitudes (K-1, ...), phases [deg] (K-1, ...)) of window coefficients (K, ...): A e^{j phi} = j C_k."""
    dc = coefficients[0].real
    rotated = 1j * coefficients[1:]
    return dc, np.abs(rotated), np.degrees(np.angle(rotated))


def harmonic_table(times, values, period, n_harmonics, n_periods=1) -> dict:
    """Amplitude and phase of harmonics 0..n_harmonics of the samples (times ascending, step-end values) over the last
    n_periods whole periods ending at the last sample (the window start interpolated linearly) -> {'order',
    'frequency' [Hz], 'amplitude', 'phase' [deg] (order 0: the mean, phase 0), 't_start', 't_end', 'thd' (sqrt of
    sum_k>=2 A_k^2 / A_1, nan when A_1 = 0)}. ValueError when the samples span less than the window."""
    times = np.asarray(times, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if not (period > 0.0 and math.isfinite(period)):
        raise ValueError(f'harmonic analysis needs a finite period > 0 s, got {period}')
    if int(n_harmonics) < 1 or int(n_periods) < 1:
        raise ValueError('harmonic analysis needs n_harmonics >= 1 and n_periods >= 1')
    window = float(period) * int(n_periods)
    if times.size < 2 or times[-1] - times[0] < window * (1.0 - 1e-9):
        span = float(times[-1] - times[0]) if times.size else 0.0
        raise ValueError(f'harmonic analysis over {int(n_periods)} period(s) of {period:.4g} s needs samples over '
                         f'{window:.4g} s, the record spans {span:.4g} s')
    t_end = float(times[-1])
    t_start = t_end - window
    first = max(int(np.searchsorted(times, t_start, side='right')) - 1, 0)
    t = times[first:].copy()
    x = values[first:].copy()
    if t[0] < t_start:   # interpolate the window start
        x[0] = x[0] + (x[1] - x[0]) * (t_start - t[0]) / (t[1] - t[0])
        t[0] = t_start
    omegas = 2.0 * math.pi / float(period) * np.arange(int(n_harmonics) + 1)
    integrals = np.zeros(len(omegas), dtype=np.complex128)
    for k in range(t.size - 1):
        integrals += _segment_integrals(t[k], t[k + 1], x[k], x[k + 1], omegas)
    dc, amplitudes, phases = amplitude_phase(_coefficients(integrals, window))
    fundamental = float(amplitudes[0])
    thd = math.sqrt(float(np.sum(amplitudes[1:] ** 2))) / fundamental if fundamental > 0.0 else math.nan
    return {'order': list(range(int(n_harmonics) + 1)),
            'frequency': [float(omega / (2.0 * math.pi)) for omega in omegas],
            'amplitude': [abs(float(dc))] + [float(value) for value in amplitudes],
            'dc': float(dc),
            'phase': [0.0] + [float(value) for value in phases],
            't_start': t_start, 't_end': t_end, 'thd': thd}


def periodic_coefficients(positions, values, highest) -> np.ndarray:
    """(highest + 1,) complex C_k of one period given by points (positions in periods, non-decreasing within 0..1;
    values) joined linearly and closed from the last point to the first one period later, integrated exactly; two
    points at one position are a jump: x ~ C_0 + Re sum_k C_k exp(j k omega t), C_k = 2 <x exp(-j k omega t)>."""
    positions = np.asarray(positions, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if positions.size < 1 or positions.shape != values.shape or not np.isfinite(values).all():
        raise ValueError('a periodic curve needs as many finite values as positions')
    if (np.diff(positions) < 0.0).any() or positions[0] < 0.0 or positions[-1] > 1.0:
        raise ValueError('the positions of a periodic curve must not decrease and lie within one period (0 to 1)')
    start, x0 = positions, values
    end, x1 = np.append(positions[1:], positions[0] + 1.0), np.append(values[1:], values[0])
    length, rise = end - start, x1 - x0
    jump = length <= 0.0
    slope = np.where(jump, 0.0, rise / np.where(jump, 1.0, length))
    omegas = 2.0 * math.pi * np.arange(1, int(highest) + 1)[:, None]
    # by parts: the jumps over j k omega, the slopes over (k omega)^2; the value steps of the sloped parts cancel
    middle = np.exp(-0.5j * omegas * (start + end)) * np.sin(0.5 * omegas * length)
    orders = 2.0 * ((np.exp(-1j * omegas * start) @ np.where(jump, rise, 0.0)) / (1j * omegas[:, 0])
                    - 2j * (middle @ slope) / omegas[:, 0] ** 2)
    return np.concatenate([[np.sum(0.5 * (x0 + x1) * length) + 0j], orders])


def periodic_change(times, values, period) -> float:
    """max over the last period of |x(t) - x(t - period)| / max |x| over the last two periods (x linear between the
    samples; inf when they span less than two periods; 0 for a signal that is 0 throughout)."""
    times = np.asarray(times, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if times.size < 2 or times[-1] - times[0] < 2.0 * period * (1.0 - 1e-9):
        return math.inf
    t_end = float(times[-1])
    last = times >= t_end - period
    earlier = np.interp(times[last] - period, times, values)
    scale = float(np.max(np.abs(values[times >= t_end - 2.0 * period])))
    if scale == 0.0:
        return 0.0
    return float(np.max(np.abs(values[last] - earlier))) / scale


class RunningHarmonics:
    """Fourier sums of signals of one shape (() for a scalar, (n,) per element) over consecutive windows of n_periods
    whole periods from t = 0, fed with the step-end samples (`add(t, x)` after every accepted step; the first call
    sets the start sample). A segment crossing a window boundary is split there (linear interpolation). After a window
    closes, `coefficients` holds its (n_harmonics + 1, *shape) complex C_k (C_0 the mean) and `change` the relative
    change against the window before: |C_new - C_old| / |C_new| (Euclidean norms over orders and entries; inf until
    two windows closed, 0 for two zero windows). Host numpy only; `state()` / `restore(state)` copy the sums for
    solution snapshots."""

    def __init__(self, period, n_harmonics, n_periods=1, shape=()):
        if not (period > 0.0 and math.isfinite(period)):
            raise ValueError(f'harmonic analysis needs a finite period > 0 s, got {period}')
        if int(n_harmonics) < 1 or int(n_periods) < 1:
            raise ValueError('harmonic analysis needs n_harmonics >= 1 and n_periods >= 1')
        self.period = float(period)
        self.n_harmonics = int(n_harmonics)
        self.n_periods = int(n_periods)
        self.window = self.period * self.n_periods
        self.shape = tuple(shape)
        self.omegas = 2.0 * math.pi / self.period * np.arange(self.n_harmonics + 1)
        self.reset()

    def reset(self):
        self._sums = np.zeros((self.n_harmonics + 1,) + self.shape, dtype=np.complex128)
        self._last = None          # (t, x copy) of the previous sample
        self._window_index = None  # index of the open window
        self._partial = False
        self.coefficients = None
        self.previous = None
        self.change = math.inf
        self.closed_windows = 0
        self.closed_at = math.nan

    def _close(self, boundary):
        if self._partial:
            self._partial = False
            self._sums[...] = 0.0
            return
        coefficients = _coefficients(self._sums, self.window)
        self.previous, self.coefficients = self.coefficients, coefficients
        self.closed_windows += 1
        self.closed_at = boundary
        if self.previous is not None:
            norm = float(np.linalg.norm(coefficients))
            difference = float(np.linalg.norm(coefficients - self.previous))
            self.change = 0.0 if norm == 0.0 and difference == 0.0 else (
                difference / norm if norm > 0.0 else math.inf)
        self._sums[...] = 0.0

    def add(self, time, values):
        """Accumulate the segment from the previous sample to (time, values); closes every window it completes."""
        time = float(time)
        values = np.array(values, dtype=np.float64, copy=True).reshape(self.shape)
        if self._last is None:
            self._last = (time, values)
            self._window_index = int(math.floor(time / self.window + 1e-12))
            # a start inside a window: that window is incomplete and never published
            self._partial = abs(time - self._window_index * self.window) > 1e-9 * self.window
            return
        t0, x0 = self._last
        if time <= t0:
            if time < t0:
                raise ValueError(f'harmonic analysis: time went back from {t0:g} s to {time:g} s')
            self._last = (time, values)
            return
        while True:
            boundary = (self._window_index + 1) * self.window
            if time < boundary - 1e-12 * self.window:
                self._sums += _segment_integrals(t0, time, x0, values, self.omegas)
                break
            fraction = (boundary - t0) / (time - t0)
            x_boundary = x0 + (values - x0) * fraction
            self._sums += _segment_integrals(t0, boundary, x0, x_boundary, self.omegas)
            self._close(boundary)
            self._window_index += 1
            t0, x0 = boundary, x_boundary
            if time <= boundary + 1e-12 * self.window:
                break
        self._last = (time, values)

    def table(self):
        """(dc, amplitudes (n_harmonics, *shape), phases [deg]) of the last closed window, or None before the first."""
        if self.coefficients is None:
            return None
        return amplitude_phase(self.coefficients)

    def state(self):
        return (self._sums.copy(), self._last, self._window_index, self._partial, self.coefficients, self.previous,
                self.change, self.closed_windows, self.closed_at)

    def restore(self, state):
        (sums, self._last, self._window_index, self._partial, self.coefficients, self.previous, self.change,
         self.closed_windows, self.closed_at) = state
        self._sums = sums.copy()


class PeriodicSteadyState:
    """Periodic steady-state rule over named RunningHarmonics: `reached` once every tracked signal's window change is
    <= tolerance for `windows` consecutive closed windows (counted on the first signal's closes); `stop` (the study
    stop rule) = stop_enabled and reached. `report()` -> JSON-able {'reached', 'time' (first window end at which it
    held, nan), 'change' {name: last change}, 'tolerance'}."""

    def __init__(self, signals: dict, tolerance, windows=1, stop_enabled=False):
        if not (tolerance > 0.0 and math.isfinite(tolerance)):
            raise ValueError(f'steady-state tolerance must be finite and > 0, got {tolerance}')
        if not signals:
            raise ValueError('the periodic steady-state rule needs at least one signal')
        self.signals = dict(signals)
        self.tolerance = float(tolerance)
        self.windows = max(int(windows), 1)
        self.stop_enabled = bool(stop_enabled)
        self.reset()

    def reset(self):
        self._seen = 0
        self._held = 0
        self.reached = False
        self.time = math.nan

    def update(self):
        """Call after every accepted step (after the signals' `add`)."""
        first = next(iter(self.signals.values()))
        if first.closed_windows == self._seen:
            return
        self._seen = first.closed_windows
        if all(signal.change <= self.tolerance for signal in self.signals.values()):
            self._held += 1
        else:
            self._held = 0
        if self._held >= self.windows and not self.reached:
            self.reached = True
            self.time = first.closed_at

    @property
    def stop(self) -> bool:
        return self.stop_enabled and self.reached

    def report(self) -> dict:
        return {'reached': self.reached, 'time': self.time, 'tolerance': self.tolerance,
                'change': {name: signal.change for name, signal in self.signals.items()}}
