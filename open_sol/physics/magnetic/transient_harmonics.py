"""Solver side of the harmonic_analysis feature of magnetic_fields_transient (HarmonicRecorder; plain numpy, no model
imports): running Fourier windows (harmonic_analysis.RunningHarmonics) of one element field and of named scalar
series fed once per accepted step, the periodic steady-state rule over all of them (PeriodicSteadyState) and the
result / scalar / field views of the last closed window. The solver names the signals (coil, conductor, band and
probe series) at its build and feeds a rest sample at the first step's start, so the first window starts at t = 0."""
import math

import numpy as np

from .harmonic_analysis import PeriodicSteadyState, RunningHarmonics, amplitude_phase

HARMONIC_FIELDS = ('harmonic_dc', 'harmonic_amplitude', 'harmonic_phase')
FIELD_SIGNAL = 'field'   # the element field's signal name in the steady-state report


class HarmonicRecorder:
    """One harmonic_analysis feature: `name`, `period` [s] (> 0, resolved by the solver), n_harmonics, n_periods per
    window, the element field name `field` (n_elements values per step) and field_order (1..n_harmonics) of the
    harmonic_* maps, the steady-state tolerance and whether reaching it may end the study (`stop`). bind(signals)
    sets the scalar series names (before the first add; a rebind with other names restarts the windows)."""

    def __init__(self, name, period, n_harmonics, n_periods, field, field_order, tolerance, stop, n_elements):
        if not (math.isfinite(period) and period > 0.0):
            raise ValueError(f"harmonic_analysis '{name}': the period must be finite and > 0 s, got {period}")
        if int(n_harmonics) < 1 or int(n_periods) < 1:
            raise ValueError(f"harmonic_analysis '{name}': needs n_harmonics >= 1 and n_periods >= 1")
        if not 1 <= int(field_order) <= int(n_harmonics):
            raise ValueError(f"harmonic_analysis '{name}': field_order must lie in 1..n_harmonics ({n_harmonics}), "
                             f'got {field_order}')
        if not (math.isfinite(tolerance) and tolerance > 0.0):
            raise ValueError(f"harmonic_analysis '{name}': steady_tolerance must be finite and > 0, got {tolerance}")
        self.name = name
        self.period = float(period)
        self.n_harmonics = int(n_harmonics)
        self.n_periods = int(n_periods)
        self.field = field
        self.field_order = int(field_order)
        self.tolerance = float(tolerance)
        self.stop_enabled = bool(stop)
        self.n_elements = int(n_elements)
        self.signal_names = ()
        self.started = False   # the rest sample is in
        self._field = RunningHarmonics(self.period, self.n_harmonics, self.n_periods, shape=(self.n_elements,))
        self._signals = {}
        self._steady = None
        self.bind(())

    def bind(self, names) -> None:
        """Scalar series names (unique); different names than before restart every window."""
        names = tuple(names)
        if len(set(names)) != len(names) or FIELD_SIGNAL in names:
            raise ValueError(f"harmonic_analysis '{self.name}': duplicate signal names {names}")
        if names == self.signal_names and self._steady is not None:
            return
        self.signal_names = names
        self._signals = {signal: RunningHarmonics(self.period, self.n_harmonics, self.n_periods) for signal in names}
        self._steady = PeriodicSteadyState({FIELD_SIGNAL: self._field, **self._signals}, self.tolerance,
                                           stop_enabled=self.stop_enabled)
        self.reset()

    def reset(self) -> None:
        """Every window empty (a rerun from rest)."""
        self._field.reset()
        for signal in self._signals.values():
            signal.reset()
        self._steady.reset()
        self.started = False

    def add(self, time, field_values, signals) -> None:
        """One step-end sample: the element field (n_elements,) and {signal name: value} of every bound name."""
        self._field.add(time, field_values)
        self.started = True
        for name, accumulator in self._signals.items():
            accumulator.add(time, float(signals[name]))
        self._steady.update()

    def set_periodic(self, field_coefficients, signal_coefficients, closed_at, change) -> None:
        """The periodic_steady_state study's harmonics as the one closed window: field (n_harmonics + 1, n_elements)
        and {signal: (n_harmonics + 1,)} complex C_k of this recorder's orders (C_0 the mean, C_k the peak phasor),
        the window end closed_at [s] and `change` (the solve's relative residual) as every signal's window change;
        steady when it is <= the tolerance."""
        missing = set(self.signal_names) - set(signal_coefficients)
        if missing:
            raise ValueError(f"harmonic_analysis '{self.name}': periodic harmonics miss the signals {sorted(missing)}")
        self.reset()
        accumulators = [(self._field, field_coefficients)] + [(self._signals[name], signal_coefficients[name])
                                                             for name in self.signal_names]
        for accumulator, coefficients in accumulators:
            coefficients = np.asarray(coefficients, dtype=np.complex128)
            if coefficients.shape != (self.n_harmonics + 1,) + accumulator.shape:
                raise ValueError(f"harmonic_analysis '{self.name}': periodic harmonics of shape {coefficients.shape}, "
                                 f'expected {(self.n_harmonics + 1,) + accumulator.shape}')
            accumulator.coefficients = coefficients.copy()
            accumulator.change = float(change)
            accumulator.closed_windows = 1
            accumulator.closed_at = float(closed_at)
        self.started = True
        self._steady._seen = 1
        self._steady.reached = float(change) <= self.tolerance
        self._steady.time = float(closed_at) if self._steady.reached else math.nan

    @property
    def stop(self) -> bool:
        return self._steady.stop

    @property
    def closed(self) -> bool:
        return self._field.coefficients is not None

    def field_maps(self) -> dict:
        """{harmonic_dc, harmonic_amplitude, harmonic_phase [rad]} (n_elements,) of the field at field_order in the
        last closed window (zeros before the first)."""
        coefficients = self._field.coefficients
        if coefficients is None:
            zeros = np.zeros(self.n_elements)
            return {name: zeros for name in HARMONIC_FIELDS}
        rotated = 1j * coefficients[self.field_order]
        return {'harmonic_dc': coefficients[0].real.copy(), 'harmonic_amplitude': np.abs(rotated),
                'harmonic_phase': np.angle(rotated)}

    def result(self) -> dict:
        """'xy' result: x = harmonic orders 0..n_harmonics, per signal <signal>_amplitude (order 0: |mean|) and
        <signal>_phase [deg] (order 0: 0) of the last closed window (no series before the first), the frequencies,
        the period, the window t_start / t_end and the steady-state report."""
        series, units = {}, {}
        window = self.period * self.n_periods
        closed_at = self._field.closed_at
        for name, accumulator in self._signals.items():
            if accumulator.coefficients is None:
                continue
            dc, amplitudes, phases = amplitude_phase(accumulator.coefficients)
            series[f'{name}_amplitude'] = [abs(float(dc))] + [float(value) for value in amplitudes]
            series[f'{name}_phase'] = [0.0] + [float(value) for value in phases]
            units[f'{name}_phase'] = 'deg'
        orders = list(range(self.n_harmonics + 1)) if series else []
        report = self._steady.report()
        return {'kind': 'xy', 'x': orders, 'x_label': 'harmonic order', 'x_unit': '1', 'y_label': 'amplitude',
                'series': series, 'series_units': units,
                'frequency': [order / self.period for order in orders], 'period': self.period,
                't_start': closed_at - window if self.closed else math.nan,
                't_end': closed_at if self.closed else math.nan,
                'steady': {'reached': bool(report['reached']), 'time': float(report['time']),
                           'tolerance': float(report['tolerance']),
                           'change': {name: float(value) for name, value in report['change'].items()}}}

    def scalars(self) -> dict:
        """<name>_steady (1 / 0), <name>_steady_time [s] (nan before), <name>_change (the largest window change of
        the tracked signals and the field; nan until two windows closed)."""
        changes = [self._field.change, *(signal.change for signal in self._signals.values())]
        largest = max(changes)
        return {f'{self.name}_steady': 1.0 if self._steady.reached else 0.0,
                f'{self.name}_steady_time': float(self._steady.time),
                f'{self.name}_change': float(largest) if math.isfinite(largest) else math.nan}

    def state(self) -> tuple:
        steady = self._steady
        return (self.signal_names, self.started, self._field.state(),
                {name: signal.state() for name, signal in self._signals.items()},
                (steady._seen, steady._held, steady.reached, steady.time))

    def restore(self, state) -> None:
        names, started, field_state, signal_states, steady_state = state
        self.bind(names)
        self.started = started
        self._field.restore(field_state)
        for name, signal in self._signals.items():
            signal.restore(signal_states[name])
        steady = self._steady
        steady._seen, steady._held, steady.reached, steady.time = steady_state
