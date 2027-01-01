"""Independent-source waveforms of the external circuits (numpy only): SourceSpec (DC value, AC phasor and at most one
transient waveform SIN / PWL / PULSE / PWM) with vectorized values and corner times (breakpoints) a stepper lands on,
parse_source (the source tokens of a V / I netlist line) and parse_value (SPICE numbers); SwitchControl, the control of
an S element by a switch of the model.

Source tokens after the nodes of a V / I element (case-insensitive; waveform values separated by spaces or commas, each
a SPICE number of parse_value):
    [v] [DC v] [AC mag [phase_deg]] [SIN(...) | PWL(...) | PULSE(...) | PWM(...)]
In a model each value may also be an expression in braces, which the model evaluates first (model.braced_text).
A bare number first is the DC value; DC, AC and the transient waveform at most once each. Stationary solves use DC,
harmonic solves the AC phasor (0 without AC), transient solves the waveform (DC without one).

Waveforms (t in s; every time parameter >= 0):
    SIN(vo va freq [td [theta [phase_deg]]])
        vo + va sin(phase) for t <= td, then vo + va exp(-(t - td) theta) sin(2 pi freq (t - td) + phase).
    PWL(t1 v1 t2 v2 ...)
        linear between the points (times strictly increasing, t1 >= 0), held flat before t1 and after the last point.
    PULSE(v1 v2 td tr tf pw per [ncycles])
        v1 for t <= td; then in each period (td + k per, td + (k + 1) per]: linear rise v1 -> v2 over tr, v2 for pw,
        linear fall over tf, v1 for the rest. ncycles periods (absent or 0: no end), v1 after them. All seven values
        are required (no SPICE defaults); needs per >= tr + pw + tf > 0.
    PWM(vlo vhi freq duty [td [tr [tf [fmod [index [phase_deg]]]]]])
        carrier period T = 1 / freq from td: period k (k = 0, 1, ...) covers (td + k T, td + (k + 1) T]; vlo for
        t <= td. In period k one pulse vlo -> vhi -> vlo symmetric about the period middle: the rise linear over tr
        with its midpoint (1 - d_k) T / 2 into the period, the fall linear over tf with its midpoint (1 + d_k) T / 2
        into it (tr, tf default 0: ideal edges), so the period mean is exactly vlo + d_k (vhi - vlo) whatever the edges.
        Without fmod (fmod and index absent or 0) d_k = duty: a fixed-duty pulse train. Sinusoidal PWM with symmetric
        regular sampling (fmod > 0 and index > 0 together): d_k = duty + index / 2 sin(2 pi fmod k T + phase), the
        modulation sampled once per carrier period at the period start, so every edge time is closed-form; duty = 0.5
        gives the usual d = (1 + index sin) / 2. Needs 0 <= duty - index / 2 and duty + index / 2 <= 1, fmod < freq / 2
        (one sample per carrier period; above it refused, or aliased with model_check 'warning'), and the edges to fit
        over the whole duty range: (tr + tf) / 2 <= d T and d <= 1 - max(tr, tf) / T.

Ideal edges: tr = 0 or tf = 0 (PULSE, PWM) is an ideal jump (SPICE instead takes the time step for a zero edge). Every
jump is left-continuous: the value at the jump time is the level before it, the new level holds for t > jump. So a
step landing on a breakpoint sees the old level at its end and the next step the new one; a stepper restarts (backward
Euler) after every breakpoint. Times within rounding (16 eps of the times involved) of a jump or a period boundary
count as that time. breakpoints() applies that rounding to both ends of its window, so consecutive windows (t0, t1],
(t1, t2] hold every corner exactly once, also one a rounding error off their common end."""
import math
import re
from dataclasses import InitVar, dataclass

import numpy as np

from .model_check import STRICT, reported_elsewhere

_SUFFIXES = {'f': 1e-15, 'p': 1e-12, 'n': 1e-9, 'u': 1e-6, 'm': 1e-3, 'k': 1e3, 'meg': 1e6, 'g': 1e9, 't': 1e12}
_NUMBER = re.compile(r'^([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)(meg|[fpnumkgt])?[a-z]*$', re.IGNORECASE)
_WAVEFORM = re.compile(r'\b(SIN|PWL|PULSE|PWM)\s*\(([^)]*)\)', re.IGNORECASE)
_BRACE_HINT = '; an expression or a parameter of the model goes in braces: {2*t_rise}'
WAVEFORMS = ('sin', 'pwl', 'pulse', 'pwm')   # SourceSpec fields of the transient waveforms
# Value counts (least, most; None = any) and signature per waveform; absent optional values are 0
_ARITY = {'SIN': (3, 6, 'SIN(vo va freq [td [theta [phase]]])'),
          'PWL': (2, None, 'PWL(t1 v1 t2 v2 ...)'),
          'PULSE': (7, 8, 'PULSE(v1 v2 td tr tf pw per [ncycles])'),
          'PWM': (4, 10, 'PWM(vlo vhi freq duty [td [tr [tf [fmod [index [phase]]]]]])')}
_ROUNDING = 16.0 * float(np.finfo(np.float64).eps)   # relative: times this close to a jump / corner are at it
_FIT = 1e-12            # relative slack of the parameter checks (1u + 3u + 1u > 5u in floating point)
_MAX_PERIODS = 1_000_000   # breakpoints() refuses windows over more periods (memory): ask for shorter windows


class SwitchControl:
    """Control of an S element by a switch of the model (CONTROL(<name>)): 1 while that switch is on, else 0, in the
    interface of SourceSpec that the time-controlled switches use. set(on, time) records a change; like an ideal edge
    it is left-continuous (the old level holds at `time`), and nothing is known of the future."""

    sin = pwl = pulse = pwm = None
    period = 1.0   # any length: the level is flat after the last change

    def __init__(self, name):
        self.name = name
        self.reset(False)

    def reset(self, on) -> None:
        """The state `on` from the start, no changes."""
        self._first = bool(on)
        self._changes = np.zeros(0)

    @property
    def on(self) -> bool:
        return self._first ^ bool(self._changes.size % 2)

    @property
    def is_constant(self) -> bool:
        """No change so far: what a study that does not step in time reads."""
        return not self._changes.size

    def set(self, on, time) -> bool:
        """The switch is `on` after `time` (not before the last change); returns whether that is a change."""
        if bool(on) == self.on:
            return False
        if self._changes.size and time < self._changes[-1]:
            raise ValueError(f'CONTROL({self.name}): changes at t = {time:.9g} s, before its last change')
        self._changes = np.append(self._changes, float(time))
        return True

    def value(self, times):
        """1.0 (on) / 0.0 at `times`."""
        changes = np.searchsorted(self._changes, times, side='left')
        return ((changes % 2 == 1) ^ self._first) * 1.0

    def time_tolerance(self, t) -> float:
        return 2.0 * _ROUNDING * abs(t)

    def breakpoints(self, t0, t1) -> np.ndarray:
        """The recorded changes in (t0, t1], both ends within rounding."""
        return self._changes[(self._changes > t0 + self.time_tolerance(t0))
                             & (self._changes <= t1 + self.time_tolerance(t1))]


def parse_value(text, what='value') -> float:
    """Float of a SPICE number with an optional scale suffix (case-insensitive; 'meg' = 1e6, 'm' = 1e-3)."""
    match = _NUMBER.match(str(text).strip())
    if match is None:
        raise ValueError(f'{what}: cannot read {text!r} as a number (SPICE suffixes f p n u m k meg g t{_BRACE_HINT})')
    scale = _SUFFIXES[match.group(2).lower()] if match.group(2) else 1.0
    value = float(match.group(1)) * scale
    if not math.isfinite(value):
        raise ValueError(f'{what}: {text!r} is not finite')
    return value


def _floats(values, count, signature) -> tuple:
    """`count` finite floats of a waveform tuple; ValueError naming the signature otherwise."""
    values = tuple(float(value) for value in values)
    if len(values) != count:
        raise ValueError(f'{signature} needs {count} values, got {len(values)}')
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f'{signature} values must be finite, got {values}')
    return values


def _periods(t, start, period):
    """(k, tau, tol) of times t over periods (start + k period, start + (k + 1) period]: the period index (float; -1
    for t <= start), the time into it in (0, period] and the rounding tolerance per t. Times within rounding of a
    boundary belong to the period the boundary ends (left-continuous)."""
    elapsed = t - start
    tol = _ROUNDING * (np.abs(t) + abs(start) + period)
    nearest = np.round(elapsed / period)
    boundary = np.abs(elapsed - nearest * period) <= tol
    k = np.where(boundary, nearest, np.ceil(elapsed / period)) - 1.0
    tau = np.where(boundary, period, elapsed - k * period)
    return k, np.clip(tau, 0.0, period), tol


def _edge(x, width, tol):
    """Unit step of a time x past an edge midpoint: linear over `width`, or ideal (left-continuous) for width 0."""
    if width > 0.0:
        return np.clip(x / width + 0.5, 0.0, 1.0)
    return (x > tol).astype(np.float64)


def _period_indices(t0, t1, start, period, cycles) -> np.ndarray:
    """Indices (float) of the periods that can hold a corner in (t0, t1]; ValueError over _MAX_PERIODS of them."""
    first = max(0, math.floor((t0 - start) / period) - 1)
    last = math.floor((t1 - start) / period) + 1
    if cycles:
        last = min(last, cycles - 1)
    if last < first:
        return np.zeros(0)
    if last - first + 1 > _MAX_PERIODS:
        raise ValueError(f'breakpoints over {last - first + 1} periods of {period:g} s (more than {_MAX_PERIODS}): ask '
                         'for a shorter window')
    return np.arange(first, last + 1, dtype=np.float64)


@dataclass(frozen=True)
class SourceSpec:
    """Values of an independent source (module header): DC, the AC phasor and at most one transient waveform as a
    tuple: sin (vo, va, freq, td, theta, phase_deg), pwl ((times, values) float arrays, read-only), pulse (v1, v2, td,
    tr, tf, pw, per, ncycles; ncycles int, 0 = no end) or pwm (vlo, vhi, freq, duty, td, tr, tf, fmod, index,
    phase_deg). Checked and normalised on construction (ValueError; model_check, not kept: core.model_check, the
    override of the PWM sampling refusal)."""
    dc: float = 0.0
    ac: complex = 0j
    sin: tuple | None = None
    pwl: tuple | None = None
    pulse: tuple | None = None
    pwm: tuple | None = None
    model_check: InitVar[object] = STRICT

    def __post_init__(self, model_check):
        given = [name for name in WAVEFORMS if getattr(self, name) is not None]
        if len(given) > 1:
            raise ValueError(f'a source takes one transient waveform, got {" and ".join(n.upper() for n in given)}')
        if not math.isfinite(self.dc) or not (math.isfinite(self.ac.real) and math.isfinite(self.ac.imag)):
            raise ValueError(f'source DC / AC values must be finite, got DC {self.dc}, AC {self.ac}')
        for name in given:
            object.__setattr__(self, name, getattr(self, f'_checked_{name}')())
        self.check_sampling(model_check)

    # --- checks (each returns the normalised tuple) -------------------------------------------------------------
    def _checked_sin(self) -> tuple:
        values = _floats(self.sin, 6, _ARITY['SIN'][2])
        if values[3] < 0.0:
            raise ValueError(f'SIN delay td must be >= 0, got {values[3]}')
        return values

    def _checked_pwl(self) -> tuple:
        if len(self.pwl) != 2:
            raise ValueError('PWL takes (times, values)')
        times, levels = (np.array(part, dtype=np.float64).ravel() for part in self.pwl)
        if times.size == 0 or times.size != levels.size:
            raise ValueError(f'PWL needs (time, value) pairs, got {times.size} times and {levels.size} values')
        if not (np.all(np.isfinite(times)) and np.all(np.isfinite(levels))):
            raise ValueError('PWL times and values must be finite')
        late = np.flatnonzero(np.diff(times) <= 0.0)
        if late.size:
            raise ValueError(f'PWL times must increase: {times[late[0] + 1]:g} s stands after {times[late[0]]:g} s')
        if times[0] < 0.0:
            raise ValueError(f'PWL times must be >= 0, got {times[0]}')
        times.setflags(write=False)
        levels.setflags(write=False)
        return times, levels

    def _checked_pulse(self) -> tuple:
        v1, v2, delay, rise, fall, width, period, cycles = _floats(self.pulse, 8, _ARITY['PULSE'][2])
        if min(delay, rise, fall, width) < 0.0:
            raise ValueError(f'PULSE td, tr, tf, pw must be >= 0, got {delay}, {rise}, {fall}, {width}')
        active = rise + width + fall
        if not active > 0.0:
            raise ValueError('PULSE needs tr + pw + tf > 0')
        if period < active * (1.0 - _FIT):
            raise ValueError(f'PULSE period per = {period} is shorter than tr + pw + tf = {active}')
        if cycles < 0.0 or cycles != int(cycles):
            raise ValueError(f'PULSE ncycles must be a whole number >= 0 (0: no end), got {cycles}')
        return v1, v2, delay, rise, fall, width, period, int(cycles)

    def _checked_pwm(self) -> tuple:
        values = _floats(self.pwm, 10, _ARITY['PWM'][2])
        _, _, frequency, duty, delay, rise, fall, modulation, index, _ = values
        if not frequency > 0.0:
            raise ValueError(f'PWM carrier freq must be > 0, got {frequency}')
        if not 0.0 <= duty <= 1.0:
            raise ValueError(f'PWM duty must lie in [0, 1], got {duty}')
        if min(delay, rise, fall, modulation, index) < 0.0:
            raise ValueError(f'PWM td, tr, tf, fmod, index must be >= 0, got {delay}, {rise}, {fall}, {modulation}, '
                             f'{index}')
        if (modulation > 0.0) != (index > 0.0):
            raise ValueError(f'PWM fmod and index go together (both > 0: sinusoidal PWM; both 0: fixed duty), got '
                             f'fmod {modulation}, index {index}')
        low, high = duty - 0.5 * index, duty + 0.5 * index
        if low < 0.0 or high > 1.0:
            raise ValueError(f'PWM duty +- index / 2 must lie in [0, 1], got [{low}, {high}]')
        period = 1.0 / frequency
        least, most = 0.5 * (rise + fall) / period, 1.0 - max(rise, fall) / period
        if low < least * (1.0 - _FIT) or high > most + _FIT:
            raise ValueError(f'PWM edges tr = {rise}, tf = {fall} do not fit in the carrier period T = {period}: the '
                             f'duty must stay in [(tr + tf) / (2 T), 1 - max(tr, tf) / T] = [{least:g}, {most:g}], '
                             f'got [{low:g}, {high:g}]')
        return values

    def check_sampling(self, model_check, label='') -> None:
        """Refusal (model_check) of a PWM modulation at or above half the carrier: one duty sample per period."""
        if self.pwm is None:
            return
        frequency, modulation = self.pwm[2], self.pwm[7]
        if modulation >= 0.5 * frequency:
            model_check.refuse(
                f'{label}PWM fmod = {modulation} must be < freq / 2 = {0.5 * frequency} (one duty sample per carrier '
                'period)',
                'the duty is still sampled once per carrier period, so the output carries the aliased modulation '
                f'frequency {abs(modulation - round(modulation / frequency) * frequency):g} Hz instead of fmod')

    # --- evaluation ----------------------------------------------------------------------------------------------
    @property
    def waveform(self) -> str:
        """The transient waveform: 'sin', 'pwl', 'pulse', 'pwm', or 'dc' without one."""
        for name in WAVEFORMS:
            if getattr(self, name) is not None:
                return name
        return 'dc'

    @property
    def is_constant(self) -> bool:
        """Whether the transient value is the same at every time (then value(0) everywhere, which differs from dc when
        a degenerate waveform is given); a constant source has no breakpoints."""
        if self.sin is not None:
            _, amplitude, frequency, _, damping, _ = self.sin
            return amplitude == 0.0 or (frequency == 0.0 and damping == 0.0)
        if self.pwl is not None:
            return bool(np.all(self.pwl[1] == self.pwl[1][0]))
        if self.pulse is not None:
            return self.pulse[0] == self.pulse[1]
        if self.pwm is not None:
            return self.pwm[0] == self.pwm[1] or (self.pwm[3] == 0.0 and self.pwm[8] == 0.0)
        return True

    def at(self, time) -> float:
        """Transient value at one `time` [s]: the waveform when given, else DC."""
        if self.waveform == 'dc':
            return self.dc
        return float(self.value(time))

    def value(self, time) -> np.ndarray:
        """Transient values at the time(s) [s] (module header definitions; DC without a waveform): float64 of time's
        shape (an array, or a numpy scalar / 0-d array for a scalar time)."""
        t = np.asarray(time, dtype=np.float64)
        if self.sin is not None:
            offset, amplitude, frequency, delay, damping, phase = self.sin
            elapsed = np.maximum(t - delay, 0.0)
            return offset + amplitude * np.exp(-elapsed * damping) * np.sin(
                2.0 * math.pi * frequency * elapsed + math.radians(phase))
        if self.pwl is not None:
            return np.asarray(np.interp(t, *self.pwl), dtype=np.float64)
        if self.pulse is not None:
            low, high, delay, rise, fall, width, period, cycles = self.pulse
            k, tau, tol = _periods(t, delay, period)
            shape = _edge(tau - 0.5 * rise, rise, tol) - _edge(tau - (rise + width + 0.5 * fall), fall, tol)
            active = (k >= 0.0) & (k < cycles) if cycles else k >= 0.0
            return low + (high - low) * np.where(active, shape, 0.0)
        if self.pwm is not None:
            low, high, frequency, _, delay, rise, fall, _, _, _ = self.pwm
            period = 1.0 / frequency
            k, tau, tol = _periods(t, delay, period)
            duty = self._pwm_duty(k)
            shape = (_edge(tau - 0.5 * (1.0 - duty) * period, rise, tol)
                     - _edge(tau - 0.5 * (1.0 + duty) * period, fall, tol))
            return low + (high - low) * np.where(k >= 0.0, shape, 0.0)
        return np.full(t.shape, self.dc)

    def _pwm_duty(self, k):
        """Duty of carrier period(s) k: fixed, or sampled from the modulation at the period start."""
        _, _, frequency, duty, _, _, _, modulation, index, phase = self.pwm
        if modulation == 0.0:
            return duty
        return duty + 0.5 * index * np.sin(2.0 * math.pi * modulation / frequency * k + math.radians(phase))

    @property
    def period(self) -> float:
        """Repetition period [s] of a PULSE / PWM waveform (of a finished pulse train too); 0 for the others. A corner
        is followed by the next one within a period, unless the waveform stays flat."""
        if self.pulse is not None:
            return self.pulse[6]
        return 0.0 if self.pwm is None else 1.0 / self.pwm[2]

    def time_tolerance(self, t) -> float:
        """Rounding [s] within which a corner counts as lying at t: a function of t alone, so that two windows
        meeting at t agree on which of them holds the corner."""
        delay = self.pulse[2] if self.pulse is not None else 0.0 if self.pwm is None else self.pwm[4]
        return _ROUNDING * (2.0 * abs(t) + delay + self.period)

    def breakpoints(self, t0, t1) -> np.ndarray:
        """Sorted corner times in (t0, t1] (float64, maybe empty) where the value or its slope jumps: PWL points,
        PULSE / PWM edge starts and ends (one point per ideal edge), the SIN delay; none for a constant source.
        Both ends are taken within rounding (time_tolerance): a corner at t0 is left out, one at t1 belongs to the
        window (its own time is returned, maybe a rounding error past t1), so windows that meet share no corner and
        lose none; corners within rounding of each other count once. ValueError for t1 < t0, a non-finite bound or
        a window over _MAX_PERIODS carrier periods."""
        t0, t1 = float(t0), float(t1)
        if not (math.isfinite(t0) and math.isfinite(t1) and t1 >= t0):
            raise ValueError(f'breakpoints need finite t0 <= t1, got ({t0}, {t1})')
        if self.is_constant:
            return np.zeros(0)
        if self.sin is not None:
            corners = np.array([self.sin[3]])
        elif self.pwl is not None:
            corners = self.pwl[0]
        elif self.pulse is not None:
            _, _, delay, rise, fall, width, period, cycles = self.pulse
            offsets = np.array([0.0, rise, rise + width, rise + width + fall])
            periods = _period_indices(t0, t1, delay, period, cycles)
            corners = (delay + periods[:, None] * period + offsets).ravel()
        else:
            _, _, frequency, _, delay, rise, fall, _, _, _ = self.pwm
            period = 1.0 / frequency
            periods = _period_indices(t0, t1, delay, period, 0)
            duty = np.broadcast_to(self._pwm_duty(periods), periods.shape)
            rise_mid, fall_mid = 0.5 * (1.0 - duty) * period, 0.5 * (1.0 + duty) * period
            offsets = np.stack([rise_mid - 0.5 * rise, rise_mid + 0.5 * rise, fall_mid - 0.5 * fall,
                                fall_mid + 0.5 * fall], axis=1)
            corners = (delay + periods[:, None] * period + offsets).ravel()
        low, high = self.time_tolerance(t0), self.time_tolerance(t1)
        corners = np.sort(corners[(corners > t0 + low) & (corners <= t1 + high)])
        if corners.size > 1:
            corners = corners[np.concatenate(([True], np.diff(corners) > max(low, high)))]
        return corners


def parse_source(tokens, label='source', model_check=STRICT) -> SourceSpec:
    """SourceSpec of the tokens after a V / I element's nodes (module header grammar); ValueError naming `label` on
    any error (also a second transient waveform, a repeated DC or AC, a bad waveform parameter; model_check:
    SourceSpec)."""
    text = ' '.join(tokens)
    waveforms = _WAVEFORM.findall(text)
    if len(waveforms) > 1:
        raise ValueError(f'{label}: a source takes one transient waveform, got '
                         f'{", ".join(kind.upper() for kind, _ in waveforms)}')
    waveform = {}
    for kind, body in waveforms:
        kind = kind.upper()
        values = [parse_value(token, f'{label} {kind}') for token in body.replace(',', ' ').split()]
        least, most, signature = _ARITY[kind]
        if kind == 'PWL':
            if len(values) < least or len(values) % 2:
                raise ValueError(f'{label}: PWL needs (time, value) pairs, got {len(values)} numbers')
            waveform['pwl'] = (values[0::2], values[1::2])
        else:
            if not least <= len(values) <= most:
                raise ValueError(f'{label}: {signature} takes {least} to {most} values, got {len(values)}')
            waveform[kind.lower()] = tuple(values + [0.0] * (most - len(values)))
    rest = _WAVEFORM.sub(' ', text).split()
    dc = ac = None
    index = 0
    while index < len(rest):
        word = rest[index].upper()
        if word == 'DC' and index + 1 < len(rest) and dc is None:
            dc = parse_value(rest[index + 1], f'{label} DC')
            index += 2
        elif word == 'AC' and index + 1 < len(rest) and ac is None:
            magnitude = parse_value(rest[index + 1], f'{label} AC')
            phase = 0.0
            if index + 2 < len(rest) and _NUMBER.match(rest[index + 2]):
                phase = parse_value(rest[index + 2], f'{label} AC phase')
                index += 1
            ac = complex(magnitude * np.exp(1j * math.radians(phase)))
            index += 2
        elif index == 0 and _NUMBER.match(rest[index]):
            dc = parse_value(rest[index], f'{label} value')
            index += 1
        elif word in ('DC', 'AC') and index + 1 < len(rest):
            raise ValueError(f'{label}: {word} given twice')
        else:
            raise ValueError(f'{label}: cannot read {rest[index]!r} (expected DC v, AC mag [phase], SIN(...), '
                             'PWL(...), PULSE(...), PWM(...))')
    try:
        source = SourceSpec(0.0 if dc is None else dc, 0j if ac is None else ac, **waveform,
                            model_check=reported_elsewhere())
    except ValueError as exc:
        raise ValueError(f'{label}: {exc}') from exc
    source.check_sampling(model_check, f'{label}: ')
    return source
