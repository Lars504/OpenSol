"""Unit drive waveforms f(t) of the time-domain magnetic types (magnetic_fields_transient, _3d): Waveform (sine, step,
sum of sines, free expression of t; a DC offset on the periodic kinds and a smooth ramped start on every kind) and
waveform_value, the drive value amplitude x f(t) every coil, conductor, face and applied field of the solvers reads.
Plain numbers, no model imports: the definitions build a Waveform from their Params (definition_waveforms.py)."""
import math
from dataclasses import dataclass

WAVEFORM_KINDS = ('sine', 'constant', 'sum_of_sines', 'expression')
PERIODIC_KINDS = ('sine', 'sum_of_sines')


@dataclass(frozen=True, eq=False)
class Waveform:
    """Unit waveform f(t) [1]: r(t) (offset + p(t)) with p(t) = sin(2 pi f t + phase) ('sine'), sum_k a_k sin(2 pi n_k
    f t + phase_k) ('sum_of_sines', harmonics = ((n_k, a_k, phase_k deg), ...), n_k > 0), 1 ('constant', from t = 0+)
    or function(t) ('expression', offset ignored); r(t) = sin^2(pi t / (2 ramp_time)) below ramp_time, else 1 (no ramp
    at ramp_time 0). offset only on the periodic kinds. period(): 1 / f of a periodic kind with whole orders, else
    None."""
    kind: str = 'sine'
    frequency: float = 50.0
    phase: float = 0.0
    offset: float = 0.0
    harmonics: tuple = ()
    ramp_time: float = 0.0
    function: object = None
    text: str = ''

    def __post_init__(self):
        if self.kind not in WAVEFORM_KINDS:
            raise ValueError(f'waveform must be one of {WAVEFORM_KINDS}, got {self.kind!r}')
        if not (math.isfinite(self.frequency) and self.frequency >= 0.0):
            raise ValueError(f'waveform frequency must be finite and >= 0 Hz, got {self.frequency}')
        if not (math.isfinite(self.ramp_time) and self.ramp_time >= 0.0):
            raise ValueError(f'waveform ramp_time must be finite and >= 0 s, got {self.ramp_time}')
        if not math.isfinite(self.offset):
            raise ValueError(f'waveform offset must be finite, got {self.offset}')
        if self.kind == 'sum_of_sines':
            if not self.harmonics:
                raise ValueError('a sum_of_sines waveform needs at least one harmonic (order, amplitude, phase)')
            for term in self.harmonics:
                if len(term) != 3 or not all(math.isfinite(float(value)) for value in term) or not float(term[0]) > 0:
                    raise ValueError(f'sum_of_sines harmonic {term!r}: need (order > 0, amplitude, phase deg), all '
                                     f'finite')
        if self.kind == 'expression' and not callable(self.function):
            raise ValueError('an expression waveform needs a callable function(t)')
        object.__setattr__(self, '_terms', self._compiled_terms())

    def _compiled_terms(self):
        """((omega, amplitude, phase rad), ...) of the periodic part."""
        omega = 2.0 * math.pi * float(self.frequency)
        if self.kind == 'sine':
            return ((omega, 1.0, math.radians(float(self.phase))),)
        if self.kind == 'sum_of_sines':
            return tuple((omega * float(order), float(amplitude), math.radians(float(phase)))
                         for order, amplitude, phase in self.harmonics)
        return ()

    def ramp(self, time) -> float:
        if self.ramp_time <= 0.0 or time >= self.ramp_time:
            return 1.0
        if time <= 0.0:
            return 0.0
        return math.sin(0.5 * math.pi * time / self.ramp_time) ** 2

    def __call__(self, time) -> float:
        time = float(time)
        if self.kind == 'constant':
            value = 1.0
        elif self.kind == 'expression':
            value = float(self.function(time))
            if not math.isfinite(value):
                raise ValueError(f'waveform expression {self.text!r} is not finite at t = {time:g} s')
        else:
            value = self.offset + sum(amplitude * math.sin(omega * time + phase)
                                      for omega, amplitude, phase in self._terms)
        return self.ramp(time) * value

    def period(self):
        """1 / frequency of a periodic kind whose orders are whole numbers (frequency > 0), else None."""
        if self.kind not in PERIODIC_KINDS or self.frequency <= 0.0:
            return None
        if self.kind == 'sum_of_sines' and any(abs(float(order) - round(float(order))) > 1e-12
                                               for order, _, _ in self.harmonics):
            return None
        return 1.0 / float(self.frequency)

    def describe(self) -> str:
        if self.kind == 'expression':
            return f'expression {self.text!r}'
        return self.kind


SINE = Waveform('sine')


def as_waveform(waveform, frequency=50.0, phase=0.0) -> Waveform:
    """A Waveform passes through; a kind name 'sine' / 'constant' (the scripting form) becomes one with frequency and
    phase [deg]; anything else raises."""
    if isinstance(waveform, Waveform):
        return waveform
    if waveform in ('sine', 'constant'):
        return Waveform(str(waveform), float(frequency), float(phase))
    raise ValueError(f"waveform must be a Waveform or 'sine' / 'constant' (the other kinds need their settings: "
                     f"waveforms.Waveform), got {waveform!r}")


def waveform_value(waveform, amplitude, frequency, phase, time) -> float:
    """amplitude x f(t) of a Waveform (frequency / phase then ignored) or of a kind name 'sine' / 'constant'."""
    return float(amplitude) * as_waveform(waveform, frequency, phase)(time)


def common_period(waveforms):
    """The period shared by the periodic waveforms (None, constant and ramped-off parts ignored): the largest of
    their periods when every other is a whole fraction of it (1e-9 relative), else None; None also when no waveform
    is periodic."""
    periods = [waveform.period() for waveform in waveforms
               if waveform is not None and waveform.kind != 'constant']
    if not periods or any(period is None for period in periods):
        return None
    longest = max(periods)
    for period in periods:
        ratio = longest / period
        if abs(ratio - round(ratio)) > 1e-9 * ratio:
            return None
    return longest
