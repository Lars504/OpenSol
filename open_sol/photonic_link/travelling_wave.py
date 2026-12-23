"""Travelling-wave electrodes of electro-optic modulators (host numpy, scipy for tables): the microwave line from its
parameters per length, loading by junctions, and the electro-optic frequency response of a line between a source and a
termination, with loss, velocity mismatch and reflections.

Line, exp(+j omega t), peak phasors of voltage V and forward current I along z:
    dV/dz = -Z I,  Z = R + j omega L [ohm/m],    dI/dz = -Y V,  Y = G + j omega C [S/m]
    gamma = sqrt(Z Y) = alpha + j beta,  Z_c = sqrt(Z / Y),  n_RF = c beta / omega,  loss = 8.686 alpha [dB/m]
R, L and C tables are interpolated in sqrt(f), G tables in f. Below the first frequency R, L, C
stay and G falls as f (constant loss tangent; give a row at 0 Hz for a leakage at dc). Above the last one G grows as f,
and R as sqrt(f) with the internal inductance R / omega of the skin effect,
L(f) = L_n + (R_n / omega_n) (sqrt(f_n / f) - 1); a table that ends with R_n > omega_n L_n / 2 is not
in the skin effect yet: its R and L stay.

Load, a shunt admittance per length across the line, e.g. the reverse-biased junction behind its series resistance:
    Y_load = fill j omega C_j / (1 + j omega R_s C_j),    V_junction / V = 1 / (1 + j omega R_s C_j)
Continuous, or lumped once per period p (segmented electrode): the cell line(p/2), Y_load p, line(p/2) has
    cosh(gamma p) = A,  Z_c = sqrt(B / C)   of its exact chain matrix [A B; C A]
and the uniform line of that gamma and Z_c replaces it: exact at the ends of the cells, while the voltage at the loads
differs by a share of up to about (|gamma| p)^2 / 8, so |gamma| p > 1 at the end of the table is refused.

Electro-optic response. Source voltage V_s behind Z_s at z = 0, termination Z_t at z = L, light from z = 0 at c / n_g.
Light that enters at time t meets the voltage of time t + z n_g / c, so what it collects over the length is
    m(omega) = (1 / L) integral_0^L V(z) exp(+j b z / L) dz,    b = omega n_g L / c
    V(z) = V_L (cosh(l u) + (Z L / Z_t) sinh(l u) / l),    u = 1 - z / L,  l = gamma L
in closed form with F(x) = (1 - e^-x) / x, forward f = F(l - j b), backward g = e^(j b - l) F(l + j b):
    m = V_L e^l ((f + g) / 2 + (Z L / Z_t) (f - g) / (2 l))
written without Z_c, so it holds at 0 Hz, for open and shorted ends. Matched at both ends only f stays:
m = (V_s / 2) F(l - j b), with |F| = |sin(x) / x|, x = omega (n_RF - n_g) L / 2c without loss, and
(1 - e^(-alpha L)) / (alpha L) without mismatch. transfer(f) = m / V_s times the voltage ratio of the load;
response(f) = transfer(f) / transfer(0).

A phase shift phi = pi V / V_pi of the section at dc is thus pi / V_pi response(f) V at frequency f, V the mean voltage
of the electrode at low frequency (half the source voltage for Z_s = Z_t and a line of low resistance). The light is
taken at one group index, without loss along the electrode; the microwave reflections are those of the two ends.

Bandwidth. The photocurrent of a modulator at quadrature follows |m|. `bandwidth` is by default the 3 dB electro-optic
(electrical) one, relative to 0 Hz: 20 log10 |response| = -3.01 dB, |m| down to 1 / sqrt(2) (a measurement that takes 1
GHz as its zero leaves out the fall below it). The '3 dB optical' one, |m| down to 1 / 2, is
level_db = 6.02. A matched line without mismatch reaches |F| = 1 / sqrt(2) at alpha L = 0.738, where its own S21 is
-6.41 dB: the 6.4 dB rule of electrical measurements; mismatch, reflections and a junction pole make it invalid.

Push-pull: a coplanar line whose field crosses both arms with opposite signs drives both with one voltage: the two
PhaseSections get the same waveform and the same response and laws of opposite sign, and V_pi of the Mach-Zehnder is
half that of an arm. One driven arm: V_pi of the arm. Two lines with +V / 2 and -V / 2: V_pi of an arm, V the
voltage between the lines."""
import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from ..core.constants import C0
from ..core.model_check import SCRIPT_STRICT
from .rational import rational_response
from .signals import BandLimitedResponse, not_negative, positive, require_causal

_DECIBEL_PER_NEPER = 20.0 / math.log(10.0)
THREE_DECIBEL = 10.0 * math.log10(2.0)   # level of half the power
_ROUND_OFF = 1e-9                        # negative R or G this small beside omega L or omega C are 0
_SHORT_LINE = 1e-2                       # |l| below which (f - g) / 2l is integrated instead (cancellation)
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(16)
_NODES, _WEIGHTS = 0.5 * (_NODES + 1.0), 0.5 * _WEIGHTS           # on [0, 1]
_LONGEST_CELL = 1.0                      # |gamma| x period
_SEARCH = 400                            # frequencies of a bandwidth search, at least
_PER_RIPPLE = 20                         # and per ripple c / (2 n L) of the standing wave
_LENGTH_FACTOR = 1.1                     # steps of the search for a length
_FIT_LEVEL = 0.1                         # a rational fit covers the response until it first falls to this


def _frequencies(frequency) -> np.ndarray:
    frequency = np.asarray(frequency, dtype=np.float64)
    if not np.all(np.isfinite(frequency)) or np.any(frequency < 0.0):
        raise ValueError('frequencies must be finite and >= 0 [Hz]')
    return frequency


def _falling_mean(x) -> np.ndarray:
    """F(x) = (1 - e^-x) / x, 1 at 0 (complex x)."""
    at_zero = x == 0.0
    return np.where(at_zero, 1.0, -np.expm1(-x) / np.where(at_zero, 1.0, x))


def _tabulated(frequency, columns) -> tuple:
    """(ascending frequencies (n,), columns (k, n)) checked; a number stands for a constant column."""
    frequency = np.atleast_1d(_frequencies(frequency))
    columns = np.array([np.broadcast_to(np.asarray(column, dtype=np.float64), frequency.shape) for column in columns])
    if frequency.ndim != 1 or np.any(np.diff(frequency) <= 0.0) or not frequency[-1] > 0.0:
        raise ValueError('a line table needs strictly ascending frequencies [Hz], the last one > 0')
    if not np.all(np.isfinite(columns)):
        raise ValueError('a line table needs finite values')
    return frequency, columns


def _interpolator(frequency, columns, power=0.5):
    """f -> (k, ...) monotone cubic in f^power through the columns (k, n), the end values outside."""
    if frequency.size == 1:
        return lambda f: np.broadcast_to(columns[:, :1].reshape((-1,) + (1,) * f.ndim), (len(columns),) + f.shape)
    from scipy.interpolate import PchipInterpolator
    curve = PchipInterpolator(frequency ** power, columns, axis=1)
    return lambda f: curve(np.clip(f, frequency[0], frequency[-1]) ** power)


# ---- loads ----
@dataclass(frozen=True, eq=False)
class ShuntLoad:
    """Admittance per length across the line (module header): admittance f -> Y [S/m], averaged over the length;
    transfer f -> voltage of the electro-optic junction / voltage of the line (None: 1); period [m], 0 = continuous;
    highest [Hz] of a tabulated one."""
    admittance: object
    transfer: object = None
    period: float = 0.0
    highest: float = math.inf

    def __post_init__(self):
        not_negative('period', self.period, 'm')


def series_junction(resistance, capacitance, fill=1.0, period=0.0) -> ShuntLoad:
    """Junction of capacitance [F/m] behind a series resistance [ohm m], both per length of junction, over the share
    `fill` of the electrode (small-signal run: C and R C = 1 / (2 pi f_3dB) at the bias)."""
    resistance = not_negative('resistance', resistance, 'ohm m')
    capacitance = positive('capacitance', capacitance, 'F/m')
    if not 0.0 < fill <= 1.0:
        raise ValueError(f'series_junction: fill must lie in (0, 1], got {fill!r}')

    def transfer(frequency):
        return 1.0 / (1.0 + 2j * math.pi * resistance * capacitance * frequency)

    def admittance(frequency):
        return fill * 2j * math.pi * capacitance * frequency * transfer(frequency)
    return ShuntLoad(admittance, transfer, period)


def tabulated_load(frequency, conductance, capacitance, fill=1.0, period=0.0, transfer=None) -> ShuntLoad:
    """Load from a small-signal sweep: conductance [S/m] and capacitance [F/m] (n,) at ascending frequencies [Hz], e.g.
    x, series G and C of a small_signal_admittance result of a planar drift_diffusion model. The table holds no internal
    voltage: `transfer` f -> ratio of the modulated index change to that at 0 Hz, None = 1 (then the bandwidth misses
    the pole of the junction)."""
    frequency, columns = _tabulated(frequency, (conductance, capacitance))
    if np.any(columns < 0.0) or not 0.0 < fill <= 1.0:
        raise ValueError('tabulated_load: conductance and capacitance must be >= 0 and fill in (0, 1]')
    curve = _interpolator(frequency, columns)

    def admittance(f):
        f = np.asarray(f, dtype=np.float64)
        parallel, farads = curve(f)
        if frequency[0] > 0.0:                      # a series R C: G ~ f^2 below its corner
            parallel = parallel * np.minimum(f / frequency[0], 1.0) ** 2
        return fill * (parallel + 2j * math.pi * f * farads)
    return ShuntLoad(admittance, transfer, period, float(frequency[-1]))


# ---- line ----
@dataclass(frozen=True, eq=False)
class TransmissionLine:
    """Microwave line from its parameters per length at ascending frequencies (n,) [Hz]: resistance [ohm/m], inductance
    [H/m], conductance [S/m], capacitance [F/m], arrays (n,) or numbers (module header; line_extraction makes them from
    field solutions); load: ShuntLoad of `loaded`. Refused when it is not passive."""
    frequency: np.ndarray
    resistance: np.ndarray
    inductance: np.ndarray
    conductance: np.ndarray
    capacitance: np.ndarray
    load: ShuntLoad = None
    model_check: object = SCRIPT_STRICT

    def __post_init__(self):
        frequency, columns = _tabulated(self.frequency, (self.resistance, self.inductance, self.conductance,
                                                         self.capacitance))
        omega = 2.0 * math.pi * frequency
        if np.any(columns[1] <= 0.0) or np.any(columns[3] <= 0.0):
            raise ValueError('TransmissionLine: inductance and capacitance per length must be > 0')
        for row, name in ((0, 'resistance'), (2, 'conductance')):
            if np.any(columns[row] < -_ROUND_OFF * omega * columns[row + 1]):
                raise ValueError(f'TransmissionLine: negative {name} per length (at '
                                 f'{frequency[np.argmin(columns[row])]:.4g} Hz): the line would amplify. A sign or '
                                 'the exp(-i omega t) convention, or an impedance whose phase does not fit the loss')
            columns[row] = np.maximum(columns[row], 0.0)
        for name, values in (('frequency', frequency), *zip(('resistance', 'inductance', 'conductance', 'capacitance'),
                                                            columns)):
            object.__setattr__(self, name, values)
        if self.load is not None and self.load.period > 0.0:
            cell = float(abs(self.propagation(self.highest))) * self.load.period
            if cell > _LONGEST_CELL:
                self.model_check.refuse(
                    f'TransmissionLine: one period of the load is {cell:.3g} / |gamma| long at '
                    f'{self.highest * 1e-9:.4g} GHz, near the stop band of the segmented line: shorten the period or '
                    'end the table lower', 'the mean of the voltage over the light path is not that of the segments')

    @property
    def highest(self) -> float:
        """Last frequency [Hz] that every table of the line holds."""
        return float(self.frequency[-1] if self.load is None else min(self.frequency[-1], self.load.highest))

    @cached_property
    def _curves(self):
        """(R, L, C) and (G,) as functions of the frequency."""
        return (_interpolator(self.frequency, np.array([self.resistance, self.inductance, self.capacitance])),
                _interpolator(self.frequency, self.conductance[None], 1.0))

    def _unloaded(self, frequency) -> tuple:
        """(Z, Y) per length of the line without its load (module header)."""
        rows, leakage = self._curves
        (resistance, inductance, capacitance), (conductance,) = rows(frequency), leakage(frequency)
        first, last = float(self.frequency[0]), float(self.frequency[-1])
        conductance = conductance * np.maximum(frequency / last, 1.0)
        if first > 0.0:
            conductance = conductance * np.minimum(frequency / first, 1.0)
        internal = self.resistance[-1] / (2.0 * math.pi * last)
        if internal <= 0.5 * self.inductance[-1]:
            ratio = np.sqrt(np.maximum(frequency / last, 1.0))
            resistance, inductance = resistance * ratio, inductance + internal * (1.0 / ratio - 1.0)
        omega = 2j * math.pi * frequency
        return resistance + omega * inductance, conductance + omega * capacitance

    def series_shunt(self, frequency) -> tuple:
        """(Z [ohm/m], Y [S/m]) at frequencies [Hz], loaded: of the equivalent uniform line for a periodic load."""
        frequency = _frequencies(frequency)
        series, shunt = self._unloaded(frequency)
        if self.load is None:
            return series, shunt
        extra = np.asarray(self.load.admittance(frequency), dtype=np.complex128)
        if np.any(extra.real < -_ROUND_OFF * np.abs(extra)):
            raise ValueError('TransmissionLine: the load has a negative conductance: it would amplify')
        if self.load.period == 0.0:
            return series, shunt + extra
        period = self.load.period
        series, shunt, extra = series * period, shunt * period, extra * period             # of one cell
        angle = np.sqrt(series * shunt)                    # every function below is even in it
        whole, half = _sinhc(angle), _sinhc(0.5 * angle)
        diagonal = np.cosh(angle) + 0.5 * extra * series * whole
        upper = series * whole + 0.25 * extra * (series * half) ** 2
        lower = shunt * whole + extra * np.cosh(0.5 * angle) ** 2
        spread = _sinhc(np.arccosh(diagonal))              # sinh(gamma p) / (gamma p)
        return upper / (spread * period), lower / (spread * period)

    def propagation(self, frequency) -> np.ndarray:
        """gamma = alpha + j beta [1/m]."""
        series, shunt = self.series_shunt(frequency)
        root = np.sqrt(series * shunt)
        return np.where(root.imag < 0.0, -root, root)

    def characteristic_impedance(self, frequency) -> np.ndarray:
        """Z_c [ohm] (complex), at frequencies > 0."""
        series, shunt = self.series_shunt(frequency)
        if np.any(shunt == 0.0):
            raise ValueError('characteristic_impedance: a line without conductance has none at 0 Hz')
        return np.sqrt(series / shunt)

    def index(self, frequency) -> np.ndarray:
        """Effective index n_RF of the phase velocity, at frequencies > 0."""
        frequency = _frequencies(frequency)
        if np.any(frequency == 0.0):
            raise ValueError('index: the phase velocity is not defined at 0 Hz')
        return self.propagation(frequency).imag * C0 / (2.0 * math.pi * frequency)

    def loss_db_per_m(self, frequency) -> np.ndarray:
        return _DECIBEL_PER_NEPER * self.propagation(frequency).real

    def loaded(self, load) -> 'TransmissionLine':
        """The line with a ShuntLoad (series_junction, tabulated_load)."""
        if self.load is not None:
            raise ValueError('TransmissionLine: the line already carries a load')
        return TransmissionLine(self.frequency, self.resistance, self.inductance, self.conductance, self.capacitance,
                                load, self.model_check)

    def s_parameters(self, frequency, length, reference=50.0) -> np.ndarray:
        """S (..., 2, 2) of `length` [m] at frequencies (...) for a real reference impedance [ohm]: port 0 the source
        end, port 1 the termination end (core.sparameters.SParameters(frequency, s, ('in', 'out'),
        normalization='power_wave', references=...) writes a Touchstone file)."""
        reference, length = positive('reference', reference, 'ohm'), positive('length', length, 'm')
        series, shunt = self.series_shunt(frequency)
        angle = np.sqrt(series * shunt) * length
        mean = _falling_mean(2.0 * angle)                  # chain matrix times e^-l
        upper, lower = series * length * mean / reference, shunt * length * mean * reference
        total = 1.0 + np.exp(-2.0 * angle) + upper + lower
        reflected, passed = (upper - lower) / total, 2.0 * np.exp(-angle) / total
        return np.stack([np.stack([reflected, passed], axis=-1), np.stack([passed, reflected], axis=-1)], axis=-2)


def _sinhc(x) -> np.ndarray:
    """sinh(x) / x, 1 at 0 (complex x)."""
    at_zero = x == 0.0
    return np.where(at_zero, 1.0, np.sinh(x) / np.where(at_zero, 1.0, x))


def line_from_wave(frequency, effective_index, impedance, loss_db_per_m=0.0, model_check=SCRIPT_STRICT) \
        -> TransmissionLine:
    """TransmissionLine from its wave quantities at ascending frequencies (n,) > 0 [Hz]: microwave index, loss [dB/m]
    and characteristic impedance [ohm] (complex or real), measured or from a full-wave mode:
    gamma = j omega n / c + loss / 8.686, R + j omega L = gamma Z_c, G + j omega C = gamma / Z_c.
    A complex index n' - j n'' (a mode solver's, exp(+j omega t)) brings its loss itself. A real impedance beside loss
    gives a distortionless line (R / L = G / C)."""
    frequency = np.atleast_1d(_frequencies(frequency))
    if np.any(frequency == 0.0):
        raise ValueError('line_from_wave: frequencies must be > 0')
    omega = 2.0 * math.pi * frequency
    gamma = 1j * omega / C0 * np.asarray(effective_index) + np.asarray(loss_db_per_m) / _DECIBEL_PER_NEPER
    series, shunt = gamma * np.asarray(impedance), gamma / np.asarray(impedance)
    return TransmissionLine(frequency, series.real, series.imag / omega, shunt.real, shunt.imag / omega,
                            model_check=model_check)


# ---- electrode ----
@dataclass(frozen=True, eq=False)
class Electrode:
    """A line of `length` [m] along light of group index `group_index`, between a source and a termination (module
    header). Impedances [ohm]: a number >= 0 or a function of the frequency [Hz]; termination math.inf = open end, 0 =
    short; source_impedance 0 = the voltage at the input itself is given."""
    line: TransmissionLine
    length: float
    group_index: float
    source_impedance: object = 50.0
    termination: object = 50.0
    model_check: object = SCRIPT_STRICT

    def __post_init__(self):
        positive('length', self.length, 'm')
        not_negative('group_index', self.group_index)

    def _impedance(self, name, frequency) -> np.ndarray:
        value = getattr(self, name)
        value = np.asarray(value(frequency) if callable(value) else value, dtype=np.complex128)
        value = np.broadcast_to(value, frequency.shape)
        infinite = np.isinf(value)
        if (np.any(np.isnan(value)) or np.any(value.real < 0.0)
                or (name == 'source_impedance' and np.any(infinite))):
            raise ValueError(f'Electrode: {name} must be passive [ohm]' + (
                ' and finite' if name == 'source_impedance' else ''))
        return value

    def _solution(self, frequency) -> tuple:
        """(mean voltage of the junction along the light, input voltage, input current), one common factor left out."""
        series, shunt = self.line.series_shunt(frequency)
        series, shunt = series * self.length, shunt * self.length
        angle = np.sqrt(series * shunt)                                               # l
        walk = 2j * math.pi * frequency * (self.group_index * self.length / C0)       # j b
        forward = _falling_mean(angle - walk)
        turn = np.exp(walk - angle)
        backward = turn * _falling_mean(angle + walk)
        near = np.abs(angle) < _SHORT_LINE
        slope = (forward - backward) / np.where(near, 1.0, 2.0 * angle)
        if np.any(near):                # integral of u sinh(l u) / (l u) exp(-j b u)
            u = _NODES.reshape((-1,) + (1,) * angle.ndim)
            weights = _WEIGHTS.reshape(u.shape)
            small = np.where(near, angle, 0.0)
            slope = np.where(near, turn * np.sum(weights * u * _sinhc(small * u) * np.exp(-walk * u), axis=0), slope)
        end = self._impedance('termination', frequency)
        large = np.abs(end) > 1.0                          # V_L : I_L = Z_t : 1
        open_end = np.isinf(end)
        end = np.where(open_end, 1.0, end)
        voltage = np.where(large, 1.0, end)
        current = np.where(open_end, 0.0, np.where(large, 1.0 / np.where(large, end, 1.0), 1.0))
        cosine, sine = 0.5 * (1.0 + np.exp(-2.0 * angle)), _falling_mean(2.0 * angle)               # times e^-l
        mean = voltage * 0.5 * (forward + backward) + current * series * slope
        load = self.line.load
        if load is not None and load.transfer is not None:
            mean = mean * load.transfer(frequency)
        return (mean, voltage * cosine + current * series * sine, voltage * shunt * sine + current * cosine)

    def transfer(self, frequency) -> np.ndarray:
        """Mean junction voltage along the light over the source voltage (module header), complex."""
        frequency = _frequencies(frequency)
        mean, voltage, current = self._solution(frequency)
        source = voltage + self._impedance('source_impedance', frequency) * current
        if np.any(source == 0.0):
            raise ValueError('Electrode: a short without any resistance on an ideal voltage source')
        return mean / source

    @cached_property
    def dc_transfer(self) -> float:
        """transfer(0): source voltage x this = the drive voltage that a section with response `response` takes."""
        value = complex(self.transfer(0.0))
        if not value.real > 0.0 or abs(value.imag) > 1e-9 * value.real:
            raise ValueError(f'Electrode: the voltage at 0 Hz is {value:.4g} of the source voltage (a shorted end, or '
                             'a source or termination without a real impedance there): `response` is not defined, use '
                             'transfer')
        return value.real

    def response(self, frequency) -> np.ndarray:
        """transfer / dc_transfer: 1 at 0 Hz."""
        return self.transfer(frequency) / self.dc_transfer

    def port_transfer(self, frequency) -> np.ndarray:
        """Mean junction voltage along the light over the voltage at the input of the line."""
        mean, voltage, _ = self._solution(_frequencies(frequency))
        return mean / voltage

    def input_admittance(self, frequency) -> np.ndarray:
        """Current into the terminated line over the voltage at its input [S]."""
        _, voltage, current = self._solution(_frequencies(frequency))
        return current / voltage

    def _search(self, highest) -> np.ndarray:
        """Frequencies from 0 to highest that resolve the standing waves."""
        turns = float(self.line.propagation(highest).imag) * self.length / math.pi + highest * self._transit()
        return np.linspace(0.0, highest, max(_SEARCH, math.ceil(_PER_RIPPLE * turns)) + 1)

    def bandwidth(self, level_db=THREE_DECIBEL) -> float:
        """First frequency [Hz] at which 20 log10 |response| falls to -level_db (module header: which bandwidth);
        ValueError when it stays above over the line's table."""
        from scipy.optimize import brentq
        target = 10.0 ** (-positive('level_db', level_db, 'dB') / 20.0)
        frequency = self._search(self.line.highest)
        below = np.flatnonzero(np.abs(self.response(frequency)) <= target)
        if not below.size:
            raise ValueError(f'Electrode: the response stays above -{level_db:.4g} dB up to '
                             f'{self.line.highest * 1e-9:.6g} GHz, the end of the line table: continue the table')
        k = int(below[0])
        return float(brentq(lambda f: float(abs(self.response(f))) - target, frequency[k - 1], frequency[k],
                            xtol=1e-9 * frequency[-1], rtol=1e-12))

    def longest(self, bandwidth, level_db=THREE_DECIBEL) -> float:
        """Largest length [m] whose response stays above -level_db up to `bandwidth` [Hz], the other data as here (the
        first length that fails ends the search, in steps of 10 %); math.inf when none up to 1000 x `length` fails."""
        from dataclasses import replace

        from scipy.optimize import brentq
        bandwidth = positive('bandwidth', bandwidth, 'Hz')
        target = 10.0 ** (-positive('level_db', level_db, 'dB') / 20.0)
        if bandwidth > self.line.highest:
            raise ValueError(f'Electrode: the line table ends at {self.line.highest * 1e-9:.6g} GHz, below the asked '
                             'bandwidth')

        def margin(length):
            other = replace(self, length=length)
            return float(np.min(np.abs(other.response(other._search(bandwidth))))) - target
        index = max(float(self.line.index(bandwidth)), self.group_index)
        shorter = min(1e-3 * C0 / (bandwidth * index), 1e-3 * self.length)
        if margin(shorter) <= 0.0:
            raise ValueError(f'Electrode: even a very short electrode falls below -{level_db:.4g} dB at '
                             f'{bandwidth * 1e-9:.6g} GHz (junction or source limit)')
        while shorter < 1e3 * self.length:
            longer = shorter * _LENGTH_FACTOR
            if margin(longer) <= 0.0:
                return float(brentq(margin, shorter, longer, xtol=1e-9 * longer, rtol=1e-12))
            shorter = longer
        return math.inf

    def _transit(self) -> float:
        """Transit time of the light [s]: the response is referred to light at z = 0, up to this ahead of causal."""
        return self.group_index * self.length / C0

    def _echo(self) -> float:
        """Time [s] over which the response rings: the light and four round trips of the line."""
        return self._transit() + 8.0 * float(self.line.index(self.line.highest)) * self.length / C0

    def time_response(self, outside=1e-3) -> BandLimitedResponse:
        """`response` for PhaseSection.response, checked for causality: the drive voltage is then dc_transfer x the
        waveform of the source. More than `outside` of the output power beyond the line table is refused."""
        require_causal(self.response, self.line.highest, self._transit(), self._echo(), self.model_check)
        return BandLimitedResponse(self.response, self.line.highest, outside, self.model_check)

    def port_fit(self, highest=None, tolerance=0.02, most_poles=12) -> tuple:
        """(port_transfer, input_admittance) as RationalResponses up to `highest` [Hz], default where the port transfer
        first falls to 0.1 of that at 0 Hz (or the end of the line table): the electrode at its own input, for a circuit
        simulator. A line faster than the light gets the lead of its voltage as `delay`."""
        frequency = self._search(self.line.highest)[1:]
        if highest is None:
            below = np.flatnonzero(np.abs(self.port_transfer(frequency)) <= _FIT_LEVEL * abs(self.port_transfer(0.0)))
            highest = float(frequency[below[0] if below.size else -1])
        elif highest > self.line.highest:
            raise ValueError(f'port_fit: highest {highest:.4g} Hz lies beyond the line table, which ends at '
                             f'{self.line.highest:.4g} Hz')
        lowest_index = float(np.min(self.line.index(np.linspace(0.0, highest, _SEARCH + 1)[1:])))
        lead = (self.group_index - lowest_index) * self.length / C0
        return (rational_response(self.port_transfer, highest, tolerance, most_poles, max(lead, 0.0),
                                  model_check=self.model_check),
                rational_response(self.input_admittance, highest, tolerance, most_poles, proper=True, passive=True,
                                  model_check=self.model_check))
