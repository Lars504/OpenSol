"""Electrical signals of an optical link (host numpy): pseudo-random bit sequences, two- and four-level symbols, the
drive waveform with finite edges, and low-pass frequency responses applied to a repeating waveform.

A waveform is one period of a pattern that repeats for ever: n samples, time_step [s] apart. Filters act on its discrete
spectrum, so what leaves the end of the record enters at its start: exact for a repeated pattern, not an error to be
padded away. A record that does not close on itself (laser light with phase noise, a turn-on) is wrong for the memory of
the filters around symbol 0: the analysis takes `skip` for that.

A response is a function H(frequency >= 0 [Hz]) -> complex, exp(+j omega t): a causal pole is 1 / (1 + j f / B). None is
a flat response. Two in series: lambda f: first(f) * second(f).

A BandLimitedResponse is known up to a highest frequency only (tabulated_response, travelling_wave.Electrode.
time_response): `filtered` refuses a waveform with more than `outside` of its output power beyond. A product written as
a lambda loses that check."""
import math
from dataclasses import dataclass

import numpy as np

from ..core.model_check import SCRIPT_STRICT

# x^p + x^q + ... + 1 as b[n] = b[n - p] xor b[n - q] ...: the maximal-length polynomials of ITU-T O.150 (7, 9, 11,
# 15, 23, 31) and the one of the IEEE 802.3 test pattern PRBS13Q (13). No output inversion.
PRBS_TAPS = {7: (7, 6), 9: (9, 5), 11: (11, 9), 13: (13, 12, 2, 1), 15: (15, 14), 23: (23, 18), 31: (31, 28)}
_LONGEST_DEFAULT = 2 ** 23
# bit pair (first bit is the high one) of each of the four levels, and as it is its own inverse the level of each pair
GRAY = np.array([0, 1, 3, 2])
_BESSEL_CUTOFF = 2.113917674904216       # |105 / (105 + 105 s + 45 s^2 + 10 s^3 + s^4)|^2 = 1/2 at s = j times this
_CAUSAL_POINTS = 2048                    # frequencies of the causality check, at least
_CAUSAL_GUARD = 6                        # its time samples before t = 0 that the taper of the band smears into
_ANTICAUSAL_SHARE = 1e-2                 # largest share of the energy before t = 0 (chosen, not calibrated)


def positive(name, value, unit='') -> float:
    """float(value) if finite and > 0, else ValueError."""
    value = float(value)
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f'{name} must be finite and > 0{f" [{unit}]" if unit else ""}, got {value!r}')
    return value


def not_negative(name, value, unit='') -> float:
    """float(value) if finite and >= 0, else ValueError."""
    value = float(value)
    if not (math.isfinite(value) and value >= 0.0):
        raise ValueError(f'{name} must be finite and >= 0{f" [{unit}]" if unit else ""}, got {value!r}')
    return value


def real_waveform(name, values) -> np.ndarray:
    """values as a finite float64 array (..., n >= 2)."""
    if np.iscomplexobj(values):
        raise ValueError(f'{name} must be real')
    values = np.asarray(values, dtype=np.float64)
    if values.ndim < 1 or values.shape[-1] < 2 or not np.all(np.isfinite(values)):
        raise ValueError(f'{name} must be a finite array of at least 2 samples, got shape {values.shape}')
    return values


# ---- patterns ----
def prbs(order, length=None, register=None) -> np.ndarray:
    """Pseudo-random bits (length,) uint8 of the polynomial PRBS_TAPS[order]; default one period 2^order - 1. register:
    the first `order` bits as an integer (first bit highest), default all ones."""
    if order not in PRBS_TAPS:
        raise ValueError(f'prbs: order must be one of {tuple(PRBS_TAPS)}, got {order!r}')
    taps, period = PRBS_TAPS[order], 2 ** order - 1
    if length is None:
        if period > _LONGEST_DEFAULT:
            raise ValueError(f'prbs: one period of order {order} has {period} bits: give a length')
        length = period
    length, register = int(length), period if register is None else int(register)
    if length < 1 or not 1 <= register <= period:
        raise ValueError(f'prbs: needs length >= 1 and 1 <= register <= {period}, got {length!r}, {register!r}')
    bits = np.empty(max(length, order), dtype=np.uint8)
    bits[:order] = [(register >> (order - 1 - k)) & 1 for k in range(order)]
    count = order
    while count < bits.size:       # squaring the polynomial over GF(2) doubles its lags: the recurrence holds with
        scale = 1 << ((count // order).bit_length() - 1)                      # every lag times a power of 2
        block = min(scale * min(taps), bits.size - count)
        bits[count:count + block] = np.bitwise_xor.reduce(
            [bits[count - scale * tap:count - scale * tap + block] for tap in taps])
        count += block
    return bits[:length]


def symbols_from_bits(bits, levels=2) -> np.ndarray:
    """Symbols 0 .. levels - 1: the bits themselves, or for 4 levels the bit pairs in Gray code, (0, 0), (0, 1), (1, 1),
    (1, 0) -> 0, 1, 2, 3. A sequence of odd length is sent twice (np.tile(bits, 2)) to make pairs that repeat."""
    bits = np.asarray(bits)
    if bits.ndim != 1 or bits.size < 1 or not np.all((bits == 0) | (bits == 1)):
        raise ValueError('symbols_from_bits: bits must be a 1D array of 0 and 1')
    if levels == 2:
        return bits.astype(np.int64)
    if levels != 4:
        raise ValueError(f'symbols_from_bits: levels must be 2 or 4, got {levels!r}')
    if bits.size % 2:
        raise ValueError(f'symbols_from_bits: 4 levels need an even number of bits, got {bits.size} (send the '
                         'sequence twice)')
    pairs = bits.astype(np.int64)
    return GRAY[2 * pairs[::2] + pairs[1::2]]


def drive_waveform(symbols, amplitudes, samples_per_symbol, rise=0.0, cosine=False) -> np.ndarray:
    """Waveform (symbols x samples_per_symbol,) of a repeating pattern: level amplitudes[symbol] with edges centred on
    the symbol boundaries. Sample p of a symbol lies at p / samples_per_symbol of its period. rise in [0, 1]: duration
    of a full edge (0 to 100 %) in symbol periods, linear or (cosine) raised cosine; at 0 the sample on the boundary is
    the mean of both levels."""
    symbols, amplitudes = np.asarray(symbols), np.asarray(amplitudes, dtype=np.float64)
    samples = int(samples_per_symbol)
    if (symbols.ndim != 1 or symbols.size < 1 or not np.issubdtype(symbols.dtype, np.integer)
            or amplitudes.ndim != 1 or np.min(symbols) < 0 or np.max(symbols) >= amplitudes.size):
        raise ValueError(f'drive_waveform: symbols must be 1D integers indexing the {amplitudes.size} amplitudes')
    if samples != samples_per_symbol or samples < 2:
        raise ValueError(f'drive_waveform: samples_per_symbol must be an integer >= 2, got {samples_per_symbol!r}')
    if not 0.0 <= rise <= 1.0:
        raise ValueError(f'drive_waveform: rise must lie in [0, 1] symbol periods, got {rise!r}')
    position, width = np.arange(samples) / samples, max(float(rise), 1e-9)
    entering = np.clip(0.5 + position / width, 0.0, 1.0)              # 1/2 .. 1 after the edge into this symbol
    leaving = np.clip(0.5 + (position - 1.0) / width, 0.0, 1.0)       # 0 .. 1/2 before the edge out of it
    if cosine:
        entering, leaving = (0.5 - 0.5 * np.cos(math.pi * weight) for weight in (entering, leaving))
    level = amplitudes[symbols]
    before, after = np.roll(level, 1) - level, np.roll(level, -1) - level
    return (level[:, None] + before[:, None] * (1.0 - entering) + after[:, None] * leaving).ravel()


# ---- frequency responses ----
def first_order(bandwidth):
    """One pole (RC, carrier transit): 1 / (1 + j f / B), power down by half at B [Hz]."""
    bandwidth = positive('bandwidth', bandwidth, 'Hz')
    return lambda frequency: 1.0 / (1.0 + 1j * frequency / bandwidth)


def second_order(bandwidth):
    """Two poles, maximally flat (Butterworth): 1 / (1 + j sqrt(2) x - x^2), x = f / B."""
    bandwidth = positive('bandwidth', bandwidth, 'Hz')

    def response(frequency):
        x = frequency / bandwidth
        return 1.0 / (1.0 - x * x + 1j * math.sqrt(2.0) * x)
    return response


def bessel_thomson(bandwidth):
    """Fourth-order Bessel-Thomson low-pass 105 / (105 + 105 s + 45 s^2 + 10 s^3 + s^4), s = j 2.1139 f / B: nearly
    constant delay. The reference receiver of the transmitter standards has B = 0.75 x the bit rate."""
    bandwidth = positive('bandwidth', bandwidth, 'Hz')

    def response(frequency):
        s = 1j * _BESSEL_CUTOFF / bandwidth * frequency
        return 105.0 / (105.0 + s * (105.0 + s * (45.0 + s * (10.0 + s))))
    return response


@dataclass(frozen=True, eq=False)
class BandLimitedResponse:
    """A response `function` trusted up to `highest` [Hz] (module header)."""
    function: object
    highest: float
    outside: float = 1e-3
    model_check: object = SCRIPT_STRICT

    def __call__(self, frequency):
        return self.function(frequency)

    def check_band(self, frequency, spectrum, values) -> None:
        """Refuse a drive spectrum (..., n) that leaves more than `outside` of the output power (that at 0 Hz left out)
        beyond `highest`; the response counts there with at least its value at `highest` (tables end in 0)."""
        end = abs(complex(self.function(np.asarray(self.highest))))
        weight = np.where(frequency > self.highest, np.maximum(np.abs(values), end), np.abs(values))
        power = np.abs(spectrum * weight) ** 2
        power = power.reshape(-1, power.shape[-1]).sum(axis=0)
        total = float(np.sum(power[1:]))
        lost = float(np.sum(power[1:][frequency[1:] > self.highest])) / total if total > 0.0 else 0.0
        if lost > self.outside:
            self.model_check.refuse(
                f'{lost:.3g} of the power of the filtered waveform lies beyond {self.highest * 1e-9:.6g} GHz, where '
                'the response is not known: give it up to a higher frequency, or a waveform with slower edges',
                'the continuation of the response beyond its table shapes the edges of the signal')


def anticausal_share(response, highest, advance=0.0, memory=0.0) -> float:
    """Share of the energy of the impulse response of `response`, tapered to 0 at `highest` [Hz], that lies before t =
    -advance [s]: about 0 for a causal one, near 1 for one of the exp(-i omega t) convention. memory [s]: how long it
    rings; more than 1024 / highest needs it (else the end of the ringing counts as early). The last 3 / highest before
    that time are not counted (the taper smears into them), so a response shorter than that always passes."""
    highest = positive('highest', highest, 'Hz')
    points = max(_CAUSAL_POINTS, math.ceil(8.0 * highest * (not_negative('memory', memory, 's') + abs(advance))))
    if points > _LONGEST_DEFAULT:
        raise ValueError(f'anticausal_share: a memory of {memory:.4g} s needs {points} frequencies up to '
                         f'{highest:.4g} Hz')
    points = 2 ** math.ceil(math.log2(points))
    frequency = np.linspace(0.0, highest, points + 1)
    values = np.asarray(response(frequency)) * np.exp(-2j * math.pi * advance * frequency)
    energy = np.fft.irfft(values * np.cos(0.5 * math.pi / highest * frequency) ** 2, 2 * points) ** 2
    return float(np.sum(energy[points:2 * points - _CAUSAL_GUARD]) / np.sum(energy))


def require_causal(response, highest, advance=0.0, memory=0.0, model_check=SCRIPT_STRICT) -> None:
    """Refuse a response with an anticausal_share above _ANTICAUSAL_SHARE."""
    share = anticausal_share(response, highest, advance, memory)
    if not share <= _ANTICAUSAL_SHARE:
        model_check.refuse(
            f'the response is not causal: {share:.3g} of the energy of its impulse response comes before the drive. It '
            'follows exp(-i omega t) (conjugate it: here exp(+j omega t)), its phase is referred to a later time (give '
            'that lead), or its table is inconsistent', 'the output of the filter starts before its input')


def tabulated_response(frequency, values, advance=0.0, outside=1e-3, model_check=SCRIPT_STRICT) -> BandLimitedResponse:
    """Response through measured or computed complex values (n >= 8,) at ascending frequencies (n,) [Hz], normalised by
    its value at 0 Hz: a cubic spline of the values without their mean delay, 0 beyond the table. A table that starts
    above 0 Hz is continued to 0 with the magnitude of its first point: start it far below the bandwidth. advance [s]:
    lead allowed by the causality check, e.g. the optical transit time of a phase referred to the light."""
    from scipy.interpolate import CubicSpline
    table, values = np.asarray(frequency, dtype=np.float64), np.asarray(values, dtype=np.complex128)
    if (table.ndim != 1 or table.size < 8 or values.shape != table.shape or not np.all(np.isfinite(table))
            or not np.all(np.isfinite(values)) or table[0] < 0.0 or np.any(np.diff(table) <= 0.0)):
        raise ValueError('tabulated_response: needs at least 8 ascending frequencies >= 0 and one finite value for '
                         'each')
    products = values[1:] * values[:-1].conj()
    weights = np.abs(products)
    if not np.any(weights) or values[0] == 0.0:
        raise ValueError('tabulated_response: the first value and some neighbouring ones must not be 0')
    slope = float(np.sum(weights * np.angle(products)) / np.sum(weights * np.diff(table)))          # [rad / Hz]
    if table[0] > 0.0:
        residual = values * np.exp(-1j * slope * table)
        offset = float(np.angle(residual[0] * (1.0 if residual[0].real >= 0.0 else -1.0)))
        if abs(offset) > 0.25 * math.pi:
            model_check.refuse(f'tabulated_response: at the first frequency {table[0]:.4g} Hz the phase is still '
                               f'{offset:.3g} rad away from that of a response real at 0 Hz: start the table lower',
                               'the low frequencies of the signal get a wrong phase')
        first = math.copysign(abs(values[0]), residual[0].real)
        table, values = np.insert(table, 0, 0.0), np.insert(values, 0, first)
    if abs(values[0].imag) > 1e-6 * abs(values[0]):
        raise ValueError(f'tabulated_response: the value at 0 Hz must be real, got {values[0]!r}')
    spline = CubicSpline(table, values * np.exp(-1j * slope * table) / values[0].real)
    highest = float(table[-1])

    def function(frequency):
        frequency = np.asarray(frequency, dtype=np.float64)
        inside = np.minimum(frequency, highest)
        found = np.where(frequency <= highest, spline(inside) * np.exp(1j * slope * inside), 0.0)
        return np.where(frequency == 0.0, 1.0, found)
    require_causal(function, highest, advance, 4.0 * abs(slope) / (2.0 * math.pi), model_check)
    return BandLimitedResponse(function, highest, outside, model_check)


def response_values(response, size, time_step) -> np.ndarray:
    """H at the frequencies of np.fft.rfft of `size` samples; ones for None."""
    frequency = np.fft.rfftfreq(size, positive('time_step', time_step, 's'))
    if response is None:
        return np.ones(frequency.size)
    values = np.asarray(response(frequency))
    if values.shape != frequency.shape or not np.all(np.isfinite(values)):
        raise ValueError(f'a response must return one finite value per frequency, got shape {values.shape} for '
                         f'{frequency.size} frequencies')
    if abs(values[0].imag) > 1e-9 * np.max(np.abs(values)):
        raise ValueError(f'a response must be real at zero frequency, got {values[0]!r}')
    return values


def filtered(signal, time_step, response) -> np.ndarray:
    """A repeating real signal (..., n) behind a response (module header)."""
    signal = real_waveform('signal', signal)
    if response is None:
        return signal
    size = signal.shape[-1]
    spectrum, values = np.fft.rfft(signal), response_values(response, size, time_step)
    if isinstance(response, BandLimitedResponse):
        response.check_band(np.fft.rfftfreq(size, time_step), spectrum, values)
    return np.fft.irfft(spectrum * values, size)
