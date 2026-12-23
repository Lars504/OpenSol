"""Sensor noise figures on plain numbers (host numpy): noise-equivalent input of a responsivity and a sum of noise
terms, its integral over a band, and the variance of averaged readings and the Allan variance by their exact transfer
functions."""
# Conventions. Every density S(f) is one-sided per Hz: the variance of a signal is int_0^inf S df. Independent terms add
# in power. The output y = R(f) x + noise; the noise-equivalent input is sqrt(S_y(f)) / |R(f)| [input / sqrt(Hz)].
#
# band_variance: int_f1^f2 S_y / |R|^2 df, the reading corrected for R(f) inside a rectangular band.
# reading_variance: the reading is y / R(0), as a detector calibrated with a constant input gives it, averaged over a
# time T (transfer function sin(pi f T) / (pi f T)); its own response is not divided out (S_y / |R|^2 of white output
# noise rises as f^2 above the cutoff, and neither integral below would converge):
#   'average'  var(mean over T)  = int S sin^2(u) / u^2 df,        u = pi f T;  white S0: S0 / (2 T)
#   'allan'    1/2 <(difference of two adjacent means)^2> = int 2 S sin^4(u) / u^2 df
#              white S0: S0 / (2 T);  flicker h / f: 2 ln2 h;  random walk h / f^2: (2 pi^2 / 3) h T   (used as such)
# Other spectra (tables, noise shaped by the response) are integrated by product integration: S piecewise linear on a
# grid of GRID_PER_DECADE points per decade plus every table point (between table points S is a power law), the weights
# exactly, with (Si, Ci: sine and cosine integrals)
#   int sin^4(u)/u^2 du = -sin^4(u)/u + Si(2u) - Si(4u)/2       int sin^4(u)/u du = (3 ln u - 4 Ci(2u) + Ci(4u)) / 8
#   int sin^2(u)/u^2 du = -sin^2(u)/u + Si(2u)                  int sin^2(u)/u du = (ln u - Ci(2u)) / 2
# and their power series below SERIES_LIMIT, where these cancel. So a fast oscillating weight needs no finer grid.
#
# Outside its first and last frequency a table is not known. It is continued by the power law of its end interval, and
# the share of the variance that comes from there is returned with every value (outside_fraction): the caller refuses a
# value that rests on it. Below the grid S ~ f^a is integrated with the small-u weight, above it with the mean weight.
import math
from dataclasses import dataclass, field

import numpy as np

GRID_PER_DECADE = 256        # linear interpolation of 1/f^2 between the points: 6e-5 relative at most
SERIES_LIMIT = 0.5           # u below which the power series of the weights are used (10 terms: 1e-12 relative)
CHUNK_ENTRIES = 2_000_000    # (times x grid) entries of one block of the weight matrices
FLAT_SLOPE = 0.05            # |d ln|R| / d ln f| at the lowest frequency of a response below which R(0) is known
KINDS = ('allan', 'average')

_ORDERS = range(1, 11)
# sin^4 u = sum c_n u^2n (n >= 2), sin^2 u = sum c_n u^2n (n >= 1)
_SERIES = {'allan': [(-1) ** n * (16.0 ** n - 4.0 * 4.0 ** n) / (8.0 * math.factorial(2 * n)) for n in _ORDERS],
           'average': [-(-1) ** n * 0.5 * 4.0 ** n / math.factorial(2 * n) for n in _ORDERS]}
_WEIGHT_FACTOR = {'allan': 2.0, 'average': 1.0}
_MEAN_WEIGHT = {'allan': 3.0 / 8.0, 'average': 0.5}   # means of sin^4 and sin^2


class Table:
    """Positive function of frequency known on ascending frequencies [Hz]: log-log interpolation between them (linear
    when a value is 0), the power law of the end intervals beyond them."""

    def __init__(self, frequencies, values, name='table'):
        frequencies, values = np.asarray(frequencies, dtype=np.float64), np.asarray(values, dtype=np.float64)
        if frequencies.ndim != 1 or frequencies.shape != values.shape or frequencies.size < 2:
            raise ValueError(f'{name}: needs at least two (frequency, value) points')
        if not (np.all(np.isfinite(frequencies)) and np.all(np.isfinite(values))):
            raise ValueError(f'{name}: has values that are not finite')
        if frequencies[0] <= 0.0 or np.any(np.diff(frequencies) <= 0.0):
            raise ValueError(f'{name}: the frequencies must be > 0 and strictly increasing')
        if np.any(values < 0.0):
            raise ValueError(f'{name}: has negative values (a power density and a magnitude are >= 0: no decibels, '
                             'no cross terms)')
        self.name, self.frequencies, self.values = name, frequencies, values
        self._log = bool(np.all(values > 0.0))
        self.low_slope, self.high_slope = _slope(frequencies[:2], values[:2]), _slope(frequencies[-2:], values[-2:])

    @property
    def band(self):
        return float(self.frequencies[0]), float(self.frequencies[-1])

    def __call__(self, f):
        f = np.asarray(f, dtype=np.float64)
        low, high = self.band
        inside = np.clip(f, low, high)
        if self._log:
            result = np.exp(np.interp(np.log(inside), np.log(self.frequencies), np.log(self.values)))
        else:
            result = np.interp(inside, self.frequencies, self.values)
        return (result * np.where(f < low, f / low, 1.0) ** self.low_slope
                * np.where(f > high, f / high, 1.0) ** self.high_slope)


def _slope(frequencies, values):
    """Exponent of the power law through two points (0 when one of them is 0)."""
    if min(values) <= 0.0:
        return 0.0
    return float(math.log(values[1] / values[0]) / math.log(frequencies[1] / frequencies[0]))


@dataclass
class SensorNoise:
    """A responsivity and independent noise terms. levels: output density sum of level f^exponent for the exponents 0
    (white), -1 (flicker), -2 (random walk); input_white: density at the input (it passes the response); tables: output
    densities {name: Table}. The response is flat, falls as a single pole at cutoff_frequency, or is the Table
    response (|R|, with response_static = its value at f = 0 when that was solved)."""
    responsivity: float = 1.0            # |R(0)|; not read with a response table
    cutoff_frequency: float | None = None
    response: Table | None = None
    response_static: float | None = None
    levels: dict = field(default_factory=dict)
    input_white: float = 0.0
    tables: dict = field(default_factory=dict)

    def __post_init__(self):
        for name, value in [('input_white', self.input_white)] + [(f'level f^{key}', level)
                                                                  for key, level in self.levels.items()]:
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f'{name} must be finite and >= 0, got {value!r}')
        if not set(self.levels) <= {0, -1, -2}:
            raise ValueError(f'levels: exponents 0, -1 and -2 only, got {sorted(self.levels)}')
        if self.response is None and not (math.isfinite(self.responsivity) and self.responsivity > 0.0):
            raise ValueError(f'the responsivity must be a finite number other than 0, got {self.responsivity!r}')
        self.levels = {key: float(level) for key, level in self.levels.items() if level > 0.0}
        if not self.levels and not self.tables and self.input_white == 0.0:
            raise ValueError('no noise: give at least one noise term above 0')

    # ---- spectra ----
    def band(self):
        """(low, high) [Hz] where every table (noise and response) is known; None without tables."""
        tables = list(self.tables.values()) + ([] if self.response is None else [self.response])
        if not tables:
            return None
        low, high = max(table.band[0] for table in tables), min(table.band[1] for table in tables)
        if not low < high:
            ranges = '; '.join(f'{table.name} {table.band[0]:.6g} to {table.band[1]:.6g} Hz' for table in tables)
            raise ValueError(f'the tabulated spectra share no frequency range: {ranges}')
        return low, high

    def magnitude(self, f):
        """|R(f)| [output / input]."""
        f = np.asarray(f, dtype=np.float64)
        if self.response is not None:
            return self.response(f)
        if self.cutoff_frequency is None:
            return np.full(f.shape, self.responsivity)
        return self.responsivity / np.sqrt(1.0 + (f / self.cutoff_frequency) ** 2)

    def static_magnitude(self):
        """|R(0)|; ValueError when the response table does not reach a flat low-frequency part."""
        if self.response is None:
            return self.responsivity
        if self.response_static is not None:
            return self.response_static
        slope = self.response.low_slope
        if abs(slope) > FLAT_SLOPE or self.response.values[0] == 0.0:
            raise ValueError(f'averaged readings are taken at the static responsivity, but {self.response.name} still '
                             f'changes as f^{slope:.2g} at its lowest frequency {self.response.band[0]:.6g} Hz: solve '
                             'the response down to where it is flat (or to 0 Hz)')
        return float(self.response.values[0])

    def output_densities(self, f):
        """{term name: output density S_y [output^2 / Hz]} at f: 'white', 'flicker', 'random_walk', 'input_white' and
        the tables."""
        f = np.asarray(f, dtype=np.float64)
        names = {0: 'white', -1: 'flicker', -2: 'random_walk'}
        terms = {names[exponent]: level * f ** float(exponent) for exponent, level in self.levels.items()}
        if self.input_white > 0.0:
            terms['input_white'] = self.input_white * self.magnitude(f) ** 2
        terms.update({name: table(f) for name, table in self.tables.items()})
        return terms

    def input_density(self, f):
        """S_y / |R|^2 [input^2 / Hz]."""
        with np.errstate(divide='ignore'):
            return sum(self.output_densities(f).values()) / self.magnitude(f) ** 2

    # ---- a rectangular band ----
    def band_variance(self, low, high):
        """int_low^high S_y / |R|^2 df [input^2]; low = 0 only without tables and with an integrable spectrum."""
        if not 0.0 <= low < high < math.inf:
            raise ValueError(f'the band needs 0 <= low < high, got {low!r} to {high!r} Hz')
        known = self.band()
        if known is not None and (low < known[0] * (1.0 - 1e-9) or high > known[1] * (1.0 + 1e-9)):
            raise ValueError(f'the band {low:.6g} to {high:.6g} Hz leaves the range {known[0]:.6g} to {known[1]:.6g} '
                             'Hz in which every tabulated spectrum is known')
        start = low if low > 0.0 else high * 1e-9
        tables = list(self.tables.values()) + ([] if self.response is None else [self.response])
        f = _grid(start, high, tables)
        y = self.input_density(f)
        if not np.all(np.isfinite(y)):
            raise ValueError('the responsivity is 0 inside the band: the noise-equivalent input diverges there')
        total = _power_law_integral(f, y)
        if low == 0.0:
            slope = _slope(f[:2], y[:2])
            if slope <= -1.0 + 1e-9:
                raise ValueError(f'the noise rises as f^{slope:.2g} toward 0 Hz, its integral from 0 Hz diverges: give '
                                 'a lowest frequency (1 / the time since the last calibration or zeroing)')
            total += float(y[0]) * start / (1.0 + slope)
        return total

    # ---- averaged readings ----
    def reading_variance(self, times, kind, low=0.0):
        """(variance, outside_fraction) float64 (n_times,) of readings y / R(0) averaged over each time [s] (KINDS;
        module header), without the noise below `low` [Hz] ('average' only). outside_fraction: share of the variance
        from frequencies where a table is only continued."""
        if kind not in KINDS:
            raise ValueError(f'unknown kind {kind!r}; valid: {", ".join(KINDS)}')
        times = np.atleast_1d(np.asarray(times, dtype=np.float64))
        if times.size == 0 or not np.all(np.isfinite(times)) or np.any(times <= 0.0):
            raise ValueError('the averaging times must be finite and > 0')
        if not 0.0 <= low < math.inf or (low > 0.0 and kind == 'allan'):
            raise ValueError("the lowest frequency must be >= 0, and 0 for the Allan variance (its transfer function "
                             'already suppresses slow drift)')
        scale = 1.0 / self.static_magnitude() ** 2
        flat = self.response is None and self.cutoff_frequency is None
        variance = np.zeros(times.shape)
        pieces = []   # (density at the input, known band) of the numerically integrated terms
        for exponent, level in self.levels.items():
            level = level * scale
            if low == 0.0 and exponent == 0:
                variance += level / (2.0 * times)
            elif kind == 'allan':
                variance += 2.0 * math.log(2.0) * level if exponent == -1 else 2.0 * math.pi ** 2 / 3.0 * level * times
            else:
                pieces.append((lambda f, level=level, exponent=exponent: level * f ** float(exponent), (0.0, math.inf)))
        if self.input_white > 0.0:
            if flat and low == 0.0:
                variance += self.input_white / (2.0 * times)
            else:
                known = (0.0, math.inf) if self.response is None else self.response.band
                pieces.append((lambda f: self.input_white * scale * self.magnitude(f) ** 2, known))
        for table in self.tables.values():
            pieces.append((lambda f, table=table: scale * table(f), table.band))
        outside = np.zeros(times.shape)
        if pieces:
            tables = list(self.tables.values()) + ([] if self.response is None else [self.response])
            numeric, outside = _weighted_integrals(pieces, times, kind, low, tables, self.cutoff_frequency)
            variance = variance + numeric
        return variance, np.divide(outside, variance, out=np.zeros(times.shape), where=variance > 0.0)

    def allan_minimum(self, times, deviation):
        """(smallest Allan deviation, its averaging time [s], True when it lies inside the times) of a computed curve
        (NaN = refused times), refined between the neighbours of its smallest sample."""
        k = int(np.nanargmin(deviation))
        inside = 0 < k < times.size - 1 and bool(np.isfinite(deviation[k - 1]) and np.isfinite(deviation[k + 1]))
        if not inside:
            return float(deviation[k]), float(times[k]), False
        fine = np.geomspace(times[k - 1], times[k + 1], 129)
        values = np.sqrt(self.reading_variance(fine, 'allan')[0])
        best = int(np.argmin(values))
        return float(values[best]), float(fine[best]), True


def _grid(low, high, tables=()):
    """Ascending frequencies low .. high: GRID_PER_DECADE per decade and the table points between."""
    count = max(2, int(math.ceil(GRID_PER_DECADE * math.log10(high / low))) + 1)
    points = [np.geomspace(low, high, count)] + [table.frequencies[(table.frequencies > low)
                                                                   & (table.frequencies < high)] for table in tables]
    f = np.unique(np.concatenate(points))
    keep = np.concatenate([[True], np.diff(np.log(f)) > 1e-9])
    f = f[keep]
    f[0], f[-1] = low, high
    return f


def _power_law_integral(f, y):
    """Integral of y(f) by the power law through each pair of points (trapezoid where a value is 0)."""
    span = np.log(f[1:] / f[:-1])
    positive = (y[1:] > 0.0) & (y[:-1] > 0.0)
    growth = span.copy()   # (exponent + 1) ln(f1 / f0)
    growth[positive] += np.log(y[1:][positive] / y[:-1][positive])
    factor = np.divide(np.expm1(growth), growth, out=np.ones_like(growth), where=np.abs(growth) > 1e-12)
    return float(np.sum(np.where(positive, y[:-1] * f[:-1] * span * factor, 0.5 * (y[1:] + y[:-1]) * np.diff(f))))


def _weighted_integrals(pieces, times, kind, low, tables, cutoff):
    """(integral of all pieces, its part from outside the known bands) per time (module header)."""
    ends = [end for _, band in pieces for end in band if 0.0 < end < math.inf]
    start = low if low > 0.0 else min([1e-3 / float(times.max())] + ends)
    stop = max([1e3 / float(times.min()), 10.0 * start] + ends + ([] if cutoff is None else [10.0 * cutoff]))
    f = _grid(start, stop, tables)
    middle = np.sqrt(f[1:] * f[:-1])
    step = np.diff(f)
    constant, gradient = np.zeros((2, step.size)), np.zeros((2, step.size))   # S = constant + gradient f; all, outside
    tail = np.zeros((2, times.size))
    for density, (known_low, known_high) in pieces:
        s = density(f)
        slope = np.diff(s) / step
        offset = s[:-1] - slope * f[:-1]
        outer = (middle < known_low) | (middle > known_high)
        for row, mask in ((0, 1.0), (1, outer)):
            constant[row] += offset * mask
            gradient[row] += slope * mask
        if low == 0.0:
            contribution = _low_tail(kind, start, s[:2], f[:2], times)
            tail[0] += contribution
            tail[1] += contribution if known_low > 0.0 else 0.0
        contribution = _high_tail(kind, stop, s[-2:], f[-2:], times)
        tail[0] += contribution
        tail[1] += contribution if known_high < math.inf else 0.0
    integral = np.empty((2, times.size))
    rows = max(1, CHUNK_ENTRIES // f.size)
    for first in range(0, times.size, rows):
        rate = math.pi * times[first:first + rows]
        zeroth, first_moment = _weight_integrals(kind, rate[:, None] * f[None, :])
        integral[:, first:first + rows] = ((np.diff(zeroth, axis=1) @ constant.T / rate[:, None]
                                            + np.diff(first_moment, axis=1) @ gradient.T / rate[:, None] ** 2).T)
    total = _WEIGHT_FACTOR[kind] * integral + tail
    return total[0], total[1]


def _weight_integrals(kind, u):
    """(int_0^u w(v) / v^2 dv, int_0^u w(v) / v dv) with w = sin^4 ('allan') or sin^2 ('average')."""
    from scipy.special import sici
    small = u < SERIES_LIMIT
    zeroth, first = np.empty(u.shape), np.empty(u.shape)
    v = u[small]
    square = v * v
    power, sums = square.copy(), [np.zeros(v.shape), np.zeros(v.shape)]   # power = v^2n
    for n, coefficient in zip(_ORDERS, _SERIES[kind]):
        sums[0] += coefficient * power / (2 * n - 1)
        sums[1] += coefficient * power / (2 * n)
        power *= square
    zeroth[small], first[small] = sums[0] / v, sums[1]
    v = u[~small]
    sine_2, cosine_2 = sici(2.0 * v)
    if kind == 'allan':
        sine_4, cosine_4 = sici(4.0 * v)
        zeroth[~small] = -np.sin(v) ** 4 / v + sine_2 - 0.5 * sine_4
        first[~small] = (3.0 * (np.log(v) + np.euler_gamma) + 2.0 * math.log(2.0) - 4.0 * cosine_2 + cosine_4) / 8.0
    else:
        zeroth[~small] = -np.sin(v) ** 2 / v + sine_2
        first[~small] = 0.5 * (np.log(2.0 * v) + np.euler_gamma - cosine_2)
    return zeroth, first


def _low_tail(kind, start, s, f, times):
    """int_0^start of S ~ f^a times the small-u weight (allan 2 (pi f T)^2, average 1)."""
    if s[0] == 0.0:
        return np.zeros(times.shape)
    slope, order = _slope(f, s), 3.0 if kind == 'allan' else 1.0
    if slope <= -order + 1e-9:
        raise ValueError(f'the noise rises as f^{slope:.2g} toward 0 Hz: the variance of the '
                         + ('Allan deviation diverges' if kind == 'allan' else
                            'mean diverges; give a lowest frequency (1 / the time since the last calibration or '
                            'zeroing)'))
    weight = 2.0 * (math.pi * start * times) ** 2 if kind == 'allan' else np.ones(times.shape)
    return s[0] * start / (slope + order) * weight


def _high_tail(kind, stop, s, f, times):
    """int_stop^inf of S ~ f^a times the mean weight / u^2."""
    if s[1] == 0.0:
        return np.zeros(times.shape)
    slope = _slope(f, s)
    if slope >= 1.0 - 1e-9:
        raise ValueError(f'the noise rises as f^{slope:.2g} at high frequency: the variance of an average diverges (a '
                         'real sensor limits the band; solve the spectrum up to where it falls)')
    return (_WEIGHT_FACTOR[kind] * _MEAN_WEIGHT[kind] * s[1] * stop / (1.0 - slope)
            / (math.pi * stop * times) ** 2)
