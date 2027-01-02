"""Numbers read from the runs of a varied circuit: MEASURES names them. Those of a spectrum are read from the power
transmissions of many runs at once (runs, frequencies), those of the link from one LinkResult.

A run whose spectrum does not hold what is asked (no peak inside the searched part, a band that leaves it) gives nan:
it enters no statistic and does not count as within limits."""
import math
from dataclasses import dataclass

import numpy as np

from .document import LINK, SPECTRUM

LASER_FEEDBACK = 'laser_feedback'
MEASURES = {   # type: (analysis, unit, meaning)
    'transmission': (SPECTRUM, 'dB', 'power out of `output` per power into `source` at `wavelength`'),
    'lowest_transmission': (SPECTRUM, 'dB', 'smallest transmission between start and stop'),
    'highest_transmission': (SPECTRUM, 'dB', 'largest transmission between start and stop'),
    'extinction': (SPECTRUM, 'dB', 'largest over smallest transmission between start and stop'),
    'peak_wavelength': (SPECTRUM, 'm', 'wavelength of the largest transmission between start and stop'),
    'dip_wavelength': (SPECTRUM, 'm', 'wavelength of the smallest transmission between start and stop'),
    'peak_width': (SPECTRUM, 'm', 'full width of that peak at half its power (3 dB)'),
    'log10_bit_error_rate': (LINK, '', 'calculated error rate of the receiver, as its decimal logarithm'),
    'received_power': (LINK, 'W', 'mean power that enters the receiver'),
    'eye_extinction': (LINK, 'dB', 'highest over lowest level of the received power, never negative: an inverted eye '
                                   'counts as an upright one'),
    'eye_amplitude': (LINK, 'W', 'highest minus lowest level of the received power, never negative either'),
    LASER_FEEDBACK: (LINK, 'dB', 'light that comes back to the laser over the light it sends out'),
    'eye_inverted': (LINK, '', '1 where a higher symbol gives less light, else 0, whatever sign the receiver expects')}
AT_A_WAVELENGTH = ('transmission',)
LEAST_SEARCHED = {'peak_wavelength': 3, 'dip_wavelength': 3, 'peak_width': 3}      # points, 1 for the others
_FLOOR_DB = -300.0                       # of a port that gets no light at all
_FLOOR = 10.0 ** (0.1 * _FLOOR_DB)


@dataclass(frozen=True, eq=False)
class SpectrumMeasure:
    """output, source: port names. points: places in the frequency grid of the run that are read, the one of
    'transmission' or those of the searched part (ascending); wavelength (points,) [m] there."""
    name: str
    type: str
    output: str
    source: str
    points: np.ndarray
    wavelength: np.ndarray

    def read(self, power) -> np.ndarray:
        """(runs,) of the power transmission (runs, frequencies) between the two ports."""
        power = np.maximum(power[:, self.points], _FLOOR)
        if self.type == 'transmission':
            return 10.0 * np.log10(power[:, 0])
        if self.type == 'lowest_transmission':
            return 10.0 * np.log10(power.min(axis=1))
        if self.type == 'highest_transmission':
            return 10.0 * np.log10(power.max(axis=1))
        if self.type == 'extinction':
            return 10.0 * np.log10(power.max(axis=1) / power.min(axis=1))
        if self.type == 'peak_width':
            return _width(power, self.wavelength)
        return extremum(power if self.type == 'peak_wavelength' else -power, self.wavelength)[0]


def extremum(values, x) -> tuple:
    """(place, height), (runs,) each, of the largest of values (runs, n >= 3) at x (n,), by the parabola through the
    largest point and its neighbours; nan where the largest point is the first or last one: no maximum in between."""
    runs, last = np.arange(values.shape[0]), values.shape[1] - 1
    top = np.argmax(values, axis=1)
    inner = np.clip(top, 1, last - 1)
    before, after = x[inner - 1] - x[inner], x[inner + 1] - x[inner]
    height = values[runs, inner]
    left, right = ((values[runs, inner + step] - height) / distance for step, distance in ((-1, before), (1, after)))
    curvature = (left - right) / (before - after)                                  # height + slope d + curvature d^2
    slope = left - curvature * before
    shift = np.where(curvature < 0.0, -0.5 * slope / np.where(curvature < 0.0, curvature, 1.0), 0.0)
    found = top == inner
    return (np.where(found, x[inner] + shift, math.nan),
            np.where(found, height + 0.5 * slope * shift, math.nan))


def _width(power, x) -> np.ndarray:
    """Distance between the two half-power crossings next to the largest point, linear between points."""
    place, height = extremum(power, x)
    top, count = np.argmax(power, axis=1), power.shape[1]
    index, runs = np.arange(count), np.arange(power.shape[0])
    with np.errstate(invalid='ignore'):
        below = power < 0.5 * height[:, None]                                      # nan: nowhere
    low = np.where(below & (index < top[:, None]), index, -1).max(axis=1)          # the last one before the peak
    high = np.where(below & (index > top[:, None]), index, count).min(axis=1)      # the first one behind it
    found = (low >= 0) & (high < count)

    def crossing(outside, inside):
        outside, inside = np.clip(outside, 0, count - 1), np.clip(inside, 0, count - 1)
        lower, upper = power[runs, outside], power[runs, inside]
        with np.errstate(invalid='ignore', divide='ignore'):
            share = (0.5 * height - lower) / (upper - lower)
        return x[outside] + share * (x[inside] - x[outside])
    return np.where(found, np.abs(crossing(high, high - 1) - crossing(low, low + 1)), math.nan)


def link_measure(result, kind, output) -> float:
    """A measure of a LinkResult at the receiver or laser `output`; nan where the run has none (no open eye)."""
    if kind == LASER_FEEDBACK:
        return max(result.lasers[output].feedback, _FLOOR_DB)
    report = result.receivers[output]
    if kind == 'received_power':
        return float(np.mean(report.power))
    if kind == 'log10_bit_error_rate':
        return math.nan if report.estimate is None else report.estimate.log10_ber
    if kind == 'eye_inverted':
        return math.nan if report.estimate is None else float(report.estimate.levels.inverted)
    if report.optical is None:
        return math.nan
    if kind == 'eye_amplitude':
        return report.optical.modulation_amplitude
    return 10.0 * math.log10(report.optical.extinction_ratio) if report.optical.extinction_ratio > 0.0 else math.nan
