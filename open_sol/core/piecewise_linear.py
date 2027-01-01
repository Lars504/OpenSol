"""Piecewise linear functions of expressions (model/expressions.py): interpolate (a typed table) and temperature_cycle
(ramps and dwells), and the corners of each (corner_nodes), which a run that steps in time has to meet
(model/time_corners.py). Every function takes the array module first, then a number or an array and numbers."""
import functools
import math

import numpy as np

MAX_CYCLES = 10_000


def _numbers(name, values) -> tuple:
    if any(np.ndim(value) for value in values):
        raise ValueError(f'{name}() takes plain numbers after its first argument, not values that vary in space')
    numbers = tuple(float(value) for value in values)
    if not all(map(math.isfinite, numbers)):
        raise ValueError(f'{name}() needs finite numbers')
    return numbers


@functools.lru_cache(maxsize=64)
def _table(pairs) -> tuple:
    if len(pairs) % 2:
        raise ValueError('interpolate(x, x1, y1, x2, y2, ...) takes pairs after x: a value is missing')
    places, values = np.array(pairs[::2]), np.array(pairs[1::2])
    if not np.all(np.diff(places) > 0.0):
        raise ValueError(f'interpolate(): x1, x2, ... must increase, got {", ".join(f"{x:g}" for x in places)}')
    return places, values


@functools.lru_cache(maxsize=64)
def _cycle(numbers) -> tuple:
    start, low, high, ramp, dwell, cycles = numbers
    if not (ramp > 0.0 and dwell >= 0.0 and low != high):
        raise ValueError('temperature_cycle() needs a ramp time > 0, a dwell time >= 0 and two different temperatures')
    if not (1.0 <= cycles <= MAX_CYCLES and cycles.is_integer()):
        raise ValueError(f'temperature_cycle() needs a whole number of cycles from 1 to {MAX_CYCLES}, got {cycles:g}')
    first = ramp * abs(start - low) / abs(high - low)   # the way to `low`, as fast as the ramps
    begins = first + 2.0 * (ramp + dwell) * np.arange(int(cycles))[:, None]
    places = np.concatenate(([0.0], (begins + [0.0, dwell, dwell + ramp, 2.0 * dwell + ramp]).ravel(),
                             [first + 2.0 * (ramp + dwell) * cycles]))
    values = np.concatenate(([start], np.tile([low, low, high, high], int(cycles)), [low]))
    kept = np.concatenate(([True], np.diff(places) > 0.0))   # without a dwell or a first ramp two corners coincide
    return places[kept], values[kept]


def corner_nodes(name, arguments) -> tuple:
    """(x (n,), y (n,)) corners of a call of `name` from the numbers after its first argument; ValueError for a bad
    one."""
    return (_table if name == 'interpolate' else _cycle)(_numbers(name, arguments))


def _evaluate(name, xp, x, arguments):
    places, values = corner_nodes(name, arguments)
    if xp is np:
        result = np.interp(x, places, values)
    else:
        result = xp.interp(x, xp.asarray(places), xp.asarray(values))
    kind = getattr(x, 'dtype', None)   # float32 cells stay float32
    return result.astype(kind) if np.ndim(x) and kind is not None and kind.kind == 'f' else result


def interpolate(xp, x, *pairs):
    """y(x) straight between the points (x1, y1), (x2, y2), ... and constant beyond the first and the last."""
    return _evaluate('interpolate', xp, x, pairs)


def temperature_cycle(xp, t, start, low, high, ramp, dwell, cycles):
    """From `start` at t = 0 to `low` at the slope of the ramps, then `cycles` times: dwell at low, ramp to high, dwell
    at high, ramp to low; low after the last one."""
    return _evaluate('temperature_cycle', xp, t, (start, low, high, ramp, dwell, cycles))


PIECEWISE_LINEAR = {'interpolate': interpolate, 'temperature_cycle': temperature_cycle}
