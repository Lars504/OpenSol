"""Straight chords along a smooth or kinked curve, placed so that each leaves the curve by about the same distance: many
where it bends, few where it is straight, and a chord end on every corner (plain numpy; the sampled outlines of
model.geometry)."""
# A chord of length L leaves a curve of radius of curvature R by L^2 / (8 R). Chords with equal shares T of the integral
# of ds / sqrt(R) therefore all leave it by T^2 / 8, which is the least largest distance for their number. Corners and
# bends shorter than a chord escape that integral: they are cuts, points where a chord has to end, found first as sharp
# turns of the finely sampled curve and then wherever a finished chord still leaves the curve by more than its share.
import math

import numpy as np

_FINE = 0.002          # the fine samples leave the curve by at most this share of the chords' distance
_FINE_STEPS = 60       # halvings of a step of the parameter at most (a corner is closed in on)
_LEAST_STEP = 1e-13    # x range of the parameter: no step is halved below it (a jump stays one)
_CORNER = 0.1          # rad: turn between two fine samples that is a corner
_FIT_ROUNDS = 40
_EXCESS = 1.5          # x its share: a chord this far off the curve gets a cut at its farthest point
_MOST_TURNS = 1024     # of a curve that maps onto itself when turned by a fraction of a turn
_TURN_PROBES = 12
_SAME_RADIUS = 1e-9    # x mean radius
OFF_ORIGIN = 0.37     # of a step: samples off the angles at which formulas like to jump
LEAST_ERROR = 1e-9     # x size of the curve: distance below which more chords gain nothing


def place_chords(curve, start, cuts=(), count=None, tolerance=None, most=4096, least_error=0.0):
    """(parameters t (n + 1,) of the chord ends, largest distance [m] of the curve from its chords, area [m^2] between
    them without sign, bool (n + 1,) of the ends at sharp corners) of the open curve t -> points (m, 2) [m] over the
    increasing parameters `start` of a first sampling, both ends included. cuts: parameters where a chord ends. Either
    `count` chords at most, as few as reach least_error [m], or as few as keep within `tolerance` [m]. ValueError where
    count is less than the corners need or tolerance takes more than `most`."""
    t = np.union1d(start, cuts)
    t, points, density, allowed = _fine_samples(curve, t, count, tolerance, most, least_error)
    corners = _corners(points, allowed)
    is_cut = corners | np.isin(t, cuts)
    is_cut[[0, -1]] = True
    share = None if tolerance is None else math.sqrt(8.0 * tolerance)
    for _ in range(_FIT_ROUNDS):
        pieces = np.flatnonzero(is_cut)
        total = np.diff(density[pieces])
        if tolerance is None:
            share = _least_share(total, count, math.sqrt(8.0 * least_error))
            allowed = share ** 2 / 8.0
        parts = _parts(total, share)
        if tolerance is not None:
            refuse_many_chords(parts.sum(), most, tolerance)
        at_cut = np.concatenate([[0], np.cumsum(parts)])
        piece = np.repeat(np.arange(len(parts)), parts)
        along = (np.arange(at_cut[-1]) - at_cut[piece]) / parts[piece]
        chord_t = np.append(np.interp(density[pieces][piece] + total[piece] * along, density, t), t[-1])
        chord_t[at_cut] = t[pieces]   # exactly, also where the curve is straight and the integral stands still
        distances, areas, farthest = _off_chords(points, t, curve(chord_t), chord_t)
        largest = float(distances.max())
        wrong = np.unique(farthest[(distances > _EXCESS * allowed) & (distances > 1.01 * least_error)])
        wrong = wrong[~is_cut[wrong]]
        if len(wrong):
            is_cut[wrong] = True
        elif tolerance is not None and largest > tolerance:
            share *= 0.999 * math.sqrt(tolerance / largest)
        else:
            break
    else:
        if tolerance is not None:
            raise ValueError(f'no chords found that keep within {tolerance:g} m of the curve')
    sharp = np.zeros(len(chord_t), dtype=bool)
    sharp[at_cut] = corners[is_cut]
    return chord_t, largest, float(areas.sum()), sharp


def _fine_samples(curve, t, count, tolerance, most, least_error):
    """(t, points, running integral of ds / sqrt(R), distance a chord will leave the curve by) of the samples, halved
    until each step leaves the curve by at most _FINE of that distance."""
    points, span = curve(t), t[-1] - t[0]
    for _ in range(_FINE_STEPS):
        density = _bend_integral(points)
        allowed = tolerance if tolerance is not None else max((density[-1] / count) ** 2 / 8.0, least_error)
        if tolerance is not None:
            refuse_many_chords(density[-1] / math.sqrt(8.0 * tolerance), most, tolerance)
        middle = 0.5 * (t[:-1] + t[1:])
        between = curve(middle)
        split = ((distance_from_chords(between, points[:-1], points[1:]) > _FINE * allowed)
                 & (np.diff(t) > _LEAST_STEP * span))
        if not split.any():
            break
        where = np.flatnonzero(split) + 1
        t, points = np.insert(t, where, middle[split]), np.insert(points, where, between[split], axis=0)
    return t, points, _bend_integral(points), allowed


def refuse_many_chords(count, most, tolerance):
    if count > most:
        raise ValueError(f'a tolerance of {tolerance:g} m takes about {count:.3g} chords, and at most {most} are '
                         f'possible; raise tolerance')


def _turns(points):
    """(lengths of the steps, turn [rad] >= 0 at every point, 0 at both ends) of a polyline."""
    steps = np.diff(points, axis=0)
    turns = np.zeros(len(points))
    turns[1:-1] = np.abs(np.arctan2(steps[:-1, 0] * steps[1:, 1] - steps[:-1, 1] * steps[1:, 0],
                                    np.einsum('nk,nk->n', steps[:-1], steps[1:])))
    return np.hypot(steps[:, 0], steps[:, 1]), turns


def corner_at(points) -> bool:
    """Whether the polyline of three points turns by more than a corner does."""
    return bool(_turns(points)[1][1] > _CORNER)


def _bend_integral(points):
    """Running integral of ds / sqrt(R) along the samples, 0 at the first; corners add nothing."""
    lengths, turns = _turns(points)
    around = np.zeros(len(points))
    around[1:-1] = 0.5 * (lengths[:-1] + lengths[1:])
    root = np.where(turns > _CORNER, 0.0, np.sqrt(turns / np.maximum(around, 1e-300)))
    root[0], root[-1] = root[1], root[-2]
    return np.concatenate([[0.0], np.cumsum(0.5 * lengths * (root[:-1] + root[1:]))])


def _corners(points, allowed):
    """bool per sample: turns by more than _CORNER, the sharpest of those less than `allowed` [m] apart (the two ends
    of a jump stay two)."""
    lengths, turns = _turns(points)
    near = lengths < allowed
    before = np.append(0.0, np.where(near, turns[:-1], 0.0))
    after = np.append(np.where(near, turns[1:], 0.0), 0.0)
    return (turns > _CORNER) & (turns > before) & (turns >= after)


def _least_share(total, count, least) -> float:
    """Smallest share of a chord, at least `least`, with which pieces of the integrals `total` take `count` chords."""
    if len(total) > count:
        raise ValueError(f'{count} chords do not follow the shape, whose corners and bends alone take {len(total)}; '
                         'raise segments')
    low, high = 0.0, max(float(total.max()), least, 1e-300)
    for _ in range(60):
        middle = 0.5 * (low + high)
        low, high = (low, middle) if _parts(total, middle).sum() <= count else (middle, high)
    return max(high * (1.0 + 1e-9), least)   # equal pieces get equal parts whatever their rounding


def _parts(total, share):
    return np.maximum(np.ceil(total / share - 1e-6), 1.0).astype(np.int64)


def distance_from_chords(points, first, second):
    """Distance of each point from its segment first - second."""
    along = second - first
    squared = np.maximum(np.einsum('nk,nk->n', along, along), 1e-300)
    position = np.clip(np.einsum('nk,nk->n', points - first, along) / squared, 0.0, 1.0)
    return np.hypot(*(points - first - position[:, None] * along).T)


def _off_chords(points, t, ends, end_t):
    """Per chord: largest distance of the fine samples from it, area between them, index of the farthest sample."""
    chord = np.clip(np.searchsorted(end_t, t, side='right') - 1, 0, len(end_t) - 2)
    distances = distance_from_chords(points, ends[chord], ends[chord + 1])
    largest = np.zeros(len(end_t) - 1)
    np.maximum.at(largest, chord, distances)
    at_most = np.flatnonzero(distances == largest[chord])[::-1]
    farthest = np.zeros(len(largest), dtype=np.int64)
    farthest[chord[at_most]] = at_most   # the first of them; a chord without a sample is a short straight piece
    lengths = np.hypot(*np.diff(points, axis=0).T)
    areas = np.bincount(chord[1:], 0.5 * (distances[:-1] + distances[1:]) * lengths, len(end_t) - 1)
    return largest, areas, farthest


def rotation_count(radius, angles, radii) -> int:
    """Into how many equal turns the closed curve radius(phi) divides one turn (at most _MOST_TURNS), 0 for a circle;
    radii: its values at the evenly spaced `angles` of one turn."""
    allowed = _SAME_RADIUS * float(radii.mean())
    if np.ptp(radii) <= allowed:
        return 0
    change = np.append(0.0, np.cumsum(np.abs(np.diff(radii))))   # probes where the radius changes: a lone notch counts
    probe = np.searchsorted(change, change[-1] * (np.arange(_TURN_PROBES) + 0.5) / _TURN_PROBES)
    probe = np.concatenate([probe, probe - 1, np.arange(_TURN_PROBES) * len(angles) // _TURN_PROBES])
    counts = np.arange(2, _MOST_TURNS + 1)
    turned = radius(np.add.outer(2.0 * math.pi / counts, angles[probe]).ravel()).reshape(len(counts), -1)
    for turns in counts[np.max(np.abs(turned - radii[probe]), axis=1) <= allowed][::-1].tolist():
        steps = turns * math.ceil(len(angles) / turns)
        whole = radius((np.arange(steps) + OFF_ORIGIN) * (2.0 * math.pi / steps)).reshape(turns, -1)
        if np.max(np.ptp(whole, axis=0)) <= allowed:
            return turns
    return 1
