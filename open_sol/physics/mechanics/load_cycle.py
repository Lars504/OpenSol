"""Loading and unloading of a structure read off a computed load path: the stable stretches under a raised force or a
raised displacement, the jumps between them, the work and the energy lost (feature load_cycle of the load_path study).
Pure evaluation of the points, no solve. Host numpy / scipy."""
# The path gives work-conjugate totals at every point: Y (a force) and X (a travel), dW = Y dX [J, or J/m planar].
#   Loads scaled:    Y = lambda, X = int f_l . du (f_l the forces per unit load factor),
#   supports moved:  X = lambda, Y = h_l . R (h_l their displacement per unit load factor, R the reactions).
# A probe p that follows the travel, X - X_0 = c (p - p_0), puts them in its units: the force Y |c| [N], the travel
# (p - p_0) sign(c), both positive the way the structure is driven.
# Every quantity is a cubic spline over the arc length, so turning points between two points are found too (error of
# fourth order in the step).
# Which states a slow test holds depends on what it holds still. The path counts the negative eigenvalues n of the
# tangent K of the free unknowns:
#   loads scaled, force held: n;  travel held: n - 1 where dX/dY < 0 (one constraint takes away at most one),
#   supports moved, travel held: n;  force held: n + 1 where dY/dX < 0 (one unknown more).
# The driven quantity D then rises along a stable stretch up to its maximum; there the structure jumps, at the same D,
# to the next stable state further along the path. That is the nearest one; a jump with little damping may carry it
# further. Unloading goes the same way back from the last state to the D of the start.
# A stretch that loses its stability away from a turning point of D ends at a branch point: what the structure does
# there is not on the path, and the evaluation stops.
from dataclasses import dataclass, field

import numpy as np

TRAVEL_MISFIT = 1e-3     # largest deviation of a probe from a multiple of the travel / its range
_END_SHARE = 1e-3        # of a segment: points this close to its ends say nothing about its stability
_NAN = float('nan')


@dataclass(eq=False)
class CyclePart:
    """A stretch s0 -> s1 of the arc that is followed (unloading: s1 < s0), after a jump or not."""
    start: float
    end: float
    unloading: bool
    jumped: bool


@dataclass(eq=False)
class LoadCycle:
    """parts in order; stopped: why the evaluation ended early ('' when it did not); returned: unloading ends in the
    first state; work done on the structure while loading, work given back while unloading."""
    parts: list = field(default_factory=list)
    stopped: str = ''
    returned: bool = False
    work_loading: float = _NAN
    work_unloading: float = _NAN


class CyclePath:
    """Splines of a path: arc (n,), force Y and travel X (module header), load_scaled: whether Y is the load factor
    (False: X is), slope dlambda/ds, unstable motions (None: unknown) and limit flags of the points."""

    def __init__(self, arc, force, travel, load_scaled, slope, negative, limit):
        from scipy.interpolate import CubicSpline
        self.arc = np.asarray(arc, dtype=np.float64)
        self.force, self.travel = CubicSpline(self.arc, force), CubicSpline(self.arc, travel)
        self.load_scaled = bool(load_scaled)
        self.slope, self.limit = np.asarray(slope, dtype=np.float64), np.asarray(limit, dtype=bool)
        self.negative = negative

    def _counts(self, by_force) -> np.ndarray:
        """Unstable motions of every point with the driven quantity held; nan where unknown."""
        counts = np.array([np.nan if count is None else count for count in self.negative])
        if self.load_scaled:
            falling = self.travel(self.arc, 1) * self.slope < 0.0
            return counts if by_force else counts - falling
        return counts + (self.force(self.arc, 1) * self.slope < 0.0) if by_force else counts

    def stretches(self, by_force) -> list:
        """(s0, s1, stable, turning at s1) in order: pieces between the turning points of the driven quantity, split
        where the stability changes between."""
        driven = self.force if by_force else self.travel
        turns = driven.derivative().roots(discontinuity=False, extrapolate=False)
        first, last = self.arc[0], self.arc[-1]
        edge = 1e-9 * (last - first)
        bounds = [first, *sorted(s for s in turns if first + edge < s < last - edge), last]
        counts, result = self._counts(by_force), []
        for low, high in zip(bounds[:-1], bounds[1:]):
            margin = _END_SHARE * (high - low)
            inside = ~self.limit & np.isfinite(counts) & (self.arc >= low + margin) & (self.arc <= high - margin)
            if low == first:
                inside[0] = np.isfinite(counts[0])
            if high == last:
                inside[-1] = np.isfinite(counts[-1]) and not self.limit[-1]
            places, stable = self.arc[inside], counts[inside] <= 0
            start = low
            for index in range(1, len(places)):
                if stable[index] != stable[index - 1]:
                    middle = 0.5 * (places[index - 1] + places[index])
                    result.append((start, middle, bool(stable[index - 1]), False))
                    start = middle
            result.append((start, high, bool(len(places) and stable[-1]), high != last))
        return result

    def _work(self, start, end) -> float:
        """int Y dX over a stretch of the arc (either way), exact for the splines."""
        low, high = min(start, end), max(start, end)
        knots = np.concatenate([[low], self.arc[(self.arc > low) & (self.arc < high)], [high]])
        nodes, weights = np.polynomial.legendre.leggauss(4)
        half = 0.5 * np.diff(knots)
        places = 0.5 * (knots[1:] + knots[:-1])[:, None] + half[:, None] * nodes
        total = float(np.sum(self.force(places) * self.travel(places, 1) * weights * half[:, None]))
        return total if end >= start else -total

    def _place(self, driven, stretch, value):
        """The place of a stretch at which the driven quantity, rising along it, has the value; None outside."""
        from scipy.optimize import brentq
        low, high = stretch[:2]
        if not driven(low) <= value <= driven(high):
            return None
        return float(brentq(lambda s: float(driven(s)) - value, low, high, xtol=1e-14 * self.arc[-1]))

    def cycle(self, by_force) -> LoadCycle:
        """Loading from the first point to the last state the path holds, and unloading."""
        driven, result = (self.force if by_force else self.travel), LoadCycle()
        stretches = self.stretches(by_force)
        # with one thing held still, a stable state needs the driven quantity to rise along the path
        rising = [index for index, (low, high, stable, _) in enumerate(stretches)
                  if stable and driven(high) > driven(low)]
        if not rising or rising[0] != 0:
            result.stopped = 'the first state is unstable'
            return result
        place, index, jumped, work = self.arc[0], 0, False, 0.0
        while True:
            low, high, _, turning = stretches[index]
            result.parts.append(CyclePart(place, high, False, jumped))
            work += self._work(place, high)
            if index == len(stretches) - 1:
                break
            if not turning:
                result.stopped = self._branch_text(high)
                return result
            landing = next(((other, place) for other in rising if other > index
                            for place in [self._place(driven, stretches[other], float(driven(high)))]
                            if place is not None), None)
            if landing is None:
                result.stopped = ('the path ends before the state to which the structure jumps from '
                                  f'{self._where(high)}: let it run further')
                return result
            index, place, jumped = *landing, True
            work += self._jump_work(high, place)
        result.work_loading = work
        first = float(driven(self.arc[0]))
        place, jumped, work = self.arc[-1], False, 0.0
        while True:
            low = stretches[index][0]
            end = self._place(driven, stretches[index], first)
            result.parts.append(CyclePart(place, low if end is None else end, True, jumped))
            work -= self._work(place, result.parts[-1].end)
            if end is not None:
                result.returned = index == 0
                break
            if not stretches[index - 1][3]:
                result.stopped = self._branch_text(low)
                return result
            landing = next(((other, place) for other in reversed(rising) if other < index
                            for place in [self._place(driven, stretches[other], float(driven(low)))]
                            if place is not None), None)
            if landing is None:
                result.stopped = f'no state to which the structure could jump back from {self._where(low)}'
                return result
            index, place, jumped = *landing, True
            work -= self._jump_work(low, place)
        result.work_unloading = work
        return result

    def _jump_work(self, start, end) -> float:
        """Work of the held force over a jump (a held travel does none)."""
        return 0.5 * float((self.force(start) + self.force(end)) * (self.travel(end) - self.travel(start)))

    def _where(self, place) -> str:
        return f'load factor {float((self.force if self.load_scaled else self.travel)(place)):.6g}'

    def _branch_text(self, place) -> str:
        return (f'the structure becomes unstable at a branch point near {self._where(place)}, where it leaves the '
                'computed path: add a small imperfection to follow it')

    def places(self, part) -> np.ndarray:
        """Arc lengths of the points of a part in the order they are passed, its ends included."""
        low, high = min(part.start, part.end), max(part.start, part.end)
        edge = 1e-9 * self.arc[-1]
        inside = self.arc[(self.arc > low + edge) & (self.arc < high - edge)]
        return np.concatenate([[low], inside, [high]])[::-1 if part.unloading else 1]


def probe_scale(travel, probe) -> float:
    """c of X - X_0 = c (p - p_0) over the points; nan when the probe does not follow the travel X."""
    moved, along = np.asarray(probe) - probe[0], np.asarray(travel) - travel[0]
    size = float(moved @ moved)
    if not size > 0.0:
        return _NAN
    scale = float(moved @ along) / size
    misfit = float(np.abs(along - scale * moved).max())
    return scale if misfit <= TRAVEL_MISFIT * float(np.abs(along).max()) else _NAN


def cycle_table(path, by_force, probe, probe_unit, force_unit) -> dict:
    """Result 'table' of the load_cycle feature (columns and extras: definition_load_path); probe (n,) its values at
    the points."""
    from scipy.interpolate import CubicSpline
    probe = np.asarray(probe, dtype=np.float64)
    scale = probe_scale(path.travel(path.arc), probe)
    values = CubicSpline(path.arc, probe)
    follows = np.isfinite(scale)

    def force(s):
        return path.force(s) * abs(scale)

    def travel(s):
        return (values(s) - probe[0]) * (np.sign(scale) if follows else 1.0)
    cycle = path.cycle(by_force)
    factor = path.force if path.load_scaled else path.travel
    rows = []
    for part in cycle.parts:
        for index, s in enumerate(path.places(part)):
            rows.append([int(part.unloading), int(part.jumped and index == 0), float(factor(s)), float(force(s)),
                         float(travel(s))])
    jumps = {stage: [(before.end, after.start) for before, after in zip(cycle.parts[:-1], cycle.parts[1:])
                     if after.jumped and after.unloading == stage] for stage in (False, True)}

    def first_jump(quantity, stage, side):
        return float(quantity(jumps[stage][0][side])) if jumps[stage] else _NAN
    lost = cycle.work_loading - cycle.work_unloading if cycle.returned else _NAN
    return {'kind': 'table', 'columns': ['unloading', 'jump', 'load_factor', 'force', 'travel'],
            'units': ['', '', '', force_unit, probe_unit], 'rows': rows, 'ordered': True,
            'peak_force': _peak(path, cycle, force),
            'jump_force': first_jump(force, False, 0), 'force_after_jump': first_jump(force, False, 1),
            'jump_travel': first_jump(travel, False, 1) - first_jump(travel, False, 0) if by_force or not jumps[False]
            else 0.0,
            'return_force': first_jump(force, True, 0),
            'n_jumps': len(jumps[False]), 'n_return_jumps': len(jumps[True]),
            'work_loading': cycle.work_loading, 'work_unloading': cycle.work_unloading, 'lost_energy': lost,
            'energy_unit': force_unit.replace('N', 'J', 1), 'returned': int(cycle.returned), 'stopped': cycle.stopped,
            'probe_follows_load': int(follows)}


def _peak(path, cycle, force) -> float:
    """Largest force of the loading curve after which it falls: a maximum within a part, the start of a
    jump or the end of what the path tells."""
    peaks = [float(force(part.end)) for part, after in zip(cycle.parts[:-1], cycle.parts[1:])
             if after.jumped and not after.unloading]
    if cycle.stopped and cycle.parts and not cycle.parts[-1].unloading:   # the force at which its last stretch ends
        peaks.append(float(force(cycle.parts[-1].end)))
    turns = path.force.derivative().roots(discontinuity=False, extrapolate=False)
    for part in cycle.parts:
        if not part.unloading:
            peaks += [float(force(s)) for s in turns
                      if part.start < s < part.end and path.force(s, 2) < 0.0]
    return max(peaks, default=_NAN)
