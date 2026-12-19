"""Field lines of a 2D / 3D vector field traced from seed points (adaptive Dormand-Prince 5(4) on arc length, many
lines at once) and the Townsend ionisation integral K = int (alpha - eta)^+ ds along them: a pressure-scaled
Townsend gas model (air by default), the streamer criterion K >= K_crit and the field scale of inception of a linear
problem (K of the scaled field, root found per line, no re-solve). Host numpy only: a caller on the gpu backend moves
the field to the host once per evaluation (a sampler holds host arrays)."""
# Sampler contract (FieldSampler): an attribute `dimensions` (d) and sampler(points (n, d) float64) -> (field (n, d)
# float64, valid (n,) bool); valid False outside the field region (outside the window / mesh, inside a stop region such
# as a held electrode); values where valid is False are ignored. GridSampler serves cell-centred tensor windows; the
# element-mesh samplers are in fem.field_samplers (core never imports fem).
#
# Stepping: the line follows the unit field direction sign * F / |F| (arc length s is the ODE variable). A step is
# accepted when every stage lies in the field region with |F| >= field_floor, the embedded error estimate is <= atol
# (tolerance x length_scale) and |F| changed by <= max_field_change (relative) over the step (so the ionisation integral
# over a segment is resolved). A step whose stages leave the region (or reach |F| < field_floor) becomes a ceiling:
# later steps bisect the remaining distance (an accepted step lowers the ceiling by its length, a blocked one halves
# it), so the line ends in ~log2(step / min_step) iterations within 2 min_step of the boundary, electrode surface or
# weak-field edge. A field jump (material interface) is crossed with a step <= JUMP_STEPS x min_step, where the
# change criterion is waived. Lines are stored as nodes (point, |F|, arc length of the step that reached it), grouped
# per line.
from dataclasses import dataclass
import math

import numpy as np

TORR = 101325.0 / 760.0   # Pa per Torr (unit of the tabulated Townsend constants)
# Townsend's first ionisation coefficient of air alpha / p = A exp(-B p / E) (Raizer, Gas Discharge Physics, 1991,
# table 4.1: A = 15 1/(cm Torr), B = 365 V/(cm Torr), fitted for E / p = 100 .. 800 V/(cm Torr)), in SI per Pa
AIR_TOWNSEND_A = 15.0 / (1e-2 * TORR)    # 1/(m Pa)  (11.25)
AIR_TOWNSEND_B = 365.0 / (1e-2 * TORR)   # V/(m Pa)  (273.8)
MEEK_CRITICAL_K = math.log(1e8)          # Raether-Meek streamer criterion: an avalanche of ~1e8 electrons (18.42)

STATUS_NAMES = ('boundary', 'weak_field', 'max_length', 'max_steps', 'step_underflow', 'invalid_seed')
_BOUNDARY, _WEAK, _MAX_LENGTH, _MAX_STEPS, _UNDERFLOW, _INVALID_SEED = range(len(STATUS_NAMES))
JUMP_STEPS = 16.0           # x min_step: steps this short ignore the field-change criterion (interfaces, kinks)
_SAFETY = 0.9
_GROWTH_LIMITS = (0.2, 5.0)
_ITERATIONS_PER_STEP = 8    # loop guard: iterations per allowed step (rejections included)

# Dormand-Prince 5(4) tableau (FSAL: the 7th stage is the field at the 5th-order solution); public: the particle
# tracer (physics/particles/tracer.py) integrates the Lorentz force with the same pair
DORMAND_PRINCE_A = (
    (),
    (1.0 / 5.0,),
    (3.0 / 40.0, 9.0 / 40.0),
    (44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0),
    (19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0),
    (9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0),
    (35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0),
)
DORMAND_PRINCE_ERROR = (71.0 / 57600.0, 0.0, -71.0 / 16695.0, 71.0 / 1920.0, -17253.0 / 339200.0, 22.0 / 525.0,
                        -1.0 / 40.0)


# ---- samplers ----
class GridSampler:
    """FieldSampler of cell-centred vector components on a rectilinear window (2D or 3D): multilinear interpolation
    between cell centres (constant within the outer half cells), corners in `stop` cells left out and the weights
    renormalised (held electrodes carry E = 0, which would drag the field down beside them); a point is invalid
    outside the window edges or when its containing cell is a stop cell. centres / edges: per axis float64 (n_a,) /
    (n_a + 1,) [m]; components: d host arrays of the window shape; stop: host bool of that shape or None."""

    def __init__(self, centres, edges, components, stop=None):
        self.dimensions = len(centres)
        self.centres = tuple(np.asarray(axis, dtype=np.float64) for axis in centres)
        self.edges = tuple(np.asarray(axis, dtype=np.float64) for axis in edges)
        self.shape = tuple(len(axis) for axis in self.centres)
        if len(components) != self.dimensions or len(self.edges) != self.dimensions:
            raise ValueError(f'GridSampler: {len(centres)} centre axes, {len(edges)} edge axes and {len(components)} '
                             'components must agree')
        for axis, (centre, edge) in enumerate(zip(self.centres, self.edges)):
            if edge.shape != (len(centre) + 1,) or not np.all(np.diff(edge) > 0.0):
                raise ValueError(f'GridSampler: axis {axis} needs increasing edges of {len(centre) + 1} values')
        self.values = np.stack([np.asarray(component, dtype=np.float64).reshape(-1) for component in components],
                               axis=1)   # (N, d)
        if self.values.shape[0] != math.prod(self.shape):
            raise ValueError(f'GridSampler: components hold {self.values.shape[0]} values, window has {self.shape}')
        self.free = (np.ones(self.values.shape[0], dtype=bool) if stop is None
                     else ~np.asarray(stop, dtype=bool).reshape(-1))
        if self.free.shape[0] != self.values.shape[0]:
            raise ValueError(f'GridSampler: stop mask has {self.free.shape[0]} cells, window has {self.shape}')
        self._strides = np.array([math.prod(self.shape[axis + 1:]) for axis in range(self.dimensions)],
                                 dtype=np.int64)

    def __call__(self, points):
        points = np.asarray(points, dtype=np.float64).reshape(-1, self.dimensions)
        count = len(points)
        inside = np.ones(count, dtype=bool)
        cell = np.zeros(count, dtype=np.int64)
        lower, fraction = [], []
        for axis in range(self.dimensions):
            p = points[:, axis]
            edges, centres, n = self.edges[axis], self.centres[axis], self.shape[axis]
            inside &= (p >= edges[0]) & (p <= edges[-1])
            cell += np.clip(np.searchsorted(edges, p, side='right') - 1, 0, n - 1) * self._strides[axis]
            if n == 1:
                lower.append(np.zeros(count, dtype=np.int64))
                fraction.append(np.zeros(count))
                continue
            index = np.clip(np.searchsorted(centres, p, side='right') - 1, 0, n - 2)
            lower.append(index)
            fraction.append(np.clip((p - centres[index]) / (centres[index + 1] - centres[index]), 0.0, 1.0))
        inside &= self.free[cell]
        field = np.zeros((count, self.dimensions))
        weight_sum = np.zeros(count)
        for corner in range(1 << self.dimensions):
            flat = np.zeros(count, dtype=np.int64)
            weight = np.ones(count)
            for axis in range(self.dimensions):
                upper = (corner >> axis) & 1
                index = np.minimum(lower[axis] + upper, self.shape[axis] - 1)
                flat += index * self._strides[axis]
                weight *= fraction[axis] if upper else 1.0 - fraction[axis]
            weight = weight * self.free[flat]
            field += weight[:, None] * self.values[flat]
            weight_sum += weight
        valid = inside & (weight_sum > 1e-12)
        field /= np.where(valid, weight_sum, 1.0)[:, None]
        return field, valid


# ---- tracing ----
@dataclass(frozen=True, eq=False)
class FieldLines:
    """Traced lines as nodes grouped per line: points (m, d) [m], field (m,) |F| at the node, step (m,) arc length of
    the step that reached the node (0 at a line's first node), start (n + 1,) node offsets of the lines; per line the
    seed (n, d), direction (n,) +1 along F / -1 against it, length (n,) [m], status (n,) int8 (STATUS_NAMES); a line
    whose seed was invalid has no node."""
    points: np.ndarray
    field: np.ndarray
    step: np.ndarray
    start: np.ndarray
    seed: np.ndarray
    direction: np.ndarray
    length: np.ndarray
    status: np.ndarray

    @property
    def n_lines(self) -> int:
        return len(self.seed)

    def line(self, index) -> np.ndarray:
        """(k, d) node points of line `index`."""
        return self.points[self.start[index]:self.start[index + 1]]

    def status_names(self) -> list:
        return [STATUS_NAMES[int(code)] for code in self.status]

    @property
    def nbytes(self) -> int:
        return int(sum(array.nbytes for array in (self.points, self.field, self.step, self.start, self.seed,
                                                    self.direction, self.length, self.status)))


def _unit(field, valid, floor):
    """(unit vectors (0 where unusable), |F|, outside (not valid or not finite), weak (valid, |F| < floor))."""
    magnitude = np.sqrt(np.einsum('nd,nd->n', field, field))
    finite = valid & np.isfinite(magnitude)
    weak = finite & (magnitude < floor)
    usable = finite & ~weak
    unit = np.where(usable[:, None], field / np.where(usable, magnitude, 1.0)[:, None], 0.0)
    return unit, np.where(finite, magnitude, 0.0), ~finite, weak


def trace_field_lines(sampler, seeds, directions, *, length_scale, max_steps=2000, tolerance=1e-5,
                      max_field_change=0.05, field_floor=0.0, max_length=None, initial_step=None, max_step=None,
                      min_step=None) -> FieldLines:
    """Trace one line per seed (seeds (n, d) [m], directions (n,) or scalar: +1 along F, -1 against it) through
    sampler (module header), all lines advanced together (one sampler call per stage over the running lines).
    length_scale [m] (e.g. the window diagonal) sets the defaults: atol = tolerance x length_scale per step,
    max_length 10 x, initial_step 1e-3 x, max_step 0.02 x length_scale, min_step 1e-3 x atol. field_floor [field
    units]: lines end where |F| falls below it. A line ends at the region boundary (status 'boundary'), at a weak field,
    at max_length, after max_steps accepted steps, or when the error control cannot be met above min_step."""
    seeds = np.asarray(seeds, dtype=np.float64)
    if seeds.ndim != 2 or seeds.shape[1] != sampler.dimensions:
        raise ValueError(f'trace_field_lines: seeds must be (n, {sampler.dimensions}), got shape {seeds.shape}')
    count, dims = seeds.shape
    directions = np.broadcast_to(np.sign(np.asarray(directions, dtype=np.float64)), (count,)).copy()
    if not np.all(np.abs(directions) == 1.0):
        raise ValueError('trace_field_lines: every direction must be +1 or -1')
    length_scale = float(length_scale)
    if not (length_scale > 0.0 and math.isfinite(length_scale)):
        raise ValueError(f'trace_field_lines: length_scale must be > 0, got {length_scale}')
    if not (tolerance > 0.0 and max_field_change > 0.0 and int(max_steps) >= 1):
        raise ValueError('trace_field_lines: tolerance, max_field_change and max_steps must be > 0')
    atol = float(tolerance) * length_scale
    max_length = 10.0 * length_scale if max_length is None else float(max_length)
    max_step = 0.02 * length_scale if max_step is None else float(max_step)
    initial_step = min(1e-3 * length_scale if initial_step is None else float(initial_step), max_step)
    min_step = 1e-3 * atol if min_step is None else float(min_step)
    if not 0.0 < min_step < initial_step:
        raise ValueError(f'trace_field_lines: need 0 < min_step ({min_step:g}) < initial_step ({initial_step:g})')
    jump_step = JUMP_STEPS * min_step
    floor = float(field_floor)

    status = np.full(count, _INVALID_SEED, dtype=np.int8)
    length = np.zeros(count)
    field, valid = sampler(seeds)
    unit, magnitude, outside, weak = _unit(field, valid, floor)
    running = np.flatnonzero(~(outside | weak))
    node_line, node_points, node_field, node_step = [running], [seeds[running]], [magnitude[running]], \
        [np.zeros(len(running))]
    x = seeds[running].copy()
    k_first = directions[running, None] * unit[running]
    e_first = magnitude[running]
    h = np.full(len(running), initial_step)
    steps = np.zeros(len(running), dtype=np.int64)
    travelled = np.zeros(len(running))
    sign = directions[running, None]
    ceiling = np.full(len(running), np.inf)   # arc length within which a blocked step met the region's edge
    blocked_by = np.full(len(running), _BOUNDARY, dtype=np.int8)
    for _ in range((int(max_steps) + 4) * _ITERATIONS_PER_STEP):
        if not running.size:
            break
        h = np.minimum(h, np.maximum(max_length - travelled, min_step))
        stages = [k_first]
        left = np.zeros(len(running), dtype=bool)
        faded = np.zeros(len(running), dtype=bool)
        for row in DORMAND_PRINCE_A[1:]:
            point = x + h[:, None] * sum(coefficient * stage for coefficient, stage in zip(row, stages)
                                         if coefficient != 0.0)
            unit, magnitude, outside, weak = _unit(*sampler(point), floor)
            left |= outside
            faded |= weak
            stages.append(sign * unit)
        usable = ~(left | faded)
        delta = sum(c * stage for c, stage in zip(DORMAND_PRINCE_ERROR, stages) if c != 0.0)
        error = h * np.sqrt(np.einsum('nd,nd->n', delta, delta))
        change = np.abs(magnitude - e_first) / np.maximum(np.maximum(magnitude, e_first), 1e-300)
        accept = usable & (error <= atol) & ((change <= max_field_change) | (h <= jump_step))
        with np.errstate(divide='ignore'):
            factor = np.minimum(_SAFETY * (atol / np.maximum(error, 1e-300)) ** 0.2,
                                _SAFETY * max_field_change / np.maximum(change, 1e-300))
        factor = np.clip(factor, *_GROWTH_LIMITS)
        blocked = ~usable
        blocked_by = np.where(blocked, np.where(left, _BOUNDARY, _WEAK), blocked_by).astype(np.int8)
        ceiling = np.where(blocked, h, np.where(accept, ceiling - h, ceiling))
        h_next = np.minimum(np.where(usable, np.minimum(h * factor, 0.5 * ceiling), 0.5 * h), max_step)
        if accept.any():
            node_line.append(running[accept])
            node_points.append(point[accept])
            node_field.append(magnitude[accept])
            node_step.append(h[accept])
            x[accept] = point[accept]
            k_first = np.where(accept[:, None], stages[-1], k_first)
            e_first = np.where(accept, magnitude, e_first)
            travelled = travelled + np.where(accept, h, 0.0)
            steps += accept
        ended = np.full(len(running), -1, dtype=np.int8)
        stuck = ~accept & (h_next < min_step)
        ended[stuck] = np.where(blocked[stuck], blocked_by[stuck], _UNDERFLOW)
        reached = accept & (ceiling < 2.0 * min_step)   # the edge a blocked step met lies within 2 min_step
        ended[reached] = blocked_by[reached]
        ended[accept & (travelled >= max_length * (1.0 - 1e-12))] = _MAX_LENGTH
        ended[accept & (steps >= int(max_steps)) & (ended < 0)] = _MAX_STEPS
        done = ended >= 0
        if done.any():
            status[running[done]] = ended[done]
            length[running[done]] = travelled[done]
            keep = ~done
            running, x, k_first, e_first = running[keep], x[keep], k_first[keep], e_first[keep]
            h_next, steps, travelled, sign = h_next[keep], steps[keep], travelled[keep], sign[keep]
            ceiling, blocked_by = ceiling[keep], blocked_by[keep]
        h = h_next
    if running.size:   # loop guard reached: rejections without end
        status[running] = _MAX_STEPS
        length[running] = travelled
    lines = np.concatenate(node_line)
    order = np.argsort(lines, kind='stable')   # nodes of a line stay in tracing order
    start = np.zeros(count + 1, dtype=np.int64)
    np.cumsum(np.bincount(lines, minlength=count), out=start[1:])
    return FieldLines(np.concatenate(node_points)[order].reshape(-1, dims), np.concatenate(node_field)[order],
                      np.concatenate(node_step)[order], start, seeds.copy(), directions, length, status)


# ---- ionisation ----
class TownsendIonization:
    """Pressure-scaled Townsend gas: alpha = a p exp(-b p / |E|), eta = attachment p (eta / p constant); a [1/(m Pa)],
    b [V/(m Pa)], attachment [1/(m Pa)], pressure [Pa] (at the reference gas temperature of the constants). Air:
    AIR_TOWNSEND_A / _B (valid for E / p ~ 75 .. 600 V/(m Pa); below it alpha is underestimated)."""

    def __init__(self, a=AIR_TOWNSEND_A, b=AIR_TOWNSEND_B, pressure=101325.0, attachment=0.0):
        self.a, self.b, self.pressure, self.attachment = float(a), float(b), float(pressure), float(attachment)
        if not (self.a > 0.0 and self.b > 0.0 and self.pressure > 0.0 and self.attachment >= 0.0):
            raise ValueError(f'TownsendIonization: need a, b, pressure > 0 and attachment >= 0, got a={self.a:g}, '
                             f'b={self.b:g}, pressure={self.pressure:g}, attachment={self.attachment:g}')

    def coefficients(self, field) -> tuple:
        """(alpha, eta) [1/m] float64 at field magnitudes |E| [V/m] (alpha 0 at E = 0)."""
        field = np.asarray(field, dtype=np.float64)
        p = self.pressure
        with np.errstate(divide='ignore', over='ignore'):
            alpha = self.a * p * np.exp(-self.b * p / field)
        return alpha, np.full(field.shape, self.attachment * p)


def _log_mean(a, b):
    """Mean of a quantity varying exponentially from a to b over a segment (exact for exp); the arithmetic mean where
    either is 0 or they are nearly equal."""
    positive = (a > 0.0) & (b > 0.0)
    with np.errstate(divide='ignore', invalid='ignore'):
        difference = np.log(np.where(positive, a, 1.0)) - np.log(np.where(positive, b, 1.0))
        logarithmic = (a - b) / np.where(difference != 0.0, difference, 1.0)
    return np.where(positive & (np.abs(difference) > 1e-6), logarithmic, 0.5 * (a + b))


class IonizationPaths:
    """Segments of traced FieldLines grouped into paths (groups (n_lines,) int path index, default one path per line:
    two half-lines of one seed traced both ways form one path): K(scale) = sum over its segments of
    max(int alpha ds - int eta ds, 0) at the field magnitudes x scale, each coefficient integrated with the
    exponential (logarithmic-mean) rule between the segment's end nodes: the ionisation integral over the part of the
    path where alpha > eta. Positive contributions of separated regions add up."""

    def __init__(self, lines: FieldLines, groups=None, n_paths=None):
        line_of_node = np.repeat(np.arange(lines.n_lines), np.diff(lines.start))
        groups = np.arange(lines.n_lines) if groups is None else np.asarray(groups, dtype=np.int64)
        if groups.shape != (lines.n_lines,):
            raise ValueError(f'IonizationPaths: groups must have one entry per line ({lines.n_lines})')
        self.n_paths = int(groups.max(initial=-1) + 1) if n_paths is None else int(n_paths)
        self.field = lines.field
        self.node_path = groups[line_of_node]
        self.end = np.flatnonzero(lines.step > 0.0)   # nodes reached by a step; the segment starts one node before
        self.begin = self.end - 1
        self.length = lines.step[self.end]
        self.path = self.node_path[self.end]

    def integrals(self, model, scale=1.0) -> np.ndarray:
        """K per path [1] with every field magnitude x scale (scalar or per path); model.coefficients(|E|) ->
        (alpha, eta) [1/m], refused when negative or not finite."""
        scale = np.asarray(scale, dtype=np.float64)
        field = self.field * (scale if scale.ndim == 0 else scale[self.node_path])
        alpha, eta = (np.broadcast_to(np.asarray(value, dtype=np.float64), field.shape)
                      for value in model.coefficients(field))
        for name, values in (('alpha', alpha), ('eta', eta)):
            if not np.all(np.isfinite(values) & (values >= 0.0)):
                bad = int(np.flatnonzero(~(np.isfinite(values) & (values >= 0.0)))[0])
                raise ValueError(f'ionisation model: {name} must be finite and >= 0, got {values[bad]!r} at |E| = '
                                 f'{field[bad]:.6g} V/m')
        gain = self.length * (_log_mean(alpha[self.begin], alpha[self.end]) - _log_mean(eta[self.begin], eta[self.end]))
        return np.bincount(self.path, weights=np.maximum(gain, 0.0), minlength=self.n_paths)

    def inception_scales(self, model, k_critical, low=1e-6, high=1e6, iterations=50) -> np.ndarray:
        """Per path the field scale s with K(s) = k_critical (log bisection between low and high; K assumed to rise
        with s, as for any alpha rising faster than eta): inf when K(high) stays below, 0 when K(low) already reaches
        it. For a linear problem s x the applied voltages is the inception voltage of that path."""
        if not k_critical > 0.0:
            raise ValueError(f'inception_scales: k_critical must be > 0, got {k_critical}')
        lo = np.full(self.n_paths, math.log(low))
        hi = np.full(self.n_paths, math.log(high))
        never = self.integrals(model, math.exp(hi[0])) < k_critical
        always = self.integrals(model, math.exp(lo[0])) >= k_critical
        for _ in range(int(iterations)):
            middle = 0.5 * (lo + hi)
            above = self.integrals(model, np.exp(middle)) >= k_critical
            hi = np.where(above, middle, hi)
            lo = np.where(above, lo, middle)
        scales = np.exp(0.5 * (lo + hi))
        scales[never] = np.inf
        scales[always] = 0.0
        return scales


def trace_bytes(n_lines, max_steps, dimensions) -> int:
    """Host bytes of trace_field_lines at most: nodes (points, |F|, step, line index) of every line at max_steps, the
    concatenation copy and the stage temporaries (memory estimates)."""
    nodes = int(n_lines) * (int(max_steps) + 1)
    per_node = (dimensions + 2) * 8 + 8
    stages = int(n_lines) * (2 * len(DORMAND_PRINCE_A) + 8) * dimensions * 8
    return 2 * nodes * per_node + stages
