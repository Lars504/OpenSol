"""Source power sweeps of the pump-depleted Newton solve: one channel's linear sources scaled through a list of powers,
each point warm-started from the previous one (hysteresis), or along the solution curve itself by pseudo-arclength
continuation (folds and the branch between them), with the records per point."""
# Unknowns (x, s): x = the ChannelFieldStore vector, s = the amplitude factor of the swept channel's linear sources
# (power factor p = s^2). The block-Jacobi map is affine in s, G_J(x, s) = N(x) + s g0 with g0 = the swept channel
# solved with those sources alone at s = 1 (0 on the other channels), so F(x, s) = x - G_J(x, s) has the exact
# derivatives dF/dx = J (iteration.ChannelMap.jacobian_product) and dF/ds = -g0.
#
# Arclength: solutions form a smooth curve (x(l), s(l)) that also passes the folds, where J is singular (ds/dl = 0). The
# length is measured by relative changes, dl^2 = |dx|^2 / |x|^2 + (ds / s)^2 with |x|, s of the last point. Predictor: a
# step h along the unit tangent (t, sigma). Corrector: Newton on F = 0 and the plane through the predictor normal to the
# tangent; per iteration the bordered real-linear system
#     [ J    -g0   ] [dx]   [ G_J - x ]
#     [ t^T  sigma ] [ds] = [ -N      ]   (t^T, sigma in the metric; N = the plane's residual, 0 up to round-off)
# is solved by one GMRES on the vector (x, s) in the real inner product. Block elimination (J a = -F, J b = g0) is not
# used: it needs two solves with J, which is singular at the fold (its two solutions grow like 1 / lambda and cancel, to
# a relative error ~ GMRES tolerance / lambda), whereas the bordered matrix is regular at a simple fold (Keller), so one
# inexact GMRES keeps its tolerance and costs the same products as an ordinary Newton step. The tangent at a new point
# solves the same matrix with the right side (0, 1), which also orients it along the previous one. A step is repeated
# with half the length when the corrector does not converge in MAX_CORRECTIONS, or the tangent turns by more than
# arccos(MIN_TANGENT_COSINE) (a step that may have hopped to another branch).
# Fold power: ds/dl changes sign between two points; the extremum of the cubic Hermite interpolant of s (values and
# slopes at both ends, the chord as length) is reported, error O(h^4).
#
# Listed powers: Newton from the previous solution. Beyond a fold no solution is near and the line search stalls at the
# remains of the vanished one, so a stalled or unconverged point is reached along the curve instead: arclength from the
# last solution until s first meets the wanted value. That crossing runs in the direction of the sweep, so it lies on a
# segment with an even number of folds behind it (see below), never on the branch between two folds.
#
# Stability (what is claimed). Let D(lambda) be the determinant of the model linearised about a solution for changes
# growing as e^(lambda t), lambda real. The model is real in time, so D is real; D(0) is det J up to a factor of fixed
# sign; for lambda -> infinity its sign does not depend on the solution (the linear response dominates as long as the
# nonlinear change of eps stays below eps). If sign D(0) differs from that of a stable solution, D has an odd number of
# real roots lambda > 0: at least one change grows and the solution is unstable. sign det J flips at every simple fold
# (det J = ds/dl times the determinant of the bordered matrix, which keeps its sign along the curve). Hence: an odd
# number of folds since a stable start = unstable ('behind_fold'). This holds for the true dynamics (dispersion, ring-up
# and carrier delay included), not only for the fixed-point map G_J, whose eigenvalues are no growth rates. NOT
# detected: instabilities that oscillate while they grow (Hopf: self-pulsing, modulation sidebands), modes of
# frequencies that are no channel, and a branch point (e.g. symmetry breaking) passed between folds, which flips det J
# without a fold.
# Points with an even number of folds are therefore reported as 'no fold instability', never as stable.
import math
from dataclasses import dataclass, field

import numpy as np

from ..em.fdfd_monitors import HarmonicFluxMonitor, HarmonicProbe
from ..em.fdfd_ports import HarmonicModeMonitor
from ..em.placement import line_mirror_factor
from .iteration import (GMRES_SINGLE_MIN_TOLERANCE, CascadeRecord, ChannelMap, _real_dot, _real_view, _relative_change,
                        _scale_blocks, block_norms, block_weights, real_gmres, solve_newton_krylov)

SWEEP_NEEDS = ("needs coupling_mode 'pump_depleted' and iteration_method 'newton': undepleted has one solution per "
               'power, and picard has no Jacobian to pass a fold with')
SWEEP_METHODS = ('listed', 'arclength')
SNAPSHOT_CHOICES = ('last', 'every_point')
# store vectors of a run besides the Newton-Krylov ones (memory estimate): the last solution, the last point's copy, g0,
# the tangent, its scaled row, the next tangent, the change, the landing start, one work vector
SWEEP_BUFFERS = 9
MAX_CORRECTIONS = 8          # Newton corrections of one arclength step before it is halved
MIN_TANGENT_COSINE = 0.8     # smallest cosine between the tangents of neighbouring points
MIN_STEP_FRACTION = 1e-4     # smallest arclength step / max_step
_CORRECTOR_FORCING = 0.1     # GMRES tolerance of a correction: this x the residual, at most this
_TANGENT_TOLERANCE = 1e-5    # GMRES tolerance of the tangent
_TANGENT_ACCEPT = 1e-2       # a tangent whose GMRES stopped above this is not used
_STEP_GROWTH, _STEP_SHRINK = 1.5, 0.7
_STALL_WINDOW = 6            # listed powers: Newton is given up when the best residual did not halve over these steps
_STALL_START = 10            # ... after at least this many


@dataclass(eq=False)
class PowerSweep:
    """Settings and records of one power sweep. channel = the swept channel's name; method 'listed' (powers in solve
    order) or 'arclength' (from powers[0] to powers[-1]); powers = factors on the power of the channel's sources as
    drawn (amplitude factor sqrt); max_step = largest relative change of the fields or the source amplitude per
    arclength step; max_points = arclength points at most (listed: steps at most of one passage around a fold);
    snapshots 'last' | 'every_point' (study). After a run: points (dicts of _SweepRun._add_point), fold_powers,
    warnings, end (why an arclength run stopped)."""
    channel: str
    powers: tuple
    method: str = 'listed'
    max_step: float = 0.2
    max_points: int = 200
    snapshots: str = 'last'
    points: list = field(default_factory=list, init=False)
    fold_powers: list = field(default_factory=list, init=False)
    warnings: list = field(default_factory=list, init=False)
    end: str = field(default='', init=False)
    source_scale: object = field(default=None, init=False)   # SourceScale, kept over the runs

    def __post_init__(self):
        if self.method not in SWEEP_METHODS:
            raise ValueError(f"power sweep: method must be one of {', '.join(SWEEP_METHODS)}, got {self.method!r}")
        if self.snapshots not in SNAPSHOT_CHOICES:
            raise ValueError(f"power sweep: snapshots must be one of {', '.join(SNAPSHOT_CHOICES)}, got "
                             f'{self.snapshots!r}')
        self.powers = tuple(float(value) for value in self.powers)
        problem = power_list_issue(self.powers)
        if problem:
            raise ValueError(f'power sweep: {problem}')
        if not (math.isfinite(self.max_step) and 0.0 < self.max_step <= 1.0):
            raise ValueError(f'power sweep: max_step must be in (0, 1], got {self.max_step!r}')
        if int(self.max_points) != self.max_points or self.max_points < 2:
            raise ValueError(f'power sweep: max_points must be an integer >= 2, got {self.max_points!r}')
        self.source_scale = SourceScale()

    def clear(self):
        """Drop the records of the last run."""
        self.points, self.fold_powers, self.warnings, self.end = [], [], [], ''

    def point_text(self, point) -> str:
        """One log line of a point."""
        text = f"power {point['power']:.6g} (point {point['number']})"
        if not point['converged']:
            return f'{text}: not reached (NaN)'
        text += (f": residual {point['residual']:.1e}, {point['newton_steps']} Newton step(s), "
                 f"{point['channel_solves']} channel solves")
        if math.isfinite(point['field_change']):
            text += f", fields changed by {point['field_change']:.2g}"
        if point['jumped']:
            text += '; jumped to another branch past a fold'
        if point['behind_fold']:
            text += '; behind a fold: unstable'
        return text

    def summary(self) -> dict:
        """JSON-able record of the run (summary.json nonlinear_solve.<physics>.power_sweep)."""
        return {'channel': self.channel, 'method': self.method, 'end': self.end,
                'power': [point['power'] for point in self.points],
                'converged': [point['converged'] for point in self.points],
                'jumped': [point['jumped'] for point in self.points],
                'behind_fold': [point['behind_fold'] for point in self.points],
                'fold_powers': list(self.fold_powers), 'warnings': list(self.warnings)}


def power_list_issue(powers):
    """Why a power list cannot be swept (at least two finite factors > 0, neighbours differ), None when it can."""
    if len(powers) < 2:
        return f'needs at least two powers, got {len(powers)}'
    if not all(math.isfinite(value) and value > 0.0 for value in powers):
        return f'the powers must be finite and > 0, got {list(powers)}'
    if any(first == second for first, second in zip(powers, powers[1:])):
        return 'neighbouring powers must differ'
    return None


def up_and_down(powers) -> tuple:
    """The powers followed by the same ones backwards (the last one once)."""
    powers = tuple(powers)
    return powers + powers[-2::-1]


def scaled_arguments(source, values, factor):
    """set_amplitude arguments `values` of an FDFD phasor source (its amplitude_params order) at `factor` times the
    amplitude: a 'power' takes the square, a 'phase' stays."""
    return tuple(value if name == 'phase' else value * (factor * factor if name == 'power' else factor)
                 for name, value in zip(source.amplitude_params, values))


class SourceScale:
    """The amplitude factor s on the linear sources of one channel, set in place (set_amplitude), so that every reader
    of a source (mode fractions, face currents, tables) sees the amplitude of the shown solution. A run leaves the
    sources at its last power; the amplitudes as drawn are kept here for the next run. Whoever sets a new amplitude in
    between calls forget(source) (NonlinearHarmonicPhysics.source_amplitude_setter), so that it counts as drawn: a bare
    set_amplitude to the very values the last power left is taken for the scaled source."""

    def __init__(self):
        self._drawn = {}      # id(source) -> (source, drawn values, applied values)
        self._sources = ()
        self.factor = None

    def begin(self, sources, channel_name):
        """Take the channel's linear sources and their amplitudes as drawn; ValueError for a source without in-place
        amplitude or when every amplitude is 0."""
        self._sources = tuple(sources)
        kept, self._drawn, self.factor = self._drawn, {}, None
        for source in self._sources:
            names = getattr(source, 'amplitude_params', None)
            if names is None or not hasattr(source, 'set_amplitude'):
                raise ValueError(f'power sweep: a {type(source).__name__} on channel {channel_name} cannot be scaled '
                                 '(no set_amplitude)')
            current = tuple(float(getattr(source, name)) for name in names)
            entry = kept.get(id(source))
            drawn = entry[1] if entry is not None and entry[2] == current else current
            self._drawn[id(source)] = (source, drawn, current)
        if not any(value != 0.0 for source, drawn, _ in self._drawn.values()
                   for name, value in zip(source.amplitude_params, drawn) if name != 'phase'):
            raise ValueError(f'power sweep: channel {channel_name} has no source with a non-zero amplitude to scale')

    def forget(self, source):
        """The source's present amplitude counts as drawn (it was set anew)."""
        self._drawn.pop(id(source), None)

    def set(self, factor):
        """Every source at `factor` times its drawn amplitude."""
        if factor == self.factor:
            return
        for key, (source, drawn, _) in list(self._drawn.items()):
            source.set_amplitude(*scaled_arguments(source, drawn, factor))
            applied = tuple(float(getattr(source, name)) for name in source.amplitude_params)
            self._drawn[key] = (source, drawn, applied)
        self.factor = factor


class _Stalled(Exception):
    """A listed point whose Newton iteration makes no progress (raised out of its after_sweep hook)."""


def fold_amplitude(start, start_slope, end, end_slope, length):
    """s at the extremum of the cubic Hermite interpolant of s(l) over one step of `length` (slopes ds/dl of opposite
    signs at its ends), None without a sign change."""
    if not start_slope * end_slope < 0.0:
        return None
    first, last, rise = length * start_slope, length * end_slope, end - start
    square, cube = 3.0 * rise - 2.0 * first - last, first + last - 2.0 * rise
    # s'(q) = first + 2 square q + 3 cube q^2 has exactly one root in (0, 1): opposite signs at the ends
    if abs(3.0 * cube) <= 1e-14 * (abs(square) + abs(first)):
        roots = [-first / (2.0 * square)]
    else:
        root = math.sqrt(max(square * square - 3.0 * cube * first, 0.0))
        pivot = -(square + math.copysign(root, square))
        roots = [pivot / (3.0 * cube)] + ([first / pivot] if pivot != 0.0 else [])
    position = min(roots, key=lambda value: abs(value - 0.5))
    position = min(max(position, 0.0), 1.0)
    return start + position * (first + position * (square + position * cube))


class _SweepRun:
    """One run of a PowerSweep on a NonlinearHarmonicPhysics (header)."""

    def __init__(self, solver, sweep, order, nonlinear_types, before_channel, after_sweep, after_point):
        self.solver = solver
        self.sweep = sweep
        self.order = order
        self.nonlinear_types = nonlinear_types
        self.after_sweep = after_sweep
        self.after_point = after_point
        self.settings = solver.iteration_settings
        self.store = solver.store
        self.swept = solver.channel_index(sweep.channel)
        self.map = ChannelMap(solver.channel_physics, solver.channels, order, solver.store, solver.linearization,
                              before_channel)
        self.linear_sources = [source for source in solver.channel_physics[self.swept].sources
                               if not isinstance(source, nonlinear_types)]
        self.scale = sweep.source_scale
        self.products = 0         # Jacobian products (all points)
        self.newton_steps = 0
        self.backtracks = 0
        self.newton_solves = 0    # channel solves inside solve_newton_krylov (its own ChannelMap)
        self.folds = 0            # folds passed since the start
        self.x = None             # the last solution (store layout) and its amplitude factor
        self.s = None
        self._response = None     # g0
        self._recorded = (0, 0, 0)   # (newton steps, channel solves, products) at the last point

    # ---- channel solves ----
    @property
    def channel_solves(self):
        return self.map.solves + self.newton_solves

    def _unit_response(self):
        """g0 = the swept channel's field of its linear sources alone at s = 1 (store layout), solved once."""
        if self._response is None:
            factor = self.scale.factor
            response = self.store.xp.zeros_like(self.store.vector())
            self.scale.set(1.0)
            try:
                self.map.solve_sources(self.swept, self.linear_sources, response)
            finally:
                self.scale.set(factor)
            self._response = response
        return self._response

    def _evaluate(self, x, s, values):
        """(G_J(x, s) - x, residual max_k |G_k - x_k| / |G_k|); values takes G_J; the store holds x."""
        self.scale.set(s)
        self.map.evaluate(x, values)
        update = values - x
        norms, changes = block_norms((values, update), self.store.blocks)
        return update, _relative_change(norms, changes)

    def _finish(self, x, s):
        """Channel solutions, store and monitors of the solution (x, s): one more evaluation, which the store takes;
        x becomes it -> its residual."""
        values = self.store.xp.empty_like(x)
        _, residual = self._evaluate(x, s, values)
        for index in self.order:
            self.store.capture(index, self.solver.channel_physics[index])
        self.store.xp.copyto(x, values)
        for physics in self.solver.channel_physics:
            physics.record_monitors()
        return residual

    # ---- arclength ----
    def _solve_bordered(self, right, right_scalar, row, slope, weights, s_scale, tolerance):
        """(dx, ds, reached residual) of the bordered system (header) at the stored x: right = its field part or None
        (0), row = t^T in the variables scaled by the channel weights (None: 0), slope = sigma in the metric per unit
        ds. GMRES unknowns: (weights x dx, ds / s_scale), the last entry real."""
        store, blocks, xp = self.store, self.store.blocks, self.store.xp
        response = self._unit_response()
        inverse = [1.0 / weight for weight in weights]
        row_view = None if row is None else _real_view(row)

        def apply(vector):
            step = _scale_blocks(vector[:-1].copy(), blocks, inverse)
            result = xp.empty_like(vector)
            product = self.map.jacobian_product(step)
            del step
            product -= (s_scale * vector[-1:].real) * response
            result[:-1] = _scale_blocks(product, blocks, weights)
            result[-1:] = (slope * s_scale) * vector[-1:].real
            if row_view is not None:
                result[-1] += row_view @ _real_view(vector[:-1])
            return result

        rhs = xp.zeros(store.size + 1, dtype=xp.complex128)
        if right is not None:
            rhs[:-1] = right
            _scale_blocks(rhs[:-1], blocks, weights)
        rhs[-1] = right_scalar
        solution, products, relative = real_gmres(apply, rhs, max(tolerance, GMRES_SINGLE_MIN_TOLERANCE),
                                                  single_basis=True)
        self.products += products
        ds = float(solution[-1].real) * s_scale
        return _scale_blocks(solution[:-1], blocks, inverse), ds, relative

    def _correct(self, x, s, row, slope, weights, s_scale):
        """Newton corrections of the trial (x, s) on the plane row . dx + slope ds = 0 (row None, slope 1: s fixed) ->
        (x, s) with the residual at the tolerance and the store at x, None when they do not converge."""
        values = self.store.xp.empty_like(x)
        last, offset = math.inf, 0.0
        for iteration in range(1, MAX_CORRECTIONS + 2):
            if not s > 0.0:
                return None
            update, residual = self._evaluate(x, s, values)
            self.newton_steps += 1
            if self.after_sweep is not None:
                self.after_sweep(1, iteration, residual)
            if residual <= self.settings.tolerance:
                return x, s
            if (iteration > MAX_CORRECTIONS or not math.isfinite(residual)
                    or (iteration > 3 and residual > 0.5 * last)):
                return None
            last = residual
            dx, ds, _ = self._solve_bordered(update, -offset, row, slope, weights, s_scale,
                                             _CORRECTOR_FORCING * min(1.0, residual))
            if row is None:
                ds = 0.0
            else:   # the plane's residual left by the inexact solve
                offset += _real_dot(row, _scale_blocks(dx.copy(), self.store.blocks, weights)) + slope * ds
            x = x + dx
            s += ds
        return None

    def _tangent(self, row, slope, weights, metric, s_scale):
        """(t, ds/dl, cosine) of the solution curve at the stored solution: the unit tangent in the metric (metric =
        1 / |x|, s_scale), oriented along (row, slope), and its product with them; None when GMRES fails."""
        tangent, rate, relative = self._solve_bordered(None, 1.0, row, slope, weights, s_scale, _TANGENT_TOLERANCE)
        if not relative <= _TANGENT_ACCEPT:
            return None
        length = math.sqrt(metric ** 2 * max(_real_dot(tangent, tangent), 0.0) + (rate / s_scale) ** 2)
        if not (math.isfinite(length) and length > 0.0):
            return None
        tangent /= length
        return tangent, rate / length, 1.0 / length   # row . tangent + slope rate = 1 before the division

    def _trace(self, target, bound=None, on_point=None, max_points=200):
        """Follow the solution curve from (self.x, self.s) toward s = target, on_point(x, s, slope) per accepted point
        (None: only the last solution is kept), until s meets target or (bound) returns to it -> '' at the target, else
        the reason it ended elsewhere. self.x / self.s = the last solution; self.folds and fold_powers grow."""
        store = self.store
        max_step = self.sweep.max_step
        step, min_step = 0.5 * max_step, MIN_STEP_FRACTION * max_step
        heading = math.copysign(1.0, target - self.s)
        norms = block_norms((self.x,), store.blocks)[0]
        weights, metric, s_scale = block_weights(norms), 1.0 / math.sqrt(sum(size ** 2 for size in norms)), self.s
        store.write(self.x)
        # the first tangent has unit ds along the heading (a start away from a fold)
        start = self._tangent(None, heading / s_scale, weights, metric, s_scale)
        if start is None:
            return 'no tangent at the start (GMRES did not converge)'
        tangent, slope = start[:2]
        for _ in range(max_points):
            row = _scale_blocks(tangent * metric ** 2, store.blocks, [1.0 / weight for weight in weights])
            row_slope = slope / s_scale ** 2
            while True:   # one accepted step, halved until it is
                if step < min_step:
                    return (f'the arclength step fell below {min_step:.2g} at power {self.s ** 2:.6g} (a sharper '
                            'bend than the solve resolves, a branch point, or a tolerance too small to reach)')
                corrected = self._correct(self.x + step * tangent, self.s + step * slope, row, row_slope, weights,
                                          s_scale)
                turned = None if corrected is None else self._tangent(row, row_slope, weights, metric, s_scale)
                if turned is None or turned[2] < MIN_TANGENT_COSINE:
                    step *= 0.5
                    continue
                x, s = corrected
                next_tangent, next_slope, cosine = turned
                change = x - self.x
                chord = math.sqrt(metric ** 2 * _real_dot(change, change) + ((s - self.s) / s_scale) ** 2)
                fold = fold_amplitude(self.s, slope, s, next_slope, chord)
                ends = [end for end in (target, bound) if end is not None]
                crossed = [end for end in ends if s == end or (self.s - end) * (s - end) < 0.0]
                if fold is not None and not crossed and any((self.s - end) * (fold - end) < 0.0 for end in ends):
                    step *= 0.5   # the fold between the two points lies beyond an end: find the crossing before it
                    continue
                if crossed:
                    end = min(crossed, key=lambda value: abs(value - self.s))
                    start_x = self.x + ((end - self.s) / (s - self.s)) * change
                    del x
                    landed = self._correct(start_x, end, None, 1.0 / s_scale, weights, s_scale)
                    if landed is not None:   # between the two points (a hop over a near fold lies outside)
                        along = (metric ** 2 * _real_dot(landed[0] - self.x, change)
                                 + (end - self.s) * (s - self.s) / s_scale ** 2) / chord ** 2
                        landed = landed if -0.05 <= along <= 1.05 else None
                    del change
                    if landed is None:
                        step *= 0.5
                        continue
                    if fold is not None and (fold - end) * (self.s - end) > 0.0:   # passed before the crossing
                        self._note_fold(fold)
                    self.x, self.s = landed
                    if on_point is not None:
                        on_point(self.x, self.s, None)
                    return '' if end == target else f'the curve returned to the start power {end ** 2:.6g}'
                break
            del change
            if fold is not None:
                self._note_fold(fold)
            self.x, self.s = x, s
            if on_point is not None:
                on_point(self.x, self.s, next_slope)
            # the metric of the new point
            norms = block_norms((self.x,), store.blocks)[0]
            weights, metric, s_scale = block_weights(norms), 1.0 / math.sqrt(sum(size ** 2 for size in norms)), s
            length = math.sqrt(metric ** 2 * _real_dot(next_tangent, next_tangent) + (next_slope / s_scale) ** 2)
            tangent, slope = next_tangent / length, next_slope / length
            if cosine > 0.95:
                step = min(step * _STEP_GROWTH, max_step)
            elif cosine < 0.9:
                step *= _STEP_SHRINK
        return f'max_points = {max_points} reached at power {self.s ** 2:.6g}'

    def _note_fold(self, amplitude):
        self.folds += 1
        self.sweep.fold_powers.append(float(amplitude) ** 2)

    # ---- points ----
    def _add_point(self, power, fraction, residual=math.nan, converged=True, jumped=False, change=math.nan, slope=None,
                   last=False):
        steps, solves, products = (now - before for now, before in
                                   zip((self.newton_steps, self.channel_solves, self.products), self._recorded))
        self._recorded = (self.newton_steps, self.channel_solves, self.products)
        point = {'number': len(self.sweep.points) + 1, 'power': float(power), 'converged': bool(converged),
                 'jumped': bool(jumped), 'folds': self.folds, 'field_change': float(change),
                 'behind_fold': bool(self.folds % 2) if self.sweep.method == 'arclength' else None,
                 'slope': None if slope is None else float(slope), 'residual': float(residual),
                 'newton_steps': steps, 'channel_solves': solves, 'jacobian_products': products,
                 'fraction': float(min(max(fraction, 0.0), 1.0)), 'last': bool(last), 'scalars': {},
                 'monitors': {}}
        if converged:
            self.solver.cascade = self._cascade(steps, solves, products, residual, True)
            point['scalars'] = self.solver.scalars()
            point['monitors'] = monitor_values(self.solver)
        self.sweep.points.append(point)
        if self.after_point is not None:
            self.after_point(point)

    def _cascade(self, steps, solves, products, residual, converged):
        order = tuple(self.solver.channels[index].name for index in self.order)
        return CascadeRecord(mode='pump_depleted', order=order, channel_solves=solves, sweeps=steps,
                             converged=converged, residual=float(residual), tolerance=float(self.settings.tolerance),
                             continuation_steps=self.settings.continuation_steps, method='newton',
                             gmres_iterations=products, backtracks=self.backtracks)

    def _field_change(self, previous, x):
        """|x - previous| / |x| of all channels together."""
        (size,), (change,) = block_norms((x, x - previous), (slice(0, x.size),))
        return change / size if size > 0.0 else math.nan

    def _newton(self, s, settings, guard):
        """solve_newton_krylov at s from the stored fields (monitors recorded, the store at the solution) -> its
        CascadeRecord, None when it is given up (guard: stalled or not converged)."""
        self.scale.set(s)
        residuals = []

        def after_sweep(step, sweep, residual):
            self.newton_steps += 1
            if self.after_sweep is not None:
                self.after_sweep(step, sweep, residual)
            residuals.append(residual)
            if guard and residual > settings.tolerance and len(residuals) > _STALL_START and (
                    min(residuals[-_STALL_WINDOW:]) > 0.5 * min(residuals[:-_STALL_WINDOW])):
                raise _Stalled

        solves = 0

        def before_channel(channel):   # counted here: a stalled solve returns no record
            nonlocal solves
            if self.map.before_channel is not None:
                self.map.before_channel(channel)
            solves += 1

        try:
            record = solve_newton_krylov(self.solver.channel_physics, self.solver.channels, self.order, self.store,
                                         self.solver.linearization, settings, self.nonlinear_types, before_channel,
                                         after_sweep)
        except _Stalled:
            return None
        except RuntimeError:   # non-finite fields: the curve is followed instead (the first point has no guard)
            if not guard:
                raise
            return None
        finally:
            self.newton_solves += solves
        self.products += record.gmres_iterations
        self.backtracks += record.backtracks
        return record if record.converged or not guard else None

    def _first_point(self, fraction):
        """Newton from zero fields at the first power (continuation_steps ramps it up); RuntimeError unless it
        converges: there is no solution to continue from."""
        self.store.vector()
        self.store.clear()
        s = math.sqrt(self.sweep.powers[0])
        record = self._newton(s, self.settings, guard=False)
        if not record.converged:
            raise RuntimeError(f'power sweep: the first point (power {self.sweep.powers[0]:.6g}) did not converge '
                               f'(residual {record.residual:.2e} > tolerance {record.tolerance:.1e}); start at a lower '
                               'power, or set continuation_steps > 1 or more max_iterations')
        self.x, self.s = self.store.vector().copy(), s
        self._add_point(self.sweep.powers[0], fraction, residual=record.residual)

    def run(self):
        """Every point of the sweep -> CascadeRecord (counts of the whole run; converged = every point)."""
        self.sweep.clear()
        self.scale.begin(self.linear_sources, self.sweep.channel)
        try:
            if self.sweep.method == 'arclength':
                self._run_arclength()
            else:
                self._run_listed()
        except Exception as exc:
            # cancelled or failed between two points: show the last solution again, not an iterate
            if self.x is not None and not isinstance(exc, MemoryError):
                self.map.before_channel = None
                self._finish(self.x, self.s)
            raise
        points = self.sweep.points
        return self._cascade(self.newton_steps, self.channel_solves, self.products,
                             next(point['residual'] for point in reversed(points) if point['converged']),
                             all(point['converged'] for point in points) and self.sweep.end in ('', _REACHED))

    def _run_arclength(self):
        sweep = self.sweep
        first, last = (math.sqrt(sweep.powers[0]), math.sqrt(sweep.powers[-1]))
        self._first_point(0.0)
        reached = [0.0]
        previous = [self.x.copy()]

        def on_point(x, s, slope):
            residual = self._finish(x, s)
            change = self._field_change(previous[0], x)
            previous[0] = x.copy()
            reached[0] = max(reached[0], (s - first) / (last - first), (len(sweep.points) + 1) / sweep.max_points)
            power = {first: sweep.powers[0], last: sweep.powers[-1]}.get(s, s ** 2)
            self._add_point(power, reached[0], residual=residual, change=change, slope=slope,
                            last=slope is None)   # only the landing point ends a trace without a tangent

        reason = self._trace(last, bound=first, on_point=on_point, max_points=sweep.max_points - 1)
        sweep.end = reason or _REACHED
        if reason:
            sweep.warnings.append('arclength continuation ended before the stop power '
                                  f'{sweep.powers[-1]:.6g}: {reason}')
            self._finish(self.x, self.s)   # the channels hold a rejected trial

    def _run_listed(self):
        sweep = self.sweep
        count = len(sweep.powers)
        self._first_point(1.0 / count)
        settings = type(self.settings)(tolerance=self.settings.tolerance, max_iterations=self.settings.max_iterations,
                                       iteration_method='newton')   # no ramp: it would leave the branch
        shown = True   # the channel solutions are those of (self.x, self.s)
        for number, power in enumerate(sweep.powers[1:], start=2):
            s, last = math.sqrt(power), number == count
            self.store.write(self.x)
            record = self._newton(s, settings, guard=True)
            if record is not None:
                x = self.store.vector().copy()
                change = self._field_change(self.x, x)
                self.x, self.s, shown = x, s, True
                self._add_point(power, number / count, residual=record.residual, change=change, last=last)
                continue
            last_x, last_s, n_folds = self.x, self.s, self.folds
            reason = self._trace(s, max_points=sweep.max_points)
            if reason:   # this power was not reached: NaN, the sweep goes on from the last solution
                self.x, self.s, self.folds, shown = last_x, last_s, n_folds, False
                del sweep.fold_powers[n_folds:]
                sweep.warnings.append(f'power {power:.6g} was not reached (NaN): Newton from power {last_s ** 2:.6g} '
                                      f'did not converge and following the curve failed: {reason}')
                self._add_point(power, number / count, converged=False, last=last)
                continue
            residual = self._finish(self.x, self.s)
            shown = True
            self._add_point(power, number / count, residual=residual, jumped=self.folds > n_folds,
                            change=self._field_change(last_x, self.x), last=last)
        if not shown:
            self._finish(self.x, self.s)


_REACHED = 'reached the stop power'


def solve_power_sweep(solver, sweep, order, nonlinear_types, before_channel=None, after_sweep=None, after_point=None):
    """Run the PowerSweep on a NonlinearHarmonicPhysics (pump_depleted, newton): fills sweep.points / fold_powers /
    warnings / end and leaves the last solution in the channels, the store and the monitors -> CascadeRecord.
    before_channel(channel) before each channel solve (may raise to cancel; the finished points are kept),
    after_sweep(1, iteration, residual) per Newton step, after_point(point) per point."""
    return _SweepRun(solver, sweep, order, nonlinear_types, before_channel, after_sweep, after_point).run()


def monitor_values(solver) -> dict:
    """{(channel index, monitor index): {quantity: float}} of the last recorded solve: flux monitors 'flux' [W/m]
    (unfolded), mode monitors 'mode_power_positive' / '_negative' [W/m], probes 'field_abs' / 'field_phase' [rad]."""
    values = {}
    for channel_index, physics in enumerate(solver.channel_physics):
        for monitor_index, monitor in enumerate(physics.monitors):
            if type(monitor) not in (HarmonicFluxMonitor, HarmonicModeMonitor, HarmonicProbe):
                continue
            omegas, *recorded = monitor.recorded()
            position = int(np.flatnonzero(omegas == physics.omega)[0])
            if type(monitor) is HarmonicFluxMonitor:
                factor = line_mirror_factor(physics.domain, physics.boundary_config, monitor.normal, monitor.span)
                entry = {'flux': factor * float(recorded[0][position])}
            elif type(monitor) is HarmonicModeMonitor:
                entry = {f'mode_power_{direction}': abs(complex(amplitudes[position])) ** 2
                         for direction, amplitudes in zip(('positive', 'negative'), recorded)}
            else:
                phasor = complex(recorded[0][position])
                entry = {'field_abs': abs(phasor), 'field_phase': math.atan2(phasor.imag, phasor.real)}
            values[channel_index, monitor_index] = entry
    return values
