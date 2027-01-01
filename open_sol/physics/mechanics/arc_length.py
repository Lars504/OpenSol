"""Arc-length continuation of the equilibrium path r(u, lambda) = 0 of a structure under a load factor lambda, through
limit points (snap-through) and turning points of the displacement (snap-back): Crisfield's cylindrical arc-length
method on callables (PathProblem), with step control, located limit points, crossed branch points and the number of
unstable motions at every point. Knows no element, mesh or physics. Host numpy."""
# The equations. r(u, lambda) = f_ext - f_int = 0 is one equation short of fixing (u, lambda); the arc adds |Du|_W = Ds,
# Du the displacement since the last point, |a|_W^2 = sum w_i a_i^2 with the weights w of the problem. The load is not
# part of the length (Crisfield's psi = 0): Ds stays a plain displacement size, needs no scale between load and
# displacement and does not change with the size of the load. With the tangent K = -dr/du and the drive q =
# dr/dlambda, a Newton iteration from (u, lambda) solves
#   K d_r = r,  K d_t = q  (one factor),  Du_new = Du + d_r + x d_t,  a x^2 + 2 b x + c = 0,
#   a = <d_t, d_t>,  b = <Du + d_r, d_t>,  c = |Du + d_r|^2 - Ds^2,   lambda_new = lambda + x.
# Root: the one whose Du_new has the larger inner product with the present Du (the path goes on, it does not turn back
# on itself); equal ones (<d_t, Du> = 0): the smaller |x|. No real root: the arc does not meet the linearised path and
# the step is cut.
# Predictor: along the unit tangent t = s d_t / |d_t| of the last point, s = the sign of <Du of the last step, d_t>. It
# follows the direction of travel through limit points and does not turn round at branch points, as the sign of det K
# or of the current stiffness would. Slope of the path: dlambda/ds = s / |d_t|; it changes sign exactly at a limit
# point.
# Limit points: a change of the slope's sign between two points gives a cubic Hermite polynomial lambda(s) from both
# slopes; the state at its extremum is solved (same corrector, from the earlier point) until the rest lambda -
# lambda_limit = slope^2 / (2 dslope/ds) is below LIMIT_TOLERANCE of the load scale. The reported limit has that rest
# taken off, so its error is of higher order.
# Unstable motions: the negative eigenvalues of K, asked once per kept point. The count changes by one at a limit
# point; any other change is a crossed branch (bifurcation) point, reported as a warning: the path stays on its branch,
# which a real structure leaves there; an imperfection in the model turns the other branch into a path to follow.
# Steps: Ds grows or shrinks with sqrt(DESIRED_ITERATIONS / iterations used), at most to twice and at least to half, and
# keeps the predicted change of lambda below largest_load_step. A step is repeated with half the arc when the Newton
# iteration fails, lambda moved by more than LOAD_OVERSHOOT times that, the path direction turned by more than
# acos(MIN_COSINE), or the chord goes the other way than both end slopes (two limit points skipped).
# Jumps to a neighbouring branch: the curve from one point to the next has its chord over its length as the mean of its
# unit tangents. Where it turns steadily from t0 to t1, that mean lies within |t1 - t0| / 2 of (t0 + t1) / 2; a step
# that lands on another branch at the distance d adds d / Ds to it. So a step whose |Du / Ds - (t0 + t1) / 2| exceeds
# that by CHORD_SLACK is repeated with half the arc. And a step in which the number of unstable motions changes without
# a limit point to explain it is repeated until its arc is BRANCH_SHARE of the one at which that was first seen: a
# neighbouring branch (a small imperfection away) is then told from the path itself, and a change that stays is
# reported as a crossed branch point. Not guarded: a branch closer than about CHORD_SLACK Ds on which the count is the
# expected one (equal parts in series whose limit loads differ by next to nothing); closer than that times BRANCH_SHARE
# where the count tells. Then: a smaller largest_load_step.
# Return to an earlier point: where a step passes close to an earlier point k (load factor, then distance of the
# states, then the cubic between both ends), the equilibrium as far along the step as k is solved; if it is k, the path
# ends there. A path on one smooth curve can only come back to its start, in the same direction (a closed curve of
# equilibria); any other return tells of a jump or a crossed branch point before it.
# Not here: branch switching. An unsymmetric K (moments with a fixed axis on finite rotations) works; `negative` is then
# the problem's to define.
import math
from dataclasses import dataclass, field

import numpy as np

DESIRED_ITERATIONS = 4      # Newton iterations per step the arc length aims at
LARGEST_GROWTH = 2.0        # arc length / the last one
LOAD_OVERSHOOT = 1.5        # |change of lambda| of a step / largest_load_step before the step is cut
MIN_COSINE = 0.5            # between the path directions at both ends of a step (60 degrees)
LIMIT_TOLERANCE = 1e-6      # |lambda - its limit| / load scale of a located limit point
LIMIT_SOLVES = 4            # equilibria solved per limit point at most
ROUND_OFF = 1e-13           # residual / largest force that counts as zero
UPDATE_FLOOR = 1e-9         # Newton update / arc length that counts as converged (the error left is of its square)
STALLED_ITERATIONS = 5      # iterations without a smaller residual before a step counts as failed
CHORD_SLACK = 0.02          # of a step's chord from the mean of its end tangents / its arc, beyond their turning
BRANCH_SHARE = 1.0 / 16.0   # arc / the one at which an unexplained change of the unstable motions was first seen
NEAR_RETURN = 0.1           # distance of an earlier point from the cubic of a step / its arc that is looked into
SMALLEST_STEP = 1e-8        # arc length of a step / that of the path so far below which the path ends
SAME_STATE = 1e-3           # distance of two states / arc of the step that makes them one
LIMIT_KIND, LANDED_KIND = 'limit point', 'end of the load range'


class StepFailed(Exception):
    """The Newton iteration found no equilibrium; raised by a PathProblem too (a singular tangent, an element turned
    inside out): the step is repeated with half the arc length."""


class _BranchDoubt(StepFailed):
    """The number of unstable motions changes within a step that is still too long to tell why."""


class PathProblem:
    """What the continuation knows of a structure. Vectors are float64 (n,) over dofs of the problem's choice; held ones
    are allowed when they are 0 in every vector returned. Held ones that move with lambda may have their rate in the
    drive, which `solve` returns there: the arc then counts their motion."""

    weight = None   # (n,) >= 0: |a|_W^2 = sum weight a^2. Translations and rotations need one unit: a rotation theta
    #                 counts as the length r theta, r a radius of gyration of the section; with weights of the
    #                 translations that add up to 1 per direction, |a|_W is an rms displacement [m], whatever the mesh.

    def equilibrium(self, state, load_factor) -> tuple:
        """(r (n,), q = dr/dlambda (n,) at a fixed state, the `measure` of the largest forces that balance in r, by
        which its round-off is judged). StepFailed where the state has no forces."""
        raise NotImplementedError

    def factorize(self):
        """Factor of K = -dr/du at the (state, lambda) of the last `equilibrium` call: .solve(rhs) -> (n,), .negative()
        -> the number of negative eigenvalues of K, or None when unknown. StepFailed for a singular one."""
        raise NotImplementedError

    def measure(self, force) -> float:
        """Norm of a force vector; forces and moments need one unit (e.g. each over the root of its diagonal
        stiffness: an energy norm)."""
        raise NotImplementedError

    def advance(self, state, increment):
        """The state moved by a Newton update (n,). Finite rotations override it (compose rotations) and may keep any
        object as the state: the continuation only passes it on. The arc then measures the sum of the updates, which
        affects the step size, not the equilibrium."""
        return state + increment

    def difference(self, state, other) -> np.ndarray:
        """(n,) displacement from a state to another one close to it (arrays: other - state)."""
        return other - state


@dataclass(frozen=True)
class PathOptions:
    """load_min <= start < load_max: range of lambda; the path ends on the end it reaches. first_load_step: lambda of
    the first step; largest_load_step: per step. tolerance: residual / (drive x max(|lambda|, first_load_step)) in the
    problem's `measure`. locate_limits False: limit points are only interpolated between two points (a state with memory
    cannot return to an earlier point)."""
    load_max: float = 1.0
    load_min: float = -1.0
    start: float = 0.0
    first_load_step: float = 0.05
    largest_load_step: float = 0.1
    max_points: int = 100
    tolerance: float = 1e-6
    max_iterations: int = 20
    max_cuts: int = 10
    locate_limits: bool = True

    def __post_init__(self):
        if not (math.isfinite(self.load_min) and math.isfinite(self.load_max)
                and self.load_min <= self.start < self.load_max):
            raise ValueError(f'load path: the load factors need smallest <= {self.start:g} < largest, got '
                             f'{self.load_min:g} and {self.load_max:g}')
        if not 0.0 < self.first_load_step <= self.largest_load_step:
            raise ValueError('load path: need 0 < first load step <= largest load step, got '
                             f'{self.first_load_step:g} and {self.largest_load_step:g}')
        if self.max_points < 2 or self.max_iterations < 1 or self.max_cuts < 0 or not 0.0 < self.tolerance < 1.0:
            raise ValueError('load path: need max_points >= 2, max_iterations >= 1, max_cuts >= 0 and a tolerance in '
                             '(0, 1)')


@dataclass(eq=False)
class PathPoint:
    """One equilibrium: state, lambda, arc length from the start, slope dlambda/ds, unstable motions (None: unknown),
    Newton iterations, kind ('' | LIMIT_KIND | LANDED_KIND)."""
    state: object = field(repr=False)
    load_factor: float
    arc: float
    slope: float
    direction: np.ndarray | None = field(repr=False)   # unit tangent of u (only on the last point: memory)
    negative: int | None = None
    iterations: int = 0
    kind: str = ''


@dataclass(frozen=True)
class LimitPoint:
    """An extremum of lambda; maximum: the load can rise no further on this part of the path."""
    load_factor: float
    maximum: bool
    point: int | None     # index of its PathPoint, None when only interpolated


@dataclass(eq=False)
class EquilibriumPath:
    points: list
    limits: list
    ended: str              # why the path stops
    complete: bool          # False: it stopped because no further point was found
    warnings: list
    n_cuts: int
    n_iterations: int       # Newton iterations, those of failed steps included
    returned_to: int | None = None   # index of the earlier point at which the path ended, None otherwise


def _hermite(low, high, s) -> float:
    """lambda at the fraction s of the arc between two points (cubic, from both slopes)."""
    length = high.arc - low.arc
    return ((1.0 + 2.0 * s) * (1.0 - s) ** 2 * low.load_factor + s * (1.0 - s) ** 2 * length * low.slope
            + s * s * (3.0 - 2.0 * s) * high.load_factor - s * s * (1.0 - s) * length * high.slope)


def _explained(last, new) -> bool:
    """Whether the numbers of unstable motions of two neighbouring points fit the limit point between them, or none."""
    if last.negative is None or new.negative is None:
        return True
    return abs(new.negative - last.negative) == int(last.slope * new.slope < 0.0)


def _between(low, high, spans, s) -> np.ndarray:
    """Displacement at the fraction s of the arc between two points, whose displacements from the start of the step are
    `spans`."""
    length = high.arc - low.arc
    return ((1.0 + 2.0 * s) * (1.0 - s) ** 2 * spans[0] + s * (1.0 - s) ** 2 * length * low.direction
            + s * s * (3.0 - 2.0 * s) * spans[1] - s * s * (1.0 - s) * length * high.direction)


def _extremum(low, high) -> float:
    """Fraction of the arc between two points of slopes of unlike sign where _hermite has its extremum."""
    chord = (high.load_factor - low.load_factor) / (high.arc - low.arc)
    # its slope: low.slope + b s + a s^2
    a = 3.0 * (low.slope + high.slope - 2.0 * chord)
    b = 2.0 * (3.0 * chord - 2.0 * low.slope - high.slope)
    q = -0.5 * (b + math.copysign(math.sqrt(max(b * b - 4.0 * a * low.slope, 0.0)), b))
    roots = ((q / a) if a else math.inf, (low.slope / q) if q else math.inf)
    inside = [root for root in roots if 0.0 < root < 1.0]
    return inside[0] if inside else low.slope / (low.slope - high.slope)


class _Continuation:
    def __init__(self, problem, options, stop, progress):
        self.problem, self.options, self.stop, self.progress = problem, options, stop, progress
        self.weight = np.asarray(problem.weight, dtype=np.float64)
        self.points, self.limits, self.warnings = [], [], []
        self.n_cuts = self.n_iterations = 0
        self.returned_to = None
        self._doubt = None   # arc length at which an unexplained change of the unstable motions was first seen

    def _dot(self, a, b) -> float:
        return float(np.dot(self.weight * a, b))

    def _load_scale(self, load_factor) -> float:
        return max(abs(load_factor), self.options.first_load_step)

    # --- equilibria ---------------------------------------------------------------

    def _newton(self, base, guess, load_factor, radius) -> tuple:
        """(state, its displacement from the state `base`, lambda, drive, iterations) of an equilibrium: on the arc of
        `radius` about base, or (radius None) at the given lambda; from base moved by `guess`."""
        problem, options = self.problem, self.options
        state, increment, done = problem.advance(base, guess), guess.copy(), False
        smallest, stalled = math.inf, 0
        for iteration in range(options.max_iterations + 1):
            residual, drive, forces = problem.equilibrium(state, load_factor)
            if not np.all(np.isfinite(residual)):
                raise StepFailed('non-finite forces')
            error = problem.measure(residual)
            allowed = options.tolerance * problem.measure(drive) * self._load_scale(load_factor)
            if done or error <= max(allowed, ROUND_OFF * forces):
                return state, increment, load_factor, drive, iteration
            stalled = 0 if error < smallest else stalled + 1
            smallest = min(smallest, error)
            if stalled >= STALLED_ITERATIONS:
                break
            self.n_iterations += 1
            factor = problem.factorize()
            update = factor.solve(residual)
            if radius is not None:
                along = factor.solve(drive)
                change = self._root(increment, update, along, radius)
                update, load_factor = update + change * along, load_factor + change
            if not np.all(np.isfinite(update)):
                raise StepFailed('singular tangent')
            state, increment = problem.advance(state, update), increment + update
            done = self._dot(update, update) <= UPDATE_FLOOR ** 2 * self._dot(increment, increment)
        raise StepFailed(f'no equilibrium after {iteration} iterations')

    def _root(self, increment, update, along, radius) -> float:
        """Change of lambda that puts the corrected displacement on the arc (module header)."""
        trial = increment + update
        a, b = self._dot(along, along), self._dot(trial, along)
        c = self._dot(trial, trial) - radius ** 2
        discriminant = b * b - a * c
        if not (discriminant >= 0.0 and a > 0.0):
            raise StepFailed('the arc does not meet the linearised path')
        q = -(b + math.copysign(math.sqrt(discriminant), b))
        roots = q / a, (c / q if q != 0.0 else 0.0)
        ahead = self._dot(along, increment)
        if ahead == 0.0:
            return min(roots, key=abs)
        return max(roots) if ahead > 0.0 else min(roots)

    def _point(self, last, solved, kind='', radius=None) -> tuple:
        """(PathPoint of a _newton result, its displacement from the point `last`); last None: the start."""
        state, increment, load_factor, drive, iterations = solved
        factor = self.problem.factorize()
        along = factor.solve(drive)
        size = math.sqrt(self._dot(along, along))
        if not (math.isfinite(size) and size > 0.0):
            raise StepFailed('singular tangent')
        sign, arc = 1.0, 0.0
        if last is not None:
            sign = 1.0 if self._dot(increment, along) >= 0.0 else -1.0
            arc = last.arc + (math.sqrt(self._dot(increment, increment)) if radius is None else radius)
        return PathPoint(state, float(load_factor), arc, sign / size, sign / size * along, factor.negative(),
                         iterations, kind), increment

    # --- one step -------------------------------------------------------------------

    def _step(self, last, radius) -> tuple:
        """(new point, its displacement) one arc behind `last`; StepFailed when a test of the module header fails."""
        solved = self._newton(last.state, radius * last.direction, last.load_factor + radius * last.slope, radius)
        new, increment = self._point(last, solved, radius=radius)
        change = new.load_factor - last.load_factor
        if abs(change) > LOAD_OVERSHOOT * self.options.largest_load_step:
            raise StepFailed('the load factor changes by more than the largest load step')
        if self._dot(new.direction, last.direction) < MIN_COSINE:
            raise StepFailed('the path turns sharply')
        if change * last.slope < 0.0 and change * new.slope < 0.0:
            raise StepFailed('two limit points within one step')
        turning = new.direction - last.direction
        off = increment / radius - last.direction - 0.5 * turning
        if math.sqrt(self._dot(off, off)) > 0.5 * math.sqrt(self._dot(turning, turning)) + CHORD_SLACK:
            raise StepFailed('the step lands beside the path, on a neighbouring branch')
        if not _explained(last, new):
            if self._doubt is None:
                self._doubt, self._doubt_end = radius, last.arc + radius
            if radius > BRANCH_SHARE * self._doubt:
                raise _BranchDoubt('the number of unstable motions changes without a limit point')
        return new, increment

    def _return(self, last, new, increment):
        """(index of the earlier point that the step last -> new passes, the PathPoint solved there, its displacement
        from `last`), or None."""
        count, arc = len(self.points) - 1, new.arc - last.arc   # earlier points: those before `last`
        ends = [last.load_factor, new.load_factor]
        if last.slope * new.slope < 0.0:
            ends.append(_hermite(last, new, _extremum(last, new)))
        loads = np.fromiter((point.load_factor for point in self.points[:count]), np.float64, count)
        margin = NEAR_RETURN * (max(ends) - min(ends)) + LIMIT_TOLERANCE * self._load_scale(new.load_factor)
        found = []
        for index in np.flatnonzero((loads >= min(ends) - margin) & (loads <= max(ends) + margin)).tolist():
            offset = self.problem.difference(last.state, self.points[index].state)
            distance, left = math.sqrt(self._dot(offset, offset)), increment - offset
            if distance > (1.0 + SAME_STATE) * arc or self._dot(left, left) > ((1.0 + NEAR_RETURN) * arc) ** 2:
                continue
            guess = _between(last, new, (np.zeros_like(increment), increment), min(distance / arc, 1.0))
            off = guess - offset
            if self._dot(off, off) <= (NEAR_RETURN * arc) ** 2:
                found.append((distance, index, offset, guess))
        for distance, index, offset, guess in sorted(found, key=lambda entry: entry[:2]):
            if distance <= SAME_STATE * arc:   # `last` itself, which the step before came short of
                continue
            try:
                point, span = self._point(last, self._newton(last.state, guess, float(loads[index]), distance),
                                          radius=distance)
            except StepFailed:
                continue
            off = span - offset
            if self._dot(off, off) <= (SAME_STATE * arc) ** 2:
                return index, point, span
        return None

    def _note_return(self, index, point):
        """End the path at the earlier point `index`, which `point` is again."""
        earlier = self.points[index]
        onward = self.problem.difference(earlier.state, self.points[index + 1].state)
        same = self._dot(onward, point.direction) > 0.0
        self.returned_to = index
        where = f'point {index + 1} (load factor {earlier.load_factor:.6g})'
        if same and index == 0:
            text = ': the path is a closed curve of equilibria, which never reaches the end of the load range'
        elif same:
            text = (' and would go round a closed loop from there. One curve of equilibria can only come back to its '
                    'start, so the path has changed to another branch, at a branch point or in a step between two '
                    'branches that lie close together')
        else:
            text = (' in the opposite direction and would run back from there. It has passed from one branch of '
                    'equilibria to another before, at a branch point or in a step between two branches that lie close '
                    'together')
        self.warnings.append(f'the path returned to {where}{text}' + ('' if same and index == 0 else (
            '. Reduce the largest load step, or make nearly equal parts differ a little more')))
        return f'the path returned to {where}'

    def _limit(self, last, new, increment) -> tuple:
        """(limiting lambda, the PathPoint solved there or None) between two points of slopes of unlike sign."""
        low, high, spans = last, new, [np.zeros_like(increment), increment]
        best = None
        for _ in range(LIMIT_SOLVES if self.options.locate_limits else 1):
            fraction = _extremum(low, high)
            expected = _hermite(low, high, fraction)
            if best is None:
                estimate = expected
            if not self.options.locate_limits:
                break
            radius = low.arc + fraction * (high.arc - low.arc) - last.arc
            try:
                point, span = self._point(last, self._newton(last.state, _between(low, high, spans, fraction),
                                                             expected, radius), LIMIT_KIND, radius)
            except StepFailed:
                self.n_cuts += 1
                break
            best = point
            near = high if high.arc - point.arc <= point.arc - low.arc else low
            curvature = (near.slope - point.slope) / (near.arc - point.arc)
            rest = 0.5 * point.slope ** 2 / curvature if curvature else 0.0
            estimate = point.load_factor - rest
            if abs(rest) <= LIMIT_TOLERANCE * self._load_scale(estimate):
                break
            if point.slope * low.slope > 0.0:
                low, spans[0] = point, span
            else:
                high, spans[1] = point, span
        if best is None and self.options.locate_limits:
            self.warnings.append(f'the limit point near load factor {estimate:.6g} is only interpolated between two '
                                 'points: no equilibrium converged there')
        return float(estimate), best

    def _land(self, last, new, increment, target, low, high) -> PathPoint:
        """The equilibrium at lambda = target, which the path crosses between the fractions low and high of the step;
        `new` with a warning when none converges there (close to a limit point a given load has no single state)."""
        rising = _hermite(last, new, high) > _hermite(last, new, low)
        for _ in range(50):
            middle = 0.5 * (low + high)
            low, high = ((middle, high) if (_hermite(last, new, middle) < target) == rising else (low, middle))
        guess = _between(last, new, (np.zeros_like(increment), increment), 0.5 * (low + high))
        try:
            point, _ = self._point(last, self._newton(last.state, guess, target, None), LANDED_KIND)
            if self._dot(point.direction, last.direction) >= MIN_COSINE:
                return point
        except StepFailed:
            pass
        self.warnings.append(f'no equilibrium converged exactly at load factor {target:.6g}, the end of the range '
                             f'(close to a limit point): the path ends at {new.load_factor:.6g} instead')
        return new

    def _keep(self, point):
        self.points.append(point)
        if self.progress is not None:
            self.progress(point)

    def _note_branch(self, last, new):
        """Warn of a change in the number of unstable motions that a limit point between does not explain."""
        if _explained(last, new):
            return
        turned = last.slope * new.slope < 0.0
        self.warnings.append(
            f'a branch (bifurcation) point lies between the load factors {last.load_factor:.6g} and '
            f'{new.load_factor:.6g}: {last.negative} -> {new.negative} unstable motion(s)'
            + (' at a limit point' if turned else '') + '. The path stays on its branch, which a real structure '
            'leaves there: add a small imperfection (a load or a shape that breaks the symmetry) to follow the other')

    # --- the path ---------------------------------------------------------------------

    def run(self, state) -> EquilibriumPath:
        options = self.options
        _, drive, _ = self.problem.equilibrium(state, options.start)
        if not self.problem.measure(drive) > 0.0:
            raise ValueError('load path: the scaled load does nothing (zero, or on held motions only)')
        try:
            last, _ = self._point(None, (state, None, options.start, drive, 0))
        except StepFailed as exc:
            raise ValueError(f'load path: {exc} at the start: the unscaled loads alone are critical') from None
        self._keep(last)
        radius, cuts = options.first_load_step / last.slope, 0
        ended, complete = '', True
        while not ended:
            if len(self.points) >= options.max_points:
                ended = f'{options.max_points} points computed'
                break
            radius = min(radius, options.largest_load_step / abs(last.slope))
            try:
                new, increment = self._step(last, radius)
            except _BranchDoubt:   # not counted among the halvings: a few at most (BRANCH_SHARE)
                self.n_cuts += 1
                radius *= 0.5
                continue
            except StepFailed as exc:
                self.n_cuts += 1
                cuts += 1
                radius *= 0.5
                if cuts > options.max_cuts:
                    ended, complete = f'no further point after {options.max_cuts} halvings of the step ({exc})', False
                elif radius < SMALLEST_STEP * last.arc:
                    ended, complete = f'the steps shrink to nothing before a state the path cannot pass ({exc})', False
                continue
            cuts = 0
            if self._doubt is not None and (not _explained(last, new) or new.arc > self._doubt_end):
                self._doubt = None
            radius *= min(max(math.sqrt(DESIRED_ITERATIONS / max(new.iterations, 1)), 0.5), LARGEST_GROWTH)
            if self._doubt is not None:
                radius = min(radius, BRANCH_SHARE * self._doubt)
            earlier = self._return(last, new, increment)
            if earlier is not None:
                index, new, increment = earlier
            crossed, new = self._pass(last, new, increment)
            self._note_branch(last, new)
            self._keep(new)
            if earlier is not None:
                ended = self._note_return(index, new)
            elif crossed:
                ended = f'load factor {new.load_factor:.6g} reached'
            elif self.stop is not None:
                ended = self.stop(new) or ''
            last.direction, last = None, new
        if not complete:
            text = (f'the path ends at load factor {last.load_factor:.6g}: {ended}. Reduce the largest load step, or '
                    'refine the mesh where the structure folds')
            if len(self.points) < 2:
                raise ValueError(f'load path: {text}')
            self.warnings.append(text)
        return EquilibriumPath(self.points, self.limits, ended, complete, self.warnings, self.n_cuts,
                               self.n_iterations, self.returned_to)

    def _pass(self, last, new, increment) -> tuple:
        """(whether the load range ends within this step, the step's last point): a limit point between is kept, and a
        point beyond the range moved back to its end."""
        ends = self.options.load_min, self.options.load_max
        first = 0.0
        if last.slope * new.slope < 0.0:
            limit, point = self._limit(last, new, increment)
            split, maximum = _extremum(last, new), last.slope > 0.0
            if not ends[0] <= limit <= ends[1]:   # the range ends on the way to it
                return True, self._land(last, new, increment, ends[int(maximum)], 0.0, split)
            fits = point is not None and len(self.points) < self.options.max_points - 1
            self.limits.append(LimitPoint(limit, maximum, len(self.points) if fits else None))
            if fits:
                point.direction = None
                self._keep(point)
            first = split
        if ends[0] <= new.load_factor <= ends[1]:
            return new.load_factor in ends, new
        return True, self._land(last, new, increment, ends[int(new.load_factor > ends[1])], first, 1.0)


def follow_path(problem, state, options, stop=None, progress=None) -> EquilibriumPath:
    """The EquilibriumPath of a PathProblem from `state`, an equilibrium at options.start, towards rising lambda.
    stop(PathPoint) -> a sentence that ends the path there, or None. progress(PathPoint): called for every kept point in
    path order before the next step starts (report, cancel by raising; with locate_limits False also the place to accept
    the history of a material with memory). ValueError when not even one further point is found."""
    return _Continuation(problem, options, stop, progress).run(state)
