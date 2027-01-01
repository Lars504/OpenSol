"""Solve a driven frequency-domain physics at a peak of its own objective near the nominal wavelength: what a laser
tuned to the finished device sees (robust optimization with retune 'resonance', model.study_optimization)."""
# J(rho) = J(rho, omega*(rho)) with omega* a local maximum of J over omega. There dJ/d omega = 0, so dJ/d rho is the
# plain gradient at omega* (envelope theorem): one adjoint solve at the peak, no derivative of the peak itself. An
# omega off by d gives a gradient error of first order in d / linewidth times the shift of the peak, so PEAK_TOLERANCE
# is tight. At an edge of the window omega is fixed and the plain gradient is that at a fixed wavelength.
# Survey (the first design, and a design whose peak was lost): a model of J over the whole window from a few solves.
# Every driven field is u(omega) = sum_j r_j / (omega - p_j) + a smooth part, the same poles p_j in every cell, so
# from solves u_j at omega_j the interpolant u = sum_j w_j u_j, w_j = q_j / (omega - omega_j) / sum_k q_k / (omega -
# omega_k), has the right poles when q minimises |sum_j q_j u_j| (minimal rational interpolation; |.| from a random
# sketch of the field, so no field is kept). An objective is a quadratic form, hence J = sum_ij conj(w_i) w_j B_ij
# with B_ij = (dJ/du at omega_i) u_j, each channel with its own q. The next solve goes where the newest solve changed
# the model most (the poles' places among the points looked at, so a sharp resonance is seen before it is solved), and
# the survey ends when two solves in a row, the second in the widest gap, changed it by less than SURVEY_TOLERANCE.
# Climb (_Climb): trial solves beside the start, then steps to the maximum of the polynomial through 1 / J (a parabola
# for a Lorentzian) of the nearest solves, at most half a linewidth at a time; it ends only with a lower J solved on
# either side, so its result is a local maximum of the solved J and not of a model.
# Choice: the first design takes the highest peak of the window, unless J is larger at the nominal omega; later ones
# follow theirs, so that J stays continuous: the climb from the last omega must end in the same field pattern
# (_likeness). Else a survey looks for that pattern, and without it takes the highest peak and says that it jumped.
import math
from dataclasses import dataclass, field

import numpy as np

from ...core.backend import to_host
from ...core.constants import C0
from .adjoint import is_objective

SURVEY_SOLVES = 24           # at most, of one survey
SURVEY_TOLERANCE = 0.02      # of the largest J: change of the model by a solve
_SURVEY_START = 5            # evenly spaced solves before the model chooses
SKETCH_SIZE = 128            # random sums of a field that stand for it in the survey
_SCAN_POINTS = 801           # omega of the model over the window, beside those around its poles
_POLE_POINTS = np.array([-3.0, -1.5, -0.8, -0.4, 0.0, 0.4, 0.8, 1.5, 3.0])   # half linewidths
_TRIAL_SPACING = 0.002       # of the linewidth: trial solves beside a place; their parabola misses the maximum of an
                             # uneven peak by about its square, which PEAK_TOLERANCE needs this small
_LONGEST_STEP = 0.5          # linewidths per step of a climb; solves farther away tell it nothing
_SEPARATION = 5e-4           # linewidths: solves closer than this differ in J by little more than round-off
_WIDTH_REACH = 0.1           # linewidths: a fit to farther solves does not tell the width of the peak
_FIT_POINTS = 5              # solves of one polynomial
PEAK_TOLERANCE = 3e-8        # of the linewidth: a climb ends when its next step is shorter
CLIMB_SOLVES = 16            # at most, of one climb
_FLAT = 1e-12                # relative second difference of J below which it has no curvature
FOLLOW_SOLVES = 8            # at most, until the model of a few solves near the last peak predicts where it went
_FOLLOW_STEP = 0.3           # linewidths: the second of them from the first
_FOLLOW_NEAR = 0.05          # linewidths: a prediction this close to a solve is climbed
_SAME_FIELD = 0.95           # overlap of the field patterns of two designs above which their peaks are the same one


@dataclass(frozen=True)
class ResonancePeak:
    """Where a tuned solve ended: omega [rad/s], full linewidth [rad/s] of the peak of J, the solves it took; at_edge:
    no peak of J inside the window above J at the nominal omega, this is the end with the larger J; converged False:
    neither that nor a maximum with lower J solved on both sides and met within PEAK_TOLERANCE; objective: J; peaks:
    ((omega, J), ...) of every peak a survey of this design saw, highest first, () without a survey; survey_error:
    change of its model by the last solve, as a share of the largest J; jumped_from: omega of the peak of the design
    before when this is another one."""
    omega: float
    linewidth: float
    solves: int
    at_edge: bool = False
    converged: bool = True
    objective: float = math.nan
    peaks: tuple = ()
    survey_error: float = 0.0
    jumped_from: float | None = None
    pattern: object = field(default=None, repr=False, compare=False)   # sketches of the fields (one row per channel)

    @property
    def wavelength(self) -> float:
        return 2.0 * math.pi * C0 / self.omega

    def warning(self) -> str:
        """What is wrong with this result as a tuned solve, '' for a verified peak."""
        if self.at_edge:
            return ('no wavelength inside retune_range has a peak of J above J at the nominal one: solved at the end '
                    f'{1e9 * self.wavelength:.7g} nm of the range, where J is largest. The gradient is that at this '
                    'fixed wavelength, not that of a tuned laser')
        if not self.converged:
            return (f'the search for the peak of J did not settle: solved at the best wavelength it met, '
                    f'{1e9 * self.wavelength:.7g} nm. The gradient is that at this fixed wavelength, not that of a '
                    'tuned laser')
        return ''

    def choice(self) -> str:
        """Which peak a survey took among which, '' without one."""
        if not self.peaks:
            return ''
        others = ', '.join(f'{2e9 * math.pi * C0 / omega:.6g} nm (J {value:.4g})' for omega, value in self.peaks[:6])
        text = f'solved at {1e9 * self.wavelength:.7g} nm (J {self.objective:.5g}); peaks of J in the range: {others}'
        if self.jumped_from is not None:
            text = (f'the peak at {2e9 * math.pi * C0 / self.jumped_from:.7g} nm of the design before is gone or out '
                    f"of reach, J jumps to {'the end of the range' if self.at_edge else 'another one'}: {text}")
        if self.survey_error > SURVEY_TOLERANCE:
            text += (f'; {SURVEY_SOLVES} solves did not settle the search of the range (J still changed by '
                     f'{100.0 * self.survey_error:.2g} %), so a higher peak may have been missed')
        return text


def driven_solves(designs, scenarios) -> float:
    """Solves that tune `designs` designs, of `scenarios` independent first ones (run-time estimates): a survey for each
    of these and a climb for every design, both guessed at half of their largest number."""
    return 0.5 * (CLIMB_SOLVES * designs + SURVEY_SOLVES * scenarios)


def omega_window(wavelength, half_range) -> tuple:
    """(lowest, nominal, highest) omega [rad/s] of wavelength -+ half_range [m]."""
    if not 0.0 < half_range < wavelength:
        raise ValueError(f'retune_range must lie between 0 and the wavelength {wavelength:g} m, got {half_range!r}')
    return tuple(2.0 * math.pi * C0 / value for value in (wavelength + half_range, wavelength, wavelength - half_range))


def has_objective(physics) -> bool:
    return any(is_objective(monitor) and monitor.weight != 0.0 for monitor in physics.monitors)


def objective_value(physics) -> float:
    """J of the objectives of an FDFDPhysics at its last solve, without a gradient."""
    return sum(monitor.weight * float(monitor.adjoint_terms(physics, physics.system)[0])
               for monitor in physics.monitors if is_objective(monitor))


class FieldReader:
    """What the survey keeps of a solve, per FDFDPhysics of `channels`: a sketch of its field and the values its
    objectives read, with the derivatives of J by them."""

    def __init__(self, channels):
        self._channels = channels
        physics = channels[0]
        self._xp = physics.domain.xp
        rng, count = np.random.default_rng(0), int(physics.solution.size)
        self._buckets = self._xp.asarray(rng.integers(0, SKETCH_SIZE, count))
        self._signs = self._xp.asarray(rng.choice((-1.0, 1.0), count))

    def pattern(self):
        """complex128 (channels, SKETCH_SIZE): signed random sums of each channel's field."""
        rows = []
        for physics in self._channels:
            signed = physics.solution.ravel() * self._signs
            parts = [self._xp.bincount(self._buckets, weights=part, minlength=SKETCH_SIZE)
                     for part in (signed.real, signed.imag)]
            rows.append(parts[0] + 1j * parts[1])
        return to_host(self._xp.stack(rows))

    def objective_rows(self):
        """[(J, derivatives (k,), values (k,))] per channel, arrays of the run backend, None without an objective."""
        found = []
        for physics in self._channels:
            value, slopes, values = 0.0, [], []
            for monitor in physics.monitors:
                if not is_objective(monitor) or monitor.weight == 0.0:
                    continue
                own, cells, faces = monitor.adjoint_terms(physics, physics.system)
                value += monitor.weight * float(own)
                if cells is not None:
                    slopes.append(monitor.weight * cells[1].ravel())
                    values.append(physics.solution[cells[0]].ravel())
                for index, where, slope in faces:
                    slopes.append(monitor.weight * slope.ravel())
                    values.append(physics.face_fields()[index][where].ravel())
            found.append((value, self._xp.concatenate(slopes), self._xp.concatenate(values)) if slopes else None)
        return found


class _Survey:
    """The rational model of J over the window (header) from the solves added so far; x = omega on [-1, 1]."""

    def __init__(self, solves, channels):
        window = solves.window
        self.solves, self.reader, self.error = solves, None, math.inf   # error: last change, share of the largest J
        self._channels = channels
        self._middle, self._half = 0.5 * (window[0] + window[-1]), 0.5 * (window[-1] - window[0])
        self._nodes, self._patterns, self._rows, self._forms, self._fitted = [], [], [], None, None

    def _solve(self, omega):
        """Solve at omega and add it to the model."""
        self.solves(omega)
        if self.reader is None:
            self.reader = FieldReader(self._channels)
        rows = self.reader.objective_rows()
        if self._forms is None:
            self._forms = [None if row is None else np.zeros((0, 0), dtype=np.complex128) for row in rows]
        self._nodes.append((self.solves.last - self._middle) / self._half)
        self._patterns.append(self.reader.pattern())
        self._rows.append(rows)
        count = len(self._nodes)
        for channel, form in enumerate(self._forms):
            if form is None:
                continue
            grown = np.zeros((count, count), dtype=np.complex128)
            grown[:-1, :-1] = form
            slope, value = self._rows[-1][channel][1:]
            stored = [solve[channel] for solve in self._rows]
            xp_row = [slope @ other[2] for other in stored] + [other[1] @ value for other in stored[:-1]]
            numbers = np.array([complex(number) for number in xp_row])
            grown[-1], grown[:-1, -1] = numbers[:count], numbers[count:]
            self._forms[channel] = grown

    def _fit(self):
        """(per channel the interpolation coefficients q, x of the poles) of the present solves."""
        nodes, coefficients, poles = np.array(self._nodes), [], []
        for channel in range(self._patterns[0].shape[0]):
            fields = np.stack([pattern[channel] for pattern in self._patterns], axis=1)
            size = np.linalg.norm(fields, axis=0).max()
            if size == 0.0:
                coefficients.append(None)
                continue
            q = np.linalg.svd(fields / size)[2][-1].conj()
            coefficients.append(q)
            if abs(q.sum()) > 1e-12 * np.abs(q).sum():   # roots of sum_j q_j / (x - x_j), and a 0 to leave out
                roots = np.linalg.eigvals(np.diag(nodes) - np.outer(np.ones(nodes.size), q * nodes) / q.sum())
                poles.append(roots)
        return coefficients, np.concatenate(poles) if poles else np.zeros(0, dtype=np.complex128)

    def _points(self, poles):
        """x to look at: an even grid, the solves and the surroundings of the poles."""
        near = poles[(np.abs(poles.real) <= 1.0) & (np.abs(poles.imag) > 1e-12)]
        around = (near.real[:, None] + np.abs(near.imag)[:, None] * _POLE_POINTS).ravel()
        every = np.concatenate([np.linspace(-1.0, 1.0, _SCAN_POINTS), self._nodes, around])
        return np.unique(every[np.abs(every) <= 1.0])

    def _weights(self, x, q):
        """(points, solves) interpolation weights."""
        distance = np.subtract.outer(x, np.array(self._nodes[:q.size]))
        hit = distance == 0.0
        distance[hit] = 1.0
        parts = q / distance
        on_node = hit.any(axis=1)
        parts[on_node] = hit[on_node]
        return parts / parts.sum(axis=1, keepdims=True)

    def _objective(self, x, coefficients):
        """J of the model at x (k,); coefficients of an earlier fit give the model of its solves."""
        total = np.zeros(x.size)
        for channel, form in enumerate(self._forms):
            if form is None or coefficients[channel] is None:
                continue
            count = coefficients[channel].size
            form, weights = form[:count, :count], self._weights(x, coefficients[channel])
            own = np.einsum('ki,ij,kj->k', weights.conj(), form, weights, optimize=True).real
            # an own objective that is no quadratic form: its excess over the form, averaged from the nearest solves
            excess = np.array([solve[channel][0] for solve in self._rows[:count]]) - form.diagonal().real
            if np.abs(excess).max() > 1e-9 * np.abs(form.diagonal()).max():
                shares = 1.0 / (np.subtract.outer(x, np.array(self._nodes[:count])) ** 2 + 1e-24)
                own = own + shares @ excess / shares.sum(axis=1)
            total += own
        return total

    def _pattern(self, x, coefficients):
        """Sketches (channels, SKETCH_SIZE) of the model's fields at one x."""
        rows = []
        for channel, q in enumerate(coefficients):
            stack = np.stack([pattern[channel] for pattern in self._patterns])
            rows.append(stack[0] if q is None else self._weights(np.array([x]), q)[0] @ stack)
        return np.stack(rows)

    def _omega(self, x):
        return self._middle + self._half * x

    def _widest_gap(self):
        nodes = np.sort(self._nodes)
        index = int(np.argmax(np.diff(nodes)))
        return 0.5 * (nodes[index] + nodes[index + 1])

    def _unsolved(self, x):
        """bool: x that are not a solve already (nor next to one within round-off)."""
        return np.abs(np.subtract.outer(x, np.array(self._nodes))).min(axis=1) > 1e-9

    def follow(self, previous):
        """(omega, full linewidth) where the peak of the design before went, the physics solved there, None when the
        model of up to FOLLOW_SOLVES solves from its place on finds none of that field."""
        step = _FOLLOW_STEP * previous.linewidth
        beside = [omega for omega in (previous.omega + step, previous.omega - step)
                  if self.solves.window[0] < omega < self.solves.window[-1]]
        if not beside:
            return None
        self._solve(previous.omega)
        place = beside.pop(0)
        while len(self._nodes) < FOLLOW_SOLVES:
            if min(abs(place - omega) for omega in self.solves.values) == 0.0:
                return None
            self._solve(place)
            self._fitted = self._fit()
            alike = [entry for entry in self.peaks() if _likeness(entry[3], previous.pattern) >= _SAME_FIELD]
            if not alike and not beside:
                return None
            place = beside.pop(0) if not alike else min(alike, key=lambda entry: abs(entry[0] - self.solves.last))[0]
            if min(abs(place - omega) for omega in self.solves.values) <= _FOLLOW_NEAR * previous.linewidth:
                return _Climb(self.solves, place, previous.linewidth).run()
        return None

    def run(self):
        """Solve over the whole window until the model settles (header)."""
        low, nominal, high = self.solves.window
        spacing = (high - low) / (_SURVEY_START - 1)
        for omega in (nominal, *(omega for omega in np.linspace(low, high, _SURVEY_START)
                                 if abs(omega - nominal) > 0.25 * spacing)):
            if omega not in self.solves.values:
                self._solve(omega)
        self._fitted = coefficients, poles = self._fit()
        target, settled = self._widest_gap(), False
        while len(self._nodes) < SURVEY_SOLVES:
            self._solve(self._omega(target))
            fitted = self._fit()
            x = np.union1d(self._points(poles), self._points(fitted[1]))
            change = np.abs(self._objective(x, fitted[0]) - self._objective(x, coefficients))
            scale = max(abs(sum(row[0] for row in rows if row is not None)) for rows in self._rows)
            self.error = float(change.max()) / scale if scale > 0.0 else 0.0
            self._fitted = coefficients, poles = fitted
            if self.error <= SURVEY_TOLERANCE:
                if settled:
                    break
                settled, target = True, self._widest_gap()
            else:
                settled = False
                target = float(x[int(np.argmax(np.where(self._unsolved(x), change, 0.0)))])

    def peaks(self) -> list:
        """[(omega, J, full linewidth, pattern)] of the local maxima of the model inside the window, highest first."""
        coefficients, poles = self._fitted
        x = self._points(poles)
        values = self._objective(x, coefficients)
        found = []
        for index in range(1, x.size - 1):
            if not (values[index] >= values[index - 1] and values[index] > values[index + 1]):
                continue
            centre, step, width = x[index], min(x[index] - x[index - 1], x[index + 1] - x[index]), None
            for _ in range(4):
                trial = centre + step * np.array([-1.0, 0.0, 1.0])
                vertex, fitted = _vertex(trial, self._objective(trial, coefficients))
                if vertex is None:
                    break
                centre, width, step = min(max(vertex, trial[0]), trial[2]), fitted or width, 0.2 * step
            if abs(centre) < 1.0:
                value = float(self._objective(np.array([centre]), coefficients)[0])
                found.append((float(self._omega(centre)), value, float(width or 1e3 * step) * self._half,
                              self._pattern(centre, coefficients)))
        return sorted(found, key=lambda entry: -entry[1])


class _Solves:
    """Every solve of one tuned evaluation: {omega: J}, the last one and their number."""

    def __init__(self, evaluate, window):
        self._evaluate, self.window = evaluate, window
        self.values, self.last, self.count = {}, None, 0

    def __call__(self, omega) -> float:
        self.last = float(min(max(omega, self.window[0]), self.window[-1]))
        value = float(self._evaluate(self.last))
        self.count += 1
        if not math.isfinite(value):
            raise ValueError(f'the objective J at wavelength {2.0 * math.pi * C0 / self.last:.9g} m is not finite')
        self.values[self.last] = value
        return value

    def at_edge(self, omega) -> bool:
        return omega in (self.window[0], self.window[-1])


def solve_at_peak(evaluate, channels, window, previous=None) -> ResonancePeak:
    """Leave a physics solved at a local maximum of J inside the omega window (omega_window): evaluate(omega) solves the
    FDFDPhysics `channels` and returns J; previous: the ResonancePeak of the design before, whose peak is followed.
    Without a peak inside: where the largest J was solved, and the result says so (ResonancePeak.warning)."""
    survey = _Survey(_Solves(evaluate, window), channels)
    follow = previous if previous is not None and previous.converged and not previous.at_edge else None
    if follow is not None:
        found = survey.follow(follow)
        if found is not None:
            pattern = survey.reader.pattern()
            if _likeness(pattern, follow.pattern) >= _SAME_FIELD:
                return ResonancePeak(*found, survey.solves.count, objective=survey.solves.values[found[0]],
                                     pattern=pattern)
    survey.run()
    return _choose(survey, follow)


def _likeness(first, second) -> float:
    """Overlap of two field patterns (0 to 1) in the channel where they differ most."""
    norms = np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
    kept = norms > 0.0
    return float(np.min(np.abs(np.sum(first.conj() * second, axis=1))[kept] / norms[kept])) if kept.any() else 1.0


def _choose(survey, followed) -> ResonancePeak:
    """The ResonancePeak after a survey; followed: the peak to find again, None for the highest one."""
    solves, peaks = survey.solves, survey.peaks()
    seen = tuple((omega, value) for omega, value, _, _ in peaks)
    found = None
    if followed is not None:
        alike = max(peaks, key=lambda entry: _likeness(entry[3], followed.pattern), default=None)
        if alike is not None and _likeness(alike[3], followed.pattern) >= _SAME_FIELD:
            found = _Climb(solves, alike[0], alike[2]).run()
    jumped = None
    if found is None:
        jumped = None if followed is None else followed.omega
        for omega, value, width, _ in peaks:
            if found is not None and value <= solves.values[found[0]]:
                break
            climbed = _Climb(solves, omega, width).run()
            if climbed is not None and (found is None or solves.values[climbed[0]] > solves.values[found[0]]):
                found = climbed
        best = max(solves.values, key=solves.values.get)
        if not solves.at_edge(best) and (found is None or solves.values[best] > solves.values[found[0]]):
            width = (solves.window[-1] - solves.window[0]) / len(solves.values) if found is None else found[1]
            found = _Climb(solves, best, width).run() or found   # a peak the model missed
        if found is not None and solves.values[found[0]] < solves.values[solves.window[1]]:
            found = None   # J rises from the nominal omega to an end, higher than every peak
    omega = max(solves.values, key=solves.values.get) if found is None else found[0]
    if omega != solves.last:
        solves(omega)
    at_edge = found is None and solves.at_edge(omega)
    width = 0.25 * (solves.window[-1] - solves.window[0]) if found is None else found[1]
    return ResonancePeak(omega, width, solves.count, at_edge, found is not None or at_edge, solves.values[omega],
                         seen, survey.error, jumped, survey.reader.pattern())


class _Climb:
    """One climb from `start` to the next local maximum of J, in steps that suit a peak of this full linewidth."""

    def __init__(self, solves, start, width):
        self._solves = solves
        self._low, self._high = solves.window[0], solves.window[-1]
        self._place = min(max(float(start), self._low), self._high)
        self._widest = 0.5 * (self._high - self._low)
        self._width = min(width, self._widest)

    def run(self):
        """(omega, full linewidth) of a maximum with a lower J on either side, the physics solved there; None when J
        rises to an end of the window or CLIMB_SOLVES were not enough."""
        solves = self._solves
        limit = solves.count + CLIMB_SOLVES
        if self._place not in solves.values:
            solves(self._place)
        while True:
            target, top = self._next()
            if target is None:
                if top is not None and solves.last != top:
                    solves(top)
                return None if top is None else (top, self._width)
            if solves.count >= limit:
                return None
            solves(target)

    def _next(self):
        """(omega to solve next, None), (None, the maximum) or (None, None) at an end of the window."""
        values, width = self._solves.values, self._width
        while True:   # uphill over the solves at hand
            near = sorted(omega for omega in values if abs(omega - self._place) <= 1.001 * _LONGEST_STEP * width)
            best = max(near, key=values.get)
            if best == self._place:
                break
            self._place = best
        for end in (self._low, self._high):   # a round-off distance from it is at it
            if best != end and abs(best - end) < _SEPARATION * width:
                return (end, None) if end not in values else (None, None)
        apart = [omega for omega in sorted(values)
                 if _SEPARATION * width <= abs(omega - best) <= 3.0 * _LONGEST_STEP * width]
        below, above = [omega for omega in apart if omega < best], [omega for omega in apart if omega > best]
        if (best == self._low and above) or (best == self._high and below):
            return None, None
        sides = (bool(below) or best == self._low, bool(above) or best == self._high)
        if len(apart) < 2 or not (below and above):
            return self._outward(best, apart, sides), None
        chosen = [best, below[-1], above[0]]
        for omega in sorted(apart, key=lambda omega: abs(omega - best)):
            if len(chosen) == _FIT_POINTS:
                break
            if min(abs(omega - other) for other in chosen) >= _SEPARATION * width:
                chosen.append(omega)
        summit, fitted = _summit(best, sorted(chosen), values, width, below[-1], above[0])
        if fitted is not None and max(abs(omega - best) for omega in chosen) <= _WIDTH_REACH * width:
            self._width = min(max(fitted, 0.25 * width), 4.0 * width, self._widest)
        nearest = min(values, key=lambda omega: abs(omega - summit))
        beside = _TRIAL_SPACING * self._width
        if abs(nearest - summit) > 0.5 * beside:
            return summit, None
        # the polynomial is only as good as its solves are close: one on either side and a fourth, then the summit
        trial = None
        for other in (below[-1], above[0]):
            if trial is None and abs(other - nearest) > 1.5 * beside:
                trial = nearest + math.copysign(beside, other - nearest)
        close = [omega for omega in chosen if abs(omega - best) <= 3.5 * beside]
        if trial is None and len(close) < 4:   # a parabola misses the top of an uneven peak
            trial = best + 3.0 * beside * (1.0 if sum(omega < best for omega in close) > 1 else -1.0)
        if trial is not None:
            trial = min(max(trial, self._low), self._high)
            if trial not in values:
                return trial, None
        return (summit, None) if abs(nearest - summit) > PEAK_TOLERANCE * self._width else (None, nearest)

    def _outward(self, best, apart, sides):
        """omega of a trial solve on the side of `best` without one (or with the higher J)."""
        values, step = self._solves.values, _TRIAL_SPACING * self._width
        direction = 1.0 if not sides[1] else -1.0
        if len(apart) >= 2:   # twice as far as the parabola's maximum or the last step, to have it between two solves
            points = sorted(sorted(apart, key=lambda omega: abs(omega - best))[:2] + [best])
            vertex = _vertex(points, [values[omega] for omega in points])[0]
            reach = 2.0 * (vertex - best) * direction if vertex is not None else math.inf
            last = min((best - omega) * direction for omega in apart)
            step = min(max(reach, 2.0 * last, step), _LONGEST_STEP * self._width)
        return min(max(best + direction * step, self._low), self._high)


def _reciprocal(objectives):
    """(1 / J scaled to at most 1, True) where every J > 0, else (-J scaled, False): a minimum at a peak of J."""
    values = np.asarray(objectives, dtype=np.float64)
    if values.min() > 0.0:
        return values.min() / values, True
    largest = np.abs(values).max()
    return -values / (largest if largest > 0.0 else 1.0), False


def _summit(best, omegas, values, width, below, above) -> tuple:
    """(omega of the maximum of J between below and above, its full width at half maximum or None) on the polynomial
    through 1 / J of `omegas`; J is lower at below and above than at best."""
    depth, lorentzian = _reciprocal([values[omega] for omega in omegas])
    offsets = (np.array(omegas) - best) / width
    curve = np.polynomial.Polynomial(np.linalg.solve(np.vander(offsets, increasing=True), depth))
    turning = curve.deriv().roots()
    turning = turning.real[np.abs(turning.imag) < 1e-9]
    turning = turning[(turning > (below - best) / width) & (turning < (above - best) / width)]
    if turning.size == 0:   # J the same to round-off at the three
        return best, None
    place = float(turning[int(np.argmin(curve(turning)))])
    floor, curvature = float(curve(place)), 0.5 * float(curve.deriv(2)(place))
    fitted = 2.0 * math.sqrt(floor / curvature) * width if lorentzian and floor > 0.0 and curvature > 0.0 else None
    return best + place * width, fitted


def _vertex(places, objectives):
    """(place of the peak of J through three points, its full width at half maximum), (None, None) without one: the
    minimum of the parabola through 1 / J where J > 0, else through -J."""
    values, lorentzian = _reciprocal(objectives)
    left, right = places[1] - places[0], places[2] - places[1]
    slope_left, slope_right = (values[1] - values[0]) / left, (values[2] - values[1]) / right
    curvature = (slope_right - slope_left) / (left + right)   # half the second derivative
    if not curvature * (left + right) ** 2 > _FLAT:
        return None, None
    vertex = 0.5 * (places[0] + places[1]) - 0.5 * slope_left / curvature
    floor = values[1] - curvature * (places[1] - vertex) ** 2
    return vertex, (2.0 * math.sqrt(floor / curvature) if lorentzian and floor > 0.0 else None)
