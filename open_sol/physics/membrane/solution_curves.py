"""Solution curves of a reduced driven film (harmonic_reduction.HarmonicReduction) over the drive level or the angular
frequency: pseudo-arclength continuation through the folds with the growth rates of every point (CurveFollower), exact
states at given levels, and the search for states the known curves do not hold. Numbers only: no fields, no solver."""
# Unknowns z = (Re a, Im a) and the parameter p: the factor s on the load ('drive') or the detuning [rad/s] of omega from the
# reference of the reduction ('frequency'). Metric of a
# step: |dz| / |z| and dp / P, P = s, or for a frequency the distance to the nearest root of the linearised film in the
# complex plane, 1/2 hypot(min |lambda|, loss rate): at Q 20,000 the resonance is found by the step length, not by luck.
#
# A step is taken again at half its length when Newton does not converge, the curve turned too far, an eigenvalue near 0
# moved further than about its own size, or the number of growing real eigenvalues does not fit: along a curve the sign
# of dp and the parity of that number change together, at a fold. The last two rules keep a small drum's fold from being
# stepped over beside a large one, and a step from landing on another curve. Where the parity changes without a fold the
# curve crosses another one (a symmetry breaks): noted in `crossings`. A complex pair that starts to grow (the amplitude
# starts to pulse, a Hopf point) is noted in `pulsings`.
#
# One curve holds the states connected to its start only. States of several drums (or a frequency sweep) also lie on
# closed curves apart from it. more_states() starts Newton from sums W1 + W2 - W3 of known states (two drums that hardly
# feel each other: upper + lower - both lower) and from random mixtures of the resonances; a good search, no proof.
import math
from dataclasses import dataclass, field

import numpy as np

SLOW = 0.1                     # |lambda| / omega up to which a growth rate means something (harmonic_reduction.py)
_FIRST_STEP, _LARGEST_STEP, _SMALLEST_STEP = 0.02, 0.15, 1e-9
_LARGEST_TURN = math.cos(math.radians(20.0))
_EASY_TURN = math.cos(math.radians(8.0))
_NEWTON_STEPS = 8
_NEWTON_TOLERANCE = 1e-11      # last Newton step relative to the state
_NEWTON_STALL = 1e-8           # accepted when the steps shrink no further
_SAME_STATE = 1e-6             # relative distance of two states taken as one
_NEAR_RATES = 5.0              # eigenvalues within this x the loss rate of 0 are watched from step to step
_RANDOM_STARTS = 40
_SEARCH_STEPS = 40
_USEFUL_STEP = 1e-3            # of the unit of a step: a curve that still moves on by this
_ROUNDED_QUALITY = 1e12        # omega / (2 loss rate) above which rounding can stop a step


class CurveError(ValueError):
    """A curve that could not be followed to its end."""


@dataclass(eq=False)
class Node:
    """One point of a curve: z, the parameter, the unit tangent (dz, dp) in the metric (z_scale, p_scale) of the point,
    the growth rates, and what it is (fold: +1 a largest, -1 a smallest parameter, 0 none)."""
    z: np.ndarray
    parameter: float
    tangent_z: np.ndarray
    tangent_p: float
    z_scale: float
    p_scale: float
    rates: np.ndarray
    omega: float
    step: float = 0.0              # arclength to the next node along this tangent
    fold: int = 0
    branch: int = 1

    @property
    def amplitudes(self) -> np.ndarray:
        return complex_state(self.z)

    @property
    def growing_real(self) -> int:
        return int(np.sum((self.rates.real > 0.0) & (self.rates.imag == 0.0)))

    @property
    def growing_pairs(self) -> int:
        slow = self.rates[self.slow]
        return int(np.sum((slow.real > 0.0) & (slow.imag > 0.0)))

    @property
    def slow(self) -> np.ndarray:
        return slow_rates(self.rates, self.omega)


@dataclass(eq=False)
class Curve:
    """Nodes in order of the path, the folds among them; closed: it came back to its start. crossings, pulsings: the
    parameters where another curve crosses and where the amplitude starts to pulse."""
    nodes: list
    closed: bool = False
    crossings: list = field(default_factory=list)
    pulsings: list = field(default_factory=list)

    @property
    def folds(self) -> list:
        return [node for node in self.nodes if node.fold]


def slow_rates(rates, omega) -> np.ndarray:
    """Which eigenvalues describe the film: those slow beside the drive (SLOW x omega), and always the one nearest 0. The
    others belong to resonances far off, whose losses at the drive frequency are not their own."""
    size = np.abs(rates)
    return (size <= SLOW * omega) | (size == size.min())


def complex_state(z) -> np.ndarray:
    half = len(z) // 2
    return z[:half] + 1j * z[half:]


def real_state(a) -> np.ndarray:
    return np.concatenate((np.real(a), np.imag(a)))


class CurveFollower:
    """Continuation of the states of `reduction` over `parameter` ('drive': the load factor at `detuning`
    [rad/s]; 'frequency': the detuning at load factor drive). loss_rate [1/s]: smallest decay rate of the film at rest.
    checkpoint(text): called every few steps, may raise to cancel."""

    def __init__(self, reduction, parameter, *, drive=1.0, detuning=0.0, loss_rate, max_steps=5000, span=None,
                 checkpoint=lambda text: None):
        self.reduction = reduction
        self.over_drive = parameter == 'drive'
        self.drive, self.detuning = drive, detuning
        self.loss_rate = float(loss_rate)
        self.max_steps = int(max_steps)
        self.span = span                     # [rad/s] of a frequency sweep: no step beyond a fraction of it
        self.checkpoint = checkpoint
        self.n_steps = 0

    # ---- the equations ----
    def drive_and_detuning(self, parameter) -> tuple:
        return (parameter, self.detuning) if self.over_drive else (self.drive, parameter)

    def omega(self, parameter) -> float:
        return self.reduction.operator.reference + self.drive_and_detuning(parameter)[1]

    def _equations(self, z, parameter, slopes=True):
        """(residual, Jacobian, derivative by the parameter) real-split, and the complex slopes of the force."""
        drive, detuning = self.drive_and_detuning(parameter)
        matrix, derivative, load, load_derivative = self.reduction.linear(detuning)
        a = complex_state(z)
        if not slopes:
            return real_state(matrix @ a + self.reduction.force(a, detuning) - drive * load)
        force, slope_x, slope_y = self.reduction.force_and_slopes(a, detuning)
        residual = matrix @ a + force - drive * load
        along_x, along_y = matrix + slope_x, 1j * matrix + slope_y
        jacobian = np.block([[along_x.real, along_y.real], [along_x.imag, along_y.imag]])
        by_parameter = -load if self.over_drive else derivative @ a - drive * load_derivative
        if not self.over_drive:
            change = self.reduction.force_by_detuning(a, detuning)
            by_parameter = by_parameter if change is None else by_parameter + change
        return real_state(residual), jacobian, real_state(by_parameter), (slope_x, slope_y)

    def rates(self, z, parameter, slopes=None) -> np.ndarray:
        """Growth rates of a state, rightmost first."""
        detuning = self.drive_and_detuning(parameter)[1]
        if slopes is None:
            slopes = self.reduction.force_and_slopes(complex_state(z), detuning)[1:]
        return self.reduction.growth_rates(detuning, *slopes)

    def _bordered(self, jacobian, by_parameter, z_scale, p_scale, row_z, row_p, right):
        """Solution (dz, dp) of [J, R_p; row] = right, solved in scaled unknowns and equations."""
        size = len(row_z)
        scale = np.abs(jacobian).max()
        matrix = np.empty((size + 1, size + 1))
        matrix[:size, :size] = jacobian / scale
        matrix[:size, size] = by_parameter * (p_scale / (z_scale * scale))
        matrix[size, :size], matrix[size, size] = row_z, row_p
        right = right.copy()
        right[:size] /= scale * z_scale
        solution = np.linalg.solve(matrix, right)
        return solution[:size] * z_scale, solution[size] * p_scale

    def newton(self, z, parameter, steps=_NEWTON_STEPS):
        """The state at a fixed parameter from a start near it; None when Newton does not converge."""
        previous = math.inf
        for _ in range(steps):
            residual, jacobian, _, _ = self._equations(z, parameter)
            try:
                change = np.linalg.solve(jacobian, -residual)
            except np.linalg.LinAlgError:
                return None
            z = z + change
            size = np.linalg.norm(change) / max(np.linalg.norm(z), 1e-300)
            if size <= _NEWTON_TOLERANCE or (size <= _NEWTON_STALL and size > 0.3 * previous):
                return z
            if not math.isfinite(size):
                return None
            previous = size
        return None

    def _corrected(self, node, length):
        """(z, parameter, share of the step the corrector moved) of the point `length` along a node's tangent, in the
        plane across it; None when Newton does not converge."""
        guess = node.z + length * node.tangent_z, node.parameter + length * node.tangent_p
        z, parameter = guess
        row_z, row_p = node.tangent_z / node.z_scale, node.tangent_p / node.p_scale   # scaled unknowns
        previous = math.inf
        for _ in range(_NEWTON_STEPS):
            residual, jacobian, by_parameter, _ = self._equations(z, parameter)
            across = (row_z @ (z - guess[0]) / node.z_scale + row_p * (parameter - guess[1]) / node.p_scale)
            try:
                dz, dp = self._bordered(jacobian, by_parameter, node.z_scale, node.p_scale, row_z, row_p,
                                        -np.append(residual, across))
            except np.linalg.LinAlgError:
                return None
            z, parameter = z + dz, parameter + dp
            size = math.hypot(np.linalg.norm(dz) / node.z_scale, dp / node.p_scale)
            if not math.isfinite(size) or size > 10.0 or not (parameter if self.over_drive else self.omega(parameter)) > 0.0:
                return None
            if size <= _NEWTON_TOLERANCE or (size <= _NEWTON_STALL and size > 0.3 * previous):
                moved = math.hypot(np.linalg.norm(z - guess[0]) / node.z_scale, (parameter - guess[1]) / node.p_scale)
                return z, parameter, moved / max(abs(length), 1e-300)
            previous = size
        return None

    def node(self, z, parameter, like=None, direction=1.0) -> Node:
        """The Node of a state: tangent along that of the node `like`, or towards rising (direction 1) / falling (-1)
        parameter."""
        _, jacobian, by_parameter, slopes = self._equations(z, parameter)
        rates = self.rates(z, parameter, slopes)
        z_scale = float(np.linalg.norm(z))
        p_scale = parameter
        if not self.over_drive:
            p_scale = 0.5 * math.hypot(float(np.abs(rates).min()), self.loss_rate)
            if self.span:
                p_scale = min(p_scale, 0.3 * self.span)
        if like is None:
            row_z, row_p = np.zeros(len(z)), direction
        else:
            row_z, row_p = like.tangent_z / like.z_scale, like.tangent_p / like.p_scale
        right = np.zeros(len(z) + 1)
        right[-1] = 1.0
        dz, dp = self._bordered(jacobian, by_parameter, z_scale, p_scale, row_z, row_p, right)
        size = math.hypot(np.linalg.norm(dz) / z_scale, dp / p_scale)
        return Node(z, float(parameter), dz / size, dp / size, z_scale, p_scale, rates,
                    self.omega(parameter))

    # ---- one curve ----
    def follow(self, z, parameter, direction, low, high, stop=None) -> Curve:
        """The curve through a state from rising (1) or falling (-1) parameter until it leaves [low, high], closes, or
        stop(node) is true. CurveError when the steps shrink to nothing or max_steps are used up."""
        node = self.node(z, parameter, direction=direction)
        start = node
        curve = Curve([node])
        step, branch = _FIRST_STEP, 1
        for count in range(self.max_steps):
            if count % 20 == 0:
                self.checkpoint(f'{len(curve.nodes)} steps along a curve')
            node, new, step, crossing = self._step(curve.nodes[-1], step)
            self.n_steps += 1
            if crossing:
                curve.crossings.append(0.5 * (node.parameter + new.parameter))
            if new.growing_pairs > node.growing_pairs:
                curve.pulsings.append(0.5 * (node.parameter + new.parameter))
            if new.tangent_p * node.tangent_p < 0.0:
                fold = self._fold(node)
                fold.branch = branch
                branch += 1
                node.step = fold.step
                remaining = self._distance(fold, new)
                fold.step = remaining
                curve.nodes.append(fold)
            new.branch = branch
            curve.nodes.append(new)
            if count > 3 and (node.parameter - start.parameter) * (new.parameter - start.parameter) <= 0.0:
                if self._passes(curve, start):
                    curve.closed = True
                    for item in curve.nodes:   # the branch of the start goes on behind the last fold
                        if item.branch == branch:
                            item.branch = 1
                    return curve
            if not low <= new.parameter <= high or (stop is not None and stop(new)):
                return curve
        raise CurveError(f'the curve did not reach its end within {self.max_steps} steps (it stands at '
                         f'{self._place(curve.nodes[-1])}). {self._advice(step)}')

    def _step(self, node, step):
        """(node with its step set, next node, step to try next, whether another curve was crossed)."""
        while True:
            found = self._corrected(node, step)
            new, fits, crossing = None, False, False
            if found is not None and found[2] <= 0.3:
                try:
                    new = self.node(found[0], found[1], like=node)
                except np.linalg.LinAlgError:
                    new = None
            if new is not None:
                turn = self._turn(node, new)
                folded = new.tangent_p * node.tangent_p < 0.0
                changed = new.growing_real - node.growing_real
                fits = abs(changed) <= 1 and folded == bool(changed)
                if turn >= _LARGEST_TURN and (fits or step <= 1e-5) and (step <= 1e-5 or self._rates_followed(node,
                                                                                                             new)):
                    crossing = not fits
                    node.step = step
                    return node, new, min(step * (1.6 if turn >= _EASY_TURN else 1.0), _LARGEST_STEP), crossing
            step *= 0.5
            if step < _SMALLEST_STEP:
                raise CurveError(f'the curve could not be followed beyond {self._place(node)}. {self._advice(step)}')

    def _turn(self, node, new) -> float:
        """Cosine of the angle between two tangents in the metric of the newer node."""
        def scaled(item):
            return np.append(item.tangent_z / new.z_scale, item.tangent_p / new.p_scale)
        first, second = scaled(node), scaled(new)
        return float(first @ second / (np.linalg.norm(first) * np.linalg.norm(second)))

    def _rates_followed(self, node, new) -> bool:
        """Whether each eigenvalue near 0 has one of the new node within half its own size + the loss rate."""
        size = np.abs(node.rates)
        near = node.slow & (size <= _NEAR_RATES * self.loss_rate)
        if not near.any():
            return True
        distance = np.abs(node.rates[near][:, None] - new.rates[None, :]).min(axis=1)
        return bool(np.all(distance <= 0.5 * (self.loss_rate + size[near])))

    def _distance(self, node, new) -> float:
        """Arclength from a node to the plane across its tangent through a later one."""
        return float(node.tangent_z @ (new.z - node.z) / node.z_scale ** 2
                     + node.tangent_p * (new.parameter - node.parameter) / node.p_scale ** 2)

    def _fold(self, node) -> Node:
        """The fold between a node and the point one step on: dp = 0 along the curve."""
        from scipy.optimize import brentq
        found = {}

        def slope(length):
            point = self._corrected(node, length)
            if point is None:
                raise CurveError(f'the fold beyond {self._place(node)} could not be located. {self._advice(0.0)}')
            found[length] = self.node(point[0], point[1], like=node)
            return found[length].tangent_p / node.p_scale
        length = brentq(slope, 0.0, node.step, xtol=1e-13, rtol=1e-12)
        if length not in found:
            slope(length)
        fold = found[length]
        fold.fold, fold.step = (1 if node.tangent_p > 0.0 else -1), length
        return fold

    def _advice(self, step) -> str:
        """What helps a curve that ran out of steps, or of step length, by its last step."""
        quality = self.omega(0.0) / (2.0 * self.loss_rate)
        if step >= _USEFUL_STEP:
            return ('It was still moving on: take a larger max_steps, or a smaller range of '
                    + ('drive' if self.over_drive else 'frequency'))
        if quality > _ROUNDED_QUALITY:
            return (f'At Q = {quality:.2g} the rounding of the numbers is as large as the steps, and more steps do not help: '
                    'a larger loss with the drive raised by (loss ratio)^1.5 gives the same picture in linewidths and in '
                    'deflection / critical deflection')
        narrower = ('a smaller largest drive, or follow_beyond 1, keeps clear of that place' if self.over_drive else
                    "a sweep of the drive (sweep 'drive') at a few frequencies finds the same states another way, and a range "
                    'that ends before that place keeps clear of it')
        return f'The steps are tiny there, so more of them do not help: resonances or curves meet or nearly meet; {narrower}'

    def _place(self, node) -> str:
        return self._level(node.parameter)

    def _level(self, parameter) -> str:
        drive = self.drive_and_detuning(parameter)[0]
        return f'drive level {drive:.6g}, {self.omega(parameter) / (2.0 * math.pi):.12g} Hz'

    # ---- states at given parameters ----
    def crossings(self, curve, parameter) -> list:
        """[(z, branch)] of every state of a curve at a parameter, in order of the path."""
        states = []
        for node, new in zip(curve.nodes[:-1], curve.nodes[1:]):
            before, after = node.parameter - parameter, new.parameter - parameter
            if before * after > 0.0 or (before == 0.0 and node is not curve.nodes[0]):
                continue
            if before == 0.0 or after == 0.0:
                z = node.z if before == 0.0 else new.z
            else:
                length = self._length_to(node, parameter)
                z = new.z if length is None else node.z if length == 0.0 else self._corrected(node, length)[0]
                exact = self.newton(z, parameter)
                if exact is not None and distance(exact, z) <= 1e-3:
                    z = exact
            if not any(distance(z, other) <= _SAME_STATE for other, _ in states):
                states.append((z, new.branch))
        return states

    def _length_to(self, node, parameter):
        """Step length from a node to the state at a parameter that its step passes; None: it ends there (round-off)."""
        from scipy.optimize import brentq

        def offset(length):
            if length == 0.0:
                return node.parameter - parameter
            point = self._corrected(node, length)
            if point is None:
                raise CurveError(f"the state at {self._level(parameter)} could not be located from the curve's point at "
                                 f'{self._place(node)}. {self._advice(0.0)}')
            return point[1] - parameter
        if offset(node.step) * offset(0.0) > 0.0:
            return None
        return brentq(offset, 0.0, node.step, xtol=1e-13, rtol=1e-10)

    def _passes(self, curve, start) -> bool:
        """Whether the last segment of a curve goes through the start state."""
        try:
            states = self.crossings(Curve(curve.nodes[-2:]), start.parameter)
        except CurveError:
            return False
        return any(distance(z, start.z) <= _SAME_STATE for z, _ in states)

    def points_along(self, curve, count, low, high) -> list:
        """[(z, parameter, branch, fold)] of about `count` points inside [low, high], evenly spaced on the picture of
        size over parameter, with every fold and every state where the curve enters or leaves the range."""
        nodes = curve.nodes
        parameters = np.array([node.parameter for node in nodes])
        sizes = np.array([node.z_scale for node in nodes])
        inside = (parameters >= low) & (parameters <= high)
        across = parameters / high if self.over_drive else (parameters - low) / (high - low)
        height = sizes / (sizes[inside] if inside.any() else sizes).max()
        lengths = np.hypot(np.diff(across), np.diff(height))
        # the share of every step inside the range (the parameter runs one way along a step: folds are nodes)
        shares = np.zeros((len(nodes) - 1, 2))
        for index in range(len(nodes) - 1):
            first, last = parameters[index], parameters[index + 1]
            if max(first, last) < low or min(first, last) > high:
                continue
            shares[index] = [self._share_at(nodes[index], bound) if out else other
                             for bound, out, other in ((low if first < low else high, not inside[index], 0.0),
                                                       (low if last < low else high, not inside[index + 1], 1.0))]
        lengths *= shares[:, 1] - shares[:, 0]
        places = np.concatenate(([0.0], np.cumsum(lengths)))
        points = []
        for index, node in enumerate(nodes):
            if node.fold and inside[index]:
                points.append((places[index], node.z, node.parameter, node.branch, node.fold))
        wanted = [(place, max(int(np.searchsorted(places, place, side='right')) - 1, 0), None)
                  for place in np.linspace(0.0, places[-1], max(count, 2))]
        for index, (start, end) in enumerate(shares):
            if end > start:
                wanted += [(place, index, share) for place, share, cut in (
                    (places[index], start, start > 0.0), (places[index + 1], end, end < 1.0)) if cut]
        ends = [place for place, _, share in wanted if share is not None]
        for place, index, share in wanted:
            if share is None:
                if any(abs(place - other) <= 1e-9 * places[-1] for other in ends):
                    continue
                index = min(index, len(nodes) - 2)
                share = 0.0 if lengths[index] == 0.0 else min(
                    shares[index, 0] + (place - places[index]) / lengths[index] * np.ptp(shares[index]), 1.0)
            node = nodes[index]
            if share <= 1e-6 or share >= 1.0 - 1e-6:
                node = nodes[index + (share > 0.5)]
                state = node.z, node.parameter, node.branch
                if node.fold:
                    continue
            else:
                point = self._corrected(node, share * node.step)
                if point is None:
                    raise CurveError(f'a point beyond {self._place(node)} could not be computed. {self._advice(0.0)}')
                state = point[0], min(max(point[1], low), high), nodes[index + 1].branch
            points.append((place, *state, 0))
        points.sort(key=lambda point: point[0])
        return [point[1:] for point in points]

    def _share_at(self, node, parameter) -> float:
        length = self._length_to(node, parameter)
        return 1.0 if length is None else length / node.step

    # ---- states apart from the known curves ----
    def more_states(self, parameter, known, shapes, largest) -> list:
        """States at a parameter that `known` (list of z) lacks (module header): shapes (m, k) complex coordinates of the
        resonances near the drive, largest: their largest amplitudes on the known curves (k,)."""
        known, new = list(known), []

        def keep(z) -> None:
            if z is not None and np.linalg.norm(z) > 0.0 and not any(distance(z, other) <= _SAME_STATE
                                                                      for other in known):
                known.append(z)
                new.append(z)
        generator = np.random.default_rng(1)
        for _ in range(_RANDOM_STARTS):
            phases = np.exp(2j * math.pi * generator.random(shapes.shape[1]))
            keep(self._search(real_state(shapes @ (1.3 * largest * generator.random(shapes.shape[1]) * phases)),
                              parameter))
        for _ in range(4):
            count, states = len(known), list(known)
            for i, first in enumerate(states[:12]):
                for second in states[i + 1:12]:
                    for third in states[:12]:
                        if third is not first and third is not second:
                            keep(self._search(first + second - third, parameter))
            if len(known) == count:
                break
        return new

    def _search(self, z, parameter):
        """Newton with step halving from a start that may be far away; None without a state."""
        residual, jacobian = self._equations(z, parameter)[:2]
        size = np.linalg.norm(residual)
        for _ in range(_SEARCH_STEPS):
            try:
                change = np.linalg.solve(jacobian, -residual)
            except np.linalg.LinAlgError:
                return None
            share = 1.0
            while True:
                trial = z + share * change
                size_trial = np.linalg.norm(self._equations(trial, parameter, slopes=False))
                if size_trial < size or share < 0.02:
                    break
                share *= 0.5
            if not size_trial < size:
                return z if np.linalg.norm(change) <= 1e-9 * np.linalg.norm(z) else None
            z = trial
            if share == 1.0 and np.linalg.norm(change) <= 1e-6 * np.linalg.norm(z):
                return self.newton(z, parameter)
            residual, jacobian = self._equations(z, parameter)[:2]
            size = np.linalg.norm(residual)
        return None


def distance(first, second) -> float:
    """Relative distance of two states."""
    return float(np.linalg.norm(first - second) / max(np.linalg.norm(first), np.linalg.norm(second), 1e-300))
