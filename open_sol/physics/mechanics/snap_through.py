"""Snap-through of the nonlinear solids (nonlinear_solid.py, nonlinear_solid3d.py; static solves, quasi-static steps):
SnapThrough, their part that tells a jump to another equilibrium and an unstable state, says so in the error of a load
that has no static state, and holds what a continued sweep shares with it (EquilibriumInputs: the loads, held
values, temperatures and obstacle positions of a state); locate_jump, the bisection. Host numpy."""
# A load may pass a limit point: the equilibrium the body follows ends there, and Newton either fails or lands on
# another one far away, "converged". What can snap: a problem whose tangent may lose its positive definiteness, i.e. a
# hyperelastic law (finite strain), a round obstacle, a body pair or a pressure that follows the surface
# (contact.curved), or an indefinite law. Small-strain laws with hardening >= 0 and plane obstacles have one solution:
# not watched.
# Suspicion, at no cost (IncrementTrace, from the first Newton update p of an increment and its curvature p^T K p):
#   - the increment is JUMP_RATIO x longer than p, the linear prediction from its start,
#   - p^T K p / p^T p fell by JUMP_RATIO since the last increment (its start lies close to a limit point),
#   - an update had p^T K p <= 0.
# Proof: the increment is bisected on its loads from the state at its start (locate_jump) and the state it ended at is
# put back. A smooth response shrinks with the interval (a linear one to 1/4 in two halvings, one
# that ends at a limit point like its square root), a jump does not. Stiffening, contact that closes, plastic flow and
# softening without a jump end the search after two to four halvings. If a last tiny step from the lower side stays
# there, the equilibrium did not end: the increment was too coarse and left it. It is then taken back and halved like
# one that fails (_march; told only when max_cuts halvings do not help).
# The inputs are bisected, not the time: a load that is there at once at t = 0 is no jump of the body.
# Unstable states: a perfect structure stays on its path beyond the buckling load, where Newton converges. The last
# tangent factor gives STABILITY_SOLVES Lanczos vectors of K^-1; a negative Ritz value proves a negative eigenvalue on
# every back end alike (pivot counts would need a second copy of a SuperLU factor). Not for indefinite laws, contact
# that is `curved` (its tangents carry approximations) or a pressure with an unsymmetric stiffness.
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from ...core.model_check import model_check_of
from .constitutive import CREEP

JUMP_RATIO = 2.5          # increment against its linear prediction, curvature against the last increment's
HALVINGS = 8              # of the bisection of a suspicious increment
SMOOTH_SHARE = 0.35       # of the increment left after 2 or 4 halvings: no jump
KEPT_SHARE = 0.8          # of the jump that must survive the last two halvings (a square root keeps 0.5)
SMALLEST_JUMP = 0.02      # x the largest displacement: smaller ones are not told
LIMIT_CURVATURE = 0.3     # curvature at the last state against the stiffest one of the ramp: at a limit point
STABILITY_SOLVES = 10     # Lanczos vectors of K^-1 per accepted increment
TOLD_SNAPS = 4            # of a run in time steps: a part that snaps back and forth
RATE_LAWS = (*CREEP, 'anand', 'viscoelastic')
RITZ_FLOOR = 1e-8         # a negative Ritz value below this share of the largest is round-off


class NotConverged(Exception):
    """A Newton loop of one increment failed (the caller halves the increment)."""


@dataclass(frozen=True)
class EquilibriumInputs:
    """What a static state is in equilibrium with: external load vector, held values (n_global, c), temperature rise
    and swelling per element (None: none), one obstacle motion [m] or pressure [Pa] per contact (None: it has none)."""
    external: np.ndarray
    held: np.ndarray
    rise: object = None
    swelling: object = None
    drives: tuple = ()

    def blended(self, other, share):
        """(1 - share) self + share other."""
        def blend(first, second):
            if first is None and second is None:
                return None
            first = 0.0 if first is None else first
            second = 0.0 if second is None else second
            return (1.0 - share) * first + share * second
        return EquilibriumInputs(blend(self.external, other.external), blend(self.held, other.held),
                                 blend(self.rise, other.rise), blend(self.swelling, other.swelling),
                                 tuple(blend(first, second) for first, second in zip(self.drives, other.drives)))

    def plus(self, other, factor):
        """self + factor x other."""
        def add(first, second):
            if second is None:
                return first
            return factor * second if first is None else first + factor * second
        return EquilibriumInputs(add(self.external, other.external), add(self.held, other.held),
                                 add(self.rise, other.rise), add(self.swelling, other.swelling),
                                 tuple(add(first, second) for first, second in zip(self.drives, other.drives)))

    @property
    def unloaded(self):
        """The inputs of the undeformed body of the same model."""
        return EquilibriumInputs(np.zeros_like(self.external), np.zeros_like(self.held), None, None,
                                 tuple(None if value is None else 0.0 * value for value in self.drives))


class IncrementTrace:
    """What the Newton iterations of one increment tell about it (module header)."""

    def __init__(self):
        self.prediction = None    # |linear prediction| (2-norm over the dofs)
        self.curvature = None     # p^T K p / p^T p of the first update
        self.negative = False     # an update had p^T K p <= 0

    def note(self, moved, free, update, descent) -> None:
        """One Newton update over the free dofs with descent = -p^T K p; moved: displacement of the iterate it starts
        from against the state before the increment."""
        size = float(update @ update)
        if not size > 0.0:
            return
        if self.prediction is None:
            step = moved.copy()
            step[free] += update
            self.prediction = float(np.linalg.norm(step))
            self.curvature = -descent / size
        self.negative = self.negative or descent >= 0.0


@dataclass(frozen=True)
class Jump:
    """A jump between the inputs low and high (shares of an increment): before / after the states on its two sides;
    left: the equilibrium goes on at `high`, the increment had only lost it."""
    low: float
    high: float
    before: object
    after: object
    left: bool


def locate_jump(advance, before, after, distance, halvings=HALVINGS):
    """The Jump inside an increment that went from the state `before` to `after`, None when its response is smooth
    (module header). advance(state, low, high) -> the state at `high`, None where Newton fails; distance(a, b)."""
    low, high = 0.0, 1.0
    sizes = [distance(before, after)]
    for number in range(1, halvings + 1):
        middle = 0.5 * (low + high)
        state = advance(before, low, middle)
        if state is None:   # no way on from below: the limit lies under it
            high = middle
        elif distance(before, state) >= distance(state, after):
            high, after = middle, state
        else:
            low, before = middle, state
        sizes.append(distance(before, after))
        if number in (2, 4) and sizes[-1] <= SMOOTH_SHARE * sizes[0]:
            return None
    if not sizes[-1] > KEPT_SHARE * sizes[-3]:
        return None
    state = advance(before, low, high)
    left = state is not None and distance(before, state) < 0.5 * sizes[-1]
    return Jump(low, high, before, after, left)


def negative_curvature(solve, size, count=STABILITY_SOLVES) -> bool:
    """True when the symmetric K whose solve(rhs) = K^-1 rhs is given has a negative eigenvalue, proved by a Ritz value
    of K^-1 on `count` Lanczos vectors (fully orthogonalised)."""
    count = min(int(count), size)
    basis = np.zeros((count, size))
    images = np.zeros((count, size))
    vector = np.random.default_rng(0).standard_normal(size)
    for index in range(count):
        vector /= np.linalg.norm(vector)
        basis[index] = vector
        images[index] = solve(vector)
        vector = images[index].copy()
        for _ in range(2):
            vector -= basis[:index + 1].T @ (basis[:index + 1] @ vector)
        if not np.linalg.norm(vector) > 1e-10 * np.linalg.norm(images[index]):
            count = index + 1
            break
    projected = basis[:count] @ images[:count].T
    if not np.all(np.isfinite(projected)):
        return False
    values = np.linalg.eigvalsh(0.5 * (projected + projected.T))
    return bool(values[0] < -RITZ_FLOOR * np.abs(values).max())


class SnapThrough:
    """NonlinearSolidPhysics's part (module header)."""

    _trace = None              # IncrementTrace of the running increment
    _last_curvature = 0.0      # of the last accepted increment
    _largest_curvature = 0.0   # of the accepted increments since the reference state
    _unsymmetric_load = False  # a pressure added an unsymmetric stiffness to the last tangent
    _blended_rise = None       # temperature rise of a blended increment (_input_increment)
    _at_reference = True       # nothing committed yet
    _unstable_told = False
    _unstable_here = False     # the state of the running increment (_is_unstable), told when it is kept
    _told_start = None         # start of the last time step whose snap was told [s]
    _snaps_told = 0            # of the time steps
    n_snap_checks = 0          # increments of the bisections

    def _forget_snaps(self) -> None:
        """The reference state: nothing known of its increments."""
        self._trace, self._last_curvature, self._largest_curvature = None, 0.0, 0.0
        self._at_reference, self._unstable_told = True, False
        self._told_start, self._snaps_told = None, 0

    # ---- inputs of a state ----
    def _inputs(self, t, scale=1.0) -> EquilibriumInputs:
        """The inputs at time t x scale."""
        self._set_held(t, scale)

        def scaled(value):
            return None if value is None else scale * np.asarray(value, dtype=np.float64)
        drives = []
        for contact in self.contacts:
            function = getattr(contact, 'motion', None) or getattr(contact, 'pressure', None)
            drives.append(scaled(function(t)) if callable(function) else None)
        return EquilibriumInputs(self._external(t, scale), self.system.held_values.copy(),
                                 scaled(self._temperature.rise(t)), scaled(self._swelling.rise(t)), tuple(drives))

    def _input_increment(self, begin, end, t, duration=0.0, relaxed=True, dynamic=None) -> None:
        """One increment from the present state (in equilibrium with the inputs `begin`) to the inputs `end`, whatever
        the time functions say; duration [s]: what rate-dependent laws see (relaxed: a stationary increment)."""
        self.system.held_values[...] = end.held
        predicted = self._with_held(self._u)
        self._refresh_contacts(predicted)
        material = self._material_step(duration, begin.rise, end.rise, end.swelling, relaxed=relaxed)
        with self._driven_by(end):
            self._increment(predicted, t, end.external, material, dynamic, 1.0)

    @contextmanager
    def _driven_by(self, inputs):
        """Obstacle motions, pressures and layer temperatures of `inputs` in place of their time functions."""
        kept = []
        try:
            for contact, value in zip(self.contacts, inputs.drives):
                if value is None:
                    continue
                name = 'motion' if hasattr(contact, 'motion') else 'pressure'
                kept.append((contact, name, getattr(contact, name)))
                setattr(contact, name, lambda _, value=value: value)
            self._blended_rise = (inputs.rise,)
            yield
        finally:
            self._blended_rise = None
            for contact, name, function in kept:
                setattr(contact, name, function)

    def _layer_temperature(self, t):
        return super()._layer_temperature(t) if self._blended_rise is None else self._blended_rise[0]

    # ---- states ----
    _STATE = ('_u', '_v', '_history', '_shown_history', '_deformation', '_cauchy', '_rise', '_swollen',
              '_at_reference', '_axial_values')

    def _static_state(self) -> dict:
        """The committed state: arrays by reference (none is written in place), the contacts copied."""
        from .nonlinear_solid import _held
        system = self.system
        return {**{name: getattr(self, name) for name in self._STATE}, 'held': system.held_values.copy(),
                'system': (system.unknown, system.load, system.residual),
                'contacts': [_held(vars(contact)) for contact in self.contacts]}

    def _put_state(self, state) -> None:
        from .nonlinear_solid import _held
        for name in self._STATE:
            setattr(self, name, state[name])
        system = self.system
        system.held_values[...] = state['held']
        system.unknown, system.load, system.residual = state['system']
        for contact, attributes in zip(self.contacts, state['contacts']):
            vars(contact).clear()
            vars(contact).update(_held(attributes))
        if self.contacts:
            self._contacts_rebound()
        self._outputs = None

    # ---- increments ----
    @property
    def _may_snap(self) -> bool:
        moves = self.dynamic and not self._static_phase
        return not moves and (any(group.law.finite for group in self._points.groups) or self._maybe_indefinite()
                              or any(getattr(contact, 'curved', False) for contact in self.contacts))

    def _watched(self, start, end, increment):
        """increment(start, end) with a look at what it did (module header) -> its Jump or None; NotConverged leaves
        the trace for the error text (_limit_text)."""
        self._trace = trace = IncrementTrace()
        self._unstable_here = False
        if not self._may_snap:
            increment(start, end)
            self._largest_curvature = max(self._largest_curvature, trace.curvature or 0.0)
            return None
        before = self._static_state()
        increment(start, end)
        if trace.curvature is None:
            return None
        if self._points.anneals(before['_rise'], self._rise):   # lost strength: a jump that is no snap
            self._trace, self._last_curvature = None, trace.curvature
            return None
        self._trace = None
        self._unstable_here = self._is_unstable()
        fell = 0.0 < self._last_curvature > JUMP_RATIO * trace.curvature
        self._last_curvature = trace.curvature
        self._largest_curvature = max(self._largest_curvature, trace.curvature)
        length = float(np.linalg.norm(self._u - before['_u']))
        if not (trace.negative or fell or length > JUMP_RATIO * trace.prediction):
            return None
        if self._known_snap and not self._ramps:
            return Jump(0.0, 1.0, before, None, False)
        after = self._static_state()
        counts = self.n_increments, self.system.n_solves
        try:
            return self._bisected(before, after, start, end)
        finally:
            self._put_state(after)
            self.n_increments, self.system.n_solves = counts

    def _bisected(self, before, after, start, end):
        """locate_jump of the increment [start, end] (load factors, times or shares of a continued sweep)."""
        begin, final, times = self._increment_inputs(start, end, before)
        duration = times[1] - times[0]

        def advance(state, low, high):
            self._put_state(state)
            self.n_snap_checks += 1
            try:
                self._input_increment(begin.blended(final, low), begin.blended(final, high),
                                      times[0] + high * duration, (high - low) * duration, relaxed=self._ramps)
            except (NotConverged, ValueError):   # ValueError: contact rounds that do not settle
                return None
            return self._static_state()

        jump = locate_jump(advance, before, after, self._distance)
        return jump if jump is not None and self._is_large(jump) else None

    @staticmethod
    def _distance(first, second) -> float:
        return float(np.abs(second['_u'] - first['_u']).max(initial=0.0))

    def _is_large(self, jump) -> bool:
        size = float(np.abs(jump.after['_u']).max(initial=0.0))
        return self._distance(jump.before, jump.after) >= SMALLEST_JUMP * size

    def _increment_inputs(self, start, end, before) -> tuple:
        """(inputs at the start, at the end, (time at the start, at the end)) of an increment."""
        t = self._load_time if self._ramps else 0.0
        if self._branch_ends is not None:
            begin, final = self._branch_ends
            return (begin.blended(final, start), begin.blended(final, end),
                    (self._branch_time(start), self._branch_time(end)))
        if self.stepping:
            final = self._inputs(end)
            return (final.unloaded if before['_at_reference'] else self._inputs(start)), final, (start, end)
        return self._inputs(t, start), self._inputs(t, end), (t, t)

    # ---- texts ----
    def _place(self, value) -> str:
        """Where a solve stands: a load factor or a time."""
        return f'load factor {value:.4g}' if self._ramps else f't = {value:.5g} s'

    def _place_value(self, value) -> float:
        """The number _place shows."""
        return value

    def _tell_jump(self, jump, start, end) -> None:
        if not self._ramps:
            self._snaps_told += 1
            if self._snaps_told > TOLD_SNAPS:
                return
        difference = (jump.after['_u'] - jump.before['_u']).reshape(-1, self.system.components)
        size = np.linalg.norm(difference, axis=1)
        moved = difference[int(np.argmax(size))]
        names = ', '.join(f'u_{axis} {value:+.3g}' for axis, value in zip('xyz', moved))
        low, high = (start + share * (end - start) for share in (jump.low, jump.high))
        check = model_check_of(self.domain)
        if jump.left:
            check.warn(f'{self._label()}: the step from {self._place(start)} to {self._place(end)} left the '
                       f'equilibrium it came from and landed on another one, up to {size.max():.3g} m away ({names} m)',
                       'the first one still exists there, so a slowly loaded body would not have moved to it; use '
                       'smaller steps (load_steps, time_step)')
            return
        check.warn(f'{self._label()}: snap-through: at about {self._place(0.5 * (low + high))} (between '
                   f'{self._place_value(low):.6g} and {self._place_value(high):.6g}) the equilibrium ends and the '
                   f'solid jumps by up to {size.max():.3g} m ({names} m) to another one',
                   'the states after it are static equilibria too, but the motion in between is not computed, and a '
                   'structure with several other equilibria may land on a different one. ' + self._snap_remedies()
                   + ('. Further snaps of this run are not told' if self._snaps_told == TOLD_SNAPS else ''))

    def _snap_remedies(self) -> str:
        return ('A load_path study follows the whole path with its unstable part (elastic and hyperelastic laws), a '
                'prescribed displacement instead of the load holds the body all the way, a time_dependent study with '
                'time_integration newmark or generalized_alpha computes the jump (initial_state static_equilibrium '
                'starts it at rest under the loads of t = 0)')

    def _is_unstable(self) -> bool:
        """Whether the state of the last tangent is an unstable equilibrium (module header); False once told."""
        if (self._unstable_told or self._unsymmetric_load or self._maybe_indefinite()
                or getattr(self.system, 'iterative', False)   # its CG refuses an indefinite tangent
                or not any(group.law.finite for group in self._points.groups)
                or any(getattr(contact, 'curved', False) and not hasattr(contact, 'follows')
                       for contact in self.contacts)):
            return False
        return negative_curvature(self.system.solve_last_tangent, int(np.count_nonzero(self.system.free)))

    def _tell_unstable(self, value) -> None:
        """Tell once that the state an increment ended at, now kept, is unstable."""
        if self._unstable_here:
            self._unstable_told, self._unstable_here = True, False
            model_check_of(self.domain).warn(
                f'{self._label()}: the equilibrium at {self._place(value)} is unstable (its stiffness has a negative '
                'direction)', 'the structure has passed a buckling load or a limit point; a real one leaves such a '
                'state at the smallest disturbance. Give the shape or the load a small imperfection to follow the '
                'buckled form, or use a load_path study, which counts the unstable motions of every state')

    def _limit_text(self, start) -> str:
        """What to say of a ramp that failed at `start` with the smallest step: '' unless it stands at a limit point."""
        trace = self._trace
        if self.dynamic and not self._static_phase:   # with inertia there is a next state beyond every static one
            return ''
        if trace is None or trace.curvature is None or not self._largest_curvature > 0.0:
            return ''
        if not self._ramps and any(group.model in RATE_LAWS for group in self._points.groups):
            return ''   # a flowing body is soft over a long step: a shorter one does help
        if trace.curvature > LIMIT_CURVATURE * self._largest_curvature:
            return ''
        ways = (self._snap_remedies() if self._may_snap else 'A prescribed displacement instead of the load holds the '
                'body all the way')
        return (f'the solid has no static state near the last one beyond {self._place(start)}: it snaps, buckles or '
                f'collapses there (its stiffness against the load has fallen to '
                f'{max(100.0 * trace.curvature / self._largest_curvature, 0.0):.2g} % of its largest value), and '
                f'smaller steps cannot help. {ways}')
