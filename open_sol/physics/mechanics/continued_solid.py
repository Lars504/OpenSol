"""Hysteresis of the nonlinear solids (nonlinear_solid.py, nonlinear_solid3d.py): ContinuedSolid, their part that starts
a stationary solve from the converged state of the previous sweep value (SweepSpec.continue_previous,
solver_hooks.ContinuedSweepSolver) and passes a snap-through, there and in a quasi-static time step, by a damped
motion. Host numpy."""
# The branch: the state of the previous value (displacement, inelastic strains, contact and friction states, interface
# damage) with the inputs it balances (snap_through.EquilibriumInputs), and the inputs of this value. They run in a
# straight line from one to the other over load_steps increments, halved up to max_cuts times where Newton fails and
# growing back. Every solve of the same value (coupling iterations) starts from the previous value's state again, never
# from the last iteration's, so what it adds to the history counts once. No extrapolation, no cold ramp: a value that
# cannot be reached raises.
# A snap: where the equilibrium ends (no Newton solution at the smallest increment, or a jump that locate_jump proves),
# the body moves on as if it were strongly damped: sigma M (u - u0) = f_ext - f_int(u) in steps from the last static
# state, backward Euler with M the mass matrix at density 1 and sigma = viscosity / step. Each step is an ordinary
# increment (contact, history), refused where K + sigma M is not positive definite, so it cannot skip to a branch
# across a barrier; sigma falls while the steps converge and rises where they do not. The motion runs downhill in
# energy and ends in the stable state a slow, heavily damped body reaches; a lightly damped one may overshoot into
# another. A last plain Newton solve without damping must stay there.
# A step that landed on another equilibrium although its own still exists (Jump.left) is taken back and repeated with
# smaller increments.
# A quasi-static time step that meets a snap does the same (_step_march): the rest of the step is the line
# (_branch_times: the time along it, which creep and relaxation see), the damped motion takes no time. Close to the end
# of the equilibrium, where Newton fails, the motion itself walks on: it stays with the equilibrium as long as there is
# one. A repeated step (coupling.threshold_switch) whose snap is known goes to its end in one motion;
# the repeat that stays is searched for the moment of its own snap (accept_step), which is the one that is told.
import math
from types import SimpleNamespace

import numpy as np

from ...core.picklable_error import PicklableError
from .snap_through import RATE_LAWS, TOLD_SNAPS, IncrementTrace, Jump, NotConverged

FLOW_STEPS = 400            # damped steps of one snap at most
FLOW_FASTER, FLOW_SLOWER = 1.0 / 3.0, 5.0   # factor of sigma after an easy / a refused step
EASY_ITERATIONS = 6         # Newton iterations of a step after which the next one is longer
SETTLED = 0.02              # step / distance moved below which the plain Newton solve is tried
JUMP_GROWTH = 5.0           # change of a motion against the one before, of at most twice its length: a jump
LAST_STEP = 0.1             # distance / distance moved the plain solve may go
_SETTINGS = ('point', 'normal', 'axis')   # arrays of a contact that are settings, beside its numbers and names
_FUNCTIONS = ('motion', 'pressure', 'thermal', 'check')   # attributes of a contact that belong to its own model


class SnapAhead(PicklableError, Exception):
    """The equilibrium ends in the increment [start, end] of a quasi-static time step (_step_march goes over it);
    before: the state at `start`, jump: where, None: Newton fails (reason)."""

    def __init__(self, start, end, before, jump=None, reason=''):
        super().__init__(reason)
        self.start, self.end, self.before, self.jump, self.reason = start, end, before, jump, reason


class DampedStep:
    """The `dynamic` of one damped increment from the present state of a solid (nonlinear_solid._newton): the force
    sigma M (u - u0) and its stiffness sigma M."""
    weight, inertial, largest_error = 1.0, False, None

    def __init__(self, solid, sigma):
        self._solid, self._sigma, self._start = solid, float(sigma), solid._u

    def terms(self, displacement) -> tuple:
        force = self._sigma * (self._solid._unit_mass()[1] @ (displacement - self._start))
        return force, None, None, 0.0

    @property
    def base_data(self) -> np.ndarray:
        return self._sigma * self._solid._unit_mass()[0]


class ContinuedSolid:
    """NonlinearSolidPhysics's part (module header)."""

    _branch = None       # SimpleNamespace(state, inputs, parameter, start, end): the previous sweep value
    _branch_ends = None  # (inputs at the previous value, inputs of this one) of the running solve
    _branch_times = None # (start, end) [s] of the line where it is an increment of a time step, else None
    _untold_step = None  # (start, end) of a step that went over a known snap in one motion
    _known_snap = False  # the snap of the running time step need not be located again
    _flow_mass = None    # (pattern, data, CSR): _unit_mass
    n_flow_steps = 0     # damped steps of the snaps

    # ---- solver_hooks.ContinuedSweepSolver ----
    def continued_state(self) -> dict:
        """The converged stationary state with the inputs it balances, for the next sweep value."""
        if self.stepping or not self._solved:
            raise ValueError(f'{self._label()}: a continued sweep needs a converged stationary solve')
        return {'state': self._static_state(), 'inputs': self._inputs(self._load_time),
                'model': self._continued_model()}

    def continue_from(self, carried, parameter, start, end) -> None:
        """Every stationary solve of this build starts from the state `carried` of the sweep value `start` (parameter:
        name of the swept parameter, end: this value); ValueError for what cannot carry over."""
        if self.stepping:
            raise ValueError(f'{self._label()}: a continued sweep goes on between stationary solves')
        self._refuse_changes(carried['model'], parameter)
        state = dict(carried['state'])
        # the functions of this model (obstacle motions, pressures) on the contact states of the previous one
        state['contacts'] = [{**{name: value for name, value in before.items() if name not in _FUNCTIONS},
                              **{name: vars(contact)[name] for name in _FUNCTIONS if name in vars(contact)}}
                             for contact, before in zip(self.contacts, state['contacts'])]
        self._branch = SimpleNamespace(state=state, inputs=carried['inputs'], parameter=parameter, start=float(start),
                                       end=float(end))

    def _continued_model(self) -> dict:
        """What must be the same in the next value: {text: value}."""
        model = {'its elements or supports': self.system.free.copy(),
                 'its thermal expansion': self._expansion_coefficients()}
        for index, group in enumerate(self._points.groups):
            values = {name: value for name, value in group.parameters.__dict__.items()}
            sample = self.reference_temperature + np.array([0.0, 1.0, 100.0])
            values.update({name: np.broadcast_to(function(sample), 3) for name, function in group.factors.items()})
            values.update(model=group.model, elements=group.elements)
            for name, value in values.items():
                model[f"{name} of {group.label}" + (f' (part {index + 1})' if index else '')] = value
        for contact in self.contacts:
            for name, value in vars(contact).items():
                if name in _SETTINGS or (not name.startswith('_') and name != 'time' and isinstance(
                        value, (bool, int, float, str, tuple))):
                    model[f"{name} of '{contact.name}'"] = value
            model[f"the kind of '{contact.name}'"] = type(contact).__name__
            law = getattr(contact, 'law', None)
            if law is not None:
                model[f"the law of '{contact.name}'"] = tuple(sorted((name, value) for name, value in vars(law).items()
                                                                     if isinstance(value, (int, float, str))))
        return model

    def _refuse_changes(self, before, parameter) -> None:
        now = self._continued_model()

        def same(first, second):
            if hasattr(first, 'tangent') and hasattr(second, 'tangent'):   # PointStiffness
                return np.array_equal(np.asarray(first.tangent()), np.asarray(second.tangent()))
            try:
                return bool(np.array_equal(np.asarray(first), np.asarray(second)))
            except ValueError:   # ragged tuples
                return first == second
        changed = [text for text in {**before, **now}
                   if text not in before or text not in now or not same(before[text], now[text])]
        if changed:
            raise ValueError(f"{self._label()}: the sweep over '{parameter}' changes {', '.join(changed[:4])}"
                             + (f' and {len(changed) - 4} more' if len(changed) > 4 else '')
                             + '; a state cannot be carried over to another body. A continued sweep '
                             '(continue_previous) changes loads, prescribed displacements, temperatures and obstacle '
                             'displacements only (an obstacle: move it by its displacement, not by its position)')

    # ---- solve ----
    def _continued_solve(self, t) -> None:
        """From the previous value's state to the inputs at t (module header)."""
        branch = self._branch
        final = self._inputs(t)   # before the state: its obstacles are still this model's
        self._put_state(branch.state)
        self._forget_snaps()
        self._at_reference = False
        self._branch_ends = begin, final = branch.inputs, final
        self._walk(0.0, 1.0 / self.load_steps)
        self._branch_ends = self._flow_mass = None

    def _walk(self, position, base) -> None:
        """Along the line from `position` to its end in steps of at most `base`, snaps passed."""
        smallest = base * 0.5 ** self.max_cuts * (1.0 + 1e-9)
        step = base
        while position < 1.0:
            end = position + step
            end = 1.0 if end > 1.0 - 1e-9 else end
            before = self._static_state()
            reason = ''
            try:
                jump = self._watched(position, end, self._branch_increment)
            except NotConverged as exc:
                self._put_state(before)
                if step > smallest:
                    self.n_step_cuts += 1
                    step *= 0.5
                    continue
                jump, reason = Jump(0.0, 1.0, before, None, False), str(exc)
            if jump is None:
                self._tell_unstable(end)
                position, step = end, min(base, 2.0 * step)
                continue
            low, high = (position + share * (end - position) for share in (jump.low, jump.high))
            self._put_state(jump.before)
            if jump.left and high - low >= smallest * 1e-3:
                position, step = low, high - low
                continue
            self._let_go(jump.before, low, high, reason)
            position, step = high, base

    def _let_go(self, before, low, high, reason) -> None:
        """The damped motion from the last static state `before` at `low`, under the inputs at `high`, and its line."""
        self._flow(high, reason)
        jump = Jump(0.0, 1.0, before, self._static_state(), False)
        if self._is_large(jump):   # else the same equilibrium, on which Newton was slow so close to its end
            self._tell_jump(jump, low, high)

    def _step_march(self, start, end) -> None:
        """The quasi-static increments of a time step or a part of it, over a snap."""
        rates = any(group.model in RATE_LAWS for group in self._points.groups)   # they see the time of the increments
        self._known_snap = not rates and (start == self._told_start or self._snaps_told >= TOLD_SNAPS)
        try:
            self._march(start, end, 0, self._quasi_static_increment)
        except SnapAhead as snap:
            begin, final, _ = self._increment_inputs(snap.start, end, snap.before)
            self._branch_ends, self._branch_times = (begin, final), (snap.start, end)
            try:
                self._pass_snap(snap, start, end)
            finally:
                self._branch_ends = self._branch_times = self._flow_mass = None

    def _pass_snap(self, snap, step_start, end) -> None:
        """From the increment [snap.start, snap.end] in which the equilibrium ends to the end of the line."""
        share = (snap.end - snap.start) / (end - snap.start)
        if self._known_snap:
            self._put_state(snap.before)
            self._at_reference = False
            self._flow(1.0, snap.reason)
            if self._snaps_told < TOLD_SNAPS:
                self._untold_step = step_start, end
            return
        low, high, before = 0.0, share, snap.before
        if snap.jump is not None:
            low, high, before = snap.jump.low * share, snap.jump.high * share, snap.jump.before
        last = math.inf
        while True:
            self._put_state(before)
            self._at_reference = False
            self._flow(high, snap.reason)
            jump = Jump(0.0, 1.0, before, self._static_state(), False)
            change = self._distance(before, jump.after)
            if self._is_large(jump) and (last == math.inf or change > JUMP_GROWTH * last):
                self._tell_jump(jump, low, high)
                self._told_start = step_start
                break
            if high >= 1.0:   # the equilibrium goes on to the end: Newton was slow so close to a limit
                return
            low, high, before, last = high, min(high + 2.0 * (high - low), 1.0), jump.after, change
        if high < 1.0:
            self._walk(high, 1.0 - high)

    def _branch_time(self, share) -> float:
        """Time at `share` of the line."""
        if self._branch_times is None:
            return self._load_time
        start, end = self._branch_times
        return start + share * (end - start)

    def _branch_increment(self, start, end) -> None:
        begin, final = self._branch_ends
        time = self._branch_time(end)
        self._input_increment(begin.blended(final, start), begin.blended(final, end), time,
                              time - self._branch_time(start), relaxed=self._ramps)

    # ---- the damped motion of a snap ----
    def _flow(self, share, reason) -> None:
        """From the last static state to the one the damped body reaches under the inputs at `share`."""
        begin, final = self._branch_ends
        inputs, t = begin.blended(final, share), self._branch_time(share)
        origin = self._u
        free = self.system.free
        volume = float(self._assembler.point_weights().sum())
        sigma = largest = max(self._largest_curvature, 1e-300) * np.count_nonzero(free) / volume
        self._trace = None
        tried = math.inf
        for _ in range(FLOW_STEPS):
            before = self._static_state()
            iterations = self.n_newton_iterations
            try:
                self._input_increment(inputs, inputs, t, relaxed=self._ramps, dynamic=DampedStep(self, sigma))
            except NotConverged as exc:
                self._put_state(before)
                sigma *= FLOW_SLOWER
                if sigma > 1e9 * largest:
                    reason = str(exc)
                    break
                continue
            self.n_flow_steps += 1
            moved = float(np.linalg.norm(self._u - origin))
            change = float(np.linalg.norm(self._u - before['_u']))
            if change <= SETTLED * moved and sigma < 0.1 * tried:   # at rest, or slow where the equilibrium just ended
                if self._at_rest(inputs, t, moved):
                    self._last_curvature = 0.0
                    return
                tried = sigma
            if self.n_newton_iterations - iterations <= EASY_ITERATIONS:
                sigma *= FLOW_FASTER
        advice = 'The branch of the continued sweep breaks here' if self._ramps else self._snap_remedies()
        raise RuntimeError(f'{self._label()}: no static state found at about {self._place(share)}: the equilibrium the '
                           f'body followed ends there and its damped motion does not come to rest in {FLOW_STEPS} '
                           f'steps ({reason or "still moving"}). {advice}')

    def _at_rest(self, inputs, t, moved) -> bool:
        """The plain Newton solve from the damped state: kept when it converges close by to a stable state."""
        before = self._static_state()
        self._trace = trace = IncrementTrace()
        try:
            self._input_increment(inputs, inputs, t, relaxed=self._ramps)
            if not trace.negative and float(np.linalg.norm(self._u - before['_u'])) <= LAST_STEP * moved:
                return True
        except NotConverged:
            pass
        finally:
            self._trace = None
        self._put_state(before)
        return False

    def _unit_mass(self) -> tuple:
        """(pattern data, host CSR) of the mass matrix at density 1 on the present tangent pattern, which a contact
        search at the start of an increment may have rebuilt."""
        pattern = self._assembler.pattern
        if self._flow_mass is None or self._flow_mass[0] is not pattern:
            data = self._assembler.mass_data(np.asarray(self._solid, dtype=np.float64))
            self._flow_mass = (pattern, data, pattern.full(data))
        return self._flow_mass[1:]

    def _place_value(self, value) -> float:
        branch = self._branch
        if self._branch_times is not None:
            return self._branch_time(value)
        if branch is None or self._branch_ends is None:
            return super()._place_value(value)
        return branch.start + value * (branch.end - branch.start)

    def _place(self, value) -> str:
        branch = self._branch
        if self._branch_times is not None:
            return super()._place(self._branch_time(value))
        if branch is None or self._branch_ends is None:
            return super()._place(value)
        way = 'up' if branch.end > branch.start else 'down' if branch.end < branch.start else 'on'
        return (f'{branch.parameter} = {self._place_value(value):.5g} on the way {way} from {branch.start:g} to '
                f'{branch.end:g}')
