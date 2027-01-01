"""Sub-step loop of the implicit transient field solvers with an optional external circuit (core.circuit FieldCircuit):
SubStepLoop (a mixin: `_run_sub_steps(controller, t_end)` over the solver's hooks), start_controller (the StepController
of a new run of sub-steps, from the circuit's committed time and capped for its transmission lines), the checks of the
step settings (check_time_tolerance, check_step_control), FieldNotConverged and the attempt limits.
One loop for electric_currents_transient, magnetic_fields_transient (2D, 3D) and magnetic_fields_h_transient (2D, 3D);
the circuit-only reference loop is core.circuit_transient.simulate_transient.

Per attempt: dt = StepController.propose(t_end, breakpoints) (the solver's _sub_step_breakpoints, plus an interpolated
switching time being retaken to); with a circuit its stage coefficients for (dt, previous) at the step's end; the
solver's _attempt (no committed state changes); a field / circuit Newton failure (FieldNotConverged,
CircuitNotConverged) retakes shorter (newton_failed); a circuit switching event 'inside' the step retakes it to land on
the event, one at its 'start' flips the switches first (restart); adaptive steps are judged on _sub_step_error except
the unjudged ones (_sub_step_unjudged: the first from rest); switches flipped at the commit restart, and with
RESTART_AFTER_FIRST an unjudged adaptive step too (its history point is a rest state the sources need not hold).
The callers accumulate their step ends (t + dt), so a corner meant to lie on one may be a rounding error off it: a
corner within the landing tolerance of t_end, on either side, counts as t_end and restarts. The step keeps its length to
t_end (dt, and with it c0 / dt and the kept factors, recurs) and only evaluates its drives on the corner (_end_landing).
Adaptive controllers run on the dt ladder max_step / 2^k (StepController ladder) so the solvers' c0 / dt operator caches
recur. Host floats only."""
import numpy as np

from .circuit import TIME_MATCH, CircuitNotConverged
from .model_check import model_check_of
from .solver_base import ONE_LONG_STEP, SUB_STEPS
from .time_stepping import LAND_FRACTION, StepController

MAX_STEP_ATTEMPTS = 100_000   # step attempts per call of _run_sub_steps
MAX_EVENT_RETAKES = 64        # consecutive switching-event retakes at one time (= circuit_transient.MAX_RETAKES)
MAX_TIME_TOLERANCE = 0.5     # largest time_tolerance of the solvers (check_time_tolerance)
LOOSE_TIME_TOLERANCE = 0.1   # adaptive steps with a larger one warn (check_step_control): errors of the solution's size


class FieldNotConverged(RuntimeError):
    """The field's nonlinear loop of one sub-step failed (Newton, a line search, a model needing too many
    sub-increments): the sub-step is retaken shorter."""


def _end_landing(breakpoints, start, t_end, tolerance) -> tuple:
    """(evaluation time of a step that ends at t_end, breakpoints) of the sub-steps to t_end: breakpoints within
    `tolerance` of t_end become t_end itself, and the step evaluates its drives on the first of them when that lies
    before t_end. Just past an ideal edge t_end would read the new level at the end of a step that belongs to the old
    one; just before the edge the old level holds at t_end, and the next step's propose passes the corner."""
    points = np.asarray(breakpoints, dtype=np.float64).ravel()
    near = (points >= t_end - tolerance) & (points > start + tolerance)
    if not near.any():
        return t_end, points
    return min(t_end, float(points[near].min())), np.append(points[~near], t_end)


def check_time_tolerance(label, time_tolerance) -> float:
    """time_tolerance, in (0, MAX_TIME_TOLERANCE] (else ValueError)."""
    if not 0.0 < time_tolerance <= MAX_TIME_TOLERANCE:
        raise ValueError(f'{label}: time_tolerance must be in (0, {MAX_TIME_TOLERANCE:g}], got {time_tolerance}')
    return float(time_tolerance)


def check_step_control(solver, needs_circuit) -> None:
    """Warnings of adaptive_time_step: needs_circuit (the solver measures the step error on the external circuit only)
    without a circuit: every step is time_step; else a time_tolerance above LOOSE_TIME_TOLERANCE."""
    if not solver.adaptive_time_step:
        return
    label = solver._label()
    warn = model_check_of(solver.domain).warn
    if needs_circuit and solver.circuit is None:
        warn(f'{label}: adaptive_time_step has no effect without an external circuit (the step error is measured on '
             "the circuit and its coils' flux linkages)", 'every step is time_step and its error is not checked: '
             'choose time_step small enough for the drives and eddy currents')
    elif solver.time_tolerance > LOOSE_TIME_TOLERANCE:
        warn(f'{label}: time_tolerance {solver.time_tolerance:g} is above {LOOSE_TIME_TOLERANCE:g}', 'the adaptive '
             'steps may leave local errors of that relative size in each step, so the result can be far off; compare '
             'with a smaller tolerance')


def controller_at(controller, t) -> bool:
    """`controller` (or None) stands at time t (within the landing tolerance): it carries on."""
    return controller is not None and abs(controller.t - t) <= LAND_FRACTION * max(abs(t), controller.min_step)


def start_controller(t, circuit, scheme, time_step, adaptive, label) -> StepController:
    """A new StepController (restart: backward Euler first; adaptive on the dt ladder) reset at t, or at the circuit's
    committed time when that matches t within TIME_MATCH (bitwise, so stage times land exactly). A circuit with
    transmission lines caps the steps at time_step / n (CircuitSystem.capped_step). RuntimeError when the circuit
    has committed steps at another time (before its first step its reset state moves to the field's start)."""
    start = t
    if circuit is not None:
        committed = circuit.system.time
        if abs(committed - t) <= TIME_MATCH * max(abs(t), time_step):
            start = committed
        elif circuit.history:
            raise RuntimeError(f'{label}: the step starts at t = {t:.12g} s but the external circuit is committed at '
                               f't = {committed:.12g} s')
    longest = time_step if circuit is None else circuit.system.capped_step(time_step, ladder=adaptive)
    controller = StepController(scheme, longest, adaptive=adaptive, ladder=adaptive, label=label)
    controller.reset(start)
    return controller


def change_time_step(solver, time_step) -> None:
    """PhysicsSolver.set_time_step of a solver with the sub-step loop: its time_step, and the kept controller
    (solver._controller) goes on with it, restarted where the step grows too much for its history."""
    solver.time_step = float(time_step)
    controller, circuit = solver._controller, solver.circuit
    if controller is None:
        return
    longest = (solver.time_step if circuit is None
               else circuit.system.capped_step(solver.time_step, ladder=solver.adaptive_time_step))
    if controller.change_max_step(longest) and not controller.restart:
        controller.mark_restart()
        solver._sub_step_restarted()


class SubStepLoop:
    """Mixin of the sub-step loop (module header). The solver provides `circuit` (FieldCircuit or None),
    `time_scheme`, `adaptive_time_step`, `time_tolerance`, `_label()`, `_attempt(time, dt, previous, coefficients)`,
    `_discard(attempt)` (drops the attempt; the circuit's pending step too where the solver keeps it), `_accept(attempt)
    -> switches flipped` and `_sub_step_error(attempt, previous, order)` (the local error norm, 1 = on tolerance); the
    other hooks have defaults."""

    RESTART_AFTER_FIRST = True   # an unjudged adaptive step is followed by a restart
    on_accepted_step = None      # PhysicsSolver.on_accepted_step

    @property
    def long_step(self) -> str:
        """PhysicsSolver.long_step of a solver that runs the loop only with a circuit; one that always does overrides it
        with SUB_STEPS."""
        return ONE_LONG_STEP if self.circuit is None else SUB_STEPS

    def _sub_step_breakpoints(self, start, t_end):
        """Times in (start, t_end] the steps land on (restart after each): the circuit's. The loop passes a t_end
        that includes its landing tolerance."""
        return () if self.circuit is None else self.circuit.breakpoints(start, t_end)

    def _sub_step_previous(self, controller):
        """The previous step of the scheme's coefficients (None: backward Euler)."""
        return controller.previous_step

    def _sub_step_unjudged(self) -> bool:
        """The next step is accepted without an error judgement: the first from rest."""
        return self.n_steps == 0

    def _sub_step_begin(self):
        """Called before each attempt; its value goes to _sub_step_failed when the attempt raises."""
        return None

    def _sub_step_failed(self, token) -> None:
        """Undo what a failed _attempt left behind (before the circuit's discard)."""

    def _sub_step_event(self):
        """The circuit's SwitchEvent of the pending attempt, None without. A solver whose steps cannot end at an
        'inside' event refuses it here, or returns None: a voltage-controlled switch then flips at the step end
        (commit), a time-controlled one keeps its state at the step's middle."""
        return self.circuit.switch_event()

    def _sub_step_restarted(self) -> None:
        """The committed point became a restart point (switches flipped at the start of a step)."""

    def _sub_step_accepted(self, attempt, restart) -> None:
        """After _accept: `restart` whether the committed point is a restart point."""

    def _run_sub_steps(self, controller, t_end) -> None:
        """Sub-steps from controller.t to t_end (module header)."""
        circuit = self.circuit
        scheme, adaptive = self.time_scheme, self.adaptive_time_step
        label = self._label()
        if circuit is not None and circuit.system.take_restart():   # a switch of the model acted between the steps
            if not controller.restart:
                controller.mark_restart()
            self._sub_step_restarted()
        event_times = []
        attempts = retakes = 0
        last_failure = ''
        tolerance = LAND_FRACTION * max(abs(controller.t), abs(t_end), controller.min_step)
        while t_end - controller.t > tolerance:
            start = controller.t
            attempts += 1
            if attempts > MAX_STEP_ATTEMPTS:
                raise RuntimeError(f'{label}: {MAX_STEP_ATTEMPTS} sub-step attempts at t = {start:.9g} s of the step '
                                   f'to {t_end:.9g} s ({controller.counters()})')
            end_time, upcoming = _end_landing(self._sub_step_breakpoints(start, t_end + tolerance), start, t_end,
                                              tolerance)
            if event_times:
                upcoming = np.concatenate((upcoming, event_times))
            try:
                controller.propose(t_end, upcoming)
            except RuntimeError as exc:
                hint = f'; last failure: {last_failure}' if last_failure else ''
                raise RuntimeError(f'{label}: the step to t = {t_end:.9g} s stopped at t = {start:.9g} s: '
                                   f'{exc}{hint}') from None
            dt, t_new = controller.pending_step
            if t_new == t_end:
                t_new = end_time
            previous = self._sub_step_previous(controller)
            order = 1 if previous is None else controller.order
            coefficients = None
            if circuit is not None:
                # at t_new, not the committed time + dt: an ideal edge there must read its old level (bitwise)
                coefficients = circuit.stage_coefficients(scheme, dt, previous, 0, start=start)._replace(time=t_new)
            unjudged = self._sub_step_unjudged()
            token = self._sub_step_begin()
            try:
                attempt = self._attempt(t_new, dt, previous, coefficients)
            except (FieldNotConverged, CircuitNotConverged) as exc:
                last_failure = str(exc)
                self._sub_step_failed(token)
                if circuit is not None:
                    circuit.discard()
                controller.newton_failed()
                continue
            if circuit is not None:
                event = self._sub_step_event()
                if event is not None and event.at != 'end':
                    self._discard(attempt)
                    controller.discard()
                    retakes += 1
                    if retakes > MAX_EVENT_RETAKES:
                        raise RuntimeError(f'{label}: {retakes} retakes for switching events at t = {start:.9g} s '
                                           f'(switches {", ".join(event.switches)}): the switching time does not '
                                           'settle; a control that hovers at the threshold needs hysteresis (VH), one '
                                           'that crosses it right after a step start without a source corner there (a '
                                           'field-driven jump) a rise time')
                    if event.at == 'inside':
                        event_times = [event.time]
                    else:
                        circuit.flip_switches(event.switches)
                        event_times = []
                        if not controller.restart:
                            controller.mark_restart()
                        self._sub_step_restarted()
                    continue
            if adaptive and not unjudged:
                norm = self._sub_step_error(attempt, previous, order)
                if not controller.judge(norm):
                    last_failure = f'local error norm {norm:.3g} (time_tolerance {self.time_tolerance:g})'
                    self._discard(attempt)
                    continue
            else:
                controller.accept(1.0 if adaptive else None)
            flipped = self._accept(attempt)
            if (flipped or (unjudged and adaptive and self.RESTART_AFTER_FIRST)) and not controller.restart:
                controller.mark_restart()
            self._sub_step_accepted(attempt, controller.restart)
            if self.on_accepted_step is not None and t_end - controller.t > tolerance:
                self.on_accepted_step(controller.t)
            event_times = []
            retakes = 0
            last_failure = ''
