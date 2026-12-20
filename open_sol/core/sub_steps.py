"""Sub-step loop of the implicit transient field solvers with an optional external circuit (core.circuit FieldCircuit):
SubStepLoop (a mixin: `_run_sub_steps(controller, t_end)` over the solver's hooks), start_controller (the StepController
of a new run of sub-steps, from the circuit's committed time), landing_dt, FieldNotConverged and the attempt limits.
One loop for electric_currents_transient, magnetic_fields_transient (2D, 3D) and magnetic_fields_h_transient (2D, 3D);
the circuit-only reference loop is core.circuit_transient.simulate_transient.

Per attempt: dt = StepController.propose(t_end, breakpoints) (the solver's _sub_step_breakpoints, plus an interpolated
switching time being retaken to); with a circuit its stage coefficients for (dt, previous) and its stage time; the
solver's _attempt (no committed state changes); a field / circuit Newton failure (FieldNotConverged,
CircuitNotConverged) retakes shorter (newton_failed); a circuit switching event 'inside' the step retakes it to land on
the event, one at its 'start' flips the switches first (restart); adaptive steps are judged on _sub_step_error except
the unjudged ones (_sub_step_unjudged: the first from rest); switches flipped at the commit restart, and with
RESTART_AFTER_FIRST an unjudged adaptive step too (its history point is a rest state the sources need not hold).
Adaptive controllers run on the dt ladder max_step / 2^k (StepController ladder) so the solvers' c0 / dt operator caches
recur. Host floats only."""
import numpy as np

from .circuit import TIME_MATCH, CircuitNotConverged
from .time_stepping import LAND_FRACTION, StepController

MAX_STEP_ATTEMPTS = 100_000   # step attempts per call of _run_sub_steps
MAX_EVENT_RETAKES = 64        # consecutive switching-event retakes at one time (= circuit_transient.MAX_RETAKES)


class FieldNotConverged(RuntimeError):
    """The field's nonlinear loop of one sub-step failed (Newton, a line search, a model needing too many
    sub-increments): the sub-step is retaken shorter."""


def landing_dt(start, t_new) -> float:
    """dt with start + dt == t_new in floating point when one exists (a step landing on an ideal source edge must
    evaluate the drive exactly there, its old level; the circuit's stage time is its committed time + dt)."""
    dt = t_new - start
    reached = start + dt
    if reached != t_new:
        dt += t_new - reached
    return dt


def controller_at(controller, t) -> bool:
    """`controller` (or None) stands at time t (within the landing tolerance): it carries on."""
    return controller is not None and abs(controller.t - t) <= LAND_FRACTION * max(abs(t), controller.min_step)


def start_controller(t, circuit, scheme, time_step, adaptive, label) -> StepController:
    """A new StepController (restart: backward Euler first; adaptive on the dt ladder) reset at t, or at the circuit's
    committed time when that matches t within TIME_MATCH (bitwise, so stage times land exactly). RuntimeError when the
    circuit has committed steps at another time (before its first step its reset state moves to the field's start)."""
    start = t
    if circuit is not None:
        committed = circuit.system.time
        if abs(committed - t) <= TIME_MATCH * max(abs(t), time_step):
            start = committed
        elif circuit.history:
            raise RuntimeError(f'{label}: the step starts at t = {t:.12g} s but the external circuit is committed at '
                               f't = {committed:.12g} s')
    controller = StepController(scheme, time_step, adaptive=adaptive, ladder=adaptive, label=label)
    controller.reset(start)
    return controller


class SubStepLoop:
    """Mixin of the sub-step loop (module header). The solver provides `circuit` (FieldCircuit or None),
    `time_scheme`, `adaptive_time_step`, `time_tolerance`, `_label()`, `_attempt(time, dt, previous, coefficients)`,
    `_discard(attempt)` (drops the attempt; the circuit's pending step too where the solver keeps it), `_accept(attempt)
    -> switches flipped` and `_sub_step_error(attempt, previous, order)` (the local error norm, 1 = on tolerance); the
    other hooks have defaults."""

    RESTART_AFTER_FIRST = True   # an unjudged adaptive step is followed by a restart

    def _sub_step_breakpoints(self, start, t_end):
        """Times in (start, t_end] the steps land on (restart after each): the circuit's."""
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

    def _sub_step_restarted(self) -> None:
        """The committed point became a restart point (switches flipped at the start of a step)."""

    def _sub_step_accepted(self, attempt, restart) -> None:
        """After _accept: `restart` whether the committed point is a restart point."""

    def _run_sub_steps(self, controller, t_end) -> None:
        """Sub-steps from controller.t to t_end (module header)."""
        circuit = self.circuit
        scheme, adaptive = self.time_scheme, self.adaptive_time_step
        label = self._label()
        event_times = []
        attempts = retakes = 0
        last_failure = ''
        while t_end - controller.t > LAND_FRACTION * max(abs(controller.t), controller.min_step):
            start = controller.t
            attempts += 1
            if attempts > MAX_STEP_ATTEMPTS:
                raise RuntimeError(f'{label}: {MAX_STEP_ATTEMPTS} sub-step attempts at t = {start:.9g} s of the step '
                                   f'to {t_end:.9g} s ({controller.counters()})')
            upcoming = self._sub_step_breakpoints(start, t_end)
            if event_times:
                upcoming = np.concatenate((np.asarray(upcoming, dtype=np.float64).ravel(), event_times))
            try:
                controller.propose(t_end, upcoming)
            except RuntimeError as exc:
                hint = f'; last failure: {last_failure}' if last_failure else ''
                raise RuntimeError(f'{label}: the step to t = {t_end:.9g} s stopped at t = {start:.9g} s: '
                                   f'{exc}{hint}') from None
            t_new = controller.pending_step[1]
            dt = landing_dt(start, t_new)
            previous = self._sub_step_previous(controller)
            order = 1 if previous is None else controller.order
            coefficients = None
            if circuit is not None:
                coefficients = circuit.stage_coefficients(scheme, dt, previous, 0, start=start)
                t_new = coefficients.time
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
                event = circuit.switch_event()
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
            event_times = []
            retakes = 0
            last_failure = ''
