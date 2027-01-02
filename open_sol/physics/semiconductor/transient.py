"""Transient drift-diffusion on the Newton core (host numpy float64): the input waveforms of contacts, gates and
generation (Waveform), and TransientIntegrator, carrier continuity dS/dt + F = 0 (S = DriftDiffusionCore.carrier_storage,
the small-signal M integrated; Poisson stays algebraic) by BDF1, variable-step BDF2 or TR-BDF2 with a Newton solve per
step on the coupled Jacobian + c dS/dx, adaptive steps from a local error estimate of the carriers with step
rejection, breakpoints of the waveforms, and the terminal currents (conduction + displacement: terminal_currents.
step_currents at the contacts, the held-row reactions at the gates)."""
# Step forms (scaled as the Newton system; every stage solves F(x) + c S(x) + h = 0, the time derivative being D(S) = c S +
# h): BDF1 c = 1 / dt, h = -S_n / dt; BDF2 (omega = dt / dt_prev) c = (1 + 2 omega) / ((1 + omega) dt), h = (-(1 + omega)
# S_n + omega^2 / (1 + omega) S_n-1) / dt; TR-BDF2 (gamma = 2 - sqrt 2) a trapezoidal stage to t_n + gamma dt (c = 2 /
# (gamma dt), h = -c S_n - S'_n) and a BDF2 stage on (t_n, t_n + gamma dt, t_n+1) (c = (2 - gamma) / ((1 - gamma) dt), h =
# (-S_g / (gamma (1 - gamma)) + (1 - gamma) S_n / gamma) / dt). The displacement current of a terminal applies the same
# D to the Poisson reaction of its held sites (the D flux out of them minus their charge), and the conduction current is
# the carrier-row reaction of its sites: their sum over all terminals is D of minus the free charge plus D of the free
# charge, 0 up to the Newton tolerance and round-off. The conduction reaction drowns in the round-off of the contact
# at low currents: the recorded currents take the total (conduction + displacement) from every face instead
# (terminal_currents header), with D(u) for the D flux of a face.
# Lattice temperature that moves (before_stage sets the core's inputs of each stage time): the history needs no restart.
# S is what the continuity equation conserves, so D(S) of densities taken at different temperatures is still the rate of
# the carriers that arrived (dS/dT is in it: S has no other memory of T), and the coefficients of F are those of the
# stage. The held cells of a contact then change their charge too (n_i(T), the metal equilibrium of a Schottky contact):
# D(S) of them is conduction current from the metal and joins the terminal's electron and hole currents, which closes
# Kirchhoff's sum again.
# Local error (carriers of the free rows only: the potential is algebraic and may jump with a voltage step): BDF1
# dt^2 [x_n+1, x_n, x_n-1] (divided difference), BDF2 (1 + omega)^2 / (omega (1 + 2 omega)) dt^3 [x_n+1, ..., x_n-2],
# TR-BDF2 2 k dt (S'_n / gamma - S'_g / (gamma (1 - gamma)) + S'_n+1 / (1 - gamma)) / dS/dx (Bank et al. 1985), k =
# (-3 gamma^2 + 4 gamma - 2) / (12 (2 - gamma)); weighted by time_tolerance x the carrier + absolute_density, max norm.
# Right after a start or breakpoint (an input kink or jump) the first step is BDF1 with the pessimistic estimate |x_n+1 -
# x_n| (no history; the derivative before the jump is not that after it); BDF2 needs three points of history.
# External circuit (core.circuit_drive, circuit_drive.CircuitDrive): every stage closes the circuit's stage of the same
# formula (its C, L and device charges by the same c and weights) with the device at the driven terminal voltages, the
# displacement current by D as above, iterated to agreement inside the stage; the local error is the larger of the two,
# a step is committed or dropped for both, and the circuit's corners restart both.
import math
from dataclasses import dataclass, field

import numpy as np

from ...core.circuit import CircuitNotConverged
from ...core.constants import ELEMENTARY_CHARGE
from .drift_diffusion import ContinuationFailed
from .terminal_currents import step_currents

WAVEFORMS = ('constant', 'step', 'pulse', 'sine')
TIME_SCHEMES = ('bdf2', 'bdf1', 'tr_bdf2')
SCHEME_ORDER = {'bdf1': 1, 'bdf2': 2, 'tr_bdf2': 2}
_CIRCUIT_SCHEMES = {'bdf1': 'backward_euler', 'bdf2': 'bdf2', 'tr_bdf2': 'tr_bdf2'}   # core.time_stepping names
TR_GAMMA = 2.0 - math.sqrt(2.0)
_TR_ERROR = (-3.0 * TR_GAMMA ** 2 + 4.0 * TR_GAMMA - 2.0) / (12.0 * (2.0 - TR_GAMMA))
_SAFETY = 0.9
_GROWTH_LIMIT = 2.0          # largest step growth (BDF2 is zero-stable for step ratios below 1 + sqrt 2)
_REJECT_FLOOR = 0.1          # smallest shrink factor of a rejected step
_NEWTON_SHRINK = 0.25        # step factor after a Newton failure
_MIN_STEP_FRACTION = 1e-9    # the run fails below this fraction of max_step
_LAND_FRACTION = 1e-9        # a step within this fraction of the target lands on it
_AUTO_DENSITY_FRACTION = 1e-6   # absolute_density 0: this fraction of core.scale or of the trap density
_PREDICTED_SHARE = 0.5       # Newton iterations from the extrapolated guess before the step retries from the last state


@dataclass(eq=False)
class Waveform:
    """Value of time t [s] of a contact / gate voltage [V] or a generation factor [1]: `base` (a number, or a callable of
    t: an expression of t) shaped by `kind`: 'constant' base(t); 'step' base until switch_time, then linear over
    rise_time to `final` (0: abrupt); 'pulse' `final` from switch_time + rise_time for pulse_width (linear rise and fall
    of rise_time), base outside; 'sine' base + amplitude sin(2 pi frequency max(t - switch_time, 0) + phase [deg])."""
    kind: str = 'constant'
    base: object = 0.0
    final: float = 0.0
    switch_time: float = 0.0
    rise_time: float = 0.0
    pulse_width: float = 0.0
    amplitude: float = 0.0
    frequency: float = 0.0
    phase: float = 0.0

    def __post_init__(self):
        if self.kind not in WAVEFORMS:
            raise ValueError(f'waveform must be one of {WAVEFORMS}, got {self.kind!r}')
        numbers = (self.final, self.switch_time, self.rise_time, self.pulse_width, self.amplitude, self.frequency,
                   self.phase)
        if not all(math.isfinite(float(value)) for value in numbers):
            raise ValueError(f'waveform values must be finite, got {numbers}')
        if self.rise_time < 0.0 or self.pulse_width < 0.0 or self.frequency < 0.0:
            raise ValueError(f'waveform rise_time, pulse_width and frequency must be >= 0, got {self.rise_time}, '
                             f'{self.pulse_width}, {self.frequency}')

    @property
    def varies(self) -> bool:
        """Whether the value can change in time (a callable base, or a shape other than constant)."""
        return callable(self.base) or self.kind != 'constant'

    def base_at(self, t) -> float:
        return float(self.base(t)) if callable(self.base) else float(self.base)

    def __call__(self, t) -> float:
        t = float(t)
        base = self.base_at(t)
        start, rise = self.switch_time, self.rise_time
        if self.kind == 'constant':
            return base
        if self.kind == 'sine':
            angle = 2.0 * math.pi * self.frequency * max(t - start, 0.0) + math.radians(self.phase)
            return base + self.amplitude * math.sin(angle)
        if self.kind == 'step':
            if t <= start:
                return base
            if t >= start + rise:
                return float(self.final)
            return base + (self.final - base) * (t - start) / rise
        # pulse: up over [start, start + rise], flat for pulse_width, down over the next rise
        top, fall = start + rise, start + rise + self.pulse_width
        if t <= start or t >= fall + rise:
            return base
        if t < top:
            return base + (self.final - base) * (t - start) / rise
        if t <= fall:
            return float(self.final)
        return self.final + (base - self.final) * (t - fall) / rise

    def breakpoints(self) -> tuple:
        """Times where the value has a kink or jump (the integrator lands on them and restarts)."""
        start, rise = self.switch_time, self.rise_time
        if self.kind == 'step':
            return (start, start + rise)
        if self.kind == 'pulse':
            return (start, start + rise, start + rise + self.pulse_width, start + 2.0 * rise + self.pulse_width)
        if self.kind == 'sine':
            return (start,)
        return ()


@dataclass(eq=False)
class _Point:
    """One accepted time point: scaled state, stored carriers S (N, 2), held Poisson reactions R per terminal (and the
    contacts' carrier-row reactions), the terminal voltages [V], and the time derivatives D(S), D(R) of the step that
    reached it (None at a (re)start)."""
    t: float
    state: np.ndarray
    stored: np.ndarray
    reactions: np.ndarray
    voltages: np.ndarray              # contacts, then gates
    carrier_reactions: tuple = None   # (electron, hole) carrier-row reactions per contact (scaled)
    rate: np.ndarray = None
    reaction_rate: np.ndarray = None
    traps: np.ndarray = None          # traps: occupation per entry and its rate [1/s] (surface_states)
    trap_rate: np.ndarray = None
    potential_rate: np.ndarray = None   # D(u) per site
    # Poisson reactions of the gate-held sites with carriers and the bound charge per site (None: none, or constant)
    gate_reactions: np.ndarray = None
    gate_rate: np.ndarray = None
    bound: np.ndarray = None
    bound_rate: np.ndarray = None


@dataclass(eq=False)
class TransientRecord:
    """Terminal currents per accepted step [A/m; A in (r, z) or 3D] into the device (drawn half: the physics applies
    the mirror factor): times, per contact (electron, hole, displacement) and per gate the displacement current, and per
    step the larger of |sum of all terminal currents| and the largest error of the contact currents
    (terminal_currents: their sum is 0 by construction without gates) (`sums`) and the largest magnitude of those parts
    (`parts`)."""
    times: list = field(default_factory=list)
    contacts: list = field(default_factory=list)   # (n_contacts, 3) arrays
    gates: list = field(default_factory=list)      # (n_gates,) arrays
    sums: list = field(default_factory=list)
    parts: list = field(default_factory=list)

    def clear(self):
        for values in (self.times, self.contacts, self.gates, self.sums, self.parts):
            values.clear()

    def kirchhoff(self, first=0) -> float:
        """Kirchhoff residual of the steps from index `first`: max of `sums` / the largest current
        part (electron, hole, displacement) of those steps; 0 when every part is 0. On the run's scale, not per step:
        a step's parts may all be near a zero crossing (a sine) or cancel per terminal (conduction against
        displacement), where the conduction currents' round-off floor (a difference of SG terms) is no residual."""
        largest = max(self.parts[first:], default=0.0)
        return max(self.sums[first:]) / largest if largest > 0.0 else 0.0


class TransientIntegrator:
    """Time integration of `core` (a DriftDiffusionCore with set inputs and a converged state at the start time) under
    inputs(t) -> (voltages [V] of the contacts then gates, physical generation per site [1/(m^3 s)]): start(t) once,
    then advance(t_end) any number of times; restart(t) after an input change outside the waveforms (materials, a
    coupled generation) keeps the state and drops the history. With core.circuit_drive the voltages of its terminals are
    the circuit's (inputs' values there are ignored) and start(t) follows a solve with circuit_drive.time = t."""

    def __init__(self, core, inputs, scheme='bdf2', tolerance=1e-3, absolute_density=0.0, initial_step=0.0,
                 max_step=math.inf, breakpoints=(), fixed_step=None):
        if scheme not in TIME_SCHEMES:
            raise ValueError(f'{core.label()}: time_scheme must be one of {TIME_SCHEMES}, got {scheme!r}')
        if not (tolerance > 0.0 and absolute_density >= 0.0 and initial_step >= 0.0 and max_step > 0.0):
            raise ValueError(f'{core.label()}: transient needs time_tolerance > 0, absolute_density >= 0, '
                             f'initial_time_step >= 0 and a time step > 0, got {tolerance}, {absolute_density}, '
                             f'{initial_step}, {max_step}')
        if fixed_step is not None and not fixed_step > 0.0:
            raise ValueError(f'{core.label()}: fixed_step must be > 0, got {fixed_step}')
        self.core = core
        self.inputs = inputs
        self.scheme = scheme
        self.order = SCHEME_ORDER[scheme]
        self.tolerance = float(tolerance)
        self.absolute_density = float(absolute_density)
        self.initial_step = float(initial_step)
        self.drive = core.circuit_drive
        self.max_step = float(max_step) if self.drive is None else min(float(max_step), self.drive.step_limit)
        self.fixed_step = None if fixed_step is None else float(fixed_step)   # tests: no error control
        self.breakpoints = np.unique(np.asarray([value for value in breakpoints if math.isfinite(value)],
                                                dtype=np.float64))
        self.record = TransientRecord()
        self.weights = None   # terminal_currents.ContactWeights of the last step
        self.history = []          # _Point, latest last (at most 3)
        self.t = None
        self.dt = None             # the next step to try
        self.accepted_steps = 0
        self.rejected_steps = 0    # error above the tolerance
        self.failed_newton = 0     # Newton did not converge (also rejected)
        self.restarts = 0
        self.last_error = 0.0
        self._circuit_failure = ''   # message of the last circuit stage that did not converge
        self.on_step = None        # callback(t) after each accepted step (probes)
        # callback(t) before each stage is solved at time t: sets the core's inputs there (a lattice temperature that
        # moves; continuous in time, the same density scale: core.held_scale). None: constant inputs
        self.before_stage = None

    # --- set-up ---------------------------------------------------------------------------------

    def start(self, t) -> None:
        """Begin at time t from the core's converged state (a stationary solve at the inputs of t): records the
        terminal currents there (no displacement)."""
        if self.drive is not None:
            self.drive.start(t)
        self.restart(t)
        self._record(self.history[-1])
        self.dt = None

    def restart(self, t) -> None:
        """Drop the history: the next step starts as BDF1 from the core's state at time t with the initial step (the
        inputs, materials or scale may have changed; the state stays)."""
        core = self.core
        if core.light is not None and core.light.solved:   # its photon balance has no time derivative
            raise ValueError(f"{core.label()}: the photons of a light_emission of mode 'laser' or with longitudinal "
                             "'travelling' have no transient equation: use time_stepping 'quasi_static' or "
                             "(longitudinal 'uniform') a frequency_response study")
        lagged = [name for name, _ in core._lagged_terms()]
        if lagged:   # the stages call _newton directly: the lagged terms of solve() would stay frozen
            raise ValueError(f"{core.label()}: transient time stepping does not update the lagged terms "
                             f"({', '.join(lagged)}) per stage; use time_stepping 'quasi_static' or disable them")
        state = core._require_state().copy()
        self.t = float(t)
        self._terminal_sites()
        _, generation = self.inputs(self.t)
        voltages = np.array(core.converged_state()['voltages'], dtype=np.float64)
        self.history = [self._point(self.t, state, generation / core.scale, voltages)]
        if core.surfaces is not None and core.surfaces.traps is not None:
            occupation = core.trap_occupation   # the converged state's: a restart does not fill the traps
            if occupation is None or occupation.size != core.surfaces.traps.sites.size:
                raise RuntimeError(f'{core.label()}: the traps changed during a transient (another selection or '
                                   'number of levels); start it again')
            self.history[-1].traps = occupation.copy()
        self.dt = None
        self.restarts += 1

    def _terminal_count(self) -> int:
        return len(self.core.contact_names) + len(self.core.gate_names)

    def _terminal_sites(self):
        """Terminal index per site (contacts, then gates after them; -1 elsewhere) of the current pinned set."""
        core = self.core
        terminal = np.full(core.n_cells, -1, dtype=np.int64)
        contacts = core.contact_cells
        terminal[contacts] = core.contact_index[contacts]
        gates = core.gate_cells
        terminal[gates] = len(core.contact_names) + core.gate_index[gates]
        self._terminal = terminal
        self._held = np.flatnonzero(terminal >= 0)
        # free carrier unknowns (the local error is measured there)
        self._free = ~core.pinned[:, 1:]
        if not np.any(self._free):
            raise ValueError(f'{core.label()}: transient drift-diffusion has no free carrier (every semiconductor '
                             'site is held by a contact)')

    def _point(self, t, state, generation, voltages):
        """_Point of a converged scaled state at t (generation scaled per site), its rates unset."""
        core = self.core
        terms = core._carrier_terms(state[:, 1], state[:, 2])
        stored, _ = core.carrier_storage(state[:, 1], state[:, 2], terms)
        poisson, electron, hole, gate_sites = self._reactions(state, generation)
        bound = None   # constant unless the temperature moves
        if core.bound_charge is not None and self.before_stage is not None:
            bound = core.bound_charge / (ELEMENTARY_CHARGE * core.scale)
        return _Point(t, state, stored, poisson, voltages, (electron, hole), gate_reactions=gate_sites, bound=bound)

    def _reactions(self, state, generation):
        """(Poisson reaction per terminal (area x Poisson residual of its held sites: D flux out minus enclosed charge,
        scaled), carrier-row reactions per contact (electron, hole), scaled, the Poisson reactions of the gate sites with
        carriers (None: no such site)), the residual taken without a time term."""
        core = self.core
        kept, core.time_term = core.time_term, None
        try:
            residual, _ = core._coupled_system(state, generation, jacobian=False)
        finally:
            core.time_term = kept
        held = self._held
        terminal = self._terminal[held]
        count = self._terminal_count()
        poisson = np.bincount(terminal, core.cell_area[held] * residual[held, 0], count)
        contacts = len(core.contact_names)
        electron = np.bincount(terminal, residual[held, 1], count)[:contacts]
        hole = np.bincount(terminal, residual[held, 2], count)[:contacts]
        sites = core.gate_carrier_sites()
        return poisson, electron, hole, core.cell_area[sites] * residual[sites, 0] if sites.size else None

    # --- stepping -------------------------------------------------------------------------------

    def change_max_step(self, max_step) -> None:
        """Another longest step from the current time on; the next one grows from the last or is cut to it."""
        self.max_step = float(max_step) if self.drive is None else min(float(max_step), self.drive.step_limit)

    def advance(self, t_end) -> None:
        """Integrate to t_end (landing on it and on every breakpoint before it)."""
        core = self.core
        if self.t is None:
            raise RuntimeError(f'{core.label()}: start the transient before advance')
        t_end = float(t_end)
        min_step = _MIN_STEP_FRACTION * min(self.max_step, max(t_end - self.t, 0.0) or self.max_step)
        while t_end - self.t > _LAND_FRACTION * max(abs(t_end), min_step):
            past = self.t + _LAND_FRACTION * max(abs(self.t), min_step)
            later = self.breakpoints[self.breakpoints > past]
            at_breakpoint = bool(later.size) and later[0] < t_end
            target = float(later[0]) if at_breakpoint else t_end
            if self.drive is not None:   # up to t_end, which a source corner may miss by a rounding
                corners = self.drive.breakpoints(self.t, t_end)
                corners = corners[corners > past]
                if corners.size and (corners[0] <= target or target == t_end):
                    target, at_breakpoint = min(float(corners[0]), target), True
            dt = self._next_step(target)
            if dt < min_step:
                raise RuntimeError(f'{core.label()}: the transient step fell below {min_step:.3g} s at t = '
                                   f'{self.t:.6g} s ({self.failed_newton} Newton failures, {self.rejected_steps} '
                                   'error rejections): an input jumps too far for Newton (give the waveform a '
                                   'rise_time), or light makes carriers where almost none were (raise '
                                   'absolute_density); or loosen time_tolerance'
                                   + (f'; circuit: {self._circuit_failure}' if self._circuit_failure else ''))
            lands = dt == target - self.t
            accepted, factor = self._attempt(dt, target if lands else self.t + dt)
            if accepted and lands and at_breakpoint:   # an input kink or jump: restart here (BDF1, the initial step)
                self.history = self.history[-1:]
                last = self.history[-1]
                last.rate = last.reaction_rate = last.trap_rate = last.potential_rate = last.gate_rate = None
                last.bound_rate = None
                self.dt = None
                self.restarts += 1
            else:
                self.dt = dt * factor

    def _next_step(self, target) -> float:
        """The step to try toward `target`: the fixed step, the controller's, or the initial step after a (re)start;
        at most max_step; exactly target - t when it reaches it (no sliver left behind)."""
        remaining = target - self.t
        if self.fixed_step is not None:
            dt = self.fixed_step
        elif self.dt is not None:
            dt = self.dt
        else:
            dt = self.initial_step if self.initial_step > 0.0 else 1e-3 * min(self.max_step, remaining)
        dt = min(dt, self.max_step)
        if dt >= remaining * (1.0 - _LAND_FRACTION):
            return remaining
        if dt > 0.5 * remaining and self.fixed_step is None:
            return 0.5 * remaining
        return dt

    def _attempt(self, dt, t_new):
        """(accepted, step factor) of one step of dt to t_new from the latest point (a Newton failure or an error above
        1 rejects it; RuntimeError for a Newton failure of a fixed step)."""
        history = self.history
        latest = history[-1]
        if self.scheme == 'tr_bdf2' and latest.rate is not None:
            result = self._tr_bdf2(dt, t_new)
            order = 2
        elif self.scheme == 'bdf2' and len(history) >= 2:
            previous = history[-2]
            omega = dt / (latest.t - previous.t)
            c = (1.0 + 2.0 * omega) / ((1.0 + omega) * dt)
            weights = ((-(1.0 + omega) / dt, latest), (omega * omega / ((1.0 + omega) * dt), previous))
            result = self._stage(t_new, c, weights, None, coefficients=self._circuit_coefficients(dt, 0, t_new))
            order = 2
        else:
            result = self._stage(t_new, 1.0 / dt, ((-1.0 / dt, latest),), None,
                                 coefficients=self._circuit_coefficients(dt, 0, t_new))
            order = 1
        drive = self.drive
        if result is None:
            self.failed_newton += 1
            if drive is not None:
                drive.discard()
            if self.fixed_step is not None:
                raise RuntimeError(f'{self.core.label()}: Newton failed on the fixed transient step {dt:.3g} s at t = '
                                   f'{latest.t:.6g} s' + (f' ({self._circuit_failure})' if self._circuit_failure
                                                          else ''))
            return False, _NEWTON_SHRINK
        point, voltages, generation, error = result
        if error is None:
            error = self._error(point, order, dt)
        if drive is not None and self.fixed_step is None:
            circuit_error = drive.error_norm(self.tolerance)
            error = max(error, circuit_error) if math.isfinite(circuit_error) else math.inf
        self.last_error = error
        if self.fixed_step is None and error > 1.0:
            self.rejected_steps += 1
            if drive is not None:
                drive.discard()
            return False, max(_REJECT_FLOOR, _SAFETY * error ** (-1.0 / (order + 1)))
        if drive is not None:
            drive.commit()
            self._circuit_failure = ''
        self._accept(point, voltages, generation)
        if error <= 0.0:
            return True, _GROWTH_LIMIT
        return True, min(_GROWTH_LIMIT, max(_REJECT_FLOOR, _SAFETY * error ** (-1.0 / (order + 1))))

    def _circuit_coefficients(self, dt, stage, t):
        """The circuit's stage coefficients of the step of dt from the latest point (stage ending at t), None without a
        circuit: the scheme of _attempt, backward Euler with one point of history."""
        if self.drive is None:
            return None
        history = self.history
        dt_previous = history[-1].t - history[-2].t if len(history) >= 2 else None
        return self.drive.stage_coefficients(_CIRCUIT_SCHEMES[self.scheme], dt, dt_previous, stage, history[-1].t, t)

    def _driven_guess(self, t, guess):
        """Voltages [V] of the driven terminals a stage at t starts from: `guess`'s (a _Point), else extrapolated from
        the last two points, else the latest."""
        ports, latest = self.drive.ports, self.history[-1]
        if guess is not None:
            return guess.voltages[ports]
        if len(self.history) < 2:
            return latest.voltages[ports]
        previous = self.history[-2]
        ratio = (t - latest.t) / (latest.t - previous.t)
        change = ratio * (latest.voltages[ports] - previous.voltages[ports])
        limit = self.core.max_bias_step
        return latest.voltages[ports] + np.clip(change, -limit, limit)

    def _stage(self, t, c, weights, derivative, guess=None, coefficients=None):
        """Solve F(x) + c S(x) + h = 0 at time t, h = sum of weight x S of the weighted points (+ the derivative's
        weight x its rate); (point with its rates, voltages, physical generation, None) or None when Newton fails from
        the guess (a _Point; None: extrapolated) and from the last state. With a circuit the stage is closed by the
        circuit's of `coefficients`."""
        core = self.core
        if self.before_stage is not None:
            self.before_stage(t)
        voltages, generation = self.inputs(t)
        if self.drive is not None:
            voltages = np.array(voltages, dtype=np.float64)
            voltages[self.drive.ports] = self._driven_guess(t, guess)
        scaled_generation = generation / core.scale
        history = sum(weight * point.stored for weight, point in weights)
        if derivative is not None:
            weight, point = derivative
            history = history + weight * point.rate
        traps = None if core.surfaces is None else core.surfaces.traps
        if traps is not None:
            trap_history = sum(weight * point.traps for weight, point in weights)
            if derivative is not None:
                trap_history = trap_history + derivative[0] * derivative[1].trap_rate
            core.trap_time = (c, trap_history)
        targets = core._targets(np.asarray(voltages, dtype=np.float64))
        latest = self.history[-1]
        guess = None if guess is None else guess.state
        if guess is None and len(self.history) >= 2:   # extrapolated in time (u linear, carriers in ln n)
            previous = self.history[-2]
            guess = core._predicted_state((previous.t, previous.state), (latest.t, latest.state), t)
        core.time_term = (c, history)
        converged = False
        try:
            if guess is not None:
                converged, state = core._newton(guess, targets, scaled_generation,
                                                max(1, int(_PREDICTED_SHARE * core.max_newton_iterations)))
            if not converged:
                converged, state = core._newton(latest.state, targets, scaled_generation)
            if converged and self.drive is not None:
                def terminal_currents(solved):
                    reached = self._point(t, solved, scaled_generation, voltages)
                    self._set_rates(reached, c, weights, derivative)
                    currents, gates = self._currents(reached)
                    return np.concatenate([currents.electron + currents.hole + currents.displacement, gates])

                closed = self._close_circuit(coefficients, state, voltages, scaled_generation, terminal_currents)
                converged = closed is not None
                if converged:
                    state, voltages = closed
        except ValueError:   # a singular linear solve of this step (_linear_solve): a Newton failure
            converged = False
        finally:
            core.time_term = core.trap_time = None
        if not converged:
            return None
        point = self._point(t, state, scaled_generation, np.array(voltages, dtype=np.float64))
        if traps is not None:
            point.traps = traps.occupation(core, state[:, 0], state[:, 1], state[:, 2],
                                           core._carrier_terms(state[:, 1], state[:, 2]), (c, trap_history))
            point.trap_rate = c * point.traps + trap_history
        self._set_rates(point, c, weights, derivative)
        return point, voltages, generation, None

    @staticmethod
    def _set_rates(point, c, weights, derivative) -> None:
        """The time derivatives D(y) = c y + h of a stage (_stage) of the quantities of its point."""
        def rate_of(value, rate):
            total = c * value(point) + sum(weight * value(earlier) for weight, earlier in weights)
            return total if derivative is None else total + derivative[0] * rate(derivative[1])

        point.rate = rate_of(lambda entry: entry.stored, lambda entry: entry.rate)
        point.reaction_rate = rate_of(lambda entry: entry.reactions, lambda entry: entry.reaction_rate)
        point.potential_rate = rate_of(lambda entry: entry.state[:, 0], lambda entry: entry.potential_rate)
        if point.gate_reactions is not None:
            point.gate_rate = rate_of(lambda entry: entry.gate_reactions, lambda entry: entry.gate_rate)
        if point.bound is not None:
            point.bound_rate = rate_of(lambda entry: entry.bound, lambda entry: entry.bound_rate)

    def _held_storage(self, rate):
        """(electron, hole) storage rates D(S) of the held cells per contact (scaled) with a local lattice temperature
        (their densities follow it), None otherwise (constant: exactly 0)."""
        core = self.core
        if core.site_temperature is None or rate is None:
            return None
        held, contacts = self._held, len(core.contact_names)
        return tuple(np.bincount(self._terminal[held], rate[held, k], self._terminal_count())[:contacts]
                     for k in (0, 1))

    def _close_circuit(self, coefficients, state, voltages, generation, currents_of):
        """(state, voltages) of the stage whose device and circuit agree (CircuitDrive.solve_stage; currents_of(state):
        the terminal currents), None when they do not converge; core.time_term is the stage's."""
        core = self.core

        def newton(start, applied):
            converged, solved = core._newton(start, core._targets(applied), generation)
            return solved if converged else None

        try:
            return self.drive.solve_stage(coefficients, state, voltages, generation, currents_of, newton)
        except (CircuitNotConverged, ContinuationFailed) as exc:
            self._circuit_failure = str(exc)
            return None

    def _tr_bdf2(self, dt, t_new):
        """TR-BDF2 step: the trapezoidal stage to gamma dt, the BDF2 stage to dt (t_new); (point, voltages,
        generation, error) or None."""
        latest = self.history[-1]
        gamma = TR_GAMMA
        c = 2.0 / (gamma * dt)
        t_middle = latest.t + gamma * dt
        stage = self._stage(t_middle, c, ((-c, latest),), (-1.0, latest), guess=latest,
                            coefficients=self._circuit_coefficients(dt, 0, t_middle))
        if stage is None:
            return None
        middle = stage[0]
        c = (2.0 - gamma) / ((1.0 - gamma) * dt)
        weights = ((-1.0 / (gamma * (1.0 - gamma) * dt), middle), ((1.0 - gamma) / (gamma * dt), latest))
        final = self._stage(t_new, c, weights, None, guess=middle,
                            coefficients=self._circuit_coefficients(dt, 1, t_new))
        if final is None:
            return None
        point, voltages, generation, _ = final
        # Bank et al.: LTE of S ~ 2 k dt (S'_n / gamma - S'_g / (gamma (1 - gamma)) + S'_n+1 / (1 - gamma)), in carriers
        def embedded(rate_of):
            return 2.0 * _TR_ERROR * dt * (rate_of(latest) / gamma - rate_of(middle) / (gamma * (1.0 - gamma))
                                           + rate_of(point) / (1.0 - gamma))

        estimate = embedded(lambda entry: entry.rate)
        core = self.core
        terms = core._carrier_terms(point.state[:, 1], point.state[:, 2])
        _, slope = core.carrier_storage(point.state[:, 1], point.state[:, 2], terms)
        carriers = np.where(slope > 0.0, estimate / np.where(slope > 0.0, slope, 1.0), 0.0)
        error = self._norm(carriers, point.state, latest.state)
        if point.traps is not None:
            error = max(error, self._trap_norm(embedded(lambda entry: entry.trap_rate)))
        return point, voltages, generation, error

    def _error(self, point, order, dt) -> float:
        """Weighted max-norm local error of the carriers of `point` (one step of dt from the latest point; BDF of
        `order`) and of the occupation of its traps."""
        carriers = self._local_error(lambda entry: entry.state[:, 1:], point, order, dt)
        error = self._norm(carriers, point.state, self.history[-1].state)
        if point.traps is not None:
            error = max(error, self._trap_norm(self._local_error(lambda entry: entry.traps, point, order, dt)))
        return error

    def _local_error(self, value, point, order, dt):
        """Local error of the quantity value(_Point) by divided differences over the history; the pessimistic |x_n+1 -
        x_n| without enough of it."""
        history = self.history
        new = value(point)
        latest = value(history[-1])
        if order == 1 and len(history) < 2:
            return new - latest
        if order == 1 or len(history) < 3:   # BDF2 from two points: the BDF1-type estimate of the step (conservative)
            previous = history[-2]
            h1 = history[-1].t - previous.t
            second = ((new - latest) / dt - (latest - value(previous)) / h1) / (dt + h1)
            return dt * dt * second
        one, two = history[-2], history[-3]
        t0, t1, t2 = history[-1].t, one.t, two.t
        t_new = point.t
        d01 = (latest - value(one)) / (t0 - t1)
        d12 = (value(one) - value(two)) / (t1 - t2)
        dn0 = (new - latest) / (t_new - t0)
        second_new = (dn0 - d01) / (t_new - t1)
        second_old = (d01 - d12) / (t0 - t2)
        third = (second_new - second_old) / (t_new - t2)
        omega = dt / (t0 - t1)
        constant = (1.0 + omega) ** 2 / (omega * (1.0 + 2.0 * omega))
        return constant * dt ** 3 * third

    def _trap_norm(self, error) -> float:
        """max |error of a trap occupation| / tolerance (an occupation is 0 to 1)."""
        value = float(np.max(np.abs(error))) / self.tolerance
        return value if math.isfinite(value) else math.inf

    def _norm(self, error, new_state, old_state) -> float:
        """max over the free carrier unknowns of |error| / (tolerance max(|x_new|, |x_old|) + absolute) (scaled)."""
        core = self.core
        absolute = (self.absolute_density if self.absolute_density > 0.0
                    else _AUTO_DENSITY_FRACTION * max([core.scale] + [float(np.max(feature.values['density'])) for feature
                                                                      in core.bulk_trap_features])) / core.scale
        weight = (self.tolerance * np.maximum(np.abs(new_state[:, 1:]), np.abs(old_state[:, 1:]))
                  + self.tolerance * absolute)
        ratio = np.where(self._free, np.abs(error) / weight, 0.0)
        value = float(np.max(ratio))
        return value if math.isfinite(value) else math.inf

    def _accept(self, point, voltages, generation) -> None:
        """Keep the point (history of 3), update the core's converged state and record the terminal currents."""
        core = self.core
        self.history.append(point)
        del self.history[:-3]
        self.t = point.t
        self.accepted_steps += 1
        core.generation = np.asarray(generation, dtype=np.float64)   # physical per site (contact_currents, outputs)
        core._finish(point.state, np.asarray(voltages, dtype=np.float64), core.generation)
        if point.traps is not None:
            core.trap_occupation, core.trap_rate = point.traps, point.trap_rate
        if self.drive is not None:
            self.drive.publish(point.voltages)
        self._record(point)
        if self.on_step is not None:
            self.on_step(point.t)

    def _currents(self, point):
        """(TerminalCurrents of the contacts, displacement currents of the gates) of a point with its rates: displacement
        = q C_s D(Poisson reaction); conduction = the carrier-row reactions of the contact sites (-q C_s R_n, +q C_s R_p;
        with a local temperature + the storage D(S) of their held cells), the larger of the two from the weighted total
        (terminal_currents.step_currents)."""
        core = self.core
        charge = ELEMENTARY_CHARGE * core.scale
        electron, hole = point.carrier_reactions
        held = self._held_storage(point.rate)
        if held is not None:
            electron, hole = electron + held[0], hole + held[1]
        contacts = len(core.contact_names)
        displacement = (np.zeros(self._terminal_count()) if point.reaction_rate is None   # the start: a steady state
                        else charge * point.reaction_rate)
        currents = step_currents(core, point, -charge * electron, charge * hole, displacement[:contacts], self.weights)
        self.weights = currents.weights
        return currents, displacement[contacts:].copy()

    def _record(self, point) -> None:
        """Terminal currents of an accepted point."""
        core = self.core
        currents, gate_values = self._currents(point)
        if core._state is point.state:   # core.contact_currents reads them
            core._terminal_currents = currents
        contact_values = np.stack([currents.electron, currents.hole, currents.displacement], axis=1)
        totals = np.concatenate([contact_values.sum(axis=1), gate_values])
        parts = np.concatenate([contact_values.ravel(), gate_values])
        self.record.times.append(point.t)
        self.record.contacts.append(contact_values)
        self.record.gates.append(gate_values)
        self.record.sums.append(max(abs(float(np.sum(totals))), float(np.max(currents.error, initial=0.0))))
        self.record.parts.append(float(np.max(np.abs(parts))) if parts.size else 0.0)

    def counters(self) -> dict:
        return {'transient_steps': self.accepted_steps, 'rejected_steps': self.rejected_steps,
                'newton_failures': self.failed_newton, 'transient_restarts': self.restarts}
