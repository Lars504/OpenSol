"""Contacts and gates of a drift-diffusion device driven by an external circuit (core.circuit.FieldCircuit, port_form
'admittance'): CircuitDrive closes the netlist with the nonlinear device linearised at its terminals and iterates until
the circuit's voltages and the device's currents agree; the stationary operating point (DriftDiffusionCore._ramp),
every stage of a transient (transient.TransientIntegrator) and the AC phasors (small_signal.SmallSignalAnalysis) go
through it."""
# Port model. Terminal k (contacts first, then gates) carries I_k [core current unit: A/m, A in (r, z) and 3D] into the
# device; the netlist sees scale_k I_k [A] (device depth x the terminal's mirror factor), flowing from n+ of its X
# element into the device and back out at n-, which is the device's 0 V reference (one common node for every X element).
# At the device state x_k, solved for the terminal voltages V_k,
#     I(V) = I_k + Y (V - V_k),   Y_ab = dI_a / dV_b,
# from the Newton Jacobian J: J w_b = e_b (1 / V_T on the held potentials of terminal b), one solve per driven terminal
# on one factor, and I the terminal currents of the results: of a contact the weighted face sums of terminal_currents (the
# held-row reactions lose a small current, and a current source or a large resistor then finds no voltage), in a transient
# stage with the displacement current; of a gate q C_s D(A R_psi), D(y) = c y + h the stage's own time derivative, so Y
# holds c x the terminal capacitances. The circuit is solved with that line (its own Newton
# inside), the device at the new voltages from the tangent prediction x_k + sum_b w_b dV_b, and so on: Newton on the
# coupled system with the device eliminated, quadratic near the solution. Voltage changes are clipped at max_bias_step
# per round, which is the voltage ramp of a cold start; undriven voltages and the generation rise beside them. The loop
# ends when an unclipped change is below the tolerance and the device has been solved once more at exactly the circuit's
# voltages: the currents of both sides then differ in second order (|dV / V_T|^2 / 2 of the junction current); a stage
# that kept an older linearisation (_REFRESH) by at most its share of dV / V_T.
import math
from dataclasses import dataclass

import numpy as np

from ...core.circuit_netlist import event_switches
from ...core.constants import ELEMENTARY_CHARGE
from .drift_diffusion import (_CARRIER_FLOOR, _COUPLED_LAYOUT, _MIN_STEP_FRACTION, _PREDICTED_NEWTON_SHARE, COMPONENTS,
                              ContinuationFailed, _PinnedPattern)
from .terminal_currents import LinearCurrents, steady_totals

VOLTAGE_TOLERANCE = 1e-4      # [V_T] change of a driven voltage in one round below which the loop ends ...
RELATIVE_TOLERANCE = 1e-6     # ... plus this share of the largest driven voltage
_SAME_VOLTAGE = 1e-9          # [V_T] change below which the device is not solved again
_MAX_ROUNDS = 100             # rounds of the operating point whose voltage change is not clipped
_MAX_CLIPPED_ROUNDS = 2000    # and clipped ones (max_bias_step 0.1 V: 200 V)
STAGE_ROUNDS = 25             # the same of a transient stage (then the time step shrinks)
STAGE_CLIPPED_ROUNDS = 200
_REFRESH = 0.1                # a stage keeps its linearisation while a round changes less than this share of the last


@dataclass(eq=False)
class Linearisation:
    """The device's terminals at one state: conductance (n_terminals, n_ports) = dI / dV [core current unit / V], the
    steady currents (n_terminals,; None for a stage) and per port the unknowns' change per volt (n_sites, core.components), scaled; base /
    base_currents: the same for the prescribed change (undriven voltages, generation), None without one."""
    conductance: np.ndarray
    currents: np.ndarray
    responses: list
    base: np.ndarray = None
    base_currents: np.ndarray = None


class CircuitDrive:
    """The driven terminals `terminals` (indices, contacts first, then gates; netlist X order) of `core` (a
    DriftDiffusionCore) on `circuit` (a FieldCircuit, port_form 'admittance'). scale [A per core current unit] per port
    is set by the physics before a solve; time: None solves the sources' DC values, else their transient values then."""

    def __init__(self, core, circuit, terminals):
        self.core, self.circuit = core, circuit
        self.ports = np.array(terminals, dtype=np.intp)
        count = len(core.contact_names) + len(core.gate_names)
        if self.ports.size != len(circuit.system.port_names) or not self.ports.size:
            raise ValueError(f'{core.label()}: the external circuit needs one contact or gate per X element (at least '
                             f'one), got {self.ports.size} for {len(circuit.system.port_names)}')
        if np.unique(self.ports).size != self.ports.size or self.ports.min() < 0 or self.ports.max() >= count:
            raise ValueError(f'{core.label()}: the external circuit names a contact or gate twice or an unknown one')
        references = {element.nodes[1] for element in circuit.netlist.devices}
        if len(references) != 1:
            raise ValueError(f'{core.label()}: every X element of the external circuit must have the same second node: '
                             "it is the device's 0 V reference")
        self.driven = np.zeros(count, dtype=bool)
        self.driven[self.ports] = True
        self.scale = np.ones(self.ports.size)
        self.time = None
        self.rounds = 0               # linearisations (one factorisation each)
        self._closure = None          # (Y, I0) of the last operating point [S, A] (start)
        self.weights = None           # terminal_currents.ContactWeights of the last linearisation
        self._selection = None        # held-row entries of the Jacobian values (_gate_entries)
        self._selected_for = None

    # --- device side ----------------------------------------------------------------------------------------------
    def terminal_sites(self):
        """Terminal index per site (contacts, then gates; -1 elsewhere) of the current held sites."""
        core = self.core
        terminal = np.full(core.n_cells, -1, dtype=np.int64)
        contacts, gates = core.contact_cells, core.gate_cells
        terminal[contacts] = core.contact_index[contacts]
        terminal[gates] = len(core.contact_names) + core.gate_index[gates]
        return terminal

    def _gate_entries(self):
        """(positions in the COO values of newton_layout, unknown column, gate site) of the Poisson rows of the gate-held
        sites, kept while the held sites stay."""
        core = self.core
        kept = self._selected_for
        if kept is None or kept[0] is not core.newton_layout or not np.array_equal(kept[1], core.gate_cells):
            pattern = _PinnedPattern(core._site_graph(), core.newton_layout, core.components,
                                     np.zeros(core.components * core.n_cells, dtype=bool))
            site, component = np.divmod(pattern.slot_rows[pattern.slots], core.components)
            entries = np.flatnonzero(core.gate_cells[site] & (component == 0))
            self._selection = (entries, pattern.indices[pattern.slots[entries]].astype(np.int64), site[entries])
            self._selected_for = (core.newton_layout, core.gate_cells.copy())
        return self._selection

    def _currents_of(self, response, values, change, rate):
        """dI per terminal [core current unit] of a scaled change of the unknowns (n_sites, core.components) under the
        Jacobian `values`; response: its LinearCurrents; `rate` c [1/s] of the displacement current (0: stationary)."""
        core, contacts = self.core, len(self.core.contact_names)
        reaction = np.zeros(core.n_cells)
        result = np.zeros(self.driven.size)
        if rate != 0.0 and len(core.gate_names):
            entries, columns, site = self._gate_entries()
            reaction = core.cell_area * np.bincount(site, values[entries] * change.ravel()[columns], core.n_cells)
            held = core.gate_cells
            result[contacts:] = rate * ELEMENTARY_CHARGE * core.scale * np.bincount(
                core.gate_index[held], reaction[held], len(core.gate_names))
        result[:contacts] = response.currents(rate, change, reaction)[0].real
        return result

    def held_change(self, voltages):
        """(n_sites, core.components) scaled right-hand side of terminal voltage changes [V] on the held potentials."""
        core = self.core
        terminal = self.terminal_sites()
        held = terminal >= 0
        rhs = np.zeros((core.n_cells, core.components))
        rhs[held, 0] = np.asarray(voltages, dtype=np.float64)[terminal[held]] / core.vt
        return rhs

    def linearise(self, state, generation, rate=0.0, voltage_change=None, generation_change=None):
        """Linearisation at a scaled state (generation scaled per site; core.time_term as in the stage, rate = its c):
        one factorisation, one solve per port and one more for a prescribed change of the undriven voltages [V] /
        generation (scaled), one for the photons of a laser."""
        core = self.core
        residual, values = core._coupled_system(state, generation)
        if not (np.all(np.isfinite(residual)) and np.all(np.isfinite(values))):
            raise ContinuationFailed('the device Jacobian at the circuit terminals is not finite')
        pinned, components = core.pinned, core.components
        unit = np.eye(self.driven.size)
        columns = [self.held_change(unit[port]) for port in self.ports]
        if voltage_change is not None:
            base = self.held_change(voltage_change)
            source = core.cell_area * generation_change
            base[:, 1:COMPONENTS] += np.where(pinned[:, 1:], 0.0, source[:, None])
            columns.append(base)
        solutions, chord = [], None
        for column in columns:
            solution = None if chord is None else core._chord_solve(chord, column.ravel())
            if solution is None:
                solution, chord = core._linear_solve(values, core.newton_layout, core.pinned_unknowns.ravel(),
                                                     column.ravel(), components, core.unknown_scale(state))
            if not np.all(np.isfinite(solution)):
                raise ContinuationFailed('the device response at the circuit terminals is not finite')
            solutions.append(np.asarray(solution, dtype=np.float64).reshape(core.n_cells, components))
        light = core.light
        if light is not None and light.solved:   # a laser: the photons answer to every column (light_emission header)
            _, row, column, diagonal = light.photon_system(state)
            border, _ = core._photon_border(state, values, chord, column, row, diagonal)
            solutions = [border.correct(solution.ravel())[0].reshape(core.n_cells, components)
                         for solution in solutions]
        self.rounds += 1
        ports = solutions[:self.ports.size]
        self.weights, contact_totals = steady_totals(core, state, self.weights)
        response = LinearCurrents(core, state, values, core.newton_layout, len(_COUPLED_LAYOUT), self.weights)
        linear = Linearisation(
            np.stack([self._currents_of(response, values, change, rate) for change in ports], axis=1),
            np.concatenate([contact_totals, np.zeros(len(core.gate_names))]) if rate == 0.0 else None, ports)
        if voltage_change is not None:
            linear.base = solutions[-1]
            linear.base_currents = self._currents_of(response, values, linear.base, rate)
        return linear

    def predicted_state(self, state, change, largest_step):
        """Scaled state + the linear change: u added, a carrier times exp(relative change) within what a voltage step of
        largest_step [V] can do (a depleted density follows the potential) and beyond it 1 + relative change
        (generated carriers add up)."""
        predicted = state.copy()
        predicted[:, 0] += change[:, 0]
        carriers = state[:, 1:]
        present = carriers > 0.0
        relative = change[:, 1:COMPONENTS] / np.where(present, carriers, 1.0)
        bound = 2.0 * largest_step / self.core.vt
        factor = np.where(relative > bound, 1.0 + relative, np.exp(np.minimum(relative, bound)))
        predicted[:, 1:] = np.where(present, np.maximum(carriers * factor, _CARRIER_FLOOR), carriers)
        return predicted

    def _device(self, state, change, largest_step, voltages, generation):
        """(converged, state) of the device at `voltages` from the predicted state, else from the last one."""
        core = self.core
        targets = core._targets(voltages)
        predicted = self.predicted_state(state, change, largest_step)
        if np.all(np.isfinite(predicted)):
            converged, candidate = core._newton(predicted, targets, generation,
                                                max(1, int(_PREDICTED_NEWTON_SHARE * core.max_newton_iterations)))
            if converged:
                return True, candidate
            core.rejected_predictions += 1
        return core._newton(state, targets, generation)

    def tolerance(self, voltages) -> float:
        """Largest change [V] of the driven voltages of a converged round."""
        return VOLTAGE_TOLERANCE * self.core.vt + RELATIVE_TOLERANCE * float(np.max(np.abs(voltages[self.ports])))

    # --- circuit side ---------------------------------------------------------------------------------------------
    def _close(self, analysis, conductance, currents, voltages, **options):
        """New driven voltages [V] of the circuit with the device I = currents + conductance (V - voltages) (core
        current unit, every terminal)."""
        admittance = self.scale[:, None] * conductance[self.ports]
        offset = self.scale * currents[self.ports] - admittance @ voltages[self.ports]
        if analysis == 'stationary':
            self._closure = (admittance, offset)
        _, solved, _ = self.circuit.solve_ports(analysis, admittance, offset, **options)
        return solved

    def publish(self, voltages) -> None:
        """The driven terminals' solved voltages as the core's applied ones (results, the next solve)."""
        core, contacts = self.core, len(self.core.contact_names)
        for terminal in self.ports:
            values, index = ((core.contact_voltages, terminal) if terminal < contacts
                             else (core.gate_voltages, terminal - contacts))
            values[index] = float(voltages[terminal])

    def forget(self) -> None:
        """No warm start of the circuit's Newton (a cold start of the device)."""
        self.circuit.system.operating = None

    # --- stationary operating point -------------------------------------------------------------------------------
    def solve_operating_point(self, state, start_voltages, start_generation, end_voltages, end_generation):
        """(state, voltages) of the device closed by the circuit (header), from `state` near a solution at the start
        voltages [V] and physical generation; the undriven voltages and the generation reach their end values.
        ContinuationFailed when the device or the loop does not converge, RuntimeError without a circuit operating
        point."""
        core, ports = self.core, self.ports
        scale = core.scale
        voltages = np.array(start_voltages, dtype=np.float64)
        generation = np.asarray(start_generation, dtype=np.float64)
        converged, state = core._newton(state, core._targets(voltages), generation / scale)   # new inputs
        if not converged:
            raise ContinuationFailed('the device does not converge at the start voltages of the circuit solve')
        trust, previous, clipped, rounds = 1.0, None, 0, 0   # trust: share of max_bias_step a round may take
        while True:
            held = np.where(self.driven, 0.0, end_voltages - voltages)
            source = end_generation - generation
            prescribed = bool(np.any(held)) or bool(np.any(source))
            linear = self.linearise(state, generation / scale, 0.0, *((held, source / scale) if prescribed else ()))
            currents = linear.currents
            largest = float(np.max(np.abs(held)))
            limit = trust * core.max_bias_step
            fraction = min(trust, limit / largest) if largest > 0.0 else trust
            if prescribed:
                currents = currents + fraction * linear.base_currents
            step = self._close('stationary', linear.conductance, currents, voltages, time=self.time) - voltages[ports]
            size = float(np.max(np.abs(step)))
            if not math.isfinite(size):
                raise ContinuationFailed('the circuit gave non-finite terminal voltages')
            settled = not prescribed and size <= self.tolerance(voltages)
            reversed_step = False
            if settled and size <= _SAME_VOLTAGE * core.vt:
                return state, voltages
            if size > limit:
                step = step * (limit / size)
                clipped += 1
                if previous is not None and float(step @ previous) < 0.0:   # a cycle of clipped steps: shorter ones
                    reversed_step = True
                    trust *= 0.5
                    step = step * 0.5
                previous = step
            else:
                rounds += 1
                previous = None
            if rounds > _MAX_ROUNDS or clipped > _MAX_CLIPPED_ROUNDS or trust < _MIN_STEP_FRACTION:
                raise ContinuationFailed(
                    f'the external circuit and the device do not agree on the voltages after {rounds + clipped} '
                    f'rounds (last change {size:.3g} V, driven voltages '
                    f"{', '.join(f'{value:.4g}' for value in voltages[ports])} V): a current source into a blocking "
                    'junction, a floating terminal, or a bias far beyond max_bias_step x the round limit')
            share = 1.0
            while True:   # the whole step, halved until the device converges
                trial = voltages + share * fraction * held
                trial[ports] = voltages[ports] + share * step
                last = share * fraction == 1.0
                trial_generation = end_generation if last else generation + share * fraction * source
                if last:
                    trial[~self.driven] = end_voltages[~self.driven]
                change = sum(value * share * response for value, response in zip(step, linear.responses))
                if prescribed:
                    change = change + share * fraction * linear.base
                moved = share * max(float(np.max(np.abs(step))), fraction * largest)
                converged, candidate = self._device(state, change, moved, trial, trial_generation / scale)
                if converged:
                    break
                share *= 0.5
                if share * trust < _MIN_STEP_FRACTION:
                    raise ContinuationFailed('the device does not converge on a voltage step the circuit asks for')
            state, voltages, generation = candidate, trial, trial_generation
            core.continuation_steps += 1
            if settled and share == 1.0:
                return state, voltages
            if share < 1.0:
                trust *= share
            elif not reversed_step:
                trust = min(1.0, 2.0 * trust)

    # --- transient ------------------------------------------------------------------------------------------------
    @property
    def step_limit(self) -> float:
        """Longest time step of the circuit's transmission lines (inf without any)."""
        return self.circuit.system.step_limit

    def start(self, t) -> None:
        """The circuit's committed state at t: the operating point of the last solve_operating_point (its time = t)."""
        controlled = event_switches(self.circuit.netlist)
        if controlled:
            raise ValueError(f"{self.core.label()}: {', '.join(controlled)}: only time-controlled switches (S n+ n- "
                             'model PULSE(...)) run in a transient of a device circuit, none controlled by a voltage '
                             'or by a threshold switch')
        if self._closure is None:
            raise RuntimeError(f'{self.core.label()}: the circuit transient starts from a solved operating point')
        circuit = self.circuit
        warm = circuit.system.operating
        circuit.reset(t)
        circuit.system.operating = warm
        circuit.solve_ports('start', *self._closure, time=float(t))

    def stage_coefficients(self, scheme, dt, dt_previous, stage, start, time):
        """The circuit's StageCoefficients of a device stage from `start` to `time` (core.time_stepping: the formulas
        and weights of transient.py; dt_previous None: the backward Euler step after a restart)."""
        return self.circuit.stage_coefficients(scheme, dt, dt_previous, stage, start=start)._replace(time=time)

    def solve_stage(self, coefficients, state, voltages, generation, currents_of, newton):
        """(state, voltages) of a transient stage closed by the circuit, from the device state converged at `voltages`;
        None when the device or the loop does not converge (the integrator shrinks the step). core.time_term is the
        stage's; currents_of(state) -> terminal currents of the stage [core current unit], displacement included;
        newton(guess, voltages) -> converged state or None. The linearisation is kept while the rounds contract
        (_REFRESH). CircuitNotConverged of the circuit's stage passes through."""
        core, ports = self.core, self.ports
        limit, linear, before = core.max_bias_step, None, math.inf
        clipped = rounds = 0
        while True:
            if linear is None:
                linear = self.linearise(state, generation, coefficients.c)
            step = self._close('transient', linear.conductance, currents_of(state), voltages,
                               coefficients=coefficients) - voltages[ports]
            size = float(np.max(np.abs(step)))
            if not math.isfinite(size):
                return None
            settled = size <= self.tolerance(voltages)
            if settled and size <= _SAME_VOLTAGE * core.vt:
                return state, voltages
            fresh = size <= _REFRESH * before or not math.isfinite(before)
            if size > limit:
                step, fresh = step * (limit / size), False
                clipped += 1
            else:
                rounds += 1
            if rounds > STAGE_ROUNDS or clipped > STAGE_CLIPPED_ROUNDS:
                return None
            voltages = voltages.copy()
            voltages[ports] += step
            change = sum(value * response for value, response in zip(step, linear.responses))
            guess = self.predicted_state(state, change, float(np.max(np.abs(step))))
            solved = newton(guess, voltages) if np.all(np.isfinite(guess)) else None
            state = newton(state, voltages) if solved is None else solved
            if state is None:
                return None
            if settled:
                return state, voltages
            before = size
            if not fresh:
                linear = None

    def error_norm(self, tolerance) -> float:
        """Local error of the circuit's charges and fluxes in the pending step, 1 = on the relative tolerance."""
        return self.circuit.error_norm(rtol=tolerance)

    def commit(self) -> None:
        self.circuit.commit()

    def discard(self) -> None:
        self.circuit.discard()

    def breakpoints(self, t0, t1):
        """Times in (t0, t1] where a source or timed switch has a corner or a line's jump arrives."""
        return self.circuit.breakpoints(t0, t1)

    # --- small signal ---------------------------------------------------------------------------------------------
    @property
    def has_ac_source(self) -> bool:
        """Whether a V / I source of the netlist has an AC value."""
        return any(element.source.ac != 0.0 for element in self.circuit.system.sources)

    def close_harmonic(self, omega, admittance, currents):
        """(HarmonicResult, driven voltage phasors [V]) of the circuit linearised about the operating point with the
        device I = currents + admittance V (complex, core current unit; (n_ports, n_ports) and (n_ports,))."""
        result, voltages, _ = self.circuit.solve_ports('harmonic', self.scale[:, None] * admittance,
                                                       self.scale * currents, omega=omega)
        return result, voltages
