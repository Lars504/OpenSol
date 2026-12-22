"""Standalone circuit analyses on core.circuit_mna.CircuitSystem (numpy only): operating_point (DC or at a time),
ac_sweep (small-signal at the operating point, batched over frequency) and simulate_transient (adaptive implicit
time stepping with core.time_stepping.StepController) -> TransientResult. For netlists without field devices (X
elements need a field solve: FieldCircuit of core.circuit); each call accepts netlist text, a parsed Netlist or a
CircuitSystem (its tolerances; a transient resets its state).

Transient loop (per attempt): dt = StepController.propose(t_end, breakpoints) landing on the source corners and
time-controlled switch crossings (CircuitSystem.corners, cached in windows: each corner is computed once), on the
arrivals of jumps through transmission lines (line_arrivals) and on interpolated switching times; system.step
(TR-BDF2: both stages; backward Euler after any restart); Newton failure ->
discard + newton_failed (dt x 1/4); switch_event: 'inside' -> discard, retake landing on the event time; 'start' ->
discard, flip_switches, restart; 'end' -> judged as usual, commit flips them, restart. Adaptive: the local error of
the element charges mapped onto V / A tolerances (CircuitSystem.error_norm, rtol = tolerance) is judged by the
controller; non-adaptive steps of max_step (still landing and shrinking after Newton failures). The first step from
the initial state is taken unjudged (initial_step, else time_stepping.INITIAL_FRACTION max_step) and followed by a
restart: it absorbs an initial state the sources do not hold (initial 'rest' / 'ic' with sources on at t = 0, a
left-continuous jump at t = 0). Any later jump of a charge (an ideal PULSE / PWM edge or a switch directly across a
capacitor, an ideal current-source edge through an inductor) cannot meet an error tolerance: the step collapses
below min_step and the run raises with the time, the last Newton diagnosis (worst unknown and its elements) and the
element charge with the largest local error; give the edge a rise time or a series resistance.

Cost: dense float64 Newton solves of size n = nodes + device RS / RD nodes + branch currents (n^3 / 3 flops per
iteration, n^2 doubles); ac_sweep solves AC_CHUNK_BYTES worth of frequencies per batch. With transmission lines a step
is at most CircuitSystem.step_limit, a fraction of the shortest delay. Recording grows linearly with the accepted steps:
8 bytes x (2 + recorded unknowns + device terminal currents + switches) per step (record= selects columns; a buffer
doubling as it fills, so at most twice that)."""
import math
from dataclasses import dataclass

import numpy as np

from . import circuit_devices as devices
from . import time_stepping
from .circuit_mna import (CircuitSystem, HarmonicResult, ERROR_CURRENT_ATOL, ERROR_VOLTAGE_ATOL,
                          RELTOL)
from .circuit_netlist import MODEL_DEVICES, NONLINEAR_KINDS, Netlist, parse_netlist

INITIAL_STATES = ('rest', 'operating_point', 'ic')
DEFAULT_STEP_DIVISIONS = 50        # max_step default: t_end / this (SPICE's tmax)
AC_CHUNK_BYTES = 64 * 2 ** 20      # complex matrices of one ac_sweep batch (matrix + LU copy per frequency)
MAX_RETAKES = 64                   # consecutive discarded attempts (switching events) at one time before raising
MAX_STEPS = 10_000_000             # default cap of step attempts of one transient run
_BREAKPOINT_FEW, _BREAKPOINT_MANY = 16, 1024   # corners per breakpoint window (it grows / shrinks)


# --- shared helpers --------------------------------------------------------------------------------------------------

def _system(netlist, label) -> CircuitSystem:
    """CircuitSystem of netlist text / a Netlist / a CircuitSystem; ValueError for field devices."""
    if isinstance(netlist, CircuitSystem):
        system = netlist
    elif isinstance(netlist, Netlist):
        system = CircuitSystem(netlist, label)
    elif isinstance(netlist, str):
        system = CircuitSystem(parse_netlist(netlist, label), label)
    else:
        raise TypeError(f'{label}: a circuit analysis needs netlist text, a Netlist or a CircuitSystem, got '
                        f'{type(netlist).__name__}')
    if system.port_rows.size:
        raise ValueError(f'{system.label}: the field devices {", ".join(e.name for e in system.netlist.devices)} '
                         f'(features {", ".join(system.port_names)}) need a field solve: run the netlist through the '
                         "physics' external circuit feature (core.circuit.FieldCircuit), not the standalone analyses")
    return system


def _terminal_voltages(system, element, x) -> np.ndarray:
    """Terminal voltages of a D / M / Q / J element at x (behind a series resistance: its internal node)."""
    nodes = list(element.nodes)
    for position, _, suffix in devices.series_resistances(element.model):
        nodes[position] = system.index(element.name + suffix)
    return np.array([x[node] if node >= 0 else 0.0 for node in nodes])


def _device_evaluations(system, x) -> dict:
    """{element name: (device, circuit_devices.DeviceEval)} of every D / M / Q / J element at x (unlimited, the system's
    gmin)."""
    evaluations = {}
    for element in system.netlist.elements:
        if element.kind in NONLINEAR_KINDS and element.kind != 'S':
            device = MODEL_DEVICES[element.kind]
            evaluations[element.name] = (device, devices.EVALUATORS[device](_terminal_voltages(system, element, x),
                                                                     element.model, gmin=system.gmin))
    return evaluations


def _device_terminals(system) -> tuple:
    """'<device>.<terminal>' of the device terminal charges, in the order of the CircuitSystem device groups (= the
    order of Solution.device_currents raveled and of the device part of the element charges)."""
    return tuple(name[2:-1] for name in system.element_charge_names[system.n_linear_charges:])


def _branch_names(system) -> tuple:
    return system.unknown_names[system.n_voltages:]


# --- operating point -------------------------------------------------------------------------------------------------

def operating_point(netlist, *, time=None, label='circuit') -> dict:
    """DC operating point (capacitors open, inductors shorted) of a circuit without field devices: the sources' DC
    values (time None) or their transient waveforms at `time`; Newton, then gmin and source stepping
    (CircuitSystem.operating_point: RuntimeError naming every attempt's failure). Returns
        node_voltages    {node: V} (internal nodes as '<diode>#internal', '<jfet>#drain', '<jfet>#source')
        branch_currents  {'I(<element>)': A} of the V L E H elements (from n+ through the element to n-)
        elements         {element: (voltage, current)} (CircuitSystem.element_values)
        devices          {D / M / Q / J element: {device, model, terminals, voltages, currents, charges, conductance
                         [nt, nt] dI/dV, capacitance [nt, nt] dQ/dV}} (terminal currents / charges INTO the device;
                         with a series resistance: the intrinsic device, voltages at its internal nodes)
        switches         {S element: {state, resistance}}
        unknown_names, x, iterations, diagnostics (CircuitSystem counters)."""
    system = _system(netlist, label)
    solution = system.operating_point(None if time is None else float(time))
    x = solution.x
    device_info = {}
    for name, (device, evaluation) in _device_evaluations(system, x).items():
        element = next(element for element in system.netlist.elements if element.name == name)
        terminals = devices.DEVICE_TERMINALS[device]
        device_info[name] = {
            'device': device, 'model': element.model_name, 'terminals': terminals,
            'voltages': dict(zip(terminals, _terminal_voltages(system, element, x).tolist())),
            'currents': dict(zip(terminals, np.asarray(evaluation.current).tolist())),
            'charges': dict(zip(terminals, np.asarray(evaluation.charge).tolist())),
            'conductance': np.asarray(evaluation.conductance), 'capacitance': np.asarray(evaluation.capacitance)}
    switches = {}
    for k, name in enumerate(system.switch_names):
        model = next(element.model for element in system.netlist.elements if element.name == name)
        state = bool(solution.states[k])
        switches[name] = {'state': state, 'resistance': model.RON if state else model.ROFF}
    return {
        'node_voltages': {name: float(x[k]) for k, name in enumerate(system.unknown_names[:system.n_voltages])},
        'branch_currents': {name: float(x[system.n_voltages + k]) for k, name in enumerate(_branch_names(system))},
        'elements': {name: (float(v), float(i)) for name, (v, i) in system.element_values(solution).items()},
        'devices': device_info, 'switches': switches,
        'unknown_names': system.unknown_names, 'x': x.copy(), 'iterations': solution.iterations,
        'diagnostics': system.diagnostics()}


# --- small-signal sweep ----------------------------------------------------------------------------------------------

def ac_sweep(netlist, frequencies, *, label='circuit') -> dict:
    """Small-signal phasors over `frequencies` [Hz] (scalar or 1-D, finite >= 0) of a circuit without field devices:
    (G + j omega C) x = -s_ac with the AC magnitudes / phases of the V / I sources, linearised at the DC operating
    point when the netlist has D / M / Q / J devices or switches (their states from it), exactly otherwise. Solved in
    batches of AC_CHUNK_BYTES. Returns frequencies, omega, node_voltages {node: complex [nf]},
    branch_currents {'I(<element>)': complex [nf]}, elements {element: (V, I)} (CircuitSystem.element_values) and
    operating_point (the operating_point dict, None for a linear netlist without switches); scalars for a scalar
    frequency."""
    system = _system(netlist, label)
    frequency = np.asarray(frequencies, dtype=np.float64)
    if frequency.ndim > 1 or frequency.size == 0 or not np.all(np.isfinite(frequency)) or np.any(frequency < 0.0):
        raise ValueError(f'{system.label}: ac_sweep needs finite frequencies >= 0 (scalar or 1-D, not empty), got '
                         f'shape {frequency.shape}')
    omega = 2.0 * math.pi * np.atleast_1d(frequency)
    op = None
    at = None
    if not system.linear or system.switch_names:
        op = operating_point(system, label=label)
        at = system.operating
    chunk = max(1, int(AC_CHUNK_BYTES // (32 * system.size * system.size)))
    parts = [system.harmonic(omega[k:k + chunk], at=at) for k in range(0, omega.size, chunk)]
    x = np.concatenate([part.x for part in parts], axis=0)
    if frequency.ndim == 0:
        result = HarmonicResult(float(omega[0]), x[0], parts[0].states, parts[0].device_linear)
    else:
        result = HarmonicResult(omega, x, parts[0].states, parts[0].device_linear)
    phasors = result.x
    return {
        'frequencies': frequency[()] if frequency.ndim == 0 else frequency.copy(), 'omega': result.omega,
        'node_voltages': {name: phasors[..., k] for k, name in enumerate(system.unknown_names[:system.n_voltages])},
        'branch_currents': {name: phasors[..., system.n_voltages + k] for k, name in enumerate(_branch_names(system))},
        'elements': system.element_values(result), 'operating_point': op}


# --- transient -------------------------------------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class TransientResult:
    """Recorded transient of simulate_transient: times [n] (row 0 the initial state, then every accepted step),
    node_voltages {node: [n]}, branch_currents {'I(<element>)': [n]} (V L E H, from n+ through the element; a T
    element's port currents 'I(<T>)' and 'I(<T>#2)', into the line),
    device_currents {'I(<device>.<terminal>)': [n]} (current INTO the device terminal, conduction + charging; row 0:
    conduction only), switch_states {switch: bool [n]} (the states each step was solved with), newton_iterations
    int [n] (of the accepted step's stages; 0 for row 0), counters (step controller: accepted / rejected / Newton
    failures / discarded / restarts; switch_events_<place>; 'circuit_' + CircuitSystem.diagnostics: stages, Newton
    iterations of every attempt, flips, ...),
    scheme, tolerance, initial, label. Only the record= selection is present. result[name] looks a name up in every
    table ('V1' finds 'I(V1)', 'D1.anode' finds 'I(D1.anode)')."""
    times: np.ndarray
    node_voltages: dict
    branch_currents: dict
    device_currents: dict
    switch_states: dict
    newton_iterations: np.ndarray
    counters: dict
    scheme: str
    tolerance: float
    initial: str
    label: str = 'circuit'

    def __getitem__(self, name):
        for table in (self.node_voltages, self.branch_currents, self.device_currents, self.switch_states):
            if name in table:
                return table[name]
        key = f'I({name})'
        for table in (self.branch_currents, self.device_currents):
            for stored in table:
                if stored.upper() == key.upper():
                    return table[stored]
        recorded = [*self.node_voltages, *self.branch_currents, *self.device_currents, *self.switch_states]
        raise KeyError(f'{self.label}: {name!r} was not recorded (recorded: {", ".join(recorded)})')


class _Recorder:
    """Selected columns of every accepted point in one growing float64 buffer [rows, 2 + columns]: time, Newton
    iterations, unknowns, device terminal currents, switch states."""

    def __init__(self, system, record, label):
        self.system = system
        unknowns = system.unknown_names
        terminals = _device_terminals(system)
        if record is None:
            x_columns = list(range(system.size))
            device_columns = list(range(len(terminals)))
            switch_columns = list(range(len(system.switch_names)))
        else:
            if isinstance(record, str):
                record = (record,)
            x_columns, device_columns, switch_columns = [], [], []
            upper_terminals = [name.upper() for name in terminals]
            for name in record:
                key = name[2:-1] if name.upper().startswith('I(') and name.endswith(')') else name
                if name in unknowns:
                    x_columns.append(unknowns.index(name))
                elif name in system.switch_names:
                    switch_columns.append(system.switch_names.index(name))
                elif key.upper() in upper_terminals:
                    device_columns.append(upper_terminals.index(key.upper()))
                elif any(t.rsplit('.', 1)[0].upper() == key.upper() for t in terminals):
                    device_columns += [k for k, t in enumerate(terminals) if t.rsplit('.', 1)[0].upper() == key.upper()]
                else:
                    try:
                        x_columns.append(system.index(name))
                    except KeyError:
                        raise KeyError(f'{label}: record names no node, branch current, device or switch: {name!r} '
                                       f'(unknowns {", ".join(unknowns)}; device terminals '
                                       f'{", ".join(terminals) or "none"}; switches '
                                       f'{", ".join(system.switch_names) or "none"})') from None
        self.x_columns = np.array(sorted(set(x_columns)), dtype=np.intp)
        self.device_columns = np.array(sorted(set(device_columns)), dtype=np.intp)
        self.switch_columns = np.array(sorted(set(switch_columns)), dtype=np.intp)
        self.terminals = terminals
        self.width = 2 + self.x_columns.size + self.device_columns.size + self.switch_columns.size
        self.data = np.empty((256, self.width))
        self.rows = 0

    def add(self, time, iterations, x, device_currents, states):
        if self.rows == self.data.shape[0]:
            grown = np.empty((2 * self.rows, self.width))
            grown[:self.rows] = self.data
            self.data = grown
        row = self.data[self.rows]
        row[0], row[1] = time, iterations
        a = 2 + self.x_columns.size
        b = a + self.device_columns.size
        row[2:a] = x[self.x_columns]
        if self.device_columns.size:
            row[a:b] = device_currents[self.device_columns]
        row[b:] = np.asarray(states, dtype=np.float64)[self.switch_columns]
        self.rows += 1

    def add_solution(self, solution, iterations):
        """Row of an accepted step's last stage (or of the operating point: no charging current)."""
        currents = None
        if self.device_columns.size:
            currents = np.concatenate([c.ravel() for c in solution.device_currents])
            if solution.rates is not None:
                currents = currents + solution.rates[self.system.n_linear_charges:]
        self.add(solution.time, iterations, solution.x, currents, solution.states)

    def add_state(self, time, x, states):
        """Row of a reset state (device conduction currents evaluated at x, no charging current)."""
        currents = None
        if self.device_columns.size:
            evaluations = _device_evaluations(self.system, x)
            values = []
            for terminal in self.terminals:
                name, pin = terminal.rsplit('.', 1)
                device, evaluation = evaluations[name]
                values.append(float(np.asarray(evaluation.current)[devices.DEVICE_TERMINALS[device].index(pin)]))
            currents = np.array(values)
        self.add(time, 0, x, currents, states)

    def result(self, counters, scheme, tolerance, initial, label) -> TransientResult:
        data = self.data[:self.rows]
        system = self.system
        names = system.unknown_names
        a = 2 + self.x_columns.size
        b = a + self.device_columns.size
        voltages, branches = {}, {}
        for j, k in enumerate(self.x_columns):
            (voltages if k < system.n_voltages else branches)[names[k]] = data[:, 2 + j].copy()
        return TransientResult(
            data[:, 0].copy(), voltages, branches,
            {f'I({self.terminals[k]})': data[:, a + j].copy() for j, k in enumerate(self.device_columns)},
            {system.switch_names[k]: data[:, b + j] > 0.5 for j, k in enumerate(self.switch_columns)},
            data[:, 1].astype(np.int64), counters, scheme, tolerance, initial, label)


class _Breakpoints:
    """Upcoming CircuitSystem.corners cached in windows (each corner computed once; the window grows or shrinks
    to hold _BREAKPOINT_FEW .. _BREAKPOINT_MANY corners, so dense PWM carriers stay cheap)."""

    def __init__(self, system, t0, t_end, span):
        self.system = system
        self.t_end = float(t_end)
        self.high = float(t0)
        self.span = float(span)
        self.points = np.zeros(0)

    def upcoming(self, t, horizon, tolerance) -> np.ndarray:
        """The first cached breakpoint > t + tolerance (tolerance: the StepController's landing tolerance at t) as a
        0- or 1-entry array; the cache is extended until it holds one or covers min(horizon, t_end)."""
        self.points = self.points[self.points > t + tolerance]
        horizon = min(float(horizon), self.t_end)
        while self.points.size == 0 and self.high < horizon:
            high = min(self.t_end, max(self.high, t) + self.span)
            found = self.system.corners(max(self.high, t), high)
            self.high = high
            if found.size > _BREAKPOINT_MANY:
                self.span *= 0.5
            elif found.size < _BREAKPOINT_FEW:
                self.span *= 2.0
            self.points = found[found > t + tolerance]
        return self.points[:1]   # the first suffices: the controller passes the same tolerance


def _step_to(start, t_new) -> float:
    """dt with start + dt == t_new in floating point when one exists (the system's stage time is start + dt: a step
    landing on an ideal source edge must evaluate the source exactly at the edge, its old level)."""
    dt = t_new - start
    reached = start + dt
    if reached != t_new:
        dt += t_new - reached
    return dt


def _ic_elements(system) -> list:
    return [element.name for element in system.netlist.elements if element.kind in 'CL' and not math.isnan(element.ic)]


def _worst_charge(system, error) -> str:
    """The element charge with the largest local error relative to its own size (a hint for a collapsing step)."""
    if error is None or not np.size(error):
        return ''
    pending = system.pending[-1]
    scale = np.maximum(np.abs(pending.charges), np.abs(system.charges))
    scale = np.maximum(scale, 1e-3 * float(scale.max()) + 1e-30)
    k = int(np.argmax(np.abs(error) / scale))
    return f'; largest local charge error in {system.element_charge_names[k]} ({float(np.abs(error[k])):.3g})'


def simulate_transient(netlist, t_end, *, scheme='bdf2', max_step=None, tolerance=1e-3, initial='rest',
                       adaptive=True, min_step=None, initial_step=None, record=None,
                       voltage_atol=ERROR_VOLTAGE_ATOL, current_atol=ERROR_CURRENT_ATOL, max_steps=MAX_STEPS,
                       label='circuit') -> TransientResult:
    """Transient of a circuit without field devices from t = 0 to t_end [s] (module header: loop, events, cost).
    scheme one of core.time_stepping.TIME_SCHEMES ('bdf2', 'backward_euler', 'tr_bdf2'); max_step default
    t_end / DEFAULT_STEP_DIVISIONS (with transmission lines at most CircuitSystem.step_limit); tolerance the
    relative local-error tolerance (rtol of CircuitSystem.error_norm, with voltage_atol [V] / current_atol [A];
    also caps the Newton reltol of a system built here); adaptive False: fixed steps of max_step (landing on
    breakpoints, no error control); min_step / initial_step as time_stepping.StepController.
    initial: 'rest' (every voltage and current 0, sources switched on at t = 0+; the netlist must not carry IC=),
    'operating_point' (the DC operating point at the sources' t = 0 values; IC= refused), 'ic' (SPICE UIC: capacitor
    voltages / inductor currents from IC=, the rest 0).
    record: None (every unknown, device terminal current and switch state) or names of nodes, 'I(<branch element>)'
    or branch element names, devices (all terminals) or 'I(<device>.<terminal>)', switches.
    Raises RuntimeError when the step falls below min_step (time, last Newton diagnosis, worst charge error), after
    MAX_RETAKES retakes at one time, or after max_steps attempts."""
    t_end = float(t_end)
    if not (math.isfinite(t_end) and t_end > 0.0):
        raise ValueError(f'{label}: t_end must be finite and > 0, got {t_end}')
    if scheme not in time_stepping.TIME_SCHEMES:
        raise ValueError(f'{label}: scheme must be one of {time_stepping.TIME_SCHEMES}, got {scheme!r}')
    if initial not in INITIAL_STATES:
        raise ValueError(f'{label}: initial must be one of {INITIAL_STATES}, got {initial!r}')
    if not 0.0 < tolerance < 1.0:
        raise ValueError(f'{label}: tolerance must be in (0, 1), got {tolerance}')
    if isinstance(netlist, str):
        netlist = parse_netlist(netlist, label)
    if isinstance(netlist, Netlist):
        netlist = CircuitSystem(netlist, label, reltol=min(RELTOL, tolerance))
    system = _system(netlist, label)
    label = system.label
    max_step = t_end / DEFAULT_STEP_DIVISIONS if max_step is None else float(max_step)
    if max_step > system.step_limit:     # transmission lines
        if initial_step is not None and initial_step <= max_step:
            initial_step = min(initial_step, system.step_limit)
        max_step = system.step_limit
    controller = time_stepping.StepController(scheme, max_step, adaptive=adaptive, initial_step=initial_step,
                                              min_step=min_step, label=label)
    ic = _ic_elements(system)
    if ic and initial != 'ic':
        raise ValueError(f"{label}: {', '.join(ic)} set IC=, which initial={initial!r} would ignore: use "
                         "initial='ic' (SPICE UIC) or drop IC=")

    recorder = _Recorder(system, record, label)
    if initial == 'operating_point':
        start = system.start(0.0)
        recorder.add_solution(start, start.iterations)
    else:
        system.reset(0.0)
        recorder.add_state(0.0, np.array(system.x), system.states)
    controller.reset(0.0)
    breakpoints = _Breakpoints(system, 0.0, t_end, max_step)
    events = {'start': 0, 'inside': 0, 'end': 0}
    event_times = []
    judged = False             # the first step from the initial state is taken unjudged, then the history restarts
    retakes = 0
    attempts = 0
    last_failure, last_error, last_norm = '', None, None
    while controller.t < t_end:
        attempts += 1
        if attempts > max_steps:
            raise RuntimeError(f'{label}: {max_steps} step attempts reached at t = {controller.t:.9g} s of '
                               f'{t_end:.9g} s ({controller.counters()}): raise max_steps or max_step / tolerance')
        t = controller.t
        tolerance_t = time_stepping.LAND_FRACTION * max(abs(t), controller.min_step)
        upcoming = np.concatenate((breakpoints.upcoming(t, t + 2.5 * max_step, tolerance_t),
                                   system.line_arrivals(t, t_end)))      # the arrivals are known step by step only
        if event_times:
            upcoming = np.concatenate((upcoming, event_times))
        try:
            controller.propose(t_end, upcoming)
        except RuntimeError as exc:
            hint = f'; last Newton failure: {last_failure}' if last_failure else ''
            if last_norm is not None:
                hint += f'; last error norm {last_norm:.3g}' + (last_error or '')
            raise RuntimeError(f'{label}: transient stopped at t = {t:.9g} s: {exc}{hint}') from None
        t_new = controller.pending_step[1]
        dt = _step_to(system.time, t_new)
        previous = controller.previous_step
        solution = system.step(scheme, dt, previous)
        if not solution.converged:
            last_failure = solution.message
            system.discard()
            controller.newton_failed()
            continue
        event = system.switch_event()
        if event is not None and event.at != 'end':
            system.discard()
            controller.discard()
            events[event.at] += 1
            retakes += 1
            if retakes > MAX_RETAKES:
                raise RuntimeError(f'{label}: {retakes} retakes for switching events at t = {t:.9g} s (switches '
                                   f'{", ".join(event.switches)}): the switching time does not settle; a '
                                   'control that hovers at the threshold needs hysteresis (VH), one that crosses '
                                   'it within a fraction of dt of a step start without a source corner there '
                                   '(a field-driven jump) a rise time')
            if event.at == 'inside':
                event_times = [event.time]
            else:
                system.flip_switches(event.switches)
                event_times = []
                if not controller.restart:
                    controller.mark_restart()
            continue
        iterations = sum(stage.iterations for stage in system.pending)
        if not judged:
            controller.accept(1.0 if adaptive else None)
        elif adaptive:
            norm = system.error_norm(rtol=tolerance, voltage_atol=voltage_atol, current_atol=current_atol)
            if not controller.judge(norm):
                last_norm = norm
                last_error = _worst_charge(system, system.local_error())
                system.discard()
                continue
        else:
            controller.accept(None)
        flipped = system.commit()
        if event is not None:
            events['end'] += 1
        recorder.add_solution(solution, iterations)
        if (flipped or not judged) and not controller.restart:
            controller.mark_restart()
        judged = True
        event_times = []
        retakes = 0
        last_failure, last_error, last_norm = '', None, None

    counters = controller.counters()
    counters.update({f'switch_events_{place}': count for place, count in events.items()})
    counters.update({f'circuit_{key}': value for key, value in system.diagnostics().items()})
    return recorder.result(counters, scheme, tolerance, initial, label)
