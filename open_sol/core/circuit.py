"""SPICE-like external circuits coupled to field solvers (numpy only): FieldCircuit, the coupling a field physics holds
as its `circuit` attribute, on the charge / flux-form engine core.circuit_mna.CircuitSystem (its `system`). The
netlist grammar lives in core.circuit_netlist (parse_netlist, Element, Netlist, ELEMENT_KINDS, ... re-exported here),
sources in core.circuit_sources.

Analyses (ANALYSES): stationary = the DC operating point (sources' DC values, inductors shorted, capacitors open, K
ignored; D / S / M / Q / J by Newton with gmin / source stepping, warm-started from the previous operating point);
harmonic = the AC phasors at physics.omega (a source without AC is 0, as in a SPICE AC analysis) of a LINEAR netlist:
D / S / M / Q / J raise there (a field-coupled harmonic solve has no operating point to linearise at); transient = one
implicit stage per solve_transient from the committed state, the sources' transient waveforms (DC without one). The
transient starts from the IC= values of C / L (SPICE UIC: capacitor voltage / inductor current, 0 without one, node
voltages 0; reset), or from the coupled operating point at the sources' transient values at the start time
(start_operating_point: a field's DC start; IC= raises there); IC= does not enter stationary or harmonic solves.

Field coupling (Schur complement on the field factor): a field physics provides circuit_ports(host) -> [(target,
column, voltage_scale, series, offset)] for its circuit-driven devices (target.name = the X element's feature; the
field rhs gains column x I, the device voltage is voltage_scale (column . x) + series I + offset) and
circuit_solve(rhs) (its factor; numpy or cupy, read through core.backend.to_host). FieldCircuit solves the field for
the rhs and for each column, forms the device impedance matrix Z = scale (C^T X) + diag(series) and the open-circuit
voltages V0 = scale (C^T x0) + offset, solves the circuit with the devices as V = Z I + V0, writes
target.circuit_current and returns the field solution x0 + X I.

Tuned capacitors (C ... TUNED_AT=f COIL=X2): a harmonic physics that passed tunable=True solves its operator at every
frequency of tuning_frequencies, calls tune(physics, host) there and then returns to its own frequency. The value is
tuned_capacitance of the device's own entry of Z at f (the other devices open); it stays over a change of the solve
frequency and is found again after forget_tuning() (a change of material).

Nonlinear field devices (a semiconductor junction): FieldCircuit(..., port_form='admittance') and solve_ports, which
takes the devices linearised at their present terminal voltages, I = Y (v(n+) - v(n-)) + I0, and closes the circuit
with them; the physics iterates (new voltages, new Y and I0) until they agree and calls it for every analysis, the AC
phasors about its own coupled operating point included, so nonlinear netlists are allowed there. No circuit_ports /
circuit_solve, no response cache; stages, commit / discard, history, error_norm and breakpoints as below.

Response cache: the column responses X (and C^T X) of an operator are kept in a small LRU (response_cache_size
entries, default RESPONSE_CACHE_SIZE, each n_unknowns x ports values: response_cache_bytes; a field physics whose
operators recur in a longer cycle, such as one per rotor position, raises it) keyed by the operator:
operator_changed() (no key) after a rebuild forgets every entry (one entry is ever live, as before);
operator_changed(key) with a hashable key that identifies the operator completely (e.g. (c0 / dt, rotor angle) of a
dt ladder) makes that key current and reuses its entry when it recurs. The columns must be fixed for a key (they are
not compared).

Transient protocol. Default (coefficients None, what every caller had): each step is backward Euler from the
committed state with c = 1 / dt (a restart: no history), the stage time = the caller's `time`; this is the old
companion model exactly (capacitor C (v - v_n) / dt, inductor (flux - flux_n) / dt with flux = L i + sum M i_j). The
first solve after reset() moves the reset state to time - dt; later steps must start at the committed time (a
RuntimeError otherwise: commit() every accepted step, discard() a rejected one; after restoring a field state
restore() the snapshot() saved with it, or reset()).
Upgraded callers (BDF2 / TR-BDF2, sub-steps) pass coefficients = stage_coefficients(scheme, dt, dt_previous, stage,
start=t) with `time` = coefficients.time; a field Newton loop re-solves a stage with new (Z, V0) (the pending stage is
replaced, warm start), then
    error = circuit.step_error()          # max of error_norm() (circuit LTE) and port_flux_error() (field ports)
    event = circuit.switch_event()        # SwitchEvent or None (circuit_mna header: start / inside / end)
    flipped = circuit.commit()  /  circuit.discard()
and lands on circuit.breakpoints(t0, t1). A stage that does not converge raises CircuitNotConverged (the caller
shrinks dt or gives up); flipped switch names from commit() (non-empty) mean the next step restarts (dt_previous None).

Port flux linkages: every transient solve records the port projections p_k = column_k . x of the field solution and
their stage rates (the stage formula of the circuit charges applied to p); port_flux_error weighs their local error
with flux_scale_k = voltage_scale_k / c (the flux linkage per projection when the port voltage is the stage derivative
of scale / c (column . x), as in the magnetic coils) or the caller's scales. The projections of the reset state are
the field's business: set_port_start(column . x_start) once after reset() before the first port_flux_error (it raises
without them); start_operating_point sets them from its own field solution.

History: one CircuitRecord per committed step (time, element currents in netlist order, node voltages in
netlist.nodes order, circuit Newton iterations and coupled solves of the step); result_table returns them as series
beside the element rows, series(quantity) one node voltage / element current (circuit_quantity: 'V(a)', 'V(a, b)',
'I(L1)') over time, the samples of a physics' circuit_probe feature (a 'timeseries' result derived values can
reduce)."""
import math
import re
from collections import OrderedDict, namedtuple
from dataclasses import dataclass, replace

import numpy as np

from . import time_stepping
from .backend import to_host
from .circuit_mna import ERROR_CURRENT_ATOL, ERROR_VOLTAGE_ATOL, RELTOL, CircuitSystem, StageCoefficients
from .circuit_netlist import (BRANCH_KINDS, ELEMENT_KINDS, GROUND_NAMES, NONLINEAR_KINDS,  # noqa: F401 (re-exported)
                              PARALLEL, Element, Netlist, parse_netlist)
from .circuit_sources import SourceSpec, parse_source, parse_value  # noqa: F401 (re-exported)
from .model_check import STRICT

ANALYSES = ('stationary', 'harmonic', 'transient')
# Element result columns (FieldCircuit.result_table)
RESULT_COLUMNS = ('element', 'kind', 'voltage_re', 'voltage_im', 'current_re', 'current_im')
RESULT_UNITS = ('', '', 'V', 'V', 'A', 'A')
RESPONSE_CACHE_SIZE = 4   # default operators whose port responses are kept (keyed operator_changed)
FLUX_ATOL = 1e-9          # [Wb] default absolute tolerance of the port flux-linkage local error
TIME_MATCH = 1e-9         # relative tolerance of a step's start / stage time against the circuit's (rounding of t + dt)

CircuitRecord = namedtuple('CircuitRecord', 'time currents node_voltages newton_iterations solves')
CircuitRecord.__doc__ = """One committed transient step: time [s], element currents [A] (netlist.elements order, as in
result rows), node voltages [V] (netlist.nodes order), the circuit Newton iterations of all its solves and the number
of coupled solves (field Newton iterations) of the step."""

CircuitQuantity = namedtuple('CircuitQuantity', 'text kind plus minus element unit')
CircuitQuantity.__doc__ = """A recorded circuit series (circuit_quantity): canonical text ('V(a, b)', 'I(L1)'), kind
'voltage' (node indices plus / minus in netlist.nodes, -1 = ground) or 'current' (element index in
netlist.elements), unit 'V' / 'A'."""
_QUANTITY = re.compile(r'^\s*([VvIi])\s*\(\s*([^,()\s]+)\s*(?:,\s*([^,()\s]+)\s*)?\)\s*$')
TunedValue = namedtuple('TunedValue', 'capacitance inductance')
TunedValue.__doc__ = """What a TUNED_AT capacitor was given: capacitance [F] and the inductance Im Z / omega [H] of its coil
at the tuned frequency, the other devices open."""
_Responses = namedtuple('_Responses', 'responses projected')     # X [n, m], C^T X [m, m]
_PortPoint = namedtuple('_PortPoint', 'time values')             # committed port projections (values None: unknown)
_PortStage = namedtuple('_PortStage', 'coefficients values rate flux_scale')


class CircuitNotConverged(RuntimeError):
    """A transient circuit stage did not converge (message: worst unknown, limiting devices): shrink dt and retake."""


def response_cache_bytes(unknowns, ports, value_bytes=16, entries=1) -> float:
    """Bytes of the cached field responses of `ports` circuit ports over `unknowns` field unknowns (value_bytes 16
    complex, 8 real): `entries` operators (1 for callers of operator_changed() without a key, up to the circuit's
    response_cache_size with keys)."""
    if entries < 1:
        raise ValueError(f'response_cache_bytes: entries must be >= 1, got {entries}')
    return float(entries) * float(unknowns) * float(ports) * float(value_bytes)


def tuned_capacitance(impedance, omega, kind) -> TunedValue:
    """TunedValue of a coil of complex impedance Z = R + j omega L: in series 1 / (omega^2 L), which cancels its
    reactance; 'PARALLEL' L / (R^2 + omega^2 L^2), which leaves the pair a pure resistance and gives the largest voltage
    for a voltage induced in the coil. ValueError unless L > 0."""
    impedance, omega = complex(impedance), float(omega)
    if not (math.isfinite(abs(impedance)) and impedance.imag > 0.0):
        raise ValueError(f'the coil has impedance {impedance:.6g} ohm at {omega / (2.0 * math.pi):.6g} Hz: no positive '
                         'inductance that a capacitor could cancel')
    capacitance = (impedance.imag / (omega * abs(impedance) ** 2) if kind == PARALLEL
                   else 1.0 / (omega * impedance.imag))
    return TunedValue(capacitance, impedance.imag / omega)


def circuit_quantity(netlist, text, label='circuit') -> CircuitQuantity:
    """CircuitQuantity of a series name of a flat Netlist: 'V(node)' (to ground), 'V(node1, node2)' (node1 - node2)
    or 'I(element)' (from n+ through the element; any element but K; of a T its port a); nodes case-sensitive ('0' /
    'gnd' ground), element names and the V / I case-insensitive. ValueError naming the nodes / elements otherwise."""
    match = _QUANTITY.match(str(text))
    if match is None:
        raise ValueError(f"{label}: {text!r} is no circuit quantity: write V(node), V(node1, node2) or I(element)")
    letter, first, second = match.group(1).upper(), match.group(2), match.group(3)
    canonical = f'{letter}({first}' + (f', {second})' if second is not None else ')')
    if letter == 'I':
        if second is not None:
            raise ValueError(f'{label}: {text!r}: I() takes one element name')
        names = [element.name.upper() for element in netlist.elements]
        if first.upper() not in names:
            raise ValueError(f"{label}: {text!r}: no element {first!r} (elements: "
                             f"{', '.join(element.name for element in netlist.elements)})")
        return CircuitQuantity(canonical, 'current', -1, -1, names.index(first.upper()), 'A')
    nodes = []
    for name in (first, second if second is not None else GROUND_NAMES[0]):
        if name.lower() in GROUND_NAMES:
            nodes.append(-1)
        elif name in netlist.nodes:
            nodes.append(netlist.nodes.index(name))
        else:
            raise ValueError(f"{label}: {text!r}: no node {name!r} (nodes: {', '.join(netlist.nodes)}; ground 0 / "
                             'gnd; node names are case-sensitive)')
    return CircuitQuantity(canonical, 'voltage', nodes[0], nodes[1], -1, 'V')


def ic_elements(netlist) -> list:
    """Names of the C / L elements of a flat Netlist that set IC= (their SPICE UIC start values)."""
    return [element.name for element in netlist.elements if element.kind in 'CL' and not math.isnan(element.ic)]


@dataclass(eq=False)
class _Port:
    target: object
    column: np.ndarray
    voltage_scale: complex
    series: complex
    offset: complex


class FieldCircuit:
    """An external circuit held by a field physics (its `circuit` attribute): a CircuitSystem of the netlist with the
    field devices (X elements) as V = Z I + V0 of the field's Schur complement. Stationary (solve_stationary), harmonic
    (solve_harmonic, the physics' omega) or transient (solve_transient, then commit() / discard()); module header:
    protocols. model_check: parse_netlist's. Keyword options go to CircuitSystem (reltol, vntol, abstol, gmin,
    event_fraction). tunable: the physics finds the values of TUNED_AT capacitors (module header), else they raise."""

    def __init__(self, netlist_text, label='external_circuit', model_check=STRICT, tunable=False, **options):
        self.label = label
        self._options = {**options, 'untuned_allowed': bool(tunable)}
        self.netlist = parse_netlist(netlist_text, label, model_check)
        self.system = CircuitSystem(self.netlist, label, **self._options)
        self.tuned_values = {}             # TUNED_AT capacitor -> TunedValue (empty until tune)
        self._due = frozenset(element.name for element in self.netlist.tuned)   # the ones to tune before a solve
        self._device_names = frozenset(element.device for element in self.netlist.devices)
        self._n_ports = len(self.system.port_names)
        self._nonlinear = tuple(element.name for element in self.netlist.nonlinear_elements)
        self.response_cache_size = RESPONSE_CACHE_SIZE   # operators kept with keys (the field physics may raise it)
        self._responses = OrderedDict()    # operator key -> _Responses (LRU, at most response_cache_size)
        self._revision = 0
        self._operator_key = ('revision', 0)
        self.n_solves = 0
        self.reset()

    @property
    def n_rows(self) -> int:
        """Circuit unknowns (non-ground nodes, internal nodes of device RS / RD, branch currents)."""
        return self.system.size

    @property
    def device_names(self) -> frozenset:
        return self._device_names

    def drives(self, target) -> bool:
        """Whether an X element names this coil / terminal (its .name is the feature name)."""
        return getattr(target, 'name', None) in self._device_names

    def replace_elements(self, elements) -> None:
        """New elements of a circuit that has not stepped (found values, winding capacitances); back to rest (reset).
        The X elements stay as they are."""
        self.netlist = replace(self.netlist, elements=tuple(elements))
        self.system = CircuitSystem(self.netlist, self.label, **self._options)
        self.reset()

    # --- tuned capacitors ---------------------------------------------------------
    @property
    def tuning_frequencies(self) -> tuple:
        """Distinct frequencies [Hz] at which tune() is due, ascending; () when every capacitor has its value."""
        return tuple(sorted({element.tuning.frequency for element in self.netlist.tuned if element.name in self._due}))

    def forget_tuning(self) -> None:
        """The field changed otherwise than in frequency (a material): the tuned capacitors are due again."""
        self._due = frozenset(element.name for element in self.netlist.tuned)

    def tune(self, physics, host) -> None:
        """Give the due capacitors of TUNED_AT = physics.omega / (2 pi) their value, from the port impedances of the
        physics' present operator (solved for `host`; the responses stay cached for the solve that follows)."""
        ports = self._ports(physics, host)
        columns = np.stack([port.column for port in ports], axis=1)
        diagonal = np.diag(self._port_impedance(physics, ports, columns)[1])
        places = {element.name.upper(): index for index, element in enumerate(self.netlist.devices)}
        values, tuned = dict(self.tuned_values), set()
        for element in self.netlist.tuned:
            here = math.isclose(2.0 * math.pi * element.tuning.frequency, physics.omega, rel_tol=1e-12)
            if element.name not in self._due or not here:
                continue
            try:
                values[element.name] = tuned_capacitance(diagonal[places[element.tuning.port.upper()]], physics.omega,
                                                         element.tuning.kind)
            except ValueError as exc:
                raise ValueError(f'{self.label}: {element.name} (TUNED_AT, COIL={element.tuning.port}): '
                                 f'{exc}') from None
            tuned.add(element.name)
        self._due -= tuned
        self.set_tuned(values)

    def set_tuned(self, values) -> None:
        """Put {capacitor name: TunedValue} into the circuit (tune, or a restored solution)."""
        if values == self.tuned_values:
            return
        self.tuned_values = dict(values)
        self.replace_elements(replace(element, value=values[element.name].capacitance) if element.name in values
                              else element for element in self.netlist.elements)

    def tuned_scalars(self) -> dict:
        """{<capacitor>_capacitance [F], <capacitor>_inductance [H]} of the tuned capacitors."""
        return {f'{name}_{key}': value for name, found in self.tuned_values.items()
                for key, value in found._asdict().items()}

    def operator_changed(self, key=None) -> None:
        """The field operator was rebuilt. No key: every cached port response is stale (forgotten). A hashable key
        identifying the new operator completely: that operator's cached responses are reused when it recurs (LRU of
        response_cache_size); a material / geometry change must still call operator_changed() without a key."""
        if key is None:
            self._revision += 1
            self._responses.clear()
            self._operator_key = ('revision', self._revision)
        else:
            self._operator_key = ('key', key)

    def reset(self, time=0.0) -> None:
        """Back to the initial state at `time` (a rerun: the IC= values, switch states from 0 V, no history, no pending
        step, port projections unknown, counters, the stationary warm start and an operating-point start cleared: a
        field starting from one calls start_operating_point again); the response cache stays."""
        time = float(time)
        system = self.system
        system.reset(time)
        system.operating = None
        system.last = None
        for name in system.counters:
            system.counters[name] = 0
        self.history = []
        self.operating_start = False   # the committed state is start_operating_point's (never moved by _anchor)
        self.last_kind = ''          # 'stationary' | 'harmonic' | 'transient'
        self._solution = None        # Solution / HarmonicResult of the last solve
        self._last_values = None     # its {element: (voltage, current)} (lazy)
        self.period_means = None     # set_periodic_samples' period means (result_table)
        self._steps = 0              # committed steps since reset
        self._step_iterations = 0    # circuit Newton iterations of the pending step's solves
        self._step_solves = 0        # coupled solves of the pending step
        self._port_points = [_PortPoint(time, np.zeros(0) if self._n_ports == 0 else None)]
        self._port_rate = None       # port projection rate of the step that reached the committed point
        self._port_pending = []      # _PortStage per pending stage

    # --- field coupling ---------------------------------------------------------
    def solve_stationary(self, physics, host, rhs):
        """Field solution of a stationary (DC) solve with the circuit closed through the devices: the operating point
        at the sources' DC values (inductors shorted, capacitors open; the physics' ports give its DC device
        relations). RuntimeError when no operating point is found (every continuation's diagnosis)."""
        return self._coupled_solve(physics, host, rhs, 'stationary')

    def start_operating_point(self, physics, host, rhs, time):
        """Field solution of a coupled DC start at `time` that becomes the committed transient state: reset(time),
        then the operating point of the circuit closed through the devices at the sources' TRANSIENT values at `time`
        (CircuitSystem.start: inductors shorted, capacitors open, K ignored, D / S / M / Q / J by Newton with gmin /
        source stepping, switches iterated to a consistent state; not solve_stationary's DC values). The committed
        point holds its capacitor charges, inductor fluxes, device charges and switch states, no history (the first
        step is backward Euler from it: a linear circuit at rest in that state stays there), and the port projections
        column . x of the returned field solution start the port flux local error. The physics' circuit_solve must be
        its DC operator (no capacitive term) and rhs its DC right-hand side at `time`. ValueError when C / L set IC=
        (the operating point would ignore them: start from the IC= state instead); RuntimeError when no operating
        point is found. No history row (the field records its own initial state)."""
        ic = ic_elements(self.netlist)
        if ic:
            raise ValueError(f"{self.label}: {', '.join(ic)} set IC=, which a start from the coupled operating point "
                             'would ignore: drop IC= or start from the IC= state (rest)')
        time = float(time)
        if not math.isfinite(time):
            raise ValueError(f'{self.label}: the operating-point start needs a finite time, got {time}')
        self.reset(time)
        solution = self._coupled_solve(physics, host, rhs, 'start', time=time)
        self.operating_start = True
        return solution

    def solve_harmonic(self, physics, host, rhs):
        """Field solution of the harmonic solve at physics.omega with the circuit closed through the devices (linear
        netlists only)."""
        if self._nonlinear:
            raise ValueError(f'{self.label}: {", ".join(self._nonlinear)}: nonlinear elements (D / S / M / Q / J) '
                             'cannot enter a field-coupled harmonic solve (no operating point to linearise at); use '
                             'R L C K V I E F G H T X, or a transient study')
        if self._due:
            raise RuntimeError(f"{self.label}: {', '.join(sorted(self._due))}: TUNED_AT needs tune() before the solve")
        return self._coupled_solve(physics, host, rhs, 'harmonic', omega=float(physics.omega))

    def solve_transient(self, physics, host, rhs, time, dt, coefficients=None):
        """Field solution of one transient stage with the circuit closed, from the committed state; pending until
        commit() (a Newton loop may solve the stage again). coefficients None: a backward-Euler step to `time` over dt
        (module header); else the StageCoefficients of stage_coefficients(...), `time` its stage time and dt its step.
        CircuitNotConverged when the circuit's Newton fails."""
        time, dt = float(time), float(dt)
        if not (math.isfinite(dt) and dt > 0.0 and math.isfinite(time)):
            raise ValueError(f'{self.label}: a transient circuit step needs a finite time and dt > 0, got {time}, {dt}')
        if coefficients is None:
            self._anchor(time - dt, dt)
            coefficients = self.system.stage_coefficients('backward_euler', dt)._replace(time=time)
        else:
            if not isinstance(coefficients, StageCoefficients):
                raise TypeError(f'{self.label}: coefficients must be StageCoefficients (stage_coefficients), got '
                                f'{type(coefficients).__name__}')
            if (abs(coefficients.time - time) > TIME_MATCH * max(abs(time), dt)
                    or abs(coefficients.dt - dt) > TIME_MATCH * dt):
                raise ValueError(f'{self.label}: the stage coefficients are for t = {coefficients.time:.12g} s, dt = '
                                 f'{coefficients.dt:.9g} s but the solve is at t = {time:.12g} s, dt = {dt:.9g} s')
        return self._coupled_solve(physics, host, rhs, 'transient', coefficients=coefficients)

    def solve_ports(self, analysis, admittance, current, *, time=None, omega=None, coefficients=None):
        """The circuit closed with the field devices I = Y V + I0 (`admittance` [m, m] and `current` [m], netlist X
        order `system.port_names`, V = v(n+) - v(n-); port_form 'admittance' only), the solve of a physics that
        linearises its own nonlinear devices. analysis 'stationary': the operating point at the sources' DC values, or
        their transient values at `time`, warm-started from the previous one; 'start': the same at `time`, committed
        as the transient state (IC= raises: start_operating_point); 'harmonic': the phasors at `omega` (complex Y, I0)
        about the last operating point; 'transient': the stage of `coefficients`, pending until commit() (call again
        with a new Y, I0 to iterate). Returns (Solution / HarmonicResult, port voltages [m], port currents [m]).
        RuntimeError without an operating point, CircuitNotConverged of a stage."""
        system = self.system
        if system.port_form != 'admittance':
            raise RuntimeError(f"{self.label}: solve_ports needs FieldCircuit(..., port_form='admittance')")
        if analysis == 'stationary':
            warm = system.operating
            solution = system.operating_point(time, admittance, current, x0=None if warm is None else warm.x)
        elif analysis == 'start':
            ic = ic_elements(self.netlist)
            if ic:
                raise ValueError(f"{self.label}: {', '.join(ic)} set IC=, which a start from the coupled operating "
                                 'point would ignore: drop IC=')
            warm = system.operating
            solution = system.start(time, admittance, current, x0=None if warm is None else warm.x)
            self.operating_start = True
        elif analysis == 'harmonic':
            if system.operating is None:
                raise RuntimeError(f'{self.label}: the phasors need the operating point first')
            solution = system.harmonic(omega, admittance, current, at=system.operating)
        elif analysis == 'transient':
            solution = system.stage(coefficients, admittance, current)
            self._step_iterations += solution.iterations
            self._step_solves += 1
            if not solution.converged:
                self._port_pending = self._port_pending[:coefficients.stage]
                raise CircuitNotConverged(solution.message)
            self._record_ports(coefficients, np.zeros(0), np.zeros(0))   # no flux linkages: error_norm alone
        else:
            raise ValueError(f'{self.label}: analysis must be stationary, start, harmonic or transient, got '
                             f'{analysis!r}')
        self._solution = solution
        self._last_values = None
        self.last_kind = 'stationary' if analysis == 'start' else analysis
        self.n_solves += 1
        x = np.concatenate([solution.x, np.zeros(1, dtype=solution.x.dtype)])   # ground last
        nodes = np.array([element.nodes for element in self.netlist.devices], dtype=np.intp).reshape(-1, 2)
        return solution, x[nodes[:, 0]] - x[nodes[:, 1]], system.port_currents(solution)

    def _ports(self, physics, host) -> list:
        """The physics' ports in netlist X order; ValueError when they do not match the X elements one to one."""
        given = {}
        for target, column, scale, series, offset in physics.circuit_ports(host):
            given[target.name] = _Port(target, to_host(column), scale, series, offset)
        missing = sorted(self._device_names - set(given))
        extra = sorted(set(given) - self._device_names)
        if missing or extra:
            raise ValueError(f'{self.label}: X elements name {", ".join(missing) or "-"} but the physics has no '
                             f"circuit-driven feature of that name; circuit-driven features {', '.join(extra) or '-'} "
                             'are named by no X element')
        return [given[name] for name in self.system.port_names]

    def _port_responses(self, physics, ports, columns, size) -> _Responses:
        """Cached (X, C^T X) of the current operator (solved and stored when missing)."""
        key = self._operator_key
        entry = self._responses.get(key)
        if entry is not None and entry.responses.shape == (size, len(ports)):
            self._responses.move_to_end(key)
            return entry
        responses = np.stack([to_host(physics.circuit_solve(port.column)) for port in ports], axis=1)
        entry = _Responses(responses, columns.T @ responses)
        self._responses[key] = entry
        self._responses.move_to_end(key)
        while len(self._responses) > self.response_cache_size:
            self._responses.popitem(last=False)
        return entry

    def _port_impedance(self, physics, ports, columns) -> tuple:
        """(_Responses of the present operator, Z [m, m] of the ports, every other source off)."""
        found = self._port_responses(physics, ports, columns, columns.shape[0])
        scales = np.array([port.voltage_scale for port in ports])
        return found, scales[:, None] * found.projected + np.diag([port.series for port in ports])

    def _coupled_solve(self, physics, host, rhs, analysis, *, omega=None, coefficients=None, time=None):
        system = self.system
        ports = self._ports(physics, host)
        base = to_host(physics.circuit_solve(rhs))
        impedance = open_voltage = None
        if ports:
            columns = np.stack([port.column for port in ports], axis=1)
            (responses, projected), impedance = self._port_impedance(physics, ports, columns)
            scales = np.array([port.voltage_scale for port in ports])
            base_projection = columns.T @ base
            open_voltage = scales * base_projection + np.array([port.offset for port in ports])
        if analysis == 'stationary':
            warm = system.operating
            solution = system.operating_point(None, impedance, open_voltage, x0=None if warm is None else warm.x)
        elif analysis == 'start':   # the operating point at the transient values at `time`, committed
            solution = system.start(time, impedance, open_voltage)
        elif analysis == 'harmonic':
            solution = system.harmonic(omega, impedance, open_voltage)
        else:
            solution = system.stage(coefficients, impedance, open_voltage)
            self._step_iterations += solution.iterations
            self._step_solves += 1
            if not solution.converged:
                self._port_pending = self._port_pending[:coefficients.stage]
                raise CircuitNotConverged(solution.message)
        self._solution = solution
        self._last_values = None
        self.last_kind = 'stationary' if analysis == 'start' else analysis
        self.n_solves += 1
        if not ports:
            if analysis == 'transient':
                self._record_ports(coefficients, np.zeros(0), np.zeros(0))
            return base
        currents = system.port_currents(solution)
        for port, current in zip(ports, currents):
            port.target.circuit_current = complex(current)
        if analysis == 'transient':
            self._record_ports(coefficients, np.real(base_projection + projected @ currents),
                               np.real(scales) / coefficients.c)
        elif analysis == 'start':   # the committed field state's projections (set_port_start)
            self._port_points = [_PortPoint(time, np.real(base_projection + projected @ currents))]
        return base + responses @ currents

    # --- transient state ----------------------------------------------------------
    def _anchor(self, start, dt) -> None:
        """Check that a step starts at the committed time; before the first committed step the reset state moves to
        `start` (the field's start time), an operating-point start never (it was solved at its own time)."""
        committed = self.system.time
        if abs(committed - start) <= TIME_MATCH * max(abs(start), dt):
            return
        if self._steps == 0 and not self.system.pending and not self.operating_start:
            values = self._port_points[0].values
            self.system.reset(start)
            self._port_points = [_PortPoint(start, values)]
            return
        raise RuntimeError(f'{self.label}: the field steps from t = {start:.12g} s but the circuit is committed at '
                           f't = {committed:.12g} s (commit() every accepted step, discard() a rejected one, restore() '
                           'the snapshot() of a restored field state, or reset(); an operating-point start is solved '
                           "at the field's start time)")

    def stage_coefficients(self, scheme, dt, dt_previous=None, stage=0, *, start=None) -> StageCoefficients:
        """CircuitSystem.stage_coefficients from the committed time (dt_previous None: restart, backward Euler);
        start = the field's step start, checked against the committed time (and the reset state moved to it before
        the first committed step)."""
        if start is not None:
            self._anchor(float(start), float(dt))
        return self.system.stage_coefficients(scheme, dt, dt_previous, stage)

    def stage_count(self, scheme, dt_previous) -> int:
        """Stages of one step (2: TR-BDF2 with history, else 1)."""
        return self.system.stage_count(scheme, dt_previous)

    def _record_ports(self, coefficients, values, flux_scale) -> None:
        """Pending port projections of a stage with their stage rate (None when a history value is unknown)."""
        c = coefficients
        terms = [(c.w_n, self._port_points[0].values)]
        if c.w_previous:
            terms.append((c.w_previous, self._port_points[1].values if len(self._port_points) > 1 else None))
        if c.w_rate:
            terms.append((c.w_rate, self._port_rate))
        if c.w_stage:
            terms.append((c.w_stage, self._port_pending[0].values if self._port_pending else None))
        rate = c.c * values
        for weight, history in terms:
            if history is None:
                rate = None
                break
            rate = rate + weight * history
        self._port_pending = self._port_pending[:c.stage] + [_PortStage(c, values, rate, flux_scale)]

    def set_port_start(self, projections) -> None:
        """Port projections column_k . x of the committed field state (netlist X order) after reset(), before the
        first step: the history point of the port flux-linkage local error."""
        if self._steps or self.system.pending:
            raise RuntimeError(f'{self.label}: set_port_start only after reset(), before the first step')
        values = np.real(np.asarray(to_host(projections))).astype(np.float64).reshape(-1)
        if values.size != self._n_ports or not np.all(np.isfinite(values)):
            raise ValueError(f'{self.label}: set_port_start needs {self._n_ports} finite projections, got {values}')
        self._port_points = [_PortPoint(self._port_points[0].time, values)]

    def commit(self) -> tuple:
        """Accept the pending step: the circuit's committed state (history, rates, switch states), the port
        projections and a history row. Returns the switches flipped at the step end (non-empty: the next step restarts
        by backward Euler)."""
        system = self.system
        pending = system.pending
        if not pending:
            raise RuntimeError(f'{self.label}: commit() without a transient solve')
        last = pending[-1]
        if not all(solution.converged for solution in pending):
            raise RuntimeError(f'{self.label}: the pending step did not converge: {last.message}')
        if len(self._port_pending) != len(pending) or self._port_pending[-1].coefficients is not last.coefficients:
            raise RuntimeError(f'{self.label}: the pending port projections do not match the pending circuit stages '
                               '(solve every stage through solve_transient)')
        port = self._port_pending[-1]
        flipped = system.commit()
        values = system.element_values(last)
        currents = np.array([float(values[element.name][1]) for element in self.netlist.elements])
        self.history.append(CircuitRecord(last.time, currents, last.x[:len(self.netlist.nodes)].copy(),
                                          self._step_iterations, self._step_solves))
        point = _PortPoint(last.time, port.values)
        if last.coefficients.restart:
            self._port_points = [point, self._port_points[0]]
        else:
            self._port_points = [point] + self._port_points[:3]
        self._port_rate = port.rate
        self._port_pending = []
        self._steps += 1
        self._step_iterations = self._step_solves = 0
        return flipped

    def discard(self) -> None:
        """Drop the pending step (rejected, failed or retaken): the committed state is untouched."""
        self.system.discard()
        self._port_pending = []
        self._step_iterations = self._step_solves = 0

    def flip_switches(self, names) -> None:
        """Flip voltage-controlled switches at the committed time (a 'start' SwitchEvent, after discard())."""
        self.system.flip_switches(names)

    def snapshot(self) -> dict:
        """The committed transient state (circuit history and switch states, port projections, history rows, the
        last solve) for restore(): what a field solver's solution_state keeps beside its own state (time continuity).
        RuntimeError with a pending step."""
        return {'system': self.system.snapshot(), 'history': list(self.history), 'steps': self._steps,
                'operating_start': self.operating_start,
                'port_points': list(self._port_points), 'port_rate': self._port_rate, 'last_kind': self.last_kind,
                'solution': self._solution,
                'last_values': self._last_values if self.last_kind == 'periodic' else None,
                'period_means': self.period_means}

    def restore(self, snapshot) -> None:
        """Back to a snapshot() of this circuit (no pending step; the response cache and counters stay)."""
        self.system.restore(snapshot['system'])
        self.history = list(snapshot['history'])
        self._steps = snapshot['steps']
        self.operating_start = snapshot.get('operating_start', False)
        self._port_points = list(snapshot['port_points'])
        self._port_rate = snapshot['port_rate']
        self._port_pending = []
        self.last_kind = snapshot['last_kind']
        self._solution = snapshot['solution']
        self._last_values = snapshot.get('last_values')   # kept for a periodic state (its solution is no one solve)
        self.period_means = snapshot.get('period_means')
        self._step_iterations = self._step_solves = 0

    # --- events, breakpoints, local error -----------------------------------------
    def switch_event(self):
        """SwitchEvent of the pending step or None (core.circuit_mna header: start / inside / end)."""
        return self.system.switch_event()

    def breakpoints(self, t0, t1) -> np.ndarray:
        """Sorted times in (t0, t1] to land on: source waveform corners, time-controlled switch crossings and
        jumps arriving through transmission lines (known from the committed steps: ask again after each)."""
        return self.system.breakpoints(t0, t1)

    def local_error(self) -> np.ndarray:
        """Signed local error of the circuit's element charges y of the pending step (CircuitSystem.local_error)."""
        return self.system.local_error()

    def error_norm(self, error=None, **options) -> float:
        """Weighted circuit local-error norm, 1 = on tolerance (CircuitSystem.error_norm: rtol, voltage_atol,
        current_atol, kind)."""
        return self.system.error_norm(error, **options)

    def port_flux_error(self, *, scales=None, rtol=RELTOL, atol=FLUX_ATOL, kind='max') -> float:
        """Weighted norm (1 = on tolerance) of the local error of the port flux linkages lambda_k = scale_k (column_k
        . x) of the pending step: scales None = voltage_scale / c of the last stage (module header), else per port;
        BDF from the committed projections since the last restart, TR-BDF2 from the stage rates; weights rtol
        max(|lambda_new|, |lambda_n|) + atol [Wb]. 0 without ports. RuntimeError when the projections of the reset
        state are needed but unknown (set_port_start)."""
        pending = self.system.pending
        if not pending:
            raise RuntimeError(f'{self.label}: no pending step')
        last_stage = pending[-1]
        coefficients = last_stage.coefficients
        if (not all(solution.converged for solution in pending)
                or coefficients.stage != self.system.stage_count(coefficients.scheme, coefficients.dt_previous) - 1):
            raise RuntimeError(f'{self.label}: the pending step is not fully solved')
        if not self._port_pending or self._port_pending[-1].coefficients is not coefficients:
            raise RuntimeError(f'{self.label}: the pending port projections do not match the pending circuit stage')
        if self._n_ports == 0:
            return 0.0
        last = self._port_pending[-1]
        scale = last.flux_scale if scales is None else np.asarray(scales, dtype=np.float64).reshape(-1)
        if scale.shape != (self._n_ports,):
            raise ValueError(f'{self.label}: port_flux_error needs {self._n_ports} scales, got {scale.shape}')
        unknown = (f'{self.label}: the port projections of the reset state are unknown: call set_port_start(column . '
                   'x_start) after reset()')
        if coefficients.scheme == 'tr_bdf2' and not coefficients.restart:
            rates = (self._port_rate, self._port_pending[0].rate, last.rate)
            if any(rate is None for rate in rates):
                raise RuntimeError(unknown)
            error = time_stepping.tr_bdf2_local_error(coefficients.dt, *rates)
        else:
            count = 2 if coefficients.restart else coefficients.order + 2
            points = [_PortPoint(coefficients.time, last.values)]
            for point in self._port_points[:count - 1]:
                if point.values is None:
                    break
                points.append(point)
            if len(points) < 2:
                raise RuntimeError(unknown)
            error = time_stepping.bdf_local_error(coefficients.order, [p.time for p in points],
                                                  [p.values for p in points])
        previous = self._port_points[0].values
        return time_stepping.error_norm(scale * error, scale * last.values,
                                        None if previous is None else scale * previous, rtol=rtol, atol=atol,
                                        kind=kind)

    def step_error(self, *, rtol=RELTOL, voltage_atol=ERROR_VOLTAGE_ATOL, current_atol=ERROR_CURRENT_ATOL,
                   flux_atol=FLUX_ATOL, flux_scales=None, kind='max') -> float:
        """Local-error norm of the pending step for a step controller: the larger of the circuit's error_norm and the
        port flux linkages' port_flux_error (1 = on tolerance)."""
        return max(self.error_norm(rtol=rtol, voltage_atol=voltage_atol, current_atol=current_atol, kind=kind),
                   self.port_flux_error(scales=flux_scales, rtol=rtol, atol=flux_atol, kind=kind))

    def diagnostics(self) -> dict:
        """CircuitSystem.diagnostics plus the solves and cached port responses."""
        return dict(self.system.diagnostics(), coupled_solves=self.n_solves, cached_responses=len(self._responses))

    def set_periodic(self, results, period, n_samples) -> None:
        """Publish a periodic steady state found outside the circuit's own analyses (a field's harmonic balance that
        closes the circuit rows itself, CircuitSystem.harmonic_operator): results = one CircuitSystem HarmonicResult per
        kept harmonic order (omega = order x 2 pi / period, its x, the sources' phasors of that order; the dc real),
        synthesised x(t) = Re sum_k X_k exp(j omega_k t) at n_samples + 1 times t_i = i period / n_samples, i = 0 ..
        n_samples (first = last: a trapezoid over them integrates the period exactly) into `history` (series(),
        circuit_probe; Newton iterations and coupled solves 0) and result_table() (last_kind 'periodic': the rows at
        t = period, real, beside the period's series). Replaces the history (reset() first)."""
        period, n_samples = float(period), int(n_samples)
        if not (math.isfinite(period) and period > 0.0 and n_samples >= 1):
            raise ValueError(f'{self.label}: set_periodic needs a period > 0 and n_samples >= 1, got {period}, '
                             f'{n_samples}')
        times = np.arange(n_samples + 1) * (period / n_samples)
        times[-1] = period
        elements = self.netlist.elements
        n_nodes = len(self.netlist.nodes)
        currents = np.zeros((times.size, len(elements)))
        voltages = np.zeros((times.size, len(elements)))
        nodes = np.zeros((times.size, n_nodes))
        for result in results:
            phases = np.exp(1j * float(result.omega) * times)[:, None]
            values = self.system.element_values(result)
            voltages += np.real(phases * np.array([complex(values[element.name][0]) for element in elements]))
            currents += np.real(phases * np.array([complex(values[element.name][1]) for element in elements]))
            nodes += np.real(phases * np.asarray(result.x)[None, :n_nodes])
        self.history = [CircuitRecord(float(time), currents[i].copy(), nodes[i].copy(), 0, 0)
                        for i, time in enumerate(times)]
        self.last_kind = 'periodic'
        self._solution = tuple(results)
        self._last_values = {element.name: (complex(voltages[-1, k]), complex(currents[-1, k]))
                             for k, element in enumerate(elements)}
        self.period_means = None

    def set_periodic_samples(self, times, voltages, currents, node_voltages, means) -> None:
        """Publish a periodic steady state solved in time outside the circuit's own analyses (a netlist with devices or
        switches: physics.magnetic.periodic_circuit): element voltages [V] and currents [A] [m, n_elements]
        (netlist.elements order) and node voltages [m, n_nodes] at increasing times [m] from 0 to the period (both ends,
        any spacing), into history / series() / result_table() as set_periodic does, and `means` {name: value} of period
        means [W] that result_table() adds as they are (lists follow its rows). Replaces the history."""
        times = np.asarray(times, dtype=np.float64)
        elements = self.netlist.elements
        shape = (times.size, len(elements))
        if times.size < 2 or times[0] != 0.0 or np.any(np.diff(times) <= 0.0) or voltages.shape != shape \
                or currents.shape != shape or node_voltages.shape != (times.size, len(self.netlist.nodes)):
            raise ValueError(f'{self.label}: set_periodic_samples needs increasing times from 0 and matching samples')
        self.history = [CircuitRecord(float(time), currents[i].copy(), node_voltages[i].copy(), 0, 0)
                        for i, time in enumerate(times)]
        self.last_kind = 'periodic'
        self._solution = ()
        self._last_values = {element.name: (complex(voltages[-1, k]), complex(currents[-1, k]))
                             for k, element in enumerate(elements)}
        self.period_means = dict(means)

    # --- results ------------------------------------------------------------------
    @property
    def last(self):
        """{element name: (voltage, current)} (complex) of the last solve, None before one."""
        if self._solution is None:
            return None
        if self._last_values is None:
            self._last_values = {name: (complex(voltage), complex(current)) for name, (voltage, current)
                                 in self.system.element_values(self._solution).items()}
        return self._last_values

    def result_table(self) -> dict:
        """'table' result of the last solve: one row per element [element, kind, voltage re / im, current re / im]
        (transient: real values, plus the committed steps' 'times', per element 'current_<name>', per node
        'voltage_<node>', 'newton_iterations' and 'coupled_solves' series; periodic (set_periodic): the values at the
        period's end and the 'times', current_ and voltage_ series of one period, after set_periodic_samples also its
        period means)."""
        last = self.last
        if last is None:
            raise RuntimeError(f'{self.label}: no circuit solve yet')
        rows = [[element.name, ELEMENT_KINDS[element.kind], *self._parts(last[element.name])]
                for element in self.netlist.elements]
        result = {'kind': 'table', 'columns': list(RESULT_COLUMNS), 'units': list(RESULT_UNITS), 'rows': rows,
                  'analysis': self.last_kind}
        if self.last_kind in ('transient', 'periodic') and self.history:
            history = self.history
            result['times'] = [record.time for record in history]
            currents = np.array([record.currents for record in history])
            for k, element in enumerate(self.netlist.elements):
                result[f'current_{element.name}'] = currents[:, k].tolist()
            voltages = np.array([record.node_voltages for record in history])
            for k, node in enumerate(self.netlist.nodes):
                result[f'voltage_{node}'] = voltages[:, k].tolist()
            if self.last_kind == 'transient':
                result['newton_iterations'] = [record.newton_iterations for record in history]
                result['coupled_solves'] = [record.solves for record in history]
        if self.last_kind == 'periodic' and self.period_means is not None:
            result.update(self.period_means)
        return result

    def series(self, quantity) -> tuple:
        """(times [s], values, CircuitQuantity) of a node voltage or element current (circuit_quantity text or a
        CircuitQuantity of this netlist) over the committed transient steps since reset (float64 arrays, empty
        before the first step; the reset state is no sample), or after set_periodic over one period (t = 0 .. period,
        both ends)."""
        if not isinstance(quantity, CircuitQuantity):
            quantity = circuit_quantity(self.netlist, quantity, self.label)
        history = self.history
        times = np.array([record.time for record in history], dtype=np.float64)
        if quantity.kind == 'current':
            values = np.array([record.currents[quantity.element] for record in history], dtype=np.float64)
        else:
            values = np.zeros(times.size)
            for node, sign in ((quantity.plus, 1.0), (quantity.minus, -1.0)):
                if node >= 0:
                    values += sign * np.array([record.node_voltages[node] for record in history], dtype=np.float64)
        return times, values, quantity

    @staticmethod
    def _parts(values):
        voltage, current = values
        return [voltage.real, voltage.imag, current.real, current.imag]
