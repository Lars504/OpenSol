"""Charge / flux-form modified nodal analysis of a flat circuit Netlist (numpy only, dense float64; circuits are small):
CircuitSystem, the engine under the external circuits (FieldCircuit of core.circuit, the standalone analyses) with
nonlinear devices (core.circuit_devices), switches, field ports and one stage solver for every implicit scheme of
core.time_stepping.

Unknowns x (names: unknown_names): the node voltages (netlist order, ground removed), one internal node per series
resistance > 0 of a device model (circuit_devices.DEVICE_SERIES: '<diode>#internal', the junction's anode side;
'<jfet>#drain', '<jfet>#source'; the resistor sits between the terminal's node and it), then the branch
currents 'I(<name>)' of the V L X E H elements in netlist order (current from n+ through the element to n-), then the
two port currents 'I(<name>)' and 'I(<name>#2)' of each T element (into the line at a+ / b+). One equation per unknown:
KCL at each node (sum of the currents leaving it into elements) and the branch relation of each branch element (v(n+) -
v(n-) = V(t), = d flux / dt, = Z I + V0, ...).

Form F(x, t) + dQ(x)/dt = 0 with Q = P y, y the ELEMENT charges (element_charge_names): capacitor charges C v,
inductor flux linkages L i + sum_j M i_j (K couplings; Q of the inductor row is -flux), device terminal charges.
F = G0 x (R, RS, E G F H, branch incidences, constant) + switch conductances (state frozen within a step) + device
currents (vectorised per model) + source terms + field-port rows + the arriving waves of T elements. Every implicit
stage solves
    F(x) + c Q(x) + h = 0,   h = P h_y,   h_y = w_n y_n + w_previous y_n-1 + w_rate y'_n + w_stage y_g
(stage_coefficients maps the core.time_stepping schemes onto (c, weights); y' is the stage's dy/dt = c y + h_y, kept
per point so element currents (capacitors, device charges) and the TR history come from the same formula).

Field ports: an X element's branch row is v(n+) - v(n-) = sum_l Z[k, l] I_l + V0[k] (k, l over netlist.devices in
order; Z, V0 handed to every solve by the field's Schur complement; real for stationary / transient solves, complex
for harmonic ones). A netlist with X elements needs (Z, V0) on every solve. port_form 'admittance' (a nonlinear field
device linearised at its terminal voltages: a semiconductor junction, whose impedance need not exist) reads the same two
arguments as (Y, I0) instead: the branch row is I_k = sum_l Y[k, l] (v(n+) - v(n-))_l + I0[k].

Transmission lines (T: core.circuit_lines.DelayLines, whose header has the equations): the branch row of a port reads
v - Z0 i - (the wave arriving there) = 0. In a transient that wave is a number known from the committed past, so a line
is a constant in every stage whatever its scheme and coefficients; steps are at most as long as the shortest delay
(else ValueError; step_limit and capped_step: what a driver takes), the jumps on their way are breakpoints (corners():
those of the sources and timed switches alone) and a step end on any breakpoint is a corner of the waves. At an
operating point the wave is what the other port sends now (v_1 = v_2, i_1 = -i_2), at a frequency that times
exp(-j omega TD).

Newton (stage / operating point): SPICE3 device limiting round trip (limit_from = the previous evaluation's
junctions; any limited device = not converged), gmin across junctions (GMIN), convergence when no device limited and
for every row |dx| <= reltol max(|x|, |x_new|) + (vntol for voltages | abstol for currents) and the residual
|R| <= reltol (sum of |terms| of the row) + (abstol for KCL rows | vntol for branch rows); the accepted point is the
last iterate x + dx with charges / device currents linearised to it. Linear netlists (no D / M / Q / J) take one solve.
A stage returns a Solution with `converged` (False: message names the worst unknown, the elements at it and the
devices still limiting; the caller shrinks dt) or raises with require=True. The operating point tries plain Newton,
then gmin stepping (a shunt from every node to ground, GMIN_STEP_START down to 0), then source stepping (all
independent sources and V0 ramped 0 -> 1), and raises with every attempt's diagnosis; voltage-controlled switches are
iterated to a consistent state.

Time stepping protocol (no arrays in the caller): reset(t) (IC= start, SPICE UIC: capacitor charges C IC, inductor
currents IC, node voltages 0) or start(t) (operating point), then per step:
    coefficients = system.stage_coefficients(scheme, dt, dt_previous, stage)   # dt_previous None: restart (BE)
    result = system.stage(coefficients, impedance, open_voltage)                 # stage 0 (TR-BDF2: then 1)
    (or result = system.step(scheme, dt, dt_previous) for all stages without ports)
    error = system.error_norm()           # adaptive: LTE of y mapped onto x (V / A tolerances), 1 = on tolerance
    event = system.switch_event()         # None, or SwitchEvent(time, switches, at)
    system.commit()  /  system.discard()
Each solve is pending (repeated stage() calls of one stage, e.g. by a field Newton loop, replace it) until commit();
discard() leaves no trace. switch_event: a voltage-controlled switch whose control voltage at the step end implies a
flip (circuit_devices.switch_next_state) gives the crossing time by linear interpolation of the control voltage
between t_n and t_n+1, its value at t_n being the right limit there when t_n sits on a source corner or has no
committed step yet (the start probe: a backward-Euler solve over event_fraction dt, charges and field-port currents
held), so a control that an ideal edge at t_n pushes past its threshold reports 'start'; at 'end' (within
event_fraction dt of t_n+1): commit() flips it (the caller restarts by backward Euler); 'inside': discard() and
retake landing on event.time (a breakpoint); 'start' (within event_fraction dt of t_n): discard(),
flip_switches(event.switches) and retake from t_n with a restart. A time-controlled switch (on
while its PULSE / PWM waveform > SWITCH_ON_LEVEL) takes its state at the middle of each step; its level crossings are
breakpoints, and a step jumping over one reports an 'inside' event at the exact crossing.

Harmonic: small-signal (G + j omega C) x = -s_ac at a linearisation point (linear netlist: exact; with D / M / Q / J the
last operating_point() unless `at` is given), AC phasors of the V / I sources, ports (Z, V0) complex; omega scalar or
1-D (batched).

Time forms (time_form, source_waveforms, switch_conductance, device_samples, element_waveforms, ...): the parts of
F + dQ/dt = 0 at many times at once, for callers that discretise a whole period themselves (the periodic steady state of
a circuit with devices or switches: physics.magnetic.periodic_circuit). They read no transient state and change none."""
import math
from collections import namedtuple
from dataclasses import dataclass

import numpy as np

from . import circuit_devices as devices
from . import time_stepping
from .circuit_lines import MAX_DIVISIONS, DelayLines, step_divisions
from .circuit_netlist import MODEL_DEVICES, SWITCH_ON_LEVEL, TRANSISTOR_KINDS, Netlist, line_step_text
from .circuit_sources import SwitchControl

RELTOL = 1e-3                 # Newton relative tolerance (also the default LTE rtol)
VNTOL = 1e-6                  # [V] Newton absolute tolerance of voltages (and branch-row residuals)
ABSTOL = 1e-12                # [A] Newton absolute tolerance of currents (and KCL residuals)
GMIN = 1e-12                  # [S] conductance across every pn junction and MOSFET channel (circuit_devices gmin)
ERROR_VOLTAGE_ATOL = 1e-6     # [V] default absolute tolerance of the local-error norm on voltages
ERROR_CURRENT_ATOL = 1e-9     # [A] default absolute tolerance of the local-error norm on currents
STAGE_ITERATIONS = 40         # Newton iterations of a stage before it reports non-convergence
OP_ITERATIONS = 100           # Newton iterations of one operating-point solve (also each continuation solve)
GMIN_STEP_START = 1e-2        # [S] first node shunt of gmin stepping
GMIN_STEP_FACTOR = 10.0       # shunt reduction per successful gmin step (shrinks by sqrt after a failure)
SOURCE_STEP_START = 0.1       # first source-scale increment of source stepping
SOURCE_STEP_MIN = 1e-4        # source stepping gives up below this increment
CONTINUATION_SOLVES = 400     # Newton solves per continuation (gmin or source stepping) before giving up
SWITCH_ROUNDS = 20            # operating point: rounds of switch-state updates before raising (oscillation)
EVENT_FRACTION = 1e-3         # a switching crossing this fraction of dt from a step end counts as at that end
MAX_START_FLIPS = 8           # flip_switches at one time more often than this raises (chattering)
ANALYSES = ('operating_point', 'transient')
PORT_FORMS = ('impedance', 'admittance')   # what the port arguments of a solve hold: (Z, V0) or (Y, I0)
LINE_PORT_SUFFIX = '#2'       # name suffix of a line's port 2 current
EVENT_PLACES = ('start', 'inside', 'end')

_ROUNDING = 16.0 * float(np.finfo(np.float64).eps)

StageCoefficients = namedtuple('StageCoefficients', 'scheme stage start time dt dt_previous c w_n w_previous w_rate '
                                                    'w_stage order restart')
StageCoefficients.__doc__ = """One implicit stage of a step from `start` (the committed time) to start + dt: solve at
`time` F + c Q + h = 0 with h_y = w_n y_n + w_previous y_n-1 + w_rate y'_n + w_stage y_g (stage 0 / 1 of TR-BDF2);
order: the step's error order (1 after a restart); restart: dt_previous None (backward Euler, history dropped)."""
SwitchEvent = namedtuple('SwitchEvent', 'time switches at')
SwitchEvent.__doc__ = """A switching inside the pending step: estimated crossing time, the switch element names, and
at = 'start' | 'inside' | 'end' (module header: what the caller does)."""
TimeForm = namedtuple('TimeForm', 'conductance capacitance sources')
TimeForm.__doc__ = """The constant matrices of F + dQ/dt = 0 (copies): conductance G0 [n, n], capacitance C0 [n, n] of
the linear elements (switches and D / M / Q / J left out; a field port's branch row reads v(n+) - v(n-) alone), sources
S [n, n_sources]: F gains S s(t), s the CircuitSystem.sources values."""
DeviceSamples = namedtuple('DeviceSamples', 'current conductance charge capacitance junctions limited raw')
DeviceSamples.__doc__ = """D / M / Q / J contributions at m iterates (CircuitSystem.device_samples): current and charge
[m, n], their Jacobians conductance and capacitance [m, n, n] on the unknowns, the junctions per group (the next call's
limit_from), the instances still limiting (names) and the DeviceEval per group ([m, k, ...])."""
_Point = namedtuple('_Point', 'time x charges junctions')


@dataclass(eq=False)
class Solution:
    """One solved point: an operating point (analysis 'operating_point', time None = the DC source values) or a
    transient stage. x the unknowns (unknown_names), charges y (element_charge_names), rates dy/dt of the stage
    scheme (None at an operating point), device conduction currents per device group [k, n_terminals] and junctions,
    the switch states used, Newton diagnostics (residual: worst weighted residual / update ratio of the last
    iteration, <= 1 converged), the stage coefficients and the last Newton Jacobian (local-error filter)."""
    analysis: str
    time: float | None
    x: np.ndarray
    charges: np.ndarray
    rates: np.ndarray | None
    device_currents: tuple
    junctions: tuple
    states: np.ndarray
    converged: bool
    iterations: int
    residual: float
    message: str = ''
    coefficients: StageCoefficients | None = None
    jacobian: np.ndarray | None = None


@dataclass(eq=False)
class HarmonicResult:
    """Small-signal phasors x (complex, [n] or [n_omega, n]) at omega [rad/s] (scalar or 1-D), the switch states and
    the device linearisation per group ((conductance, capacitance) [k, nt, nt]) they were solved with; sources: the
    independent sources' phasors used ([n_sources] or [n_omega, n_sources], CircuitSystem.sources order; None = their
    AC values)."""
    omega: object
    x: np.ndarray
    states: np.ndarray
    device_linear: tuple
    sources: np.ndarray | None = None


@dataclass(eq=False)
class _DeviceGroup:
    """D / M / Q / J instances of one model, evaluated in one vectorised call."""
    device: str
    model: tuple
    evaluate: object
    names: tuple
    terminals: np.ndarray    # [k, n_terminals] extended unknown indices (ground = size)
    offset: int              # first element-charge entry (instance-major, terminal-minor)


@dataclass(eq=False)
class _DeviceEval:
    """Scattered device contributions at one iterate."""
    raw: list                # circuit_devices.DeviceEval per group
    current: np.ndarray      # [size] KCL contributions
    abs_current: np.ndarray  # [size] their magnitudes (residual scale)
    conductance: np.ndarray  # [size, size]
    charges: np.ndarray      # [n_device_charges] y entries
    capacitance: np.ndarray  # [size, size]
    junctions: tuple
    limited: list            # bool [k] per group


def _level_crossings(source, t0, t1, level=SWITCH_ON_LEVEL) -> np.ndarray:
    """Sorted times in (t0, t1] (both ends within rounding, as SourceSpec.breakpoints) where a PULSE / PWM waveform
    crosses `level` (state value > level flips): at an ideal jump the jump time, on a linear edge the interpolated
    time (exact: the waveform is linear between its corners; the right limit at a corner a is 2 v(mid) - v(b), b the
    next corner). The corners are taken two periods beyond both ends, so a crossing depends on the waveform alone:
    one at t1 itself, an ideal jump included, belongs to this window and never to the next."""
    margin = 2.0 * source.period
    a = source.breakpoints(t0 - margin, t1 + margin)
    if not a.size:
        return np.zeros(0)
    b = np.append(a[1:], a[-1] + source.period)   # after the last corner of a pulse train: flat
    left, end = source.value(a), source.value(b)
    right = 2.0 * source.value(0.5 * (a + b)) - end
    above_left, above_right, above_end = left > level, right > level, end > level
    jump = above_left != above_right
    ramp = above_right != above_end
    inside = a + (level - right) / np.where(ramp, end - right, 1.0) * (b - a)
    times = np.sort(np.concatenate((a[jump], inside[ramp])))
    return times[(times > t0 + source.time_tolerance(t0)) & (times <= t1 + source.time_tolerance(t1))]


def _real(values, what, label) -> np.ndarray:
    """Real float64 copy of port data of a real solve; ValueError when an imaginary part matters."""
    array = np.asarray(values)
    if np.iscomplexobj(array):
        imaginary = np.abs(array.imag)
        if imaginary.size and float(imaginary.max()) > 1e-12 * max(float(np.abs(array).max()), 1e-300):
            raise ValueError(f'{label}: {what} of a real (stationary / transient) circuit solve has an imaginary part '
                             f'(max |imag| {float(imaginary.max()):.3g})')
        array = array.real
    return np.asarray(array, dtype=np.float64)


class CircuitSystem:
    """The MNA equations of a flat Netlist (module header): index map, linear parts stamped once, device groups,
    switches, sources; stationary / transient Newton solves with pending / commit / discard, events, breakpoints,
    local error; harmonic small-signal solves. Tolerances reltol / vntol / abstol / gmin as attributes. port_form
    (PORT_FORMS): 'impedance' or 'admittance' field ports (module header). untuned_allowed: take capacitors with
    TUNED_AT that have no value yet (FieldCircuit, which finds it before the first solve)."""

    def __init__(self, netlist, label='circuit', *, reltol=RELTOL, vntol=VNTOL, abstol=ABSTOL, gmin=GMIN,
                 event_fraction=EVENT_FRACTION, port_form='impedance', untuned_allowed=False):
        if not isinstance(netlist, Netlist):
            raise TypeError(f'{label}: CircuitSystem needs a parsed Netlist (core.circuit_netlist.parse_netlist), '
                            f'got {type(netlist).__name__}')
        if not (reltol > 0.0 and vntol > 0.0 and abstol > 0.0 and gmin >= 0.0 and 0.0 < event_fraction < 0.5):
            raise ValueError(f'{label}: needs reltol, vntol, abstol > 0, gmin >= 0 and 0 < event_fraction < 0.5, '
                             f'got {reltol}, {vntol}, {abstol}, {gmin}, {event_fraction}')
        if port_form not in PORT_FORMS:
            raise ValueError(f'{label}: port_form must be one of {PORT_FORMS}, got {port_form!r}')
        untuned = [element.name for element in netlist.tuned if math.isnan(element.value)]
        if untuned and not untuned_allowed:
            raise ValueError(f"{label}: {', '.join(untuned)}: TUNED_AT takes its value from the inductance of a coil "
                             'that a time-harmonic magnetic field solves (magnetic_fields_ac on triangles, '
                             'magnetic_fields_ac_3d); give the capacitance of this circuit as a number')
        self.port_form = port_form
        self.netlist = netlist
        self.label = label
        self.reltol, self.vntol, self.abstol, self.gmin = float(reltol), float(vntol), float(abstol), float(gmin)
        self.event_fraction = float(event_fraction)
        self._build_index()
        self._build_matrices()
        self.counters = {'stages': 0, 'newton_iterations': 0, 'newton_failures': 0, 'operating_points': 0,
                         'gmin_steps': 0, 'source_steps': 0, 'commits': 0, 'discards': 0, 'switch_flips': 0,
                         'start_probes': 0}
        self.last = None          # the last Solution of any solve (diagnostics)
        self.operating = None     # the last operating point (linearisation point of harmonic solves)
        self._switch_cache = {}
        self.reset()

    # --- index map -------------------------------------------------------------------------------------------
    def _build_index(self):
        netlist = self.netlist
        names = list(netlist.nodes)
        taken = set(names)
        internal = {}
        for element in netlist.elements:
            for position, _, suffix in devices.series_resistances(element.model):
                name = element.name + suffix
                if name in taken:
                    raise ValueError(f'{self.label}: node {name!r} clashes with an internal node of {element.name}')
                internal.setdefault(element.name, {})[position] = len(names)
                names.append(name)
        self.n_voltages = len(names)          # node + internal-node voltages come first
        branch = {}
        for element in netlist.branch_elements:
            branch[element.name.upper()] = len(names)
            names.append(f'I({element.name})')
        line_rows = []
        for element in netlist.lines:
            branch[element.name.upper()] = len(names)
            line_rows += [len(names), len(names) + 1]
            names += [f'I({element.name})', f'I({element.name}{LINE_PORT_SUFFIX})']
        self._line_rows = np.array(line_rows, dtype=np.intp)   # branch rows of the T ports (DelayLines order)
        self.size = len(names)
        self.unknown_names = tuple(names)
        self._branch = branch
        self._internal = internal
        self.port_rows = np.array([branch[element.name.upper()] for element in netlist.devices], dtype=np.intp)
        self.port_names = tuple(element.device for element in netlist.devices)
        self._is_voltage = np.arange(self.size) < self.n_voltages
        self._x_atol = np.where(self._is_voltage, self.vntol, self.abstol)
        self._r_atol = np.where(self._is_voltage, self.abstol, self.vntol)
        if self.port_form == 'admittance':
            self._r_atol[self.port_rows] = self.abstol   # the row balances currents
        attached = [[] for _ in range(self.size)]
        for element in netlist.elements:
            for node in element.nodes + tuple(element.control):
                if node >= 0 and element.name not in attached[node]:
                    attached[node].append(element.name)
            if element.name.upper() in branch:
                attached[branch[element.name.upper()]].append(element.name)
            if element.kind == 'T':
                attached[branch[element.name.upper()] + 1].append(element.name)
            for node in internal.get(element.name, {}).values():
                attached[node].append(element.name)
        self._attached = [tuple(names_) for names_ in attached]

    def _ext(self, node) -> int:
        """Extended unknown index of a netlist node (ground -> size, a trash row / column dropped later)."""
        return node if node >= 0 else self.size

    def index(self, name) -> int:
        """Unknown index of a node name, an internal node name, 'I(<element>)' or a branch element's name."""
        if name in self.unknown_names:
            return self.unknown_names.index(name)
        key = name[2:-1] if name.upper().startswith('I(') and name.endswith(')') else name
        if key.upper() in self._branch:
            return self._branch[key.upper()]
        raise KeyError(f'{self.label}: no node or branch current {name!r} (unknowns: {", ".join(self.unknown_names)})')

    # --- linear parts, devices, switches, sources ------------------------------------------------------------
    def _build_matrices(self):
        netlist, size = self.netlist, self.size
        n1 = size + 1
        g0 = np.zeros((n1, n1))
        ext = self._ext
        branch = self._branch

        def conductance(p, n, value):
            g0[p, p] += value
            g0[n, n] += value
            g0[p, n] -= value
            g0[n, p] -= value

        def incidence(p, n, row):
            g0[p, row] += 1.0
            g0[n, row] -= 1.0
            g0[row, p] += 1.0
            g0[row, n] -= 1.0

        sources, source_columns = [], []          # (row, sign) lists per independent source
        capacitors, inductors = [], []            # (element, p, n) / (element, row)
        groups = {}
        switches = []
        waves = np.zeros((self._line_rows.size, n1))      # the waves v + Z0 i the T ports send, on the unknowns
        for element in netlist.elements:
            kind = element.kind
            p, n = (ext(node) for node in element.nodes[:2])
            if kind == 'R':
                conductance(p, n, 1.0 / element.value)
            elif kind == 'C':
                capacitors.append((element, p, n))
            elif kind == 'L':
                row = branch[element.name.upper()]
                incidence(p, n, row)
                inductors.append((element, row))
            elif kind == 'V':
                row = branch[element.name.upper()]
                incidence(p, n, row)
                sources.append(element)
                source_columns.append(((row, -1.0),))
            elif kind == 'I':
                sources.append(element)
                source_columns.append(((p, 1.0), (n, -1.0)))
            elif kind == 'E':
                row = branch[element.name.upper()]
                incidence(p, n, row)
                g0[row, ext(element.control[0])] -= element.value
                g0[row, ext(element.control[1])] += element.value
            elif kind == 'G':
                cp, cn = (ext(node) for node in element.control)
                g0[p, cp] += element.value
                g0[p, cn] -= element.value
                g0[n, cp] -= element.value
                g0[n, cn] += element.value
            elif kind == 'H':
                row = branch[element.name.upper()]
                incidence(p, n, row)
                g0[row, branch[element.controller[0].upper()]] -= element.value
            elif kind == 'F':
                controller = branch[element.controller[0].upper()]
                g0[p, controller] += element.value
                g0[n, controller] -= element.value
            elif kind == 'X':
                incidence(p, n, branch[element.name.upper()])
            elif kind == 'S':
                switches.append(element)
            elif kind == 'T':
                first = branch[element.name.upper()]
                port = int(np.flatnonzero(self._line_rows == first)[0])
                for k, (plus, minus) in enumerate(((p, n), (ext(element.nodes[2]), ext(element.nodes[3])))):
                    incidence(plus, minus, first + k)
                    g0[first + k, first + k] -= element.value
                    waves[port + k, plus] += 1.0
                    waves[port + k, minus] -= 1.0
                    waves[port + k, first + k] += element.value
            elif kind in MODEL_DEVICES:
                terminals = [ext(node) for node in element.nodes]
                for position, resistance, _ in devices.series_resistances(element.model):
                    inner = self._internal[element.name][position]
                    conductance(terminals[position], inner, 1.0 / resistance)
                    terminals[position] = inner
                groups.setdefault((MODEL_DEVICES[kind], element.model), []).append((element.name, terminals))
            else:
                raise ValueError(f'{self.label}: {element.name}: element kind {kind!r} has no MNA stamp')
        self._G0 = g0[:size, :size].copy()
        self._waves = waves[:, :size].copy()
        self._lines = None
        if netlist.lines:
            self._lines = DelayLines([element.delay for element in netlist.lines],
                                     [element.name for element in netlist.lines], self.label)
            self._line_dc = self._line_closure(np.ones(self._line_rows.size))

        # element charges y: capacitors, inductor flux linkages, device terminal charges
        n_linear = len(capacitors) + len(inductors)
        self._groups = []
        offset = n_linear
        for (device, model), members in groups.items():
            terminals = np.array([t for _, t in members], dtype=np.intp)
            self._groups.append(_DeviceGroup(device, model, devices.EVALUATORS[device], tuple(n for n, _ in members),
                                             terminals, offset))
            offset += terminals.size
        n_charges = offset
        e = np.zeros((n_linear, n1))
        p_matrix = np.zeros((n1, n_charges))
        charge_names = []
        self._capacitor_slot = {}
        for k, (element, p, n) in enumerate(capacitors):
            e[k, p] += element.value
            e[k, n] -= element.value
            p_matrix[p, k] += 1.0
            p_matrix[n, k] -= 1.0
            self._capacitor_slot[element.name] = k
            charge_names.append(f'q({element.name})')
        by_inductor = {}
        for k, (element, row) in enumerate(inductors, start=len(capacitors)):
            e[k, row] += element.value
            p_matrix[row, k] -= 1.0
            by_inductor[element.name.upper()] = (k, row, element.value)
            charge_names.append(f'flux({element.name})')
        for coupling in netlist.couplings:
            (ka, ra, la), (kb, rb, lb) = (by_inductor[name.upper()] for name in coupling.controller)
            mutual = coupling.value * math.sqrt(la * lb)
            e[ka, rb] += mutual
            e[kb, ra] += mutual
        self._device_slot = {}
        for g, group in enumerate(self._groups):
            n_terminals = group.terminals.shape[1]
            labels = devices.DEVICE_TERMINALS[group.device]
            for i, name in enumerate(group.names):
                self._device_slot[name] = (g, i)
                for t in range(n_terminals):
                    p_matrix[group.terminals[i, t], group.offset + i * n_terminals + t] += 1.0
                    charge_names.append(f'q({name}.{labels[t]})')
        self.element_charge_names = tuple(charge_names)
        self.n_linear_charges = n_linear
        self._E = e[:, :size].copy()
        self._P = p_matrix[:size].copy()
        self._C0 = self._P[:, :n_linear] @ self._E
        self._P_dev = self._P[:, n_linear:].copy()
        self._abs_P_dev = np.abs(self._P_dev)
        self.linear = not self._groups
        if self._groups:
            self._vec_index = np.concatenate([group.terminals.ravel() for group in self._groups])
            self._mat_index = np.concatenate([(group.terminals[:, :, None] * n1 + group.terminals[:, None, :]).ravel()
                                              for group in self._groups])

        # independent sources: F gains S @ values(t)
        self._sources = tuple(sources)
        s_matrix = np.zeros((n1, len(sources)))
        for k, column in enumerate(source_columns):
            for row, sign in column:
                s_matrix[row, k] += sign
        self._S = s_matrix[:size].copy()
        specs = [element.source for element in sources]
        self._source_dc = np.array([spec.dc for spec in specs], dtype=np.float64)
        self._source_ac = np.array([spec.ac for spec in specs], dtype=np.complex128)
        self._source_varying = tuple(k for k, spec in enumerate(specs) if not spec.is_constant)
        self._source_constant = np.array([float(spec.value(0.0)) for spec in specs], dtype=np.float64)

        # switches: conductance stamps by state; voltage-controlled ones carry control nodes, time-controlled a source
        self._switches = tuple(switches)
        self.switch_names = tuple(element.name for element in switches)
        count = len(switches)
        self._switch_terminals = np.array([[ext(node) for node in element.nodes] for element in switches],
                                          dtype=np.intp).reshape(count, 2)
        self._switch_on = np.array([1.0 / element.model.RON for element in switches])
        self._switch_off = np.array([1.0 / element.model.ROFF for element in switches])
        self._switch_mat_index = (self._switch_terminals[:, :, None] * n1
                                  + self._switch_terminals[:, None, :]).ravel()
        self._timed = np.array([element.source is not None for element in switches], dtype=bool)
        self._controlled = np.flatnonzero(~self._timed)
        self._control_restart = False   # set_controls changed a switch at the committed time
        self._control_nodes = np.array([[ext(node) for node in switches[k].control] for k in self._controlled],
                                       dtype=np.intp).reshape(-1, 2)

    def _line_closure(self, factors) -> np.ndarray:
        """[..., 2 n_lines, size] what the arriving waves add to the T rows (_line_rows) when each is `factors`
        [..., 2 n_lines] times what the other port sends at the same time (1 at dc, exp(-j omega TD) at a frequency)."""
        return -np.asarray(factors)[..., None] * self._waves[self._lines.partner]

    def _line_phases(self, omega) -> np.ndarray:
        """[..., 2 n_lines] exp(-j omega TD) per T port at omega [...]."""
        return np.exp(-1j * np.multiply.outer(np.asarray(omega), np.repeat(self._lines.delays, 2)))

    def _switch_matrix(self, states) -> np.ndarray:
        """[size, size] conductances of the switches in `states` (cached per state pattern)."""
        if not self._switches:
            return np.zeros((self.size, self.size))
        key = np.asarray(states, dtype=bool).tobytes()
        matrix = self._switch_cache.get(key)
        if matrix is None:
            n1 = self.size + 1
            g = np.where(states, self._switch_on, self._switch_off)
            pattern = (g[:, None, None] * np.array([[1.0, -1.0], [-1.0, 1.0]])).ravel()
            matrix = np.bincount(self._switch_mat_index, pattern, minlength=n1 * n1).reshape(n1, n1)[:-1, :-1]
            if len(self._switch_cache) >= 64:
                self._switch_cache.clear()
            self._switch_cache[key] = matrix
        return matrix

    def _source_values(self, time, scale=1.0) -> np.ndarray:
        """Independent-source values: DC (time None) or the transient waveforms at `time`, times scale."""
        if time is None:
            values = self._source_dc.copy()
        else:
            values = self._source_constant.copy()
            for k in self._source_varying:
                values[k] = float(self._sources[k].source.value(time))
        return values * scale if scale != 1.0 else values

    def _extended(self, x) -> np.ndarray:
        """x with a trailing ground entry 0 (last axis)."""
        x = np.asarray(x)
        return np.concatenate((x, np.zeros(x.shape[:-1] + (1,), dtype=x.dtype)), axis=-1)

    def _control_voltages(self, x) -> np.ndarray:
        """Control voltages v(cp) - v(cn) of the voltage-controlled switches (self._controlled order)."""
        xe = self._extended(x)
        return xe[self._control_nodes[:, 0]] - xe[self._control_nodes[:, 1]]

    def _timed_states(self, states, time) -> np.ndarray:
        """`states` with the time-controlled switches set to their waveform at `time` (> SWITCH_ON_LEVEL)."""
        states = np.array(states, dtype=bool)
        for k in np.flatnonzero(self._timed):
            states[k] = float(self._switches[k].source.value(time)) > SWITCH_ON_LEVEL
        return states

    @property
    def outside_controls(self) -> tuple:
        """The SwitchControl of every S element that a switch outside the netlist controls."""
        return tuple(self._switches[k].source for k in np.flatnonzero(self._timed)
                     if isinstance(self._switches[k].source, SwitchControl))

    def set_controls(self, states) -> None:
        """Sets the outside_controls to {switch name: on}: from the committed time on (the next step restarts:
        take_restart), or from the start before the first step."""
        if self._pending:
            raise RuntimeError(f'{self.label}: set_controls with a pending step')
        changed = False
        for control in self.outside_controls:
            if self._rate is None:
                control.reset(states[control.name])
            else:
                changed |= control.set(states[control.name], self.time)
        if changed:
            if self._lines is not None:
                self._lines.mark_corner()
            self.counters['switch_flips'] += 1
            self._control_restart = True

    def take_restart(self) -> bool:
        """True once after set_controls changed a switch: the committed point is a restart point."""
        restart, self._control_restart = self._control_restart, False
        return restart

    def _next_states(self, x, states) -> np.ndarray:
        """States the control voltages at x imply (voltage-controlled switches; time-controlled ones unchanged)."""
        states = np.array(states, dtype=bool)
        for k, vc in zip(self._controlled, self._control_voltages(x)):
            states[k] = bool(devices.switch_next_state(vc, states[k], self._switches[k].model))
        return states

    # --- device evaluation -----------------------------------------------------------------------------------
    def _evaluate(self, x, junctions) -> _DeviceEval:
        """Device contributions at x (limit_from = junctions per group, None entries unlimited), scattered."""
        n1 = self.size + 1
        xe = self._extended(x)
        raw = [group.evaluate(xe[group.terminals], group.model, limit_from=previous, gmin=self.gmin)
               for group, previous in zip(self._groups, junctions)]
        current = np.concatenate([e.current.ravel() for e in raw])
        conductance = np.concatenate([e.conductance.ravel() for e in raw])
        capacitance = np.concatenate([e.capacitance.ravel() for e in raw])
        return _DeviceEval(
            raw,
            np.bincount(self._vec_index, current, minlength=n1)[:-1],
            np.bincount(self._vec_index, np.abs(current), minlength=n1)[:-1],
            np.bincount(self._mat_index, conductance, minlength=n1 * n1).reshape(n1, n1)[:-1, :-1],
            np.concatenate([e.charge.ravel() for e in raw]),
            np.bincount(self._mat_index, capacitance, minlength=n1 * n1).reshape(n1, n1)[:-1, :-1],
            tuple(e.junctions for e in raw),
            [e.limited for e in raw])

    def _no_junctions(self) -> tuple:
        return (None,) * len(self._groups)

    # --- linear algebra and diagnostics ----------------------------------------------------------------------
    def _solve(self, matrix, rhs, where) -> np.ndarray:
        try:
            return np.linalg.solve(matrix, rhs)
        except np.linalg.LinAlgError:
            raise ValueError(f'{self.label}: the circuit equations are singular {where}: '
                             f'{self._singular_hint(matrix)}') from None

    def _singular_hint(self, matrix) -> str:
        """The unknowns of the (near) null space of a singular matrix, with their elements."""
        _, values, vt = np.linalg.svd(matrix)
        vector = np.abs(vt[-1])
        involved = np.flatnonzero(vector > 0.1 * vector.max())[:6]
        names = '; '.join(self._unknown_label(i) for i in involved)
        return (f'the null space involves {names} (a floating node, a loop of voltage sources / inductors / '
                f'transmission lines at DC, a cut set of current sources / capacitors at DC, nodes that reach ground '
                f'only through a transmission line, or a field port without a closed path; smallest singular value '
                f'{values[-1]:.3g})')

    def _unknown_label(self, index) -> str:
        attached = self._attached[index]
        return f"{self.unknown_names[index]} (at {', '.join(attached[:6]) or 'no element'})"

    def _limited_names(self, limited) -> list:
        return [name for group, flags in zip(self._groups, limited) for name, flag in zip(group.names, flags) if flag]

    # --- Newton ----------------------------------------------------------------------------------------------
    def _ports(self, impedance, open_voltage, real=True):
        """Checked (Z, V0) of the field ports (None, None without X elements)."""
        m = self.port_rows.size
        if m == 0:
            if impedance is not None and np.size(impedance) or open_voltage is not None and np.size(open_voltage):
                raise ValueError(f'{self.label}: port impedance / open voltage given but the netlist has no X element')
            return None, None
        if impedance is None or open_voltage is None:
            raise ValueError(f'{self.label}: the field devices {", ".join(self.port_names)} need the port impedance '
                             'matrix and open-circuit voltages (Z, V0) of the field on every solve')
        if real:
            impedance = _real(impedance, 'the port impedance', self.label)
            open_voltage = _real(open_voltage, 'the port open voltage', self.label)
        else:
            impedance, open_voltage = np.asarray(impedance), np.asarray(open_voltage)
        if impedance.shape[-2:] != (m, m) or open_voltage.shape[-1:] != (m,):
            raise ValueError(f'{self.label}: {m} field ports need Z (admittance form: Y) of shape (..., {m}, {m}) and '
                             f'V0 (I0) (..., {m}), got {impedance.shape} and {open_voltage.shape}')
        if not (np.all(np.isfinite(impedance)) and np.all(np.isfinite(open_voltage))):
            raise ValueError(f'{self.label}: the port impedance / open voltage is not finite')
        return impedance, open_voltage

    def _newton(self, *, analysis, time, c, h_y, x0, junctions, states, impedance, open_voltage, max_iterations,
                scale=1.0, shunt=0.0, coefficients=None, held=None, waves=None) -> Solution:
        """Solve F(x) + c Q(x) + h = 0 (c = 0, h_y None: F = 0) at `time` (None: DC source values) from x0; a
        Solution, converged or not. held: port currents the field ports keep (their rows become I = held; the
        start probe of switch_event), else the ports are V = Z I + V0. waves: the waves arriving at the T ports
        (DelayLines.incoming); None: a dc solve, where each is what the other port sends."""
        where = f'at t = {time:.9g} s' if time is not None else '(DC)'
        constant = self._S @ self._source_values(time, scale)
        linear = self._G0 + self._switch_matrix(states)    # a new array: modified in place below
        if c:
            linear += c * self._C0
        if self._lines is not None:
            if waves is None:
                linear[self._line_rows] += self._line_dc
            else:
                constant[self._line_rows] -= waves
        if self.port_rows.size and held is None:
            rows = self.port_rows
            if self.port_form == 'admittance':
                linear[rows] = impedance @ linear[rows]
                linear[rows, rows] -= 1.0
                constant[rows] += scale * open_voltage
            else:
                linear[np.ix_(rows, rows)] -= impedance
                constant[rows] -= scale * open_voltage
        if shunt:
            diagonal = np.arange(self.n_voltages)
            linear[diagonal, diagonal] += shunt
        if h_y is not None:
            constant += self._P @ h_y
        if self.port_rows.size and held is not None:
            linear[self.port_rows] = 0.0
            linear[self.port_rows, self.port_rows] = 1.0
            constant[self.port_rows] = -np.asarray(held, dtype=np.float64)
        if self.linear:
            x = self._solve(linear, -constant, where)
            converged = bool(np.all(np.isfinite(x)))
            charges = self._E @ x
            return Solution(analysis, time, x, charges, c * charges + h_y if h_y is not None else None, (), (),
                            np.array(states, dtype=bool), converged, 1, 0.0 if converged else math.inf,
                            '' if converged else f'{self.label}: the circuit solve {where} gave non-finite values',
                            coefficients, linear)
        abs_linear = np.abs(linear)
        abs_constant = np.abs(constant)
        x = np.array(x0, dtype=np.float64)
        limit = junctions
        worst, worst_index, limited_names = math.inf, 0, []
        for iteration in range(1, max_iterations + 1):
            evaluation = self._evaluate(x, limit)
            residual = linear @ x + constant + evaluation.current
            jacobian = linear + evaluation.conductance
            residual_scale = abs_linear @ np.abs(x) + abs_constant + evaluation.abs_current
            if c:
                residual += c * (self._P_dev @ evaluation.charges)
                jacobian += c * evaluation.capacitance
                residual_scale += abs(c) * (self._abs_P_dev @ np.abs(evaluation.charges))
            dx = self._solve(jacobian, -residual, where)
            x_new = x + dx
            limit = evaluation.junctions
            if not np.all(np.isfinite(x_new)):
                return self._failure(analysis, time, x, states, iteration, coefficients,
                                     f'{self.label}: Newton diverged {where} (non-finite iterate at iteration '
                                     f'{iteration})', limit)
            ratio_r = np.abs(residual) / (self.reltol * residual_scale + self._r_atol)
            ratio_x = np.abs(dx) / (self.reltol * np.maximum(np.abs(x), np.abs(x_new)) + self._x_atol)
            ratios = np.maximum(ratio_r, ratio_x)
            worst_index = int(np.argmax(ratios))
            worst = float(ratios[worst_index])
            limited_names = self._limited_names(evaluation.limited)
            if worst <= 1.0 and not limited_names:
                dxe = self._extended(dx)
                currents, device_charges = [], []
                for group, e in zip(self._groups, evaluation.raw):
                    dv = dxe[group.terminals][..., None]
                    currents.append(e.current + (e.conductance @ dv)[..., 0])
                    device_charges.append((e.charge + (e.capacitance @ dv)[..., 0]).ravel())
                charges = np.concatenate([self._E @ x_new] + device_charges)
                rates = c * charges + h_y if h_y is not None else None
                return Solution(analysis, time, x_new, charges, rates, tuple(currents), limit,
                                np.array(states, dtype=bool), True, iteration, worst, '', coefficients, jacobian)
            x = x_new
        limiting = f'; limiting still active in {", ".join(limited_names[:6])}' if limited_names else ''
        return self._failure(analysis, time, x, states, max_iterations, coefficients,
                             f'{self.label}: Newton did not converge {where} in {max_iterations} iterations: worst '
                             f'unknown {self._unknown_label(worst_index)}, {worst:.3g} x its tolerance{limiting}',
                             limit, worst)

    def _failure(self, analysis, time, x, states, iterations, coefficients, message, junctions,
                 residual=math.inf) -> Solution:
        return Solution(analysis, time, x, np.zeros(len(self.element_charge_names)), None, (), junctions,
                        np.array(states, dtype=bool), False, iterations, residual, message, coefficients, None)

    def _record(self, solution) -> Solution:
        self.last = solution
        self.counters['newton_iterations'] += solution.iterations
        if not solution.converged:
            self.counters['newton_failures'] += 1
        return solution

    # --- operating point -------------------------------------------------------------------------------------
    def operating_point(self, time=None, impedance=None, open_voltage=None, *, x0=None) -> Solution:
        """DC operating point F(x) = 0 (capacitors open, inductors shorted): the sources' DC values (time None) or
        their transient values at `time`; voltage-controlled switches iterated to a consistent state from the
        committed ones (time-controlled: their waveform at time, at 0 for time None). Plain Newton, then gmin stepping,
        then source stepping; RuntimeError naming every attempt's failure. Stored as self.operating (the harmonic
        linearisation point); the transient state is untouched."""
        impedance, open_voltage = self._ports(impedance, open_voltage)
        states = self._timed_states(self._states, 0.0 if time is None else time)
        x = np.zeros(self.size) if x0 is None else np.array(x0, dtype=np.float64)
        junctions = self._no_junctions()
        for _ in range(SWITCH_ROUNDS):
            solution = self._operating_solve(time, states, impedance, open_voltage, x, junctions)
            following = self._next_states(solution.x, states)
            if np.array_equal(following, states):
                self.counters['operating_points'] += 1
                self.operating = solution
                return solution
            self.counters['switch_flips'] += int(np.count_nonzero(following != states))
            states, x, junctions = following, solution.x, solution.junctions
        raise RuntimeError(f'{self.label}: the switch states of the operating point do not settle in {SWITCH_ROUNDS} '
                           f'rounds (switches {", ".join(self.switch_names)}): a switch controlled through its own '
                           'state needs hysteresis (VH > 0)')

    def _operating_solve(self, time, states, impedance, open_voltage, x0, junctions) -> Solution:
        def newton(x, limit, scale=1.0, shunt=0.0):
            return self._record(self._newton(analysis='operating_point', time=time, c=0.0,
                                             h_y=None, x0=x, junctions=limit, states=states, impedance=impedance,
                                             open_voltage=open_voltage, max_iterations=OP_ITERATIONS, scale=scale,
                                             shunt=shunt))
        solution = newton(x0, junctions)
        if solution.converged:
            return solution
        failures = [f'plain Newton: {solution.message}']
        # gmin stepping: shunt every node to ground, relax it toward 0
        shunt, factor, last_good = GMIN_STEP_START, GMIN_STEP_FACTOR, None
        x, limit = x0, junctions
        for _ in range(CONTINUATION_SOLVES):
            trial = newton(x, limit, shunt=shunt)
            self.counters['gmin_steps'] += 1
            if trial.converged:
                if shunt == 0.0:
                    return trial
                x, limit, last_good = trial.x, trial.junctions, shunt
                shunt = shunt / factor
            else:
                if last_good is None:
                    failures.append(f'gmin stepping failed at the first shunt {shunt:.3g} S: {trial.message}')
                    break
                factor = math.sqrt(factor)
                if factor < 1.01:
                    failures.append(f'gmin stepping stalled at a shunt of {last_good:.3g} S: {trial.message}')
                    break
                shunt = last_good / factor
            if 0.0 < shunt < max(self.gmin, 1e-15):
                shunt = 0.0
        else:
            failures.append(f'gmin stepping gave up after {CONTINUATION_SOLVES} solves')
        # source stepping: ramp every independent source (and V0) from 0
        trial = newton(np.zeros(self.size), self._no_junctions(), scale=0.0)
        if not trial.converged:
            failures.append(f'source stepping: no solution with all sources off: {trial.message}')
        else:
            level, increment = 0.0, SOURCE_STEP_START
            x, limit = trial.x, trial.junctions
            for _ in range(CONTINUATION_SOLVES):
                target = min(1.0, level + increment)
                trial = newton(x, limit, scale=target)
                self.counters['source_steps'] += 1
                if trial.converged:
                    if target == 1.0:
                        return trial
                    level, x, limit = target, trial.x, trial.junctions
                    increment = min(2.0 * increment, 0.5)
                else:
                    increment *= 0.25
                    if increment < SOURCE_STEP_MIN:
                        failures.append(f'source stepping stalled at {level:.4g} of the sources: {trial.message}')
                        break
            else:
                failures.append(f'source stepping gave up after {CONTINUATION_SOLVES} solves')
        raise RuntimeError(f'{self.label}: no operating point ' + ('(DC)' if time is None else f'at t = {time:.9g} s')
                           + ':\n  ' + '\n  '.join(failures))

    # --- transient state -------------------------------------------------------------------------------------
    def reset(self, time=0.0) -> None:
        """Transient start without a solve (SPICE UIC): capacitor charges C IC, inductor currents IC (0 without
        IC=), node voltages 0, device charges at 0 V, voltage-controlled switches in the state their control voltage
        0 implies from off; no history (the first step is backward Euler); pending dropped."""
        for control in self.outside_controls:
            control.reset(control.on)
        self._control_restart = False
        x = np.zeros(self.size)
        for element in self.netlist.elements:
            if element.kind == 'L' and not math.isnan(element.ic):
                x[self._branch[element.name.upper()]] = element.ic
        charges = np.zeros(len(self.element_charge_names))
        charges[:self.n_linear_charges] = self._E @ x
        for element in self.netlist.elements:
            if element.kind == 'C' and not math.isnan(element.ic):
                charges[self._capacitor_slot[element.name]] = element.value * element.ic
        junctions = self._no_junctions()
        if self._groups:
            evaluation = self._evaluate(x, junctions)
            charges[self.n_linear_charges:] = evaluation.charges
            junctions = evaluation.junctions
        self._states = self._next_states(x, np.zeros(len(self._switches), dtype=bool))
        self._set_committed(_Point(float(time), x, charges, junctions))

    def start(self, time=0.0, impedance=None, open_voltage=None, *, x0=None) -> Solution:
        """Transient start from the operating point at the sources' transient values at `time` (IC= ignored: use
        reset for them); no history (the first step is backward Euler). Returns the operating point (x0: its warm
        start)."""
        solution = self.operating_point(float(time), impedance, open_voltage, x0=x0)
        self._states = solution.states.copy()
        self._set_committed(_Point(float(time), solution.x.copy(), solution.charges.copy(), solution.junctions))
        return solution

    def _set_committed(self, point):
        self._history = [point]     # newest first: committed points since the last restart (<= 4)
        self._rate = None           # y' of the step that reached the committed point (None: no step yet)
        self._pending = []
        self._start_flips = 0
        if self._lines is not None:
            self._lines.reset(point.time, self._waves @ point.x)

    @property
    def time(self) -> float:
        """Time of the committed state."""
        return self._history[0].time

    @property
    def x(self) -> np.ndarray:
        """Committed unknowns (read-only view)."""
        view = self._history[0].x.view()
        view.flags.writeable = False
        return view

    @property
    def charges(self) -> np.ndarray:
        view = self._history[0].charges.view()
        view.flags.writeable = False
        return view

    @property
    def states(self) -> np.ndarray:
        """Committed switch states (switch_names order; time-controlled: as in the last step)."""
        return self._states.copy()

    @property
    def pending(self) -> tuple:
        """Stage Solutions of the step being solved (empty after commit / discard)."""
        return tuple(self._pending)

    @property
    def step_limit(self) -> float:
        """Longest step a driver takes: a fraction of the shortest delay of the transmission lines (DelayLines.limit;
        inf without any)."""
        return math.inf if self._lines is None else self._lines.limit

    def capped_step(self, time_step, ladder=False) -> float:
        """time_step / n <= step_limit with the smallest whole n (ladder: a power of two), for drivers whose steps end
        on whole time_steps; ValueError for n > MAX_DIVISIONS."""
        divisions = 1 if self._lines is None else step_divisions(time_step, self._lines.limit, halve=ladder)
        if divisions > MAX_DIVISIONS:
            raise ValueError(f'{self.label}: {line_step_text(self.netlist, time_step)}')
        return time_step / divisions

    # --- stages ----------------------------------------------------------------------------------------------
    @staticmethod
    def stage_count(scheme, dt_previous) -> int:
        """Stages of one step: 2 for TR-BDF2 after a restart-free history (dt_previous given), else 1."""
        return 2 if scheme == 'tr_bdf2' and dt_previous is not None else 1

    def stage_coefficients(self, scheme, dt, dt_previous=None, stage=0) -> StageCoefficients:
        """Coefficients of stage `stage` of a step of `scheme` (core.time_stepping.TIME_SCHEMES) from the committed
        time over dt. dt_previous None = restart: backward Euler (also for 'tr_bdf2'); else BDF2 with the ratio
        dt / dt_previous (dt_previous must be the committed history's last step), or TR-BDF2 stage 0 (trapezoidal to
        t + gamma dt, needs the rate of the committed point) / stage 1 (BDF2 to t + dt)."""
        if scheme not in time_stepping.TIME_SCHEMES:
            raise ValueError(f'{self.label}: time scheme must be one of {time_stepping.TIME_SCHEMES}, got {scheme!r}')
        dt = float(dt)
        if not (math.isfinite(dt) and dt > 0.0):
            raise ValueError(f'{self.label}: a circuit step needs a finite dt > 0, got {dt}')
        start = self.time
        restart = dt_previous is None
        if stage not in range(self.stage_count(scheme, dt_previous)):
            raise ValueError(f'{self.label}: {scheme} has no stage {stage} here (restart {restart})')
        if scheme == 'tr_bdf2' and not restart:
            if stage == 0:
                fraction, c, w_n, w_rate = time_stepping.tr_stage(dt)
                return StageCoefficients(scheme, 0, start, start + fraction * dt, dt, dt_previous, c, w_n, 0.0,
                                         w_rate, 0.0, 2, False)
            c, w_stage, w_n = time_stepping.tr_bdf2_stage(dt)
            return StageCoefficients(scheme, 1, start, start + dt, dt, dt_previous, c, w_n, 0.0, 0.0, w_stage, 2,
                                     False)
        bdf = 'bdf2' if scheme == 'bdf2' else 'backward_euler'
        c, w_n, w_previous = time_stepping.bdf_stage(dt, dt_previous, bdf)
        order = 2 if bdf == 'bdf2' and not restart else 1
        return StageCoefficients(scheme, 0, start, start + dt, dt, dt_previous, c, w_n, w_previous, 0.0, 0.0, order,
                                 restart)

    def _history_charges(self, coefficients) -> np.ndarray:
        """h_y of a stage from the committed history, the committed rate and the pending stage 0."""
        history = self._history
        h_y = coefficients.w_n * history[0].charges
        if coefficients.w_previous:
            if len(history) < 2:
                raise RuntimeError(f'{self.label}: a BDF2 step needs a previous committed step (pass dt_previous '
                                   'None after a start / restart)')
            spacing = history[0].time - history[1].time   # (a step evaluated on a corner a rounding off its end)
            if abs(spacing - coefficients.dt_previous) > 1e-9 * max(spacing, coefficients.dt_previous,
                                                                    abs(history[0].time)):
                raise RuntimeError(f'{self.label}: dt_previous {coefficients.dt_previous:.9g} s does not match the '
                                   f'last committed step {spacing:.9g} s')
            h_y = h_y + coefficients.w_previous * history[1].charges
        if coefficients.w_rate:
            if self._rate is None:
                raise RuntimeError(f'{self.label}: a TR-BDF2 stage needs the rate of a committed step (restart: '
                                   'dt_previous None after a start / restart)')
            h_y = h_y + coefficients.w_rate * self._rate
        if coefficients.w_stage:
            first = self._pending[0] if self._pending else None
            if first is None or first.coefficients.dt != coefficients.dt or first.coefficients.scheme != 'tr_bdf2':
                raise RuntimeError(f'{self.label}: TR-BDF2 stage 1 needs the solved stage 0 of the same step')
            h_y = h_y + coefficients.w_stage * first.charges
        return h_y

    def stage(self, coefficients, impedance=None, open_voltage=None, *, require=False,
              max_iterations=STAGE_ITERATIONS) -> Solution:
        """Solve one stage (stage_coefficients of the committed time) with the field ports (Z, V0); the Solution
        becomes the pending stage (replacing an earlier solve of the same stage and dropping later stages). Warm
        start: the earlier solve of this stage, else the previous stage, else the committed point. Not converged:
        returned with the diagnosis in .message (require=True: RuntimeError)."""
        if not isinstance(coefficients, StageCoefficients):
            raise TypeError(f'{self.label}: stage needs StageCoefficients (stage_coefficients), got '
                            f'{type(coefficients).__name__}')
        if coefficients.start != self.time:
            raise RuntimeError(f'{self.label}: the stage coefficients start at {coefficients.start:.9g} s but the '
                               f'committed state is at {self.time:.9g} s')
        k = coefficients.stage
        if len(self._pending) < k or not all(solution.converged for solution in self._pending[:k]):
            raise RuntimeError(f'{self.label}: stage {k} needs the converged stage {k - 1} of the step first')
        if k == 0 and self._pending and self._pending[0].coefficients.dt != coefficients.dt:
            self._pending = []        # a new step length: the earlier attempt is gone
        impedance, open_voltage = self._ports(impedance, open_voltage)
        h_y = self._history_charges(coefficients)
        if len(self._pending) > k and self._pending[k].converged:
            warm = self._pending[k]
        elif k:
            warm = self._pending[k - 1]
        else:
            warm = self._history[0]
        states = self._timed_states(self._states, coefficients.start + 0.5 * coefficients.dt)
        solution = self._record(self._newton(
            analysis='transient', time=coefficients.time, c=coefficients.c, h_y=h_y,
            x0=warm.x, junctions=warm.junctions, states=states, impedance=impedance, open_voltage=open_voltage,
            max_iterations=max_iterations, coefficients=coefficients,
            waves=None if self._lines is None else self._lines.incoming(coefficients.time)))
        self._pending = self._pending[:k] + [solution]
        self.counters['stages'] += 1
        if require and not solution.converged:
            raise RuntimeError(solution.message)
        return solution

    def step(self, scheme, dt, dt_previous=None, impedance=None, open_voltage=None, *, require=False) -> Solution:
        """All stages of one step (fixed ports); the last stage's Solution, or the first one that did not converge.
        Pending until commit()."""
        solution = None
        for stage in range(self.stage_count(scheme, dt_previous)):
            solution = self.stage(self.stage_coefficients(scheme, dt, dt_previous, stage), impedance, open_voltage,
                                  require=require)
            if not solution.converged:
                break
        return solution

    def _complete(self) -> Solution:
        """The last pending stage of a fully solved, converged step."""
        if not self._pending:
            raise RuntimeError(f'{self.label}: no pending step (solve a stage first)')
        last = self._pending[-1]
        coefficients = last.coefficients
        if not all(solution.converged for solution in self._pending):
            raise RuntimeError(f'{self.label}: the pending step did not converge: {last.message}')
        if coefficients.stage != self.stage_count(coefficients.scheme, coefficients.dt_previous) - 1:
            raise RuntimeError(f'{self.label}: the pending {coefficients.scheme} step lacks its last stage')
        return last

    def commit(self) -> tuple:
        """Accept the pending step: its last stage becomes the committed point (history, rate, junctions);
        voltage-controlled switches whose control voltage there implies a flip are flipped. Returns the flipped switch
        names (non-empty: the caller restarts by backward Euler)."""
        last = self._complete()
        following = self._next_states(last.x, last.states)
        flipped = tuple(self.switch_names[k] for k in np.flatnonzero(following != last.states))
        point = _Point(last.time, last.x, last.charges, last.junctions)
        if self._lines is not None:
            window = max(self.event_fraction * (last.time - self.time),
                         time_stepping.LAND_FRACTION * abs(last.time))     # what a driver takes for landed
            if last.coefficients.restart:
                self._lines.restarted()
            corner = bool(flipped) or self.breakpoints(last.time - window, last.time + window).size > 0
            self._lines.commit(last.time, self._waves @ last.x, corner, window)
        if last.coefficients.restart:
            self._history = [point, self._history[0]]
        else:
            self._history = [point] + self._history[:3]
        self._rate = last.rates
        self._states = following
        self._pending = []
        self._start_flips = 0
        self.counters['commits'] += 1
        self.counters['switch_flips'] += len(flipped)
        return flipped

    def discard(self) -> None:
        """Drop the pending step (rejected, failed or retaken): the committed state is untouched."""
        if self._pending:
            self.counters['discards'] += 1
        self._pending = []

    def snapshot(self) -> tuple:
        """The committed transient state (history points, rate, switch states, line waves) for restore(); RuntimeError
        with a pending step. The points are shared, not copied: committed arrays are never written in place."""
        if self._pending:
            raise RuntimeError(f'{self.label}: snapshot with a pending step (commit or discard it first)')
        return (tuple(self._history), self._rate, self._states.copy(),
                None if self._lines is None else self._lines.snapshot())

    def restore(self, snapshot) -> None:
        """Back to a snapshot() of this system: its committed state, no pending step (counters keep counting)."""
        history, rate, states, waves = snapshot
        if not history or np.shape(states) != (len(self._switches),) or history[0].x.shape != (self.size,) \
                or (waves is None) != (self._lines is None):
            raise ValueError(f'{self.label}: the snapshot is not of this circuit')
        self._history = list(history)
        self._rate = rate
        self._states = np.array(states, dtype=bool)
        self._pending = []
        self._start_flips = 0
        if self._lines is not None:
            self._lines.restore(waves)

    def flip_switches(self, names) -> None:
        """Flip the named switches at the committed time (a 'start' SwitchEvent; no pending step). The caller restarts
        by backward Euler. RuntimeError after MAX_START_FLIPS flips at one time (chattering: add hysteresis VH)."""
        if self._pending:
            raise RuntimeError(f'{self.label}: flip_switches with a pending step (discard it first)')
        self._start_flips += 1
        if self._start_flips > MAX_START_FLIPS:
            raise RuntimeError(f'{self.label}: switches {", ".join(names)} flipped {MAX_START_FLIPS} times at '
                               f't = {self.time:.9g} s without a step: the switch chatters (give its model hysteresis '
                               'VH > 0)')
        for name in names:
            k = self.switch_names.index(name)
            if self._timed[k]:
                raise ValueError(f'{self.label}: {name} is time-controlled; its state follows its waveform')
            self._states[k] = not self._states[k]
        if self._lines is not None:
            self._lines.mark_corner()
        self.counters['switch_flips'] += len(names)

    # --- events, breakpoints, local error --------------------------------------------------------------------
    def switch_event(self):
        """SwitchEvent of the pending (complete) step, or None (module header: start / inside / end)."""
        last = self._complete()
        t0, t1 = self.time, last.time
        dt = t1 - t0
        window = self.event_fraction * dt
        crossings = []
        following = self._next_states(last.x, last.states) if self._controlled.size else last.states
        if np.any(following != last.states):
            before = self._control_voltages(self._start_values(last.states, window))
            after = self._control_voltages(last.x)
            for k, vc0, vc1 in zip(self._controlled, before, after):
                if following[k] == last.states[k]:
                    continue
                model = self._switches[k].model
                if bool(devices.switch_next_state(vc0, last.states[k], model)) != bool(last.states[k]):
                    fraction = 0.0    # past its threshold right after t0 (a control that jumped there)
                else:
                    threshold = float(devices.switch_threshold(last.states[k], model))
                    fraction = (threshold - vc0) / (vc1 - vc0) if vc1 != vc0 else 1.0
                crossings.append((t0 + min(max(fraction, 0.0), 1.0) * dt, self.switch_names[k]))
        for k in np.flatnonzero(self._timed):
            times = _level_crossings(self._switches[k].source, t0, t1)
            times = times[(times > t0 + window) & (times < t1 - window)]
            if times.size:
                crossings.append((float(times[0]), self.switch_names[k]))
        if not crossings:
            return None
        earliest = min(time for time, _ in crossings)
        if earliest - t0 <= window:
            return SwitchEvent(t0, tuple(name for time, name in crossings if time - t0 <= window), 'start')
        if t1 - earliest <= window:
            return SwitchEvent(t1, tuple(name for _, name in crossings), 'end')
        return SwitchEvent(earliest, tuple(name for time, name in crossings if time - earliest <= window), 'inside')

    def _start_values(self, states, window) -> np.ndarray:
        """Unknowns right after the committed time t0 for switch_event: the committed x, unless t0 has no committed
        step yet (a reset / start state) or a source / time-controlled-switch corner lies within `window` of it or it
        is a corner of the line waves (an ideal edge is left-continuous: x at t0 holds the old level). Then the start
        probe: one backward-Euler solve over `window` (= event_fraction dt) from the committed point with the
        voltage-controlled switches in `states`, the field ports holding their committed currents (inductive devices
        keep their flux; there is no (Z, V0) of the field for so short a step): charges / fluxes stay, the algebraic
        unknowns (a control driven through resistors) take the new source levels. RuntimeError when that solve does not
        converge."""
        point = self._history[0]
        t0 = point.time
        if self._rate is not None and not self.breakpoints(t0 - window, t0 + window).size and (
                self._lines is None or not self._lines.corner):
            return point.x
        if self.port_form == 'admittance' and self.port_rows.size:
            raise RuntimeError(f'{self.label}: a voltage-controlled switch beside field devices given by their '
                               'admittance has no start probe (no port currents to hold): use a time-controlled one')
        c = 1.0 / window
        held = point.x[self.port_rows] if self.port_rows.size else None
        solution = self._newton(analysis='transient', time=t0 + window, c=c, h_y=-c * point.charges, x0=point.x,
                                junctions=point.junctions, states=self._timed_states(states, t0 + 0.5 * window),
                                impedance=None, open_voltage=None, max_iterations=STAGE_ITERATIONS, held=held,
                                waves=None if self._lines is None else self._lines.incoming(t0 + window))
        self.counters['start_probes'] += 1
        if not solution.converged:
            raise RuntimeError(f'{self.label}: the start probe of a switching event at t = {t0:.9g} s (the control '
                               f'right after a source corner) did not converge: {solution.message}')
        return solution.x

    def breakpoints(self, t0, t1) -> np.ndarray:
        """Sorted times in (t0, t1] a stepper lands on: corners() and the arrivals of jumps on their way through the
        transmission lines (known from the committed steps only: ask again after each step)."""
        corners = self.corners(t0, t1)
        arrivals = self.line_arrivals(t0, t1)
        return self._distinct([corners, arrivals], t0, t1) if arrivals.size else corners

    def line_arrivals(self, t0, t1) -> np.ndarray:
        """The breakpoints of (t0, t1] that corners() leaves out."""
        return np.zeros(0) if self._lines is None else self._lines.arrivals(t0, t1)

    def corners(self, t0, t1) -> np.ndarray:
        """Sorted times in (t0, t1] of the corners of the V / I source waveforms and the level crossings of the
        time-controlled switches (corners within rounding counted once; one within rounding of t1 belongs to this
        window, not to the next: SourceSpec.breakpoints)."""
        parts = [self._sources[k].source.breakpoints(t0, t1) for k in self._source_varying]
        parts += [_level_crossings(self._switches[k].source, t0, t1) for k in np.flatnonzero(self._timed)]
        return self._distinct(parts, t0, t1) if parts else np.zeros(0)

    @staticmethod
    def _distinct(parts, t0, t1) -> np.ndarray:
        """The times of the arrays `parts` sorted, those within rounding once."""
        points = np.sort(np.concatenate(parts))
        if points.size > 1:
            tolerance = _ROUNDING * (abs(float(t0)) + abs(float(t1)))
            points = points[np.concatenate(([True], np.diff(points) > tolerance))]
        return points

    def local_error(self) -> np.ndarray:
        """Signed local-error estimate of the element charges y of the pending step (core.time_stepping: TR-BDF2
        from the stage rates; BDF from the committed points since the last restart, two points on a restart step)."""
        last = self._complete()
        coefficients = last.coefficients
        if coefficients.scheme == 'tr_bdf2' and not coefficients.restart:
            return time_stepping.tr_bdf2_local_error(coefficients.dt, self._rate, self._pending[0].rates, last.rates)
        count = 2 if coefficients.restart else coefficients.order + 2
        points = [last] + self._history[:count - 1]
        return time_stepping.bdf_local_error(coefficients.order, [p.time for p in points],
                                             [p.charges for p in points])

    def error_norm(self, error=None, *, rtol=RELTOL, voltage_atol=ERROR_VOLTAGE_ATOL, current_atol=ERROR_CURRENT_ATOL,
                   kind='max') -> float:
        """Weighted norm (1 = on tolerance) of the local error (default local_error()) mapped onto the unknowns:
        dx = J^-1 c P error (J the last Newton Jacobian, c the stage coefficient: the solution error a charge error
        causes, stiff rows filtered), weighed by rtol max(|x_new|, |x_n|) + voltage_atol / current_atol. With the
        default error also the reading error of the line waves (DelayLines.error), whichever is larger."""
        last = self._complete()
        waves = 0.0
        if error is None:
            error = self.local_error()
            if self._lines is not None:
                waves = self._lines.error(last.time, self._waves @ last.x, rtol, voltage_atol)
        if last.jacobian is None:
            raise RuntimeError(f'{self.label}: the pending stage has no Jacobian')
        dx = self._solve(last.jacobian, last.coefficients.c * (self._P @ np.asarray(error)), 'in the error filter')
        atol = np.where(self._is_voltage, voltage_atol, current_atol)
        return max(waves, time_stepping.error_norm(dx, last.x, self._history[0].x, rtol=rtol, atol=atol, kind=kind))

    # --- harmonic --------------------------------------------------------------------------------------------
    @property
    def sources(self) -> tuple:
        """The independent V / I source Elements (their .source SourceSpec) in the order of the source phasors of
        harmonic(sources=) and of harmonic_operator's S columns."""
        return self._sources

    def harmonic_operator(self, omega) -> tuple:
        """(G + j omega C [size, size] complex, exp(-j omega TD) of T elements included, S [size, n_sources] float64) of
        a linear netlist without switches: the rows harmonic() solves before its ports and sources (a field port's
        branch row reads v(n+) - v(n-), from which harmonic() subtracts Z I + V0; the sources enter as + S s, s their
        phasors), for callers that close the ports themselves (a harmonic balance with the field). ValueError with D /
        M / Q / J or S elements."""
        if self._groups or self._switches:
            names = [element.name for element in self.netlist.nonlinear_elements]
            raise ValueError(f'{self.label}: {", ".join(names)}: the harmonic operator needs a linear netlist without '
                             'diodes, switches or transistors (D / S / M / Q / J)')
        omega = float(omega)
        if not math.isfinite(omega):
            raise ValueError(f'{self.label}: harmonic_operator needs a finite omega, got {omega}')
        operator = self._G0 + 1j * omega * self._C0
        if self._lines is not None:
            operator[self._line_rows] += self._line_closure(self._line_phases(omega))
        return operator, self._S.copy()

    def harmonic(self, omega, impedance=None, open_voltage=None, *, at=None, sources=None) -> HarmonicResult:
        """Small-signal phasors (G + j omega C) x = -s_ac (AC phasors of the V / I sources, or `sources`: their phasors
        [n_sources] or [n_omega, n_sources] in the order of CircuitSystem.sources; ports V = Z I + V0, complex, Z
        [m, m] or [n_omega, m, m], V0 [m] or [n_omega, m]) linearised at `at` (a Solution), by default the last
        operating_point() when the netlist has D / M / Q / J (RuntimeError without one), else x = 0 (exact). Switch
        states: those of `at`, else the committed ones (time-controlled at t = 0)."""
        omega_array = np.asarray(omega, dtype=np.float64)
        if omega_array.ndim > 1 or not np.all(np.isfinite(omega_array)):
            raise ValueError(f'{self.label}: harmonic omega must be a finite scalar or 1-D array')
        omegas = np.atleast_1d(omega_array)
        if sources is None:
            phasors = np.broadcast_to(self._source_ac, (omegas.size, len(self._sources)))
        else:
            phasors = np.asarray(sources, dtype=np.complex128)
            if phasors.shape[-1:] != (len(self._sources),) or phasors.ndim > 2 or (
                    phasors.ndim == 2 and phasors.shape[0] != omegas.size):
                raise ValueError(f'{self.label}: harmonic sources must be [{len(self._sources)}] or '
                                 f'[{omegas.size}, {len(self._sources)}] phasors, got shape {phasors.shape}')
            if not np.all(np.isfinite(phasors)):
                raise ValueError(f'{self.label}: harmonic source phasors must be finite')
            phasors = np.broadcast_to(phasors, (omegas.size, len(self._sources)))
        if at is None and self._groups:
            if self.operating is None:
                raise RuntimeError(f'{self.label}: a harmonic solve of a netlist with D / M / Q / J devices needs the '
                                   'operating point first (operating_point()) or at=')
            at = self.operating
        states = at.states if at is not None else self._timed_states(self._states, 0.0)
        conductance = self._G0 + self._switch_matrix(states)
        capacitance = self._C0
        device_linear = ()
        if self._groups:
            evaluation = self._evaluate(at.x, self._no_junctions())
            conductance = conductance + evaluation.conductance
            capacitance = capacitance + evaluation.capacitance
            device_linear = tuple((e.conductance, e.capacitance) for e in evaluation.raw)
        matrix = conductance[None] + 1j * omegas[:, None, None] * capacitance[None]
        if self._lines is not None:
            matrix[:, self._line_rows] += self._line_closure(self._line_phases(omegas))
        rhs = -(phasors @ self._S.T).astype(np.complex128)
        impedance, open_voltage = self._ports(impedance, open_voltage, real=False)
        if impedance is not None:
            rows = self.port_rows
            if self.port_form == 'admittance':
                matrix[:, rows] = impedance @ matrix[:, rows]
                matrix[:, rows, rows] -= 1.0
                rhs[:, rows] -= open_voltage
            else:
                matrix[:, rows[:, None], rows[None, :]] -= impedance
                rhs[:, rows] += open_voltage
        try:
            x = np.linalg.solve(matrix, rhs[..., None])[..., 0]
        except np.linalg.LinAlgError:
            raise ValueError(f'{self.label}: the harmonic circuit equations are singular: '
                             f'{self._singular_hint(matrix[0])}') from None
        if not np.all(np.isfinite(x)):
            raise ValueError(f'{self.label}: the harmonic circuit solve gave non-finite values')
        kept = None if sources is None else (phasors[0] if omega_array.ndim == 0 else np.array(phasors))
        return HarmonicResult(omega_array[()] if omega_array.ndim == 0 else omega_array,
                              x[0] if omega_array.ndim == 0 else x, np.array(states, dtype=bool), device_linear,
                              kept)

    # --- time forms ------------------------------------------------------------------------------------------
    def time_form(self) -> TimeForm:
        """TimeForm of the netlist (its docstring); ValueError with T elements (F would need the past)."""
        if self._lines is not None:
            raise ValueError(f'{self.label}: {", ".join(self._lines.names)}: the time form F + dQ/dt = 0 has no delay '
                             '(transmission lines)')
        return TimeForm(self._G0.copy(), self._C0.copy(), self._S.copy())

    def source_waveforms(self, times) -> np.ndarray:
        """[m, n_sources] transient values of the independent sources at `times` [m] (left limits at ideal edges)."""
        times = np.asarray(times, dtype=np.float64)
        values = np.tile(self._source_constant, (times.size, 1))
        for k in self._source_varying:
            values[:, k] = self._sources[k].source.value(times)
        return values

    @property
    def switches(self) -> tuple:
        """The S Elements in switch_names order (.source of a time-controlled one, else .control)."""
        return self._switches

    @property
    def controlled_switches(self) -> np.ndarray:
        """Positions (in switches) of the voltage-controlled switches, the columns of control_voltages."""
        return self._controlled.copy()

    def switch_conductance(self, states) -> np.ndarray:
        """[n, n] conductance matrix of the switches in `states` (bool, switches order)."""
        return np.array(self._switch_matrix(states))

    def timed_states(self, times) -> np.ndarray:
        """[m, n_switches] states (bool) of the time-controlled switches at `times` [m]; voltage-controlled: False."""
        times = np.asarray(times, dtype=np.float64)
        states = np.zeros((times.size, len(self._switches)), dtype=bool)
        for k in np.flatnonzero(self._timed):
            states[:, k] = self._switches[k].source.value(times) > SWITCH_ON_LEVEL
        return states

    def control_voltages(self, x) -> np.ndarray:
        """[..., n_controlled] control voltages of the voltage-controlled switches at x [..., n]."""
        xe = self._extended(x)
        return xe[..., self._control_nodes[:, 0]] - xe[..., self._control_nodes[:, 1]]

    def device_samples(self, x, junctions=None) -> DeviceSamples:
        """DeviceSamples of the D / M / Q / J at iterates x [m, n] (limit_from = junctions of the previous call, None:
        unlimited), gmin across the junctions as in every solve; ValueError without such elements."""
        if self.linear:
            raise ValueError(f'{self.label}: device_samples needs D / M / Q / J elements')
        x = np.asarray(x, dtype=np.float64)
        count, n1 = x.shape[0], self.size + 1
        xe = self._extended(x)
        raw = [group.evaluate(xe[:, group.terminals], group.model, limit_from=previous, gmin=self.gmin)
               for group, previous in zip(self._groups, self._no_junctions() if junctions is None else junctions)]
        rows = (self._vec_index + n1 * np.arange(count)[:, None]).ravel()
        entries = (self._mat_index + n1 * n1 * np.arange(count)[:, None]).ravel()

        def scattered(name, index, shape):
            values = np.concatenate([getattr(e, name).reshape(count, -1) for e in raw], axis=1)
            total = np.bincount(index, values.ravel(), minlength=count * int(np.prod(shape)))
            return total.reshape(count, *shape)

        limited = [name for group, e in zip(self._groups, raw)
                   for name, flag in zip(group.names, np.any(e.limited, axis=0)) if flag]
        return DeviceSamples(scattered('current', rows, (n1,))[:, :-1],
                             scattered('conductance', entries, (n1, n1))[:, :-1, :-1],
                             scattered('charge', rows, (n1,))[:, :-1],
                             scattered('capacitance', entries, (n1, n1))[:, :-1, :-1],
                             tuple(e.junctions for e in raw), limited, raw)

    def device_current_change(self, samples, dx) -> tuple:
        """(largest |change| of a device terminal current for the updates dx [m, n] of DeviceSamples `samples`, largest
        |terminal current| of them) [A]."""
        dxe = self._extended(dx)
        change = max(float(np.abs(e.conductance @ dxe[:, group.terminals][..., None]).max())
                     for group, e in zip(self._groups, samples.raw))
        return change, max(float(np.abs(e.current).max()) for e in samples.raw)

    def element_charges(self, x) -> np.ndarray:
        """[m, n_charges] element charges y (element_charge_names) at x [m, n]."""
        x = np.asarray(x, dtype=np.float64)
        parts = [x @ self._E.T]
        if self._groups:
            parts += [e.charge.reshape(x.shape[0], -1) for e in self.device_samples(x).raw]
        return np.concatenate(parts, axis=1)

    def element_waveforms(self, times, x, states, rates) -> tuple:
        """(voltages, currents, powers) [m, n_elements] (netlist.elements order; element_values conventions) of a
        transient solution x [m, n] at `times` with the switch states [m, n_switches] and the element charges' rates
        dy/dt [m, n_charges]. powers [W] is what an element takes from the circuit: v i, for M / Q / J the sum over
        all terminals (their gate / base drive included; at the element's own nodes, so its series resistances count
        too); the powers of one time sum to 0 (Tellegen)."""
        x, rates = np.asarray(x, dtype=np.float64), np.asarray(rates, dtype=np.float64)
        elements = self.netlist.elements
        raw = self.device_samples(x).raw if self._groups else []
        shape = (x.shape[0], len(elements))
        voltages, currents = np.empty(shape), np.empty(shape)
        for i, time in enumerate(times):
            values = self.element_values(Solution('transient', float(time), x[i], np.zeros(0), rates[i],
                                                  tuple(e.current[i] for e in raw), (), states[i], True, 0, 0.0))
            voltages[i] = [values[element.name][0] for element in elements]
            currents[i] = [values[element.name][1] for element in elements]
        powers = voltages * currents
        xe = self._extended(x)
        for k, element in enumerate(elements):
            if element.kind == 'T':                                   # port 2 too
                plus, minus = (self._ext(node) for node in element.nodes[2:])
                powers[:, k] += (xe[:, plus] - xe[:, minus]) * x[:, self._branch[element.name.upper()] + 1]
            elif element.kind in TRANSISTOR_KINDS:
                g, i = self._device_slot[element.name]
                group = self._groups[g]
                count = group.terminals.shape[1]
                start = group.offset + i * count
                nodes = [self._ext(node) for node in element.nodes]   # outside the series resistances
                powers[:, k] = np.sum(xe[:, nodes] * (raw[g].current[:, i] + rates[:, start:start + count]), axis=1)
        return voltages, currents, powers

    def unknown_label(self, index) -> str:
        """An unknown's name with the elements at it (messages)."""
        return self._unknown_label(int(index))

    # --- results ---------------------------------------------------------------------------------------------
    def port_currents(self, solution) -> np.ndarray:
        """Branch currents of the X field devices (netlist.devices order) of a Solution / HarmonicResult."""
        return solution.x[..., self.port_rows]

    def node_voltages(self, solution) -> dict:
        """{node name: voltage} of the netlist nodes (internal nodes excluded)."""
        return {name: solution.x[..., k] for k, name in enumerate(self.netlist.nodes)}

    def element_values(self, solution) -> dict:
        """{element name: (voltage, current)} of a Solution (real) or HarmonicResult (complex phasors, arrays over
        omega when it is 1-D). Voltage v(n+) - v(n-) (M / J: drain - source, Q: collector - emitter); current from
        n+ through the element (C: dq/dt of the stage, 0 at an operating point; D / M / Q / J: into the anode / drain /
        collector / drain terminal, conduction plus charging; S: by its state; T: port 1, a+ to a-)."""
        harmonic = isinstance(solution, HarmonicResult)
        x = solution.x
        xe = self._extended(x)
        omega = solution.omega if harmonic else 0.0
        if harmonic:
            source_values = self._source_ac if solution.sources is None else np.asarray(solution.sources)
        else:
            source_values = self._source_values(solution.time)
        source_index = {element.name: k for k, element in enumerate(self._sources)}
        switch_index = {name: k for k, name in enumerate(self.switch_names)}
        values = {}
        for element in self.netlist.elements:
            kind, nodes = element.kind, element.nodes
            second = nodes[2] if kind in TRANSISTOR_KINDS else nodes[1]
            voltage = xe[..., self._ext(nodes[0])] - xe[..., self._ext(second)]
            name = element.name
            if kind == 'R':
                current = voltage / element.value
            elif kind == 'C':
                if harmonic:
                    current = 1j * omega * element.value * voltage
                elif solution.rates is not None:
                    current = solution.rates[..., self._capacitor_slot[name]]
                else:
                    current = 0.0 * voltage
            elif kind == 'I':
                current = source_values[source_index[name]] + 0.0 * voltage
            elif kind == 'G':
                control = xe[..., self._ext(element.control[0])] - xe[..., self._ext(element.control[1])]
                current = element.value * control
            elif kind == 'F':
                current = element.value * x[..., self._branch[element.controller[0].upper()]]
            elif kind == 'S':
                k = switch_index[name]
                current = (self._switch_on[k] if solution.states[k] else self._switch_off[k]) * \
                    (xe[..., self._ext(nodes[0])] - xe[..., self._ext(nodes[1])])
            elif kind in MODEL_DEVICES:
                g, i = self._device_slot[name]
                group = self._groups[g]
                if harmonic:
                    conductance, capacitance = solution.device_linear[g]
                    terminal_voltages = xe[..., group.terminals[i]]
                    admittance = conductance[i, 0] + 1j * np.multiply.outer(omega, capacitance[i, 0])
                    current = np.sum(admittance * terminal_voltages, axis=-1)
                else:
                    current = solution.device_currents[g][i, 0]
                    if solution.rates is not None:
                        current = current + solution.rates[group.offset + i * group.terminals.shape[1]]
            else:
                current = x[..., self._branch[name.upper()]]
            values[name] = (voltage, current)
        return values

    def diagnostics(self) -> dict:
        """Counters plus the last solve's Newton iterations, residual ratio and message."""
        last = self.last
        return dict(self.counters, last_iterations=0 if last is None else last.iterations,
                    last_residual=0.0 if last is None else last.residual,
                    last_converged=True if last is None else last.converged,
                    last_message='' if last is None else last.message)
