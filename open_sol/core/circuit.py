"""SPICE-like external circuits coupled to field solvers (numpy only): netlist parsing (R, L, C, mutual inductances K,
independent V / I sources with DC, AC, SIN and PWL specs, linear controlled sources E / F / G / H, X field devices),
modified nodal analysis (MNA) at DC, in the frequency domain and by backward Euler in time, and FieldCircuit, the
coupling a field physics holds as its `circuit` attribute.

Netlist: one element per line, '*' starts a comment line, ';' an inline comment; node '0' (or 'gnd') is ground; values
take SPICE suffixes (f p n u m k meg g t; trailing unit letters ignored: 10uF, 1kOhm).
    R<name> n+ n- value          L<name> n+ n- value          C<name> n+ n- value
    K<name> L<a> L<b> k          mutual inductance M = k sqrt(La Lb), 0 < |k| <= 1 (dots at each inductor's n+)
    V<name> n+ n- [DC v] [AC mag [phase_deg]] [SIN(vo va freq [td [theta [phase_deg]]])] [PWL(t1 v1 t2 v2 ...)]
    I<name> n+ n- (as V; the current flows from n+ through the source to n-)
    E<name> n+ n- nc+ nc- gain   v(n+) - v(n-) = gain (v(nc+) - v(nc-))
    G<name> n+ n- nc+ nc- gm     current gm (v(nc+) - v(nc-)) from n+ through the source to n-
    H<name> n+ n- <branch> r     v(n+) - v(n-) = r I(branch)
    F<name> n+ n- <branch> gain  current gain I(branch) from n+ through the source to n-
    X<name> n+ n- <feature>      a coil / terminal feature of the physics with drive 'circuit' (current from n+ into
                                 the device, out at n-; device voltage v(n+) - v(n-))
<branch> names an element with a branch current (V, L, X, E, H; its current from n+ through it to n-). A bare number
after the nodes of a source is its DC value. Harmonic solves use the AC phasors (a source without AC is 0, as in a
SPICE AC analysis); stationary (DC) solves the DC values with inductors shorted and capacitors open; transient solves
use SIN / PWL when given, else DC, and start from rest (zero inductor currents and capacitor voltages).

Field coupling (Schur complement on the field factor): a field physics provides circuit_ports(host) -> [(target,
column, voltage_scale, series, offset)] for its circuit-driven devices (target.name = the X element's feature; the
field rhs gains column x I, the device voltage is voltage_scale (column . x) + series I + offset) and
circuit_solve(rhs) (its factor). FieldCircuit solves the field for the rhs and for each column (cached until
operator_changed), forms the device impedance matrix Z and open-circuit voltages V0, solves the small dense MNA system
with the devices as V = Z I + V0, writes target.circuit_current and returns the field solution x0 + X I."""
import math
import re
from dataclasses import dataclass, field

import numpy as np

GROUND_NAMES = ('0', 'gnd')
ELEMENT_KINDS = {'R': 'resistor', 'L': 'inductor', 'C': 'capacitor', 'V': 'voltage_source', 'I': 'current_source',
                 'E': 'vcvs', 'F': 'cccs', 'G': 'vccs', 'H': 'ccvs', 'K': 'mutual_inductance', 'X': 'field_device'}
BRANCH_KINDS = 'VLXEH'   # elements with a branch-current unknown (the controllers of F / H)
ANALYSES = ('stationary', 'harmonic', 'transient')
_SUFFIXES = {'f': 1e-15, 'p': 1e-12, 'n': 1e-9, 'u': 1e-6, 'm': 1e-3, 'k': 1e3, 'meg': 1e6, 'g': 1e9, 't': 1e12}
_NUMBER = re.compile(r'^([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)(meg|[fpnumkgt])?[a-z]*$', re.IGNORECASE)
_WAVEFORM = re.compile(r'\b(SIN|PWL)\s*\(([^)]*)\)', re.IGNORECASE)
# Element result columns (FieldCircuit.result_table)
RESULT_COLUMNS = ('element', 'kind', 'voltage_re', 'voltage_im', 'current_re', 'current_im')
RESULT_UNITS = ('', '', 'V', 'V', 'A', 'A')


def parse_value(text, what='value') -> float:
    """Float of a SPICE number with an optional scale suffix (case-insensitive; 'meg' = 1e6, 'm' = 1e-3)."""
    match = _NUMBER.match(str(text).strip())
    if match is None:
        raise ValueError(f'{what}: cannot read {text!r} as a number (SPICE suffixes f p n u m k meg g t)')
    scale = _SUFFIXES[match.group(2).lower()] if match.group(2) else 1.0
    value = float(match.group(1)) * scale
    if not math.isfinite(value):
        raise ValueError(f'{what}: {text!r} is not finite')
    return value


@dataclass(frozen=True)
class SourceSpec:
    """Values of an independent source: DC, the AC phasor, SIN (vo, va, freq, td, theta, phase_deg) or PWL ((t, v)
    pairs, times increasing)."""
    dc: float = 0.0
    ac: complex = 0j
    sin: tuple | None = None
    pwl: tuple | None = None

    def at(self, time) -> float:
        """Transient value at `time` [s]: SIN / PWL when given (PWL held flat outside its points), else DC."""
        if self.sin is not None:
            offset, amplitude, frequency, delay, damping, phase = self.sin
            if time < delay:
                return offset + amplitude * math.sin(math.radians(phase))
            elapsed = time - delay
            return offset + amplitude * math.exp(-elapsed * damping) * math.sin(
                2.0 * math.pi * frequency * elapsed + math.radians(phase))
        if self.pwl is not None:
            times, values = self.pwl
            return float(np.interp(time, times, values))
        return self.dc


@dataclass(frozen=True)
class Element:
    """One netlist element: name (as written), kind (ELEMENT_KINDS letter), node indices (-1 = ground), value (R, L,
    C; the gain / transconductance / transresistance of E, G, H, F; k of K; NaN otherwise), source (V / I), device
    (X: the feature name), control (E / G: the controlling node pair), controller (F / H: the controlling branch
    element's name as written; K: the two inductor names)."""
    name: str
    kind: str
    nodes: tuple
    value: float = math.nan
    source: SourceSpec | None = None
    device: str = ''
    control: tuple = ()
    controller: tuple = ()


@dataclass(frozen=True)
class Netlist:
    """Parsed netlist: node names (index order, ground excluded), elements in netlist order (K excluded) and the K
    couplings."""
    nodes: tuple
    elements: tuple
    couplings: tuple = ()

    @property
    def devices(self) -> tuple:
        """X elements in netlist order."""
        return tuple(element for element in self.elements if element.kind == 'X')

    @property
    def branch_elements(self) -> tuple:
        """Elements with a branch-current unknown (BRANCH_KINDS) in netlist order."""
        return tuple(element for element in self.elements if element.kind in BRANCH_KINDS)

    @property
    def n_unknowns(self) -> int:
        return len(self.nodes) + len(self.branch_elements)


def _source_spec(tokens, label) -> SourceSpec:
    """SourceSpec of the tokens after a source's nodes."""
    text = ' '.join(tokens)
    sin = pwl = None
    for kind, body in _WAVEFORM.findall(text):
        values = [parse_value(token, f'{label} {kind.upper()}') for token in body.replace(',', ' ').split()]
        if kind.upper() == 'SIN':
            if not 3 <= len(values) <= 6:
                raise ValueError(f'{label}: SIN(vo va freq [td [theta [phase]]]) takes 3 to 6 values, got '
                                 f'{len(values)}')
            sin = tuple(values + [0.0] * (6 - len(values)))
        else:
            if len(values) < 2 or len(values) % 2:
                raise ValueError(f'{label}: PWL needs (time, value) pairs, got {len(values)} numbers')
            times, levels = np.array(values[0::2]), np.array(values[1::2])
            if np.any(np.diff(times) <= 0.0):
                raise ValueError(f'{label}: PWL times must increase')
            pwl = (times, levels)
    rest = _WAVEFORM.sub(' ', text).split()
    dc, ac = 0.0, 0j
    index = 0
    while index < len(rest):
        word = rest[index].upper()
        if word == 'DC' and index + 1 < len(rest):
            dc = parse_value(rest[index + 1], f'{label} DC')
            index += 2
        elif word == 'AC' and index + 1 < len(rest):
            magnitude = parse_value(rest[index + 1], f'{label} AC')
            phase = 0.0
            if index + 2 < len(rest) and _NUMBER.match(rest[index + 2]):
                phase = parse_value(rest[index + 2], f'{label} AC phase')
                index += 1
            ac = complex(magnitude * np.exp(1j * math.radians(phase)))
            index += 2
        elif index == 0 and _NUMBER.match(rest[index]):
            dc = parse_value(rest[index], f'{label} value')
            index += 1
        else:
            raise ValueError(f'{label}: cannot read {rest[index]!r} (expected DC v, AC mag [phase], SIN(...), PWL(...))')
    return SourceSpec(dc, ac, sin, pwl)


def parse_netlist(text, label='netlist') -> Netlist:
    """Netlist of the text (module header grammar); ValueError naming the line on any error (also a K naming no
    inductor, an F / H naming no branch element, a pair coupled twice)."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f'{label}: the netlist is empty')
    nodes, elements, couplings, names = {}, [], [], set()
    lines = {}   # upper-case element name -> where (for the reference checks)

    def node_index(name):
        if name.lower() in GROUND_NAMES:
            return -1
        return nodes.setdefault(name, len(nodes))

    def pair_of(tokens, first, where, name, what):
        pair = (node_index(tokens[first]), node_index(tokens[first + 1]))
        if pair[0] == pair[1]:
            raise ValueError(f'{where}: {name} {what} node {tokens[first]!r} to itself')
        return pair

    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split(';', 1)[0].strip()
        if not line or line.startswith('*'):
            continue
        where = f'{label} line {number}'
        tokens = line.split()
        name = tokens[0]
        kind = name[0].upper()
        if kind not in ELEMENT_KINDS:
            raise ValueError(f'{where}: element {name!r} must start with one of {", ".join(ELEMENT_KINDS)}')
        if name.upper() in names:
            raise ValueError(f'{where}: duplicate element name {name!r}')
        names.add(name.upper())
        lines[name.upper()] = where
        if kind == 'K':
            if len(tokens) != 4:
                raise ValueError(f'{where}: {name} takes exactly L<a> L<b> k')
            value = parse_value(tokens[3], f'{where} {name}')
            if not 0.0 < abs(value) <= 1.0:
                raise ValueError(f'{where}: {name} needs 0 < |k| <= 1, got {value}')
            couplings.append(Element(name, kind, (), value=value, controller=(tokens[1], tokens[2])))
            continue
        if len(tokens) < 4 and kind != 'V' and kind != 'I':
            raise ValueError(f'{where}: {name} needs two nodes and a value / feature')
        if len(tokens) < 3:
            raise ValueError(f'{where}: {name} needs two nodes')
        pair = pair_of(tokens, 1, where, name, 'connects')
        if kind in 'RLC':
            if len(tokens) != 4:
                raise ValueError(f'{where}: {name} takes exactly n+ n- value')
            value = parse_value(tokens[3], f'{where} {name}')
            if not value > 0.0:
                raise ValueError(f'{where}: {name} must be > 0, got {value}')
            elements.append(Element(name, kind, pair, value=value))
        elif kind in 'VI':
            elements.append(Element(name, kind, pair, source=_source_spec(tokens[3:], f'{where} {name}')))
        elif kind in 'EG':
            if len(tokens) != 6:
                raise ValueError(f'{where}: {name} takes exactly n+ n- nc+ nc- value')
            control = pair_of(tokens, 3, where, name, 'is controlled by')
            elements.append(Element(name, kind, pair, value=parse_value(tokens[5], f'{where} {name}'),
                                    control=control))
        elif kind in 'FH':
            if len(tokens) != 5:
                raise ValueError(f'{where}: {name} takes exactly n+ n- <branch element> value')
            elements.append(Element(name, kind, pair, value=parse_value(tokens[4], f'{where} {name}'),
                                    controller=(tokens[3],)))
        else:
            if len(tokens) != 4:
                raise ValueError(f'{where}: {name} takes exactly n+ n- <feature>')
            elements.append(Element(name, kind, pair, device=tokens[3]))
    if not elements:
        raise ValueError(f'{label}: the netlist has no element')
    kinds = {element.name.upper(): element.kind for element in elements}
    for element in elements:
        if element.kind in 'FH':
            controller = element.controller[0]
            if kinds.get(controller.upper(), '') not in BRANCH_KINDS or controller.upper() == element.name.upper():
                raise ValueError(f'{lines[element.name.upper()]}: {element.name} names {controller!r}, which is no '
                                 f'other element with a branch current ({", ".join(BRANCH_KINDS)})')
    coupled = set()
    for coupling in couplings:
        first, second = (inductor.upper() for inductor in coupling.controller)
        where = lines[coupling.name.upper()]
        if kinds.get(first) != 'L' or kinds.get(second) != 'L' or first == second:
            raise ValueError(f'{where}: {coupling.name} must name two different inductors, got '
                             f'{coupling.controller[0]!r}, {coupling.controller[1]!r}')
        if frozenset((first, second)) in coupled:
            raise ValueError(f'{where}: {coupling.name} couples a pair of inductors coupled before')
        coupled.add(frozenset((first, second)))
    devices = [element.device for element in elements if element.kind == 'X']
    if len(set(devices)) != len(devices):
        raise ValueError(f'{label}: a feature is named by more than one X element')
    if not nodes:
        raise ValueError(f'{label}: every element connects ground to ground')
    return Netlist(tuple(nodes), tuple(elements), tuple(couplings))


@dataclass
class _Port:
    target: object
    column: np.ndarray
    voltage_scale: complex
    series: complex
    offset: complex


@dataclass
class CircuitState:
    """Transient state after the last accepted step: element voltages (n+ - n-) and currents by element name, time."""
    time: float = 0.0
    voltages: dict = field(default_factory=dict)
    currents: dict = field(default_factory=dict)


class FieldCircuit:
    """An external circuit held by a field physics (its `circuit` attribute): the MNA of the netlist with the field
    devices (X elements) as V = Z I + V0 of the field's Schur complement. Harmonic (solve_harmonic, the physics' omega)
    or backward-Euler transient (solve_transient, then commit() once the step is accepted)."""

    def __init__(self, netlist_text, label='external_circuit'):
        self.label = label
        self.netlist = parse_netlist(netlist_text, label)
        self._device_names = {element.device for element in self.netlist.devices}
        self._responses = None     # (n_unknowns, k) field solutions per port column, None after an operator change
        self.state = CircuitState()
        self.last = None            # {element name: (voltage, current)} of the last solve
        self.last_kind = ''         # 'stationary' | 'harmonic' | 'transient'
        self.history = []           # transient: (time, {element: current}) per committed step
        self._pending = None        # transient: (state, history row) of the last solve until commit()
        self.n_solves = 0

    @property
    def n_rows(self) -> int:
        """MNA unknowns (non-ground nodes + V, L and X branch currents)."""
        return self.netlist.n_unknowns

    @property
    def device_names(self) -> frozenset:
        return frozenset(self._device_names)

    def drives(self, target) -> bool:
        """Whether an X element names this coil / terminal (its .name is the feature name)."""
        return getattr(target, 'name', None) in self._device_names

    def operator_changed(self) -> None:
        """The field operator was rebuilt: the cached port responses are stale."""
        self._responses = None

    def reset(self) -> None:
        """Back to rest (a rerun from t = 0): transient state and history cleared."""
        self.state = CircuitState()
        self.history = []
        self.last = None
        self._pending = None

    # --- field coupling ---------------------------------------------------------
    def solve_stationary(self, physics, host, rhs) -> np.ndarray:
        """Field solution of a stationary (DC) solve with the circuit closed through the devices: the sources' DC
        values, inductors shorted, capacitors open (the physics' ports give its DC device relations)."""
        return self._coupled_solve(physics, host, rhs, lambda impedance, open_voltage, ports: self._solve_mna(
            'stationary', ports=ports, impedance=impedance, open_voltage=open_voltage))

    def solve_harmonic(self, physics, host, rhs) -> np.ndarray:
        """Field solution of the harmonic solve at physics.omega with the circuit closed through the devices."""
        omega = float(physics.omega)
        return self._coupled_solve(physics, host, rhs, lambda impedance, open_voltage, ports: self._solve_mna(
            'harmonic', omega=omega, ports=ports, impedance=impedance, open_voltage=open_voltage))

    def solve_transient(self, physics, host, rhs, time, dt) -> np.ndarray:
        """Field solution of one backward-Euler step to `time` (step dt) with the circuit closed, from the committed
        state; the result is pending until commit() (a Newton loop may solve the step again)."""
        if not (math.isfinite(dt) and dt > 0.0):
            raise ValueError(f'{self.label}: a transient circuit step needs a finite dt > 0, got {dt}')
        return self._coupled_solve(physics, host, rhs, lambda impedance, open_voltage, ports: self._solve_mna(
            'transient', time=float(time), dt=float(dt), ports=ports, impedance=impedance, open_voltage=open_voltage))

    def _ports(self, physics, host) -> list:
        """The physics' ports in netlist X order; ValueError when they do not match the X elements one to one."""
        given = {}
        for target, column, scale, series, offset in physics.circuit_ports(host):
            given[target.name] = _Port(target, np.asarray(column), complex(scale), complex(series), complex(offset))
        missing = sorted(self._device_names - set(given))
        extra = sorted(set(given) - self._device_names)
        if missing or extra:
            raise ValueError(f'{self.label}: X elements name {", ".join(missing) or "-"} but the physics has no '
                             f"circuit-driven feature of that name; circuit-driven features {', '.join(extra) or '-'} "
                             'are named by no X element')
        return [given[element.device] for element in self.netlist.devices]

    def _coupled_solve(self, physics, host, rhs, solve_mna) -> np.ndarray:
        ports = self._ports(physics, host)
        base = np.asarray(physics.circuit_solve(rhs))
        if not ports:
            solve_mna(np.zeros((0, 0), dtype=np.complex128), np.zeros(0, dtype=np.complex128), ports)
            return base
        if self._responses is None or self._responses.shape != (base.size, len(ports)):
            self._responses = np.stack([np.asarray(physics.circuit_solve(port.column)) for port in ports], axis=1)
        columns = np.stack([port.column for port in ports], axis=1)
        scales = np.array([port.voltage_scale for port in ports])
        impedance = scales[:, None] * (columns.T @ self._responses) + np.diag([port.series for port in ports])
        open_voltage = scales * (columns.T @ base) + np.array([port.offset for port in ports])
        currents = solve_mna(impedance, open_voltage, ports)
        for port, current in zip(ports, currents):
            port.target.circuit_current = complex(current)
        return base + self._responses @ currents

    # --- MNA ----------------------------------------------------------------------
    def _solve_mna(self, mode, omega=0.0, time=0.0, dt=None, ports=(), impedance=None, open_voltage=None):
        """Dense complex MNA solve (stationary: DC values, L shorted, C open; harmonic: phasors at omega; transient:
        backward Euler from self.state); returns the X branch currents in netlist order and records the element
        voltages / currents."""
        if mode not in ANALYSES:
            raise ValueError(f'{self.label}: unknown circuit analysis {mode!r}')
        netlist = self.netlist
        n_nodes = len(netlist.nodes)
        size = netlist.n_unknowns
        matrix = np.zeros((size, size), dtype=np.complex128)
        rhs = np.zeros(size, dtype=np.complex128)
        branch = {element.name: n_nodes + k for k, element in enumerate(netlist.branch_elements)}
        by_name = {name.upper(): row for name, row in branch.items()}   # F / H / K references, case-insensitive
        device_rows = [branch[element.name] for element in netlist.devices]
        transient = mode == 'transient'
        previous = self.state

        def stamp(row, column, value):
            if row >= 0 and column >= 0:
                matrix[row, column] += value

        def conductance(nodes, value):
            p, n = nodes
            stamp(p, p, value)
            stamp(n, n, value)
            stamp(p, n, -value)
            stamp(n, p, -value)

        def transconductance(nodes, control, value):   # current value (v(c+) - v(c-)) leaving p, entering n
            for row, sign in zip(nodes, (1.0, -1.0)):
                stamp(row, control[0], sign * value)
                stamp(row, control[1], -sign * value)

        def inject(nodes, current):   # current into node p, out of node n
            p, n = nodes
            if p >= 0:
                rhs[p] += current
            if n >= 0:
                rhs[n] -= current

        def branch_kcl(nodes, row):   # the branch current leaves p and enters n
            p, n = nodes
            stamp(p, row, 1.0)
            stamp(n, row, -1.0)
            stamp(row, p, 1.0)
            stamp(row, n, -1.0)

        for element in netlist.elements:
            kind, nodes = element.kind, element.nodes
            if kind == 'R':
                conductance(nodes, 1.0 / element.value)
            elif kind == 'C':
                if transient:
                    conductance(nodes, element.value / dt)
                    inject(nodes, element.value / dt * previous.voltages.get(element.name, 0.0))
                elif mode == 'harmonic':
                    conductance(nodes, 1j * omega * element.value)
            elif kind == 'L':
                row = branch[element.name]
                branch_kcl(nodes, row)
                if transient:
                    matrix[row, row] -= element.value / dt
                    rhs[row] -= element.value / dt * previous.currents.get(element.name, 0.0)
                elif mode == 'harmonic':
                    matrix[row, row] -= 1j * omega * element.value
            elif kind == 'V':
                row = branch[element.name]
                branch_kcl(nodes, row)
                rhs[row] = self._source_value(element, mode, time)
            elif kind == 'I':
                inject(nodes, -self._source_value(element, mode, time))   # from n+ through the source to n-
            elif kind == 'E':
                row = branch[element.name]
                branch_kcl(nodes, row)
                stamp(row, element.control[0], -element.value)
                stamp(row, element.control[1], element.value)
            elif kind == 'G':
                transconductance(nodes, element.control, element.value)
            elif kind == 'H':
                row = branch[element.name]
                branch_kcl(nodes, row)
                matrix[row, by_name[element.controller[0].upper()]] -= element.value
            elif kind == 'F':
                controller = by_name[element.controller[0].upper()]
                stamp(nodes[0], controller, element.value)
                stamp(nodes[1], controller, -element.value)
            else:
                branch_kcl(nodes, branch[element.name])
        if mode != 'stationary':   # K: v_a gains M dI_b / dt and v_b M dI_a / dt (nothing at DC)
            inductors = {element.name.upper(): element for element in netlist.elements if element.kind == 'L'}
            for coupling in netlist.couplings:
                first, second = (name.upper() for name in coupling.controller)
                mutual = coupling.value * math.sqrt(inductors[first].value * inductors[second].value)
                for row, other in ((by_name[first], inductors[second]), (by_name[second], inductors[first])):
                    if transient:
                        matrix[row, branch[other.name]] -= mutual / dt
                        rhs[row] -= mutual / dt * previous.currents.get(other.name, 0.0)
                    else:
                        matrix[row, branch[other.name]] -= 1j * omega * mutual
        if device_rows:
            rows = np.asarray(device_rows)
            matrix[np.ix_(rows, rows)] -= impedance
            rhs[rows] += open_voltage
        try:
            solution = np.linalg.solve(matrix, rhs)
        except np.linalg.LinAlgError as exc:
            raise ValueError(f'{self.label}: the circuit equations are singular (a floating node, a loop of voltage '
                             'sources / inductors at DC, or a cut set of current sources / capacitors): '
                             f'{exc}') from exc
        if not np.all(np.isfinite(solution)):
            raise ValueError(f'{self.label}: the circuit solve gave non-finite values')
        self._record(mode, solution, branch, omega, time, dt)
        return solution[rows] if device_rows else np.zeros(0, dtype=np.complex128)

    @staticmethod
    def _source_value(element, mode, time) -> complex:
        """V / I source value of an analysis: DC, the AC phasor, or the transient waveform at `time`."""
        if mode == 'transient':
            return element.source.at(time)
        return element.source.dc if mode == 'stationary' else element.source.ac

    def _record(self, mode, solution, branch, omega, time, dt):
        """Element voltages / currents of a solve; transient: the new state and a history row."""
        def node_voltage(index):
            return solution[index] if index >= 0 else 0.0

        transient = mode == 'transient'
        previous = self.state
        by_name = {name.upper(): row for name, row in branch.items()}
        last = {}
        for element in self.netlist.elements:
            voltage = complex(node_voltage(element.nodes[0]) - node_voltage(element.nodes[1]))
            if element.kind == 'R':
                current = voltage / element.value
            elif element.kind == 'C':
                current = (element.value / dt * (voltage - previous.voltages.get(element.name, 0.0)) if transient
                           else 1j * omega * element.value * voltage if mode == 'harmonic' else 0j)
            elif element.kind == 'I':
                current = complex(self._source_value(element, mode, time))
            elif element.kind == 'G':
                control = element.control
                current = element.value * complex(node_voltage(control[0]) - node_voltage(control[1]))
            elif element.kind == 'F':
                current = element.value * complex(solution[by_name[element.controller[0].upper()]])
            else:
                current = complex(solution[branch[element.name]])
            last[element.name] = (voltage, complex(current))
        self.last = last
        self.last_kind = mode
        self.n_solves += 1
        if transient:   # pending until commit(): a Newton loop solves one step several times
            self._pending = (CircuitState(time, {name: values[0].real for name, values in last.items()},
                                          {name: values[1].real for name, values in last.items()}),
                             (time, {name: values[1].real for name, values in last.items()}))

    def commit(self) -> None:
        """Accept the last transient solve as the step: its element voltages / currents become the state the next
        step starts from (capacitor voltages, inductor currents) and a history row."""
        if self._pending is None:
            raise RuntimeError(f'{self.label}: commit() without a transient solve')
        self.state, row = self._pending
        self.history.append(row)
        self._pending = None

    # --- results ------------------------------------------------------------------
    def result_table(self) -> dict:
        """'table' result of the last solve: one row per element [element, kind, voltage re / im, current re / im]
        (transient: real values, plus 'times' and per element 'current_<name>' series)."""
        if self.last is None:
            raise RuntimeError(f'{self.label}: no circuit solve yet')
        rows = [[element.name, ELEMENT_KINDS[element.kind], *self._parts(self.last[element.name])]
                for element in self.netlist.elements]
        result = {'kind': 'table', 'columns': list(RESULT_COLUMNS), 'units': list(RESULT_UNITS), 'rows': rows,
                  'analysis': self.last_kind}
        if self.last_kind == 'transient' and self.history:
            result['times'] = [time for time, _ in self.history]
            for element in self.netlist.elements:
                result[f'current_{element.name}'] = [currents[element.name] for _, currents in self.history]
        return result

    @staticmethod
    def _parts(values):
        voltage, current = values
        return [voltage.real, voltage.imag, current.real, current.imag]
