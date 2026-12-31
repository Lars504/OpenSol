"""Check of a circuit: every problem at once, each with the place an editor marks, and the resolved circuit the two
analyses run on.

Paths of the issues (model.schema.Issue):
    ('parameters', name)                a parameter of the circuit
    ('instances', name)                 a component as a whole;  ('instances', name, parameter)  one of its values, or
                                        its 'chip_position'; a thermal resistance is reported at its first component
    ('connections', index)              a connection, by its place in the list
    ('external_ports', name)            an external port
    ('analysis',)                       the circuit as a whole for the chosen analysis
    ('analysis', group, setting)        a setting; group: 'common', 'spectrum', 'link'
Only the chosen analysis is judged, and the 'variation' of a file only when it is run (variation, which adds paths). An
'error' stops the run; a 'warning' says what the result leaves out."""
import math
from dataclasses import dataclass, field, replace

from ..core.constants import C0
from ..core.memory_shortage import NotEnoughMemoryError, worst_shortage
from ..core.model_check import ERROR, ModelCheck
from ..core.picklable_error import PicklableError
from ..model.expressions import evaluate_parameters, is_identifier
from ..model.schema import Issue, check_value, fill_defaults, node_label, param_visible, resolve_values
from .components import COMPONENT_TYPES, ELECTRICAL, OPTICAL, SETTINGS, PortInfo
from .document import ANALYSES, LINK, SPECTRUM, CircuitSpec
from .feedback import check_band
from .parts import BuildContext, ResonantModulator, read_table
from .temperature import check_resistances, operate

OVERRIDE = ("To run it anyway with a warning set 'Doubtful settings' of the analysis to 'warning' "
            '(analysis.common.model_check)')
_CHECKED_BAND = 2.0                      # symbol rates to each side where tabulated data must be resolved
_ONE_RESONANCE = 0.25                    # largest symbol rate over the spacing of a driven ring's resonances
_LARGEST_BAND = 0.25                     # of the carrier: half width of the simulated spectrum


class CircuitError(PicklableError, ValueError):
    """A circuit that cannot run. issues: every problem found, errors and warnings."""

    def __init__(self, issues):
        self.issues = list(issues)
        super().__init__('\n'.join(f'{node_label(issue.path)}: {issue.message}' for issue in self.issues
                                   if issue.level == 'error'))


class CircuitMemoryError(NotEnoughMemoryError, CircuitError):
    """CircuitError of a circuit whose only problem is that it does not fit the memory free at that moment."""

    def __init__(self, issues):
        CircuitError.__init__(self, issues)
        self.shortage = worst_shortage(issue.memory for issue in self.issues if issue.level == 'error')


def issue_dict(issue) -> dict:
    """{'level', 'path': [..], 'place': readable path, 'message'}."""
    return {'level': issue.level, 'path': list(issue.path), 'place': node_label(issue.path), 'message': issue.message}


@dataclass(eq=False)
class CheckedCircuit:
    """A circuit with everything resolved that has no error. Ports are (instance, port)."""
    circuit: CircuitSpec
    analysis: str
    issues: list = field(default_factory=list)
    parameters: dict = field(default_factory=dict)       # {name: number}
    settings: dict = field(default_factory=dict)         # common and those of the analysis, {name: value}
    values: dict = field(default_factory=dict)           # {instance: {param: value}}, as given
    resistances: dict = field(default_factory=dict)      # {(instance, instance): K/W}, a pair once
    operating: dict = field(default_factory=dict)        # values at the temperature of each instance: what is built
    temperature: object = None                           # temperature.TemperatureReport
    ports: dict = field(default_factory=dict)            # {instance: {port: PortInfo}}; none for an unknown port list
    parts: dict = field(default_factory=dict)            # {instance: parts.Part}
    connections: list = field(default_factory=list)      # optical, [(port, port)] in file order
    connection_index: list = field(default_factory=list)     # place in circuit.connections of each
    drives: dict = field(default_factory=dict)           # {modulator: pattern instance}
    external: dict = field(default_factory=dict)         # {external port name: port}
    loose: list = field(default_factory=list)            # optical ports that lead nowhere

    def add(self, level, path, message, memory=None):
        self.issues.append(Issue(level, path, message, memory=memory))

    @property
    def errors(self) -> list:
        return [issue for issue in self.issues if issue.level == 'error']

    def raise_errors(self):
        """CircuitError with all issues if one is an error (CircuitMemoryError: too little memory is the only one)."""
        if self.errors:
            memory_only = worst_shortage(issue.memory for issue in self.errors) is not None
            raise (CircuitMemoryError if memory_only else CircuitError)(self.issues)

    def model_check(self, path) -> ModelCheck:
        """The circuit's policy for doubtful models, reporting at `path`."""
        return ModelCheck(self.settings.get('model_check', ERROR), lambda text: self.add('warning', path, text),
                          override=OVERRIDE)

    @property
    def frequency(self) -> float:
        """Reference frequency of the light [Hz]."""
        return C0 / self.settings['wavelength']

    def of_kind(self, kind) -> dict:
        """{instance: its light, pattern, detector or modulator}, by the name of the field of Part."""
        return {name: getattr(part, kind) for name, part in self.parts.items() if getattr(part, kind) is not None}

    @property
    def reacting_lasers(self) -> dict:
        """{laser: its parts.LightSource} of those that returning light acts on."""
        return {name: light for name, light in self.of_kind('light').items() if light.dynamics is not None}


def check_circuit(circuit, analysis=None) -> CheckedCircuit:
    """Every problem of a CircuitSpec for an analysis (default: its own choice); never raises for wrong content."""
    analysis = circuit.analysis.type if analysis is None else analysis
    checked = CheckedCircuit(circuit, analysis)
    if analysis not in ANALYSES:
        checked.add('error', ('analysis',), f"unknown analysis {analysis!r}: 'spectrum' or 'link'")
    _check_parameters(checked)
    _check_settings(checked)
    _check_instances(checked)
    _check_connections(checked)
    _check_external_ports(checked)
    check_resistances(checked)
    if not checked.errors:                    # these need every value
        operate(checked)
    if not checked.errors:
        _build(checked)
    if not checked.errors:
        (_check_spectrum if analysis == SPECTRUM else _check_link)(checked)
    return checked


# ---- values ----
def _check_parameters(checked):
    failures = {}
    checked.parameters = evaluate_parameters(checked.circuit.parameters, failures)
    for name, message in failures.items():
        checked.add('error', ('parameters', name), message)


def _resolved(checked, params, raw, path):
    """Values of params from the raw dict, or None with an issue at path + (name,) for each wrong one."""
    names, good = {param.name for param in params}, True
    for name in raw:
        if name not in names:
            checked.add('error', path + (name,), f'unknown setting; there are {", ".join(sorted(names)) or "none"}')
            good = False
    filled = fill_defaults(params, raw)
    for param in params:
        if not param_visible(param, filled):
            continue
        problem = check_value(param, filled[param.name], checked.parameters)
        if problem is not None:
            checked.add('error', path + (param.name,), problem)
            good = False
    return resolve_values(params, raw, checked.parameters) if good else None


def _check_settings(checked):
    spec = checked.circuit.analysis
    for group in ('common', checked.analysis):
        if group in SETTINGS:
            checked.settings.update(_resolved(checked, SETTINGS[group], getattr(spec, group),
                                              ('analysis', group)) or {})


def _check_instances(checked):
    seen = set()
    for item in checked.circuit.instances:
        path = ('instances', item.name)
        if not is_identifier(item.name):
            checked.add('error', path, 'a name is letters, digits and _, not starting with a digit')
        if item.name in seen:
            checked.add('error', path, 'two components have this name')
            continue
        seen.add(item.name)
        entry = COMPONENT_TYPES.get(item.type)
        if entry is None:
            checked.add('error', path, f'unknown component type {item.type!r}; there are {", ".join(COMPONENT_TYPES)}')
            continue
        values = _resolved(checked, entry.params, item.parameters, path)
        if values is not None:
            checked.values[item.name] = values
        if not entry.ports_from_file:
            checked.ports[item.name] = {port.name: port for port in entry.ports}
        elif values is not None:
            try:
                checked.ports[item.name] = _file_ports(values, checked.circuit.source_folder)
            except (ValueError, OSError) as error:
                checked.add('error', path + ('file',), _file_message(error))
    kinds = {item.name: item.type for item in checked.circuit.instances}
    for item in checked.circuit.instances:
        for param, kind in getattr(COMPONENT_TYPES.get(item.type), 'instance_params', ()):
            name = checked.values.get(item.name, {}).get(param)
            if name is not None and kinds.get(name) != kind:
                checked.add('error', ('instances', item.name, param), f'{name!r} is no {kind} of this circuit')


def _file_message(error) -> str:
    if isinstance(error, FileNotFoundError):
        return f'file not found: {error.filename}'
    return str(error)


def _file_ports(values, folder) -> dict:
    """The first half of the file's ports on the left, the others on the right."""
    sp = read_table(values['file'], folder, values['opposite_sign'])
    half = (sp.n_ports + 1) // 2
    return {name: PortInfo(name, name, 'left' if index < half else 'right') for index, name in enumerate(sp.ports)}


# ---- wiring ----
def _port(checked, reference):
    """((instance, port), PortInfo or None for an instance without a port list, message or None)."""
    instance, dot, port = str(reference).partition('.')
    if not dot or not port:
        return None, None, f"{reference!r} is no port: write '<component>.<port>'"
    if not any(item.name == instance for item in checked.circuit.instances):
        return None, None, f'there is no component {instance!r}'
    ports = checked.ports.get(instance)
    if ports is None:                                      # reported at the instance
        return (instance, port), None, None
    if port not in ports:
        return None, None, f'{instance!r} has no port {port!r}; it has {", ".join(ports)}'
    return (instance, port), ports[port], None


def _check_connections(checked):
    used = {}                                              # port -> index of its connection; outputs may repeat
    for index, connection in enumerate(checked.circuit.connections):
        path, ends, infos = ('connections', index), [], []
        for reference in (connection.first, connection.second):
            port, info, message = _port(checked, reference)
            if message is not None:
                checked.add('error', path, message)
            elif port in used and getattr(info, 'direction', '') != 'output':
                checked.add('error', path, f'{reference} is already connected (connection {used[port] + 1}); to split '
                                           'light use a splitter')
            else:
                ends.append(port)
                infos.append(info)
        if len(ends) < 2:
            continue
        if ends[0] == ends[1]:
            checked.add('error', path, 'a port cannot be connected to itself')
            continue
        used.update({port: index for port in ends})
        if None in infos:
            continue
        kinds = {info.kind for info in infos}
        if kinds == {OPTICAL}:
            checked.connections.append(tuple(ends))
            checked.connection_index.append(index)
        elif kinds == {ELECTRICAL} and {info.direction for info in infos} == {'output', 'input'}:
            source, driven = ends if infos[0].direction == 'output' else ends[::-1]
            checked.drives[driven[0]] = source[0]
        else:
            checked.add('error', path, 'an optical port connects to an optical one, a voltage output to a voltage '
                                       'input')
    checked.external = {}
    joined = {port for pair in checked.connections for port in pair}
    exposed = {tuple(item.port.partition('.')[::2]) for item in checked.circuit.external_ports}
    for name, ports in checked.ports.items():
        for port, info in ports.items():
            if info.kind == OPTICAL and (name, port) not in joined and (name, port) not in exposed:
                checked.loose.append((name, port))
                checked.add('warning', ('instances', name),
                            f'port {port!r} is not connected: light that leaves there is lost (an End says so too)')


def _check_external_ports(checked):
    joined = {port for pair in checked.connections for port in pair}
    instances = {item.name for item in checked.circuit.instances}
    taken = {}
    for item in checked.circuit.external_ports:
        path = ('external_ports', item.name)
        port, info, message = _port(checked, item.port)
        if not item.name.strip():
            message = 'needs a name'
        elif item.name in checked.external:
            message = 'two external ports have this name'
        elif item.name in instances:
            message = 'a component has this name'
        elif message is None and info is not None and info.kind != OPTICAL:
            message = f'{item.port} carries a voltage, not light'
        elif message is None and port in joined:
            message = f'{item.port} is already connected inside the circuit'
        elif message is None and port in taken:
            message = f'{item.port} is already the external port {taken[port]!r}'
        if message is not None:
            checked.add('error', path, message)
            continue
        checked.external[item.name] = port
        taken[port] = item.name


# ---- models ----
def _build(checked):
    settings = checked.settings
    band = math.inf
    if checked.analysis == LINK:
        offsets = [abs(checked.operating[item.name]['frequency_offset']) for item in checked.circuit.instances
                   if item.type == 'laser']
        band = _CHECKED_BAND * settings['symbol_rate'] + max(offsets, default=0.0)
    for item in checked.circuit.instances:
        path = ('instances', item.name)
        context = BuildContext(checked.frequency, checked.circuit.source_folder, band, checked.model_check(path))
        try:
            checked.parts[item.name] = COMPONENT_TYPES[item.type].build(checked.operating[item.name], context)
        except (ValueError, OSError) as error:
            checked.add('error', path, _file_message(error))


def _check_spectrum(checked):
    if checked.settings['start'] >= checked.settings['stop'] and checked.settings['points'] > 1:
        checked.add('error', ('analysis', SPECTRUM, 'stop'), 'must lie above the start')
    if not (checked.external or checked.of_kind('light') or checked.of_kind('detector')):
        checked.add('error', ('analysis',), 'the spectrum needs a port: add an external port, a laser or a receiver')


def _check_link(checked):
    settings, lasers = checked.settings, checked.of_kind('light')
    patterns, detectors = checked.of_kind('pattern'), checked.of_kind('detector')
    if not lasers:
        checked.add('error', ('analysis',), 'the data link needs a laser')
    if not (detectors or checked.external):
        checked.add('warning', ('analysis',), 'nothing is read out: add a receiver or an external port')
    half_band = 0.5 * settings['symbol_rate'] * settings['samples_per_symbol']
    if half_band > _LARGEST_BAND * checked.frequency:
        checked.add('error', ('analysis', LINK, 'symbol_rate'), 'the simulated spectrum reaches '
                    f'{half_band:.3g} Hz from the light frequency {checked.frequency:.3g} Hz: lower the rate or the '
                    'samples per symbol')
    for name, light in lasers.items():
        if abs(light.frequency_offset) > 0.5 * half_band:
            checked.add('error', ('instances', name, 'frequency_offset'),
                        f'must stay within +-{0.5 * half_band:.4g} Hz, half of the simulated spectrum: more samples '
                        'per symbol widen it')
        if light.linewidth > 0.0 and settings['skip'] == 0:
            checked.add('warning', ('analysis', LINK, 'skip'),
                        f'the phase noise of {name!r} does not repeat with the pattern: skip a few symbols, or the '
                        'jump at the end of the record counts as signal')
    check_band(checked, 0.5 / half_band)
    if 2 * settings['skip'] > 2 ** settings['pattern_order'] - 1 - 16:
        checked.add('error', ('analysis', LINK, 'skip'), 'leaves fewer than 16 symbols of the pattern')
    for name, modulator in checked.of_kind('modulator').items():
        if name not in checked.drives:
            checked.add('info', ('instances', name), 'no drive: it stays at its bias')
        elif isinstance(modulator, ResonantModulator):
            spacing = modulator.ring.free_spectral_range
            if settings['symbol_rate'] > _ONE_RESONANCE * spacing:
                checked.add('warning', ('instances', name, 'length'),
                            f'the other resonances of the ring, {spacing:.3g} Hz apart, are not in its model while it '
                            'is driven, and this signal reaches them')
    in_use = set(checked.drives.values())
    for name in patterns:
        if name not in in_use:
            checked.add('warning', ('instances', name), 'drives nothing')
    for name in detectors:
        chosen = checked.values[name]['pattern']
        if chosen is None and len(in_use) > 1:
            checked.add('error', ('instances', name, 'pattern'),
                        f'the circuit has several patterns: choose one of {", ".join(sorted(in_use))}')
        elif chosen is not None and chosen not in in_use:
            checked.add('error', ('instances', name, 'pattern'), f'{chosen!r} drives no modulator')


def evaluated(checked, components, frequency) -> dict:
    """{instance: Component} holding the S matrices of `components` at the ascending frequency (f,), the only one they
    are asked for after this; CircuitError naming every instance that refuses."""
    result = {}
    for name, component in components.items():
        try:
            s = component.s(frequency)
        except ValueError as error:
            checked.add('error', ('instances', name), str(error))
            continue
        result[name] = replace(component, evaluate=lambda _, s=s: s)
    checked.raise_errors()
    return result
