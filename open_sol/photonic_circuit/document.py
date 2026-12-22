"""Saved photonic circuit: the CircuitSpec dataclasses (instances with parameters and canvas positions, connections,
external ports, analysis settings) and their versioned JSON file.

Reading refuses a file whose structure is wrong (ValueError with the place). A file that is well formed but does not
describe a working circuit (an unknown component type, a loose port, a value out of range) loads, so that an editor can
show it: validation.check lists what is wrong and where.

Values are JSON values; a number may also be an expression text of the circuit's parameters (model.expressions, the
evaluator of the model files: no code runs). Port references are '<instance>.<port>'."""
import copy
import json
import os
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path

from ..model.spec import ParameterSpec

FORMAT = 'open_sol.photonic_circuit'
VERSION = 1
SPECTRUM, LINK = 'spectrum', 'link'
ANALYSES = (SPECTRUM, LINK)


@dataclass
class InstanceSpec:
    """One component on the canvas. parameters holds only what differs from the defaults of its type; x, y is its
    position in canvas units, y downwards."""
    name: str
    type: str
    parameters: dict = field(default_factory=dict)
    x: float = 0.0
    y: float = 0.0


@dataclass
class ConnectionSpec:
    """Two joined ports, '<instance>.<port>' each; the order means nothing."""
    first: str
    second: str


@dataclass
class ExternalPortSpec:
    """A port of the whole circuit: a row and a column of the spectrum's S matrix, an output in the link."""
    name: str
    port: str
    x: float = 0.0
    y: float = 0.0


@dataclass
class AnalysisSpec:
    """Which analysis runs, and the settings of both (parameter tables: components.COMMON_SETTINGS, SPECTRUM_SETTINGS,
    LINK_SETTINGS); each dict holds only what differs from the defaults."""
    type: str = SPECTRUM
    common: dict = field(default_factory=dict)
    spectrum: dict = field(default_factory=dict)
    link: dict = field(default_factory=dict)


@dataclass
class CircuitSpec:
    """A photonic circuit. source_folder (not saved): the circuit file's folder, where relative file names start."""
    title: str = ''
    description: str = ''
    parameters: list = field(default_factory=list)          # ParameterSpec
    instances: list = field(default_factory=list)           # InstanceSpec
    connections: list = field(default_factory=list)         # ConnectionSpec
    external_ports: list = field(default_factory=list)      # ExternalPortSpec
    analysis: AnalysisSpec = field(default_factory=AnalysisSpec)

    source_folder = ''                                      # no annotation: neither a field nor saved

    def copy(self) -> 'CircuitSpec':
        return copy.deepcopy(self)

    def instance(self, name) -> InstanceSpec:
        """KeyError without one of that name."""
        for item in self.instances:
            if item.name == name:
                return item
        raise KeyError(f'no instance {name!r}; instances: {", ".join(item.name for item in self.instances) or "none"}')

    def free_name(self, stem) -> str:
        """`stem` with the lowest number from 1 that no instance has: 'laser_1'."""
        taken, number = {item.name for item in self.instances}, 1
        while f'{stem}_{number}' in taken:
            number += 1
        return f'{stem}_{number}'

    def rename_instance(self, old, new):
        """Rename an instance and every connection, external port and parameter (a receiver's pattern) that names it."""
        from .components import COMPONENT_TYPES
        item = self.instance(old)
        if old != new and any(other.name == new for other in self.instances):
            raise ValueError(f'the name {new!r} is taken')
        item.name = new

        def renamed(reference):
            instance, dot, port = reference.partition('.')
            return f'{new}{dot}{port}' if instance == old else reference

        for connection in self.connections:
            connection.first, connection.second = renamed(connection.first), renamed(connection.second)
        for port in self.external_ports:
            port.port = renamed(port.port)
        for other in self.instances:
            for name, _ in getattr(COMPONENT_TYPES.get(other.type), 'instance_params', ()):
                if other.parameters.get(name) == old:
                    other.parameters[name] = new

    def remove_instance(self, name):
        """Delete an instance with its connections and external ports."""
        self.instances.remove(self.instance(name))
        self.connections = [item for item in self.connections
                            if name not in (item.first.partition('.')[0], item.second.partition('.')[0])]
        self.external_ports = [item for item in self.external_ports if item.port.partition('.')[0] != name]

    def to_dict(self) -> dict:
        """The JSON object of the file."""
        return {'format': FORMAT, 'version': VERSION, **_plain(self)}

    @classmethod
    def from_dict(cls, data) -> 'CircuitSpec':
        """ValueError naming the place for a wrong structure, another format or a newer version."""
        if not isinstance(data, dict) or data.get('format') != FORMAT:
            raise ValueError(f"not a photonic circuit: 'format' must be {FORMAT!r}")
        version = data.get('version')
        if isinstance(version, bool) or not isinstance(version, int) or not 1 <= version <= VERSION:
            raise ValueError(f'circuit file version {version!r}: this program reads versions 1 to {VERSION}')
        return _read(cls, {key: value for key, value in data.items() if key not in ('format', 'version')}, 'circuit')


def _plain(value):
    if isinstance(value, list):
        return [_plain(item) for item in value]
    if hasattr(value, '__dataclass_fields__'):
        return {item.name: _plain(getattr(value, item.name)) for item in fields(value)}
    return copy.deepcopy(value)


_ITEMS = {'parameters': ParameterSpec, 'instances': InstanceSpec, 'connections': ConnectionSpec,
          'external_ports': ExternalPortSpec}                                # lists of CircuitSpec


def _read(cls, data, where):
    """Dataclass cls from a JSON object; ValueError naming the place for unknown or missing keys and wrong types."""
    if not isinstance(data, dict):
        raise ValueError(f'{where}: expected an object, got {type(data).__name__}')
    known = {item.name: item for item in fields(cls)}
    unknown = sorted(set(data).difference(known))
    missing = [name for name, item in known.items()
               if name not in data and item.default is MISSING and item.default_factory is MISSING]
    if unknown or missing:
        raise ValueError(f'{where}: ' + '; '.join(
            ([f'unknown keys {", ".join(unknown)} (allowed: {", ".join(known)})'] if unknown else [])
            + ([f'missing keys {", ".join(missing)}'] if missing else [])))
    values = {}
    for name, value in data.items():
        place, expected = f'{where}.{name}', known[name].type
        if cls is CircuitSpec and name in _ITEMS:
            if not isinstance(value, list):
                raise ValueError(f'{place}: expected a list, got {type(value).__name__}')
            value = [_read(_ITEMS[name], item, f'{place}[{index}]') for index, item in enumerate(value)]
        elif expected is AnalysisSpec:
            value = _read(AnalysisSpec, value, place)
        elif expected is float:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f'{place}: expected a number, got {value!r}')
            value = float(value)
        elif expected in (str, dict):
            if not isinstance(value, expected):
                raise ValueError(f'{place}: expected {"text" if expected is str else "an object"}, got {value!r}')
            value = copy.deepcopy(value)
        elif isinstance(value, bool) or not isinstance(value, (int, float, str)):    # ParameterSpec.expression
            raise ValueError(f'{place}: expected a number or an expression, got {value!r}')
        values[name] = value
    return cls(**values)


# ---- files ----
def load_circuit(path) -> CircuitSpec:
    """CircuitSpec of a circuit file; ValueError naming the file for wrong content, OSError when it cannot be read."""
    path = Path(path)
    try:
        circuit = CircuitSpec.from_dict(json.loads(path.read_text(encoding='utf-8-sig')))
    except ValueError as error:          # also JSONDecodeError, UnicodeDecodeError
        raise ValueError(f'{path}: {error}') from error
    circuit.source_folder = str(path.resolve().parent)
    return circuit


def save_circuit(circuit, path):
    """Write the circuit as JSON; the file is replaced only once the whole text is written. File names inside stay as
    they are: a circuit saved into another folder needs its S-parameter files there too. Returns the Path."""
    path = Path(path)
    try:
        text = json.dumps(circuit.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    except (TypeError, ValueError) as error:
        raise ValueError(f'cannot save the circuit to {path}: {error}') from error
    partial = path.with_name(path.name + '.partial')
    try:
        partial.write_text(text, encoding='utf-8', newline='\n')
        os.replace(partial, path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return path


def as_circuit(circuit) -> CircuitSpec:
    """Own CircuitSpec of a CircuitSpec (copied), a dict of the file format or a file path."""
    if isinstance(circuit, CircuitSpec):
        return circuit.copy()
    if isinstance(circuit, dict):
        return CircuitSpec.from_dict(circuit)
    if isinstance(circuit, (str, os.PathLike)):
        return load_circuit(circuit)
    raise TypeError(f'a circuit is a CircuitSpec, a dict or a file path, got {type(circuit).__name__}')
