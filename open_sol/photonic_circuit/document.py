"""Saved photonic circuit: the CircuitSpec dataclasses (instances with parameters and canvas positions, connections,
external ports, analysis settings, thermal resistances, variation) and their versioned JSON file.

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

from ..model.spec import CIRCUIT_FORMAT as FORMAT
from ..model.spec import CornerSpec, ParameterSpec

VERSION = 1
SPECTRUM, LINK = 'spectrum', 'link'
ANALYSES = (SPECTRUM, LINK)


@dataclass
class InstanceSpec:
    """One component on the canvas. parameters holds only what differs from the defaults of its type; x, y is its
    position in canvas units, y downwards. chip_position: [x, y] on the chip [m], numbers or expressions; read by the
    spatially correlated part of a variation (VariedValueSpec.spatial_spread) and by the heat between parts through the
    substrate (setting thermal_crosstalk)."""
    name: str
    type: str
    parameters: dict = field(default_factory=dict)
    x: float = 0.0
    y: float = 0.0
    chip_position: list | None = None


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
class ThermalResistanceSpec:
    """Heat between two components: 1 W of heat in one warms the other by `resistance` [K/W], number or expression, and
    the other way round (heat conduction is reciprocal), so one entry serves both; a pair listed in both orders, as a
    simulation of every heater gives it, is averaged. It replaces what the substrate gives (temperature). The rise of a
    component by its own heat is its value thermal_resistance."""
    first: str
    second: str
    resistance: float | int | str


@dataclass
class ThermalPinsSpec:
    """Pins of a thermal network that belong to a component: `temperature`, the region whose temperature it has (the
    core of the guide), and `heat`, the one its heat enters (the heater), None for a component without heat of its
    own."""
    component: str
    temperature: str
    heat: str | None = None


@dataclass
class ThermalNetworkSpec:
    """Thermal resistances from a heat model: `file` is the SPICE subcircuit its monitors thermal_resistance_matrix and
    thermal_impedance write (1 A = 1 W, 1 V = 1 K, last pin ref: the chip). It gives the value thermal_resistance of the
    components with a heat pin and the resistances between all components listed (temperature.read_network)."""
    file: str
    parts: list = field(default_factory=list)               # ThermalPinsSpec


@dataclass
class AnalysisSpec:
    """Which analysis runs, and the settings of both (parameter tables: components.COMMON_SETTINGS, SPECTRUM_SETTINGS,
    LINK_SETTINGS); each dict holds only what differs from the defaults."""
    type: str = SPECTRUM
    common: dict = field(default_factory=dict)
    spectrum: dict = field(default_factory=dict)
    link: dict = field(default_factory=dict)


@dataclass
class VariedValueSpec:
    """A value that differs from run to run: a parameter of the circuit, or '<component>.<value>', one value of one
    component. Its nominal value is the one in the circuit; the spreads are standard deviations in its unit, or, with
    relative, fractions of the nominal value.

    A parameter of the circuit usually is a process quantity (a width, a thickness, an index change), and component
    values follow from it by expressions: 'effective_index': '2.35 + 1.8e6*dw'. In component i it is
        nominal + shared + field(x_i, y_i) + local_i,
    shared: the same in every component of a chip (wafer to wafer and chip to chip), standard deviation `spread`;
    field: smooth over the chip, standard deviation spatial_spread, correlated over correlation_length between the
    chip_positions (VariationSpec.correlation); local_i: independent from component to component, local_spread.
    Circuits that interfere depend on differences: the arms of an interferometer that are varied alike keep their phase
    difference, so a study with `spread` alone misses most of its error and one with local_spread alone exaggerates it.

    distribution, lower, upper: of the shared part, as in a parameter study of a model (model.sampling); one other than
    'normal' stands alone. One value of one component takes `spread` only, and so does a parameter in the expression of
    the chip temperature.

    values: numbers or expressions, for the methods 'grid' and 'list', which use no spread."""
    name: str
    spread: float | int | str = 0.0
    spatial_spread: float | int | str = 0.0
    correlation_length: float | int | str | None = None    # [m]
    local_spread: float | int | str = 0.0
    relative: bool = False
    distribution: str = 'normal'                   # model.sampling.DISTRIBUTIONS
    lower: float | int | str | None = None         # truncated_normal: cut, a value or 'k sigma'
    upper: float | int | str | None = None
    values: list | None = None                     # methods 'grid' and 'list'


@dataclass
class MeasureSpec:
    """A number read from every run (types: measures.MEASURES) and the limits a good chip keeps, None for none.
    Spectrum: output, source are ports of the spectrum (external ports, lasers, receivers); link: output is the receiver
    or the laser."""
    name: str
    type: str
    output: str = ''
    source: str = ''
    wavelength: float | int | str | None = None    # [m], 'transmission'; None: the wavelength of the analysis
    start: float | int | str | None = None         # [m], the part of the spectrum that is searched; None: all of it
    stop: float | int | str | None = None
    lower: float | int | str | None = None
    upper: float | int | str | None = None


@dataclass
class VariationSpec:
    """Runs of the analysis over random chips ('monte_carlo', 'latin_hypercube'), 'corners', every combination of listed
    values ('grid') or one run per row of them ('list') (photonic_circuit.variation). A corner sets the shared part of
    parameters, values or 'k sigma' of their whole spread; the others stay nominal. correlation: of the fields at
    distance d, 'gaussian' exp(-d^2 / (2 l^2)) or 'exponential' exp(-d / l). Entries another method or analysis uses are
    kept, unused."""
    method: str = 'monte_carlo'
    samples: int = 1000
    seed: int = 0
    parameters: list = field(default_factory=list)         # VariedValueSpec
    measures: list = field(default_factory=list)           # MeasureSpec
    correlation: str = 'gaussian'
    corners: list = field(default_factory=list)            # model.spec.CornerSpec
    corner_sigma: float | int | None = None                # also every combination of +-k sigma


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
    thermal_resistances: list | None = None                 # ThermalResistanceSpec
    thermal_network: ThermalNetworkSpec | None = None
    variation: VariationSpec | None = None                  # used by run_variation only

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
        """Rename an instance and every connection, external port, parameter (a receiver's pattern), thermal resistance,
        thermal pin and entry of the variation that names it."""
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
        for heat in self.thermal_resistances or ():
            heat.first, heat.second = (new if name == old else name for name in (heat.first, heat.second))
        for pins in self.thermal_network.parts if self.thermal_network is not None else ():
            pins.component = new if pins.component == old else pins.component
        if self.variation is not None:
            for varied in self.variation.parameters:
                varied.name = renamed(varied.name) if '.' in varied.name else varied.name
            for corner in self.variation.corners:
                corner.values = {renamed(key) if '.' in key else key: value for key, value in corner.values.items()}
            for measure in self.variation.measures:
                for end in ('output', 'source'):
                    if getattr(measure, end) == old:
                        setattr(measure, end, new)

    def remove_instance(self, name):
        """Delete an instance with its connections, external ports, thermal resistances and pins, and varied values."""
        self.instances.remove(self.instance(name))
        self.connections = [item for item in self.connections
                            if name not in (item.first.partition('.')[0], item.second.partition('.')[0])]
        self.external_ports = [item for item in self.external_ports if item.port.partition('.')[0] != name]
        if self.thermal_resistances is not None:
            self.thermal_resistances = [item for item in self.thermal_resistances
                                        if name not in (item.first, item.second)]
        if self.thermal_network is not None:
            self.thermal_network.parts = [item for item in self.thermal_network.parts if item.component != name]
        if self.variation is not None:
            self.variation.parameters = [item for item in self.variation.parameters
                                         if not item.name.startswith(f'{name}.')]
            for corner in self.variation.corners:
                corner.values = {key: value for key, value in corner.values.items() if not key.startswith(f'{name}.')}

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
        return {item.name: _plain(getattr(value, item.name)) for item in fields(value)
                if item.default is not None or getattr(value, item.name) is not None}    # an unused option is no key
    return copy.deepcopy(value)


_ITEMS = {(CircuitSpec, 'parameters'): ParameterSpec, (CircuitSpec, 'instances'): InstanceSpec,
          (CircuitSpec, 'connections'): ConnectionSpec, (CircuitSpec, 'external_ports'): ExternalPortSpec,
          (CircuitSpec, 'thermal_resistances'): ThermalResistanceSpec,
          (ThermalNetworkSpec, 'parts'): ThermalPinsSpec,
          (VariationSpec, 'parameters'): VariedValueSpec, (VariationSpec, 'measures'): MeasureSpec,
          (VariationSpec, 'corners'): CornerSpec}                             # lists of dataclasses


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
        kinds = getattr(expected, '__args__', (expected,))                  # of a union: 'float | int | None'
        if value is None and type(None) in kinds:
            pass
        elif (cls, name) in _ITEMS or kinds[0] is list:
            if not isinstance(value, list):
                raise ValueError(f'{place}: expected a list, got {type(value).__name__}')
            value = ([_read(_ITEMS[cls, name], item, f'{place}[{index}]') for index, item in enumerate(value)]
                     if (cls, name) in _ITEMS else copy.deepcopy(value))
        elif kinds[0] in (AnalysisSpec, ThermalNetworkSpec, VariationSpec):
            value = _read(kinds[0], value, place)
        elif expected is float:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f'{place}: expected a number, got {value!r}')
            value = float(value)
        elif expected in (str, dict) or kinds == (str, type(None)):
            if not isinstance(value, kinds[0]):
                raise ValueError(f'{place}: expected {"text" if kinds[0] is str else "an object"}, got {value!r}')
            value = copy.deepcopy(value)
        elif expected in (bool, int):
            if type(value) is not expected:
                raise ValueError(f'{place}: expected {"true or false" if expected is bool else "a whole number"}, got '
                                 f'{value!r}')
        elif isinstance(value, bool) or not isinstance(value, (int, float, str)):    # a number or an expression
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
    they are: a circuit saved into another folder needs its S-parameter and thermal network files there too.
    Returns the Path."""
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
