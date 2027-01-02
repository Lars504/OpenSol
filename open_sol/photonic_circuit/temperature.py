"""Temperature of the components of a photonic circuit and what it changes in them.

Heat conduction is linear (conductivities taken constant), so with heats P_j [W] component i has the steady temperature
    T_i = T_chip + R_ii P_i + sum_j R_ij P_j,
T_chip the setting chip_temperature, R_ii its value thermal_resistance [K/W], P_i its heat_power and, for a ring with an
absorbed_share, the light it turns into heat (self_heating: a run finds it, `operate` knows no light). The heat between
two components,
R_ij = R_ji (reciprocity), is
  - from CircuitSpec.thermal_network, the exported network of a heat model of OpenSol with the heaters and the cores of
    the guides as its heat sources (monitor thermal_resistance_matrix): 1 W into the heat pin of j warms the temperature
    pin of i by R_ij, and R_ii is the value thermal_resistance;
  - an entry of CircuitSpec.thermal_resistances, measured or simulated;
  - with thermal_crosstalk 'substrate': a point source on the substrate (substrate_resistance), at the distance of the
    two chip_positions;
  - else 0.
Each component takes one temperature, without the time heat needs (microseconds to milliseconds, against picoseconds of
the data in a link): the powers are those of a settled circuit. Not included: light absorbed in any part but the rings,
resistances of heaters and wasted powers that follow the temperature.

The values of a component at T_i follow from those at reference_temperature by its changes per kelvin
(parts.TemperatureResponse). `operate` makes them for one circuit, `ThermalNetwork.state` for arrays of runs
(variation), by the same lines; both leave a circuit alone in which no component has a change per kelvin or a heat."""
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..core.circuit_export import terminal_resistances
from ..model.expressions import ExpressionError, error_message, evaluate_scalar
from .components import CHIP_TEMPERATURE, COMPONENT_TYPES, SUBSTRATE
from .parts import table_path

_FAR_FROM_REFERENCE = 100.0              # K: from here on the changes per kelvin are reported as doubtful (a choice)
_ONE_SIDED = 0.05                        # relative difference of R_ij and R_ji that is reported (a choice)
_NEGATIVE_NOISE = 1e-6                   # share of the largest resistance: a negative one below it is round-off
_NEAR = 0.5                              # distance over thickness that parts the two series of substrate_resistance
_POWERS, _WAVES = 14, 25                 # their terms, for round-off: (1/16)^14 and exp(-51 pi / 4)


# ---- heat through the substrate ----
def substrate_resistance(distance, conductivity, thickness=None) -> np.ndarray:
    """Temperature rise [K/W] on the surface of a substrate at `distance` [m] (> 0) from a point where heat enters it,
    the surface insulated elsewhere, conductivity k [W/(m K)]. Half space (thickness None): 1 / (2 pi k d). Layer of
    thickness H [m] whose bottom keeps its temperature, by images of alternating sign 2 H apart (Carslaw and Jaeger,
    Conduction of Heat in Solids):
        R = 1 / (2 pi k) sum_n (-1)^n / sqrt(d^2 + (2 n H)^2)    (all integers n)
          = 1 / (pi k H) sum_{m >= 0} K0((2 m + 1) pi d / (2 H)),
    1 / d - ln 2 / H in the bracket near the source, exp(-pi d / (2 H)) far away. Holds where d exceeds the length and
    width of the heater and the thickness of the oxide between it and the substrate. A layer that conducts sideways
    above the substrate, trenches and the edges of the chip are not in it."""
    distance = np.asarray(distance, dtype=np.float64)
    if thickness is None:
        return 1.0 / (2.0 * math.pi * conductivity * distance)
    from scipy.special import k0, zeta
    ratio = distance / thickness
    square, images, binomial = (0.5 * np.minimum(ratio, _NEAR)) ** 2, 0.0, 1.0          # images: sum over n != 0
    for power in range(_POWERS):
        eta = math.log(2.0) if power == 0 else (1.0 - 4.0 ** -power) * zeta(2 * power + 1)
        images = images + binomial * eta * square ** power
        binomial *= -(power + 0.5) / (power + 1)
    waves = 2.0 * sum(k0((2 * m + 1) * 0.5 * math.pi * ratio) for m in range(_WAVES))
    return np.where(ratio < _NEAR, 1.0 / ratio - images, waves) / (2.0 * math.pi * conductivity * thickness)


def chip_place(checked, name, why):
    """[x, y] [m] of a component on the chip, None with an issue without one; why: what needs it."""
    raw, path = checked.circuit.instance(name).chip_position, ('instances', name, 'chip_position')
    if not isinstance(raw, list) or len(raw) != 2:
        checked.add('error', path, f'give the place on the chip as [x, y] in m: {why}')
        return None
    try:
        return [evaluate_scalar(value, checked.parameters) for value in raw]
    except ExpressionError as error:
        checked.add('error', path, error_message(error))
        return None


# ---- the given resistances ----
def read_network(path) -> tuple:
    """(pins, R (n, n) [K/W]) of a thermal network file, kept until the file changes."""
    status = path.stat()
    return _read_network(str(path), status.st_mtime_ns, status.st_size)


@lru_cache(maxsize=32)
def _read_network(path, modified, size) -> tuple:
    with open(path, encoding='utf-8') as file:
        return terminal_resistances(file.read(), path)


def check_network(checked) -> dict:
    """Fill the thermal_resistance of the components from circuit.thermal_network; returns {(first, second): K/W}, 1 W
    in the second warms the first."""
    network, found = checked.circuit.thermal_network, {}
    if network is None:
        return found
    types = {item.name: COMPONENT_TYPES.get(item.type) for item in checked.circuit.instances}
    try:
        pins, resistance = read_network(table_path(network.file, checked.circuit.source_folder))
    except (ValueError, OSError) as error:
        checked.add('error', ('analysis',), f'thermal network: {error}')
        return found
    places, listed, heated = {pin.lower(): index for index, pin in enumerate(pins)}, set(), {}

    def problem(name, text):
        checked.add('error', ('instances', name) if name in types else ('analysis',), f'thermal network, {name!r}: '
                    f'{text}')

    parts = []
    for item in network.parts:
        name, wrong = item.component, [pin for pin in (item.temperature, item.heat)
                                       if pin is not None and pin.lower() not in places]
        if name not in types:
            problem(name, 'there is no such component')
        elif types[name] is None:                                             # reported at the component
            continue
        elif types[name].temperature is None:
            problem(name, 'is a component whose temperature does not matter')
        elif name in listed:
            problem(name, 'is given twice')
        elif wrong:
            problem(name, f'the file has no pin {wrong[0]!r}; there are {", ".join(pins)}')
        elif item.heat is not None and all(param.name != 'heat_power' for param in types[name].params):
            problem(name, 'has no heat of its own: leave its heat pin out')
        elif item.heat is not None and item.heat.lower() in heated:
            problem(name, f'its heat pin {item.heat!r} belongs to {heated[item.heat.lower()]!r} already')
        else:
            if item.heat is not None:
                heated[item.heat.lower()] = name
            parts.append(item)
        listed.add(name)
    least = -_NEGATIVE_NOISE * float(np.max(np.abs(resistance)))
    for item in parts:
        for other in parts:
            if other.heat is None:
                continue
            value = float(resistance[places[item.temperature.lower()], places[other.heat.lower()]])
            if value < least:
                problem(item.component, f'heat in {other.heat!r} cools {item.temperature!r} ({value:.3g} K/W): this is '
                                        'no thermal network')
            elif item is not other:
                found[item.component, other.component] = max(value, 0.0)
            elif item.component in checked.values:
                values = checked.values[item.component]
                if values['thermal_resistance'] is not None:
                    problem(item.component, 'its thermal_resistance is given as a value too: leave one of them out')
                elif value <= 0.0:
                    problem(item.component, f'heat in {item.heat!r} does not warm {item.temperature!r}')
                else:
                    values['thermal_resistance'] = value
    return found


def check_resistances(checked):
    """Fill checked.resistances {(first, second): K/W}, one entry per pair, from circuit.thermal_network and
    circuit.thermal_resistances."""
    types, found = {item.name: item.type for item in checked.circuit.instances}, check_network(checked)
    from_file = {frozenset(pair) for pair in found}
    for item in checked.circuit.thermal_resistances or ():
        pair = item.first, item.second
        value, problem = None, None
        missing = [name for name in pair if name not in types]
        cold = [name for name in pair if name in types and types[name] in COMPONENT_TYPES
                and COMPONENT_TYPES[types[name]].temperature is None]
        if missing:
            problem = f'there is no component {missing[0]!r}'
        elif cold:
            problem = f'{cold[0]!r} is a component whose temperature does not matter'
        elif pair[0] == pair[1]:
            problem = 'the rise by its own heat is its value thermal_resistance'
        elif frozenset(pair) in from_file:
            problem = 'the thermal network gives it already'
        elif pair in found:
            problem = 'is given twice'
        else:
            try:
                value = evaluate_scalar(item.resistance, checked.parameters)
                problem = None if value >= 0.0 else f'must be >= 0 K/W, got {value:g}'
            except ExpressionError as error:
                problem = error_message(error)
        if problem is None:
            found[pair] = value
        else:
            place = next((name for name in pair if name in types), None)
            checked.add('error', ('analysis',) if place is None else ('instances', place),
                        f'thermal resistance between {pair[0]!r} and {pair[1]!r}: {problem}')
    for (first, second), value in found.items():
        other = found.get((second, first))
        if other is None or (second, first) not in checked.resistances:
            checked.resistances[first, second] = value
            continue
        checked.resistances[second, first] = 0.5 * (value + other)
        if abs(value - other) > _ONE_SIDED * max(value, other):
            checked.add('warning', ('instances', second), f'the thermal resistances to and from {first!r}, '
                        f'{other:.4g} and {value:.4g} K/W, should be equal: heat conduction is reciprocal. Their mean '
                        'is used')


# ---- the network ----
def _columns(values) -> np.ndarray:
    """(runs or 1, values) of numbers and arrays (runs,)."""
    return np.stack(np.broadcast_arrays(*(np.atleast_1d(np.asarray(value, dtype=np.float64)) for value in values)),
                    axis=1)


@dataclass(frozen=True, eq=False)
class ThermalProblem:
    """level 'error', 'refusal' or 'warning' at a value (or '') of a component, in `runs`; alike: run 0 stands for all.
    text(run) -> message, or (message, consequence) of a refusal."""
    level: str
    name: str
    value: str
    runs: np.ndarray
    alike: bool
    text: object

    def report(self, model_check, error, run):
        """By a core.model_check.ModelCheck, an error by error(message)."""
        text = self.text(run)
        try:
            if self.level == 'refusal':
                model_check.refuse(*text)
            elif self.level == 'warning':
                model_check.warn(text)
            else:
                error(text)
        except ValueError as refusal:
            error(str(refusal))


@dataclass(frozen=True, eq=False)
class ThermalState:
    """In the order of the network's names: temperature [K], heat [W] (runs or 1, n). values {component: {name: (runs or
    1,)}}: what its temperature gives a component, in place of the given values."""
    temperature: np.ndarray
    heat: np.ndarray
    values: dict
    problems: list


def _of(column, run) -> float:
    return float(column[run if column.shape[0] > 1 else 0])


@dataclass(frozen=True, eq=False)
class ThermalNetwork:
    """The components `names` that have a heat or a change per kelvin (`responding`), between (n, n) [K/W]: R_ij, zeros
    on the diagonal, and by the substrate only where one of the two has a heat."""
    checked: object
    names: tuple
    responding: frozenset
    between: np.ndarray

    def state(self, varied=None, chip=None, absorbed=None) -> ThermalState:
        """At the circuit's values, with varied {component: {value: (runs,)}} and the chip temperature chip (runs,) in
        place of some, and absorbed {component: W} added to the heats."""
        checked, varied = self.checked, varied or {}
        own = {name: {**checked.values[name], **varied.get(name, {})} for name in self.names}
        types = {item.name: COMPONENT_TYPES[item.type] for item in checked.circuit.instances if item.name in own}
        chip = checked.settings[CHIP_TEMPERATURE] if chip is None else chip
        heat = _columns([values.get('heat_power', 0.0) for values in own.values()])
        if absorbed:
            heat = heat + np.array([absorbed.get(name, 0.0) for name in self.names])
        resistances = [values.get('thermal_resistance') for values in own.values()]
        itself = _columns([0.0 if value is None else value for value in resistances])
        with np.errstate(invalid='ignore'):                                   # a run left out holds nan
            temperature = (np.atleast_1d(np.asarray(chip, dtype=np.float64))[:, None]
                           + heat @ self.between + itself * heat)
        problems, values = self._doubts(heat, itself, [value is not None for value in resistances]), {}
        reference = checked.settings['reference_temperature']
        for index, name in enumerate(self.names):
            if name not in self.responding:
                continue
            rise = temperature[:, index] - reference
            with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
                found = types[name].temperature.at(own[name], rise, checked.frequency)
            values[name] = {param: np.atleast_1d(column) for param, column in found.items()}
            far = np.flatnonzero(np.abs(rise) > _FAR_FROM_REFERENCE)
            if far.size:
                problems.append(ThermalProblem(
                    'warning', name, '', far, rise.size == 1, lambda run, rise=rise: 'its temperature is '
                    f'{_of(rise, run):+.4g} K from the reference temperature: the changes per kelvin are taken as '
                    'constant, those of a material grow or shrink over such a range'))
            for param in types[name].params:
                if param.name in values[name]:
                    problems.extend(self._outside(name, param, values[name][param.name], rise))
        return ThermalState(temperature, heat, values, problems)

    @staticmethod
    def _outside(name, param, column, rise):
        """The runs in which the temperature takes a value out of its range."""
        good = np.isfinite(column)
        if param.min is not None:
            good &= column > param.min if param.min_exclusive else column >= param.min
        if param.max is not None:
            good &= column <= param.max
        if not good.all():
            yield ThermalProblem('error', name, param.name, np.flatnonzero(~good), column.size == 1, lambda run: (
                f'would be {_of(column, run):.4g} at {_of(rise, run):+.4g} K from the reference temperature: the '
                'change per kelvin does not hold that far'))

    def _doubts(self, heat, itself, known) -> list:
        """Heats without a resistance and resistances no heat-conducting body has: the source of a heat is the warmest
        place, so R_ij <= R_jj, and the power dissipated by any set of heats, sum P_i R_ij P_j, is positive."""
        problems, alike = [], heat.shape[0] == itself.shape[0] == 1
        for index, name in enumerate(self.names):
            if not known[index]:
                heated = np.flatnonzero(heat[:, index] != 0.0)
                if heated.size:
                    problems.append(ThermalProblem(
                        'error', name, 'thermal_resistance', heated, heat.shape[0] == 1,
                        lambda run: 'this part has a heat of its own: give how much it warms up per watt'))
                continue
            warmest = int(np.argmax(self.between[:, index]))
            most = float(self.between[warmest, index])
            closer = (most > itself[:, index]) & (heat[:, index] != 0.0)
            if closer.any():
                problems.append(ThermalProblem(
                    'refusal', name, 'thermal_resistance', np.flatnonzero(closer), closer.size == 1,
                    lambda run, index=index, most=most, other=self.names[warmest]: (
                        f'its heat warms {other!r} by {most:.4g} K/W, more than itself, '
                        f'{_of(itself[:, index], run):.4g} K/W: the parts are too close for the heat through the '
                        'substrate, or one of the resistances is wrong',
                        'the temperatures around this part are wrong')))
        sources = np.flatnonzero(np.array(known) & np.any(heat != 0.0, axis=0))
        if sources.size > 2:                                                  # two: R_ij <= R_jj says it already
            own, heated = np.broadcast_arrays(itself[:, sources], heat[:, sources] != 0.0)
            finite = np.flatnonzero(np.isfinite(own).all(axis=1))
            own, heated = own[finite], heated[finite]
            matrices = self.between[np.ix_(sources, sources)] * (heated[:, :, None] & heated[:, None, :])
            diagonal = np.arange(sources.size)                                # one without heat stands alone
            matrices[:, diagonal, diagonal] = np.where(heated, own, 1.0)
            wrong = finite[np.linalg.eigvalsh(matrices)[:, 0] <= 0.0]
            if wrong.size:
                problems.append(ThermalProblem(
                    'refusal', self.names[sources[0]], 'thermal_resistance', wrong, alike, lambda run: (
                        'the thermal resistances of the heated parts '
                        f"{', '.join(self.names[index] for index in sources)} belong to no heat-conducting body (their "
                        'matrix is not positive definite)', 'the temperatures are wrong')))
        return problems


def self_heated(checked) -> tuple:
    """Names of the rings that the light they absorb warms (an absorbed_share above 0)."""
    return tuple(name for name, values in checked.values.items() if values.get('absorbed_share', 0.0) > 0.0)


def refuse_self_heating(checked, what, names=None):
    """An error at every ring of `names` (default: those with an absorbed_share) for a calculation that needs heats
    which do not depend on the temperatures."""
    for name in self_heated(checked) if names is None else names:
        checked.add('error', ('instances', name, 'absorbed_share'),
                    f'{what} takes all heats as given, but the heat of absorbed light depends on the temperature of '
                    'the ring: set the share to 0 here, or run the circuits one by one')


def thermal_network(checked, varied=None, heated=()):
    """ThermalNetwork of a CheckedCircuit with resolved values, None where no component has a heat or a change per
    kelvin. A value in varied {component: {value: ..}} counts as one, and the components `heated` have a heat. A missing
    place on the chip is an issue of `checked`, and with `varied` (arrays of runs) a ring that its own light warms."""
    if varied is not None:
        refuse_self_heating(checked, "a variation with random samples (not 'grid', 'list' and 'corners')", [
            name for name, values in checked.values.items()
            if values.get('absorbed_share', 0.0) > 0.0 or 'absorbed_share' in varied.get(name, {})])
    varied, names, sources, responding = varied or {}, [], [], []
    for item in checked.circuit.instances:
        response = COMPONENT_TYPES[item.type].temperature
        if response is None:
            continue
        values, columns = checked.values[item.name], varied.get(item.name, {})
        responds = any(name in columns or values[name] != 0.0 for name in response.slopes)
        source = 'heat_power' in columns or values.get('heat_power', 0.0) != 0.0 or item.name in heated
        if responds or source:
            names.append(item.name)
            sources.append(source)
            responding.extend([item.name] if responds else [])
    if not names:
        return None
    return ThermalNetwork(checked, tuple(names), frozenset(responding), _between(checked, names, np.array(sources)))


def _between(checked, names, sources) -> np.ndarray:
    size, index = len(names), {name: place for place, name in enumerate(names)}
    between, wanted = np.zeros((size, size)), sources[:, None] | sources
    np.fill_diagonal(wanted, False)
    for (first, second), value in checked.resistances.items():
        if first in index and second in index:
            i, j = index[first], index[second]
            between[i, j] = between[j, i] = value
            wanted[i, j] = wanted[j, i] = False
    settings = checked.settings
    if settings['thermal_crosstalk'] != SUBSTRATE or not wanted.any():
        return between
    places = np.zeros((size, 2))
    for i in np.flatnonzero(wanted.any(axis=1)):
        place = chip_place(checked, names[i], 'the heat through the substrate needs the distance between the parts')
        if place is None:
            wanted[i] = wanted[:, i] = False
        else:
            places[i] = place
    distance = np.linalg.norm(places[:, None] - places[None], axis=-1)
    for i, j in np.argwhere(np.triu(wanted & (distance == 0.0))):
        checked.add('error', ('instances', names[j], 'chip_position'), f'is the place of {names[i]!r} too: move one, '
                    'or give the thermal resistance between the two')
    wanted &= distance > 0.0
    between[wanted] = substrate_resistance(distance[wanted], settings['substrate_conductivity'],
                                           settings['substrate_thickness'])
    return between


# ---- one circuit ----
@dataclass(frozen=True, eq=False)
class PartTemperature:
    """temperature [K]; heat: its own [W], absorbed light included; phase: added by the temperature in one pass, or once
    round a ring [rad]; two_pi_power: own heat that adds 2 pi, which takes a ring to its next resonance [W]; both None
    where there is none. values {name: (given, used)}: what the temperature changed. absorbed: part of the heat that is
    absorbed light [W]."""
    temperature: float
    heat: float
    phase: float
    two_pi_power: float
    values: dict
    absorbed: float = 0.0


@dataclass(frozen=True, eq=False)
class HeatedState:
    """One steady state of the rings that their own light warms: {ring: its temperature [K]}, {ring: absorbed light that
    heats it [W]}. stable: it returns there after a small disturbance; used: the run has it."""
    temperature: dict
    absorbed: dict
    stable: bool
    used: bool


@dataclass(frozen=True, eq=False)
class SelfHeating:
    """The steady states found (self_heating), coldest first. complete: these are all there are (one such ring); else
    those reached from cold and from hot rings, and others may exist. trials: circuits solved to find them. scan_error:
    relative difference between the heat of the search (a link: on the shortest pattern) and that of the whole run at
    the same temperature; the state the run uses is corrected for it, the others are not."""
    states: list
    complete: bool
    trials: int
    scan_error: float

    def to_dict(self) -> dict:
        return {'states': [{'temperature': state.temperature, 'absorbed_power': state.absorbed,
                            'stable': state.stable, 'used': state.used} for state in self.states],
                'complete': self.complete, 'trials': self.trials, 'scan_error': self.scan_error}


@dataclass(frozen=True, eq=False)
class TemperatureReport:
    """heat: of all components together [W]. resistances (n, n) [K/W] of the components `parts`, in their order: nan on
    the diagonal where thermal_resistance is not given. self_heating: SelfHeating where light warms rings. not_lit:
    rings whose absorbed light is not in these numbers, as no run has found it yet (validation.check_circuit)."""
    chip: float
    reference: float
    heat: float
    parts: dict                          # {component: PartTemperature}
    resistances: np.ndarray
    self_heating: object = None
    not_lit: tuple = ()

    def to_dict(self) -> dict:
        """{'chip_temperature', 'reference_temperature' [K], 'heat_power' [W], 'parts': [{'name', 'temperature',
        'heat_power', 'phase', 'two_pi_power', 'values': {name: [given, used]}}]}; where light warms rings also
        'absorbed_power' of a part, the share of its heat_power that is light, and 'self_heating' (SelfHeating.to_dict),
        before a run 'not_lit': [ring]."""
        return {'chip_temperature': self.chip, 'reference_temperature': self.reference, 'heat_power': self.heat,
                'parts': [{'name': name, 'temperature': part.temperature, 'heat_power': part.heat, 'phase': part.phase,
                           'two_pi_power': part.two_pi_power,
                           'values': {value: list(pair) for value, pair in part.values.items()},
                           **({'absorbed_power': part.absorbed} if part.absorbed else {})}
                          for name, part in self.parts.items()],
                **({} if self.self_heating is None else {'self_heating': self.self_heating.to_dict()}),
                **({'not_lit': list(self.not_lit)} if self.not_lit else {})}


def operate(checked):
    """Fill checked.operating, the values of every component at its temperature, checked.temperature, a
    TemperatureReport or None where no component has a heat or a change per kelvin, and checked.network. Light that
    warms rings is not in them yet: self_heating.settle."""
    checked.operating = dict(checked.values)
    before, lit = len(checked.errors), self_heated(checked)
    for name in lit:
        if checked.values[name]['thermal_resistance'] is None:
            checked.add('error', ('instances', name, 'thermal_resistance'),
                        'this ring absorbs light: give how much it warms up per watt')
    checked.network = network = thermal_network(checked, heated=lit)
    chip, reference = checked.settings[CHIP_TEMPERATURE], checked.settings['reference_temperature']
    if chip != reference and (network is None or not network.responding):
        checked.add('warning', ('analysis', 'common', CHIP_TEMPERATURE),
                    'changes nothing: no component has a change per kelvin')
    if network is None or len(checked.errors) > before:
        return
    state = network.state()
    if apply_state(checked, network, state, not_lit=lit):
        _hints(checked, network, state.heat[0], lit)


def apply_state(checked, network, state, absorbed=None, self_heating=None, not_lit=()) -> bool:
    """Fill checked.operating and checked.temperature from a ThermalState of one run, found with `absorbed`; False with
    the errors it has."""
    before, absorbed = len(checked.errors), absorbed or {}
    for problem in state.problems:
        path = ('instances', problem.name, *([problem.value] if problem.value else []))
        problem.report(checked.model_check(path), lambda text, path=path: checked.add('error', path, text), 0)
    if len(checked.errors) > before:
        return False
    chip, reference = checked.settings[CHIP_TEMPERATURE], checked.settings['reference_temperature']
    types, parts = {item.name: COMPONENT_TYPES[item.type] for item in checked.circuit.instances}, {}
    for index, name in enumerate(network.names):
        given, response = checked.values[name], types[name].temperature
        used = {param: float(column[0]) for param, column in state.values.get(name, {}).items()}
        checked.operating[name] = {**given, **used}
        temperature, heat = float(state.temperature[0, index]), float(state.heat[0, index])
        slope = 0.0 if response.phase is None else response.phase(given)
        own = given.get('thermal_resistance')
        parts[name] = PartTemperature(
            temperature, heat, None if response.phase is None else slope * (temperature - reference),
            None if slope == 0.0 or own is None else 2.0 * math.pi / (abs(slope) * own),
            {param: (given[param], value) for param, value in used.items() if value != given[param]},
            float(absorbed.get(name, 0.0)))
    diagonal = [checked.values[name].get('thermal_resistance') for name in network.names]
    checked.temperature = TemperatureReport(
        chip, reference, float(state.heat[0].sum()), parts,
        network.between + np.diag([math.nan if value is None else value for value in diagonal]), self_heating, not_lit)
    return True


def _hints(checked, network, heat, lit):
    heated = [name for name, power in zip(network.names, heat) if power != 0.0 or name in lit]
    for name in heated:
        if name not in network.responding:
            checked.add('info' if network.responding else 'warning', ('instances', name),
                        'its heat does not act on its own light: it has no change per kelvin')
    if heated and network.responding.difference(heated[:1] if len(heated) == 1 else ()) and not network.between.any():
        checked.add('info', ('analysis', 'common', 'thermal_crosstalk'),
                    'heaters warm only their own part: no thermal resistance between parts is given')
